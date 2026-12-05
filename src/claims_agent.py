"""Explainable claim triage and guarded operator actions over existing evidence."""

import numpy as np
import pandas as pd
import hashlib
import json
from pathlib import Path

try:
    from .photo_analysis import analyze_photo, assess_risks, estimate_payout, find_similar
except ImportError:
    from photo_analysis import analyze_photo, assess_risks, estimate_payout, find_similar


STATUSES = {"NEW": "Новое дело", "IN_PROGRESS": "В работе", "WAITING": "Ожидаем материалы",
            "INSPECTION": "Назначен осмотр", "REVIEW": "На проверке эксперта", "CLOSED": "Демо-разбор завершён"}
ACTION_LABELS = {"take": "Взять в работу", "request": "Запросить материалы", "inspect": "Назначить осмотр",
                 "review": "Передать эксперту", "close": "Завершить демо-разбор", "checks": "Обновить отметки"}


def demo_date(trips):
    """A reproducible date after all observed trips, independent of today's clock."""
    latest = pd.to_datetime(trips.end_time, errors="coerce").max() if not trips.empty else pd.NaT
    return latest.normalize() + pd.Timedelta(days=1, hours=12) if pd.notna(latest) else pd.Timestamp("2026-12-05 12:00:00")


def photo_evidence(path, trip_id, client_id, source="upload"):
    """Collect reusable summaries, with an explicit demo-photo ownership check."""
    analysis = analyze_photo(str(path))
    similar = find_similar(str(path))
    return link_photo_evidence(Path(path).name, trip_id, client_id, source, analysis, estimate_payout(similar), assess_risks(analysis, similar))


def link_photo_evidence(filename, trip_id, client_id, source, analysis, estimate, risks):
    """Link an existing analysis without retaining the uploaded image itself."""
    mismatch = source == "demo" and filename.startswith("client_007") and client_id != "C007"
    return {"trip_id": trip_id, "client_id": client_id, "source": source, "filename": filename,
            "analysis": analysis, "estimate": estimate, "risks": risks,
            "association_ok": not mismatch}


def evidence_signature(photo):
    return hashlib.sha256(json.dumps(photo, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def build_claim(trip, client, policies, telemetry, events, state=None, photo=None, as_of=None):
    """Build a factual dossier; absent evidence never becomes a positive check.

    Demo service targets are 15 minutes for accepting a case and 24 hours for an
    inspection. They are operational assumptions, not statutory deadlines.
    Reserve is only a photo-based working estimate after the known deductible.
    """
    state = state or {}
    samples = telemetry.loc[telemetry.trip_id.eq(trip["trip_id"])].copy()
    samples["timestamp"] = pd.to_datetime(samples.timestamp)
    samples = samples.sort_values("timestamp")
    labeled = events.loc[events.trip_id.eq(trip["trip_id"]) & events.event_type.eq("CRASH")]
    hit = None
    if not labeled.empty:
        hit = labeled.loc[labeled.value.abs().idxmax()]
        at, impact = pd.Timestamp(hit.timestamp), float(hit.value)
    else:
        found = samples.loc[samples.accel_z.gt(3) & samples.speed_kmh.le(.01) & samples.speed_kmh.shift().gt(1)] if not samples.empty else samples
        hit = found.loc[found.accel_z.idxmax()] if not found.empty else None
        at, impact = (pd.Timestamp(hit.timestamp), float(hit.accel_z)) if hit is not None else (None, None)
    matched = policies.loc[policies.policy_id.eq(trip["policy_id"]) & policies.client_id.eq(trip["client_id"])]
    policy = matched.iloc[0] if not matched.empty else None
    active = False
    if policy is not None and at is not None:
        start, end = pd.to_datetime(policy.get("start_date"), errors="coerce"), pd.to_datetime(policy.get("end_date"), errors="coerce")
        active = pd.notna(start) and pd.notna(end) and start.normalize() <= at < end.normalize() + pd.Timedelta(days=1)
    corroborated, window_complete, speed_before, speed_after = False, False, None, None
    if at is not None and not samples.empty:
        future = samples.loc[samples.timestamp.between(at, at + pd.Timedelta(seconds=2))]
        before = samples.loc[samples.timestamp.between(at-pd.Timedelta(seconds=2), at, inclusive="left")]
        impact_samples = samples.loc[samples.timestamp.eq(at)]
        speed_before = float(before.speed_kmh.iloc[-1]) if not before.empty else None
        speed_after = float(future.speed_kmh.min()) if not future.empty else None
        corroborated = (not impact_samples.empty and impact_samples.accel_z.gt(3).any()
                        and before.speed_kmh.gt(1).any() and future.speed_kmh.le(.01).any())
        window = samples.loc[samples.timestamp.between(at-pd.Timedelta(seconds=10), at+pd.Timedelta(seconds=10))]
        window_complete = len(window) == 21 and window.timestamp.diff().dropna().eq(pd.Timedelta(seconds=1)).all()
    coordinates = hit is not None and np.isfinite([hit.lat, hit.lon]).all() and -90 <= hit.lat <= 90 and -180 <= hit.lon <= 180
    photo_ok = bool(photo and photo.get("association_ok") and photo.get("analysis", {}).get("image_sha256"))
    checks = [
        {"key": "policy", "label": "Полис найден", "ok": policy is not None},
        {"key": "coverage", "label": "Период полиса включает дату ДТП", "ok": bool(active)},
        {"key": "sensors", "label": "Удар подтверждён остановкой по датчикам", "ok": bool(corroborated)},
        {"key": "coordinates", "label": "Координаты ДТП доступны", "ok": bool(coordinates)},
        {"key": "telemetry", "label": "Есть непрерывный фрагмент −10/+10 секунд", "ok": bool(window_complete)},
        {"key": "photo", "label": "Фото прикреплено к этому делу", "ok": photo_ok},
        {"key": "documents", "label": "Материалы клиента проверены сотрудником", "ok": bool(state.get("documents_checked"))},
    ]
    inspection_required = bool(state.get("inspection_requested") or (impact is not None and impact >= 5) or
                               (photo_ok and any(risk["level"] == "high" for risk in photo.get("risks", []))))
    status = state.get("status", "NEW")
    review_invalidated = status in ("REVIEW", "CLOSED") and state.get("reviewed_evidence_sha") != evidence_signature(photo)
    if review_invalidated:
        status = "IN_PROGRESS"
        for check in checks:
            if check["key"] == "documents":
                check["ok"] = False
    inspection_done = bool(state.get("inspection_done")) and not review_invalidated
    now = pd.Timestamp(as_of) if as_of is not None else demo_date(pd.DataFrame([trip]))
    reaction_due = at + pd.Timedelta(minutes=15) if at is not None else None
    inspection_due = at + pd.Timedelta(hours=24) if at is not None else None
    reaction_late = status == "NEW" and reaction_due is not None and now > reaction_due
    inspection_late = inspection_required and not inspection_done and inspection_due is not None and now > inspection_due
    closed = status == "CLOSED"
    priority = 0 if closed else min(100, 25 + (30 if reaction_late else 0) + (20 if inspection_late else 0)
                                    + (15 if inspection_required else 0) + (10 if not active else 0))
    reasons = []
    if reaction_late and not closed: reasons.append("Срок первичной реакции истёк")
    if inspection_late and not closed: reasons.append("Осмотр требуется по профилю повреждений и вышел за целевой срок")
    if not active: reasons.append("Не подтверждён период покрытия — ручная проверка")
    if not photo_ok: reasons.append("Нет подходящего фото для оценки")
    if photo and not photo.get("association_ok"): reasons.append("Демо-фото относится к другому клиенту; в готовность досье не засчитано")
    if review_invalidated: reasons.append("Фото или его оценка изменились после проверки: досье нужно проверить повторно")
    if closed: reasons = ["Сотрудник завершил демо-разбор; реальная выплата не проводилась"]
    reserve = None
    if photo_ok and policy is not None and active and photo["estimate"]["based_on_cases"]:
        reserve = max(0., float(photo["estimate"]["payout_rub"]) - float(policy["deductible_rub"]))
    return {"case_id": f"FNOL-{trip['trip_id']}", "trip_id": trip["trip_id"], "client_id": trip["client_id"],
            "name": client["name"], "vehicle": client.get("vehicle", "—"), "status": status,
            "status_label": STATUSES[status], "owner": state.get("owner", "Не назначен"),
            "incident_at": at.isoformat(sep=" ") if at is not None else None, "impact_g": impact,
            "speed_before_kmh": speed_before, "speed_after_kmh": speed_after,
            "lat": float(hit.lat) if coordinates else None, "lon": float(hit.lon) if coordinates else None,
            "policy_id": trip["policy_id"], "policy_active": bool(active), "checks": checks,
            "readiness": sum(check["ok"] for check in checks) / len(checks), "priority": priority,
            "priority_reasons": reasons, "reaction_due": reaction_due.isoformat(sep=" ") if reaction_due is not None else None,
            "inspection_due": inspection_due.isoformat(sep=" ") if inspection_due is not None else None,
            "sla_late": bool(not closed and (reaction_late or inspection_late)), "inspection_required": inspection_required,
            "inspection_done": inspection_done, "review_invalidated": bool(review_invalidated), "reserve_rub": reserve,
            "photo": photo, "weather": trip.get("weather", "—"), "route": trip.get("route_name", "—")}


def build_claim_queue(data, store, as_of=None):
    """Merge archive cases and confirmed tracker signals under stable FNOL IDs.

    A newly discovered trip uses its saved received-packet window. Unseen rows
    from the archive cannot complete that case's sensor evidence.
    """
    states, photos = store.all("claim"), store.all("photo")
    tracker = store.all("tracker")
    signals = {record["payload"]["trip_id"]: record["payload"] for record in tracker.values()
               if record["payload"].get("type") == "CRASH"}
    cases = []
    historical = data["trips"].has_crash.astype("string").str.lower().eq("true")
    selected = data["trips"].loc[historical | data["trips"].trip_id.isin(signals)]
    for _, trip in selected.iterrows():
        clients = data["clients"].loc[data["clients"].client_id.eq(trip.client_id)]
        if clients.empty:
            continue
        telemetry, events = data["telemetry"], data["events"]
        signal = signals.get(trip.trip_id)
        if signal and str(trip.has_crash).lower() != "true":
            # Revalidate a persisted snapshot against the current source revision.
            try:
                from .telemetry_monitor import prepare_stream, received_snapshot
            except ImportError:
                from telemetry_monitor import prepare_stream, received_snapshot
            snapshot = tracker.get(f"snapshot:{trip.trip_id}", {}).get("payload", {})
            stream = prepare_stream(telemetry, trip.trip_id)
            if snapshot.get("revision") != stream["revision"] or signal.get("revision") != stream["revision"]:
                continue
            received_snapshot(stream, snapshot["received_indices"], snapshot["cursor"])
            telemetry = telemetry.loc[telemetry.trip_id.eq(trip.trip_id)].sort_values("timestamp").iloc[snapshot["received_indices"]]
            events = pd.DataFrame([{"trip_id": trip.trip_id, "timestamp": pd.Timestamp(signal["incident_at"]),
                                    "event_type": "CRASH", "value": signal["impact_g"],
                                    "lat": signal["lat"], "lon": signal["lon"], "severity": "high"}])
        case = build_claim(trip, clients.iloc[0], data["policies"], telemetry, events,
                                 states.get(trip.trip_id, {}).get("payload"), photos.get(trip.trip_id, {}).get("payload"),
                                 as_of if as_of is not None else demo_date(data["trips"]))
        case["tracker_signal"] = signal
        cases.append(case)
    return sorted(cases, key=lambda case: (-case["priority"], case["incident_at"] or "", case["trip_id"]))


def transition_claim(case, old, action, owner, documents_checked=False, inspection_done=False):
    """Validate state transitions and readiness; no auto-approval or payout."""
    status = case["status"]
    next_state = {**old, "owner": owner, "documents_checked": bool(documents_checked),
                  "inspection_done": bool(inspection_done)}
    if status == "CLOSED":
        raise ValueError("Демо-разбор уже завершён")
    if action not in ACTION_LABELS:
        raise ValueError("Неизвестное действие")
    if not owner.strip():
        raise ValueError("Назначьте ответственного")
    if action == "take":
        if status != "NEW": raise ValueError("Дело уже взято в работу")
        next_state["status"] = "IN_PROGRESS"
    elif action == "checks":
        next_state["status"] = status
    elif action == "request":
        if status not in ("IN_PROGRESS", "WAITING", "INSPECTION"): raise ValueError("Сначала возьмите дело в работу")
        next_state["status"] = "WAITING"
    elif action == "inspect":
        if status not in ("IN_PROGRESS", "WAITING", "INSPECTION"): raise ValueError("Сначала возьмите дело в работу")
        next_state["status"] = "INSPECTION"
        next_state["inspection_requested"] = True
    elif action in ("review", "close"):
        if action == "close" and status != "REVIEW": raise ValueError("Сначала передайте досье эксперту")
        if action == "review" and status not in ("IN_PROGRESS", "WAITING", "INSPECTION", "REVIEW"):
            raise ValueError("Сначала возьмите дело в работу")
        missing = [check["label"] for check in case["checks"] if not check["ok"] and check["key"] != "documents"]
        if not documents_checked: missing.append("Материалы клиента проверены сотрудником")
        if case["inspection_required"] and not inspection_done: missing.append("Обязательный осмотр не отмечен как выполненный")
        if missing: raise ValueError("Досье не готово: " + "; ".join(missing))
        next_state["status"] = "REVIEW" if action == "review" else "CLOSED"
        next_state["reviewed_evidence_sha"] = evidence_signature(case["photo"])
    return next_state


def claim_brief(case):
    """Generate a grounded, downloadable adjuster brief, including missing facts."""
    checks = "\n".join(f"- {'Готово' if item['ok'] else 'Не хватает'}: {item['label']}" for item in case["checks"])
    reserve = f"{case['reserve_rub']:,.2f} ₽".replace(",", " ").replace(".", ",") if case["reserve_rub"] is not None else "нет данных для расчёта"
    photo = case["photo"]
    damage = photo["analysis"]["summary"] if photo else "Фото не прикреплено"
    return (f"# Досье {case['case_id']}\n\n{case['name']} · {case['client_id']} · {case['vehicle']}\n\n"
            f"Полис: {case['policy_id']}. Дата ДТП: {case['incident_at'] or 'не подтверждена'}. "
            f"Удар: {case['impact_g'] if case['impact_g'] is not None else 'нет данных'} g.\n\n"
            f"Маршрут: {case['route']}. Погода: {case['weather']}. Координаты: {case['lat']}, {case['lon']}.\n\n"
            f"Скорость до удара / минимум за следующие 2 с: {case['speed_before_kmh']} / {case['speed_after_kmh']} км/ч.\n\n"
            f"Профиль фото: {damage}. Ориентир резерва после франшизы: {reserve}.\n\n"
            f"Статус: {case['status_label']}. Ответственный: {case['owner']}.\n\n{checks}\n\n"
            "Следующий шаг: " + ("осмотр и проверка материалов." if case["inspection_required"] else "проверка материалов специалистом.")
            + "\n\nДемонстрационное досье. Оценки фото синтетические; решение о выплате не принято.")
