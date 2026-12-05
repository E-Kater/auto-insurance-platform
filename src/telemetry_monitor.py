"""Validated packet replay and backend confirmation of monitor signals.

The CSV is an archive, not a connected tracker. Only packets explicitly
delivered by the emulator at or before its cursor may confirm an incident.
Silence is a connectivity alert; it is never evidence of a crash by itself.
"""

import hashlib
import json

import numpy as np
import pandas as pd

try:
    from .rules_engine import apply_rules, load_rules
except ImportError:
    from rules_engine import apply_rules, load_rules


FIELDS = ["timestamp", "lat", "lon", "speed_kmh", "accel_x", "accel_z", "gyro_z"]
ALERT_NAMES = {"CRASH": "Подтверждённый удар", "NO_SIGNAL": "Нет связи с трекером"}


def prepare_stream(telemetry, trip_id):
    """Prepare one ordered archive as a reproducible 1 Hz delivery source."""
    required = {"trip_id", *FIELDS}
    if not required.issubset(telemetry):
        raise ValueError("Для мониторинга нужны время, координаты, скорость, ускорения и гироскоп")
    frame = telemetry.loc[telemetry.trip_id.eq(trip_id)].copy()
    if frame.empty:
        raise ValueError("Для выбранной поездки нет телеметрии")
    frame["timestamp"] = pd.to_datetime(frame.timestamp, errors="raise")
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    if frame.timestamp.isna().any() or frame.timestamp.duplicated().any():
        raise ValueError("Время пакетов содержит пропуски или повторы")
    for field in FIELDS[1:]:
        frame[field] = pd.to_numeric(frame[field], errors="raise")
        if not np.isfinite(frame[field]).all():
            raise ValueError(f"В пакетах некорректное поле {field}")
    if not (frame.lat.between(-90, 90).all() and frame.lon.between(-180, 180).all() and frame.speed_kmh.ge(0).all()):
        raise ValueError("В пакетах недопустимые координаты или скорость")
    origin = frame.timestamp.iloc[0]
    samples = []
    for seq, row in enumerate(frame.itertuples()):
        samples.append({"seq": seq, "t": (row.timestamp - origin).total_seconds(),
                        "timestamp": row.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                        **{field: float(getattr(row, field)) for field in FIELDS[1:]}})
    rules = load_rules()["rules"]
    # Incident detection is a fixed safety rule; sandbox edits in the rule
    # constructor do not silently disable this monitor's crash confirmation.
    crash = next(rule for rule in rules if rule["id"] == "CRASH")
    limits = {rule["id"]: rule["threshold"] for rule in rules}
    limits["speeding_duration"] = next(rule["min_duration_sec"] for rule in rules if rule["id"] == "SPEEDING")
    limits.update({"stale_after": 5, "lost_after": 15, "long_stop_after": 120})
    revision = hashlib.sha256(json.dumps({"samples": samples, "limits": limits}, sort_keys=True).encode()).hexdigest()
    # Bookmarks are clearly demo controls, not evidence supplied to the detector.
    hits = [sample for sample in samples if sample["accel_z"] > crash["threshold"]]
    bookmark = max(0, hits[0]["t"] - 15) if hits else None
    return {"trip_id": trip_id, "samples": samples, "duration": samples[-1]["t"],
            "origin": samples[0]["timestamp"], "revision": revision, "limits": limits,
            "incident_bookmark": bookmark}


def received_snapshot(stream, indices, cursor):
    """Validate declared delivery, exclude future packets, and confirm from sensors.

    A missing impact packet cannot be recovered from undisclosed archive rows.
    Stops and link quality refer to received data, never extrapolated positions.
    """
    if isinstance(cursor, bool) or not isinstance(cursor, (int, float)) or not np.isfinite(cursor) or not 0 <= cursor <= stream["duration"]:
        raise ValueError("Недопустимый момент воспроизведения")
    if not isinstance(indices, list) or not indices:
        raise ValueError("Не переданы принятые пакеты")
    if len(indices) > len(stream["samples"]) or any(type(index) is not int for index in indices):
        raise ValueError("Некорректные номера пакетов")
    if indices != sorted(set(indices)) or indices[0] < 0 or indices[-1] >= len(stream["samples"]):
        raise ValueError("Пакеты должны быть уникальными и упорядоченными")
    received = [stream["samples"][index] for index in indices]
    if any(sample["t"] > cursor for sample in received):
        raise ValueError("Пакет из будущего не может подтвердить событие")
    frame = pd.DataFrame(received)
    frame["trip_id"] = stream["trip_id"]
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    crash_rule = {"id": "CRASH", "field": "accel_z", "operator": ">", "threshold": stream["limits"]["CRASH"],
                  "min_duration_sec": 0, "severity": "high"}
    crashes = apply_rules(frame, [crash_rule])
    latest = received[-1]
    age = float(cursor - latest["t"])
    events = []
    for row in crashes.itertuples():
        sample = next(packet for packet in received if packet["timestamp"] == row.timestamp.strftime("%Y-%m-%d %H:%M:%S"))
        stops = [packet for packet in received if sample["t"] <= packet["t"] <= sample["t"] + 2 and packet["speed_kmh"] <= .01]
        if not stops:
            continue
        events.append({"type": "CRASH", "incident_at": sample["timestamp"], "confirmed_at": stops[0]["timestamp"],
                       "impact_g": float(row.value), "lat": float(row.lat), "lon": float(row.lon),
                       "packet_seq": sample["seq"]})
    if age >= stream["limits"]["lost_after"]:
        at = pd.Timestamp(latest["timestamp"]) + pd.Timedelta(seconds=stream["limits"]["lost_after"])
        events.append({"type": "NO_SIGNAL", "incident_at": at.strftime("%Y-%m-%d %H:%M:%S"),
                       "confirmed_at": at.strftime("%Y-%m-%d %H:%M:%S"), "last_packet_at": latest["timestamp"],
                       "packet_seq": latest["seq"], "lat": latest["lat"], "lon": latest["lon"]})
    return {"latest": latest, "age_sec": age, "received_count": len(received),
            "expected_count": int(cursor - received[0]["t"]) + 1, "events": events}


def register_monitor_action(stream, action, client_id, store):
    """Reconfirm browser events, persist once, and link to a stable FNOL ID."""
    if action.get("trip_id") != stream["trip_id"] or action.get("revision") != stream["revision"]:
        raise ValueError("Сигнал относится к другой поездке или версии данных")
    snapshot = received_snapshot(stream, action.get("received_indices"), action.get("cursor"))
    kind = action.get("kind")
    if kind not in ("CRASH", "NO_SIGNAL", "OPEN_CASE", "RESTORED"):
        raise ValueError("Неизвестный сигнал мониторинга")
    event_type = "CRASH" if kind == "OPEN_CASE" else kind
    if kind == "RESTORED":
        # A recovered packet must follow a gap; a browser cannot simply mark
        # an arbitrary connectivity alert resolved by changing a status string.
        delivered = [stream["samples"][index] for index in action["received_indices"]]
        gaps = [(before, after) for before, after in zip(delivered, delivered[1:])
                if after["t"] - before["t"] >= stream["limits"]["lost_after"]]
        if not gaps or snapshot["age_sec"] > stream["limits"]["stale_after"]:
            raise ValueError("Восстановление связи не подтверждено пакетом")
        before, after = gaps[-1]
        incident_at = (pd.Timestamp(before["timestamp"]) + pd.Timedelta(seconds=stream["limits"]["lost_after"])).strftime("%Y-%m-%d %H:%M:%S")
        event_id = f"{stream['trip_id']}:NO_SIGNAL:{incident_at}"
        previous = store.get("tracker", event_id)
        if previous and previous["payload"].get("status") != "RESOLVED":
            store.save("tracker", event_id, {**previous["payload"], "status": "RESOLVED", "restored_at": after["timestamp"]},
                       "Связь с трекером восстановлена · демо", "Диспетчер трекера · демо", expected_version=previous["version"])
        return {"event_id": event_id, "type": "RESTORED", "created": False}
    candidates = [event for event in snapshot["events"] if event["type"] == event_type]
    if action.get("incident_at"):
        candidates = [event for event in candidates if event["incident_at"] == action["incident_at"]]
    if not candidates:
        raise ValueError("Сигнал не подтверждён принятыми пакетами")
    event = candidates[0]
    event_id = f"{stream['trip_id']}:{event_type}:{event['incident_at']}"
    payload = {**event, "trip_id": stream["trip_id"], "client_id": client_id, "source": "demo_tracker_stream",
               "revision": stream["revision"], "status": "NEW", "case_id": f"FNOL-{stream['trip_id']}" if event_type == "CRASH" else None}
    previous = store.get("tracker", event_id)
    if previous and previous["payload"].get("revision") != stream["revision"]:
        raise ValueError("Исходные данные ранее зарегистрированного сигнала изменились; нужна сверка")
    if not previous:
        store.save("tracker", event_id, payload, f"Подтверждён сигнал: {ALERT_NAMES[event_type]} · демо", "Диспетчер трекера · демо", expected_version=0)
    if event_type == "CRASH":
        # This snapshot is written only on confirmed events/user actions, not
        # on each UI frame. It makes unseen future packets unavailable to a
        # newly created operational case, even though the archive is loaded.
        old_snapshot = store.get("tracker", f"snapshot:{stream['trip_id']}")
        old_window = old_snapshot["payload"] if old_snapshot else {}
        # Replaying an earlier moment must not erase already received evidence.
        indices = sorted(set(action["received_indices"]) | set(old_window.get("received_indices", [])))
        cursor = max(action["cursor"], old_window.get("cursor", 0))
        store.save("tracker", f"snapshot:{stream['trip_id']}",
                   {"type": "SNAPSHOT", "trip_id": stream["trip_id"], "revision": stream["revision"],
                    "received_indices": indices, "cursor": cursor},
                   "Обновлено окно принятых пакетов · демо", "Диспетчер трекера · демо",
                   expected_version=old_snapshot["version"] if old_snapshot else 0)
    return {"event_id": event_id, "type": event_type, "created": previous is None, "payload": payload}
