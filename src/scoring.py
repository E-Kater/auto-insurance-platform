"""Transparent portfolio-relative risk, Russian explanations and product fit.

No learned model or external service is used. Speed statistics come from the
actual 1 Hz telemetry, never from speeding events alone. The optional telemetry
argument allows the application to reuse its cached CSV instead of reading it.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EVENT_FEATURES = {
    "SPEEDING": "n_speeding", "HARD_BRAKING": "n_hard_braking", "HARD_ACCEL": "n_hard_accel",
    "SHARP_TURN": "n_sharp_turn", "NIGHT_DRIVING": "n_night", "CRASH": "n_crash",
}
WEIGHTS = {"n_crash": 40, "n_speeding": 15, "n_hard_braking": 15, "n_night": 10,
           "n_hard_accel": 8, "n_sharp_turn": 7, "max_speed": 5}
FACTOR_NAMES = {
    "n_crash": "ДТП", "n_speeding": "Превышения скорости", "n_hard_braking": "Резкие торможения",
    "n_night": "Ночная езда", "n_hard_accel": "Резкие ускорения", "n_sharp_turn": "Резкие повороты",
    "max_speed": "Максимальная скорость",
}
PORTFOLIO_COLUMNS = ["client_id", "name", "product", "risk", "discount_pct", "loading_pct",
                     "top_factor", "recommended_product", "upsell", "transition_potential",
                     "transition_option", "transition_timing", "transition_reason"]
PRODUCTS = {
    "base": {"name": "Базовый", "factor": 1.0, "deductible_rub": 15000,
             "coverage": "Базовая защита автомобиля", "services": []},
    "premier": {"name": "Премиум", "factor": 1.2, "deductible_rub": 0,
                "coverage": "Расширенная защита автомобиля, помощь на дороге", "services": ["roadside"]},
    "premier_plus": {"name": "Премиум плюс", "factor": 1.35, "deductible_rub": 0,
                     "coverage": "Расширенная защита, ночная помощь, сопровождение при ДТП",
                     "services": ["roadside", "claims_support", "night_assistance"]},
}
SERVICES = {
    "coaching": {"name": "Разбор стиля вождения", "annual_price_rub": 0,
                 "description": "Разбор резких манёвров и персональные упражнения; повторная оценка через 3 месяца."},
    "roadside": {"name": "Помощь на дороге", "annual_price_rub": 1800,
                 "description": "Техническая помощь и организация эвакуации."},
    "claims_support": {"name": "Сопровождение при ДТП", "annual_price_rub": 2400,
                       "description": "Помощь с оформлением документов и обращением по страховому случаю."},
    "night_assistance": {"name": "Ночная помощь", "annual_price_rub": 1200,
                         "description": "Круглосуточная связь со специалистом и организация помощи в ночных поездках."},
}


def _require(frame, columns, name):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{name}: отсутствуют поля {', '.join(sorted(missing))}")


@lru_cache(maxsize=2)
def _local_telemetry(path, modified_ns):
    """The file mtime invalidates local reads; callers never mutate this frame."""
    return pd.read_csv(path, usecols=["trip_id", "speed_kmh"], encoding="utf-8")


def _telemetry_or_local(telemetry):
    if telemetry is not None:
        return telemetry
    path = ROOT / "data" / "telemetry.csv"
    try:
        return _local_telemetry(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError):
        return pd.DataFrame(columns=["trip_id", "speed_kmh"])


def build_feature_table(events_df, trips_df, client_ids=None, *, telemetry_df=None):
    """Build all client rows and attach shared min-max context in DataFrame.attrs.

    Both each weighted feature and the weighted sum are scaled over the same
    full cohort. Constant features contribute zero. A missing speed statistic
    is NaN, excluded from bounds and contributes zero, not an invented speed.
    Crash trip flags back up missing event labels without double-counting them.
    """
    _require(trips_df, ["trip_id", "client_id", "weather"], "Поездки")
    _require(events_df, ["trip_id", "event_type"], "События")
    if trips_df.trip_id.duplicated().any():
        raise ValueError("Поездки: trip_id должен быть уникальным")
    ids = list(dict.fromkeys(trips_df.client_id.tolist() if client_ids is None else list(client_ids)))
    rows = pd.DataFrame({"client_id": ids}).set_index("client_id")
    joined = events_df.merge(trips_df[["trip_id", "client_id"]], on="trip_id", how="inner", validate="many_to_one")
    for event_type, feature in EVENT_FEATURES.items():
        counts = joined.loc[joined.event_type.eq(event_type)].groupby("client_id").size()
        rows[feature] = counts.reindex(ids, fill_value=0).astype(int)
    rows["n_trips"] = trips_df.groupby("client_id").size().reindex(ids, fill_value=0).astype(int)
    rows["n_rain_trips"] = trips_df.loc[trips_df.weather.eq("дождь")].groupby("client_id").size().reindex(ids, fill_value=0).astype(int)
    if "has_crash" in trips_df:
        crash = trips_df.has_crash.astype("string").str.lower().eq("true")
        crash_counts = trips_df.loc[crash].groupby("client_id").size().reindex(ids, fill_value=0)
        rows["n_crash"] = np.maximum(rows["n_crash"], crash_counts).astype(int)
    telemetry = _telemetry_or_local(telemetry_df)
    _require(telemetry, ["trip_id", "speed_kmh"], "Телеметрия")
    speeds = telemetry[["trip_id", "speed_kmh"]].copy()
    speeds["speed_kmh"] = pd.to_numeric(speeds.speed_kmh, errors="coerce")
    speeds = speeds.loc[np.isfinite(speeds.speed_kmh) & speeds.speed_kmh.ge(0)]
    speeds = speeds.merge(trips_df[["trip_id", "client_id"]], on="trip_id", how="inner", validate="many_to_one")
    stats = speeds.groupby("client_id").speed_kmh.agg(max_speed="max", mean_speed="mean")
    rows = rows.join(stats).reset_index()
    values = rows[list(WEIGHTS)].astype(float)
    lower, upper = values.min().fillna(0), values.max().fillna(0)
    scaled = ((values - lower) / (upper - lower).replace(0, 1)).fillna(0).clip(0, 1)
    raw = scaled.mul(pd.Series(WEIGHTS)).sum(axis=1)
    rows.attrs["normalization"] = {"min": lower.to_dict(), "max": upper.to_dict(),
                                    "raw_min": float(raw.min()) if len(raw) else 0.0,
                                    "raw_max": float(raw.max()) if len(raw) else 0.0,
                                    "n_clients": len(ids)}
    return rows


def build_features(events_df, trips_df, client_id, *, telemetry_df=None) -> pd.DataFrame:
    """Return one client row, retaining normalization over all clients in trips.

    Call score_client(result.iloc[0]); pandas preserves the normalization attrs.
    All clients, not the selected product filter or selected trip, form the cohort.
    """
    ids = list(dict.fromkeys([*trips_df.client_id.tolist(), client_id]))
    table = build_feature_table(events_df, trips_df, ids, telemetry_df=telemetry_df)
    return table.loc[table.client_id.eq(client_id)].reset_index(drop=True).copy()


def score_client(features_row) -> dict:
    """Compute an additive, portfolio-relative index using exactly the weights.

    z_j=(x_j-min_j)/(max_j-min_j), raw=sum(weight_j*z_j).
    risk=100*(raw-min_raw)/(max_raw-min_raw). Constant ranges become zero.
    Final points are allocated proportionally to weighted terms so contributions
    always sum to risk, even if min_raw is nonzero. No client-specific offsets.
    """
    context = getattr(features_row, "attrs", {}).get("normalization")
    if context is None and isinstance(features_row, dict):
        context = features_row.get("_normalization")
    if context is None:
        raise ValueError("Для нормализации нужен ряд из build_features() или build_feature_table()")
    terms = {}
    for feature, weight in WEIGHTS.items():
        value = float(features_row.get(feature, 0))
        lower, upper = context["min"][feature], context["max"][feature]
        normalized = np.clip((value - lower) / (upper - lower), 0, 1) if upper > lower and np.isfinite(value) else 0.0
        terms[feature] = float(weight * normalized)
    raw = sum(terms.values())
    span = context["raw_max"] - context["raw_min"]
    risk = float(np.clip(100 * (raw - context["raw_min"]) / span, 0, 100)) if span > 0 else 0.0
    contributions = {feature: value / raw * risk if raw else 0.0 for feature, value in terms.items()}
    # Discounts and loadings are continuous at the risk boundaries 30 and 60.
    discount = -15 * (30 - risk) / 30 if risk < 30 else 0.0
    loading = 25 * (risk - 60) / 40 if risk > 60 else 0.0
    return {"risk": risk, "discount_pct": float(discount), "loading_pct": float(loading), "contributions": contributions}


def _plural(number, forms):
    number = abs(int(number))
    return forms[2] if 11 <= number % 100 <= 14 else forms[0] if number % 10 == 1 else forms[1] if 2 <= number % 10 <= 4 else forms[2]


def explain(features_row, contributions) -> str:
    """Explain the three largest positive contributions in Russian, in points."""
    forms = {"n_speeding": ("превышения скорости", "превышений скорости", "превышений скорости"),
             "n_hard_braking": ("резкого торможения", "резких торможений", "резких торможений"),
             "n_hard_accel": ("резкого ускорения", "резких ускорений", "резких ускорений"),
             "n_sharp_turn": ("резкого поворота", "резких поворотов", "резких поворотов"),
             "n_night": ("эпизода ночной езды", "эпизодов ночной езды", "эпизодов ночной езды")}
    positive = sorted(((name, points) for name, points in contributions.items() if points > 1e-9), key=lambda item: -item[1])[:3]
    if not positive:
        if features_row.get("n_trips", 0) == 0:
            return "Поездок пока нет. Оценка предварительная: для выводов нужны данные вождения."
        if features_row.get("n_crash", 0):
            return "В относительной шкале портфеля вклад равен нулю, но зафиксировано ДТП. Сначала необходим разбор происшествия."
        if sum(int(features_row.get(name, 0)) for name in EVENT_FEATURES.values()):
            return "Оценка минимальная относительно этого портфеля, хотя события зарегистрированы. Нулевой относительный вклад не означает отсутствия опасных манёвров."
        return "Вождение аккуратное: опасные события не дали вклада в риск. Оценка относительная и основана на доступных поездках."
    sentences = []
    for name, points in positive:
        if name == "max_speed":
            speed = f"{features_row['max_speed']:.1f}".replace(".", ",")
            cause = f"максимальной скорости {speed} км/ч"
        elif name == "n_crash":
            cause = f"ДТП ({int(features_row[name])})"
        else:
            count = int(features_row[name])
            cause = f"{count} {_plural(count, forms[name])}"
        value = f"{points:.1f}".replace(".", ",")
        sentences.append(f"Риск +{value} пункта из-за {cause}.")
    return " ".join(sentences)


def recommend_product(features_row, score_result, client_row, policy_row) -> dict:
    """Recommend a package or targeted service, rather than selling on risk alone.

    With few trips, low risk plus observed events leads to keeping base; this
    avoids pushing an upgrade to C002. High-risk drivers receive free coaching.
    An accident triggers a future-renewal review, not retroactive new coverage.
    Confidence is a data-volume heuristic, not a probability of claim accuracy.
    """
    risk, current = score_result["risk"], client_row["product"]
    trips = int(features_row.get("n_trips", 0))
    crash, night = int(features_row.get("n_crash", 0)), int(features_row.get("n_night", 0))
    n_events = sum(int(features_row.get(name, 0)) for name in EVENT_FEATURES.values())
    target, upsell, addons = current, False, []
    # Actual accidents outrank the relative risk index, including a zero index.
    if crash:
        target = "premier_plus"
        reason = (f"Зафиксировано ДТП ({crash}): сначала нужен разбор случая и помощь с оформлением. "
                  "При будущем продлении можно сравнить premier_plus с сопровождением при ДТП и нулевой франшизой; "
                  "расширение относится к будущему периоду страхования.")
        effect = "Сопровождение при ДТП и проверка расширенного пакета на продление; действующий полис не меняется."
        addons = ["coaching", "claims_support"]
        # A post-crash service recommendation is not counted as a sales lead.
    elif not trips:
        reason = "Поездок пока нет, поэтому данных для выбора нового пакета недостаточно. Сохраняем текущий продукт до накопления истории."
        effect = "Текущий пакет и стоимость сохраняются; платные услуги не предлагаются автоматически."
    elif risk > 60:
        target = current
        causes = []
        if features_row.get("n_speeding", 0):
            causes.append(f"превышениями скорости ({int(features_row['n_speeding'])})")
        if night:
            causes.append(f"ночной ездой ({night} эпиз.)")
        if not causes:
            maneuvers = sum(int(features_row.get(name, 0)) for name in ("n_hard_braking", "n_hard_accel", "n_sharp_turn"))
            causes.append(f"резкими манёврами ({maneuvers})" if maneuvers else
                          f"максимальной скоростью {float(features_row.get('max_speed', 0)):.1f} км/ч")
        reason = (f"Повышенный риск связан с {' и '.join(causes)}. Сохраняем {current}: сначала бесплатный разбор вождения "
                  "и повторная оценка через 3 месяца, а не увеличение стоимости пакета.")
        effect = "Персональный разбор опасных манёвров и контроль прогресса без платы за услугу."
        addons = ["coaching"]
        if night:
            addons.append("night_assistance")
    elif risk >= 30 or (n_events > 0 and trips < 5):
        # Short history is insufficient reason for upgrading a functioning policy.
        reason = (f"Текущий {current} сохраняем: данные не показывают убедительной потребности в более дорогом пакете. "
                  "Предлагаем бесплатный разбор вождения в приложении и пересмотр через 3 месяца.")
        effect = "Без обязательного перехода или платных допуслуг; повторная оценка после накопления поездок."
        if current == "base" and policy_row.get("deductible_rub") is not None:
            effect += f" Текущая франшиза: {float(policy_row['deductible_rub']):,.0f} ₽."
        addons = ["coaching"]
    else:
        # A clean low-risk history creates an optional service/coverage upgrade.
        target = "premier" if current == "base" else "premier_plus"
        upsell = target != current
        reason = ("Аккуратное вождение и низкий риск позволяют рассмотреть расширенный сервис. "
                  + ("В premier доступны помощь на дороге и нулевая франшиза." if target == "premier" else
                     "В premier_plus добавлены ночная помощь и сопровождение при ДТП, франшиза остаётся нулевой.")
                  + " Переход добровольный; при короткой истории рекомендация предварительная.")
        effect = "Расширенный сервис и франшиза 0 ₽; сравнение стоимости перед добровольным переходом."
    confidence = .9 if trips >= 10 else .6 if trips >= 5 else .3
    # Do not charge twice for assistance already included in the existing package.
    included = set(PRODUCTS.get(current, {}).get("services", []))
    suggested = [{"id": service, **SERVICES[service], "included": service in included} for service in addons]
    optional = [{"id": service, **SERVICES[service]} for service in ("roadside", "claims_support", "night_assistance")
                if service not in included and service not in addons]
    # Potential describes a need worth discussing, independently of whether
    # a sales offer is appropriate now. A free service or a generic catalogue
    # option alone is not evidence of a paid transition opportunity.
    upgrade = PRODUCTS.get(target, {}).get("factor", 0) > PRODUCTS.get(current, {}).get("factor", 0)
    paid_services = [service for service in suggested if not service["included"] and service["annual_price_rub"] > 0]
    potential = upgrade or bool(paid_services)
    if upgrade:
        transition_option = target
        transition_timing = "При продлении, после разбора ДТП" if crash else "По согласованию с клиентом"
        transition_reason = ("Есть потребность в сопровождении и расширенной защите на будущий период; сначала урегулирование ДТП."
                             if crash else "Рекомендован более широкий пакет услуг; стоимость и состав нужно согласовать с клиентом.")
    elif paid_services:
        transition_option = ", ".join(service["name"] for service in paid_services)
        transition_timing = "После консультации, по желанию"
        transition_reason = "В поездках есть ночная езда; подходящая услуга не включена в текущий пакет."
    else:
        transition_option = "Без платного перехода"
        transition_timing = "Повторная оценка через 3 месяца" if trips else "После накопления поездок"
        transition_reason = "Рекомендован только бесплатный разбор вождения или сохранение пакета; платная потребность не подтверждена."
    return {"recommended_product": target, "reason": reason, "upsell": bool(upsell),
            "expected_effect": effect, "confidence": confidence, "recommended_services": suggested,
            "optional_services": optional, "transition_potential": bool(potential),
            "transition_option": transition_option, "transition_timing": transition_timing,
            "transition_reason": transition_reason}


def score_portfolio(clients_df, events_df, trips_df, *, telemetry_df=None) -> pd.DataFrame:
    """Score all clients against one common cohort, without product-filter drift."""
    _require(clients_df, ["client_id", "name", "product"], "Клиенты")
    if clients_df.client_id.duplicated().any():
        raise ValueError("Клиенты: client_id должен быть уникальным")
    features = build_feature_table(events_df, trips_df, clients_df.client_id, telemetry_df=telemetry_df)
    records = []
    for client in clients_df.to_dict("records"):
        row = features.loc[features.client_id.eq(client["client_id"])].iloc[0]
        score = score_client(row)
        recommendation = recommend_product(row, score, client, {})
        top = max(score["contributions"], key=score["contributions"].get)
        records.append({**{name: client[name] for name in ("client_id", "name", "product")},
                        **{name: score[name] for name in ("risk", "discount_pct", "loading_pct")},
                        "top_factor": FACTOR_NAMES[top] if score["contributions"][top] > 0 else "Нет опасных событий",
                        **{name: recommendation[name] for name in ("recommended_product", "upsell", "transition_potential",
                                                                  "transition_option", "transition_timing", "transition_reason")}})
    return pd.DataFrame(records, columns=PORTFOLIO_COLUMNS)


def quote_transition(client_row, policy_row, score_result, target, service_ids=()):
    """Return a numeric quote shared by simulation and the renewal assistant.

    Existing premium is the anchor; a relative package factor and the risk
    adjustment are applied once. Included services never add another charge.
    No purchase, underwriting decision or change to a real policy is performed.
    """
    current = client_row["product"]
    if current not in PRODUCTS or target not in PRODUCTS:
        raise ValueError("Неизвестный страховой пакет")
    unknown = set(service_ids) - set(SERVICES)
    if unknown:
        raise ValueError(f"Неизвестные услуги: {', '.join(sorted(unknown))}")
    premium = float(policy_row["premium_rub"])
    if not np.isfinite(premium) or premium < 0:
        raise ValueError("Премия должна быть конечным неотрицательным числом")
    factor = PRODUCTS[target]["factor"] / PRODUCTS[current]["factor"]
    risk_factor = 1 + (score_result["discount_pct"] + score_result["loading_pct"]) / 100
    included = set(PRODUCTS[target]["services"])
    paid = sum(SERVICES[key]["annual_price_rub"] for key in set(service_ids) - included)
    future = premium * factor * risk_factor + paid
    deductible = float(policy_row["deductible_rub"]) if current == target else PRODUCTS[target]["deductible_rub"]
    return {"product": target, "premium_rub": round(future, 2), "deductible_rub": round(deductible, 2),
            "coverage": PRODUCTS[target]["coverage"], "service_cost_rub": paid,
            "package_factor": factor, "risk_factor": risk_factor, "services": list(dict.fromkeys(service_ids))}


def simulate_transition(client_row, policy_row, score_result, target, service_ids=()):
    """Compare current policy and a voluntary future renewal, without purchases."""
    quote = quote_transition(client_row, policy_row, score_result, target, service_ids)
    current, premium = client_row["product"], float(policy_row["premium_rub"])
    money = lambda value: f"{value:,.0f} ₽".replace(",", " ")
    return pd.DataFrame({"Параметр": ["Продукт", "Годовая премия", "Франшиза", "Покрытие", "Допуслуги"],
                         "Было": [current, money(premium), money(float(policy_row['deductible_rub'])),
                                  PRODUCTS[current]["coverage"], "Включены в текущий пакет"],
                         "Станет": [target, money(quote["premium_rub"]), money(quote["deductible_rub"]), quote["coverage"],
                                    ", ".join(SERVICES[key]["name"] for key in service_ids) or "Без отдельных услуг"]})


if __name__ == "__main__":
    clients = pd.read_csv(ROOT / "data/clients.csv")
    trips = pd.read_csv(ROOT / "data/trips.csv")
    events = pd.read_csv(ROOT / "data/events.csv")
    policies = pd.read_csv(ROOT / "data/policies.csv").set_index("client_id")
    print(score_portfolio(clients, events, trips).round(2).to_string(index=False))
    for client_id in ("C003", "C001", "C002", "C004", "C005"):
        feature = build_features(events, trips, client_id).iloc[0]
        result = score_client(feature)
        client = clients.loc[clients.client_id.eq(client_id)].iloc[0]
        recommendation = recommend_product(feature, result, client, policies.loc[client_id])
        print(f"\n{client_id}: {explain(feature, result['contributions'])}")
        print(recommendation["reason"])
