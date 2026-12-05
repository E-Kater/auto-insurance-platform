"""Explainable, descriptive driving-style profiles for the scoring demo."""

import pandas as pd


def classify_driver(client, trips, events, risk):
    """Classify observed patterns without inferring an occupation or identity."""
    client_id = client["client_id"]
    own_trips = trips.loc[trips.client_id.eq(client_id)].copy()
    own_events = events.loc[events.trip_id.isin(own_trips.trip_id)]
    count = len(own_trips)
    if not count:
        return {"profile": "Недостаточно данных", "confidence": 0.1,
                "evidence": ["В истории нет поездок"], "traits": []}

    durations = (pd.to_datetime(own_trips.end_time) - pd.to_datetime(own_trips.start_time)).dt.total_seconds() / 60
    median_minutes = float(durations.median())
    night = pd.to_datetime(own_trips.start_time).dt.hour.ge(23) | pd.to_datetime(own_trips.start_time).dt.hour.lt(6)
    night_share = float(night.mean())
    harsh = own_events.event_type.isin(["HARD_BRAKING", "HARD_ACCEL", "SHARP_TURN"]).sum()
    harsh_per_trip = float(harsh / count)
    crash = own_events.event_type.eq("CRASH").sum()
    experience = int(client.get("driving_experience_years", 0))

    evidence = [f"{count} поездки в истории; типичная длительность — {median_minutes:.0f} мин."]
    traits = []
    if night_share >= .5:
        traits.append("Ночной режим")
    if harsh_per_trip >= 2:
        traits.append("Частые резкие манёвры")
    if night_share >= .5:
        evidence.append(f"{night_share:.0%} поездок начались в ночное время")
    if harsh:
        evidence.append(f"{harsh} резких манёвра на {count} поездок")
    if crash:
        evidence.append(f"В истории отмечено ДТП: {crash}")

    # Prefer factual risk evidence, then specific usage patterns, then driving experience.
    if crash:
        profile = "История с ДТП"
        strength = .9
    elif risk >= 65 or harsh_per_trip >= 3:
        profile = "Динамичный стиль"
        strength = min(.9, .55 + harsh_per_trip * .08 + float(risk >= 65) * .1)
    elif experience <= 3 and harsh_per_trip >= 1:
        profile = "Начинающий водитель"
        strength = .75
        evidence.append(f"Стаж вождения — {experience} года")
    elif night_share >= .5:
        profile = "Преимущественно ночные поездки"
        strength = .65 + night_share * .2
    elif count >= 3 and median_minutes <= 15:
        profile = "Частые короткие поездки"
        strength = .65
        traits.append("Режим похож на интенсивное городское использование, но не подтверждает работу в такси")
    elif risk < 30 and harsh_per_trip < 1:
        profile = "Спокойный стиль"
        strength = .75
        evidence.append(f"Низкий портфельный индекс риска — {risk:.1f}/100")
    else:
        profile = "Смешанный городской стиль"
        strength = .45
        evidence.append(f"Индекс риска — {risk:.1f}/100; выраженного отдельного паттерна нет")

    # Three trips are not enough for a strong personalized claim.
    sample_factor = .5 if count < 5 else .7 if count < 10 else 1.0
    confidence = min(.95, strength * sample_factor)
    if count < 5:
        evidence.append("Короткая история снижает уверенность; для устойчивого профиля нужно больше наблюдений")
    return {"profile": profile, "confidence": confidence, "evidence": evidence,
            "traits": list(dict.fromkeys(traits)), "trips": count,
            "median_trip_minutes": median_minutes, "night_trip_share": night_share,
            "harsh_events_per_trip": harsh_per_trip}
