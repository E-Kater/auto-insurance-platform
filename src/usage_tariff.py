"""Transparent pay-per-driving-time model for a small insurer demo."""

import numpy as np
import pandas as pd


MONTHLY_ACCESS_RUB = 249.0
BASE_RATE_PER_MINUTE_RUB = 1.8
MIN_MOVING_SPEED_KMH = 3.0
STOP_GRACE_SECONDS = 180
NIGHT_FACTOR = 1.15
HOURLY_ACCESS_RUB = 149.0
HOURLY_RATE_RUB = 49.0
RISK_FACTORS = ((30, 0.9), (60, 1.0), (80, 1.2), (101, 1.35))


def risk_factor(risk):
    """Apply a disclosed, capped factor to risk for new trips only."""
    value = float(risk)
    return next(factor for limit, factor in RISK_FACTORS if value < limit)


def _moving_seconds(samples):
    """Count moving intervals, retaining short traffic-light stops as a trip."""
    if samples.empty:
        return 0
    frame = samples.sort_values("timestamp").copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, errors="coerce")
    frame["speed_kmh"] = pd.to_numeric(frame.speed_kmh, errors="coerce")
    frame = frame.dropna(subset=["timestamp", "speed_kmh"])
    if len(frame) < 2:
        return 0
    delta = frame.timestamp.diff().dt.total_seconds().to_numpy()[1:]
    moving = frame.speed_kmh.to_numpy()[1:] >= MIN_MOVING_SPEED_KMH
    # Archived 1 Hz points are trusted only across gaps <= 2 seconds.
    return int(np.where((delta > 0) & (delta <= 2) & moving, delta, 0).sum())


def _trip_minutes(samples):
    """Return verified moving minutes split by the Moscow night window."""
    if samples.empty:
        return 0.0, 0.0
    frame = samples.sort_values("timestamp").copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, errors="coerce")
    frame["speed_kmh"] = pd.to_numeric(frame.speed_kmh, errors="coerce")
    frame = frame.dropna(subset=["timestamp", "speed_kmh"])
    delta = frame.timestamp.diff().dt.total_seconds().to_numpy()[1:]
    moving = frame.speed_kmh.to_numpy()[1:] >= MIN_MOVING_SPEED_KMH
    valid = (delta > 0) & (delta <= 2) & moving
    # Attribute each interval to its endpoint; handles a trip crossing 23:00/06:00.
    night = frame.timestamp.iloc[1:].dt.hour.to_numpy()
    night_mask = (night >= 23) | (night < 6)
    return (float(delta[valid & ~night_mask].sum() / 60),
            float(delta[valid & night_mask].sum() / 60))


def telemetry_quality(samples, start_time, end_time):
    """Measure received 1 Hz coverage and gaps for a billable trip window."""
    start, end = pd.Timestamp(start_time), pd.Timestamp(end_time)
    expected = max(1, int((end - start).total_seconds()) + 1)
    if samples.empty:
        return {"coverage_pct": 0.0, "missing_packets": expected, "long_gaps": 0, "quality": "нет данных"}
    times = pd.to_datetime(samples.timestamp, errors="coerce").dropna().drop_duplicates().sort_values()
    in_trip = times.loc[times.between(start, end)]
    received = len(in_trip)
    missing = max(0, expected - received)
    gaps = int((in_trip.diff().dt.total_seconds().dropna() > 2).sum())
    coverage = min(100.0, received * 100 / expected)
    label = "высокое" if coverage >= 98 and gaps == 0 else "частичное" if coverage >= 90 else "низкое"
    return {"coverage_pct": coverage, "missing_packets": missing, "long_gaps": gaps, "quality": label}


def calculate_usage(clients, policies, trips, telemetry, scores):
    """Calculate an auditable observed-period quote for each client.

    A small monthly access fee pays for continuous coverage availability;
    variable premium uses verified moving minutes. A short sample is compared
    with annual premium prorated over its exact observed calendar days.
    """
    policy_by_client = policies.sort_values([c for c in ("start_date", "policy_id") if c in policies])\
        .drop_duplicates("client_id", keep="last").set_index("client_id")
    score_by_client = scores.set_index("client_id")
    rows = []
    for client in clients.itertuples(index=False):
        cid = client.client_id
        client_trips = trips.loc[trips.client_id.eq(cid)].copy()
        if client_trips.empty or cid not in policy_by_client.index or cid not in score_by_client.index:
            continue
        start = pd.to_datetime(client_trips.start_time).min().normalize()
        end = pd.to_datetime(client_trips.end_time).max().normalize()
        observed_days = max(1, (end - start).days + 1)
        trip_minutes = [_trip_minutes(telemetry.loc[telemetry.trip_id.eq(trip_id)])
                        for trip_id in client_trips.trip_id]
        risk = float(score_by_client.loc[cid, "risk"])
        factor = risk_factor(risk)
        base_minutes = sum(day + night for day, night in trip_minutes)
        # Night minutes have a modest transparent uplift; no retroactive per-event penalty.
        night_minutes = sum(night for _, night in trip_minutes)
        variable = (base_minutes - night_minutes) * BASE_RATE_PER_MINUTE_RUB * factor
        variable += night_minutes * BASE_RATE_PER_MINUTE_RUB * factor * NIGHT_FACTOR
        access = MONTHLY_ACCESS_RUB * observed_days / 30
        total = access + variable
        # Hourly insurance charges only active trip windows, rounded per trip.
        # Short traffic stops remain covered because trip windows come from the trip record.
        billable_hours = sum(max(1, int(np.ceil((pd.Timestamp(trip.end_time) - pd.Timestamp(trip.start_time)).total_seconds() / 3600)))
                             for trip in client_trips.itertuples(index=False))
        night_trip_hours = sum(max(1, int(np.ceil((pd.Timestamp(trip.end_time) - pd.Timestamp(trip.start_time)).total_seconds() / 3600)))
                               for trip in client_trips.itertuples(index=False)
                               if pd.Timestamp(trip.start_time).hour >= 23 or pd.Timestamp(trip.start_time).hour < 6)
        hourly_variable = ((billable_hours - night_trip_hours) * HOURLY_RATE_RUB * factor
                           + night_trip_hours * HOURLY_RATE_RUB * factor * NIGHT_FACTOR)
        hourly_access = HOURLY_ACCESS_RUB * observed_days / 30
        hourly_total = hourly_access + hourly_variable
        typical_trip_minutes = float(np.median([
            (pd.Timestamp(trip.end_time) - pd.Timestamp(trip.start_time)).total_seconds() / 60
            for trip in client_trips.itertuples(index=False)]))
        monthly_trip_frequency = len(client_trips) * 30 / observed_days
        recommended = "почасовой" if hourly_total <= total else "поминутный"
        annual = float(policy_by_client.loc[cid, "premium_rub"])
        benchmark = annual * observed_days / 365
        rows.append({"client_id": cid, "name": client.name, "product": client.product,
                     "risk": risk, "observed_days": observed_days, "trips": len(client_trips),
                     "moving_minutes": base_minutes, "night_minutes": night_minutes,
                     "access_rub": access, "usage_rub": variable, "total_rub": total,
                     "annual_prorated_rub": benchmark, "difference_rub": total - benchmark,
                     "monthly_equivalent_rub": total * 30 / observed_days,
                     "billable_hours": billable_hours, "hourly_access_rub": hourly_access,
                     "hourly_usage_rub": hourly_variable, "hourly_total_rub": hourly_total,
                     "hourly_monthly_equivalent_rub": hourly_total * 30 / observed_days,
                     "typical_trip_minutes": typical_trip_minutes,
                     "monthly_trip_frequency": monthly_trip_frequency,
                     "recommended_usage_plan": recommended,
                     "factor": factor, "period_from": start.date().isoformat(), "period_to": end.date().isoformat()})
    return pd.DataFrame(rows)


def portfolio_opportunity(usage):
    """Return transparent aggregate metrics; never represent forecast revenue."""
    if usage.empty:
        return {"customers": 0, "usage_total": 0., "annual_prorated": 0., "difference": 0., "candidate_count": 0}
    candidates = usage.loc[usage.difference_rub.lt(0)]
    return {"customers": len(usage), "usage_total": float(usage.total_rub.sum()),
            "annual_prorated": float(usage.annual_prorated_rub.sum()),
            "difference": float(usage.difference_rub.sum()), "candidate_count": len(candidates),
            "candidate_ids": candidates.client_id.tolist()}


def portfolio_loss_ratio_scenario(usage, claim_frequency_per_1000, average_claim_rub):
    """Project portfolio loss ratio using explicit annual assumptions.

    The synthetic crash labels are deliberately excluded: they are curated demo
    stories, not a statistically valid frequency sample. Premium is annualized
    per client from that client's observed usage window; expected claims use an
    independently supplied frequency per 1,000 policy-years.
    """
    if usage.empty:
        return {"annual_premium_rub": 0.0, "exposure_policy_years": 0.0,
                "expected_claims_rub": 0.0, "loss_ratio": 0.0}
    if "monthly_equivalent_rub" not in usage:
        raise ValueError("Для годового сценария нужно поле monthly_equivalent_rub")
    annual_premium = float(pd.to_numeric(usage.monthly_equivalent_rub, errors="coerce").fillna(0).sum() * 12)
    exposure = float(len(usage))  # One full policy-year projected per observed customer.
    expected_claims = max(0.0, float(claim_frequency_per_1000)) / 1000 * exposure * max(0.0, float(average_claim_rub))
    return {"annual_premium_rub": annual_premium, "exposure_policy_years": exposure,
            "expected_claims_rub": expected_claims,
            "loss_ratio": expected_claims / annual_premium if annual_premium > 0 else 0.0}


def price_month_scenario(trips_per_month, average_minutes, risk, night_share=0.0):
    """Quote a user-entered month with identical assumptions for both plans."""
    trips = max(0, int(trips_per_month))
    minutes = max(0.0, float(average_minutes))
    share = min(1.0, max(0.0, float(night_share)))
    factor = risk_factor(risk)
    night_multiplier = 1 + share * (NIGHT_FACTOR - 1)
    minute_access = MONTHLY_ACCESS_RUB
    hour_access = HOURLY_ACCESS_RUB
    minute_usage = trips * minutes * BASE_RATE_PER_MINUTE_RUB * factor * night_multiplier
    hours = trips * max(1, int(np.ceil(minutes / 60))) if trips else 0
    hour_usage = hours * HOURLY_RATE_RUB * factor * night_multiplier
    return {"trips": trips, "minutes_per_trip": minutes, "night_share": share,
            "minute_total": minute_access + minute_usage,
            "hourly_total": hour_access + hour_usage,
            "minute_usage": minute_usage, "hourly_usage": hour_usage,
            "billable_hours": hours,
            "recommended": "почасовой" if hour_access + hour_usage <= minute_access + minute_usage else "поминутный",
            "hourly_break_even_minutes": HOURLY_RATE_RUB / BASE_RATE_PER_MINUTE_RUB}
