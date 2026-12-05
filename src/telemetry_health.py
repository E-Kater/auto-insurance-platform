"""Fleet level diagnostics for archived tracker telemetry."""

import numpy as np
import pandas as pd


SENSOR_COLUMNS = ["lat", "lon", "speed_kmh", "accel_x", "accel_y", "accel_z", "gyro_z"]


def build_telemetry_health(trips: pd.DataFrame, telemetry: pd.DataFrame) -> pd.DataFrame:
    """Return one transparent quality summary per trip using received samples.

    Completeness is measured against the trip's one-second timeline. Duplicate
    timestamps, missing intervals, invalid sensor values and implausible GPS
    jumps are reported independently so an operator can see why a trip is flagged.
    """
    columns = ["trip_id", "client_id", "start_time", "completeness_pct", "samples", "expected_samples",
               "duplicates", "gaps_over_2s", "max_gap_sec", "invalid_samples", "gps_jumps", "status", "issues"]
    if trips.empty:
        return pd.DataFrame(columns=columns)
    required = {"trip_id", "timestamp", *SENSOR_COLUMNS}
    if telemetry.empty or not required.issubset(telemetry.columns):
        result = trips[["trip_id", "client_id", "start_time"]].copy()
        result["completeness_pct"] = 0.0
        result["samples"] = result["expected_samples"] = result["duplicates"] = 0
        result["gaps_over_2s"] = result["max_gap_sec"] = result["invalid_samples"] = result["gps_jumps"] = 0
        result["status"] = "Низкое"
        result["issues"] = "Телеметрия отсутствует или схема неполная"
        return result[columns]

    received = telemetry.loc[telemetry.trip_id.isin(trips.trip_id)].copy()
    received["timestamp"] = pd.to_datetime(received.timestamp, errors="coerce")
    received[SENSOR_COLUMNS] = received[SENSOR_COLUMNS].apply(pd.to_numeric, errors="coerce")
    groups = {key: group.sort_values("timestamp") for key, group in received.groupby("trip_id", sort=False)}
    rows = []
    for trip in trips.itertuples(index=False):
        start, end = pd.Timestamp(trip.start_time), pd.Timestamp(trip.end_time)
        expected = max(1, int((end - start).total_seconds()) + 1)
        raw = groups.get(trip.trip_id)
        if raw is None:
            raw = received.iloc[0:0]
        unique = raw.drop_duplicates("timestamp")
        times = unique.timestamp.dropna()
        diffs = times.diff().dt.total_seconds().dropna()
        valid_mask = np.isfinite(raw[SENSOR_COLUMNS].to_numpy(dtype=float)).all(axis=1)
        invalid = int((~valid_mask).sum())
        coordinate_ok = raw.lat.between(55.60, 55.90) & raw.lon.between(37.40, 37.85)
        speed_ok = raw.speed_kmh.between(0, 220)
        invalid += int((~(coordinate_ok & speed_ok)).sum())
        # A jump over 55 m/s between adjacent seconds is implausible for a car.
        gps_jumps = 0
        gps = unique.loc[unique.lat.notna() & unique.lon.notna()].copy()
        if len(gps) > 1:
            lat, lon = np.radians(gps.lat.to_numpy()), np.radians(gps.lon.to_numpy())
            dlat, dlon = np.diff(lat), np.diff(lon)
            hav = 2 * 6371000 * np.arcsin(np.sqrt(np.clip(np.sin(dlat / 2) ** 2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2) ** 2, 0, 1)))
            gps_seconds = gps.timestamp.diff().dt.total_seconds().to_numpy()[1:]
            valid_seconds = gps_seconds > 0
            gps_jumps = int(((hav[valid_seconds] / gps_seconds[valid_seconds]) > 55).sum())
        coverage = min(100.0, len(times) / expected * 100)
        gaps = int((diffs > 2).sum())
        max_gap = float(diffs.max()) if not diffs.empty else 0.0
        duplicates = len(raw) - raw.timestamp.nunique(dropna=True)
        issues = []
        if coverage < 90: issues.append("полнота ниже 90%")
        elif coverage < 98: issues.append("есть пропуски пакетов")
        if duplicates: issues.append(f"дубликаты: {duplicates}")
        if gaps: issues.append(f"разрывы свыше 2 с: {gaps}")
        if invalid: issues.append(f"некорректные показания: {invalid}")
        if gps_jumps: issues.append(f"скачки GPS: {gps_jumps}")
        status = "Низкое" if coverage < 90 or invalid or gps_jumps else "Проверить" if issues else "Хорошее"
        rows.append({"trip_id": trip.trip_id, "client_id": trip.client_id, "start_time": start,
                     "completeness_pct": coverage, "samples": len(times), "expected_samples": expected,
                     "duplicates": duplicates, "gaps_over_2s": gaps, "max_gap_sec": max_gap,
                     "invalid_samples": invalid, "gps_jumps": gps_jumps, "status": status,
                     "issues": "; ".join(issues) if issues else "Замечаний нет"})
    return pd.DataFrame(rows, columns=columns)
