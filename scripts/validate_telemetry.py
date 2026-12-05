"""Audit telemetry against independent source OSM edges and sensor invariants.

Run offline: python scripts/validate_telemetry.py
Optionally add --before /path/to/old/csvs --report data/route_audit.json
and --check-reproducible. Existing CSV files are never modified by this audit.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from road_routes import ROAD_DATA, ROUTES, Route
from generate_telemetry import DATE_FORMAT, GRAVITY, generate_trip
from demo_scenarios import CRASH_SCENARIOS


def check_source_topology():
    """Every route segment must be an original OSM edge in an allowed direction."""
    for name, route in ROUTES.items():
        nodes = route["node_ids"]
        assert len(nodes) == len(route["edge_way_ids"]) + 1, name
        assert len(set(nodes)) == len(nodes) - int(route["closed"]), f"Лишняя петля: {name}"
        for a, b, way_id in zip(nodes, nodes[1:], route["edge_way_ids"]):
            way = ROAD_DATA["source_ways"][str(way_id)]
            tags = way["tags"]
            forward = set(zip(way["nodes"], way["nodes"][1:]))
            reverse_only = tags.get("oneway") == "-1"
            directed = tags.get("oneway") in ("yes", "1", "true", "-1")
            directed |= (tags.get("oneway") not in ("no", "0", "false")
                         and (tags["highway"] == "motorway" or tags.get("junction") == "roundabout"))
            allowed = (b, a) in forward if reverse_only else (a, b) in forward
            if not directed:
                allowed |= (b, a) in forward
            assert allowed, f"Срез или встречное направление: {name}, way/{way_id}, {a}→{b}"
            assert all(tags.get(key) not in ("no", "private") for key in ("access", "vehicle", "motor_vehicle"))


def route_metrics(frame, route):
    """Distances are to the selected carriageway geometry, not asphalt edges."""
    error = route.deviation_m(frame[["lat", "lon"]].to_numpy())
    return {"samples": len(frame), "max_distance_to_route_m": round(float(error.max()), 4),
            "samples_more_than_30m_from_route": int((error > 30).sum())}


def audit(before=None, check_reproducible=False):
    check_source_topology()
    trips = pd.read_csv(ROOT / "data/trips.csv", parse_dates=["start_time", "end_time"])
    telemetry = pd.read_csv(ROOT / "data/telemetry.csv", parse_dates=["timestamp"])
    events = pd.read_csv(ROOT / "data/events.csv", parse_dates=["timestamp"])
    assert not telemetry.isna().any().any() and not events.isna().any().any()
    assert not telemetry.duplicated(["trip_id", "timestamp"]).any()
    clients = pd.read_csv(ROOT / "data/clients.csv")
    policies = pd.read_csv(ROOT / "data/policies.csv")
    assert len(trips) == len(clients) * 3 and trips.groupby("client_id").size().eq(3).all()
    assert set(trips.client_id) == set(clients.client_id) == set(policies.client_id)
    assert set(trips.policy_id) == set(policies.policy_id)
    assert np.isfinite(telemetry.select_dtypes("number")).all().all()
    assert telemetry["speed_kmh"].ge(0).all()
    assert set(telemetry.trip_id) == set(trips.trip_id)
    baseline = pd.read_csv(before / "telemetry.csv") if before else None
    result = {"source": ROAD_DATA["source"], "trips": [], "checks": {}}
    for trip in trips.itertuples():
        frame = telemetry.loc[telemetry.trip_id.eq(trip.trip_id)].reset_index(drop=True)
        assert len(frame) == int((trip.end_time - trip.start_time).total_seconds()) + 1
        assert frame.timestamp.iloc[0] == trip.start_time and frame.timestamp.iloc[-1] == trip.end_time
        assert frame.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all()
        np.testing.assert_allclose(frame.speed_kmh.diff().fillna(0) / (3.6 * GRAVITY), frame.accel_x, atol=1e-6)
        route = Route(trip.route_name)
        coordinates = frame[["lat", "lon"]].to_numpy()
        offsets, error = route.locate(coordinates)
        assert error.max() < .02, f"Точка вне проезжей части: {trip.trip_id}"
        progress = np.diff(offsets)
        if route.closed:
            progress[progress < -route.length / 2] += route.length
        assert progress.min() > -.03, f"Движение задом/против потока: {trip.trip_id}"
        expected = (frame.speed_kmh.to_numpy()[1:] + frame.speed_kmh.to_numpy()[:-1]) / 7.2
        assert np.abs(progress - expected).max() < .04, f"Скорость не совпадает с перемещением: {trip.trip_id}"
        midpoints = (coordinates[1:] + coordinates[:-1]) / 2
        chord_error = route.deviation_m(midpoints).max()
        assert chord_error < 5, f"Отрисовка срезает поворот: {trip.trip_id}"
        entry = {"trip_id": trip.trip_id, "client_id": trip.client_id, "route_name": trip.route_name,
                 "after": route_metrics(frame, route), "max_midpoint_deviation_m": round(float(chord_error), 4)}
        if baseline is not None and baseline.trip_id.eq(trip.trip_id).any():
            entry["before"] = route_metrics(baseline.loc[baseline.trip_id.eq(trip.trip_id)], route)
        result["trips"].append(entry)
    joined = events.merge(telemetry, on=["trip_id", "timestamp"], how="left", suffixes=("_event", "_sensor"), validate="many_to_one")
    assert len(joined) == len(events) and joined["speed_kmh"].notna().all()
    assert joined.lat_event.eq(joined.lat_sensor).all() and joined.lon_event.eq(joined.lon_sensor).all()
    for event in joined.itertuples():
        if event.event_type == "SPEEDING":
            assert event.speed_kmh > 120 and event.value == event.speed_kmh
            assert event.severity == ("high" if event.value > 140 else "medium")
        elif event.event_type == "HARD_BRAKING":
            assert event.accel_x < -.4 and event.value == event.accel_x
            assert event.severity == ("high" if event.value < -.6 else "medium")
        elif event.event_type == "HARD_ACCEL":
            assert event.accel_x > .35 and event.value == event.accel_x
        elif event.event_type == "SHARP_TURN":
            assert abs(event.gyro_z) > .3 and event.value == event.gyro_z
        elif event.event_type == "NIGHT_DRIVING":
            assert event.timestamp.hour >= 23 or event.timestamp.hour < 6
        elif event.event_type == "CRASH":
            assert event.accel_z > 3 and event.speed_kmh == 0 and event.severity == "high"
        else:
            raise AssertionError(f"Неизвестный тип события: {event.event_type}")
    crash = events.loc[events.event_type.eq("CRASH")]
    assert len(crash) == len(CRASH_SCENARIOS) and set(crash.trip_id) == set(CRASH_SCENARIOS)
    assert set(trips.loc[trips.has_crash, "trip_id"]) == set(CRASH_SCENARIOS)
    for event in crash.itertuples():
        scenario = CRASH_SCENARIOS[event.trip_id]
        assert event.timestamp == pd.Timestamp(scenario.start_time) + pd.Timedelta(seconds=scenario.after_seconds)
        assert event.value == scenario.impact_g
        post = telemetry.loc[telemetry.trip_id.eq(event.trip_id) & telemetry.timestamp.ge(event.timestamp)]
        assert post.speed_kmh.eq(0).all() and post.lat.nunique() == post.lon.nunique() == 1
    counts = events.groupby("trip_id").size().reindex(trips.trip_id, fill_value=0)
    assert counts.iloc[:3].le(1).all() and counts.iloc[3:6].between(2, 3).all()
    careful = telemetry.loc[telemetry.trip_id.isin(trips.loc[trips.client_id.eq("C001"), "trip_id"])]
    assert careful[["accel_x", "accel_y"]].abs().max().le(.2).all()
    # Free-flow motorway trips must not acquire artificial endpoint/U-turn stops.
    for trip_id in ("T007", "T009"):
        speed = telemetry.loc[telemetry.trip_id.eq(trip_id), "speed_kmh"].to_numpy()
        assert (speed[15:-40] > 0).all(), trip_id
    if before:
        for filename in ("clients.csv", "policies.csv", "trips.csv", "telemetry.csv", "events.csv"):
            assert (ROOT / "data" / filename).read_bytes().startswith((before / filename).read_bytes()), filename
        result["before_telemetry_sha256"] = hashlib.sha256((before / "telemetry.csv").read_bytes()).hexdigest()
    if check_reproducible:
        repeated = pd.concat([generate_trip(trip) for _, trip in trips.iterrows()], ignore_index=True)
        repeated = repeated.round({"lat": 7, "lon": 7, "speed_kmh": 6, "accel_x": 6,
                                   "accel_y": 6, "accel_z": 6, "gyro_z": 6})
        content = repeated.to_csv(index=False, date_format=DATE_FORMAT).encode("utf-8")
        assert content == (ROOT / "data/telemetry.csv").read_bytes(), "Генерация не воспроизводима"
    result["telemetry_sha256"] = hashlib.sha256((ROOT / "data/telemetry.csv").read_bytes()).hexdigest()
    result["checks"] = {"osm_topology_and_oneway": True, "one_hz": True, "speed_distance": True,
                        "events_match_sensors": True, "crashes_match_scenarios_and_stationary_after": True,
                        "reproducible": check_reproducible}
    result["event_counts"] = {key: int(value) for key, value in events.event_type.value_counts().items()}
    result["crashes"] = [{"trip_id": row.trip_id, "timestamp": str(row.timestamp), "lat": row.lat,
                          "lon": row.lon, "impact_g": row.value} for row in crash.itertuples()]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--check-reproducible", action="store_true")
    args = parser.parse_args()
    result = audit(args.before, args.check_reproducible)
    print("Проверки OSM-топологии, направлений, 1 Гц, скорости, событий и ДТП: OK")
    for trip in result["trips"]:
        old = f"до {trip['before']['max_distance_to_route_m']:.1f} м → " if "before" in trip else ""
        print(f"{trip['trip_id']} {trip['route_name']}: {old}после {trip['after']['max_distance_to_route_m']:.4f} м от линии маршрута")
    print("ДТП:", result["crashes"])
    if args.report:
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
