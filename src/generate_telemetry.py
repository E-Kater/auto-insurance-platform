"""Generate reproducible 1 Hz Moscow telemetry and threshold event episodes.

Run ``python src/generate_data.py`` first, then this script. Only numpy/pandas
and a checked-in OSM road snapshot are used; no map service is contacted.
Acceleration is measured in g (accel_z includes the resting 1g); gyro_z is in
rad/s. Timestamps are local Moscow time, without a timezone suffix.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from generate_data import DATE_FORMAT, TRIP_COLUMNS
from road_routes import ROUTES, Route
from demo_scenarios import CRASH_SCENARIOS


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
GRAVITY = 9.80665
SEED = 20261201
TELEMETRY_COLUMNS = [
    "trip_id", "timestamp", "lat", "lon", "speed_kmh", "accel_x", "accel_y",
    "accel_z", "gyro_z",
]
EVENT_COLUMNS = ["trip_id", "timestamp", "event_type", "value", "lat", "lon", "severity"]

@dataclass(frozen=True)
class Profile:
    """Driver-specific speed, comfort acceleration, and manoeuvre budgets."""

    cruise_kmh: float
    comfort_g: float
    brakes: int
    accelerations: int
    turns: int


PROFILES = {
    "C001": Profile(52, 0.10, 0, 0, 0),
    "C002": Profile(62, 0.13, 1, 1, 0),
    "C003": Profile(92, 0.18, 5, 4, 3),
    "C004": Profile(56, 0.16, 5, 5, 2),
    "C005": Profile(58, 0.12, 1, 0, 0),
    "C006": Profile(58, 0.14, 2, 2, 2),
    "C007": Profile(52, 0.13, 3, 2, 3),
}


def load_trips() -> pd.DataFrame:
    """Read and validate the input before creating output files."""
    path = DATA_DIR / "trips.csv"
    if not path.exists():
        raise ValueError("Сначала запустите python src/generate_data.py: data/trips.csv отсутствует")
    trips = pd.read_csv(path, encoding="utf-8", dtype={"has_crash": "string"})
    if list(trips.columns) != TRIP_COLUMNS or trips.empty:
        raise ValueError("Неверная схема или пустой trips.csv")
    if trips.isna().any().any() or trips["trip_id"].duplicated().any():
        raise ValueError("В trips.csv есть пропуски или повторные trip_id")
    for column in ("start_time", "end_time"):
        trips[column] = pd.to_datetime(trips[column], format=DATE_FORMAT)
    if not (trips["end_time"] > trips["start_time"]).all():
        raise ValueError("end_time должен быть позже start_time")
    domains = {
        "weather": {"ясно", "дождь"}, "road_condition": {"сухо", "мокро"},
        "traffic_level": {"свободно", "пробки"}, "route_name": set(ROUTES),
        "client_id": set(PROFILES), "has_crash": {"true", "false"},
    }
    trips["has_crash"] = trips["has_crash"].str.lower()
    for column, allowed in domains.items():
        if not trips[column].isin(allowed).all():
            raise ValueError(f"Недопустимое значение в {column}")
    trips["has_crash"] = trips["has_crash"].eq("true")
    crash = trips.loc[trips["has_crash"]]
    if set(crash["trip_id"]) != set(CRASH_SCENARIOS):
        raise ValueError("Поездки с has_crash=true не совпадают со сценариями демо")
    for row in crash.itertuples():
        scenario = CRASH_SCENARIOS[row.trip_id]
        if (row.client_id != scenario.client_id or row.start_time != pd.Timestamp(scenario.start_time)
                or row.route_name != scenario.route_name
                or (row.end_time - row.start_time).total_seconds() <= scenario.after_seconds):
            raise ValueError(f"Неверные параметры поездки с ДТП: {row.trip_id}")
    return trips


def manoeuvre_schedule(size: int, brakes: int, accelerations: int) -> dict[int, str]:
    """Space deliberate manoeuvres apart, leaving a smooth start and finish."""
    total = brakes + accelerations
    if total == 0:
        return {}
    seconds = np.linspace(35, size - 40, total, dtype=int)
    # Interleave braking and acceleration so that a novice visibly oscillates.
    actions = []
    for index in range(max(brakes, accelerations)):
        if index < brakes:
            actions.append("brake")
        if index < accelerations:
            actions.append("accelerate")
    return dict(zip(seconds, actions))


def generate_trip(trip: pd.Series) -> pd.DataFrame:
    """Simulate one trip at 1 Hz, integrating speed into position.

    Rain reduces target speeds by 12.5% and multiplies the number of deliberate
    hard brakes by 1.2 (rounded for whole manoeuvres). The careful driver keeps
    a zero budget. Traffic adds recurring stops and lowers cruise speed by 55%.
    C003 still speeds in gaps between queues; C004 has frequent strong pulses.
    """
    profile = PROFILES[trip["client_id"]]
    rng = np.random.default_rng(SEED + int(trip["trip_id"][1:]))
    timestamps = pd.date_range(trip["start_time"], trip["end_time"], freq="s")
    size = len(timestamps)
    seconds = np.arange(size)
    rain = trip["weather"] == "дождь"
    congested = trip["traffic_level"] == "пробки"
    crash = CRASH_SCENARIOS[trip["trip_id"]] if trip["has_crash"] else None
    weather_factor = 0.875 if rain else 1.0
    traffic_factor = 0.45 if congested else 1.0
    target = profile.cruise_kmh + 6 * np.sin(seconds / 24) + 2 * np.sin(seconds / 7)
    target *= weather_factor * traffic_factor

    if trip["client_id"] == "C003":
        # Separated high-speed plateaus yield several SPEEDING episodes, each
        # exceeding the SPEC's 10-second minimum duration for this rule.
        fast = (seconds % 90 >= 25) & (seconds % 90 < 60)
        target[fast] = (148 + np.sin(seconds[fast] / 5)) * weather_factor
    if congested:
        target[(seconds % 90 >= 72) & (seconds % 90 < 86)] = 0.0
    if trip["client_id"] in ("C006", "C007"):
        # The new city routes have traffic lights even outside congestion.
        # This leaves the original five clients' sensor series unchanged.
        target[(seconds % 170 >= 140) & (seconds % 170 < 154)] = 0.0
    maximum_speed = 150 if trip["client_id"] == "C003" else profile.cruise_kmh + 25
    stopping_seconds = int(np.ceil(maximum_speed / (profile.comfort_g * GRAVITY * 3.6))) + 2
    target[-stopping_seconds:] = 0.0

    brakes = int(round(profile.brakes * (1.2 if rain else 1.0)))
    active_size = crash.after_seconds + 1 if crash else size
    schedule = manoeuvre_schedule(active_size, brakes, profile.accelerations)
    if trip["trip_id"] == "T013":
        # Ordinary smooth driving until the collision; no artificial manoeuvre
        # is injected into the short approach to the crash site.
        schedule = {}
    route = Route(trip["route_name"])
    speed = np.zeros(size)
    distance = np.zeros(size)
    pending = []
    for second in range(1, size):
        if crash and second >= crash.after_seconds:
            distance[second] = distance[second - 1]
            if second == crash.after_seconds:
                # The impact ends this sampling interval at zero speed.
                distance[second] += speed[second - 1] / 7.2
                if route.closed:
                    distance[second] %= route.length
            continue
        if second in schedule:
            pending.append(schedule[second])
        desired = target[second]
        remaining = route.length - distance[second - 1]
        route_speed_cap = np.inf
        if not route.closed:
            # Stop safely if an open corridor is exhausted; never mirror a
            # route into the opposite direction of a one-way carriageway.
            # Include this one-second interval in the braking distance; the
            # continuous sqrt(2*a*d) formula alone overshoots at 1 Hz.
            deceleration = profile.comfort_g * GRAVITY
            discriminant = (deceleration ** 2 - 4 * deceleration * speed[second - 1] / 3.6
                            + 8 * deceleration * max(remaining - 2, 0))
            route_speed_cap = max(0, (np.sqrt(max(discriminant, 0)) - deceleration) / 2) * 3.6
            desired = min(desired, route_speed_cap)
        limit = profile.comfort_g * GRAVITY * 3.6
        speed[second] = speed[second - 1] + np.clip(desired - speed[second - 1], -limit, limit)
        # Defer strong pulses until there is room and speed for the manoeuvre;
        # ordinary stops and endpoint approaches use comfortable acceleration.
        if pending and remaining > 150 and desired > 18:
            if pending[0] == "brake" and speed[second - 1] > 18:
                nominal = 0.67 if trip["client_id"] in ("C003", "C004") else 0.48
                # At low traffic speeds a 0.67g pulse would produce negative
                # speed. Keep it physically possible and still above 0.4g.
                strength = min(nominal, (speed[second - 1] - 1) / (GRAVITY * 3.6))
                speed[second] = speed[second - 1] - strength * GRAVITY * 3.6
                pending.pop(0)
            elif (pending[0] == "accelerate" and speed[second - 1] < 105
                  and speed[second - 1] + 0.42 * GRAVITY * 3.6 <= route_speed_cap):
                speed[second] = speed[second - 1] + 0.42 * GRAVITY * 3.6
                pending.pop(0)
        # Trapezoidal integration: speed and coordinate displacement agree.
        step = (speed[second - 1] + speed[second]) / 7.2
        if route.closed:
            distance[second] = (distance[second - 1] + step) % route.length
        else:
            distance[second] = min(distance[second - 1] + step, route.length)

    if not route.closed and distance[-1] > route.length - 100:
        raise ValueError(f"Недостаточная длина дороги для поездки {trip['trip_id']}: {route.name}")

    accel_x = np.r_[0.0, np.diff(speed)] / (3.6 * GRAVITY)
    gyro_z = 0.015 * np.sin(seconds / 17) + rng.normal(0, 0.003, size)
    turns = profile.turns + int(rain and trip["client_id"] == "C002")
    candidates = np.flatnonzero((speed > 20) & (speed < 65) & (seconds > 25) & (seconds < size - 25))
    if len(candidates) < turns:
        candidates = np.flatnonzero((speed > 20) & (speed < 105) & (seconds > 25) & (seconds < size - 25))
    if turns and len(candidates):
        for index, second in enumerate(candidates[np.linspace(0, len(candidates) - 1, turns, dtype=int)]):
            gyro_z[second] = (1 if index % 2 == 0 else -1) * 0.36
    accel_y = speed / 3.6 * gyro_z / GRAVITY
    accel_z = 1.0 + rng.normal(0, 0.015, size)
    if crash:
        impact = crash.after_seconds
        accel_z[impact] = crash.impact_g
        gyro_z[impact:] = 0.0
        accel_y[impact:] = 0.0
        accel_z[impact + 1:] = 1.0
    lat, lon = route.coordinates(distance)
    return pd.DataFrame({
        "trip_id": trip["trip_id"], "timestamp": timestamps,
        "lat": lat, "lon": lon, "speed_kmh": speed,
        "accel_x": accel_x, "accel_y": accel_y, "accel_z": accel_z, "gyro_z": gyro_z,
    }, columns=TELEMETRY_COLUMNS)


def event_episodes(frame: pd.DataFrame, mask: np.ndarray, event_type: str,
                   field: str, minimum: int = 1) -> list[dict]:
    """Emit one event per contiguous episode, at the most extreme sample.

    The value/time/location all refer to the same telemetry sample. For night
    driving the event marks the beginning and value is episode duration in s.
    Other values retain the source units (km/h, g or rad/s).
    """
    edges = np.diff(np.r_[False, mask, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    records = []
    for start, end in zip(starts, ends):
        if end - start < minimum:
            continue
        values = frame[field].iloc[start:end].to_numpy()
        index = start if event_type == "NIGHT_DRIVING" else start + int(np.argmax(np.abs(values)))
        sample = frame.iloc[index]
        value = float(end - start) if event_type == "NIGHT_DRIVING" else float(sample[field])
        severity = "low"
        if event_type == "SPEEDING":
            severity = "high" if value > 140 else "medium"
        elif event_type == "HARD_BRAKING":
            severity = "high" if value < -0.6 else "medium"
        elif event_type == "CRASH":
            severity = "high"
        records.append(dict(zip(EVENT_COLUMNS, (
            sample["trip_id"], sample["timestamp"], event_type, value,
            sample["lat"], sample["lon"], severity,
        ))))
    return records


def detect_events(telemetry: pd.DataFrame) -> pd.DataFrame:
    """Detect events solely from sensors, without using has_crash labels."""
    events = []
    for _, frame in telemetry.groupby("trip_id", sort=False):
        frame = frame.reset_index(drop=True)
        hours = frame["timestamp"].dt.hour
        stopped_after_motion = frame["speed_kmh"].le(0.01) & frame["speed_kmh"].shift().gt(1)
        rules = [
            ("SPEEDING", frame["speed_kmh"].gt(120), "speed_kmh", 10),
            ("HARD_BRAKING", frame["accel_x"].lt(-0.4), "accel_x", 1),
            ("HARD_ACCEL", frame["accel_x"].gt(0.35), "accel_x", 1),
            ("SHARP_TURN", frame["gyro_z"].abs().gt(0.3), "gyro_z", 1),
            ("NIGHT_DRIVING", (hours >= 23) | (hours < 6), "speed_kmh", 1),
            ("CRASH", frame["accel_z"].gt(3) & stopped_after_motion, "accel_z", 1),
        ]
        for event_type, mask, field, minimum in rules:
            events.extend(event_episodes(frame, mask.to_numpy(), event_type, field, minimum))
    result = pd.DataFrame(events, columns=EVENT_COLUMNS)
    return result.sort_values(["trip_id", "timestamp", "event_type"], kind="stable").reset_index(drop=True)


def main() -> None:
    """Generate both CSVs, verify the key scenarios and print event counts."""
    try:
        trips = load_trips()
    except (ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
    telemetry = pd.concat([generate_trip(trip) for _, trip in trips.iterrows()], ignore_index=True)
    # Detect from the exact rounded values that downstream CSV consumers see.
    telemetry = telemetry.round({"lat": 7, "lon": 7, "speed_kmh": 6, "accel_x": 6,
                                 "accel_y": 6, "accel_z": 6, "gyro_z": 6})
    events = detect_events(telemetry)
    labelled_events = events.merge(trips[["trip_id", "client_id"]], on="trip_id", validate="many_to_one")
    crash = labelled_events.loc[labelled_events["event_type"].eq("CRASH")]
    speeding = labelled_events.loc[labelled_events["client_id"].eq("C003") & labelled_events["event_type"].eq("SPEEDING")]
    if len(crash) != len(CRASH_SCENARIOS) or set(crash["trip_id"]) != set(CRASH_SCENARIOS):
        raise RuntimeError("ДТП по датчикам не совпадают со сценариями демо")
    if len(speeding) < 5:
        raise RuntimeError("У C003 должно быть не менее пяти эпизодов SPEEDING")
    for filename, frame in (("telemetry.csv", telemetry), ("events.csv", events)):
        frame.to_csv(DATA_DIR / filename, index=False, encoding="utf-8", date_format=DATE_FORMAT)
        print(f"{filename}: {len(frame)} строк")
    print("Распределение событий по типам:")
    for name in ("SPEEDING", "HARD_BRAKING", "HARD_ACCEL", "SHARP_TURN", "NIGHT_DRIVING", "CRASH"):
        print(f"  {name}: {events['event_type'].eq(name).sum()}")
    for row in crash.itertuples():
        print(f"{row.client_id}: CRASH подтверждён, {row.timestamp:{DATE_FORMAT}}, {row.value:.2f}g")
    print(f"C003: SPEEDING — {len(speeding)} событий")


if __name__ == "__main__":
    main()
