"""Generate the original demo plus two added clients: 7 clients and 21 trips.

Run from the repository root with ``python src/generate_data.py``. All times
are local Moscow wall-clock times; CSV timestamps use YYYY-MM-DD HH:MM:SS.
"""

from pathlib import Path

import pandas as pd

from demo_scenarios import CRASH_SCENARIOS


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
CLIENT_COLUMNS = [
    "client_id", "name", "age", "product", "vehicle", "year", "city",
    "driving_experience_years",
]
POLICY_COLUMNS = [
    "policy_id", "client_id", "product", "start_date", "end_date",
    "premium_rub", "deductible_rub", "telematics_enabled",
]
TRIP_COLUMNS = [
    "trip_id", "client_id", "policy_id", "start_time", "end_time", "weather",
    "road_condition", "traffic_level", "route_name", "has_crash",
]


def build_clients() -> pd.DataFrame:
    """Keep the original five clients and append two requested crash scenarios."""
    return pd.DataFrame([
        ("C001", "Иванов Алексей", 34, "premier", "Toyota Camry", 2022, "Москва", 12),
        ("C002", "Петрова Мария", 29, "base", "Kia Rio", 2019, "Москва", 5),
        ("C003", "Сидоров Дмитрий", 41, "premier", "BMW X5", 2023, "Москва", 18),
        ("C004", "Кузнецова Анна", 23, "base", "Lada Vesta", 2021, "Москва", 2),
        ("C005", "Смирнов Павел", 37, "base", "Hyundai Solaris", 2020, "Москва", 9),
        ("C006", "Волкова Елена", 31, "premier", "Skoda Octavia", 2022, "Москва", 10),
        ("C007", "Орлов Максим", 45, "base", "Renault Duster", 2021, "Москва", 22),
    ], columns=CLIENT_COLUMNS)


def build_policies() -> pd.DataFrame:
    """Return the original policies and coverage for C006/C007."""
    policies = pd.DataFrame([
        ("P001", "C001", "premier", "2026-01-01", "2026-12-31", 48000, 0, True),
        ("P002", "C002", "base", "2026-03-01", "2027-02-28", 22000, 15000, True),
        ("P003", "C003", "premier", "2026-02-01", "2027-01-31", 65000, 0, True),
        ("P004", "C004", "base", "2026-06-01", "2027-05-31", 18000, 15000, True),
        ("P005", "C005", "base", "2026-04-01", "2027-03-31", 25000, 10000, True),
        ("P006", "C006", "premier", "2026-02-01", "2027-01-31", 52000, 0, True),
        ("P007", "C007", "base", "2026-05-01", "2027-04-30", 28000, 10000, True),
    ], columns=POLICY_COLUMNS)
    for column in ("start_date", "end_date"):
        policies[column] = pd.to_datetime(policies[column])
    return policies


def build_trackers() -> pd.DataFrame:
    """Create one demo tracker per contract, linked by policy_id."""
    records = []
    for index, policy in enumerate(build_policies().itertuples(index=False), 1):
        records.append((f"TRK-{index:04d}", policy.policy_id, policy.client_id,
                        "Navixy S-Track", f"SN-MSK-{2026 + index:04d}-{index:03d}", "Активен"))
    return pd.DataFrame(records, columns=["tracker_id", "policy_id", "client_id", "model", "serial_number", "status"])


def build_trips() -> pd.DataFrame:
    """Fill unspecified durations/routes and rush-hour traffic deterministically.

    Evening/morning rush hours use traffic_level=пробки. The 22:00 C003 trip
    lasts 70 minutes so that the demo also includes the explicit 23:00–06:00
    night rule, without changing any departure time specified in the table.
    """
    # client, departure, duration (minutes), weather, traffic, route, crash
    scenarios = [
        ("C001", "2026-12-01 08:10", 10, "ясно", "пробки", "Тверская", False),
        ("C001", "2026-12-02 18:40", 12, "дождь", "пробки", "Садовое кольцо", False),
        ("C001", "2026-12-03 09:00", 10, "ясно", "пробки", "Кутузовский", False),
        ("C002", "2026-12-01 07:50", 10, "дождь", "пробки", "Ленинградский", False),
        ("C002", "2026-12-03 19:10", 12, "дождь", "пробки", "Садовое кольцо", False),
        ("C002", "2026-12-04 12:00", 10, "ясно", "свободно", "Кутузовский", False),
        ("C003", "2026-12-01 21:30", 12, "ясно", "свободно", "МКАД", False),
        ("C003", "2026-12-02 08:20", 12, "дождь", "пробки", "Садовое кольцо", False),
        ("C003", "2026-12-04 22:00", 70, "дождь", "свободно", "МКАД", False),
        ("C004", "2026-12-02 10:00", 10, "ясно", "свободно", "Ленинградский", False),
        ("C004", "2026-12-03 17:30", 12, "дождь", "пробки", "Садовое кольцо", False),
        ("C004", "2026-12-04 08:00", 10, "дождь", "пробки", "Тверская", False),
        ("C005", "2026-12-02 07:40", 3, "дождь", "пробки", "Садовое кольцо", True),
        ("C005", "2026-12-03 18:00", 10, "ясно", "пробки", "Кутузовский", False),
        ("C005", "2026-12-04 13:00", 10, "дождь", "свободно", "Садовое кольцо", False),
        ("C006", "2026-12-03 20:15", 16, "дождь", "свободно", "Набережные и мосты", True),
        ("C006", "2026-12-04 11:10", 8, "ясно", "свободно", "Кутузовский", False),
        ("C006", "2026-12-04 18:20", 10, "дождь", "пробки", "Тверская", False),
        ("C007", "2026-12-02 23:10", 19, "дождь", "свободно", "Бульвары и Яуза", True),
        ("C007", "2026-12-03 12:20", 8, "ясно", "свободно", "Ленинградский", False),
        ("C007", "2026-12-04 17:00", 12, "дождь", "пробки", "Садовое кольцо", False),
    ]
    records = []
    for index, (client, start, minutes, weather, traffic, route, crash) in enumerate(scenarios, 1):
        start_time = pd.Timestamp(start)
        records.append((
            f"T{index:03d}", client, f"P{int(client[1:]):03d}", start_time,
            start_time + pd.Timedelta(minutes=minutes), weather,
            "мокро" if weather == "дождь" else "сухо", traffic, route, crash,
        ))
    return pd.DataFrame(records, columns=TRIP_COLUMNS)


def main() -> None:
    """Write UTF-8 CSVs and report the portfolio and crash scenario."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    frames = {
        "clients.csv": build_clients(),
        "policies.csv": build_policies(),
        "trackers.csv": build_trackers(),
        "trips.csv": build_trips(),
    }
    for filename, frame in frames.items():
        # Lowercase booleans match the SPEC and remain readable by pandas.
        output = frame.copy()
        for column in output.select_dtypes(include="bool"):
            output[column] = output[column].map({True: "true", False: "false"})
        output.to_csv(DATA_DIR / filename, index=False, encoding="utf-8", date_format=DATE_FORMAT)
        print(f"{filename}: {len(frame)} строк")

    trips = frames["trips.csv"]
    crash = trips.loc[trips["has_crash"]]
    if set(crash["trip_id"]) != set(CRASH_SCENARIOS):
        raise RuntimeError("Метки ДТП не совпадают со сценариями демо")
    for row in crash.itertuples():
        print(f"{row.client_id}: has_crash=true подтверждён, {row.start_time:{DATE_FORMAT}}")


if __name__ == "__main__":
    main()
