"""Offline, configurable threshold rules and event-level labeling diagnostics.

One event represents a contiguous 1 Hz episode, at its most extreme sample.
Night driving marks the beginning, with duration in seconds as its value.
Gaps and trip boundaries always split episodes. Input frames are never mutated.
"""

from collections import Counter
import json
import math
from numbers import Real
from pathlib import Path
import re

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EVENT_COLUMNS = ["trip_id", "timestamp", "event_type", "value", "lat", "lon", "severity"]
RULE_FIELDS = {
    "SPEEDING": "speed_kmh", "HARD_BRAKING": "accel_x", "HARD_ACCEL": "accel_x",
    "SHARP_TURN": "gyro_z", "NIGHT_DRIVING": "timestamp", "CRASH": "accel_z",
}
REQUIRED = {"id", "field", "operator", "threshold", "min_duration_sec", "severity"}


def _numeric(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _window(value):
    if not isinstance(value, str) or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d-(?:[01]\d|2[0-3]):[0-5]\d", value):
        raise ValueError("Ночное окно должно иметь формат HH:MM-HH:MM, например 23:00-06:00")
    start, end = [int(part[:2]) * 60 + int(part[3:]) for part in value.split("-")]
    if start == end:
        raise ValueError("Начало и конец ночного окна должны различаться")
    return start, end


def _validate_rules(rules, full=False):
    if not isinstance(rules, list):
        raise ValueError("rules должен быть массивом правил")
    seen = set()
    for index, rule in enumerate(rules):
        if not isinstance(rule, dict) or REQUIRED - rule.keys():
            missing = REQUIRED - rule.keys() if isinstance(rule, dict) else REQUIRED
            raise ValueError(f"Правило #{index + 1}: отсутствуют поля {', '.join(sorted(missing))}")
        name = rule["id"]
        if not isinstance(name, str) or name not in RULE_FIELDS or name in seen:
            raise ValueError(f"Неизвестный или повторный id правила: {name}")
        seen.add(name)
        if rule["field"] != RULE_FIELDS[name]:
            raise ValueError(f"{name}: ожидается поле {RULE_FIELDS[name]}")
        if rule["operator"] not in (">", "<", "time_window"):
            raise ValueError(f"{name}: неподдерживаемый оператор {rule['operator']}")
        if not _numeric(rule["min_duration_sec"]) or rule["min_duration_sec"] < 0:
            raise ValueError(f"{name}: min_duration_sec должен быть конечным неотрицательным числом")
        if rule["severity"] not in ("low", "medium", "high"):
            raise ValueError(f"{name}: severity должен быть low, medium или high")
        if name == "NIGHT_DRIVING":
            if rule["operator"] != "time_window":
                raise ValueError("NIGHT_DRIVING: требуется оператор time_window")
            _window(rule["threshold"])
        elif rule["operator"] == "time_window" or not _numeric(rule["threshold"]):
            raise ValueError(f"{name}: требуется числовой порог и оператор > или <")
        if name == "CRASH" and rule["operator"] != ">":
            raise ValueError("CRASH: требуется оператор >")
    if full and seen != set(RULE_FIELDS):
        raise ValueError("В rules должны присутствовать все шесть типов событий")
    return rules


def load_rules(path="rules.json") -> dict:
    """Read and validate the full configuration; report readable ValueErrors.

    Relative paths are resolved against the repository root. Runtime callers
    can pass either this dictionary or its rules list to apply_rules().
    """
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Не удалось прочитать правила {path.name}: {error}") from error
    if not isinstance(config, dict) or not {"rules", "presets"}.issubset(config):
        raise ValueError("Конфигурация должна содержать rules и presets")
    _validate_rules(config["rules"], full=True)
    presets = config["presets"]
    if not isinstance(presets, dict) or not {"Аккуратный", "Таксист"}.issubset(presets):
        raise ValueError("presets должен содержать «Аккуратный» и «Таксист»")
    for name, overrides in presets.items():
        if not isinstance(overrides, dict):
            raise ValueError(f"Пресет {name}: ожидается объект порогов")
        for rule_id, value in overrides.items():
            if rule_id not in RULE_FIELDS:
                raise ValueError(f"Пресет {name}: неизвестное правило {rule_id}")
            if rule_id == "NIGHT_DRIVING":
                if not isinstance(value, bool):
                    raise ValueError(f"Пресет {name}: NIGHT_DRIVING должен быть boolean")
            elif not _numeric(value):
                raise ValueError(f"Пресет {name}: порог {rule_id} должен быть числом")
    return config


def _crash_mask(frame, threshold):
    """Associate an impact with a moving-to-stopped transition within 0–2 s.

    A stationary sensor jolt is not a crash: there must be movement in the two
    seconds before the stop. Search uses timestamps, so missing rows cannot
    accidentally expand the two-second window.
    """
    times = frame.timestamp.to_numpy(dtype="datetime64[ns]").astype("int64")
    speed = frame.speed_kmh.to_numpy()
    stops = []
    transitions = (speed <= .01) & np.r_[False, speed[:-1] > .01]
    for stop in np.flatnonzero(transitions):
        start = np.searchsorted(times, times[stop] - 2_000_000_000)
        if (speed[start:stop] > 1).any():
            stops.append(stop)
    stop_times = times[stops]
    mask = np.zeros(len(frame), dtype=bool)
    for hit in np.flatnonzero(frame.accel_z.to_numpy() > threshold):
        future = np.searchsorted(stop_times, times[hit])
        if future < len(stops) and stop_times[future] - times[hit] <= 2_000_000_000:
            mask[hit] = True
    return mask


def apply_rules(telemetry_df, rules) -> pd.DataFrame:
    """Detect contiguous episodes using >, <, a clock window, and crash logic.

    Accept a full load_rules() dictionary or a subset/list of rules. Samples
    represent one second each: ten consecutive 1 Hz samples satisfy 10 s.
    A zero minimum triggers even a one-sample episode. SHARP_TURN compares the
    magnitude of gyro_z; event values keep the sensor's original sign.
    """
    rules = rules.get("rules") if isinstance(rules, dict) else rules
    _validate_rules(rules)
    if telemetry_df.empty or not rules:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    required = {"trip_id", "timestamp", "lat", "lon"} | {r["field"] for r in rules}
    if any(r["id"] == "CRASH" for r in rules):
        required.add("speed_kmh")
    missing = required - set(telemetry_df.columns)
    if missing:
        raise ValueError(f"В телеметрии отсутствуют поля: {', '.join(sorted(missing))}")
    data = telemetry_df.copy()
    try:
        data["timestamp"] = pd.to_datetime(data["timestamp"], errors="raise")
        for column in required - {"trip_id", "timestamp"}:
            data[column] = pd.to_numeric(data[column], errors="raise")
            if not np.isfinite(data[column]).all():
                raise ValueError(f"Поле {column} содержит NaN или бесконечность")
    except (ValueError, TypeError) as error:
        raise ValueError(f"Неверная телеметрия: {error}") from error
    if data[list(required)].isna().any().any() or data.duplicated(["trip_id", "timestamp"]).any():
        raise ValueError("Телеметрия содержит пропуски или повторные timestamps внутри поездки")
    records = []
    for _, frame in data.sort_values(["trip_id", "timestamp"]).groupby("trip_id", sort=False):
        frame = frame.reset_index(drop=True)
        gaps = frame.timestamp.diff().ne(pd.Timedelta(seconds=1)).to_numpy()
        for rule in rules:
            name, field = rule["id"], rule["field"]
            if name == "NIGHT_DRIVING":
                start, end = _window(rule["threshold"])
                minute = frame.timestamp.dt.hour * 60 + frame.timestamp.dt.minute
                mask = ((minute >= start) | (minute < end)) if start > end else ((minute >= start) & (minute < end))
                mask = mask.to_numpy()
                values = np.zeros(len(frame))
            else:
                values = frame[field].to_numpy()
                compared = np.abs(values) if name == "SHARP_TURN" else values
                mask = _crash_mask(frame, rule["threshold"]) if name == "CRASH" else (
                    compared > rule["threshold"] if rule["operator"] == ">" else compared < rule["threshold"])
            starts = np.flatnonzero(mask & (np.r_[True, ~mask[:-1]] | gaps))
            ends = np.flatnonzero(mask & (np.r_[~mask[1:], True] | np.r_[gaps[1:], True])) + 1
            for start, end in zip(starts, ends):
                if end - start < rule["min_duration_sec"]:
                    continue
                if name == "NIGHT_DRIVING":
                    index, value = start, float(end - start)
                else:
                    segment = np.abs(values[start:end]) if name == "SHARP_TURN" else values[start:end]
                    peak = np.argmax(segment) if rule["operator"] == ">" else np.argmin(segment)
                    index = start + int(peak)
                    value = float(values[index])
                sample = frame.iloc[index]
                severity = rule["severity"]
                if name == "CRASH" or (name == "SPEEDING" and value > 140) or (name == "HARD_BRAKING" and value < -.6):
                    severity = "high"
                records.append((sample.trip_id, sample.timestamp, name, value, sample.lat, sample.lon, severity))
    result = pd.DataFrame(records, columns=EVENT_COLUMNS)
    return result.sort_values(["trip_id", "timestamp", "event_type"], kind="stable").reset_index(drop=True)


def compare_with_labeled(events_df, labeled_df) -> dict:
    """Event-level precision/recall, exact (trip_id, type, timestamp) matching.

    Pass matching trip scopes explicitly. Duplicate predictions count as false
    positives; undefined precision/recall is 0, with TP/FP/FN also returned.
    Threshold/value changes are not a matching criterion.
    """
    counts = []
    for name, frame in (("события", events_df), ("разметка", labeled_df)):
        needed = {"trip_id", "event_type", "timestamp"}
        if not needed.issubset(frame):
            raise ValueError(f"{name}: нужны trip_id, event_type, timestamp")
        timestamps = pd.to_datetime(frame.timestamp, errors="raise")
        counts.append(Counter(zip(frame.trip_id, frame.event_type, timestamps)))
    predicted, labeled = counts
    kinds = list(RULE_FIELDS) + sorted(({key[1] for key in predicted} | {key[1] for key in labeled}) - set(RULE_FIELDS))
    result = {}
    for kind in kinds:
        keys = {key for key in predicted.keys() | labeled.keys() if key[1] == kind}
        tp = sum(min(predicted[key], labeled[key]) for key in keys)
        fp = sum(predicted[key] for key in keys) - tp
        fn = sum(labeled[key] for key in keys) - tp
        result[kind] = {"precision": tp / (tp + fp) if tp + fp else 0.0,
                        "recall": tp / (tp + fn) if tp + fn else 0.0, "tp": tp, "fp": fp, "fn": fn}
    return result
