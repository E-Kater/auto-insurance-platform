"""Russian event explanations based on the actual neighbouring sensor samples."""

import pandas as pd


EVENT_NAMES = {
    "SPEEDING": "Превышение скорости",
    "HARD_BRAKING": "Резкое торможение",
    "HARD_ACCEL": "Резкое ускорение",
    "SHARP_TURN": "Резкий поворот",
    "NIGHT_DRIVING": "Ночная поездка",
    "CRASH": "ДТП",
}


def number(value: float, digits: int = 1) -> str:
    """Use a decimal comma without insignificant trailing zeroes."""
    return f"{float(value):.{digits}f}".rstrip("0").rstrip(".").replace(".", ",")


def episode_bounds(samples: pd.DataFrame, index: int, mask: pd.Series) -> tuple[int, int]:
    """Find the contiguous one-second episode containing the recorded peak."""
    start = end = index
    while start > 0 and mask.iloc[start - 1]:
        if (samples.iloc[start]["timestamp"] - samples.iloc[start - 1]["timestamp"]).total_seconds() != 1:
            break
        start -= 1
    while end + 1 < len(samples) and mask.iloc[end + 1]:
        if (samples.iloc[end + 1]["timestamp"] - samples.iloc[end]["timestamp"]).total_seconds() != 1:
            break
        end += 1
    return start, end


def describe_event(event: pd.Series, telemetry: pd.DataFrame, thresholds=None) -> str:
    """Explain a specific event, never inventing speed changes or durations.

    Acceleration/braking explanations cover the complete threshold episode,
    including its preceding speed sample. Gaps are never treated as 1 Hz data.
    If telemetry is absent, only the event's recorded measurement is reported.
    """
    kind, value = event["event_type"], float(event["value"])
    if kind == "CUSTOM_RULE":
        return str(event.get("description", "Совпали условия пользовательского выражения."))
    limits = {"SPEEDING": 120, "HARD_BRAKING": -.4, "HARD_ACCEL": .35, "SHARP_TURN": .3,
              "NIGHT_DRIVING": "23:00-06:00", **(thresholds or {})}
    samples = telemetry.sort_values("timestamp").reset_index(drop=True)
    matching = samples.index[samples["timestamp"].eq(event["timestamp"])]
    index = int(matching[0]) if len(matching) else None
    sample = samples.iloc[index] if index is not None else None
    if kind in ("HARD_ACCEL", "HARD_BRAKING"):
        measurement = "ускорение" if kind == "HARD_ACCEL" else "торможение"
        fallback = f"Зафиксировано резкое {measurement}: {number(abs(value), 2)} g."
        if sample is None:
            return fallback
        acceleration = (samples["accel_x"] if "accel_x" in samples else
                        samples["speed_kmh"].diff() / (3.6 * 9.80665))
        mask = acceleration.gt(limits[kind]) if kind == "HARD_ACCEL" else acceleration.lt(limits[kind])
        if not mask.iloc[index]:
            return fallback
        start, end = episode_bounds(samples, index, mask)
        if start == 0 or (samples.iloc[start]["timestamp"] - samples.iloc[start - 1]["timestamp"]).total_seconds() != 1:
            return fallback
        before, after = samples.iloc[start - 1], samples.iloc[end]
        duration = (after["timestamp"] - before["timestamp"]).total_seconds()
        verb = "выросла" if kind == "HARD_ACCEL" else "снизилась"
        if (kind == "HARD_ACCEL" and after["speed_kmh"] <= before["speed_kmh"]) or (kind == "HARD_BRAKING" and after["speed_kmh"] >= before["speed_kmh"]):
            return fallback
        return (f"Скорость {verb} с {number(before['speed_kmh'])} до {number(after['speed_kmh'])} км/ч "
                f"за {number(duration)} с ({before['timestamp']:%H:%M:%S}–{after['timestamp']:%H:%M:%S}). "
                f"Пиковое {measurement}: {number(abs(value), 2)} g.")
    if kind == "SPEEDING":
        limit = limits[kind]
        text = f"Скорость {number(value)} км/ч — на {number(value - limit)} км/ч выше порога {number(limit)} км/ч."
        if sample is not None:
            start, end = episode_bounds(samples, index, samples["speed_kmh"].gt(limit))
            text += f" Эпизод: {samples.iloc[start]['timestamp']:%H:%M:%S}–{samples.iloc[end]['timestamp']:%H:%M:%S}."
        return text
    if kind == "SHARP_TURN":
        speed = f" на скорости {number(sample['speed_kmh'])} км/ч" if sample is not None else ""
        return f"Резкий поворот{speed}: угловая скорость {number(abs(value), 2)} рад/с выше порога {number(limits[kind], 2)} рад/с."
    if kind == "NIGHT_DRIVING":
        window = limits[kind]
        text = f"Ночная езда в окне {window.replace('-', '–')}, начало в {event['timestamp']:%H:%M:%S}."
        if sample is not None:
            start_minute, end_minute = [int(part[:2]) * 60 + int(part[3:]) for part in window.split("-")]
            minutes = samples["timestamp"].dt.hour * 60 + samples["timestamp"].dt.minute
            night = ((minutes >= start_minute) | (minutes < end_minute)) if start_minute > end_minute else ((minutes >= start_minute) & (minutes < end_minute))
            _, end = episode_bounds(samples, index, night)
            text += f" Ночной участок продолжается до {samples.iloc[end]['timestamp']:%H:%M:%S}."
        return text
    if kind == "CRASH":
        text = f"Зафиксирован удар {number(value)} g."
        if sample is not None and index > 0:
            before = samples.iloc[index - 1]
            future = samples.iloc[index:]
            stopped = future.loc[future["timestamp"].le(event["timestamp"] + pd.Timedelta(seconds=2)) & future["speed_kmh"].le(.01)]
            after = stopped.iloc[0] if not stopped.empty else sample
            duration = (after["timestamp"] - before["timestamp"]).total_seconds()
            text += (f" Скорость упала с {number(before['speed_kmh'])} до {number(after['speed_kmh'])} км/ч "
                     f"за {number(duration)} с.")
            if len(samples) > index + 1 and samples.iloc[index:]["speed_kmh"].eq(0).all():
                text += " После удара автомобиль оставался неподвижным."
        return text
    return f"Зарегистрировано событие со значением {number(value, 3)}."
