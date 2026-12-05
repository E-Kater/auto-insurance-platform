"""Safe expression trees for simultaneous telemetry and trip-context conditions.

Expressions are interpreted against typed, allowlisted fields, never eval().
AND/OR groups can be nested and any node can be negated. One result represents
one contiguous 1 Hz match; missing seconds and trip boundaries split matches.
"""

from copy import deepcopy
from numbers import Real
import math

import numpy as np
import pandas as pd

try:
    from .rules_engine import EVENT_COLUMNS, _crash_mask, _window
except ImportError:
    from rules_engine import EVENT_COLUMNS, _crash_mask, _window


PARAMETERS = [
    {"id": "speed", "field": "speed_kmh", "label": "Скорость", "unit": "км/ч", "operator": ">", "value": 110, "step": 1},
    {"id": "braking", "field": "accel_x", "label": "Торможение", "unit": "g", "operator": "<", "value": -0.4, "step": 0.01},
    {"id": "acceleration", "field": "accel_x", "label": "Ускорение", "unit": "g", "operator": ">", "value": 0.35, "step": 0.01},
    {"id": "turn", "field": "abs_gyro_z", "label": "Модуль поворота", "unit": "рад/с", "operator": ">", "value": 0.3, "step": 0.01},
    {"id": "impact", "field": "accel_z", "label": "Вертикальный удар", "unit": "g", "operator": ">", "value": 3, "step": 0.1},
    {"id": "crash", "field": "crash", "label": "Удар с остановкой", "unit": "g · остановка ≤2 с", "operator": ">", "value": 3, "step": 0.1},
    {"id": "stop", "field": "speed_kmh", "label": "Остановка", "unit": "км/ч", "operator": "<=", "value": 1, "step": 1},
    {"id": "night", "field": "time_window", "label": "Ночное окно", "operator": "in_window", "value": "23:00-06:00"},
    {"id": "weather", "field": "weather", "label": "Погода", "operator": "==", "value": "дождь", "options": ["ясно", "дождь"]},
    {"id": "traffic", "field": "traffic_level", "label": "Трафик", "operator": "==", "value": "пробки", "options": ["свободно", "пробки"]},
]
NUMERIC_FIELDS = {"speed_kmh", "accel_x", "abs_gyro_z", "accel_z", "crash"}
CONTEXT_FIELDS = {"weather": {"ясно", "дождь"}, "traffic_level": {"свободно", "пробки"}}
OPERATORS = {">", ">=", "<", "<=", "==", "!="}


def condition(parameter, **updates):
    """Create a serializable condition from the same palette used in the UI."""
    item = next(p for p in PARAMETERS if p["id"] == parameter)
    return {"field": item["field"], "operator": item["operator"], "value": item["value"], **updates}


def group(operator, *children):
    return {"operator": operator, "children": list(children)}


def default_document():
    return {"name": "Событие по условиям", "min_duration_sec": 1, "severity": "medium",
            "expression": group("OR", condition("speed"), condition("braking"))}


def validate_expression(document):
    """Reject malformed, oversized or untyped expression trees with clear errors."""
    if not isinstance(document, dict):
        raise ValueError("Ожидается объект логического правила")
    if not isinstance(document.get("name"), str) or not 1 <= len(document["name"].strip()) <= 100:
        raise ValueError("Название события должно содержать от 1 до 100 символов")
    duration = document.get("min_duration_sec")
    if not isinstance(duration, int) or isinstance(duration, bool) or not 0 <= duration <= 600:
        raise ValueError("Длительность должна быть целым числом от 0 до 600 секунд")
    if document.get("severity") not in ("low", "medium", "high"):
        raise ValueError("Выберите уровень: low, medium или high")
    count = 0

    def visit(node, depth):
        nonlocal count
        count += 1
        if depth > 6 or count > 64:
            raise ValueError("Допустимо до 64 блоков и 6 уровней вложенности")
        if not isinstance(node, dict) or not isinstance(node.get("negate", False), bool):
            raise ValueError("Неверный блок выражения")
        operator = node.get("operator")
        if not isinstance(operator, str):
            raise ValueError("У блока должен быть строковый оператор")
        if "children" in node:
            children = node["children"]
            if operator not in ("AND", "OR") or not isinstance(children, list) or not children:
                raise ValueError("Группа И/ИЛИ должна содержать хотя бы одно условие")
            for child in children:
                visit(child, depth + 1)
        else:
            field, value = node.get("field"), node.get("value")
            if not isinstance(field, str):
                raise ValueError("У условия должен быть строковый параметр")
            if field in NUMERIC_FIELDS:
                if operator not in OPERATORS or not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
                    raise ValueError(f"{field}: нужны числовой порог и оператор сравнения")
                if field == "crash" and operator != ">":
                    raise ValueError("Удар с остановкой: используйте порог удара >")
            elif field in CONTEXT_FIELDS:
                if operator not in ("==", "!=") or not isinstance(value, str) or value not in CONTEXT_FIELDS[field]:
                    raise ValueError(f"{field}: выберите допустимое значение контекста")
            elif field == "time_window":
                if operator != "in_window":
                    raise ValueError("Ночное окно требует оператор in_window")
                _window(value)
            else:
                raise ValueError(f"Недоступный параметр: {field}")

    visit(document.get("expression"), 0)
    return document


def expression_text(node):
    """Describe the exact expression, with parentheses preserving precedence."""
    if "children" in node:
        joiner = " И " if node["operator"] == "AND" else " ИЛИ "
        text = "(" + joiner.join(expression_text(child) for child in node["children"]) + ")"
    else:
        candidates = [p for p in PARAMETERS if p["field"] == node["field"]]
        parameter = next((p for p in candidates if p["operator"] == node["operator"]), candidates[0])
        value = str(node["value"]).replace(".", ",")
        text = f"{parameter['label']} {node['operator'].replace('in_window', 'в окне').replace('==', '=')} {value} {parameter.get('unit', '')}".strip()
    return f"НЕ {text}" if node.get("negate") else text


def apply_expression(telemetry, document, context=None):
    """Return matches as CUSTOM_RULE events, with real episode explanations.

    AND means conditions hold at the same sample, not anywhere in the trip.
    Context must be supplied explicitly for weather/traffic; missing context is
    an error, so a negated missing value cannot silently match an entire trip.
    """
    validate_expression(document)
    columns = EVENT_COLUMNS + ["name", "description", "duration_sec"]
    if telemetry.empty:
        return pd.DataFrame(columns=columns)
    context = {} if context is None else context
    needed = {"trip_id", "timestamp", "lat", "lon", "speed_kmh"}

    def fields(node):
        if "children" in node:
            for child in node["children"]:
                fields(child)
        elif node["field"] in CONTEXT_FIELDS:
            if context.get(node["field"]) not in CONTEXT_FIELDS[node["field"]]:
                raise ValueError(f"Для поиска требуется контекст поездки: {node['field']}")
        elif node["field"] not in ("time_window", "crash"):
            needed.add("gyro_z" if node["field"] == "abs_gyro_z" else node["field"])
        elif node["field"] == "crash":
            needed.add("accel_z")

    fields(document["expression"])
    missing = needed - set(telemetry.columns)
    if missing:
        raise ValueError(f"В телеметрии отсутствуют поля: {', '.join(sorted(missing))}")
    data = telemetry.copy()
    try:
        data["timestamp"] = pd.to_datetime(data["timestamp"], errors="raise")
        for field in needed - {"trip_id", "timestamp"}:
            data[field] = pd.to_numeric(data[field], errors="raise")
            if not np.isfinite(data[field]).all():
                raise ValueError(f"{field}: NaN или бесконечность")
    except (ValueError, TypeError) as error:
        raise ValueError(f"Неверная телеметрия: {error}") from error
    if data[list(needed)].isna().any().any() or data.duplicated(["trip_id", "timestamp"]).any():
        raise ValueError("Телеметрия содержит пропуски или повторные timestamps")
    records = []
    for _, frame in data.sort_values(["trip_id", "timestamp"]).groupby("trip_id", sort=False):
        frame = frame.reset_index(drop=True)

        def evaluate(node):
            if "children" in node:
                masks = [evaluate(child) for child in node["children"]]
                result = np.logical_and.reduce(masks) if node["operator"] == "AND" else np.logical_or.reduce(masks)
            else:
                field, op, value = node["field"], node["operator"], node["value"]
                if field in CONTEXT_FIELDS:
                    result = np.full(len(frame), (context[field] == value) if op == "==" else (context[field] != value))
                elif field == "time_window":
                    start, end = _window(value)
                    minute = (frame.timestamp.dt.hour * 60 + frame.timestamp.dt.minute).to_numpy()
                    result = ((minute >= start) | (minute < end)) if start > end else ((minute >= start) & (minute < end))
                elif field == "crash":
                    result = _crash_mask(frame, value)
                else:
                    values = frame.gyro_z.abs().to_numpy() if field == "abs_gyro_z" else frame[field].to_numpy()
                    compare = {">": np.greater, ">=": np.greater_equal, "<": np.less, "<=": np.less_equal,
                               "==": np.equal, "!=": np.not_equal}
                    result = compare[op](values, value)
            return ~result if node.get("negate") else result

        mask = evaluate(document["expression"])
        gaps = frame.timestamp.diff().ne(pd.Timedelta(seconds=1)).to_numpy()
        starts = np.flatnonzero(mask & (np.r_[True, ~mask[:-1]] | gaps))
        ends = np.flatnonzero(mask & (np.r_[~mask[1:], True] | np.r_[gaps[1:], True])) + 1
        for start, end in zip(starts, ends):
            duration = int(end - start)
            if duration < document["min_duration_sec"]:
                continue
            sample, last = frame.iloc[start], frame.iloc[end - 1]
            text = (f"Совпали условия: {expression_text(document['expression'])}. "
                    f"Эпизод {sample.timestamp:%H:%M:%S}–{last.timestamp:%H:%M:%S}, {duration} с. "
                    f"Скорость в начале {sample.speed_kmh:.1f}, в конце {last.speed_kmh:.1f} км/ч.")
            records.append({"trip_id": sample.trip_id, "timestamp": sample.timestamp, "event_type": "CUSTOM_RULE",
                            "value": float(sample.speed_kmh), "lat": sample.lat, "lon": sample.lon,
                            "severity": document["severity"], "name": document["name"].strip(),
                            "description": text, "duration_sec": duration})
    return pd.DataFrame(records, columns=columns)


def suggest_expressions(telemetry):
    """Build explainable local suggestions, including a trip-derived percentile."""
    speed = pd.to_numeric(telemetry.get("speed_kmh", pd.Series(dtype=float)), errors="coerce")
    moving = speed[speed.gt(5) & np.isfinite(speed)]
    percentile = float(moving.quantile(.9)) if not moving.empty else 60.0
    limit = max(1, int(round(percentile)))
    speed_help = (f"Порог {limit} км/ч: округлённый 90-й перцентиль скорости при движении в этой поездке. "
                  "Это отклонение от её профиля, а не ПДД.") if not moving.empty else (
                      "В поездке нет отсчётов движения быстрее 5 км/ч. Предложен стартовый порог 60 км/ч; статистический порог не рассчитан.")
    definitions = [
        ("Дождь и манёвры", "Находит торможения и ускорения на мокрой дороге.",
         group("AND", condition("weather"), group("OR", condition("braking", value=-.3), condition("acceleration", value=.3)))),
        ("Ночная активность", "Ночное окно и хотя бы один активный манёвр или превышение скорости.",
         group("AND", condition("night"), group("OR", condition("speed"), condition("braking"), condition("acceleration")))),
        ("Проверка ДТП", "Удар выше 3g и остановка после движения в течение двух секунд.", group("AND", condition("crash"))),
        ("Нетипичная скорость", speed_help,
         group("AND", condition("speed", value=limit))),
    ]
    return [{"title": title, "help": help_text,
             "document": {**default_document(), "name": title, "expression": deepcopy(expression)}}
            for title, help_text, expression in definitions]
