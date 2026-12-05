"""Exercise nested Boolean logic, context, durations and trip-derived suggestions."""

from copy import deepcopy
from pathlib import Path
from time import perf_counter
import unittest

import pandas as pd

from src.logical_rules import (apply_expression, condition, default_document, expression_text,
                               group, suggest_expressions, validate_expression)

ROOT = Path(__file__).resolve().parents[1]


def samples():
    return pd.DataFrame({"trip_id": "TEST", "timestamp": pd.date_range("2026-12-02 23:00:00", periods=6, freq="s"),
                         "lat": 55.75, "lon": 37.61, "speed_kmh": [10, 130, 80, 40, 0, 0],
                         "accel_x": [0, 0, -.5, 0, 0, 0], "accel_z": [1, 1, 1, 4, 1, 1],
                         "gyro_z": [0, -.4, 0, 0, 0, 0]})


def document(expression, **updates):
    return {**default_document(), "expression": expression, **updates}


class LogicalRulesTests(unittest.TestCase):
    def test_nested_and_or_not_require_simultaneous_conditions(self):
        frame = samples()
        original = frame.copy(deep=True)
        tree = group("AND", condition("weather"), group("OR", condition("speed"), condition("braking")))
        events = apply_expression(frame, document(tree), {"weather": "дождь"})
        self.assertEqual(len(events), 1)
        self.assertEqual(events.duration_sec.item(), 2)
        self.assertEqual(events.timestamp.item(), frame.timestamp.iloc[1])
        self.assertIn("Погода = дождь И", events.description.item())
        self.assertIn("Ускорение >", expression_text(condition("acceleration")))
        self.assertTrue(apply_expression(frame, document(tree), {"weather": "ясно"}).empty)
        # Braking and speeding happen on different seconds: AND must not match.
        self.assertTrue(apply_expression(frame, document(group("AND", condition("speed"), condition("braking")))).empty)
        tree = group("AND", condition("night"), {**condition("speed"), "negate": True})
        events = apply_expression(frame, document(tree))
        self.assertEqual(events.duration_sec.tolist(), [1, 4])
        pd.testing.assert_frame_equal(frame, original)

    def test_absolute_turn_crash_and_group_negation(self):
        frame = samples()
        events = apply_expression(frame, document(group("AND", condition("turn"))))
        self.assertEqual(events.timestamp.item(), frame.timestamp.iloc[1])
        events = apply_expression(frame, document(group("AND", condition("crash"))))
        self.assertEqual(events.timestamp.item(), frame.timestamp.iloc[3])
        tree = {**group("OR", condition("speed"), condition("braking")), "negate": True}
        events = apply_expression(frame, document(tree))
        self.assertEqual(events.duration_sec.tolist(), [1, 3])
        self.assertTrue(expression_text(tree).startswith("НЕ ("))

    def test_duration_gaps_and_trip_boundaries(self):
        frame = samples()
        tree = group("AND", condition("speed", value=5))
        self.assertEqual(len(apply_expression(frame, document(tree, min_duration_sec=4))), 1)
        self.assertTrue(apply_expression(frame, document(tree, min_duration_sec=5)).empty)
        frame.loc[2:, "timestamp"] += pd.Timedelta(seconds=1)
        self.assertTrue(apply_expression(frame, document(tree, min_duration_sec=3)).empty)
        frame.loc[2:, "trip_id"] = "OTHER"
        frame.loc[2:, "timestamp"] -= pd.Timedelta(seconds=1)
        self.assertTrue(apply_expression(frame, document(tree, min_duration_sec=3)).empty)

    def test_invalid_or_missing_context_is_not_treated_as_a_match(self):
        with self.assertRaisesRegex(ValueError, "контекст"):
            apply_expression(samples(), document({**condition("weather"), "negate": True}))
        trees = [group("AND"), {"field": "__import__", "operator": ">", "value": 0},
                 {"field": [], "operator": ">", "value": 1}, condition("speed", value=float("nan")),
                 condition("weather", value="снег"), condition("night", value="25:00-06:00"),
                 condition("speed", operator="eval")]
        for tree in trees:
            with self.subTest(tree=tree), self.assertRaises(ValueError):
                validate_expression(document(tree))
        deep = condition("speed")
        for _ in range(8):
            deep = group("AND", deep)
        with self.assertRaisesRegex(ValueError, "64 блоков"):
            validate_expression(document(deep))
        invalid = samples(); invalid.loc[1, "speed_kmh"] = float("nan")
        with self.assertRaises(ValueError):
            apply_expression(invalid, default_document())

    def test_suggestions_use_actual_moving_speed_percentile(self):
        frame = samples(); frame["speed_kmh"] = [0, 10, 20, 30, 40, 50]
        suggestions = suggest_expressions(frame)
        self.assertEqual(suggestions[-1]["document"]["expression"]["children"][0]["value"], 46)
        self.assertIn("90-й перцентиль", suggestions[-1]["help"])
        stationary = suggest_expressions(frame.assign(speed_kmh=0))[-1]
        self.assertIn("статистический порог не рассчитан", stationary["help"])
        for suggestion in suggestions:
            validate_expression(suggestion["document"])
            apply_expression(frame, suggestion["document"], {"weather": "дождь", "traffic_level": "пробки"})

    def test_real_crash_template_and_speed(self):
        frame = pd.read_csv(ROOT / "data/telemetry.csv")
        frame = frame.loc[frame.trip_id.eq("T013")]
        doc = deepcopy(suggest_expressions(frame)[2]["document"])
        started = perf_counter()
        events = apply_expression(frame, doc)
        self.assertLess(perf_counter() - started, 2)
        self.assertEqual(len(events), 1)
        self.assertEqual(events.timestamp.item(), pd.Timestamp("2026-12-02 07:41:00"))
        self.assertEqual(events.event_type.item(), "CUSTOM_RULE")


if __name__ == "__main__":
    unittest.main()
