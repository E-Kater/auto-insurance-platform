"""Rule duration, signed turns, night windows, crash timing and label metrics."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from time import perf_counter
import unittest

import pandas as pd

from src.rules_engine import apply_rules, compare_with_labeled, load_rules

ROOT = Path(__file__).resolve().parents[1]


def samples(count=12):
    return pd.DataFrame({"trip_id": "TEST", "timestamp": pd.date_range("2026-12-02 12:00:00", periods=count, freq="s"),
                         "lat": 55.75, "lon": 37.61, "speed_kmh": 130.0,
                         "accel_x": 0.0, "accel_z": 1.0, "gyro_z": 0.0})


class RulesEngineTests(unittest.TestCase):
    def setUp(self):
        self.config = load_rules()

    def rule(self, name, **updates):
        rule = deepcopy(next(rule for rule in self.config["rules"] if rule["id"] == name))
        rule.update(updates)
        return [rule]

    def test_invalid_configuration_reports_the_problem(self):
        variants = []
        missing = deepcopy(self.config); del missing["rules"][0]["threshold"]
        variants.append((missing, "threshold"))
        operator = deepcopy(self.config); operator["rules"][0]["operator"] = "eval"
        variants.append((operator, "оператор"))
        duration = deepcopy(self.config); duration["rules"][0]["min_duration_sec"] = -1
        variants.append((duration, "min_duration_sec"))
        night = deepcopy(self.config); night["rules"][4]["threshold"] = "25:00-06:00"
        variants.append((night, "HH:MM"))
        duplicate = deepcopy(self.config); duplicate["rules"][1] = duplicate["rules"][0]
        variants.append((duplicate, "повторный"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rules.json"
            for value, message in variants:
                with self.subTest(message=message):
                    path.write_text(json.dumps(value), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load_rules(path)
            path.write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "прочитать"):
                load_rules(path)

    def test_minimum_duration_boundaries_gaps_and_nonmutation(self):
        frame = samples(10)
        original = frame.copy(deep=True)
        self.assertEqual(len(apply_rules(frame.iloc[:9], self.rule("SPEEDING"))), 0)
        self.assertEqual(len(apply_rules(frame, self.rule("SPEEDING"))), 1)
        pd.testing.assert_frame_equal(frame, original)
        frame.loc[5:, "timestamp"] += pd.Timedelta(seconds=1)
        self.assertTrue(apply_rules(frame, self.rule("SPEEDING")).empty)
        self.assertEqual(len(apply_rules(frame, self.rule("SPEEDING", min_duration_sec=0))), 2)
        frame["speed_kmh"] = 120
        self.assertTrue(apply_rules(frame, self.rule("SPEEDING", min_duration_sec=0)).empty)

    def test_signed_turn_and_braking_high_severity(self):
        frame = samples(1)
        frame["gyro_z"] = -.36
        event = apply_rules(frame, self.rule("SHARP_TURN")).iloc[0]
        self.assertEqual(event.value, -.36)
        frame["accel_x"] = -.7
        event = apply_rules(frame, self.rule("HARD_BRAKING")).iloc[0]
        self.assertEqual(event.severity, "high")

    def test_night_window_boundaries_and_midnight(self):
        frame = samples(4)
        frame["timestamp"] = pd.to_datetime(["2026-12-02 22:59:59", "2026-12-02 23:00:00",
                                             "2026-12-03 05:59:59", "2026-12-03 06:00:00"])
        events = apply_rules(frame, self.rule("NIGHT_DRIVING"))
        self.assertEqual(events.timestamp.dt.hour.tolist(), [23, 5])
        frame = samples(2)
        frame["timestamp"] = pd.to_datetime(["2026-12-02 23:59:59", "2026-12-03 00:00:00"])
        events = apply_rules(frame, self.rule("NIGHT_DRIVING"))
        self.assertEqual(len(events), 1)
        self.assertEqual(events.value.item(), 2)

    def test_crash_requires_stop_within_two_seconds_and_prior_motion(self):
        frame = samples(5)
        frame["speed_kmh"] = [50, 40, 30, 0, 0]
        frame.loc[1, "accel_z"] = 4
        events = apply_rules(frame, self.rule("CRASH"))
        self.assertEqual(len(events), 1)
        self.assertEqual(events.timestamp.item(), frame.timestamp.iloc[1])
        frame["speed_kmh"] = [50, 40, 30, 20, 0]
        self.assertTrue(apply_rules(frame, self.rule("CRASH")).empty)
        frame["speed_kmh"] = 0
        self.assertTrue(apply_rules(frame, self.rule("CRASH")).empty)
        frame["speed_kmh"] = [50, 0, 0, 0, 0]
        frame["accel_z"] = [1, 1, 4, 1, 1]
        self.assertTrue(apply_rules(frame, self.rule("CRASH")).empty)

    def test_reference_dataset_matches_and_calculation_is_under_two_seconds(self):
        frame = pd.read_csv(ROOT / "data/telemetry.csv")
        labels = pd.read_csv(ROOT / "data/events.csv")
        started = perf_counter()
        events = apply_rules(frame, self.config)
        self.assertLess(perf_counter() - started, 2)
        self.assertEqual(len(events), len(labels))
        scores = compare_with_labeled(events, labels)
        self.assertTrue(all(value["precision"] == value["recall"] == 1 for value in scores.values()))

    def test_duplicate_predictions_count_as_false_positives(self):
        event = apply_rules(samples(1), self.rule("SPEEDING", min_duration_sec=0))
        metrics = compare_with_labeled(pd.concat([event, event]), event)["SPEEDING"]
        self.assertEqual((metrics["precision"], metrics["recall"], metrics["fp"]), (.5, 1, 1))


if __name__ == "__main__":
    unittest.main()
