"""Regressions for off-road trajectories and driving against one-way roads."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from road_routes import ROAD_DATA, Route
from validate_telemetry import audit, check_source_topology


class RoadTelemetryTests(unittest.TestCase):
    def test_all_trips_follow_source_roads_and_sensor_physics(self):
        result = audit()
        self.assertEqual(len(result["trips"]), 21)
        self.assertEqual(len(result["crashes"]), 3)
        self.assertTrue(all(row["after"]["max_distance_to_route_m"] < .02 for row in result["trips"]))

    def test_crash_regression_old_point_was_off_garden_ring(self):
        route = Route("Садовое кольцо")
        old_point = [[55.7707876, 37.5980102]]
        self.assertGreater(route.deviation_m(old_point)[0], 30)
        events = pd.read_csv(ROOT / "data/events.csv")
        crash = events.loc[events.event_type.eq("CRASH") & events.trip_id.eq("T013")]
        self.assertLess(route.deviation_m(crash[["lat", "lon"]].to_numpy())[0], .02)

    def test_reversed_one_way_carriageway_is_rejected(self):
        modified = deepcopy(ROAD_DATA)
        route = modified["routes"]["МКАД"]
        route["node_ids"].reverse()
        route["edge_way_ids"].reverse()
        with patch("validate_telemetry.ROAD_DATA", modified), patch("validate_telemetry.ROUTES", modified["routes"]):
            with self.assertRaisesRegex(AssertionError, "встречное направление"):
                check_source_topology()

    def test_straight_shortcut_between_osm_nodes_is_rejected(self):
        modified = deepcopy(ROAD_DATA)
        route = modified["routes"]["Садовое кольцо"]
        del route["node_ids"][1]
        del route["edge_way_ids"][0]
        with patch("validate_telemetry.ROAD_DATA", modified), patch("validate_telemetry.ROUTES", modified["routes"]):
            with self.assertRaisesRegex(AssertionError, "Срез"):
                check_source_topology()


if __name__ == "__main__":
    unittest.main()
