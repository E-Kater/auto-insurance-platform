"""Offline OSM road geometries and distance-based coordinate interpolation."""

import json
from pathlib import Path

import numpy as np


ROUTE_PATH = Path(__file__).resolve().parents[1] / "data" / "routes_moscow.json"
ROAD_DATA = json.loads(ROUTE_PATH.read_text(encoding="utf-8"))
ROUTES = ROAD_DATA["routes"]


class Route:
    """Follow connected nodes from one directed OSM carriageway, in metres."""

    def __init__(self, name: str):
        self.name = name
        self.metadata = ROUTES[name]
        self.points = np.asarray([ROAD_DATA["nodes"][str(node)] for node in self.metadata["node_ids"]])
        lat, lon = np.radians(self.points).T
        a = np.sin(np.diff(lat) / 2) ** 2
        a += np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(np.diff(lon) / 2) ** 2
        lengths = 2 * 6_371_000 * np.arcsin(np.sqrt(a))
        if (lengths <= 0).any():
            raise ValueError(f"Нулевой отрезок в маршруте {name}")
        self.distances = np.r_[0.0, np.cumsum(lengths)]
        self.length = self.distances[-1]
        self.closed = self.metadata["closed"]

    def coordinates(self, distance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate along every OSM vertex; never connect distant anchors."""
        if (distance < -0.01).any() or (distance > self.length + 0.01).any():
            raise ValueError(f"Выход за границы маршрута {self.name}")
        return tuple(np.interp(distance, self.distances, self.points[:, axis]) for axis in (0, 1))

    def project(self, coordinates: np.ndarray) -> np.ndarray:
        """Project locally for distance-to-centreline QA, with centimetre rounding."""
        origin = self.points[0]
        scale = np.array([6_371_000 * np.pi / 180,
                          6_371_000 * np.pi / 180 * np.cos(np.radians(origin[0]))])
        return (np.asarray(coordinates) - origin) * scale

    def locate(self, coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return along-road offsets and lateral deviations in bounded chunks."""
        line = self.project(self.points)
        starts, vectors = line[:-1], np.diff(line, axis=0)
        squared_length = (vectors ** 2).sum(axis=1)
        points = self.project(coordinates)
        offsets, deviations = [], []
        for offset in range(0, len(points), 256):
            delta = points[offset:offset + 256, None, :] - starts[None, :, :]
            fraction = np.clip((delta * vectors).sum(axis=2) / squared_length, 0, 1)
            error = delta - fraction[:, :, None] * vectors
            squared_error = (error ** 2).sum(axis=2)
            index = squared_error.argmin(axis=1)
            row = np.arange(len(index))
            deviations.extend(np.sqrt(squared_error[row, index]))
            offsets.extend(self.distances[index] + fraction[row, index] * np.diff(self.distances)[index])
        return np.asarray(offsets), np.asarray(deviations)

    def deviation_m(self, coordinates: np.ndarray) -> np.ndarray:
        """Shortest point-to-polyline distance, in metres."""
        return self.locate(coordinates)[1]
