"""Crash parameters for the original demo and two additional driving stories."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CrashScenario:
    client_id: str
    start_time: str
    route_name: str
    after_seconds: int
    impact_g: float


CRASH_SCENARIOS = {
    "T013": CrashScenario("C005", "2026-12-02 07:40:00", "Садовое кольцо", 60, 4.0),
    "T016": CrashScenario("C006", "2026-12-03 20:15:00", "Набережные и мосты", 720, 4.6),
    "T019": CrashScenario("C007", "2026-12-02 23:10:00", "Бульвары и Яуза", 900, 5.2),
}
