"""Build offline, directed Moscow routes from an approved Overpass JSON export.

Usage: python scripts/build_road_routes.py --input /path/to/overpass.json
This maintenance script and the telemetry generator do not access the network.
Each output segment retains its OSM way/node IDs for independent verification.
"""

import argparse
from collections import defaultdict
import heapq
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GARDEN_NAMES = {
    "Садовая-Кудринская улица", "Большая Садовая улица", "Садовая-Триумфальная улица",
    "Садовая-Каретная улица", "Садовая-Самотёчная улица", "Садовая-Сухаревская улица",
    "Малая Сухаревская площадь", "Большая Сухаревская площадь", "Садовая-Спасская улица",
    "Садовая-Черногрязская улица", "улица Земляной Вал", "площадь Земляной Вал",
    "Таганская площадь", "Нижняя Краснохолмская улица", "улица Зацепский Вал",
    "Валовая улица", "Житная улица", "улица Коровий Вал", "улица Крымский Вал",
    "Крымский проезд", "Зубовский бульвар", "Смоленский бульвар",
    "Смоленская-Сенная площадь", "Новинский бульвар", "Самотёчная эстакада",
    "Садовое кольцо", "Самотёчная площадь", "Кудринская площадь", "Смоленская площадь",
    "Новоарбатский тоннель", "Октябрьский тоннель", "Калужская площадь", "Зубовская площадь",
    "Гончарный проезд", "Серпуховская площадь",
}
CORRIDORS = {
    "Тверская": {"Тверская улица", "1-я Тверская-Ямская улица", "площадь Тверская Застава",
                 "Ленинградский проспект", "Ленинградский тоннель"},
    "Ленинградский": {"Ленинградский проспект", "Ленинградский тоннель", "Ленинградское шоссе"},
    "Кутузовский": {"Кутузовский проспект", "Можайское шоссе"},
    "Садовое кольцо": GARDEN_NAMES,
    "Набережные и мосты": {
        *GARDEN_NAMES,
        "Пречистенская набережная", "Кремлёвская набережная", "Москворецкая набережная",
        "Котельническая набережная", "Гончарная набережная", "Нижняя Краснохолмская улица",
        "Космодамианская набережная", "Раушская набережная", "Софийская набережная",
        "Болотная набережная", "Берсеневская набережная", "Якиманская набережная",
        "улица Большая Якиманка", "улица Большая Полянка", "улица Серафимовича",
        "улица Крымский Вал", "Крымский проезд", "Крымская площадь",
    },
    "Бульвары и Яуза": {
        "Гоголевский бульвар", "Никитский бульвар", "Тверской бульвар", "Страстной бульвар",
        "Петровский бульвар", "Рождественский бульвар", "Сретенский бульвар",
        "Чистопрудный бульвар", "Покровский бульвар", "Яузский бульвар", "Яузская улица",
        "площадь Арбатские Ворота", "площадь Никитские Ворота", "Тургеневская площадь",
        "площадь Яузские Ворота", "площадь Покровские Ворота", "Трубная площадь",
        "Николоямская набережная", "Андроньевская набережная", "Костомаровская набережная",
        "Золоторожская набережная", "Красноказарменная набережная", "Лефортовская набережная",
        "Головинская набережная", "Госпитальная набережная", "Рубцовская набережная",
    },
}
# (latitude, longitude, desired heading in degrees clockwise from north).
# Headings select the correct one-way carriageway, rather than snapping to
# whichever of the two opposite lanes happens to be slightly closer.
ANCHORS = {
    "Тверская": [(55.7579, 37.6145, 325), (55.8020, 37.5270, 310)],
    "Ленинградский": [(55.7780, 37.5800, 325), (55.8720, 37.4720, 345)],
    "Кутузовский": [(55.7495, 37.5630, 265), (55.7140, 37.3900, 270)],
    "Садовое кольцо": [
        (55.7665, 37.5910, 60), (55.7733, 37.6180, 90),
        (55.7720, 37.6450, 130), (55.7550, 37.6560, 180),
        (55.7395, 37.5920, 335),
        (55.7525, 37.5840, 0), (55.7665, 37.5910, 60),
    ],
    "МКАД": [
        (55.7130, 37.3850, 0), (55.8000, 37.3900, 30),
        (55.8800, 37.4800, 70), (55.9000, 37.6500, 110),
        (55.8400, 37.8100, 160), (55.7300, 37.8400, 195),
        (55.6000, 37.7300, 240), (55.5750, 37.5700, 285),
        (55.6300, 37.4000, 330), (55.7130, 37.3850, 0),
    ],
    "Набережные и мосты": [
        (55.7398, 37.6020, 65), (55.7484, 37.6170, 85),
        (55.7410, 37.6470, 175), (55.7395, 37.5920, 335),
        (55.7525, 37.5840, 0),
    ],
    "Бульвары и Яуза": [
        (55.7474, 37.6005, 0), (55.7650, 37.6050, 65),
        (55.7665, 37.6280, 110), (55.7590, 37.6460, 180),
        (55.7480, 37.6460, 95), (55.7505, 37.6630, 45),
        (55.7660, 37.6850, 25), (55.7870, 37.7000, 30),
    ],
}


def distance(a, b):
    """Haversine edge length in metres."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2
    h += math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(h))


def forward_only(tags):
    """Honor explicit one-way tags and the motorway/roundabout defaults."""
    value = tags.get("oneway", "")
    if value == "-1":
        return -1
    if value in ("no", "0", "false"):
        return 0
    return int(value in ("yes", "1", "true") or tags.get("highway") == "motorway"
               or tags.get("junction") == "roundabout")


class RoadGraph:
    def __init__(self, source):
        self.nodes, self.ways, self.edges = {}, {}, defaultdict(list)
        for way in source["elements"]:
            if way["type"] != "way" or "geometry" not in way:
                continue
            tags = way.get("tags", {})
            if any(tags.get(key) in ("no", "private") for key in ("access", "vehicle", "motor_vehicle")):
                continue
            self.ways[way["id"]] = way
            for node, coordinate in zip(way["nodes"], way["geometry"]):
                self.nodes[node] = (coordinate["lat"], coordinate["lon"])
            direction = forward_only(tags)
            for a, b in zip(way["nodes"], way["nodes"][1:]):
                length = distance(self.nodes[a], self.nodes[b])
                if direction != -1:
                    self.edges[a].append((b, length, way["id"]))
                if direction != 1:
                    self.edges[b].append((a, length, way["id"]))

    def preferred(self, way_id, route_name):
        tags = self.ways[way_id]["tags"]
        if route_name == "МКАД":
            return (tags.get("name", "").startswith("МКАД,")
                    and tags.get("highway") in ("motorway", "trunk"))
        return tags.get("name") in CORRIDORS[route_name] and not tags["highway"].endswith("_link")

    def nearest(self, anchor, route_name):
        lat, lon, heading = anchor
        candidates = []
        for node, edges in self.edges.items():
            point = self.nodes[node]
            for target, _, way_id in edges:
                if not self.preferred(way_id, route_name):
                    continue
                next_point = self.nodes[target]
                bearing = math.degrees(math.atan2((next_point[1] - point[1]) * math.cos(math.radians(lat)),
                                                  next_point[0] - point[0])) % 360
                if abs((bearing - heading + 180) % 360 - 180) <= 65:
                    candidates.append((distance((lat, lon), point), node))
                    break
        if not candidates:
            raise ValueError(f"Нет подходящей проезжей части для {route_name}: {anchor}")
        return min(candidates)[1]

    def path(self, start, end, route_name):
        """Prefer the named corridor; connectors must still be real OSM edges."""
        queue, best, previous = [(0.0, start)], {start: 0.0}, {}
        while queue:
            cost, node = heapq.heappop(queue)
            if cost != best[node]:
                continue
            if node == end:
                break
            for target, length, way_id in self.edges[node]:
                preferred = self.preferred(way_id, route_name)
                if route_name == "МКАД" and not preferred:
                    continue
                # Unnamed primary segments are usually bridges/intersections
                # on the same arterial, not a reason to take an entire ring.
                tags = self.ways[way_id]["tags"]
                connector = not tags.get("name") and tags["highway"].startswith(("primary", "trunk"))
                multiplier = 1 if preferred else (1.2 if connector else 10)
                candidate = cost + length * multiplier
                if candidate < best.get(target, math.inf):
                    best[target] = candidate
                    previous[target] = (node, way_id)
                    heapq.heappush(queue, (candidate, target))
        if end not in best:
            raise ValueError(f"Нет связного пути {route_name}: {start} → {end}")
        nodes, ways = [end], []
        while nodes[-1] != start:
            node, way = previous[nodes[-1]]
            nodes.append(node)
            ways.append(way)
        return list(reversed(nodes)), list(reversed(ways))


def build(source):
    """Return reproducible routes plus the original source ways used by them."""
    graph, routes, used_ways = RoadGraph(source), {}, set()
    for name, anchors in ANCHORS.items():
        endpoints = [graph.nearest(anchor, name) for anchor in anchors]
        nodes, edge_ways = [endpoints[0]], []
        for start, end in zip(endpoints, endpoints[1:]):
            leg, ways = graph.path(start, end, name)
            nodes.extend(leg[1:])
            edge_ways.extend(ways)
        length = sum(distance(graph.nodes[a], graph.nodes[b]) for a, b in zip(nodes, nodes[1:]))
        used_ways.update(edge_ways)
        routes[name] = {"node_ids": nodes, "edge_way_ids": edge_ways,
                        "closed": nodes[0] == nodes[-1], "length_m": round(length, 3)}
        names = sorted({graph.ways[way]["tags"].get("name", "без названия") for way in edge_ways})
        print(f"{name}: {len(nodes)} точек, {length / 1000:.2f} км, замкнут={nodes[0] == nodes[-1]}")
        print("  Дороги: " + ", ".join(names[:8]) + (f" … (всего {len(names)})" if len(names) > 8 else ""))
    source_ways, nodes = {}, {}
    for way_id in sorted(used_ways):
        way = graph.ways[way_id]
        source_ways[str(way_id)] = {"nodes": way["nodes"], "tags": way["tags"]}
        nodes.update({str(node): graph.nodes[node] for node in way["nodes"]})
    return {
        "source": {"provider": "OpenStreetMap", "license": "ODbL-1.0",
                   "attribution": "© OpenStreetMap contributors", "url": "https://www.openstreetmap.org/copyright",
                   "endpoint": "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
                   "osm_base_timestamp": source["osm3s"]["timestamp_osm_base"]},
        "nodes": nodes, "source_ways": source_ways, "routes": routes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "routes_moscow.json")
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    if source.get("remark") or not source.get("elements"):
        raise SystemExit("Неполная выгрузка Overpass")
    result = build(source)
    args.output.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
