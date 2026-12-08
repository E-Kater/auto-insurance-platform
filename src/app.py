"""Streamlit trip viewer and rule editor: sensor charts, event maps and FNOL.

Run from the repository root: ``streamlit run src/app.py``.
Source CSVs are read-only; operational demo decisions are stored in SQLite.
There is no external claim creation or messaging. Times are local Moscow time.
"""

from html import escape
from pathlib import Path
from math import ceil, cos, radians, sin, sqrt

import pandas as pd
import numpy as np
import streamlit as st

from event_descriptions import EVENT_NAMES, describe_event
from rules_editor import render_rules_editor
from scoring_views import calculate_portfolio, render_portfolio, render_scoring
from photo_views import render_photo_analysis
from client_card import render_client_card
from business_views import render_business_workspace
from monitor_views import render_monitor
from usage_views import render_usage_tab, render_insurer_usage_tab
from portfolio_map import render_portfolio_map
from telemetry_views import render_tracker_health
from presentation import (AMBER, NAVY, TEAL, apply_presentation, render_brand,
                          render_footer, render_header, style_map)
from usage_tariff import (BASE_RATE_PER_MINUTE_RUB, HOURLY_RATE_RUB, NIGHT_FACTOR,
                          telemetry_quality, _trip_minutes)

try:
    import folium
    from streamlit_folium import st_folium
    from map_playback import TripPlayback
except ImportError:
    folium = None
    st_folium = None


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MONTHS = ("янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек")
CSV_COLUMNS = {
    "clients": ["client_id", "name", "product", "driving_experience_years"],
    "policies": ["policy_id", "client_id", "deductible_rub"],
    "trackers": ["tracker_id", "policy_id", "client_id", "model", "serial_number", "status"],
    "trips": ["trip_id", "client_id", "policy_id", "start_time", "end_time",
              "weather", "traffic_level", "route_name", "has_crash"],
    "telemetry": ["trip_id", "timestamp", "lat", "lon", "speed_kmh", "accel_z"],
    "events": ["trip_id", "timestamp", "event_type", "value", "lat", "lon", "severity"],
}
EVENT_COLORS = {
    "SPEEDING": "#f97316", "HARD_BRAKING": "#eab308", "HARD_ACCEL": "#38bdf8",
    "SHARP_TURN": "#a855f7", "NIGHT_DRIVING": "#6b7280", "CRASH": "#dc2626",
}


@st.cache_data(show_spinner=False)
def read_csv(path: Path, modified_ns: int) -> pd.DataFrame:
    """Cache parsed CSVs; modification time invalidates stale cached content."""
    frame = pd.read_csv(path, encoding="utf-8")
    missing = set(CSV_COLUMNS[path.stem]) - set(frame.columns)
    if missing:
        raise ValueError(f"Отсутствуют поля: {', '.join(sorted(missing))}")
    date_columns = ("start_time", "end_time") if path.stem == "trips" else ("timestamp",)
    for column in date_columns:
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], format="%Y-%m-%d %H:%M:%S")
    if "has_crash" in frame:
        values = frame["has_crash"].astype("string").str.lower()
        if not values.isin(["true", "false"]).all():
            raise ValueError("has_crash должен быть true или false")
        frame["has_crash"] = values.eq("true")
    return frame


def load_data() -> dict[str, pd.DataFrame]:
    """Load portfolio and trips; missing sensor/event files degrade gracefully."""
    data = {}
    for name, columns in CSV_COLUMNS.items():
        path = DATA_DIR / f"{name}.csv"
        try:
            data[name] = read_csv(path, path.stat().st_mtime_ns)
        except (OSError, ValueError, UnicodeError) as error:
            message = f"Не удалось прочитать data/{name}.csv: {error}"
            if name in ("clients", "policies", "trips"):
                st.error(message)
                st.stop()
            st.warning(message)
            data[name] = pd.DataFrame(columns=columns)
    return data


def format_trip(trip: pd.Series) -> str:
    """Format departure in Russian independently of the operating system locale."""
    start = trip["start_time"]
    return (f"{start.day} {MONTHS[start.month - 1]} {start:%H:%M} — "
            f"{trip['weather']}, {trip['traffic_level']}, {trip['route_name']}")


def render_sidebar(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Select a client and one of their trips, then display policy details."""
    clients = data["clients"].set_index("client_id", drop=False)
    if clients.empty:
        st.warning("Список клиентов пуст.")
        st.stop()
    with st.sidebar:
        render_brand()
        st.subheader("Клиент и поездка")
        client_id = st.selectbox(
            "Клиент", clients.index.tolist(), key="client_id",
            format_func=lambda value: (
                f"{value} — {clients.loc[value, 'name']} ({clients.loc[value, 'product']})"
            ),
        )
        client = clients.loc[client_id]
        client_trips = data["trips"].loc[data["trips"]["client_id"].eq(client_id)]
        all_trips = data["trips"]
        if all_trips.empty:
            st.warning("Список поездок пуст.")
            st.stop()
        minimum = pd.to_datetime(all_trips.start_time).min().date()
        maximum = pd.to_datetime(all_trips.start_time).max().date()
        date_range = st.date_input("Даты начала поездки", value=(minimum, maximum),
                                   min_value=minimum, max_value=maximum, key="trip_date_range")
        if not isinstance(date_range, tuple) or len(date_range) != 2:
            st.caption("Выберите обе границы периода.")
            st.stop()
        date_from, date_to = date_range
        if date_from > date_to:
            st.warning("Начало периода не может быть позже его окончания.")
            st.stop()
        trips = client_trips.loc[pd.to_datetime(client_trips.start_time).dt.date.between(date_from, date_to)]
        trips = trips.sort_values("start_time").set_index("trip_id", drop=False)
        if trips.empty:
            st.warning(f"У клиента нет поездок с {date_from:%d.%m.%Y} по {date_to:%d.%m.%Y}. Расширьте период.")
            st.stop()
        # A client-specific key prevents a previous client's trip selection
        # from leaking into the new list. Streamlit reruns update the map.
        trip_key = f"trip_id_{client_id}"
        if st.session_state.get(trip_key) not in trips.index:
            st.session_state[trip_key] = trips.index[0]
        trip_id = st.selectbox(
            "Поездка", trips.index.tolist(), key=trip_key,
            format_func=lambda value: format_trip(trips.loc[value]),
        )
        trip = trips.loc[trip_id]
        st.session_state["selected_client_id"] = client_id
        st.session_state["selected_trip_id"] = trip_id
        policy = data["policies"].loc[
            data["policies"]["client_id"].eq(client_id)
            & data["policies"]["policy_id"].eq(trip["policy_id"])
        ]
        st.divider()
        st.subheader("Карточка клиента")
        render_client_card(client, None if policy.empty else policy.iloc[0])
        st.caption("Демонстрационные данные · МСК\n\nВыбранный клиент общий для всех разделов.")
    return trip


def find_crash(telemetry: pd.DataFrame, events: pd.DataFrame) -> pd.Series | None:
    """Find recorded crash evidence, falling back to sensors if events are absent."""
    crashes = events.loc[events["event_type"].eq("CRASH")]
    if not crashes.empty:
        return crashes.loc[crashes["value"].abs().idxmax()]
    if telemetry.empty:
        return None
    stopped = telemetry["speed_kmh"].le(0.01) & telemetry["speed_kmh"].shift().gt(1)
    impacts = telemetry.loc[telemetry["accel_z"].gt(3) & stopped]
    if impacts.empty:
        return None
    impact = impacts.loc[impacts["accel_z"].idxmax()].copy()
    impact["value"] = impact["accel_z"]
    return impact


def render_fnol(trip: pd.Series, telemetry: pd.DataFrame, events: pd.DataFrame) -> None:
    """Display the demo FNOL card above the map for the labelled crash trip."""
    if not trip["has_crash"]:
        return
    crash = find_crash(telemetry, events)
    if crash is None:
        st.warning("Поездка отмечена как ДТП, но данные удара отсутствуют.")
        render_photo_analysis(trip)
        return
    st.error(
        f"ДТП зафиксировано автоматически. Время: {crash['timestamp']:%H:%M:%S}. "
        f"Сила удара: {crash['value']:.1f} g. "
        f"Координаты: {crash['lat']:.6f}, {crash['lon']:.6f}. Дело создано (FNOL)."
    )
    st.info("Клиент ещё не звонил — уведомление ушло в систему")
    render_photo_analysis(trip)


def build_map(telemetry: pd.DataFrame, events: pd.DataFrame, thresholds=None) -> "folium.Map":
    """Build the route, Russian event explanations and a browser-side car player."""
    telemetry = telemetry.sort_values("timestamp")
    if len(telemetry) > 4000:
        # Bound browser payload size for long/high-frequency trips. Keep endpoints.
        positions = np.linspace(0, len(telemetry) - 1, 4000, dtype=int)
        telemetry = telemetry.iloc[np.unique(positions)]
    center = telemetry[["lat", "lon"]].mean().tolist()
    route_map = folium.Map(location=center, zoom_start=12, control_scale=True)
    style_map(route_map)
    route_layer = folium.FeatureGroup(name="Маршрут").add_to(route_map)
    folium.PolyLine(
        telemetry[["lat", "lon"]].to_numpy().tolist(), color=TEAL, weight=4,
    ).add_to(route_layer)
    event_layer = folium.FeatureGroup(name="События").add_to(route_map)
    # A red crash must remain visible over coincident braking markers.
    ordered = events.assign(is_crash=events["event_type"].eq("CRASH")).sort_values("is_crash")
    event_markers, playback_events = [], []
    for _, event in ordered.iterrows():
        kind = event["event_type"]
        color = EVENT_COLORS.get(kind, "#6b7280")
        title = EVENT_NAMES.get(kind, str(event.get("name", "Совпадение условий")))
        if kind == "CUSTOM_RULE":
            color = "#0d9488"
        explanation = describe_event(event, telemetry, thresholds=thresholds)
        popup = (f"<b>{escape(title)}</b><br>"
                 f"Время: {event['timestamp']:%H:%M:%S}"
                 f"<p style='margin:8px 0 0;line-height:1.45'>{escape(explanation)}</p>")
        marker = folium.CircleMarker(
            location=[event["lat"], event["lon"]], radius=12 if kind == "CRASH" else 6,
            color=color, weight=3 if kind == "CRASH" else 2,
            fill=True, fill_color=color, fill_opacity=0.9,
            popup=folium.Popup(popup, max_width=360), tooltip=escape(title),
        ).add_to(event_layer)
        event_markers.append(marker)
        playback_events.append({
            "time": (event["timestamp"] - telemetry["timestamp"].iloc[0]).total_seconds(),
            "type": kind, "name": title, "description": explanation,
        })
    folium.LayerControl(collapsed=True, position="bottomright").add_to(route_map)
    # The player fits the map on first visibility, including initially hidden tabs.
    TripPlayback(telemetry, playback_events, event_markers).add_to(route_map)
    return route_map


def render_map(trip_id: str, telemetry: pd.DataFrame, events: pd.DataFrame, *, key_prefix="map", thresholds=None) -> None:
    """Render Folium without map-click reruns, or use Streamlit's fallback map."""
    st.subheader("Маршрут и события")
    if telemetry.empty:
        st.warning("Для выбранной поездки нет телеметрии — маршрут недоступен.")
        return
    if folium is None or st_folium is None:
        st.warning("Folium или streamlit-folium недоступен. Показана упрощённая карта.")
        st.map(telemetry[["lat", "lon"]], zoom=12, use_container_width=True)
        return
    st_folium(
        build_map(telemetry, events, thresholds), key=f"{key_prefix}_{trip_id}", height=560,
        use_container_width=True, returned_objects=[],
    )
    if "duration_sec" in events:
        st.caption("Бирюзовые маркеры — совпадения логического выражения.")
    else:
        st.caption("🟠 Превышение · 🟡 Резкое торможение · 🔵 Резкое ускорение · 🟣 Резкий поворот · ⚪ Ночь · 🔴 ДТП")


def render_charts(telemetry: pd.DataFrame, events: pd.DataFrame) -> None:
    """Show timestamp-indexed speed and impact charts with trip metrics."""
    st.subheader("Скорость, км/ч")
    if not telemetry.empty:
        samples = telemetry.set_index("timestamp")
        if len(samples) > 5000:
            samples = samples.resample(f"{max(1, int(len(samples) / 2500))}s").agg({
                "speed_kmh": "max", "accel_z": "max", "accel_x": "min", "accel_y": "max", "gyro_z": "max"
            }).dropna(how="all")
        st.line_chart(samples[["speed_kmh"]], height=210, color=TEAL,
                      x_label="Время", y_label="км/ч")
    else:
        st.caption("Нет данных для графика скорости.")
    st.subheader("Вертикальное ускорение, g")
    if not telemetry.empty:
        st.line_chart(samples[["accel_z"]], height=210, color=AMBER,
                      x_label="Время", y_label="g")
    else:
        st.caption("Нет данных для графика ускорения.")
    count, speed, impact = st.columns(3)
    count.metric("Событий", len(events))
    speed.metric("Макс. скорость", f"{telemetry['speed_kmh'].max():.1f} км/ч" if not telemetry.empty else "—")
    impact.metric("Макс. |accel_z|", f"{telemetry['accel_z'].abs().max():.1f} g" if not telemetry.empty else "—")
    if not telemetry.empty and {"accel_x", "accel_y", "gyro_z"}.issubset(telemetry.columns):
        with st.expander("Манёвры и повороты"):
            samples = telemetry.set_index("timestamp")
            st.markdown("**Продольное и поперечное ускорение, g**")
            st.line_chart(samples[["accel_x", "accel_y"]], height=230,
                          color=[TEAL, NAVY])
            st.caption("Продольная ось показывает разгон и торможение; поперечная — боковую нагрузку в поворотах.")
            st.markdown("**Угловая скорость поворота, рад/с**")
            st.line_chart(samples[["gyro_z"]], height=190, color="#7970aa")
            st.caption("Резкие пики помогают разбирать манёвры. Оценивать их следует вместе со скоростью, маршрутом и дорожной обстановкой.")


def _route_distance_km(samples: pd.DataFrame) -> float:
    """Sum great-circle distances between received consecutive GPS points."""
    if len(samples) < 2:
        return 0.0
    coords = samples[["lat", "lon"]].astype(float).to_numpy()
    lat1, lon1 = coords[:-1, 0], coords[:-1, 1]
    lat2, lon2 = coords[1:, 0], coords[1:, 1]
    dlat = (lat2 - lat1) * radians(1)
    dlon = (lon2 - lon1) * radians(1)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1 * radians(1)) * np.cos(lat2 * radians(1)) * np.sin(dlon / 2) ** 2
    # Do not bridge telemetry gaps: a lost interval is not a measured route.
    seconds = pd.to_datetime(samples.timestamp).diff().dt.total_seconds().to_numpy()[1:]
    distances = 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return float(distances[seconds <= 2].sum())


def render_trip_summary(trip: pd.Series, telemetry: pd.DataFrame, events: pd.DataFrame) -> None:
    """Summarize route, evidence quality and illustrative variable trip costs."""
    st.subheader("Сводка поездки")
    if telemetry.empty:
        st.warning("Нет телеметрии для расчёта расстояния и длительности.")
        return
    samples = telemetry.sort_values("timestamp")
    day_minutes, night_minutes = _trip_minutes(samples)
    moving = day_minutes + night_minutes
    elapsed = max(0.0, (pd.Timestamp(trip.end_time) - pd.Timestamp(trip.start_time)).total_seconds() / 60)
    quality = telemetry_quality(samples, trip.start_time, trip.end_time)
    distance = _route_distance_km(samples)
    average = distance * 60 / moving if moving else 0
    minute_cost = BASE_RATE_PER_MINUTE_RUB * (day_minutes + night_minutes * NIGHT_FACTOR)
    hours = max(1, int(ceil(elapsed / 60))) if elapsed else 0
    hourly_cost = hours * HOURLY_RATE_RUB * (NIGHT_FACTOR if trip.start_time.hour >= 23 or trip.start_time.hour < 6 else 1)
    with st.container(key="trip_kpis"):
        columns = st.columns(6)
        columns[0].metric("Маршрут", f"{distance:.1f} км")
        columns[1].metric("В движении", f"{moving:.1f} мин", f"из {elapsed:.0f} мин поездки")
        columns[2].metric("Средняя скорость", f"{average:.1f} км/ч")
        columns[3].metric("Максимум", f"{samples.speed_kmh.max():.1f} км/ч")
        columns[4].metric("События", len(events))
        columns[5].metric("Пакеты", f"{quality['coverage_pct']:.1f}%", quality["quality"])
    with st.expander("Предварительная стоимость поездки по модели использования"):
        st.write("Только переменная часть без платы за доступность и коэффициента риска. Это оценка для сравнения, действующий полис не меняется.")
        left, right = st.columns(2)
        left.metric("Поминутно", f"{minute_cost:.2f} ₽", f"{moving:.1f} подтверждённых минут")
        right.metric("Почасово", f"{hourly_cost:.2f} ₽", f"{hours} оплачиваемых часов")
        st.caption(f"Качество телеметрии: {quality['missing_packets']} пропущенных пакетов, {quality['long_gaps']} разрывов длиннее 2 секунд. Участки пропусков исключены из расстояния и поминутной оценки.")


def main() -> None:
    """Compose shared trip selection and tabs without modifying source CSVs."""
    st.set_page_config(page_title="Телематика · Страховая платформа",
                       page_icon=":material/shield:", layout="wide")
    # A globally installed Streamlit can bypass .venv even after dependencies
    # were updated. Stop before cached reads or the incompatible map callback.
    if tuple(int(part) for part in st.__version__.split(".")[:2]) < (1, 41):
        st.title("Телематика для страхования — демо")
        st.error("Нужен Streamlit 1.41 или новее. Запустите приложение из окружения проекта:")
        st.code(
            ".venv/bin/python -m pip install -r requirements.txt\n"
            ".venv/bin/python -m streamlit run src/app.py",
            language="bash",
        )
        st.stop()
    apply_presentation()
    data = load_data()
    trip = render_sidebar(data)
    trip_id = trip["trip_id"]
    telemetry = data["telemetry"].loc[data["telemetry"]["trip_id"].eq(trip_id)].sort_values("timestamp")
    events = data["events"].loc[data["events"]["trip_id"].eq(trip_id)].sort_values("timestamp")
    render_header(data, trip)
    trips_tab, rules_tab, portfolio_tab, scoring_tab, monitor_tab, usage_tab, insurer_usage_tab, tracker_tab = st.tabs(
        ["Поездки", "Конструктор правил", "Портфель", "Скоринг", "Оперативный мониторинг", "Тариф клиента", "Экономика тарифа", "Трекеры телеметрии"])
    with trips_tab:
        render_fnol(trip, telemetry, events)
        render_trip_summary(trip, telemetry, events)
        if events.empty:
            st.warning("Для выбранной поездки события отсутствуют; показан маршрут без маркеров событий.")
        left, right = st.columns([3, 2], gap="large")
        with left:
            render_map(trip_id, telemetry, events)
        with right:
            render_charts(telemetry, events)
    with rules_tab:
        render_rules_editor(trip_id, telemetry, events, render_map,
                            context={"weather": trip["weather"], "traffic_level": trip["traffic_level"]})
    with portfolio_tab:
        try:
            features, scores = calculate_portfolio(data["clients"], data["events"], data["trips"], data["telemetry"])
            render_portfolio(data, scores)
            with st.expander("Карта поездок и география рисков", expanded=False):
                render_portfolio_map(data, scores)
        except (ValueError, KeyError) as error:
            st.warning(f"Не удалось рассчитать портфель: {error}")
            features, scores = None, None
        if features is not None:
            try:
                render_business_workspace(data, features, scores)
            except (ValueError, KeyError) as error:
                st.warning(f"Помощники временно недоступны: {error}")
    with scoring_tab:
        if features is not None:
            try:
                render_scoring(data, features)
            except (ValueError, KeyError) as error:
                st.warning(f"Не удалось рассчитать оценку клиента: {error}")
        else:
            st.warning("Для оценки клиента нужны корректные данные портфеля.")
    with monitor_tab:
        render_monitor(data, trip)
    with usage_tab:
        try:
            features, scores = calculate_portfolio(data["clients"], data["events"], data["trips"], data["telemetry"])
            render_usage_tab(data, scores)
        except (ValueError, KeyError) as error:
            st.warning(f"Не удалось рассчитать оплату по поездкам: {error}")
    with insurer_usage_tab:
        try:
            _, scores = calculate_portfolio(data["clients"], data["events"], data["trips"], data["telemetry"])
            render_insurer_usage_tab(data, scores)
        except (ValueError, KeyError) as error:
            st.warning(f"Не удалось рассчитать экономику тарифа: {error}")
    with tracker_tab:
        render_tracker_health(data)
    render_footer()


if __name__ == "__main__":
    main()
