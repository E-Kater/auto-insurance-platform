"""Filtered portfolio map using trip summaries rather than full telemetry paths."""

import pandas as pd
import streamlit as st

from presentation import style_map

try:
    import folium
    from folium.plugins import MarkerCluster
    from streamlit_folium import st_folium
except ImportError:
    folium = None
    st_folium = None


def render_portfolio_map(data, scores):
    """Show trip endpoints, with filters that keep the map readable."""
    st.subheader("Карта поездок портфеля")
    st.caption("Точки показывают начало и конец архивных поездок; это не live-карта автомобилей.")
    trips = data["trips"].merge(data["clients"][["client_id", "name", "city"]], on="client_id", how="left")
    trips = trips.merge(scores[["client_id", "risk"]], on="client_id", how="left")
    left, right, third = st.columns(3)
    selected_dates = left.date_input("Даты поездок", value=(trips.start_time.min().date(), trips.start_time.max().date()),
                                     min_value=trips.start_time.min().date(), max_value=trips.start_time.max().date(), key="portfolio_map_dates")
    if not isinstance(selected_dates, tuple) or len(selected_dates) != 2:
        st.caption("Выберите обе границы периода.")
        return
    date_from, date_to = selected_dates
    cities = sorted(trips.city.dropna().unique())
    city_filter = right.multiselect("Город", cities, default=cities, key="portfolio_map_cities")
    night_filter = third.selectbox("Время поездки", ["Все", "День", "Ночь"], key="portfolio_map_time")
    risk_range = st.slider("Индекс риска водителя", 0.0, 100.0, (0.0, 100.0), key="portfolio_map_risk")
    start = pd.to_datetime(trips.start_time)
    filtered = trips.loc[start.dt.date.between(date_from, date_to) & trips.city.isin(city_filter)
                         & trips.risk.between(*risk_range)].copy()
    hour = pd.to_datetime(filtered.start_time).dt.hour
    if night_filter == "День":
        filtered = filtered.loc[hour.between(6, 22)]
    elif night_filter == "Ночь":
        filtered = filtered.loc[(hour >= 23) | (hour < 6)]
    if filtered.empty:
        st.info("Нет поездок по выбранным фильтрам.")
        return
    # Keep browser rendering bounded while preserving all crash markers first.
    crashes = filtered.loc[filtered.has_crash.astype("string").str.lower().eq("true")]
    ordinary = filtered.loc[~filtered.index.isin(crashes.index)]
    shown = pd.concat([crashes, ordinary.head(max(0, 500 - len(crashes)))])
    if folium is None or st_folium is None:
        st.dataframe(shown[["trip_id", "client_id", "name", "start_time", "route_name", "risk", "has_crash"]], hide_index=True)
        return
    samples = data["telemetry"].loc[data["telemetry"].trip_id.isin(shown.trip_id)]
    points_by_trip = {key: frame.sort_values("timestamp") for key, frame in samples.groupby("trip_id", sort=False)}
    locations = []
    for points in points_by_trip.values():
        if not points.empty:
            locations.extend([points.iloc[0][["lat", "lon"]].tolist(), points.iloc[-1][["lat", "lon"]].tolist()])
    if not locations:
        st.warning("Для выбранных поездок нет координат.")
        return
    center = [sum(point[0] for point in locations) / len(locations), sum(point[1] for point in locations) / len(locations)]
    map_view = folium.Map(location=center, zoom_start=11, control_scale=True)
    style_map(map_view)
    cluster = MarkerCluster(name="Поездки").add_to(map_view)
    for row in shown.itertuples(index=False):
        points = points_by_trip.get(row.trip_id)
        if points is None or points.empty:
            continue
        color = "#dc2626" if str(row.has_crash).lower() == "true" else "#2563eb" if row.risk < 30 else "#d97706" if row.risk <= 60 else "#b91c1c"
        for label, point in (("Старт", points.iloc[0]), ("Финиш", points.iloc[-1])):
            folium.CircleMarker([point.lat, point.lon], radius=7 if label == "Старт" else 5,
                color=color, fill=True, fill_opacity=.8,
                tooltip=f"{row.trip_id} · {row.name} · {label}",
                popup=f"{row.trip_id} · {row.name}<br>{row.start_time}<br>{row.route_name}<br>Риск {row.risk:.1f}<br>{'ДТП' if str(row.has_crash).lower() == 'true' else 'Без отметки ДТП'}").add_to(cluster)
    st_folium(map_view, key="portfolio_trip_map", height=520, use_container_width=True, returned_objects=[])
    st.caption(f"Показано поездок: {len(shown)} из {len(filtered)}. Красный маркер — поездка с отметкой ДТП; цвет остальных отражает портфельный индекс риска.")
