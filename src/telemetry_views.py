"""Streamlit workspace for telemetry tracker data quality."""

import pandas as pd
import streamlit as st

from telemetry_health import build_telemetry_health


def render_tracker_health(data):
    """Show packet completeness and sensor anomalies across the trip archive."""
    st.subheader("Качество телеметрии трекеров")
    st.caption("Контроль приёма архивных пакетов: полнота, разрывы, дубликаты, диапазоны датчиков и скачки GPS. Подключения к живым устройствам в демо нет.")
    health = build_telemetry_health(data["trips"], data["telemetry"])
    if health.empty:
        st.info("Нет поездок для проверки.")
        return
    clients = data["clients"][["client_id", "name"]]
    policy_refs = data["trips"][["trip_id", "policy_id"]]
    health = health.merge(policy_refs, on="trip_id", how="left", validate="one_to_one")
    trackers = data.get("trackers", pd.DataFrame(columns=["tracker_id", "policy_id", "client_id", "model", "serial_number", "status"]))
    trackers = trackers.rename(columns={"status": "tracker_status"})
    health = health.merge(trackers, on=["policy_id", "client_id"], how="left", validate="many_to_one")
    health = health.merge(clients, on="client_id", how="left")
    tracker_ids = sorted(health.tracker_id.dropna().unique().tolist())
    tracker_options = ["Все трекеры", *tracker_ids]
    selected_tracker = st.selectbox("Трекер по ID", tracker_options, key="tracker_health_id")
    scoped = health if selected_tracker == "Все трекеры" else health.loc[health.tracker_id.eq(selected_tracker)]
    low = int(scoped.status.eq("Низкое").sum())
    review = int(scoped.status.eq("Проверить").sum())
    average = scoped.completeness_pct.mean() if not scoped.empty else 0.0
    kpi = st.columns(4)
    kpi[0].metric("Поездок проверено", len(scoped))
    kpi[1].metric("Полнота пакетов", f"{average:.1f}%")
    kpi[2].metric("Низкое качество", low)
    kpi[3].metric("Требуют проверки", review)
    if selected_tracker != "Все трекеры" and not scoped.empty:
        device = scoped.iloc[0]
        st.caption(f"Договор {device.policy_id} · клиент {device.client_id} · {device.model} · серийный номер {device.serial_number} · статус трекера: {device.tracker_status}")
    mode, search = st.columns([1, 2])
    selected_status = mode.selectbox("Статус", ["Все", "Низкое", "Проверить", "Хорошее"], key="tracker_health_status")
    query = search.text_input("Клиент или поездка", key="tracker_health_search", placeholder="Например, C005 или поездка")
    view = scoped.copy()
    if selected_status != "Все":
        view = view.loc[view.status.eq(selected_status)]
    if query.strip():
        mask = view.client_id.astype(str).str.contains(query.strip(), case=False, na=False)
        mask |= view.name.astype(str).str.contains(query.strip(), case=False, na=False)
        mask |= view.trip_id.astype(str).str.contains(query.strip(), case=False, na=False)
        view = view.loc[mask]
    view = view.sort_values(["status", "completeness_pct", "trip_id"], ascending=[True, True, True])
    display = view.rename(columns={"trip_id": "Поездка", "policy_id": "Договор", "tracker_id": "ID трекера",
        "model": "Модель", "serial_number": "Серийный номер", "tracker_status": "Статус трекера",
        "client_id": "Клиент", "name": "Имя",
        "start_time": "Начало", "completeness_pct": "Полнота, %", "samples": "Пакетов",
        "expected_samples": "Ожидалось", "duplicates": "Дубликаты", "gaps_over_2s": "Разрывы >2 с",
        "max_gap_sec": "Макс. разрыв, с", "invalid_samples": "Некорректные точки", "gps_jumps": "Скачки GPS",
        "status": "Качество", "issues": "Причина"})
    st.dataframe(display.head(500), hide_index=True, use_container_width=True)
    if len(display) > 500:
        st.caption(f"Показаны первые 500 из {len(display)} поездок. Для больших портфелей таблицу следует загружать постранично из хранилища.")
    st.download_button("Скачать отчёт качества CSV", display.to_csv(index=False).encode("utf-8-sig"),
                       file_name="telemetry_quality.csv", mime="text/csv", key="tracker_health_download")
