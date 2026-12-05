"""Operational tracker replay, durable signals and a read-only FNOL handoff."""

from pathlib import Path
import sqlite3

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from claims_agent import build_claim_queue, claim_brief
from telemetry_monitor import ALERT_NAMES, prepare_stream, register_monitor_action
from workflow_store import WorkflowStore


_component = components.declare_component(
    "insurance_tracker_monitor", path=str(Path(__file__).parent / "components" / "tracker_monitor"))


@st.cache_data(show_spinner=False)
def _stream(telemetry, trip_id, rules_modified_ns):
    """Cache packet serialization; the receiver itself stays uncached in JS."""
    return prepare_stream(telemetry, trip_id)


@st.dialog("Дело из мониторинга", width="large")
def _case_dialog(data, trip_id, store_path):
    """Open the same persisted dossier, without creating a second claim."""
    store = WorkflowStore(store_path)
    case = next((case for case in build_claim_queue(data, store) if case["trip_id"] == trip_id), None)
    if case is None:
        st.warning("Для дела пока недостаточно подтверждённых пакетов.")
        return
    st.markdown(claim_brief(case))
    st.caption("Это общее досье. Назначение ответственного и дальнейшие действия — «Портфель → ИИ-диспетчер урегулирования».")
    st.download_button("Скачать досье", claim_brief(case), file_name=f"{case['case_id']}.md",
                       key=f"tracker_dossier_{trip_id}")


def render_monitor(data, trip):
    """Render a common-client tracker view; CSVs remain immutable archives.

    Only discrete confirmed signals cross the component boundary. Python
    rechecks every signal against the declared received packets before saving.
    """
    st.subheader("Оперативный мониторинг")
    st.caption("От трекера к действию: координаты, качество связи и подтверждённые инциденты в одном окне.")
    st.info("Демо-поток из записанной телеметрии. Реальный трекер не подключён. Выбор клиента и поездки — в общей боковой панели.")
    try:
        stream = _stream(data["telemetry"], trip["trip_id"],
                         (Path(__file__).resolve().parents[1] / "rules.json").stat().st_mtime_ns)
        client = data["clients"].loc[data["clients"].client_id.eq(trip["client_id"])].iloc[0]
        store = WorkflowStore(st.session_state.get("workflow_store_path"))
        known = [row["payload"] for row in store.all("tracker").values()
                 if row["payload"].get("trip_id") == trip["trip_id"] and row["payload"].get("type") != "SNAPSHOT"]
        ack = st.session_state.get("tracker_ack")
        result = _component(stream=stream, client=f"{client['name']} · {client.get('vehicle', '')}",
                            context=f"{trip['trip_id']} · {trip['route_name']} · {trip['weather']}, {trip['traffic_level']}",
                            known=known, ack=ack, default=None, key="tracker_monitor")
        # A previous iframe's return value may survive the common sidebar change.
        if (isinstance(result, dict) and result.get("trip_id") == trip["trip_id"]
                and result.get("revision") == stream["revision"] and result.get("request_id") != ack):
            st.session_state["tracker_ack"] = result.get("request_id")
            try:
                signal = register_monitor_action(stream, result, trip["client_id"], store)
                if result["kind"] == "OPEN_CASE" and signal["type"] == "CRASH":
                    st.session_state["tracker_open_case"] = trip["trip_id"]
                st.session_state["tracker_notice"] = ("success", "Сигнал проверен и сохранён."
                                                     if signal.get("created") else "Журнал актуален; дубликат не создан.")
            except (ValueError, KeyError) as error:
                st.session_state["tracker_notice"] = ("warning", f"Сигнал не принят: {error}")
            st.rerun()  # Acknowledge one discrete event, never one rerun per packet.
        notice = st.session_state.pop("tracker_notice", None)
        if notice:
            getattr(st, notice[0])(notice[1])
        st.markdown("**Ранее подтверждённые сигналы этой поездки**")
        st.caption("Журнал сохраняется между сеансами. Его записи могут находиться позже текущего момента воспроизведения.")
        if known:
            rows = [{"Время (МСК)": item["incident_at"], "Сигнал": ALERT_NAMES.get(item["type"], item["type"]),
                     "Состояние": "Связь восстановлена" if item.get("status") == "RESOLVED" else "Подтверждён",
                     "Восстановление (МСК)": item.get("restored_at", "—"), "Дело": item.get("case_id") or "—"} for item in known]
            st.dataframe(pd.DataFrame(rows).sort_values("Время (МСК)", ascending=False), hide_index=True, use_container_width=True)
            if any(item["type"] == "CRASH" for item in known):
                if st.button("Открыть связанное дело FNOL", key=f"tracker_case_{trip['trip_id']}"):
                    st.session_state["tracker_open_case"] = trip["trip_id"]
        else:
            st.caption("Подтверждённых сигналов ещё нет. Для проверки ДТП выберите C005 и первую поездку либо C007 → T019.")
        if st.session_state.pop("tracker_open_case", None) == trip["trip_id"]:
            _case_dialog(data, trip["trip_id"], str(store.path))
    except (ValueError, KeyError, OSError, sqlite3.Error) as error:
        st.warning(f"Мониторинг недоступен: {error}")
