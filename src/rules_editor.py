"""Multi-parameter rules and visual logic; source data is always read-only."""

from copy import deepcopy
import json
from time import perf_counter

import pandas as pd
import streamlit as st

from event_descriptions import EVENT_NAMES
from expression_builder import expression_builder
from logical_rules import apply_expression, default_document, expression_text, suggest_expressions, validate_expression
from rules_engine import apply_rules, load_rules


SLIDERS = {
    "SPEEDING": (60, 180, 1, "Порог скорости, км/ч"),
    "HARD_BRAKING": (-1.0, 1.0, 0.01, "Порог торможения, g"),
    "HARD_ACCEL": (-1.0, 1.0, 0.01, "Порог ускорения, g"),
    "SHARP_TURN": (0.1, 1.0, 0.01, "Порог поворота, рад/с"),
    "CRASH": (1.0, 6.0, 0.1, "Порог удара, g"),
}
PROFILES = {
    "Аккуратный": ("preset_careful", "Плавный стиль. Контроль скорости от 110 км/ч и торможений сильнее 0,3g."),
    "Таксист": ("preset_taxi", "Много городских поездок и работа ночью. Скорость от 100 км/ч, торможение от 0,25g; ночное окно включено."),
    "Динамичный": ("preset_dynamic", "Более активная езда: скорость от 130 км/ч, торможение от 0,5g, ускорение от 0,45g и повороты от 0,4 рад/с."),
    "Новичок": ("preset_novice", "Чувствительный контроль резких манёвров: скорость от 100 км/ч, торможение от 0,3g, ускорение от 0,25g, повороты от 0,2 рад/с."),
}


def _choose_document(document):
    """Replace the canvas only on an explicit template/reset action."""
    st.session_state["logical_document"] = deepcopy(document)
    st.session_state["logical_revision"] = st.session_state.get("logical_revision", 0) + 1
    st.session_state["rules_mode"] = "computed"


def _install(config, mode="computed"):
    """Restore defaults before widgets render, without writing JSON or CSVs."""
    st.session_state["active_rules"] = deepcopy(config["rules"])
    st.session_state["rules_night_active"] = True
    st.session_state["rules_night_enabled"] = True
    st.session_state["rules_active_ids"] = list(EVENT_NAMES)
    st.session_state["rules_enabled_ids"] = list(EVENT_NAMES)
    st.session_state["rules_profile"] = "По умолчанию"
    _choose_document(default_document())
    st.session_state["rules_mode"] = mode


def _preset(config, name):
    """Patch only thresholds mentioned by the chosen driving profile."""
    overrides = config["presets"][name]
    for rule in st.session_state["active_rules"]:
        if rule["id"] in overrides and rule["id"] != "NIGHT_DRIVING":
            rule["threshold"] = overrides[rule["id"]]
    if "NIGHT_DRIVING" in overrides:
        st.session_state["rules_night_active"] = overrides["NIGHT_DRIVING"]
    # Profiles include controls they modify; other enabled rules are preserved.
    enabled = set(st.session_state["rules_active_ids"]) | set(overrides)
    st.session_state["rules_active_ids"] = [name for name in EVENT_NAMES if name in enabled]
    st.session_state["rules_enabled_ids"] = st.session_state["rules_active_ids"].copy()
    st.session_state["rules_profile"] = name
    st.session_state["rules_editor_mode"] = "Пороговые правила"
    st.session_state["rules_mode"] = "computed"


def _commit(name=None):
    """Persist visible controls separately from Streamlit's temporary keys."""
    for rule in st.session_state["active_rules"]:
        kind = rule["id"]
        if name is not None and kind != name:
            continue
        if kind == "NIGHT_DRIVING":
            st.session_state["rules_night_active"] = st.session_state.get("rules_night_enabled", True)
        else:
            rule["threshold"] = st.session_state.get(f"rule_threshold_{kind}", rule["threshold"])
        rule["min_duration_sec"] = st.session_state.get(f"rule_duration_{kind}", rule["min_duration_sec"])
    st.session_state["rules_profile"] = "Свои настройки"
    st.session_state["rules_mode"] = "computed"


def _computed():
    st.session_state["rules_mode"] = "computed"


def _commit_selection():
    st.session_state["rules_active_ids"] = st.session_state["rules_enabled_ids"].copy()
    _computed()


def _render_thresholds():
    """Expose all six conditions at once with independent minimum durations."""
    st.session_state["rules_enabled_ids"] = st.session_state["rules_active_ids"].copy()
    st.multiselect("Активные правила", list(EVENT_NAMES), format_func=EVENT_NAMES.get,
                   key="rules_enabled_ids", on_change=_commit_selection,
                   help="Можно одновременно включить несколько правил. Каждое ищет собственные события.")
    columns = st.columns(3, gap="medium")
    for index, rule in enumerate(st.session_state["active_rules"]):
        name = rule["id"]
        enabled = name in st.session_state["rules_enabled_ids"]
        with columns[index % 3], st.container(border=True):
            st.markdown(f"**{EVENT_NAMES[name]}**")
            if name == "NIGHT_DRIVING":
                st.session_state["rules_night_enabled"] = st.session_state["rules_night_active"]
                st.checkbox("учитывать ночное окно", key="rules_night_enabled", disabled=not enabled,
                            on_change=_commit, args=(name,))
                st.caption(f"Окно: {rule['threshold']} · московское время")
            else:
                low, high, step, title = SLIDERS[name]
                key = f"rule_threshold_{name}"
                st.session_state[key] = int(rule["threshold"]) if name == "SPEEDING" else float(rule["threshold"])
                st.slider(title, min_value=low, max_value=high, step=step, key=key,
                          disabled=not enabled, on_change=_commit, args=(name,))
                if name == "CRASH":
                    st.caption("Удар и остановка в течение 2 секунд")
                elif name == "SHARP_TURN":
                    st.caption("Сравниваем модуль угловой скорости")
            duration_key = f"rule_duration_{name}"
            st.session_state[duration_key] = int(rule["min_duration_sec"])
            st.number_input("Минимум подряд, с", min_value=0, max_value=600, step=1,
                            key=duration_key, disabled=not enabled, on_change=_commit, args=(name,),
                            help="0 — даже один отсчёт. Пропуски телеметрии разделяют эпизоды.")
    st.button("Применить", key="rule_apply", on_click=_commit, type="primary")


def _render_logic(telemetry):
    """Offer grounded suggestions and a locally served drag-and-drop canvas."""
    st.subheader("Подсказки по данным")
    st.caption("Готовые выражения и порог по телеметрии выбранной поездки. Выражение можно изменить на поле ниже.")
    columns = st.columns(4)
    for index, suggestion in enumerate(suggest_expressions(telemetry)):
        columns[index].button(suggestion["title"], help=suggestion["help"], use_container_width=True,
                              key=f"logical_template_{index}", on_click=_choose_document, args=(suggestion["document"],))
    st.caption("И — условия в одну секунду · ИЛИ — любое условие · НЕ — исключение. Переносите блоки между группами.")
    result = expression_builder(st.session_state["logical_document"], st.session_state["logical_revision"])
    if isinstance(result, dict) and result.get("submission_id") != st.session_state.get("logical_last_submission"):
        # Never let a stale component return overwrite a newer template/reset.
        if result.get("revision") == st.session_state["logical_revision"]:
            try:
                validate_expression(result.get("document"))
            except ValueError as error:
                st.error(str(error))
            else:
                st.session_state["logical_document"] = deepcopy(result["document"])
                st.session_state["rules_mode"] = "computed"
        st.session_state["logical_last_submission"] = result.get("submission_id")
    document = st.session_state["logical_document"]
    st.download_button("Скачать выражение JSON", data=json.dumps(document, ensure_ascii=False, indent=2),
                       file_name="event_expression.json", mime="application/json", key="logical_download")


def _render_results(trip_id, telemetry, labeled, render_map, context):
    if telemetry.empty:
        st.warning("Для пересчёта нужна телеметрия выбранной поездки.")
        return
    started = perf_counter()
    thresholds = None
    try:
        if st.session_state["rules_mode"] == "labeled":
            events = labeled.copy()
            st.caption("Эталонная разметка из data/events.csv")
        elif st.session_state["rules_editor_mode"] == "Визуальная логика":
            document = st.session_state["logical_document"]
            events = apply_expression(telemetry, document, context)
            st.caption(f"Применено: {expression_text(document['expression'])}")
        else:
            active = st.session_state["active_rules"]
            effective = [r for r in active if r["id"] in st.session_state["rules_active_ids"]
                         and (r["id"] != "NIGHT_DRIVING" or st.session_state["rules_night_active"])]
            events = apply_rules(telemetry, effective)
            thresholds = {rule["id"]: rule["threshold"] for rule in active}
    except ValueError as error:
        st.error(str(error))
        return
    elapsed = perf_counter() - started
    st.session_state["rules_event_count"] = len(events)
    breakdown = ", ".join(f"{EVENT_NAMES.get(kind, 'Совпадение условий')}: {count}"
                          for kind, count in events.event_type.value_counts().items()) or "нет"
    st.markdown(f"**Событий: {len(events)}** (по типам: {breakdown})")
    st.caption(f"Пересчёт: {elapsed * 1000:.1f} мс")
    if events.empty:
        st.info("Совпадений нет. Измените пороги или добавьте альтернативу ИЛИ.")
    map_column, table_column = st.columns([3, 2], gap="large")
    with map_column:
        render_map(trip_id, telemetry, events, key_prefix="rules_map", thresholds=thresholds)
    with table_column:
        st.subheader("Найденные события")
        display = events.copy()
        display["timestamp"] = pd.to_datetime(display["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        display["event_type"] = display["event_type"].map(EVENT_NAMES).fillna("Совпадение условий")
        display["severity"] = display["severity"].map({"low": "Низкий", "medium": "Средний", "high": "Высокий"})
        value_label = "Скорость в начале, км/ч" if "duration_sec" in events else "Значение"
        display = display.rename(columns={"trip_id": "Поездка", "timestamp": "Время", "event_type": "Событие",
                                          "value": value_label, "lat": "Широта", "lon": "Долгота", "severity": "Уровень",
                                          "name": "Название", "description": "Пояснение", "duration_sec": "Длительность, с"})
        st.dataframe(display, hide_index=True, use_container_width=True)
        st.caption("Нажмите маркер на карте, чтобы увидеть условия и показатели в этот момент.")


def render_rules_editor(trip_id, telemetry, labeled, render_map, context=None):
    """Render profiles, simultaneous thresholds, Boolean canvas and shared results."""
    try:
        config = load_rules()
    except ValueError as error:
        st.error(str(error))
        return
    if st.session_state.get("rules_file_config") != config:
        _install(config)
        st.session_state["rules_file_config"] = deepcopy(config)
    st.subheader("Конструктор событий")
    st.caption("Настройте профиль детекции или соберите собственное логическое выражение.")
    columns = st.columns(4)
    for index, (name, (key, description)) in enumerate(PROFILES.items()):
        if name in config["presets"]:
            columns[index].button(name, key=key, help=description, use_container_width=True,
                                   on_click=_preset, args=(config, name))
    st.caption(f"Профиль порогов: {st.session_state['rules_profile']} · наведите на тип вождения, чтобы узнать его настройки")
    st.radio("Режим конструктора", ["Пороговые правила", "Визуальная логика"], horizontal=True,
             key="rules_editor_mode", on_change=_computed)
    if st.session_state["rules_editor_mode"] == "Визуальная логика":
        _render_logic(telemetry)
    else:
        _render_thresholds()
    st.button("Сбросить к data/events.csv", key="rules_reset", on_click=_install, args=(config, "labeled"))
    st.divider()
    _render_results(trip_id, telemetry, labeled, render_map, context)
