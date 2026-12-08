"""Exercise real trip selection, FNOL, map styles and missing-data fallbacks.

Run with ``python -m unittest discover -s tests -v``. CSVs are never modified.
"""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import weakref
from unittest.mock import patch

import folium
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "src" / "app.py"
sys.path.insert(0, str(ROOT / "src"))


def open_app() -> AppTest:
    """Start a fresh application session on the existing CSVs."""
    directory = tempfile.TemporaryDirectory(prefix="insurance_app_test_")
    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    weakref.finalize(app, directory.cleanup)
    app.session_state["workflow_store_path"] = str(Path(directory.name) / "workflow.sqlite3")
    return app.run()


def select_trip(app: AppTest, client_index: int, trip_index: int = 0) -> AppTest:
    """Select actual widget values, letting format_func supply display labels."""
    current_client = app.sidebar.selectbox[0].value
    trip_id = (int(current_client[1:]) - 1) * 3 + trip_index + 1
    app.sidebar.selectbox[0].set_value(f"C{client_index + 1:03d}")
    app.sidebar.selectbox[1].set_value(f"T{trip_id:03d}")
    return app.run()


class MonitorViewTests(unittest.TestCase):
    def test_component_signal_is_rechecked_persisted_once_and_opens_same_fnol(self):
        from telemetry_monitor import prepare_stream
        from workflow_store import WorkflowStore
        app = open_app()
        app.sidebar.selectbox[0].set_value("C005").run()
        stream = prepare_stream(pd.read_csv(ROOT / "data/telemetry.csv"), "T013")
        action = {"kind": "CRASH", "trip_id": "T013", "revision": stream["revision"],
                  "received_indices": list(range(61)), "cursor": 60, "request_id": "test-crash-1"}
        with patch("monitor_views._component", return_value=action):
            app.run()
            app.run()  # A repeated component value is acknowledged, not written again.
        self.assertFalse(app.exception)
        store = WorkflowStore(app.session_state["workflow_store_path"])
        record_id = "T013:CRASH:2026-12-02 07:41:00"
        self.assertEqual(len(store.history("tracker", record_id)), 1)
        self.assertEqual(store.get("tracker", record_id)["payload"]["case_id"], "FNOL-T013")
        action = {**action, "kind": "OPEN_CASE", "request_id": "test-open-2"}
        with patch("monitor_views._component", return_value=action):
            app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Досье FNOL-T013" in item.value for item in app.markdown))
        self.assertEqual(len(store.history("tracker", record_id)), 1)


class TariffChangeViewTests(unittest.TestCase):
    def test_customer_changes_plan_reloads_and_other_customer_stays_annual(self):
        from workflow_store import WorkflowStore
        app = open_app()
        app.number_input(key="usage_trips_C001").set_value(10)
        app.number_input(key="usage_duration_C001").set_value(20)
        app.slider(key="usage_night_C001").set_value(0)
        app.selectbox(key="tariff_target_C001_P001").set_value("minute").run()
        tab = app.tabs[5]
        metrics = {metric.label: metric.value for metric in tab.metric}
        self.assertEqual(metrics["Текущий · 30 дней"], "3 945,21 ₽")
        self.assertEqual(metrics["Новый · 30 дней"], "573,00 ₽")
        self.assertEqual(metrics["Экономия за 30 дней"], "3 372,21 ₽")
        app.button(key="tariff_apply_C001_P001").click().run()
        self.assertFalse(app.exception)
        store = WorkflowStore(app.session_state["workflow_store_path"])
        self.assertEqual(store.get("tariff", "C001:P001")["payload"]["plan"], "minute")
        app.selectbox(key="tariff_target_C001_P001").set_value("hourly").run()
        self.assertEqual(next(metric.value for metric in app.tabs[5].metric if metric.label == "Доплата за 30 дней"), "17,00 ₽")
        app.button(key="tariff_apply_C001_P001").click().run()
        self.assertEqual(len(store.history("tariff", "C001:P001")), 2)
        fresh = AppTest.from_file(str(APP_PATH), default_timeout=20)
        fresh.session_state["workflow_store_path"] = store.path
        fresh.run()
        self.assertFalse(fresh.exception)
        self.assertTrue(any("Ваш тариф в демо: **Почасовой**" in item.value for item in fresh.tabs[5].markdown))
        fresh.sidebar.selectbox[0].set_value("C002").run()
        self.assertTrue(any("Ваш тариф в демо: **Годовой**" in item.value for item in fresh.tabs[5].markdown))

    def test_concurrent_change_requires_a_fresh_comparison(self):
        from tariff_change import change_plan
        from usage_tariff import price_month_scenario
        from workflow_store import WorkflowStore
        app = open_app()
        app.selectbox(key="tariff_target_C001_P001").set_value("minute").run()
        store = WorkflowStore(app.session_state["workflow_store_path"])
        change_plan(store, {"client_id": "C001"},
                    {"client_id": "C001", "policy_id": "P001", "premium_rub": 48000},
                    price_month_scenario(10, 20, 0), "hourly", expected_version=0)
        app.button(key="tariff_apply_C001_P001").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("другом окне" in item.value for item in app.tabs[5].error))
        self.assertEqual(store.get("tariff", "C001:P001")["payload"]["plan"], "hourly")
        self.assertEqual(len(store.history("tariff", "C001:P001")), 1)


class TripViewerTests(unittest.TestCase):
    def setUp(self):
        st.cache_data.clear()

    def tearDown(self):
        st.cache_data.clear()

    def test_all_trips_and_three_fnol_cards(self):
        app = open_app()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.title[0].value, "Телематика для страхования — демо")
        self.assertEqual(app.sidebar.selectbox[0].options[0], "C001 — Иванов Алексей (premier)")
        clients = pd.read_csv(ROOT / "data/clients.csv")
        trips = pd.read_csv(ROOT / "data/trips.csv")
        events = pd.read_csv(ROOT / "data/events.csv")
        for client_index in range(len(clients)):
            select_trip(app, client_index)
            for trip_index in range(3):
                select_trip(app, client_index, trip_index)
                self.assertEqual(len(app.exception), 0, (client_index, trip_index))
                self.assertEqual(len(app.tabs[0].get("arrow_vega_lite_chart")), 4)
                self.assertEqual(len(app.tabs[0].metric), 11)
                # Inspect the actual component payload, not just Folium's
                # Python objects: all events must reach the browser's script.
                components = app.tabs[0].get("component_instance")
                self.assertEqual(len(components), 1)
                payload = json.loads(components[0].proto.json_args)
                event_count = next(metric.value for metric in app.tabs[0].metric if metric.label == "Событий")
                self.assertEqual(payload["script"].count("L.circleMarker("), int(event_count))
                self.assertIn("fitBounds", payload["script"])
                self.assertFalse(any("d3js.org" in url for url in payload["js_links"]))
                trip_id = app.sidebar.selectbox[1].value
                if trips.loc[trips.trip_id.eq(trip_id), "has_crash"].item():
                    crash = events.loc[events.event_type.eq("CRASH") & events.trip_id.eq(trip_id)].iloc[0]
                    self.assertIn(pd.Timestamp(crash["timestamp"]).strftime("%H:%M:%S"), app.error[0].value)
                    self.assertIn(f"{crash['value']:.1f} g", app.error[0].value)
                    self.assertIn(f"{crash['lat']:.6f}, {crash['lon']:.6f}", app.error[0].value)
                    self.assertIn("Дело создано (FNOL)", app.error[0].value)
                    self.assertEqual(app.info[0].value, "Клиент ещё не звонил — уведомление ушло в систему")
                    if trip_id == "T013":
                        self.assertEqual([metric.value for metric in app.tabs[0].metric[-3:]], ["2", "25.5 км/ч", "4.0 g"])
                else:
                    self.assertEqual(len(app.error), 0)

    def test_old_global_streamlit_shows_launch_instructions(self):
        with patch.object(st, "__version__", "1.32.0"), patch("pandas.read_csv") as read:
            app = open_app()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("окружения проекта", app.error[0].value)
        self.assertIn(".venv/bin/python -m streamlit", app.code[0].value)
        read.assert_not_called()

    def test_folium_missing_uses_streamlit_map(self):
        with patch.dict(sys.modules, {"folium": None}):
            app = open_app()
            select_trip(app, 4)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("упрощённая карта" in warning.value for warning in app.warning))
        self.assertEqual(len(app.tabs[0].get("deck_gl_json_chart")), 1)
        self.assertIn("FNOL", app.error[0].value)

    def test_missing_event_file_uses_sensor_evidence(self):
        original_read = pd.read_csv

        def read_without_events(path, *args, **kwargs):
            if Path(path).name == "events.csv":
                raise FileNotFoundError("events.csv")
            return original_read(path, *args, **kwargs)

        with patch("pandas.read_csv", side_effect=read_without_events):
            app = open_app()
            select_trip(app, 4)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("события отсутствуют" in warning.value for warning in app.warning))
        self.assertIn("07:41:00", app.error[0].value)
        self.assertEqual(next(metric.value for metric in app.tabs[0].metric if metric.label == "Событий"), "0")

    def test_missing_trip_telemetry_keeps_event_fnol(self):
        original_read = pd.read_csv

        def read_without_crash_telemetry(path, *args, **kwargs):
            frame = original_read(path, *args, **kwargs)
            if Path(path).name == "telemetry.csv":
                return frame.loc[frame.trip_id.ne("T013")]
            return frame

        with patch("pandas.read_csv", side_effect=read_without_crash_telemetry):
            app = open_app()
            select_trip(app, 4)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("нет телеметрии" in warning.value for warning in app.warning))
        self.assertIn("FNOL", app.error[0].value)
        self.assertEqual([metric.value for metric in app.tabs[0].metric], ["2", "—", "—"])

    def test_map_route_and_event_colours(self):
        spec = importlib.util.spec_from_file_location("trip_viewer", APP_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.folium = folium
        telemetry = pd.read_csv(ROOT / "data" / "telemetry.csv")
        telemetry["timestamp"] = pd.to_datetime(telemetry["timestamp"])
        events = pd.read_csv(ROOT / "data" / "events.csv")
        events["timestamp"] = pd.to_datetime(events["timestamp"])
        observed_types = set()
        for trip_id, samples in telemetry.groupby("trip_id"):
            trip_events = events.loc[events.trip_id.eq(trip_id)]
            result = module.build_map(samples, trip_events)
            layers = [child for child in result._children.values() if isinstance(child, folium.FeatureGroup)]
            route, markers = layers
            line = next(iter(route._children.values()))
            self.assertEqual(line.options["color"], "#167d8d")
            self.assertEqual(line.options["weight"], 4)
            self.assertEqual(len(markers._children), len(trip_events))
            ordered = trip_events.assign(crash=trip_events.event_type.eq("CRASH")).sort_values("crash")
            for marker, event in zip(markers._children.values(), ordered.itertuples()):
                observed_types.add(event.event_type)
                self.assertEqual(marker.options["color"], module.EVENT_COLORS[event.event_type])
                self.assertEqual(marker.options["radius"], 12 if event.event_type == "CRASH" else 6)
            # Rendering catches template/serialization errors before a browser loads it.
            self.assertIn("L.polyline", result.get_root().render())
        self.assertEqual(observed_types, set(module.EVENT_COLORS))

    def test_rule_presets_live_threshold_night_toggle_and_reset(self):
        app = open_app()
        self.assertEqual([tab.label for tab in app.tabs], ["Поездки", "Конструктор правил", "Портфель", "Скоринг", "Оперативный мониторинг", "Тариф клиента", "Экономика тарифа", "Трекеры телеметрии"])
        self.assertEqual(len(app.sidebar.selectbox), 2)
        select_trip(app, 4)
        self.assertEqual(app.session_state["rules_event_count"], 2)
        self.assertEqual(len(app.tabs[1].slider), 5)
        self.assertEqual(len(app.tabs[1].number_input), 6)
        self.assertEqual(len(app.multiselect[0].value), 6)
        app.slider(key="rule_threshold_CRASH").set_value(5.0).run()
        self.assertEqual(app.session_state["rules_event_count"], 1)
        self.assertIn("FNOL", app.tabs[0].error[0].value)
        app.button(key="rule_apply").click().run()
        self.assertEqual(app.session_state["rules_event_count"], 1)
        app.button(key="preset_taxi").click().run()
        thresholds = {rule["id"]: rule["threshold"] for rule in app.session_state["active_rules"]}
        self.assertEqual((thresholds["SPEEDING"], thresholds["HARD_BRAKING"], thresholds["CRASH"]), (100, -.25, 5))
        app.button(key="preset_careful").click().run()
        thresholds = {rule["id"]: rule["threshold"] for rule in app.session_state["active_rules"]}
        self.assertEqual((thresholds["SPEEDING"], thresholds["HARD_BRAKING"]), (110, -.3))
        app.button(key="rules_reset").click().run()
        self.assertEqual(app.session_state["rules_mode"], "labeled")
        self.assertEqual(app.session_state["rules_event_count"], 2)
        select_trip(app, 6)
        app.checkbox(key="rules_night_enabled").uncheck().run()
        self.assertEqual(app.session_state["rules_mode"], "computed")
        events = app.tabs[1].dataframe[0].value
        self.assertNotIn("Ночная поездка", events["Событие"].tolist())
        self.assertEqual(app.session_state["selected_trip_id"], "T019")
        # All controls can be edited together; values survive hiding them while
        # visiting visual logic and returning to the threshold panel.
        app.slider(key="rule_threshold_SPEEDING").set_value(115).run()
        app.radio(key="rules_editor_mode").set_value("Визуальная логика").run()
        app.run()
        app.radio(key="rules_editor_mode").set_value("Пороговые правила").run()
        self.assertEqual(app.slider(key="rule_threshold_SPEEDING").value, 115)
        self.assertFalse(app.checkbox(key="rules_night_enabled").value)
        events = app.tabs[1].dataframe[0].value
        self.assertNotIn("Ночная поездка", events["Событие"].tolist())
        self.assertEqual(len(app.exception), 0)

    def test_driver_profiles_selection_and_visual_suggestions(self):
        app = open_app()
        select_trip(app, 4)
        for key in ("preset_careful", "preset_taxi", "preset_dynamic", "preset_novice"):
            self.assertTrue(app.button(key=key).proto.help)
        app.button(key="preset_dynamic").click().run()
        self.assertEqual(app.slider(key="rule_threshold_SPEEDING").value, 130)
        self.assertEqual(app.slider(key="rule_threshold_HARD_ACCEL").value, .45)
        app.button(key="preset_novice").click().run()
        self.assertEqual(app.slider(key="rule_threshold_SHARP_TURN").value, .2)
        app.multiselect(key="rules_enabled_ids").set_value(["CRASH"]).run()
        self.assertEqual(app.session_state["rules_event_count"], 1)
        app.number_input(key="rule_duration_CRASH").set_value(2).run()
        self.assertEqual(app.session_state["rules_event_count"], 0)
        app.radio(key="rules_editor_mode").set_value("Визуальная логика").run()
        app.run()
        app.radio(key="rules_editor_mode").set_value("Пороговые правила").run()
        self.assertEqual(app.multiselect(key="rules_enabled_ids").value, ["CRASH"])
        self.assertEqual(app.number_input(key="rule_duration_CRASH").value, 2)
        self.assertEqual(app.session_state["rules_event_count"], 0)
        app.radio(key="rules_editor_mode").set_value("Визуальная логика").run()
        app.button(key="logical_template_2").click().run()
        self.assertEqual(app.session_state["rules_event_count"], 1)
        self.assertIn("Удар с остановкой", app.tabs[1].dataframe[0].value["Пояснение"].iloc[0])
        self.assertIn("FNOL", app.tabs[0].error[0].value)
        app.button(key="rules_reset").click().run()
        self.assertEqual(app.session_state["rules_event_count"], 2)
        app.button(key="preset_taxi").click().run()
        self.assertEqual(app.radio(key="rules_editor_mode").value, "Пороговые правила")
        self.assertEqual(len(app.exception), 0)

    def test_event_explanation_uses_the_active_speed_threshold(self):
        from event_descriptions import describe_event
        samples = pd.DataFrame({"timestamp": pd.date_range("2026-12-01 12:00:00", periods=2, freq="s"),
                                "speed_kmh": [112, 115]})
        event = pd.Series({"timestamp": samples.timestamp.iloc[1], "event_type": "SPEEDING", "value": 115})
        text = describe_event(event, samples, {"SPEEDING": 110})
        self.assertIn("на 5 км/ч выше порога 110", text)

    def test_scoring_portfolio_filters_and_simulation(self):
        app = open_app()
        portfolio, scoring = app.tabs[2], app.tabs[3]
        self.assertEqual([metric.value for metric in portfolio.metric][:5], ["7", "52.8", "3", "258 000 ₽", "5 из 7"])
        rows = portfolio.dataframe[0].value
        self.assertEqual(rows.iloc[0].client_id, "C007")
        self.assertTrue(rows.risk.is_monotonic_decreasing)
        self.assertEqual(rows.set_index('client_id').loc['C003', 'transition_potential'], '✓')
        self.assertEqual(rows.set_index('client_id').loc['C003', 'transition_option'], 'Ночная помощь')
        self.assertEqual(rows.set_index('client_id').loc['C002', 'transition_potential'], '—')
        self.assertEqual([metric.value for metric in scoring.metric[:3]], ["0.0", "-7 200 ₽", "40 800 ₽"])
        self.assertTrue(any("Уверенность: 30%" in text.value for text in scoring.caption))
        app.button(key="simulate_C001").click().run()
        comparison = app.tabs[3].dataframe[-1].value.set_index("Параметр")
        self.assertEqual(comparison.loc["Продукт", "Станет"], "premier_plus")
        self.assertEqual(comparison.loc["Годовая премия", "Станет"], "45 900 ₽")
        app.multiselect(key="portfolio_products").set_value(["base"]).run()
        self.assertEqual(app.tabs[2].metric[0].value, "4")
        self.assertEqual(app.tabs[2].metric[2].value, "2")
        self.assertEqual(app.tabs[2].metric[3].value, "93 000 ₽")
        self.assertEqual(app.tabs[2].metric[4].value, "2 из 4")
        self.assertEqual(app.tabs[3].metric[0].value, "0.0")
        select_trip(app, 2)
        self.assertEqual(app.tabs[3].metric[0].value, "80.5")  # Full-cohort normalization survives filter.
        self.assertTrue(any("Сохраняем premier" in element.value for element in app.tabs[3].info))
        self.assertTrue(any("62 превышений" in element.value for element in app.tabs[3].info))
        app.slider(key="rule_threshold_SPEEDING").set_value(180).run()
        self.assertEqual(app.tabs[3].metric[0].value, "80.5")
        self.assertEqual(next(metric.value for metric in app.tabs[0].metric if metric.label == "Событий"), "20")
        app.multiselect(key="portfolio_products").set_value([]).run()
        self.assertEqual(app.tabs[2].metric[0].value, "0")
        self.assertEqual(app.tabs[3].metric[0].value, "80.5")
        self.assertEqual(len(app.exception), 0)

    def test_scoring_missing_policy_still_shows_risk(self):
        original_read = pd.read_csv

        def without_policy(path, *args, **kwargs):
            frame = original_read(path, *args, **kwargs)
            return frame.loc[frame.client_id.ne("C001")] if Path(path).name == "policies.csv" else frame

        with patch("pandas.read_csv", side_effect=without_policy):
            app = open_app()
        self.assertEqual(app.tabs[3].metric[0].value, "0.0")
        self.assertEqual(app.tabs[3].metric[1].value, "—")
        self.assertTrue(any("Полис клиента не найден" in element.value for element in app.tabs[3].warning))
        self.assertEqual(len(app.exception), 0)

    def test_fnol_photo_demo_for_orlov_and_other_crash_clients(self):
        app = open_app()
        self.assertFalse(any('Анализ фото' in item.value for item in app.tabs[0].subheader))
        select_trip(app, 6)
        self.assertIn('Орлов Максим', app.sidebar.selectbox[0].options[6])
        profile = ' '.join(element.value for element in app.sidebar.markdown)
        for value in ('Орлов Максим', 'Renault Duster', '2021', '22 года', 'P007', '10 000 ₽'):
            self.assertIn(value, profile)
        self.assertEqual(app.session_state['selected_trip_id'], 'T019')
        self.assertTrue(any(item.value == 'Клиент ещё не загрузил фото. FNOL создан автоматически' for item in app.tabs[0].info))
        app.checkbox(key='fnol_demo_photo_T019').check().run()
        headings = [item.value for item in app.tabs[0].subheader]
        for expected in ('Анализ фото ДТП от клиента', 'Похожие случаи из базы', 'Предварительная выплата', 'Риски и рекомендации'):
            self.assertIn(expected, headings)
        self.assertEqual(app.tabs[0].metric[0].value, '180 130 ₽')
        self.assertEqual(len(app.tabs[0].dataframe[0].value), 3)
        self.assertTrue(any('Направить на осмотр' in item.value for item in app.tabs[0].info))
        self.assertIn('23:25:00', app.tabs[0].error[0].value)
        # C006 remains Волкова with the original crash trip T016.
        select_trip(app, 5)
        self.assertEqual(app.session_state['selected_trip_id'], 'T016')
        self.assertFalse(app.checkbox(key='fnol_demo_photo_T016').value)
        app.checkbox(key='fnol_demo_photo_T016').check().run()
        self.assertEqual(app.tabs[0].metric[0].value, '180 130 ₽')
        self.assertIn('20:27:00', app.tabs[0].error[0].value)
        select_trip(app, 5, 1)
        self.assertFalse(any('Анализ фото' in item.value for item in app.tabs[0].subheader))
        self.assertEqual(len(app.exception), 0)

    def test_fnol_upload_and_missing_demo_do_not_break_trip_viewer(self):
        import io
        from PIL import Image
        content = io.BytesIO()
        Image.new('RGB', (32, 32), 'gray').save(content, format='PNG')

        class Upload:
            name = '../front.png'
            def getvalue(self):
                return content.getvalue()

        with patch('photo_views.st.file_uploader', return_value=Upload()):
            app = open_app()
            select_trip(app, 6)
        self.assertEqual(app.tabs[0].metric[0].value, '180 130 ₽')
        self.assertEqual(len(app.exception), 0)
        self.assertIn('FNOL', app.tabs[0].error[0].value)
        with patch('photo_views.demo_photo', return_value=None):
            app = open_app()
            select_trip(app, 6)
            app.checkbox(key='fnol_demo_photo_T019').check().run()
        self.assertTrue(any('Демо-фото не найдено' in item.value for item in app.tabs[0].warning))
        self.assertEqual(len(app.exception), 0)

    def test_claim_dispatcher_guarded_workflow_and_dossier(self):
        from workflow_store import WorkflowStore
        app = open_app()
        app.selectbox(key='ops_claim_id').set_value('T019').run()
        self.assertEqual(app.sidebar.selectbox[0].value, 'C007')
        app.button(key='agent_prepare_C007').click().run()
        self.assertTrue(any('коммерческое предложение отложено' in text.value for text in app.tabs[2].info))
        app.button(key='ops_photo_T019').click().run()
        store = WorkflowStore(app.session_state['workflow_store_path'])
        self.assertTrue(store.get('photo', 'T019'))
        self.assertTrue(any('уже сохранена сводка фото' in text.value for text in app.tabs[0].info))
        app.button(key='ops_take_T019').click().run()
        app.button(key='ops_review_T019').click().run()
        self.assertTrue(any('Досье не готово' in text.value for text in app.tabs[2].error))
        self.assertEqual(store.get('claim','T019')['payload']['status'], 'IN_PROGRESS')
        app.checkbox(key='ops_docs_T019').check().run()
        app.button(key='ops_inspect_T019').click().run()
        app.checkbox(key='ops_inspection_T019').check().run()
        app.button(key='ops_review_T019').click().run()
        self.assertEqual(store.get('claim','T019')['payload']['status'], 'REVIEW')
        app.button(key='ops_build_T019').click().run()
        self.assertIn('FNOL-T019', app.session_state['ops_dossier_T019']['json'])
        app.button(key='ops_close_T019').click().run()
        self.assertEqual(store.get('claim','T019')['payload']['status'], 'CLOSED')
        self.assertEqual(len(app.exception), 0)

    def test_agent_contact_plan_persists_without_duplicate_actions(self):
        from workflow_store import WorkflowStore
        app = open_app()
        app.button(key='agent_prepare_C001').click().run()
        app.text_area(key='agent_message_C001').set_value('Согласованный оператором черновик.').run()
        app.button(key='agent_plan_C001').click().run()
        app.button(key='agent_plan_C001').click().run()
        store = WorkflowStore(app.session_state['workflow_store_path'])
        self.assertEqual(store.get('contact','C001:renewal')['payload']['message'], 'Согласованный оператором черновик.')
        self.assertEqual(len(store.history('contact', 'C001:renewal')), 1)
        fresh = AppTest.from_file(str(APP_PATH), default_timeout=20)
        fresh.session_state['workflow_store_path'] = app.session_state['workflow_store_path']
        fresh.run()
        self.assertTrue(any(metric.label=='Контактов в плане' and metric.value=='1' for metric in fresh.tabs[2].metric))
        fresh.button(key='agent_done_C001:renewal').click().run()
        self.assertEqual(store.get('contact','C001:renewal')['payload']['status'], 'DONE')
        self.assertEqual(len(fresh.exception), 0)


class EventExplanationTests(unittest.TestCase):
    def test_acceleration_explains_the_whole_two_second_manoeuvre(self):
        from event_descriptions import describe_event
        acceleration = 25 / (3.6 * 9.80665)
        samples = pd.DataFrame({
            "timestamp": pd.date_range("2026-12-01 12:00:00", periods=4, freq="s"),
            "speed_kmh": [10, 35, 60, 60], "accel_x": [0, acceleration, acceleration, 0],
        })
        event = pd.Series({"timestamp": samples.iloc[1]["timestamp"],
                           "event_type": "HARD_ACCEL", "value": acceleration})
        text = describe_event(event, samples)
        self.assertIn("с 10 до 60 км/ч за 2 с", text)
        self.assertIn("12:00:00–12:00:02", text)

    def test_missing_samples_do_not_invent_a_one_second_acceleration(self):
        from event_descriptions import describe_event
        samples = pd.DataFrame({
            "timestamp": pd.to_datetime(["2026-12-01 12:00:00", "2026-12-01 12:00:02"]),
            "speed_kmh": [10, 60], "accel_x": [0, 0.7],
        })
        event = pd.Series({"timestamp": samples.iloc[1]["timestamp"],
                           "event_type": "HARD_ACCEL", "value": 0.7})
        text = describe_event(event, samples)
        self.assertIn("0,7 g", text)
        self.assertNotIn("за 1 с", text)

    def test_actual_crash_and_russian_popups(self):
        from event_descriptions import describe_event, EVENT_NAMES
        samples = pd.read_csv(ROOT / "data" / "telemetry.csv", parse_dates=["timestamp"])
        events = pd.read_csv(ROOT / "data" / "events.csv", parse_dates=["timestamp"])
        crash = events.loc[events.event_type.eq("CRASH")].iloc[0]
        text = describe_event(crash, samples.loc[samples.trip_id.eq(crash.trip_id)])
        self.assertIn("удар 4 g", text)
        self.assertIn("с 25 до 0 км/ч за 1 с", text)
        self.assertIn("оставался неподвижным", text)
        for _, event in events.iterrows():
            text = describe_event(event, samples.loc[samples.trip_id.eq(event.trip_id)])
            self.assertTrue(text)
            self.assertNotIn(event.event_type, text)
            self.assertTrue(EVENT_NAMES[event.event_type])


if __name__ == "__main__":
    unittest.main()
