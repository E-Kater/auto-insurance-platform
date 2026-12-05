"""Two operational assistants inside the portfolio, sharing the existing client."""

import hashlib
import json
from pathlib import Path
import sqlite3

import pandas as pd
import streamlit as st

from claims_agent import (ACTION_LABELS, STATUSES, build_claim_queue, claim_brief, demo_date,
                          photo_evidence, transition_claim)
from renewal_agent import build_renewal_queue, latest_client_policy, prepare_proposal
from workflow_store import WorkflowStore


ROOT = Path(__file__).resolve().parents[1]


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)


def _signature(value):
    return hashlib.sha256(_encoded(value).encode()).hexdigest()


def _store():
    return WorkflowStore(st.session_state.get("workflow_store_path"))


def _focus_case(mapping):
    selected = st.session_state["ops_claim_id"]
    if selected:
        client_id = mapping[selected]
        st.session_state["client_id"] = client_id
        st.session_state[f"trip_id_{client_id}"] = selected


def _claim_action(data, trip_id, action):
    """Re-read current state inside each callback before an atomic versioned save."""
    try:
        store = _store()
        case = next(case for case in build_claim_queue(data, store) if case["trip_id"] == trip_id)
        record = store.get("claim", trip_id)
        old = record["payload"] if record else {}
        owner = st.session_state.get(f"ops_owner_{trip_id}", "Группа урегулирования")
        next_state = transition_claim(case, old, action, owner,
                                      st.session_state.get(f"ops_docs_{trip_id}", False),
                                      st.session_state.get(f"ops_inspection_{trip_id}", False))
        store.save("claim", trip_id, next_state, ACTION_LABELS[action], owner,
                   expected_version=record["version"] if record else 0)
        st.session_state["ops_notice"] = ("success", f"{case['case_id']}: {ACTION_LABELS[action].lower()}.")
    except (ValueError, StopIteration, OSError, sqlite3.Error) as error:
        st.session_state["ops_notice"] = ("error", str(error))


def _attach_orlov_photo(trip_id):
    try:
        path = ROOT / "data/img/accident/client_007.jpeg"
        evidence = photo_evidence(path, trip_id, "C007", "demo")
        _store().save("photo", trip_id, evidence, "Прикреплено демо-фото Орлова", "Демо-оператор")
        st.session_state["ops_notice"] = ("success", "Демо-фото связано с делом Орлова; оценка и риски доступны в досье.")
    except (ValueError, OSError, sqlite3.Error) as error:
        st.session_state["ops_notice"] = ("error", str(error))


def _history_frame(store, trip_id):
    events = store.history("claim", trip_id) + store.history("photo", trip_id)
    events.sort(key=lambda event: event["id"])
    return pd.DataFrame([{"Время (МСК)": pd.Timestamp(event["created_at"]).tz_convert("Europe/Moscow").strftime("%d.%m.%Y %H:%M:%S"),
                          "Действие": event["action"], "Ответственный": event["actor"]}
                         for event in events], columns=["Время (МСК)", "Действие", "Ответственный"])


def _render_dossier(case, store):
    trip_id = case["trip_id"]
    digest = _signature(case)
    key = f"ops_dossier_{trip_id}"
    if st.button("Собрать досье для эксперта", key=f"ops_build_{trip_id}"):
        history = store.history("claim", trip_id) + store.history("photo", trip_id)
        st.session_state[key] = {"signature": digest, "markdown": claim_brief(case),
                                 "json": _encoded({"case": case, "audit": sorted(history, key=lambda event: event["id"])})}
    document = st.session_state.get(key)
    if document and document["signature"] == digest:
        with st.container(border=True):
            st.markdown("**Досье для эксперта**")
            st.markdown(document["markdown"].replace("# Досье", "### Досье", 1))
            left, right = st.columns(2)
            left.download_button("Скачать досье Markdown", document["markdown"], file_name=f"{case['case_id']}.md",
                                 mime="text/markdown", key=f"ops_md_{trip_id}")
            right.download_button("Скачать досье JSON", document["json"], file_name=f"{case['case_id']}.json",
                                  mime="application/json", key=f"ops_json_{trip_id}")
    elif document:
        st.caption("Данные дела изменились — пересоберите досье, чтобы выгрузить актуальную версию.")
    history = _history_frame(store, trip_id)
    if not history.empty:
        with st.container(border=True):
            st.markdown("**Журнал действий сотрудника**")
            st.dataframe(history, hide_index=True, use_container_width=True)


def _render_claims(data, store, cases, as_of):
    with st.expander("ИИ-диспетчер урегулирования", expanded=True):
        st.caption("Сокращает ручной сбор досье и помогает не пропустить срочное дело. "
                   "Целевые сроки демо: взятие дела в работу — 15 минут, осмотр — 24 часа; это не нормативные сроки.")
        active = [case for case in cases if case["status"] != "CLOSED"]
        left, middle, right = st.columns(3)
        left.metric("Дел в работе", len(active))
        middle.metric("За целевым сроком", sum(case["sla_late"] for case in active))
        right.metric("Неполных досье", sum(case["readiness"] < 1 for case in active))
        if not cases:
            st.info("Поездок с ДТП пока нет.")
            return
        rows = [{"Дело": case["case_id"], "Клиент": case["name"], "Приоритет": case["priority"],
                 "Статус": case["status_label"], "Готовность": f"{case['readiness']:.0%}",
                 "Взять в работу до": case["reaction_due"] or "Нет данных", "Ответственный": case["owner"]} for case in cases]
        queue_frame = pd.DataFrame(rows)
        styled = queue_frame.style.apply(lambda row: [
            "background-color:" + ("#fde9e8" if row['Приоритет'] >= 80 else "#fff4d6" if row['Приоритет'] >= 50 else "#e8f5ec")
            + ";color:#17212f"] * len(row), axis=1)
        st.dataframe(styled, hide_index=True, use_container_width=True, column_config={
            "Приоритет": st.column_config.NumberColumn(help="25 базовых пунктов +30 за просрочку первичной реакции +20 за просрочку осмотра +15 за необходимость осмотра +10 за неподтверждённый период полиса; максимум 100.")})
        mapping = {case["trip_id"]: case["client_id"] for case in cases}
        labels = {case["trip_id"]: f"{case['case_id']} · {case['name']}" for case in cases}
        focused = st.session_state.get("selected_trip_id")
        st.session_state["ops_claim_id"] = focused if focused in mapping else None
        selected = st.selectbox("Дело на обработку", [None, *mapping], key="ops_claim_id",
                                format_func=lambda value: labels.get(value, "Выберите дело из очереди"),
                                on_change=_focus_case, args=(mapping,))
        if selected is None:
            return
        case = next(case for case in cases if case["trip_id"] == selected)
        record = store.get("claim", selected)
        state = record["payload"] if record else {}
        st.markdown(f"**{case['name']} · {case['vehicle']} · {case['status_label']}**")
        st.caption("Приоритет: " + "; ".join(case["priority_reasons"] or ["Проверить материалы и продолжить обработку"]))
        st.progress(case["readiness"])
        facts, actions = st.columns([1.2, 1], gap="large")
        with facts:
            st.markdown("**Проверка досье**")
            st.dataframe(pd.DataFrame([{"Проверка": item["label"], "Результат": "✓" if item["ok"] else "Не хватает"}
                                       for item in case["checks"]]), hide_index=True, use_container_width=True)
            if case["reserve_rub"] is not None:
                st.metric("Ориентир резерва после франшизы", f"{case['reserve_rub']:,.0f} ₽".replace(",", " "))
                st.caption("По демо-фото и известной франшизе. Лимиты и окончательная выплата требуют проверки специалиста.")
            if case["photo"]:
                st.caption(f"Фото: {case['photo']['filename']} · источник: {case['photo']['source']}")
            elif case["client_id"] == "C007":
                st.button("Прикрепить демо-фото Орлова", key=f"ops_photo_{selected}", on_click=_attach_orlov_photo, args=(selected,))
            st.caption(f"Срез очереди: {as_of:%d.%m.%Y %H:%M}. Это демонстрационное рабочее дело.")
        with actions:
            st.markdown("**Следующее действие**")
            closed = case["status"] == "CLOSED"
            teams = ["Группа урегулирования", "Эксперт по ущербу", "Служба поддержки"]
            owner_key = f"ops_owner_{selected}"
            st.session_state[owner_key] = state.get("owner", teams[0])
            st.selectbox("Ответственный за дело", teams, key=owner_key, disabled=closed,
                         on_change=_claim_action, args=(data, selected, "checks"))
            st.session_state[f"ops_docs_{selected}"] = bool(state.get("documents_checked")) and not case["review_invalidated"]
            st.checkbox("Материалы клиента проверены", key=f"ops_docs_{selected}", disabled=closed,
                        on_change=_claim_action, args=(data, selected, "checks"))
            st.session_state[f"ops_inspection_{selected}"] = case["inspection_done"]
            st.checkbox("Осмотр выполнен специалистом", key=f"ops_inspection_{selected}",
                        disabled=closed or not case["inspection_required"], on_change=_claim_action, args=(data, selected, "checks"))
            for action in ("take", "request", "inspect", "review", "close"):
                disabled = closed or (action == "take" and case["status"] != "NEW")
                st.button(ACTION_LABELS[action], key=f"ops_{action}_{selected}", disabled=disabled,
                          on_click=_claim_action, args=(data, selected, action), use_container_width=True)
        _render_dossier(case, store)


def _render_renewals(data, features, scores, claims, store, as_of):
    with st.expander("Агент продления и удержания", expanded=True):
        st.caption("Находит клиентов, которым нужен контакт, и готовит предложение с объяснимой ценой. "
                   "При незавершённом ДТП вместо продажи готовит сервисное обращение.")
        queue = build_renewal_queue(data["clients"], data["policies"], features, scores, claims, as_of)
        plans = store.all("contact")
        left, middle, right = st.columns(3)
        left.metric("Продление в ближайшие 60 дней", int(queue.days_to_renewal.between(0, 60).sum()))
        middle.metric("Изменение тарифа >10%", int(queue.loading_pct.gt(10).sum()))
        right.metric("Контактов в плане", sum(record["payload"].get("status") == "PLANNED" for record in plans.values()))
        view = queue[["client_id", "name", "end_date", "days_to_renewal", "priority", "purpose"]].rename(columns={
            "client_id": "Клиент", "name": "Имя", "end_date": "Полис до", "days_to_renewal": "Дней до продления",
            "priority": "Приоритет контакта", "purpose": "Причина контакта"})
        st.dataframe(view, hide_index=True, use_container_width=True, column_config={
            "Приоритет контакта": st.column_config.NumberColumn(help="Индекс очереди по сроку продления, изменению тарифа и незавершённым ДТП. Это не вероятность ухода клиента.")})
        client_id = st.session_state["selected_client_id"]
        found = queue.loc[queue.client_id.eq(client_id)]
        if found.empty:
            st.info("Для подготовки предложения нужен полис выбранного клиента.")
            return
        row = found.iloc[0]
        client = data["clients"].loc[data["clients"].client_id.eq(client_id)].iloc[0]
        policy = latest_client_policy(data["policies"], client_id)
        feature = features.loc[features.client_id.eq(client_id)].iloc[0]
        st.markdown(f"**Следующий контакт: {client['name']} · {row.purpose}**")
        st.caption("Основания: " + "; ".join(row.signals))
        channel = st.radio("Формат черновика", ["Сообщение в приложении", "Сценарий звонка"], horizontal=True, key="agent_contact_channel")
        proposal = prepare_proposal(client, policy, feature, row, channel)
        proposal["prepared_as_of"] = as_of.isoformat(sep=" ")
        planned_for = as_of if row.open_claims else max(as_of.normalize(), pd.Timestamp(row.end_date) - pd.Timedelta(days=30))
        proposal["planned_for"] = planned_for.isoformat(sep=" ")
        signature = _signature(proposal)
        key, message_key = f"agent_draft_{client_id}", f"agent_message_{client_id}"
        if st.button("Подготовить обращение", key=f"agent_prepare_{client_id}", type="primary"):
            st.session_state[key] = {"signature": signature, "proposal": proposal}
            st.session_state[message_key] = proposal["message"]
        draft = st.session_state.get(key)
        if draft and draft["signature"] == signature:
            if proposal["commercial_blocked"]:
                st.info("Незавершённое ДТП: коммерческое предложение отложено. Подготовлен сервисный сценарий.")
            else:
                st.dataframe(pd.DataFrame(proposal["comparison"]), hide_index=True, use_container_width=True)
                delta = proposal["increment_vs_renewal_rub"]
                st.caption(f"Разница с продлением текущего пакета: {delta:,.0f} ₽. "
                           "Сравнение учитывает одну и ту же тарифную поправку; включённые услуги повторно не оплачиваются.".replace(",", " "))
            st.caption(proposal["rationale"])
            # The committed draft also survives widget cleanup on client switches.
            if message_key not in st.session_state:
                st.session_state[message_key] = draft["proposal"]["message"]
            message = st.text_area("Черновик для согласования", key=message_key, height=180)
            draft["proposal"]["message"] = message
            st.session_state[key] = draft
            st.caption(f"Планируемый контакт: {planned_for:%d.%m.%Y}. Все суммы — предварительная модель продления.")
            plan_id = f"{client_id}:{'service' if proposal['commercial_blocked'] else 'renewal'}"
            if st.button("Добавить в план контактов", key=f"agent_plan_{client_id}", disabled=not message.strip()):
                committed = {**proposal, "message": message}
                previous = store.get("contact", plan_id)
                store.save("contact", plan_id, committed, "Согласован план контакта", "Демо-менеджер",
                           expected_version=previous["version"] if previous else 0)
                st.session_state["ops_notice"] = ("success", "Обращение сохранено в локальном плане. Сообщение не отправлялось.")
                st.rerun()
            st.download_button("Скачать черновик", message, file_name=f"contact-{client_id}.txt", mime="text/plain",
                               key=f"agent_download_{client_id}")
        elif draft:
            st.warning("Данные клиента, дела или формат изменились. Подготовьте новый черновик перед добавлением в план.")
        plans = store.all("contact")
        if plans:
            with st.container(border=True):
                st.markdown("**Сохранённый план контактов**")
                table = [{"Клиент": value["payload"]["client_id"], "Задача": value["payload"]["purpose"],
                          "Дата": value["payload"]["planned_for"][:10], "Статус": "Запланирован" if value["payload"]["status"] == "PLANNED" else "Выполнен"}
                         for value in plans.values()]
                st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)
                st.download_button("Выгрузить план JSON", _encoded({key: record["payload"] for key, record in plans.items()}),
                                   file_name="contact-plan.json", mime="application/json", key="agent_export_plan")
                for plan_id, record in plans.items():
                    payload = record["payload"]
                    if payload["client_id"] == client_id and payload["status"] == "PLANNED":
                        if st.button("Отметить контакт выполненным", key=f"agent_done_{plan_id}"):
                            store.save("contact", plan_id, {**payload, "status": "DONE"}, "Сотрудник отметил выполнение контакта",
                                       "Демо-менеджер", expected_version=record["version"])
                            st.session_state["ops_notice"] = ("success", "Выполнение отмечено сотрудником; приложение сообщений не отправляло.")
                            st.rerun()
                st.caption("Планы сохраняются локально. Отправки в CRM, звонков и сообщений приложение не выполняет.")


def render_business_workspace(data, features, scores):
    """Extend the portfolio without changing its original overview or risk model."""
    st.divider()
    st.subheader("Центр действий страховой компании")
    st.caption("Два демонстрационных помощника: собирают факты, предлагают следующий шаг и сохраняют решения сотрудника. "
               "Очереди охватывают весь портфель независимо от фильтра продуктов выше.")
    notice = st.session_state.pop("ops_notice", None)
    if notice:
        (st.success if notice[0] == "success" else st.error)(notice[1])
    try:
        store = _store()
        as_of = demo_date(data["trips"])
        cases = build_claim_queue(data, store, as_of)
        _render_claims(data, store, cases, as_of)
        _render_renewals(data, features, scores, cases, store, as_of)
    except (OSError, sqlite3.Error) as error:
        st.warning(f"Локальное хранилище рабочих действий недоступно: {error}")
