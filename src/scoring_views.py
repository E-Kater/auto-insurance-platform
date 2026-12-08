"""Portfolio and scoring tabs, using reference events and cached input frames."""

import pandas as pd
import streamlit as st

from presentation import TEAL

from event_descriptions import EVENT_NAMES
from driver_profile import classify_driver
from scoring import (FACTOR_NAMES, PRODUCTS, SERVICES, WEIGHTS, build_feature_table, explain,
                     recommend_product, score_client, score_portfolio, simulate_transition)


def rubles(value):
    return f"{value:,.0f} ₽".replace(",", " ")


@st.cache_data(show_spinner=False)
def calculate_portfolio(clients, events, trips, telemetry):
    """Cache risk and transition opportunities against one common cohort."""
    features = build_feature_table(events, trips, clients.client_id, telemetry_df=telemetry)
    scores = score_portfolio(clients, events, trips, telemetry_df=telemetry)
    if not {"transition_potential", "transition_option", "transition_timing"}.issubset(scores.columns):
        raise ValueError("В расчёте портфеля отсутствуют данные о возможностях перехода")
    return features, scores


def latest_policies(policies):
    """Select one latest policy per client so joins cannot multiply premiums."""
    sort = [column for column in ("start_date", "policy_id") if column in policies]
    ordered = policies.sort_values(sort, kind="stable") if sort else policies
    return ordered.drop_duplicates("client_id", keep="last")


def render_portfolio(data, scores):
    """Render product filters, scoped totals and risk-coloured client rows."""
    st.subheader("Портфель клиентов")
    st.caption("Риск рассчитан по эталонным событиям всех поездок. Фильтр не меняет шкалу риска.")
    products = sorted(data["clients"]["product"].unique().tolist())
    product_filter, client_search = st.columns(2)
    selected = product_filter.multiselect("Продукты в портфеле", products, default=products, key="portfolio_products")
    search = client_search.text_input("Найти клиента", placeholder="ID или имя", key="portfolio_search")
    filtered = scores.loc[scores["product"].isin(selected)].copy()
    policies = latest_policies(data["policies"])
    joined = filtered.merge(policies[["client_id", "premium_rub"]], on="client_id", how="left", validate="one_to_one")
    trips = data["trips"].loc[data["trips"].client_id.isin(filtered.client_id)]
    count = len(filtered)
    columns = st.columns(5)
    columns[0].metric("Клиентов", count)
    columns[1].metric("Средний риск", f"{filtered.risk.mean():.1f}" if count else "—")
    columns[2].metric("Поездок с ДТП", int(trips.has_crash.astype("string").str.lower().eq("true").sum()))
    columns[3].metric("Суммарная премия", rubles(joined.premium_rub.sum()))
    columns[4].metric("Потенциал перехода", f"{int(filtered.transition_potential.sum())} из {count}",
                      help="Подходящее расширение пакета или платная услуга. Это не предложение немедленно продавать полис.")
    if joined.empty:
        st.info("Выберите хотя бы один продукт, чтобы увидеть клиентов.")
        return
    if joined.premium_rub.isna().any():
        st.warning("У части клиентов не найден полис: их премии не включены в сумму.")
    display = joined[["client_id", "name", "product", "premium_rub", "risk", "discount_pct", "loading_pct",
                      "top_factor", "recommended_product", "transition_potential", "transition_option",
                      "transition_timing"]].sort_values("risk", ascending=False, kind="stable")
    if search.strip():
        query = search.strip().casefold()
        display = display.loc[display.client_id.str.casefold().str.contains(query, regex=False)
                              | display.name.str.casefold().str.contains(query, regex=False)]
    page_size = 100
    page_count = max(1, (len(display) + page_size - 1) // page_size)
    st.session_state["portfolio_page"] = min(max(1, int(st.session_state.get("portfolio_page", 1))), page_count)
    page = (st.number_input("Страница портфеля", min_value=1, max_value=page_count,
                            step=1, key="portfolio_page") if page_count > 1 else 1)
    first_row = (int(page) - 1) * page_size + 1 if len(display) else 0
    st.caption(f"Показаны строки {first_row}–{min(len(display), int(page)*page_size)} из {len(display)} найденных клиентов; сортировка по риску.")
    display = display.iloc[(int(page)-1)*page_size:int(page)*page_size].copy()
    display["transition_potential"] = display.transition_potential.map({True: "✓", False: "—"})
    style = display.style.apply(
        lambda row: ["background-color: " + ("#edf6f1" if row.risk < 30 else "#fcf5e8" if row.risk <= 60 else "#fbefef")
                     + "; color: #182c43"] * len(row), axis=1,
    ).format({"premium_rub": "{:,.0f}", "risk": "{:.1f}", "discount_pct": "{:.1f}%", "loading_pct": "{:.1f}%"}, na_rep="—")
    st.dataframe(style, hide_index=True, use_container_width=True, column_order=[
        "client_id", "name", "product", "risk", "transition_potential", "transition_option",
        "transition_timing", "premium_rub", "discount_pct", "loading_pct", "top_factor", "recommended_product",
    ], column_config={
        "client_id": "Клиент", "name": "Имя", "product": "Продукт", "premium_rub": "Премия, ₽",
        "risk": "Риск", "discount_pct": "Скидка", "loading_pct": "Надбавка", "top_factor": "Главный фактор",
        "recommended_product": "Рекомендованный пакет",
        "transition_potential": st.column_config.TextColumn("Потенциал перехода", help="Расширение пакета или подходящая платная услуга; бесплатный разбор не считается."),
        "transition_option": "Что можно предложить", "transition_timing": "Когда обсуждать",
    })
    st.caption("Зелёный: риск <30 · жёлтый: 30–60 · красный: >60. Показатели относятся к выбранным продуктам.")
    st.caption("Потенциал включает переход на расширенный пакет и полезные платные услуги. После ДТП — обсуждение при продлении, после разбора случая; только бесплатный разбор вождения не даёт галочку.")


def _render_formula(features):
    with st.expander("Как рассчитан риск и стоимость"):
        st.write("Для каждого признака: (значение − минимум) / (максимум − минимум) по полному портфелю. "
                 "Затем суммируются взвешенные признаки; итоговая сумма также нормализуется на 0–100. "
                 "Признаки с одинаковым значением у всех дают нулевой вклад.")
        st.dataframe(pd.DataFrame({"Признак": [FACTOR_NAMES[key] for key in WEIGHTS], "Вес": list(WEIGHTS.values())}),
                     hide_index=True, use_container_width=True)
        st.caption(f"В сравнении {features.attrs['normalization']['n_clients']} клиентов. Это относительный индекс, а не вероятность ДТП.")
        st.write("При риске <30: скидка = −15% × (30 − риск) / 30. При риске >60: надбавка = 25% × (риск − 60) / 40. "
                 "От 30 до 60 тариф не меняется. Средняя скорость и число дождливых поездок показаны для контекста и не имеют отдельного веса.")
        st.caption("Демонстрационные коэффициенты пакетов: base ×1, premier ×1,20, premier_plus ×1,35. "
                   "Стоимость перехода = текущая премия × отношение коэффициентов × поправка риска + выбранные услуги, "
                   "которые не включены в пакет. Это сценарий будущего продления.")


def _render_services(recommendation, current):
    suggested = recommendation["recommended_services"]
    if suggested:
        st.markdown("**Подходящие услуги**")
        for service in suggested:
            cost = "включено в текущий пакет" if service["included"] else "бесплатно" if not service["annual_price_rub"] else rubles(service["annual_price_rub"]) + " в год, по желанию"
            st.write(f"**{service['name']}** · {cost}")
            st.caption(service["description"])
    with st.expander("Пакеты и дополнительные услуги"):
        st.dataframe(pd.DataFrame([{"Пакет": key, "Покрытие": item["coverage"], "Франшиза по модели": rubles(item["deductible_rub"])}
                                   for key, item in PRODUCTS.items()]), hide_index=True, use_container_width=True)
        st.dataframe(pd.DataFrame([{"Услуга": item["name"], "Цена в год": rubles(item["annual_price_rub"]), "Описание": item["description"]}
                                   for item in SERVICES.values()]), hide_index=True, use_container_width=True)
        st.caption(f"Текущий пакет: {current}. Платные услуги не подключаются автоматически; услуги внутри пакета повторно не оплачиваются.")


def render_scoring(data, features):
    """Use the shared sidebar client; score all their trips and reference events."""
    client_id = st.session_state["selected_client_id"]
    client = data["clients"].loc[data["clients"].client_id.eq(client_id)].iloc[0]
    feature = features.loc[features.client_id.eq(client_id)].iloc[0]
    result = score_client(feature)
    st.subheader(f"Оценка вождения · {client['name']}")
    st.caption(f"{client_id} · поездок: {int(feature.n_trips)} · весь период наблюдений; изменения конструктора не влияют на эталонную оценку.")
    policies = latest_policies(data["policies"])
    selected = policies.loc[policies.client_id.eq(client_id)]
    policy = selected.iloc[0] if not selected.empty else None
    risk = result["risk"]
    level, color = ("Низкий риск", "#15803d") if risk < 30 else ("Средний риск", "#a16207") if risk <= 60 else ("Высокий риск", "#b91c1c")
    st.markdown(f"<style>.st-key-score_risk [data-testid='stMetricValue'] {{color:{color}}}</style>", unsafe_allow_html=True)
    left, middle, right = st.columns(3)
    with left, st.container(border=True, key="score_risk"):
        st.metric("Риск, 0–100", f"{risk:.1f}")
        st.caption(level)
    adjustment = result["discount_pct"] + result["loading_pct"]
    with middle, st.container(border=True, key="score_adjustment"):
        amount = float(policy.premium_rub) * adjustment / 100 if policy is not None else None
        st.metric("Скидка к тарифу" if adjustment < 0 else "Надбавка к тарифу" if adjustment > 0 else "Изменение тарифа",
                  rubles(amount) if amount is not None else "—")
        st.caption(f"{adjustment:+.1f}% от текущей премии")
    with right, st.container(border=True, key="score_premium"):
        st.metric("Премия после оценки", rubles(float(policy.premium_rub) * (1 + adjustment / 100)) if policy is not None else "—")
        st.caption("Тот же пакет, без платных допуслуг")
    if policy is None:
        st.warning("Полис клиента не найден: денежный расчёт и симуляция недоступны.")
    if pd.isna(feature.max_speed):
        st.warning("Нет телеметрии скорости: скоростные признаки не участвуют в оценке.")
    details, summary = st.columns([3, 2], gap="large")
    with details:
        st.subheader("Из чего складывается риск")
        contributions = pd.DataFrame({"Признак": [FACTOR_NAMES[key] for key in result["contributions"]],
                                      "Пункты риска": list(result["contributions"].values())}).set_index("Признак")
        st.bar_chart(contributions, y="Пункты риска", horizontal=True, color=TEAL, height=300)
        st.info(explain(feature, result["contributions"]))
    with summary:
        st.subheader("События клиента")
        counts = [{"Тип события": EVENT_NAMES[kind], "Количество": int(feature[name])}
                  for kind, name in (("SPEEDING", "n_speeding"), ("HARD_BRAKING", "n_hard_braking"),
                                     ("HARD_ACCEL", "n_hard_accel"), ("SHARP_TURN", "n_sharp_turn"),
                                     ("NIGHT_DRIVING", "n_night"), ("CRASH", "n_crash"))]
        st.dataframe(pd.DataFrame(counts), hide_index=True, use_container_width=True)
        speed = f"{feature.max_speed:.1f} / {feature.mean_speed:.1f} км/ч" if pd.notna(feature.max_speed) else "нет данных"
        st.caption(f"Максимальная / средняя скорость: {speed}. Поездок в дождь: {int(feature.n_rain_trips)}.")
    profile = classify_driver(client, data["trips"], data["events"], risk)
    st.subheader("ИИ-анализ стиля вождения")
    left, right = st.columns([2, 3])
    left.metric("Профиль по наблюдаемым поездкам", profile["profile"],
                f"уверенность {profile['confidence']:.0%}")
    with right:
        st.markdown("**Что повлияло на вывод**")
        for evidence in profile["evidence"]:
            st.write(f"• {evidence}")
        if profile["traits"]:
            st.caption("Дополнительные признаки: " + " · ".join(profile["traits"]))
    st.caption("Демо-анализ по прозрачным правилам, не профессиональная идентификация и не основание для автоматического отказа или изменения полиса.")
    _render_formula(features)
    recommendation = recommend_product(feature, result, client, policy if policy is not None else {})
    st.subheader("Рекомендация ИИ")
    st.caption("Рекомендация сформирована прозрачными правилами; внешние модели не используются.")
    message = (f"Рекомендуемый пакет: **{recommendation['recommended_product']}**.\n\n"
               f"{recommendation['expected_effect']}\n\n{recommendation['reason']}")
    (st.success if recommendation["upsell"] else st.info)(message)
    if recommendation["transition_potential"]:
        st.caption(f"Возможность: {recommendation['transition_option']}. {recommendation['transition_timing']}. "
                   f"{recommendation['transition_reason']}")
    _render_services(recommendation, client["product"])
    confidence = recommendation["confidence"]
    st.progress(confidence)
    st.caption(f"Уверенность: {confidence:.0%}")
    st.caption("По объёму истории: <5 поездок — 30%, 5–9 — 60%, от 10 — 90%.")
    if policy is None:
        return
    with st.container(border=True):
        st.markdown("**Сравнить вариант на будущее продление**")
        products = list(PRODUCTS)
        key = f"simulation_product_{client_id}"
        target = st.selectbox("Пакет для сравнения", products,
                              index=products.index(recommendation["recommended_product"]), key=key)
        included = set(PRODUCTS[target]["services"])
        options = [name for name in SERVICES if name not in included]
        service_key = f"simulation_services_{client_id}"
        if service_key in st.session_state:
            st.session_state[service_key] = [name for name in st.session_state[service_key] if name in options]
        services = st.multiselect("Дополнительные услуги", options,
                                  format_func=lambda name: f"{SERVICES[name]['name']} · {rubles(SERVICES[name]['annual_price_rub'])}/год",
                                  key=service_key, help="Все платные услуги по умолчанию выключены.")
        st.caption("Цены и покрытия — параметры демонстрационной модели. Действующий полис не изменяется.")
        if st.button("Смоделировать переход", key=f"simulate_{client_id}", type="primary"):
            st.session_state[f"simulation_open_{client_id}"] = True
        if st.session_state.get(f"simulation_open_{client_id}"):
            comparison = simulate_transition(client, policy, result, target, services)
            st.dataframe(comparison, hide_index=True, use_container_width=True)
            st.caption("В стоимость включены поправка риска и выбранные услуги; повторной оплаты услуг внутри пакета нет.")
