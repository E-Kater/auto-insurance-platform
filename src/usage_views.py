"""Customer and insurer view of the pay-per-driving-time proposition."""

import pandas as pd
import streamlit as st
from math import ceil
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from workflow_store import WorkflowStore
from renewal_agent import latest_client_policy
from tariff_views import render_tariff_change
from usage_tariff import (BASE_RATE_PER_MINUTE_RUB, MONTHLY_ACCESS_RUB, NIGHT_FACTOR,
                          HOURLY_ACCESS_RUB, HOURLY_RATE_RUB,
                          calculate_usage, portfolio_opportunity, portfolio_loss_ratio_scenario,
                          price_month_scenario, telemetry_quality, _trip_minutes)


def rubles(value):
    return f"{value:,.0f} ₽".replace(",", " ")


def _moscow_time(value):
    return datetime.fromisoformat(value).astimezone(ZoneInfo("Europe/Moscow"))


def render_usage_tab(data, scores):
    """Compare only the observed period and expose the underlying assumptions."""
    st.subheader("Оплата за время в пути")
    st.caption("Постоянное покрытие доступно весь месяц; переменная часть начисляется только за минуты движения по телеметрии.")
    usage = calculate_usage(data["clients"], data["policies"], data["trips"], data["telemetry"], scores)
    cid = st.session_state["selected_client_id"]
    row = usage.loc[usage.client_id.eq(cid)]
    if row.empty:
        st.warning("Для клиента нет достаточной истории поездок.")
        return
    item = row.iloc[0]
    days = item.observed_days
    st.markdown(f"**{item['name']} · {cid}** · данные за {item.period_from} — {item.period_to} ({days} дн.)")
    st.info("Расчётное демо-предложение. Ставки ниже — гипотеза для обсуждения, а не утверждённый страховой тариф.")
    store = WorkflowStore(st.session_state.get("workflow_store_path"))
    cols = st.columns(4)
    cols[0].metric("В движении", f"{item.moving_minutes:.1f} мин", f"{int(item.trips)} поездок")
    annual_month = item.annual_prorated_rub * 30 / days
    recommended_total = item.hourly_total_rub if item.recommended_usage_plan == "почасовой" else item.total_rub
    recommended_month = item.hourly_monthly_equivalent_rub if item.recommended_usage_plan == "почасовой" else item.monthly_equivalent_rub
    cols[1].metric(f"Рекомендация: {item.recommended_usage_plan}", rubles(recommended_total), f"за {days} дн.")
    cols[2].metric("Годовой тариф · 30 дней", rubles(annual_month), "премия × 30 / 365")
    delta = recommended_month - annual_month
    cols[3].metric("По рекомендации · месяц", rubles(recommended_month), f"{rubles(abs(delta))} {'ниже' if delta < 0 else 'выше'} годового")

    st.subheader("Какой тариф подходит по истории поездок")
    plans = pd.DataFrame([
        {"Вариант": "Поминутный", "За период, ₽": item.total_rub, "Месячный сценарий, ₽": item.monthly_equivalent_rub,
         "Расчёт": f"{item.moving_minutes:.1f} мин × ставка + доступность"},
        {"Вариант": "Почасовой", "За период, ₽": item.hourly_total_rub, "Месячный сценарий, ₽": item.hourly_monthly_equivalent_rub,
         "Расчёт": f"{int(item.billable_hours)} ч × ставка + доступность"},
        {"Вариант": "Годовой", "За период, ₽": item.annual_prorated_rub, "Месячный сценарий, ₽": annual_month,
         "Расчёт": "Годовая премия × дни периода / 365"},
    ])
    plans["За период, ₽"] = plans["За период, ₽"].round(2)
    plans["Месячный сценарий, ₽"] = plans["Месячный сценарий, ₽"].round(2)
    st.dataframe(plans, hide_index=True, use_container_width=True)
    st.info(f"По {item.trips} поездкам за {days} дней: типичная поездка — {item.typical_trip_minutes:.0f} минут, частота по выборке — {item.monthly_trip_frequency:.1f} поездок в месяц. По текущим ставкам рекомендуем **{item.recommended_usage_plan}**. Это сравнение стоимости, клиент выбирает сам.")

    st.subheader("Смоделировать свой месяц")
    st.caption("Измените предположения о будущих поездках за 30 дней. Модель сравнит обе схемы на одинаковом сценарии.")
    a, b, c = st.columns(3)
    trips_input = a.number_input("Поездок в месяц", min_value=0, max_value=200, value=min(200, int(round(item.monthly_trip_frequency))), step=1, key=f"usage_trips_{cid}")
    duration_input = b.number_input("Средняя длительность, мин", min_value=1, max_value=1440, value=max(1, min(1440, int(round(item.typical_trip_minutes)))), step=5, key=f"usage_duration_{cid}")
    night_share = c.slider("Доля ночных поездок", min_value=0, max_value=100, value=round(item.night_minutes / item.moving_minutes * 100) if item.moving_minutes else 0, key=f"usage_night_{cid}")
    scenario = price_month_scenario(trips_input, duration_input, item.risk, night_share / 100)
    p1, p2, p3 = st.columns(3)
    p1.metric("Помесячно по минутам", rubles(scenario["minute_total"]))
    p2.metric("Помесячно по часам", rubles(scenario["hourly_total"]))
    p3.metric("Подходит по сценарию", scenario["recommended"])
    st.caption(f"Почасовой расчёт округляет каждую поездку вверх: {scenario['billable_hours']} оплачиваемых часов. Для поездки до 60 минут переменная часть почасового тарифа дешевле поминутной после {scenario['hourly_break_even_minutes']:.1f} минуты при одинаковых надбавках; итог также зависит от платы за доступность.")

    client = data["clients"].loc[data["clients"].client_id.eq(cid)].iloc[0]
    policy = latest_client_policy(data["policies"], cid)
    if policy is not None:
        render_tariff_change(client, policy, {**scenario, "risk": float(item.risk)}, store)

    st.markdown("#### Защита от неожиданного счёта")
    cap = st.slider("Месячный предел оплаты, ₽", min_value=1000, max_value=20000,
                    value=5000, step=500, key=f"usage_cap_{cid}")
    raw_bill = scenario["hourly_total"] if scenario["recommended"] == "почасовой" else scenario["minute_total"]
    capped_bill = min(raw_bill, float(cap))
    cap_delta = raw_bill - capped_bill
    c1, c2, c3 = st.columns(3)
    c1.metric("Счёт с лимитом", rubles(capped_bill), f"лимит {rubles(cap)}")
    c2.metric("Расчёт без лимита", rubles(raw_bill))
    c3.metric("Покрытие сверх лимита", rubles(cap_delta), "за счёт страховщика" if cap_delta > 0 else "лимит не достигнут")
    st.caption("Это сценарий защиты от роста счёта, а не реально подключённый лимит или списание. В продукте страховщик заранее принимает на себя сумму сверх лимита, поэтому её нужно учитывать в цене и правилах риска.")

    with st.container(border=True):
        st.markdown("### Для клиента")
        st.write("Сравнение учитывает длительность и число поездок, округление часов и фиксированную плату. Выберите подходящий способ оплаты в блоке «Сменить тариф» выше.")
        st.metric("Месячный сценарий по рекомендации", rubles(recommended_month),
                  f"{rubles(annual_month)} по годовому тарифу")
        st.caption("Простая экстраполяция 4 дней истории на 30 дней, только для иллюстрации; сезонность и будущие поездки не учтены.")
        trips = data["trips"].loc[data["trips"].client_id.eq(cid)].copy()
        telemetry = data["telemetry"]
        detail = []
        for trip in trips.itertuples(index=False):
            sample = telemetry.loc[telemetry.trip_id.eq(trip.trip_id)].sort_values("timestamp")
            day_minutes, night_minutes = _trip_minutes(sample)
            quality = telemetry_quality(sample, trip.start_time, trip.end_time)
            minutes = day_minutes + night_minutes
            rate = BASE_RATE_PER_MINUTE_RUB * item.factor
            cost = rate * (day_minutes + night_minutes * NIGHT_FACTOR)
            duration_h = max(1, int(ceil((pd.Timestamp(trip.end_time) - pd.Timestamp(trip.start_time)).total_seconds() / 3600)))
            hourly_cost = duration_h * HOURLY_RATE_RUB * item.factor * (NIGHT_FACTOR if pd.Timestamp(trip.start_time).hour >= 23 or pd.Timestamp(trip.start_time).hour < 6 else 1)
            access_share_min = MONTHLY_ACCESS_RUB / max(1, len(trips))
            access_share_hour = HOURLY_ACCESS_RUB / max(1, len(trips))
            detail.append({"Поездка": trip.trip_id, "Дата": str(trip.start_time), "Маршрут": trip.route_name,
                           "Минуты движения": round(minutes, 1), "Минутная часть, ₽": round(cost, 2),
                           "Поминутно с доступностью, ₽": round(cost + access_share_min, 2),
                           "Почасово с доступностью, ₽": round(hourly_cost + access_share_hour, 2),
                           "Пакеты, %": round(quality["coverage_pct"], 1), "Пропуски >2 с": quality["long_gaps"],
                           "Качество расчёта": quality["quality"]})
        detail_frame = pd.DataFrame(detail)
        st.dataframe(detail_frame, hide_index=True, use_container_width=True)
        st.download_button("Скачать детализацию начислений CSV", detail_frame.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"usage_statement_{cid}.csv", mime="text/csv", key=f"usage_statement_{cid}")
        average_quality = detail_frame["Пакеты, %"].mean() if not detail_frame.empty else 0
        st.caption(f"Полнота телеметрии в показанных поездках: {average_quality:.1f}%. Минуты засчитываются только по полученным точкам; участки с разрывом более 2 секунд исключены. Недоставленные минуты не начисляются.")
        st.markdown("#### Не согласны с начислением?")
        trip_options = trips.trip_id.tolist()
        dispute_trip = st.selectbox("Поездка для проверки", trip_options, key=f"billing_dispute_trip_{cid}")
        reason = st.selectbox("Причина обращения", ["Не совпадает длительность", "Были пропуски телеметрии",
                            "Поездка не моя", "Другое"], key=f"billing_dispute_reason_{cid}")
        note = st.text_input("Комментарий (необязательно)", key=f"billing_dispute_note_{cid}", max_chars=300)
        dispute_id = f"{cid}:{dispute_trip}"
        existing_dispute = store.get("billing_dispute", dispute_id)
        if st.button("Передать начисление на проверку", key=f"billing_dispute_submit_{cid}"):
            if existing_dispute and existing_dispute["payload"].get("status") == "OPEN":
                st.warning("По этой поездке уже открыта проверка.")
            else:
                trip_info = trips.loc[trips.trip_id.eq(dispute_trip)].iloc[0]
                price_row = detail_frame.loc[detail_frame["Поездка"].eq(dispute_trip)].iloc[0]
                opened_at = datetime.now(timezone.utc)
                due_at = opened_at + pd.Timedelta(hours=48)
                payload = {"case_id": f"ПР-{cid}-{dispute_trip}", "client_id": cid, "trip_id": dispute_trip, "status": "OPEN", "reason": reason,
                           "note": note.strip(), "trip_start": str(trip_info.start_time),
                           "amount_minute_rub": float(price_row["Поминутно с доступностью, ₽"]),
                           "amount_hourly_rub": float(price_row["Почасово с доступностью, ₽"]),
                           "tariff": item.recommended_usage_plan,
                           "charged_amount_rub": float(price_row["Почасово с доступностью, ₽"] if item.recommended_usage_plan == "почасовой" else price_row["Поминутно с доступностью, ₽"]),
                           "telemetry_coverage_pct": float(price_row["Пакеты, %"]),
                           "opened_at": opened_at.isoformat(timespec="seconds"),
                           "due_at": due_at.isoformat(timespec="seconds")}
                store.save("billing_dispute", dispute_id, payload, "Начата проверка начисления", f"Клиент {cid}",
                           expected_version=existing_dispute["version"] if existing_dispute else 0)
                st.success(f"Обращение по {dispute_trip} зарегистрировано в демо-очереди. Счёт ожидает проверки.")
        if existing_dispute and existing_dispute["payload"].get("status") == "OPEN":
            case = existing_dispute["payload"]
            st.caption(f"{case.get('case_id', dispute_id)} · проверка открыта · ориентир ответа до {_moscow_time(case['due_at']):%d.%m.%Y %H:%M} МСК · причина: {case['reason']}")
        elif existing_dispute and existing_dispute["payload"].get("status") == "REVIEWED":
            decision = existing_dispute["payload"]
            st.success(f"Проверка завершена: {decision['decision']}. Подтверждённая сумма — {rubles(decision['accepted_amount_rub'])}; корректировка — {rubles(decision['adjustment_rub'])}.")
    with st.expander("Формула и условия тарифа"):
        st.write(f"Поминутно: {MONTHLY_ACCESS_RUB:.0f} ₽ за доступность + {BASE_RATE_PER_MINUTE_RUB:.2f} ₽ за подтверждённую минуту. Почасово: {HOURLY_ACCESS_RUB:.0f} ₽ за доступность + {HOURLY_RATE_RUB:.0f} ₽ за начатый час. Для ночного времени действует множитель {NIGHT_FACTOR:.2f}.")
        st.caption("Ставки демонстрационные. Списание оплаты не выполняется; годовой полис остаётся альтернативой.")
    with st.expander("Как устроен демонстрационный расчёт"):
        st.write(f"Поминутно: {MONTHLY_ACCESS_RUB:.0f} ₽ за доступность + {BASE_RATE_PER_MINUTE_RUB:.2f} ₽ за минуту × коэффициент риска. Почасово: {HOURLY_ACCESS_RUB:.0f} ₽ за доступность + {HOURLY_RATE_RUB:.0f} ₽ за начатый час. Для ночного времени действует ×{NIGHT_FACTOR:.2f}.")
        st.write("Скорость от 3 км/ч засчитывается как движение; короткие остановки на светофоре остаются внутри поездки. Интервалы телеметрии длиннее 2 секунд исключаются. Коэффициент риска 0,90–1,35 показывается в расчёте и влияет на будущую цену.")
        st.caption("Ставки и лимит — параметры демонстрационной модели; оформление и списание оплаты не выполняются.")


def render_insurer_usage_tab(data, scores):
    """Show portfolio economics and the billing-review work queue."""
    st.subheader("Тариф по использованию · аналитика страховщика")
    st.caption("Портфельный срез помогает оценивать сегмент и проверять гипотезу тарифа перед пилотом.")
    usage = calculate_usage(data["clients"], data["policies"], data["trips"], data["telemetry"], scores)
    portfolio = portfolio_opportunity(usage)
    cols = st.columns(4)
    cols[0].metric("Клиенты с меньшей оплатой в выборке", f"{portfolio['candidate_count']} из {portfolio['customers']}")
    cols[1].metric("Премия по модели за период", rubles(portfolio["usage_total"]))
    cols[2].metric("Годовая премия за те же дни", rubles(portfolio["annual_prorated"]))
    cols[3].metric("Разница портфеля", rubles(portfolio["difference"]))
    st.caption("Сравнение основано на короткой синтетической выборке и не является прогнозом прибыли; не учтены убытки и расходы на телематику, привлечение и обслуживание.")
    pilot = usage[["client_id", "name", "trips", "moving_minutes", "risk", "recommended_usage_plan",
                   "monthly_trip_frequency", "typical_trip_minutes", "total_rub", "hourly_total_rub",
                   "annual_prorated_rub", "difference_rub"]].copy()
    pilot["Сегмент"] = pilot.moving_minutes.map(lambda value: "Редкие поездки" if value < 35 else "Умеренное использование" if value < 70 else "Частые поездки")
    pilot = pilot.rename(columns={"client_id": "Клиент", "name": "Имя", "trips": "Поездки в выборке",
        "moving_minutes": "Минуты движения", "risk": "Индекс риска", "recommended_usage_plan": "Рекомендация",
        "monthly_trip_frequency": "Поездок в месяц по истории", "typical_trip_minutes": "Типичная поездка, мин",
        "total_rub": "Поминутно, ₽", "hourly_total_rub": "Почасово, ₽",
        "annual_prorated_rub": "Годовой тариф за период, ₽", "difference_rub": "Разница поминутно/годовой, ₽"})
    st.subheader("Пилотный портфель")
    st.dataframe(pilot, hide_index=True, use_container_width=True)
    st.caption("Метрики пилота: качество приёма данных, конверсия, убытки на минуту покрытия, удержание и стоимость обслуживания. Нужны месячный предел счёта и непрерывность защиты при сбое связи.")

    st.subheader("Сценарий убыточности тарифа")
    st.caption("Годовой сценарий на допущениях. Отметки ДТП в короткой синтетической выборке не считаются статистикой частоты: это демонстрационные истории.")
    st.caption(f"Расчёт по портфелю: {len(usage)} клиентов. Текущий выбор клиента в боковой панели на него не влияет.")
    claims_input, frequency_input, expense_input, target_input = st.columns(4)
    average_claim = claims_input.number_input("Средний убыток на ДТП, ₽", min_value=25000, max_value=2000000,
        value=250000, step=25000, key="insurer_average_claim")
    frequency = frequency_input.number_input("Частота убытков на 1 000 договоро-лет", min_value=0, max_value=200,
        value=20, step=5, key="insurer_claim_frequency")
    expense_pct = expense_input.slider("Расходы страховщика, % премии", 0, 60, 25, key="insurer_expense_pct")
    target_lr = target_input.slider("Целевая убыточность, %", 40, 85, 65, key="insurer_target_lr")
    crash_count = int(data["trips"].has_crash.astype(bool).sum()) if "has_crash" in data["trips"] else 0
    loss_scenario = portfolio_loss_ratio_scenario(usage, frequency, average_claim)
    annual_premium = loss_scenario["annual_premium_rub"]
    estimated_claims = loss_scenario["expected_claims_rub"]
    loss_ratio = loss_scenario["loss_ratio"]
    combined_ratio = loss_ratio + expense_pct / 100
    needed_premium = estimated_claims / (target_lr / 100) if target_lr else 0.0
    economics = st.columns(3)
    economics[0].metric("Премия по модели · годовой эквивалент", rubles(annual_premium))
    economics[1].metric("Демо-поездок с ДТП", crash_count, "не используются как частота")
    economics[2].metric("Ожидаемые убытки · годовой сценарий", rubles(estimated_claims), f"{frequency} на 1 000 договоро-лет")
    ratios = st.columns(2)
    ratios[0].metric("Сценарная убыточность", f"{loss_ratio:.1%}", "ожидаемые убытки / годовая премия")
    ratios[1].metric("Сценарный комбинированный коэффициент", f"{combined_ratio:.1%}", f"с расходами {expense_pct}%")
    scenario_rows = []
    for multiplier in (0.5, 0.75, 1.0, 1.25, 1.5):
        amount = estimated_claims * multiplier
        scenario_rows.append({"Средний убыток на ДТП": rubles(average_claim * multiplier),
            "Ожидаемые убытки за год, ₽": amount, "Убыточность": amount / annual_premium if annual_premium else 0.0,
            "Премия для целевой убыточности, ₽": amount / (target_lr / 100) if target_lr else 0.0})
    st.dataframe(pd.DataFrame(scenario_rows).style.format({"Ожидаемые убытки за год, ₽": "{:,.0f}", "Убыточность": "{:.1%}",
        "Премия для целевой убыточности, ₽": "{:,.0f}"}), hide_index=True, use_container_width=True)
    st.info(f"При этих допущениях премия для целевой убыточности {target_lr}% составила бы {rubles(needed_premium)} в год. Годовой эквивалент получен экстраполяцией короткой истории каждого клиента; он не учитывает сезонность и не является актуарным прогнозом.")

    store = WorkflowStore(st.session_state.get("workflow_store_path"))
    disputes = store.all("billing_dispute")
    now = datetime.now(timezone.utc)
    open_disputes = [(key, value) for key, value in disputes.items() if value["payload"].get("status") == "OPEN"]
    reviewed = [(key, value) for key, value in disputes.items() if value["payload"].get("status") == "REVIEWED"]
    overdue_count = sum(datetime.fromisoformat(value["payload"]["due_at"]) < now for _, value in open_disputes)
    adjusted = [value["payload"] for _, value in reviewed if value["payload"].get("adjustment_rub", 0) > 0]
    total_adjustment = sum(float(value.get("adjustment_rub", 0)) for _, value in reviewed)
    st.subheader("Проверки начислений")
    kpi = st.columns(4)
    kpi[0].metric("Открытые обращения", len(open_disputes))
    kpi[1].metric("Просрочено по SLA", overdue_count)
    kpi[2].metric("Доля корректировок", f"{len(adjusted) / len(reviewed):.0%}" if reviewed else "—",
                  f"из {len(reviewed)} решений" if reviewed else "решений пока нет")
    kpi[3].metric("Сумма корректировок", rubles(total_adjustment))
    if reviewed:
        reason_counts = pd.Series([value["payload"]["reason"] for _, value in reviewed]).value_counts()
        st.caption(f"Частая причина закрытых обращений: «{reason_counts.index[0]}» ({int(reason_counts.iloc[0])}). Это повод проверить тарифные правила или приём телеметрии.")
        history = pd.DataFrame([{"Обращение": value["payload"].get("case_id", key), "Клиент": value["payload"]["client_id"],
            "Поездка": value["payload"]["trip_id"], "Причина": value["payload"]["reason"],
            "Решение": value["payload"].get("decision", "—"), "Начислено, ₽": value["payload"].get("charged_amount_rub", 0),
            "Подтверждено, ₽": value["payload"].get("accepted_amount_rub", 0),
            "Корректировка, ₽": value["payload"].get("adjustment_rub", 0)} for key, value in reviewed])
        with st.expander("История решений"):
            st.dataframe(history, hide_index=True, use_container_width=True)
            st.download_button("Скачать историю решений CSV", history.to_csv(index=False).encode("utf-8-sig"),
                               file_name="billing_dispute_history.csv", mime="text/csv", key="billing_dispute_history_csv")
    st.markdown("#### Очередь проверки")
    if not open_disputes:
        st.caption("Открытых обращений нет.")
        return

    def priority(record):
        case = record["payload"]
        age = max(0, (now - datetime.fromisoformat(case["opened_at"])).total_seconds() / 3600)
        return (40 if case["telemetry_coverage_pct"] < 95 else 0) + (20 if case["reason"] == "Поездка не моя" else 0) + (40 if age >= 48 else 20 if age >= 24 else 0)

    open_disputes.sort(key=lambda pair: (-priority(pair[1]), pair[1]["payload"]["due_at"]))
    queue_rows = []
    for key, value in open_disputes:
        case = value["payload"]
        age = max(0, (now - datetime.fromisoformat(case["opened_at"])).total_seconds() / 3600)
        queue_rows.append({"Обращение": case.get("case_id", key), "Приоритет": priority(value),
            "Клиент": case["client_id"], "Поездка": case["trip_id"], "Причина": case["reason"],
            "Полнота пакетов, %": case["telemetry_coverage_pct"], "Ожидает, ч": round(age, 1),
            "Срок ответа, МСК": _moscow_time(case["due_at"]).strftime("%d.%m %H:%M"),
            "Поминутно, ₽": case["amount_minute_rub"], "Почасово, ₽": case["amount_hourly_rub"]})
    st.dataframe(pd.DataFrame(queue_rows), hide_index=True, use_container_width=True)
    records = dict(open_disputes)
    chosen = st.selectbox("Обращение для решения", list(records),
                          format_func=lambda key: f"{key} · {records[key]['payload']['reason']}", key="billing_dispute_close_pick")
    record = records[chosen]
    original_amount = float(record["payload"]["charged_amount_rub"])
    decision_type = st.radio("Решение проверки", ["Подтвердить начисление", "Скорректировать сумму"], horizontal=True, key="billing_dispute_decision")
    accepted_amount = original_amount
    if decision_type == "Скорректировать сумму":
        accepted_amount = st.number_input("Подтверждённая сумма, ₽", min_value=0.0, max_value=original_amount,
                                          value=original_amount, step=10.0, key="billing_dispute_accepted_amount")
    response_note = st.text_input("Пояснение решения", key="billing_dispute_response", max_chars=300)
    if st.button("Сохранить решение проверки", key="billing_dispute_close"):
        payload = {**record["payload"], "status": "REVIEWED", "decision": decision_type,
            "accepted_amount_rub": round(float(accepted_amount), 2), "response_note": response_note.strip(),
            "adjustment_rub": round(original_amount - float(accepted_amount), 2),
            "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        store.save("billing_dispute", chosen, payload, f"Решение по начислению: {decision_type}",
                   "Оператор страховщика", expected_version=record["version"])
        st.success(f"Проверка завершена. Корректировка: {rubles(payload['adjustment_rub'])}. Возврат автоматически не выполняется.")
        st.rerun()

