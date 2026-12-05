"""Local renewal planning: reasoned priorities, comparable quotes and drafts.

Priority is a work-queue index, not a learned churn probability. Open claims
switch the assistant to service recovery, suppressing commercial proposals.
"""

import pandas as pd

try:
    from .scoring import PRODUCTS, SERVICES, quote_transition, recommend_product, score_client
except ImportError:
    from scoring import PRODUCTS, SERVICES, quote_transition, recommend_product, score_client


def latest_client_policy(policies, client_id):
    rows = policies.loc[policies.client_id.eq(client_id)]
    sort = [column for column in ("start_date", "policy_id") if column in rows]
    return (rows.sort_values(sort, kind="stable") if sort else rows).iloc[-1] if not rows.empty else None


def build_renewal_queue(clients, policies, features, scores, claims, as_of):
    """Prioritize time-to-renewal and tariff pressure using explicit rules."""
    today = pd.Timestamp(as_of).normalize()
    rows = []
    for _, client in clients.iterrows():
        policy = latest_client_policy(policies, client.client_id)
        if policy is None:
            continue
        end = pd.to_datetime(policy.get("end_date"), errors="coerce")
        if pd.isna(end):
            continue
        days = int((end.normalize() - today).days)
        score = scores.loc[scores.client_id.eq(client.client_id)].iloc[0]
        feature = features.loc[features.client_id.eq(client.client_id)].iloc[0]
        open_cases = [case for case in claims if case["client_id"] == client.client_id and case["status"] != "CLOSED"]
        signals = []
        if open_cases:
            purpose, priority = "Поддержка после ДТП", 95
            signals.append("Есть незавершённое дело: сначала помощь и урегулирование")
        else:
            purpose = "Продление" if days <= 60 else "Наблюдение"
            priority = 85 if days < 0 else 60 if days <= 30 else 35 if days <= 60 else 5
            if days < 0: signals.append("Срок полиса уже истёк")
            elif days <= 60: signals.append(f"До окончания полиса {days} дн.")
            else: signals.append("Продление пока вне ближайших 60 дней")
            if score.loading_pct > 10:
                priority += 15
                signals.append(f"Демо-надбавка {score.loading_pct:.1f}%: важно заранее объяснить изменение цены")
            if feature.n_trips < 5:
                priority += 5
                signals.append("Короткая история: не обещать точность оценки")
        rows.append({"client_id": client.client_id, "name": client["name"], "product": client["product"],
                     "policy_id": policy.policy_id, "end_date": end.strftime("%Y-%m-%d"), "days_to_renewal": days,
                     "priority": min(100, priority), "purpose": purpose, "open_claims": len(open_cases),
                     "loading_pct": float(score.loading_pct), "signals": signals})
    columns = ["client_id", "name", "product", "policy_id", "end_date", "days_to_renewal", "priority", "purpose", "open_claims", "loading_pct", "signals"]
    return pd.DataFrame(rows, columns=columns).sort_values(["priority", "days_to_renewal", "client_id"],
                                                          ascending=[False, True, True], kind="stable").reset_index(drop=True)


def prepare_proposal(client, policy, feature, queue_row, channel="Сообщение в приложении"):
    """Create an editable factual draft; never send it or assume a conversion."""
    name = str(client["name"]).split()[-1]
    risk = score_client(feature)
    recommendation = recommend_product(feature, risk, client, policy)
    purpose = queue_row["purpose"]
    money = lambda value: f"{value:,.0f} ₽".replace(",", " ")
    service_mode = bool(queue_row["open_claims"] > 0)
    if service_mode:
        message = (f"{name}, здравствуйте. Мы зафиксировали ДТП по данным телематики. "
                   "Подскажите, нужна ли помощь на дороге? Специалист поможет уточнить обстоятельства и собрать материалы. "
                   "Вопросы изменения пакета обсудим после разбора случая, без спешки.")
        comparison, chosen, keep, delta = [], None, None, None
        rationale = "Незавершённое ДТП: коммерческий сценарий заблокирован, приоритет — сервисная помощь."
    else:
        keep = quote_transition(client, policy, risk, client["product"])
        target = recommendation["recommended_product"]
        paid = [item["id"] for item in recommendation["recommended_services"] if item["annual_price_rub"] > 0 and not item["included"]]
        chosen = quote_transition(client, policy, risk, target, paid)
        delta = round(chosen["premium_rub"] - keep["premium_rub"], 2)
        comparison = [
            {"Вариант": "Действующий полис", "Пакет": client["product"], "Премия, ₽": float(policy["premium_rub"]),
             "Франшиза, ₽": float(policy["deductible_rub"]), "Услуги": "По текущему полису"},
            {"Вариант": "Продлить текущий пакет", "Пакет": keep["product"], "Премия, ₽": keep["premium_rub"],
             "Франшиза, ₽": keep["deductible_rub"], "Услуги": "Без отдельных платных услуг"},
            {"Вариант": "Вариант по потребности", "Пакет": chosen["product"], "Премия, ₽": chosen["premium_rub"],
             "Франшиза, ₽": chosen["deductible_rub"], "Услуги": ", ".join(SERVICES[key]["name"] for key in chosen["services"]) or "В составе пакета"},
        ]
        message = (f"{name}, здравствуйте. Ваш полис {policy['policy_id']} действует до {queue_row['end_date']}. "
                   f"При продлении текущего пакета предварительная стоимость по демо-расчёту — {money(keep['premium_rub'])}. ")
        if risk["loading_pct"] > 0:
            message += (f"Расчёт учитывает надбавку {risk['loading_pct']:.1f}% по доступной телеметрии. "
                        "Предлагаем бесплатно разобрать стиль вождения и проверить исходные данные. ")
        if target != client["product"] or paid:
            offer = target if target != client["product"] else ", ".join(SERVICES[key]["name"] for key in paid)
            message += (f"По желанию можно сравнить вариант «{offer}» за {money(chosen['premium_rub'])}: "
                        f"разница с продлением текущего пакета {money(delta)}. ")
        else:
            message += "Потребности в более дорогом пакете пока не видим. "
        message += "Это предварительный вариант для обсуждения; условия и стоимость согласуем перед оформлением."
        rationale = recommendation["reason"]
    if channel == "Сценарий звонка":
        message = ("Начало разговора\n" + message + "\n\nУточнить\nЕсть ли вопросы по полису и нужна ли помощь?"
                   "\n\nЗафиксировать\nПредпочтительный следующий шаг и удобное время контакта. Не обещать согласованную выплату или цену.")
    return {"client_id": client["client_id"], "policy_id": policy["policy_id"], "purpose": purpose,
            "channel": channel, "message": message, "rationale": rationale, "comparison": comparison,
            "chosen_quote": chosen, "keep_quote": keep, "increment_vs_renewal_rub": delta,
            "commercial_blocked": service_mode, "signals": list(queue_row["signals"]),
            "confidence": recommendation["confidence"], "status": "PLANNED"}
