"""Compact sidebar profile built only from the selected client and policy."""

from html import escape

import pandas as pd
import streamlit as st


CARD_STYLE = """
<style>
.insurance-client-card {border:1px solid rgba(100,116,139,.22);border-radius:18px;
 background:var(--background-color,#fff);color:var(--text-color,#17243c);
 padding:18px 16px;box-shadow:0 6px 20px rgba(15,23,42,.045);font-size:14px;line-height:1.45}
.insurance-client-card * {box-sizing:border-box}
.insurance-client-card .profile-head {display:flex;align-items:center;gap:11px;margin-bottom:12px}
.insurance-client-card .profile-avatar {width:42px;height:42px;flex-shrink:0;border-radius:13px;
 display:grid;place-items:center;background:#17365d;color:#fff;font-size:16px;font-weight:700;letter-spacing:.04em}
.insurance-client-card .profile-name {font-size:18px;font-weight:700;line-height:1.25;overflow-wrap:anywhere}
.insurance-client-card .profile-meta {font-size:12px;opacity:.65;margin-top:4px}
.insurance-client-card .profile-product {display:inline-block;background:rgba(37,99,235,.10);color:#2563eb;
 border:1px solid rgba(37,99,235,.16);border-radius:6px;padding:3px 8px;font-size:12px;font-weight:650;margin-bottom:15px}
.insurance-client-card .profile-car {display:flex;align-items:center;gap:11px;padding:12px;
 background:var(--secondary-background-color,#f3f6fb);border:1px solid rgba(100,116,139,.10);border-radius:12px}
.insurance-client-card .profile-car svg {width:44px;height:34px;flex-shrink:0;color:#3b75b5}
.insurance-client-card .profile-vehicle {font-size:16px;font-weight:650;line-height:1.3;overflow-wrap:anywhere}
.insurance-client-card .profile-label {font-size:12px;opacity:.65;margin-bottom:3px}
.insurance-client-card .profile-value {font-size:15px;font-weight:650;font-variant-numeric:tabular-nums}
.insurance-client-card .profile-grid {display:grid;grid-template-columns:1fr 1fr;gap:15px 12px;margin:15px 0}
.insurance-client-card .profile-policy {border-top:1px solid rgba(100,116,139,.18);padding-top:13px;margin-top:4px}
.insurance-client-card .profile-policy-head {display:flex;justify-content:space-between;align-items:center;gap:6px}
.insurance-client-card .profile-policy-number {font-size:14px;font-weight:650}
.insurance-client-card .profile-telemetry {font-size:11px;border-radius:5px;padding:3px 6px;
 background:rgba(22,163,74,.10);color:#16803c;white-space:nowrap}
.insurance-client-card .profile-telemetry.off {background:rgba(148,163,184,.15);color:inherit;opacity:.7}
.insurance-client-card .profile-period {font-size:12px;opacity:.65;margin-top:5px}
.insurance-client-card .profile-grid:last-child {margin-bottom:0}
@media(prefers-color-scheme:dark) {
 .insurance-client-card .profile-product {color:#8fb6ff}
 .insurance-client-card .profile-telemetry {color:#79dba0}
}
</style>
"""

CAR_ICON = """<svg viewBox="0 0 64 44" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
<path d="M11 23 17 10h29l8 13M7 24l5-3h40l5 3v11H7V24Z" stroke="currentColor" stroke-width="2.5" stroke-linejoin="round"/>
<path d="m21 13-4 9h30l-5-9H21Z" fill="currentColor" opacity=".15"/>
<path d="M12 28h8m24 0h8M25 33h14" stroke="currentColor" stroke-width="3" stroke-linecap="round"/>
<rect x="11" y="35" width="8" height="5" rx="2" fill="currentColor"/>
<rect x="45" y="35" width="8" height="5" rx="2" fill="currentColor"/>
</svg>"""


def _text(value):
    return escape(str(value)) if pd.notna(value) else "—"


def _integer(value):
    try:
        return str(int(value)) if pd.notna(value) else "—"
    except (ValueError, TypeError):
        return "—"


def _years(value):
    number = _integer(value)
    if number == "—":
        return number
    count = abs(int(number))
    word = "лет" if 11 <= count % 100 <= 14 else "год" if count % 10 == 1 else "года" if 2 <= count % 10 <= 4 else "лет"
    return f"{number} {word}"


def _money(value):
    try:
        return f"{float(value):,.0f} ₽".replace(",", " ") if pd.notna(value) else "—"
    except (ValueError, TypeError):
        return "—"


def _date(value):
    parsed = pd.to_datetime(value, errors="coerce")
    return parsed.strftime("%d.%m.%Y") if pd.notna(parsed) else "—"


def render_client_card(client, policy=None):
    """Render vehicle, driver and selected-trip policy, escaping CSV text."""
    name = str(client.get("name", "Клиент"))
    initials = "".join(part[0] for part in name.split()[:2]).upper()
    product = str(client.get("product", "—"))
    label = {"base": "BASE · Базовый", "premier": "PREMIER · Премиум", "premier_plus": "PREMIER PLUS"}.get(product, product)
    policy_html = ""
    if policy is not None:
        telemetry = str(policy.get("telematics_enabled", "false")).casefold() == "true"
        status = "Телематика включена" if telemetry else "Телематика выключена"
        policy_html = (
            '<div class="profile-policy"><div class="profile-policy-head">'
            f'<span class="profile-policy-number">Полис {_text(policy.get("policy_id"))}</span>'
            f'<span class="profile-telemetry{"" if telemetry else " off"}">{status}</span></div>'
            f'<div class="profile-period">{_date(policy.get("start_date"))} — {_date(policy.get("end_date"))}</div>'
            '<div class="profile-grid"><div><div class="profile-label">Годовая премия</div>'
            f'<div class="profile-value">{_money(policy.get("premium_rub"))}</div></div>'
            '<div><div class="profile-label">Франшиза</div>'
            f'<div class="profile-value">{_money(policy.get("deductible_rub"))}</div></div></div></div>'
        )
    html = (
        '<section class="insurance-client-card" aria-label="Карточка клиента">'
        '<div class="profile-head">'
        f'<div class="profile-avatar" aria-hidden="true">{escape(initials)}</div><div>'
        f'<div class="profile-name">{escape(name)}</div>'
        f'<div class="profile-meta">{_text(client.get("client_id"))} · {_text(client.get("city"))}</div></div></div>'
        f'<div class="profile-product">{escape(label)}</div>'
        f'<div class="profile-car">{CAR_ICON}<div>'
        f'<div class="profile-vehicle">{_text(client.get("vehicle", "Автомобиль не указан"))}</div>'
        f'<div class="profile-meta">{_integer(client.get("year"))} · год выпуска</div></div></div>'
        '<div class="profile-grid"><div><div class="profile-label">Возраст</div>'
        f'<div class="profile-value">{_years(client.get("age"))}</div></div>'
        '<div><div class="profile-label">Стаж вождения</div>'
        f'<div class="profile-value">{_years(client.get("driving_experience_years"))}</div></div></div>'
        f'{policy_html}</section>'
    )
    st.markdown(CARD_STYLE, unsafe_allow_html=True)
    st.markdown(html, unsafe_allow_html=True)
    if policy is None:
        st.warning("Полис выбранной поездки не найден.")
