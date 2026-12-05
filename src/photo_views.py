"""Photo analysis embedded in existing FNOL cards; no new tab or CSV mutation."""

from pathlib import Path
import tempfile
import sqlite3
from datetime import datetime

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from photo_analysis import (IMAGE_SUFFIXES, MAX_IMAGE_BYTES, analyze_photo, assess_risks,
                            estimate_payout, find_similar)
from claims_agent import link_photo_evidence
from workflow_store import WorkflowStore


ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "data/img/accident"
BASE_DIR = ROOT / "data/img/accident_damage"


def demo_photo():
    """Use the first supported image in the canonical folder, sorted by name."""
    if not DEMO_DIR.is_dir():
        return None
    images = sorted(path for path in DEMO_DIR.iterdir() if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES)
    return images[0] if images else None


def _reference_image(filename, caption=None):
    """Display an original reference photo; a missing file cannot break FNOL."""
    try:
        with Image.open(BASE_DIR / filename) as photo:
            st.image(ImageOps.exif_transpose(photo).copy(), caption=caption, use_container_width=True)
    except (OSError, ValueError):
        st.warning(f"Не удалось открыть фото {filename}.")
        return False
    return True


@st.dialog("Фото похожего повреждения", width="large")
def _open_reference(case):
    """Open the original at a larger size without leaving the FNOL card."""
    _reference_image(case["file"], caption=case["file"])
    st.write(f"**Тип:** {case['damage_type']}")
    st.write(f"**Детали:** {', '.join(case['parts'])}")
    amount = f"{case['payout_rub']:,.0f}".replace(",", " ")
    st.caption(f"Демо-выплата: {amount} ₽ · {case['year']} год · сходство {case['confidence']:.1%}")


def _reference_gallery(similar):
    """Show the same three cases and order as the similarity table."""
    with st.expander("Фотографии похожих повреждений", expanded=True):
        columns = st.columns(3, gap="medium")
        for column, case in zip(columns, similar.head(3).to_dict("records")):
            with column, st.container(border=True):
                available = _reference_image(case["file"], caption=case["file"])
                amount = f"{case['payout_rub']:,.0f}".replace(",", " ")
                st.markdown(f"**{amount} ₽** · {case['confidence']:.1%}")
                if available and st.button("Открыть крупно", key=f"fnol_reference_{case['file']}", use_container_width=True):
                    _open_reference(case)


def _show_photo(path, caption, trip=None, source="upload"):
    analysis = analyze_photo(str(path))
    preview, details = st.columns([1.1, 1], gap="large")
    with preview:
        with Image.open(path) as photo:
            st.image(ImageOps.exif_transpose(photo).copy(), caption=caption, use_container_width=True)
    with details:
        st.markdown("**Детали по демо-профилю**")
        st.write(", ".join(analysis["detected_parts"]))
        st.write(f"**Тяжесть:** {analysis['severity']}")
        st.progress(analysis["confidence"])
        st.caption(f"Уверенность профиля: {analysis['confidence']:.0%}")
        st.write(analysis["summary"])
        st.caption(f"Источник: {analysis['profile_source']}. Это имитация анализа, а не распознавание изображения.")
    st.subheader("Похожие случаи из базы")
    try:
        similar = find_similar(str(path), str(BASE_DIR))
    except ValueError as error:
        st.warning(str(error))
        similar = pd.DataFrame(columns=["file", "damage_type", "parts", "payout_rub", "year", "confidence"])
    if similar.empty:
        st.warning("В базе нет доступных похожих фотографий.")
    else:
        display = similar.head(3).copy()
        display["parts"] = display.parts.map(lambda parts: ", ".join(parts))
        style = display.style.map(
            lambda value: "background-color: " + ("#dcfce7" if value >= .85 else "#fef3c7" if value >= .5 else "#fee2e2")
                          + "; color: #17212f", subset=["confidence"],
        ).format({"confidence": "{:.1%}", "payout_rub": "{:,.0f}", "year": "{:.0f}"})
        st.dataframe(style, hide_index=True, use_container_width=True, column_config={
            "file": "Фото случая", "damage_type": "Тип повреждения", "parts": "Детали", "payout_rub": "Выплата, ₽",
            "year": "Год", "confidence": "Сходство",
        })
        st.caption("Сходство описаний: косинус по деталям и типу столкновения. Суммы и годы в базе — демонстрационные.")
        _reference_gallery(similar)
    estimate = estimate_payout(similar)
    st.subheader("Предварительная выплата")
    money = lambda value: f"{value:,.0f}".replace(",", " ")
    st.metric("Оценка по похожим случаям", f"{money(estimate['payout_rub'])} ₽" if estimate["based_on_cases"] else "—")
    if estimate["based_on_cases"]:
        st.caption(f"Диапазон: {money(estimate['min_rub'])}–{money(estimate['max_rub'])} руб., "
                   f"медиана: {money(estimate['median_rub'])} руб., на основе {estimate['based_on_cases']} случаев")
        st.caption("Средневзвешенная демо-оценка, без применения франшизы и лимитов полиса. Решение о выплате не принято.")
    st.subheader("Риски и рекомендации")
    risks = assess_risks(analysis, similar)
    if trip is not None:
        evidence = link_photo_evidence(path.name, trip["trip_id"], trip["client_id"], source, analysis, estimate, risks)
        try:
            WorkflowStore(st.session_state.get("workflow_store_path")).save(
                "photo", trip["trip_id"], evidence, "Фото добавлено в досье", "Фотоаналитик · демо")
            st.caption(f"Сводка анализа связана с FNOL-{trip['trip_id']}; рабочее досье доступно в портфеле, в центре действий.")
        except (OSError, sqlite3.Error) as error:
            st.warning(f"Анализ выполнен, но сохранить его в рабочее досье не удалось: {error}")
    for risk in risks:
        render, icon = {"high": (st.error, "🔴"), "medium": (st.warning, "🟠"), "low": (st.success, "🟢")}[risk["level"]]
        render(risk["text"], icon=icon)
    if any(risk["level"] == "high" for risk in risks):
        action = "Направить на осмотр и проверить состав повреждений перед окончательным расчётом."
    elif any(risk["level"] == "medium" for risk in risks):
        action = "Проверить фото, документы и похожие случаи перед согласованием суммы."
    else:
        action = "Рассмотреть упрощённую схему урегулирования после проверки документов."
    st.info(f"Рекомендация ИИ: {action}")


def render_photo_analysis(trip):
    """Keep uploaded and demo controls specific to the selected crash trip.

    Uploads override the demo checkbox, live in a private temporary directory
    for this calculation, and are deleted even on an error. Reference photos
    and all CSVs remain unchanged. Switching trips never reuses another upload.
    """
    if not trip["has_crash"]:
        return
    trip_id = trip["trip_id"]
    with st.container(border=True):
        st.subheader("Анализ фото ДТП от клиента")
        uploaded = st.file_uploader("Загрузить фото", type=["jpg", "jpeg", "png"], key=f"fnol_photo_upload_{trip_id}",
                                    help="JPEG или PNG, не более 10 МБ и 20 млн пикселей. Фото используется только в текущем сеансе.")
        control, refresh = st.columns([2, 1], vertical_alignment="bottom")
        use_demo = control.checkbox("Использовать демо-фото", key=f"fnol_demo_photo_{trip_id}", disabled=uploaded is not None)
        refresh_demo = refresh.button("Перечитать файл", key=f"fnol_demo_refresh_{trip_id}", disabled=uploaded is not None or not use_demo,
                                      help="Повторно прочитать изображение из data/img/accident/ после замены файла.")
        if refresh_demo:
            st.rerun()
        st.caption("Демо-файл: data/img/accident/ · обновление после замены — кнопкой «Перечитать файл». Описание повреждений задаётся профилем, фото не распознаётся моделью.")
        if uploaded is None and not use_demo:
            try:
                saved = WorkflowStore(st.session_state.get("workflow_store_path")).get("photo", trip_id)
            except (OSError, sqlite3.Error):
                saved = None
            if saved:
                st.info("В рабочем досье уже сохранена сводка фото. Для превью загрузите изображение повторно или включите демо-фото.")
                st.caption(f"Сохранённый файл: {saved['payload']['filename']}. Досье доступно в портфеле, в центре действий.")
            else:
                st.info("Клиент ещё не загрузил фото. FNOL создан автоматически")
            return
        try:
            if uploaded is not None:
                content = uploaded.getvalue()
                if len(content) > MAX_IMAGE_BYTES:
                    st.warning("Фото превышает допустимый размер 10 МБ.")
                    return
                name = Path(uploaded.name.replace("\\", "/")).name
                with tempfile.TemporaryDirectory(prefix="insurance_fnol_photo_") as directory:
                    path = Path(directory) / (name or "uploaded.jpg")
                    path.write_bytes(content)
                    _show_photo(path, f"Фото клиента: {name}", trip=trip)
            else:
                path = demo_photo()
                if path is None:
                    st.warning("Демо-фото не найдено в data/img/accident/. Загрузите фото клиента.")
                    return
                modified_at = datetime.fromtimestamp(path.stat().st_mtime).astimezone().strftime("%d.%m.%Y %H:%M:%S")
                st.caption(f"Загружен файл {path.name} · изменён {modified_at}")
                _show_photo(path, f"Демонстрационный пример: {path.name}", trip=trip, source="demo")
        except (OSError, ValueError) as error:
            st.warning(f"Не удалось выполнить анализ фото: {error}")
