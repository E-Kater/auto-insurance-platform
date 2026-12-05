"""Deterministic FNOL photo demo: named profiles, cosine overlap and estimates.

This module does not recognize pixels or query a claims database. Pillow only
validates image files. Filename profiles and the local cases.json provide the
damage descriptions; case amounts are explicitly synthetic demo data.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DIR = ROOT / "data/img/accident_damage"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
PARTS = ("капот", "передний бампер", "левая фара", "решётка радиатора")
DAMAGE_TYPES = ("лобовое столкновение", "локальное повреждение")
SIMILAR_COLUMNS = ["file", "damage_type", "parts", "payout_rub", "year", "confidence"]
PART_COSTS = {"капот": 55000, "передний бампер": 45000, "левая фара": 35000, "решётка радиатора": 18000}
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000


def _path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _validate_image(path):
    """Validate file contents and bounded dimensions, not just its extension."""
    try:
        if path.stat().st_size > MAX_IMAGE_BYTES:
            raise ValueError("Фото превышает допустимый размер 10 МБ")
        with Image.open(path) as photo:
            if photo.format not in ("JPEG", "PNG", "WEBP"):
                raise ValueError("Поддерживаются изображения JPEG, PNG и WebP")
            if photo.width * photo.height > MAX_IMAGE_PIXELS:
                raise ValueError("Фото превышает допустимое разрешение 20 млн пикселей")
            photo.verify()
        # Some formats verify only their headers. Decode once to reject a
        # truncated pixel stream before it reaches the preview or estimator.
        with Image.open(path) as photo:
            photo.load()
    except (OSError, UnidentifiedImageError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError(f"Не удалось прочитать фото {path.name}: файл отсутствует или повреждён") from error


def _case_metadata(directory):
    path = directory / "cases.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        cases = data["cases"]
        if not isinstance(cases, dict):
            raise ValueError("cases должен быть объектом")
        for name, case in cases.items():
            if not isinstance(case, dict) or set(("parts", "damage_type", "severity", "payout_rub", "year")) - case.keys():
                raise ValueError(f"Неполное описание случая {name}")
            if (not isinstance(case["parts"], list) or not case["parts"]
                    or any(part not in PARTS for part in case["parts"])):
                raise ValueError(f"Неизвестные детали в случае {name}")
            if case["damage_type"] not in DAMAGE_TYPES or case["severity"] not in ("лёгкое", "среднее", "тяжёлое"):
                raise ValueError(f"Неверный тип повреждения в случае {name}")
            amount = case["payout_rub"]
            if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not np.isfinite(amount) or amount < 0:
                raise ValueError(f"Неверная сумма в случае {name}")
            if isinstance(case["year"], bool) or not isinstance(case["year"], int) or not 1900 <= case["year"] <= 2100:
                raise ValueError(f"Неверный год в случае {name}")
        return cases
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Неверный файл описаний {path.name}: {error}") from error


def _filename_profile(name):
    """Unknown uploads use an explicitly uncertain, fixed frontal-crash profile."""
    name = name.casefold()
    if any(token in name for token in ("scratch", "царап", "light")):
        return ["передний бампер"], "локальное повреждение", "лёгкое", .45, "профиль по имени файла"
    if any(token in name for token in ("kapot", "капот", "hood")):
        return ["капот"], "локальное повреждение", "среднее", .55, "профиль по имени файла"
    if "client_007" in name:
        return list(PARTS), "лобовое столкновение", "тяжёлое", .75, "демо-профиль фото Орлова C007"
    if any(token in name for token in ("front", "лобов")):
        return list(PARTS), "лобовое столкновение", "тяжёлое", .60, "профиль по имени файла"
    return list(PARTS), "лобовое столкновение", "тяжёлое", .35, "общий профиль; имя файла не распознано"


def analyze_photo(image_path: str) -> dict:
    """Return a filename-driven damage profile, with no claim of pixel inference.

    A known local reference uses its editable annotation. Unknown uploads get
    the generic frontal profile at low confidence. Hashes only detect exact
    byte reuse; they cannot establish fraud, ownership or collision identity.
    """
    path = _path(image_path)
    _validate_image(path)
    cases = _case_metadata(REFERENCE_DIR)
    case = cases.get(path.name)
    if case:
        parts, kind, severity = list(case["parts"]), case["damage_type"], case["severity"]
        confidence, source = .70, "заранее заданное описание из локальной базы"
    else:
        parts, kind, severity, confidence, source = _filename_profile(path.stem)
    summary = f"Обнаружены повреждения: {', '.join(parts)}. Характер — {kind}."
    return {"detected_parts": parts, "severity": severity, "confidence": confidence, "summary": summary,
            "damage_type": kind, "profile_source": source,
            "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _profile_vector(parts, kind):
    # Binary part indicators plus a one-hot damage type. Squared type weight 2
    # gives collision character the importance of two matched body parts.
    return np.array([float(part in parts) for part in PARTS]
                    + [np.sqrt(2) * float(kind == damage) for damage in DAMAGE_TYPES])


def find_similar(image_path: str, base_dir: str = "data/img/accident_damage") -> pd.DataFrame:
    """Rank every readable local image by explicit cosine similarity of profiles.

    Invalid images are skipped and reported in attrs['skipped_files']. Unknown
    reference filenames use a stated synthetic fallback: sum(part_costs)*1.25,
    demo year 2026. Image content itself never invents historical claim amounts.
    """
    analysis = analyze_photo(image_path)
    directory = _path(base_dir)
    if not directory.is_dir():
        raise ValueError(f"Папка похожих повреждений не найдена: {directory.name}")
    cases = _case_metadata(directory)
    query = _profile_vector(analysis["detected_parts"], analysis["damage_type"])
    records, hashes, skipped, fallback = [], {}, [], []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.casefold() not in IMAGE_SUFFIXES:
            continue
        try:
            _validate_image(path)
        except ValueError:
            skipped.append(path.name)
            continue
        case = cases.get(path.name)
        if case is None:
            parts, kind, severity, _, _ = _filename_profile(path.stem)
            case = {"parts": parts, "damage_type": kind, "severity": severity,
                    "payout_rub": sum(PART_COSTS[part] for part in parts) * 1.25, "year": 2026}
            fallback.append(path.name)
        candidate = _profile_vector(case["parts"], case["damage_type"])
        confidence = float(np.clip(np.dot(query, candidate) / (np.linalg.norm(query) * np.linalg.norm(candidate)), 0, 1))
        records.append({"file": path.name, "damage_type": case["damage_type"], "parts": list(case["parts"]),
                        "payout_rub": float(case["payout_rub"]), "year": case["year"], "confidence": confidence})
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = pd.DataFrame(records, columns=SIMILAR_COLUMNS).sort_values(
        ["confidence", "file"], ascending=[False, True], kind="stable").reset_index(drop=True)
    result.attrs = {"image_hashes": hashes, "skipped_files": skipped, "synthetic_fallback_files": fallback,
                    "similarity_formula": "cosine([4 индикатора частей, sqrt(2) × тип повреждения])"}
    return result


def estimate_payout(similar_df: pd.DataFrame) -> dict:
    """Weight synthetic amounts by similarity; report unweighted median/range.

    Only cases with positive similarity participate. No usable cases returns
    zeros and based_on_cases=0; the UI presents that result as unavailable.
    Policy deductibles and coverage limits are not applied by this estimator.
    """
    empty = {"payout_rub": 0.0, "min_rub": 0.0, "max_rub": 0.0, "median_rub": 0.0, "based_on_cases": 0}
    if similar_df.empty:
        return empty
    if not {"payout_rub", "confidence"}.issubset(similar_df.columns):
        raise ValueError("Для расчёта нужны payout_rub и confidence")
    try:
        amounts = pd.to_numeric(similar_df["payout_rub"], errors="raise").to_numpy(dtype=float)
        weights = pd.to_numeric(similar_df["confidence"], errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Суммы и коэффициенты сходства должны быть числами") from error
    if (not np.isfinite(amounts).all() or not np.isfinite(weights).all()
            or (amounts < 0).any() or (weights < 0).any() or (weights > 1).any()):
        raise ValueError("Нужны неотрицательные суммы и сходство от 0 до 1 без пропусков")
    positive = weights > 0
    if not positive.any():
        return empty
    amounts, weights = amounts[positive], weights[positive]
    return {"payout_rub": float(np.average(amounts, weights=weights)), "min_rub": float(amounts.min()),
            "max_rub": float(amounts.max()), "median_rub": float(np.median(amounts)), "based_on_cases": len(amounts)}


def assess_risks(analysis: dict, similar_df: pd.DataFrame) -> list[dict]:
    """Explain observable demo limitations; never infer fraud from mere damage."""
    risks = []
    if analysis.get("severity") == "тяжёлое" or len(analysis.get("detected_parts", [])) >= 3:
        risks.append({"level": "high", "text": "Возможны скрытые повреждения за наружными деталями — требуется осмотр."})
    if analysis.get("confidence", 0) < .6:
        risks.append({"level": "medium", "text": "Низкая уверенность профиля: описание задано по имени файла, повреждения нужно подтвердить."})
    estimate = estimate_payout(similar_df)
    if not estimate["based_on_cases"]:
        risks.append({"level": "high", "text": "Нет похожих случаев с положительным сходством — сумму определить нельзя."})
        return risks
    if estimate["based_on_cases"] < 5:
        risks.append({"level": "medium", "text": f"Малая база: расчёт опирается на {estimate['based_on_cases']} случая; требуется проверка оценки."})
    used = similar_df.loc[similar_df.confidence.gt(0)]
    mean = float(used.payout_rub.mean())
    if mean > 0 and estimate["payout_rub"] > 1.10 * mean:
        risks.append({"level": "medium", "text": "Предварительная сумма более чем на 10% выше среднего по похожим случаям — проверить состав ремонта."})
    hashes = similar_df.attrs.get("image_hashes", {})
    if analysis.get("image_sha256") and analysis["image_sha256"] in hashes.values():
        risks.append({"level": "medium", "text": "Фото в точности совпадает с изображением из базы: проверить повторное использование. Это не доказательство мошенничества."})
    if similar_df.attrs.get("synthetic_fallback_files"):
        risks.append({"level": "medium", "text": "Для части фотографий нет описаний случаев: использована синтетическая модель стоимости деталей."})
    complete = used.parts.map(lambda parts: set(parts) == set(analysis.get("detected_parts", [])))
    complete &= used.damage_type.eq(analysis.get("damage_type"))
    if complete.any():
        risks.append({"level": "low", "text": "Все указанные части и тип столкновения совпадают с одним описанием в базе. Это сходство профилей, а не подтверждение суммы."})
    if similar_df.attrs.get("skipped_files"):
        risks.append({"level": "medium", "text": "Часть файлов базы повреждена или не читается и исключена из сравнения."})
    return risks
