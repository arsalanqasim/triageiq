"""Data validation helpers for TriageIQ training and inference frames."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd

SUPPORTED_TARGETS = frozenset({"category", "priority", "intent"})
MIN_CLASS_SUPPORT_ERROR = 2
MIN_CLASS_SUPPORT_WARN = 20
IMBALANCE_WARN_RATIO = 5.0
DUPLICATE_WARN_RATE = 0.05
MAX_TITLE_LENGTH_WARN = 1000
MAX_BODY_LENGTH_WARN = 10_000


def _normalize_text(value: str) -> str:
    return " ".join(value.casefold().split())


def _parse_category_labels(value: Any) -> tuple[list[str] | None, str | None]:
    """Validate a single multi-label entry. Returns (labels, error_kind)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None, "empty"
    if isinstance(value, (list, tuple, set)):
        if len(value) == 0:
            return None, "empty"
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str):
                return None, "invalid_type"
            stripped = item.strip()
            if not stripped:
                return None, "empty"
            cleaned.append(stripped)
        return cleaned, None
    return None, "invalid_type"


def validate_training_frame(df: pd.DataFrame, target: str) -> dict[str, Any]:
    """Validate a training DataFrame for ``category``, ``priority``, or ``intent``."""
    warnings: list[str] = []
    errors: list[str] = []
    stats: dict[str, Any] = {"target": target, "row_count": int(len(df))}

    if target not in SUPPORTED_TARGETS:
        errors.append(
            f"Unsupported target '{target}'. Expected one of: {', '.join(sorted(SUPPORTED_TARGETS))}."
        )
        return {"passed": False, "warnings": warnings, "errors": errors, "stats": stats}

    label_col = "labels" if target == "category" else "label"
    required = {"text", label_col}
    missing = sorted(required.difference(df.columns))
    if missing:
        errors.append(f"Missing required column(s): {', '.join(missing)}.")
        return {"passed": False, "warnings": warnings, "errors": errors, "stats": stats}

    row_count = len(df)
    if row_count == 0:
        errors.append("Training frame is empty.")
        stats["empty"] = True
        return {"passed": False, "warnings": warnings, "errors": errors, "stats": stats}

    blank_text_count = 0
    invalid_text_type_count = 0
    normalized_texts: list[str] = []
    for value in df["text"].tolist():
        if value is None or (isinstance(value, float) and pd.isna(value)):
            blank_text_count += 1
        elif not isinstance(value, str):
            invalid_text_type_count += 1
        elif value.strip() == "":
            blank_text_count += 1
        else:
            normalized_texts.append(_normalize_text(value))

    blank_text_rate = blank_text_count / row_count
    if invalid_text_type_count > 0:
        errors.append(
            f"Found {invalid_text_type_count} row(s) with non-string values in 'text'."
        )
    if blank_text_count > 0:
        errors.append(
            f"Found {blank_text_count} null/blank text row(s) ({blank_text_rate:.1%})."
        )

    unique_texts = len(set(normalized_texts))
    duplicate_count = len(normalized_texts) - unique_texts
    duplicate_rate = duplicate_count / row_count
    if duplicate_rate >= DUPLICATE_WARN_RATE:
        warnings.append(
            f"High exact normalized duplicate rate: {duplicate_rate:.1%} ({duplicate_count} rows)."
        )

    empty_label_count = 0
    invalid_label_type_count = 0
    class_counts: Counter[str] = Counter()

    if target == "category":
        for value in df[label_col].tolist():
            parsed, err = _parse_category_labels(value)
            if err == "empty":
                empty_label_count += 1
            elif err == "invalid_type":
                invalid_label_type_count += 1
            elif parsed is not None:
                for label in set(parsed):
                    class_counts[label] += 1
    else:
        for value in df[label_col].tolist():
            if value is None or (isinstance(value, float) and pd.isna(value)):
                empty_label_count += 1
            elif not isinstance(value, str):
                invalid_label_type_count += 1
            elif value.strip() == "":
                empty_label_count += 1
            else:
                class_counts[value.strip()] += 1

    empty_label_rate = empty_label_count / row_count
    if invalid_label_type_count > 0:
        errors.append(
            f"Found {invalid_label_type_count} row(s) with invalid type in '{label_col}'."
        )
    if empty_label_count > 0:
        errors.append(
            f"Found {empty_label_count} empty/null label row(s) ({empty_label_rate:.1%})."
        )

    num_classes = len(class_counts)
    min_support = min(class_counts.values()) if class_counts else 0
    max_support = max(class_counts.values()) if class_counts else 0
    imbalance_ratio = (max_support / min_support) if min_support > 0 else float("inf")

    if num_classes == 0:
        errors.append(f"Empty label vocabulary for target '{target}'.")
    elif min_support < MIN_CLASS_SUPPORT_ERROR:
        rare = sorted(k for k, v in class_counts.items() if v < MIN_CLASS_SUPPORT_ERROR)
        errors.append(
            f"Class(es) below minimum support ({MIN_CLASS_SUPPORT_ERROR}): {', '.join(rare)}."
        )
    elif min_support < MIN_CLASS_SUPPORT_WARN:
        low = sorted(k for k, v in class_counts.items() if v < MIN_CLASS_SUPPORT_WARN)
        warnings.append(
            f"Class(es) below recommended support ({MIN_CLASS_SUPPORT_WARN}): {', '.join(low)}."
        )

    if num_classes > 1 and min_support > 0 and imbalance_ratio >= IMBALANCE_WARN_RATIO:
        warnings.append(
            f"High class imbalance ratio: {imbalance_ratio:.2f} "
            f"(max={max_support}, min={min_support})."
        )

    stats.update(
        {
            "null_or_blank_text_count": blank_text_count,
            "blank_text_rate": round(blank_text_rate, 6),
            "invalid_text_type_count": invalid_text_type_count,
            "empty_label_count": empty_label_count,
            "empty_label_rate": round(empty_label_rate, 6),
            "invalid_label_type_count": invalid_label_type_count,
            "duplicate_count": duplicate_count,
            "duplicate_rate": round(duplicate_rate, 6),
            "num_classes": num_classes,
            "min_class_support": min_support,
            "max_class_support": max_support,
            "imbalance_ratio": round(imbalance_ratio, 4) if min_support > 0 else None,
            "class_counts": dict(sorted(class_counts.items())),
        }
    )

    return {
        "passed": len(errors) == 0,
        "warnings": warnings,
        "errors": errors,
        "stats": stats,
    }


def validate_inference_batch(df: pd.DataFrame) -> dict[str, Any]:
    """Validate an inference batch DataFrame containing ``title`` and ``body`` columns."""
    warnings: list[str] = []
    errors: list[str] = []
    stats: dict[str, Any] = {"row_count": int(len(df))}

    required = {"title", "body"}
    missing = sorted(required.difference(df.columns))
    if missing:
        errors.append(f"Missing required column(s): {', '.join(missing)}.")
        return {"passed": False, "warnings": warnings, "errors": errors, "stats": stats}

    row_count = len(df)
    if row_count == 0:
        errors.append("Inference batch is empty.")
        return {"passed": False, "warnings": warnings, "errors": errors, "stats": stats}

    blank_title_count = 0
    invalid_title_type_count = 0
    max_title_length = 0
    for value in df["title"].tolist():
        if value is None or (isinstance(value, float) and pd.isna(value)):
            blank_title_count += 1
        elif not isinstance(value, str):
            invalid_title_type_count += 1
        elif value.strip() == "":
            blank_title_count += 1
        else:
            max_title_length = max(max_title_length, len(value))

    null_body_count = 0
    max_body_length = 0
    for value in df["body"].tolist():
        if value is None or (isinstance(value, float) and pd.isna(value)):
            null_body_count += 1
        elif isinstance(value, str):
            max_body_length = max(max_body_length, len(value))
        else:
            max_body_length = max(max_body_length, len(str(value)))

    blank_title_rate = blank_title_count / row_count
    if invalid_title_type_count > 0:
        errors.append(
            f"Found {invalid_title_type_count} row(s) with non-string values in 'title'."
        )
    if blank_title_count > 0:
        errors.append(
            f"Found {blank_title_count} blank/null title row(s) ({blank_title_rate:.1%})."
        )
    if null_body_count > 0:
        warnings.append(f"Found {null_body_count} null body row(s); empty string recommended.")
    if max_title_length > MAX_TITLE_LENGTH_WARN:
        warnings.append(
            f"Max title length ({max_title_length}) exceeds recommended limit "
            f"({MAX_TITLE_LENGTH_WARN})."
        )
    if max_body_length > MAX_BODY_LENGTH_WARN:
        warnings.append(
            f"Max body length ({max_body_length}) exceeds recommended limit "
            f"({MAX_BODY_LENGTH_WARN})."
        )

    stats.update(
        {
            "blank_title_count": blank_title_count,
            "blank_title_rate": round(blank_title_rate, 6),
            "invalid_title_type_count": invalid_title_type_count,
            "null_body_count": null_body_count,
            "max_title_length": max_title_length,
            "max_body_length": max_body_length,
        }
    )

    return {
        "passed": len(errors) == 0,
        "warnings": warnings,
        "errors": errors,
        "stats": stats,
    }
