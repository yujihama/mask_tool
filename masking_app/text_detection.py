from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from .models import Detection, ProcessingConfig, Segment


DEFAULT_CATEGORIES = [
    "EMAIL",
    "PHONE",
    "POSTAL_CODE",
    "MY_NUMBER",
    "CREDIT_CARD",
    "NAME",
    "ADDRESS",
    "DOB",
    "CLIENT",
    "PROJECT",
    "CONTRACT",
    "EMPLOYEE_ID",
    "CUSTOM_TERM",
    "CUSTOM_REGEX",
    "LLM_CONTEXT",
]


@dataclass
class SpanMatch:
    start: int
    end: int
    category: str
    source: str
    reason: str
    confidence: float = 1.0


REGEX_PATTERNS: dict[str, re.Pattern[str]] = {
    "EMAIL": re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
    "PHONE": re.compile(
        r"(?<!\d)(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{1,4}\)?[\s\-]?){2,4}\d{2,4}(?!\d)"
    ),
    "POSTAL_CODE": re.compile(r"(?<![\d-])\d{3}-\d{4}(?![\d-])"),
    "MY_NUMBER": re.compile(r"(?<!\d)\d{12}(?!\d)"),
}


FIELD_LABELS: dict[str, tuple[str, ...]] = {
    "NAME": ("氏名", "名前", "name", "担当者", "contact person", "担当", "連絡先担当者"),
    "ADDRESS": ("住所", "address"),
    "DOB": ("生年月日", "dob", "date of birth", "誕生日"),
    "CLIENT": ("顧客名", "取引先", "クライアント", "client", "customer", "company name", "企業名", "発注元"),
    "PROJECT": ("案件名", "project", "プロジェクト", "案件コード", "製品名", "システム名", "project code"),
    "CONTRACT": ("契約番号", "見積番号", "請求番号", "受注番号", "発注番号", "order number", "invoice number", "customer id", "顧客id", "po number"),
    "EMPLOYEE_ID": ("社員番号", "従業員id", "employee id", "staff id", "user id", "利用者id"),
}


LABEL_CAPTURE_PATTERNS: dict[str, re.Pattern[str]] = {
    category: re.compile(
        rf"(?i)(?:^|\b)(?:{'|'.join(re.escape(label) for label in labels)})\s*[:：]\s*(?P<value>.+)$"
    )
    for category, labels in FIELD_LABELS.items()
}


WHOLE_CELL_CONTEXT_LABELS = {
    category: {label.lower() for label in labels} for category, labels in FIELD_LABELS.items()
}


def _normalize_label(value: str | None) -> str:
    return (value or "").strip().lower()


def _luhn_ok(candidate: str) -> bool:
    digits = [int(ch) for ch in candidate if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    checksum = 0
    parity = len(digits) % 2
    for idx, digit in enumerate(digits):
        if idx % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def _credit_card_matches(text: str) -> list[SpanMatch]:
    pattern = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
    out: list[SpanMatch] = []
    for match in pattern.finditer(text):
        candidate = match.group(0)
        if _luhn_ok(candidate):
            out.append(
                SpanMatch(
                    start=match.start(),
                    end=match.end(),
                    category="CREDIT_CARD",
                    source="regex",
                    reason="クレジットカード番号候補 (Luhn 検証通過)",
                )
            )
    return out


def _field_label_matches(text: str, enabled_categories: set[str]) -> list[SpanMatch]:
    out: list[SpanMatch] = []
    for category, pattern in LABEL_CAPTURE_PATTERNS.items():
        if category not in enabled_categories:
            continue
        match = pattern.search(text.strip())
        if not match:
            continue
        value = match.group("value").strip()
        if not value:
            continue
        value_start = text.lower().find(value.lower())
        if value_start < 0:
            continue
        out.append(
            SpanMatch(
                start=value_start,
                end=value_start + len(value),
                category=category,
                source="label_context",
                reason=f"ラベル文脈で検知: {category}",
                confidence=0.96,
            )
        )
    return out


def _excel_context_matches(segment: Segment, enabled_categories: set[str]) -> list[SpanMatch]:
    out: list[SpanMatch] = []
    if segment.doc_type != "excel" or not segment.text.strip():
        return out

    text_label = _normalize_label(segment.text)
    all_known_labels = set().union(*WHOLE_CELL_CONTEXT_LABELS.values())
    if text_label in all_known_labels:
        return out

    row_index = int(segment.metadata.get("row_index") or 0)
    col_index = int(segment.metadata.get("col_index") or 0)
    left_label = _normalize_label(segment.metadata.get("left_label")) if col_index > 1 else ""
    top_label = _normalize_label(segment.metadata.get("top_label")) if (row_index > 1 and col_index > 1) else ""
    labels = [left_label, top_label]

    for category, label_set in WHOLE_CELL_CONTEXT_LABELS.items():
        if category not in enabled_categories:
            continue
        if any(label in label_set for label in labels if label):
            out.append(
                SpanMatch(
                    start=0,
                    end=len(segment.text),
                    category=category,
                    source="cell_context",
                    reason=f"ヘッダー文脈で検知: {category}",
                    confidence=0.98,
                )
            )
    return out


def _regex_matches(text: str, enabled_categories: set[str]) -> list[SpanMatch]:
    out: list[SpanMatch] = []
    for category, pattern in REGEX_PATTERNS.items():
        if category not in enabled_categories:
            continue
        for match in pattern.finditer(text):
            value = match.group(0)
            if category == "PHONE":
                digits = re.sub(r"\D", "", value)
                if len(digits) < 10:
                    continue
            out.append(
                SpanMatch(
                    start=match.start(),
                    end=match.end(),
                    category=category,
                    source="regex",
                    reason=f"正規表現で検知: {category}",
                )
            )
    if "CREDIT_CARD" in enabled_categories:
        out.extend(_credit_card_matches(text))
    return out


def _find_all_occurrences(text: str, term: str) -> list[tuple[int, int]]:
    if not term:
        return []
    pattern = re.compile(re.escape(term), re.IGNORECASE)
    return [(m.start(), m.end()) for m in pattern.finditer(text)]


def _custom_term_matches(text: str, config: ProcessingConfig) -> list[SpanMatch]:
    out: list[SpanMatch] = []
    if "CUSTOM_TERM" not in set(config.enabled_categories):
        return out
    for term in config.custom_terms:
        term = term.strip()
        if not term:
            continue
        for start, end in _find_all_occurrences(text, term):
            out.append(
                SpanMatch(
                    start=start,
                    end=end,
                    category="CUSTOM_TERM",
                    source="custom_term",
                    reason="カスタム辞書語で検知",
                    confidence=0.99,
                )
            )
    return out


def _custom_regex_matches(text: str, config: ProcessingConfig) -> list[SpanMatch]:
    out: list[SpanMatch] = []
    if "CUSTOM_REGEX" not in set(config.enabled_categories):
        return out
    for raw in config.custom_regexes:
        raw = raw.strip()
        if not raw:
            continue
        try:
            pattern = re.compile(raw, re.IGNORECASE)
        except re.error:
            continue
        for match in pattern.finditer(text):
            out.append(
                SpanMatch(
                    start=match.start(),
                    end=match.end(),
                    category="CUSTOM_REGEX",
                    source="custom_regex",
                    reason=f"カスタム正規表現で検知: {raw}",
                    confidence=0.99,
                )
            )
    return out


def _merge_matches(matches: list[SpanMatch]) -> list[SpanMatch]:
    if not matches:
        return []
    # Prefer longer spans, then higher confidence.
    matches = sorted(matches, key=lambda m: (m.start, -(m.end - m.start), -m.confidence, m.category))
    deduped: list[SpanMatch] = []
    seen: set[tuple[int, int, str]] = set()
    for match in matches:
        key = (match.start, match.end, match.category)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(match)
    return deduped


def detect_segment(segment: Segment, config: ProcessingConfig) -> list[Detection]:
    text = segment.text or ""
    if not text.strip():
        return []

    enabled = set(config.enabled_categories)
    matches: list[SpanMatch] = []
    matches.extend(_regex_matches(text, enabled))
    matches.extend(_field_label_matches(text, enabled))
    matches.extend(_excel_context_matches(segment, enabled))
    matches.extend(_custom_term_matches(text, config))
    matches.extend(_custom_regex_matches(text, config))
    matches = _merge_matches(matches)

    detections: list[Detection] = []
    for match in matches:
        snippet = text[match.start : match.end]
        detections.append(
            Detection(
                file_name=segment.file_name,
                doc_type=segment.doc_type,
                unit_id=segment.unit_id,
                location=segment.location,
                category=match.category,
                source=match.source,
                matched_text=snippet,
                reason=match.reason,
                confidence=match.confidence,
                start=match.start,
                end=match.end,
                sheet_name=segment.metadata.get("sheet_name"),
                cell_address=segment.metadata.get("cell_address"),
                page_number=segment.metadata.get("page_number"),
            )
        )
    return detections


def build_llm_detections_for_segments(
    *,
    file_name: str,
    doc_type: str,
    unit_id: str,
    unit_reason: str,
    segments: list[Segment],
    llm_matches: Iterable[dict[str, str]],
) -> list[Detection]:
    detections: list[Detection] = []
    for item in llm_matches:
        candidate = (item.get("text") or "").strip()
        category = (item.get("category") or "LLM_CONTEXT").strip().upper() or "LLM_CONTEXT"
        reason = (item.get("reason") or unit_reason).strip() or unit_reason
        if not candidate:
            continue
        for segment in segments:
            for start, end in _find_all_occurrences(segment.text, candidate):
                detections.append(
                    Detection(
                        file_name=file_name,
                        doc_type=doc_type,
                        unit_id=unit_id,
                        location=segment.location,
                        category=category,
                        source="llm_context",
                        matched_text=segment.text[start:end],
                        reason=reason,
                        confidence=0.9,
                        start=start,
                        end=end,
                        sheet_name=segment.metadata.get("sheet_name"),
                        cell_address=segment.metadata.get("cell_address"),
                        page_number=segment.metadata.get("page_number"),
                    )
                )
    # De-duplicate LLM overlaps as well.
    unique: dict[tuple[str, str, str, int | None, int | None], Detection] = {}
    for det in detections:
        key = (det.location, det.category, det.matched_text, det.start, det.end)
        unique.setdefault(key, det)
    return list(unique.values())


def mask_text_with_detections(text: str, detections: list[Detection], style: str = "block") -> str:
    if not detections:
        return text
    ranges: list[tuple[int, int]] = []
    for det in detections:
        if det.start is None or det.end is None:
            continue
        if det.start >= det.end:
            continue
        ranges.append((det.start, det.end))
    if not ranges:
        return text
    ranges.sort()

    merged: list[list[int]] = []
    for start, end in ranges:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)

    result: list[str] = []
    cursor = 0
    for start, end in merged:
        result.append(text[cursor:start])
        if style == "label":
            result.append("[MASKED]")
        else:
            result.append("█" * max(1, end - start))
        cursor = end
    result.append(text[cursor:])
    return "".join(result)
