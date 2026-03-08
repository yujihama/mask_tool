from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Fragment:
    text: str
    start: int
    end: int
    bbox: tuple[float, float, float, float] | None = None


@dataclass
class Segment:
    file_name: str
    doc_type: str
    unit_id: str
    location: str
    text: str
    fragments: list[Fragment] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Detection:
    file_name: str
    doc_type: str
    unit_id: str
    location: str
    category: str
    source: str
    matched_text: str
    reason: str
    confidence: float = 1.0
    start: int | None = None
    end: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    sheet_name: str | None = None
    cell_address: str | None = None
    page_number: int | None = None

    def preview(self, head: int = 2, tail: int = 2) -> str:
        text = self.matched_text.strip()
        if len(text) <= head + tail:
            return "█" * len(text)
        return f"{text[:head]}{'█' * max(1, len(text) - head - tail)}{text[-tail:]}"


@dataclass
class ProcessingConfig:
    enabled_categories: list[str]
    custom_terms: list[str] = field(default_factory=list)
    custom_regexes: list[str] = field(default_factory=list)
    use_ocr: bool = True
    ocr_lang: str = "jpn+eng"
    enable_llm: bool = False
    llm_model: str = ""
    llm_api_key: str | None = None
    max_llm_chars_per_unit: int = 6000
    mask_style: str = "block"
    output_dir: Path | None = None


@dataclass
class ProcessingResult:
    input_path: Path
    output_path: Path
    detections: list[Detection]
    notes: list[str] = field(default_factory=list)
