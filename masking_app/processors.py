from __future__ import annotations

import csv
import io
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import fitz
import pandas as pd
import pytesseract
from openpyxl import load_workbook
from PIL import Image, ImageDraw
from pytesseract import Output

from .llm import OpenAILLMDetector
from .models import Detection, Fragment, ProcessingConfig, ProcessingResult, Segment
from .text_detection import build_llm_detections_for_segments, detect_segment, mask_text_with_detections


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".xlsx",
    ".xlsm",
    ".csv",
}


def _safe_stem(path: Path) -> str:
    return path.stem.replace(" ", "_")


def _bbox_union(boxes: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float] | None:
    if not boxes:
        return None
    xs0 = [b[0] for b in boxes]
    ys0 = [b[1] for b in boxes]
    xs1 = [b[2] for b in boxes]
    ys1 = [b[3] for b in boxes]
    return (min(xs0), min(ys0), max(xs1), max(ys1))


def _segment_rects(segment: Segment, detections: Iterable[Detection]) -> list[tuple[float, float, float, float]]:
    rects: list[tuple[float, float, float, float]] = []
    for det in detections:
        if det.start is None or det.end is None:
            continue
        overlapping: list[tuple[float, float, float, float]] = []
        for frag in segment.fragments:
            if frag.bbox is None:
                continue
            if frag.end <= det.start or frag.start >= det.end:
                continue
            overlapping.append(frag.bbox)
        rect = _bbox_union(overlapping)
        if rect:
            rects.append(rect)
    # de-duplicate with light rounding
    seen: set[tuple[int, int, int, int]] = set()
    unique: list[tuple[float, float, float, float]] = []
    for rect in rects:
        key = tuple(int(round(v)) for v in rect)
        if key in seen:
            continue
        seen.add(key)
        unique.append(rect)
    return unique


def _group_pdf_words_to_segments(page: fitz.Page, file_name: str, page_number: int) -> list[Segment]:
    words = page.get_text("words")
    grouped: dict[tuple[int, int], list[tuple[float, float, float, float, str, int, int, int]]] = defaultdict(list)
    for item in words:
        x0, y0, x1, y1, word, block_no, line_no, word_no = item
        grouped[(block_no, line_no)].append((x0, y0, x1, y1, word, block_no, line_no, word_no))

    segments: list[Segment] = []
    for idx, key in enumerate(sorted(grouped.keys())):
        line_words = sorted(grouped[key], key=lambda row: row[7])
        text_parts: list[str] = []
        fragments: list[Fragment] = []
        cursor = 0
        for i, (x0, y0, x1, y1, word, *_rest) in enumerate(line_words):
            if i > 0:
                text_parts.append(" ")
                cursor += 1
            text_parts.append(word)
            start = cursor
            end = cursor + len(word)
            fragments.append(Fragment(text=word, start=start, end=end, bbox=(x0, y0, x1, y1)))
            cursor = end
        text = "".join(text_parts).strip()
        if not text:
            continue
        segments.append(
            Segment(
                file_name=file_name,
                doc_type="pdf",
                unit_id=f"page:{page_number}",
                location=f"page {page_number} / line {idx + 1}",
                text=text,
                fragments=fragments,
                metadata={"page_number": page_number},
            )
        )
    return segments


def _ocr_image_to_segments(
    image: Image.Image,
    *,
    file_name: str,
    unit_id: str,
    doc_type: str,
    location_prefix: str,
    extra_metadata: dict | None = None,
    x_scale: float = 1.0,
    y_scale: float = 1.0,
    lang: str = "jpn+eng",
) -> list[Segment]:
    data = pytesseract.image_to_data(image, lang=lang, output_type=Output.DICT)
    grouped: dict[tuple[int, int, int], list[dict[str, int | str]]] = defaultdict(list)
    n = len(data.get("text", []))
    for i in range(n):
        text = (data["text"][i] or "").strip()
        conf_raw = str(data.get("conf", [""] * n)[i]).strip()
        try:
            conf = float(conf_raw)
        except ValueError:
            conf = -1
        if not text or conf < 0:
            continue
        key = (
            int(data.get("block_num", [0] * n)[i]),
            int(data.get("par_num", [0] * n)[i]),
            int(data.get("line_num", [0] * n)[i]),
        )
        grouped[key].append(
            {
                "text": text,
                "left": int(data["left"][i]),
                "top": int(data["top"][i]),
                "width": int(data["width"][i]),
                "height": int(data["height"][i]),
            }
        )

    extra_metadata = extra_metadata or {}
    segments: list[Segment] = []
    for idx, key in enumerate(sorted(grouped.keys())):
        line_words = grouped[key]
        text_parts: list[str] = []
        fragments: list[Fragment] = []
        cursor = 0
        for i, word in enumerate(line_words):
            token = str(word["text"])
            if i > 0:
                text_parts.append(" ")
                cursor += 1
            text_parts.append(token)
            start = cursor
            end = cursor + len(token)
            x0 = float(word["left"]) * x_scale
            y0 = float(word["top"]) * y_scale
            x1 = x0 + float(word["width"]) * x_scale
            y1 = y0 + float(word["height"]) * y_scale
            fragments.append(Fragment(text=token, start=start, end=end, bbox=(x0, y0, x1, y1)))
            cursor = end
        text = "".join(text_parts).strip()
        if not text:
            continue
        metadata = dict(extra_metadata)
        segments.append(
            Segment(
                file_name=file_name,
                doc_type=doc_type,
                unit_id=unit_id,
                location=f"{location_prefix} / line {idx + 1}",
                text=text,
                fragments=fragments,
                metadata=metadata,
            )
        )
    return segments


def _dedupe_detections(detections: list[Detection]) -> list[Detection]:
    unique: dict[tuple[str, str, str, int | None, int | None, str], Detection] = {}
    for det in detections:
        key = (det.location, det.category, det.matched_text, det.start, det.end, det.source)
        unique.setdefault(key, det)
    return list(unique.values())


def _detect_for_unit(
    *,
    file_name: str,
    doc_type: str,
    unit_id: str,
    segments: list[Segment],
    config: ProcessingConfig,
    llm: OpenAILLMDetector | None,
) -> list[Detection]:
    detections: list[Detection] = []
    for segment in segments:
        detections.extend(detect_segment(segment, config))

    unit_text = "\n".join(seg.text for seg in segments if seg.text).strip()
    if llm and unit_text and len(unit_text) <= config.max_llm_chars_per_unit:
        try:
            llm_matches = llm.detect(unit_text, custom_terms=config.custom_terms)
            detections.extend(
                build_llm_detections_for_segments(
                    file_name=file_name,
                    doc_type=doc_type,
                    unit_id=unit_id,
                    unit_reason="LLM 文脈判定で検知",
                    segments=segments,
                    llm_matches=llm_matches,
                )
            )
        except Exception as exc:  # pragma: no cover - best effort
            detections.append(
                Detection(
                    file_name=file_name,
                    doc_type=doc_type,
                    unit_id=unit_id,
                    location=unit_id,
                    category="LLM_ERROR",
                    source="llm_error",
                    matched_text="",
                    reason=f"LLM 判定に失敗: {exc}",
                    confidence=0.0,
                )
            )
    return _dedupe_detections(detections)


def process_pdf(path: Path, config: ProcessingConfig, llm: OpenAILLMDetector | None) -> ProcessingResult:
    output_path = (config.output_dir or path.parent) / f"{_safe_stem(path)}_masked.pdf"
    notes: list[str] = []
    detections: list[Detection] = []

    doc = fitz.open(path)
    for page_index, page in enumerate(doc):
        page_number = page_index + 1
        segments = _group_pdf_words_to_segments(page, path.name, page_number)
        if not segments and config.use_ocr:
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            x_scale = page.rect.width / pix.width
            y_scale = page.rect.height / pix.height
            segments = _ocr_image_to_segments(
                image,
                file_name=path.name,
                unit_id=f"page:{page_number}",
                doc_type="pdf",
                location_prefix=f"page {page_number}",
                extra_metadata={"page_number": page_number},
                x_scale=x_scale,
                y_scale=y_scale,
                lang=config.ocr_lang,
            )
            if segments:
                notes.append(f"page {page_number}: OCR を使用")
        elif not segments:
            notes.append(f"page {page_number}: テキスト抽出不可")
            continue

        page_detections = _detect_for_unit(
            file_name=path.name,
            doc_type="pdf",
            unit_id=f"page:{page_number}",
            segments=segments,
            config=config,
            llm=llm,
        )
        detections.extend(page_detections)

        for segment in segments:
            seg_detections = [det for det in page_detections if det.location == segment.location and det.source != "llm_error"]
            for rect in _segment_rects(segment, seg_detections):
                page.add_redact_annot(fitz.Rect(*rect), fill=(0, 0, 0))
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_PIXELS, graphics=fitz.PDF_REDACT_LINE_ART_NONE)

    doc.save(output_path, garbage=4, deflate=True, clean=True)
    doc.close()
    return ProcessingResult(input_path=path, output_path=output_path, detections=detections, notes=notes)


def process_image(path: Path, config: ProcessingConfig, llm: OpenAILLMDetector | None) -> ProcessingResult:
    image = Image.open(path).convert("RGB")
    output_path = (config.output_dir or path.parent) / f"{_safe_stem(path)}_masked{path.suffix.lower()}"
    draw = ImageDraw.Draw(image)
    notes: list[str] = []

    segments = _ocr_image_to_segments(
        image,
        file_name=path.name,
        unit_id="image:1",
        doc_type="image",
        location_prefix="image",
        extra_metadata={},
        lang=config.ocr_lang,
    )
    if not segments:
        notes.append("OCR でテキストを検出できませんでした")

    detections = _detect_for_unit(
        file_name=path.name,
        doc_type="image",
        unit_id="image:1",
        segments=segments,
        config=config,
        llm=llm,
    )

    for segment in segments:
        seg_detections = [det for det in detections if det.location == segment.location and det.source != "llm_error"]
        for rect in _segment_rects(segment, seg_detections):
            draw.rectangle(rect, fill="black")

    image.save(output_path)
    return ProcessingResult(input_path=path, output_path=output_path, detections=detections, notes=notes)


def process_excel(path: Path, config: ProcessingConfig, llm: OpenAILLMDetector | None) -> ProcessingResult:
    output_path = (config.output_dir or path.parent) / f"{_safe_stem(path)}_masked{path.suffix.lower()}"
    keep_vba = path.suffix.lower() == ".xlsm"
    workbook = load_workbook(path, keep_vba=keep_vba)
    detections: list[Detection] = []
    notes: list[str] = []

    for sheet in workbook.worksheets:
        segments: list[Segment] = []
        segment_by_cell: dict[str, Segment] = {}
        max_row = sheet.max_row or 0
        max_col = sheet.max_column or 0
        for row in sheet.iter_rows(min_row=1, max_row=max_row, min_col=1, max_col=max_col):
            for cell in row:
                value = cell.value
                if value is None:
                    continue
                if isinstance(value, str) and value.startswith("="):
                    notes.append(f"{sheet.title}!{cell.coordinate}: 公式セルは未変更")
                    continue
                text = str(value)
                if not text.strip():
                    continue

                left_label = None
                if cell.column > 1:
                    left_value = sheet.cell(row=cell.row, column=cell.column - 1).value
                    if isinstance(left_value, str) and len(left_value.strip()) <= 80:
                        left_label = left_value
                top_label = None
                if cell.row > 1:
                    top_value = sheet.cell(row=cell.row - 1, column=cell.column).value
                    if isinstance(top_value, str) and len(top_value.strip()) <= 80:
                        top_label = top_value

                segment = Segment(
                    file_name=path.name,
                    doc_type="excel",
                    unit_id=f"sheet:{sheet.title}",
                    location=f"{sheet.title}!{cell.coordinate}",
                    text=text,
                    fragments=[],
                    metadata={
                        "sheet_name": sheet.title,
                        "cell_address": cell.coordinate,
                        "left_label": left_label,
                        "top_label": top_label,
                        "row_index": cell.row,
                        "col_index": cell.column,
                    },
                )
                segments.append(segment)
                segment_by_cell[cell.coordinate] = segment

        sheet_detections = _detect_for_unit(
            file_name=path.name,
            doc_type="excel",
            unit_id=f"sheet:{sheet.title}",
            segments=segments,
            config=config,
            llm=llm,
        )
        detections.extend(sheet_detections)

        by_cell: dict[str, list[Detection]] = defaultdict(list)
        for det in sheet_detections:
            if det.cell_address and det.source != "llm_error":
                by_cell[det.cell_address].append(det)
        for cell_address, cell_detections in by_cell.items():
            cell = sheet[cell_address]
            cell.value = mask_text_with_detections(str(cell.value), cell_detections, style=config.mask_style)

    workbook.save(output_path)
    return ProcessingResult(input_path=path, output_path=output_path, detections=detections, notes=notes)


def process_csv(path: Path, config: ProcessingConfig, llm: OpenAILLMDetector | None) -> ProcessingResult:
    output_path = (config.output_dir or path.parent) / f"{_safe_stem(path)}_masked.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    detections: list[Detection] = []

    segments: list[Segment] = []
    for row_idx in range(len(df)):
        for col in df.columns:
            value = str(df.iloc[row_idx][col])
            if not value.strip():
                continue
            left_label = str(df.columns[df.columns.get_loc(col) - 1]) if df.columns.get_loc(col) > 0 else None
            top_label = col
            segment = Segment(
                file_name=path.name,
                doc_type="excel",
                unit_id="sheet:csv",
                location=f"csv!R{row_idx + 2}C{col}",
                text=value,
                metadata={
                    "sheet_name": "csv",
                    "cell_address": f"{col}{row_idx + 2}",
                    "left_label": left_label,
                    "top_label": top_label,
                    "row_index": row_idx + 2,
                    "col_index": df.columns.get_loc(col) + 1,
                },
            )
            segments.append(segment)

    csv_detections = _detect_for_unit(
        file_name=path.name,
        doc_type="excel",
        unit_id="sheet:csv",
        segments=segments,
        config=config,
        llm=llm,
    )
    detections.extend(csv_detections)

    by_location: dict[str, list[Detection]] = defaultdict(list)
    for det in csv_detections:
        by_location[det.location].append(det)

    for segment in segments:
        row_marker = segment.location.split("!", 1)[1]
        _, rest = row_marker.split("R", 1)
        row_part, col = rest.split("C", 1)
        row_idx = int(row_part) - 2
        masked = mask_text_with_detections(segment.text, by_location.get(segment.location, []), style=config.mask_style)
        df.at[row_idx, col] = masked

    df.to_csv(output_path, index=False)
    return ProcessingResult(input_path=path, output_path=output_path, detections=detections)


def process_file(path: Path, config: ProcessingConfig, llm: OpenAILLMDetector | None = None) -> ProcessingResult:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return process_pdf(path, config, llm)
    if suffix in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        return process_image(path, config, llm)
    if suffix in {".xlsx", ".xlsm"}:
        return process_excel(path, config, llm)
    if suffix == ".csv":
        return process_csv(path, config, llm)
    raise ValueError(f"Unsupported file type: {suffix}")


def build_report_dataframe(results: list[ProcessingResult]) -> pd.DataFrame:
    rows: list[dict[str, str | int | float]] = []
    for result in results:
        for det in result.detections:
            rows.append(
                {
                    "file_name": det.file_name,
                    "doc_type": det.doc_type,
                    "unit_id": det.unit_id,
                    "location": det.location,
                    "category": det.category,
                    "source": det.source,
                    "masked_preview": det.preview(),
                    "reason": det.reason,
                    "confidence": det.confidence,
                    "page_number": det.page_number or "",
                    "sheet_name": det.sheet_name or "",
                    "cell_address": det.cell_address or "",
                }
            )
    return pd.DataFrame(rows)


def zip_outputs(results: list[ProcessingResult], report_csv_path: Path, destination: Path) -> Path:
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(report_csv_path, arcname=report_csv_path.name)
        for result in results:
            zf.write(result.output_path, arcname=result.output_path.name)
    return destination


def copy_to_work_area(upload_paths: list[str | Path], work_dir: Path) -> list[Path]:
    copied: list[Path] = []
    for raw in upload_paths:
        src = Path(raw)
        dst = work_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        copied.append(dst)
    return copied
