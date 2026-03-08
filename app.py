from __future__ import annotations

import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd

from masking_app.llm import OpenAILLMDetector
from masking_app.models import ProcessingConfig
from masking_app.processors import (
    SUPPORTED_EXTENSIONS,
    build_report_dataframe,
    copy_to_work_area,
    process_file,
    zip_outputs,
)
from masking_app.text_detection import DEFAULT_CATEGORIES


def _parse_lines(text: str) -> list[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def _build_summary(results, errors, llm_enabled: bool, llm_ready: bool) -> str:
    total_files = len(results)
    total_detections = sum(len(r.detections) for r in results)
    output_files = "\n".join(f"- {r.output_path.name}: {len(r.detections)} 件" for r in results) or "- なし"
    notes = []
    for r in results:
        for note in r.notes[:10]:
            notes.append(f"- {r.input_path.name}: {note}")
    notes_text = "\n".join(notes) or "- 特記事項なし"
    errors_text = "\n".join(f"- {err}" for err in errors) or "- なし"
    llm_status = "有効" if llm_enabled and llm_ready else ("要求されたが未初期化" if llm_enabled else "無効")
    return f"""
### 実行結果
- 処理ファイル数: **{total_files}**
- 検知件数: **{total_detections}**
- LLM 文脈判定: **{llm_status}**

### 出力ファイル
{output_files}

### 補足
{notes_text}

### エラー
{errors_text}
"""


def run_app(
    files,
    enabled_categories,
    custom_terms_text,
    custom_regex_text,
    use_ocr,
    ocr_lang,
    enable_llm,
    llm_model,
    llm_api_key,
    mask_style,
    max_llm_chars_per_unit,
):
    if not files:
        raise gr.Error("ファイルを1つ以上アップロードしてください。")

    work_dir = Path(tempfile.mkdtemp(prefix="doc_masking_"))
    input_dir = work_dir / "input"
    output_dir = work_dir / "output"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = ProcessingConfig(
        enabled_categories=enabled_categories or DEFAULT_CATEGORIES,
        custom_terms=_parse_lines(custom_terms_text),
        custom_regexes=_parse_lines(custom_regex_text),
        use_ocr=bool(use_ocr),
        ocr_lang=(ocr_lang or "jpn+eng").strip(),
        enable_llm=bool(enable_llm),
        llm_model=(llm_model or "").strip(),
        llm_api_key=(llm_api_key or "").strip() or None,
        max_llm_chars_per_unit=int(max_llm_chars_per_unit),
        mask_style=mask_style,
        output_dir=output_dir,
    )

    llm = OpenAILLMDetector.from_config(config)
    copied_paths = copy_to_work_area(files, input_dir)

    results = []
    errors = []
    for path in copied_paths:
        try:
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                errors.append(f"{path.name}: 非対応拡張子")
                continue
            results.append(process_file(path, config, llm))
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")

    report_df = build_report_dataframe(results)
    report_csv_path = output_dir / "detection_report.csv"
    if report_df.empty:
        pd.DataFrame(
            columns=[
                "file_name",
                "doc_type",
                "unit_id",
                "location",
                "category",
                "source",
                "masked_preview",
                "reason",
                "confidence",
                "page_number",
                "sheet_name",
                "cell_address",
            ]
        ).to_csv(report_csv_path, index=False)
    else:
        report_df.to_csv(report_csv_path, index=False)

    zip_path = output_dir / "masked_documents.zip"
    zip_outputs(results, report_csv_path, zip_path)

    summary = _build_summary(results, errors, enable_llm, llm is not None)
    preview_df = report_df if not report_df.empty else pd.DataFrame({"message": ["検知結果はありませんでした"]})
    output_files = [str(r.output_path) for r in results]
    return summary, str(zip_path), str(report_csv_path), output_files, preview_df


with gr.Blocks(title="Document Sensitive Info Masker") as demo:
    gr.Markdown(
        """
# ドキュメント個人情報・機密情報マスキング
PDF / 画像 / Excel / CSV を対象に、個人情報とクライアント固有情報を検知してマスキングします。  
検知は **正規表現 + ラベル文脈 + カスタム辞書/正規表現 + 任意の LLM 文脈判定** のハイブリッドです。
"""
    )

    with gr.Row():
        with gr.Column(scale=2):
            files = gr.File(
                label="入力ファイル",
                file_count="multiple",
                file_types=[".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".xlsx", ".xlsm", ".csv"],
                type="filepath",
            )
            enabled_categories = gr.CheckboxGroup(
                label="検知カテゴリ",
                choices=DEFAULT_CATEGORIES,
                value=DEFAULT_CATEGORIES,
            )
            custom_terms = gr.Textbox(
                label="カスタム辞書語（1行1語）",
                lines=8,
                placeholder="例:\nACME Holdings\nProject Falcon\nCUST-2026-001",
            )
            custom_regex = gr.Textbox(
                label="カスタム正規表現（1行1件）",
                lines=6,
                placeholder=r"例:\nPRJ-\d{4}\nCUST-[A-Z0-9]{6}",
            )
        with gr.Column(scale=1):
            use_ocr = gr.Checkbox(label="OCR を使う（画像・スキャン PDF 向け）", value=True)
            ocr_lang = gr.Textbox(label="OCR 言語", value="jpn+eng")
            enable_llm = gr.Checkbox(label="LLM 文脈判定を使う", value=False)
            llm_model = gr.Textbox(label="LLM モデル名", placeholder="例: gpt-4o-mini など")
            llm_api_key = gr.Textbox(label="API キー（任意。未入力なら環境変数 OPENAI_API_KEY を使用）", type="password")
            mask_style = gr.Radio(label="文字マスキング方式", choices=["block", "label"], value="block")
            max_llm_chars_per_unit = gr.Slider(label="LLM へ渡す最大文字数 / 単位", minimum=1000, maximum=12000, step=500, value=6000)
            run_button = gr.Button("マスキング実行", variant="primary")

    summary = gr.Markdown()
    with gr.Row():
        zip_file = gr.File(label="一括ダウンロード ZIP")
        report_csv = gr.File(label="検知レポート CSV")
    masked_files = gr.File(label="個別出力ファイル", file_count="multiple")
    report_preview = gr.Dataframe(label="検知レポートプレビュー")

    run_button.click(
        fn=run_app,
        inputs=[
            files,
            enabled_categories,
            custom_terms,
            custom_regex,
            use_ocr,
            ocr_lang,
            enable_llm,
            llm_model,
            llm_api_key,
            mask_style,
            max_llm_chars_per_unit,
        ],
        outputs=[summary, zip_file, report_csv, masked_files, report_preview],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
