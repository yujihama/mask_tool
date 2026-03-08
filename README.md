# Document Sensitive Info Masker

PDF・画像・Excel・CSV に対して、個人情報およびクライアント固有情報を検知し、マスキングするプロトタイプです。

## できること

- **PDF**
  - テキストレイヤーがある PDF: 行単位で検知し、座標ベースで黒塗り
  - スキャン PDF: OCR により文字を抽出し、座標ベースで黒塗り
- **画像**
  - OCR で検知し、該当箇所を黒塗り
- **Excel / CSV**
  - セル値を検査し、該当部分のみマスキング
  - ラベル列・見出し行の文脈も利用

## 検知ロジック

1. **正規表現ベース**
   - メールアドレス
   - 電話番号
   - 郵便番号
   - マイナンバー候補
   - クレジットカード候補（Luhn 検証あり）
2. **ラベル文脈ベース**
   - 氏名 / 住所 / 生年月日
   - 顧客名 / クライアント名 / 取引先
   - 案件名 / プロジェクト名
   - 契約番号 / 見積番号 / 請求番号 / 顧客ID
   - 社員番号 / 従業員ID
3. **カスタム辞書 / カスタム正規表現**
   - クライアント名、製品名、案件コードなどを追加可能
4. **任意の LLM 文脈判定**
   - OpenAI API を用いて、ルールでは拾いにくい文脈的な機密語を抽出

## UI

Gradio ベースの Web UI です。

- 入力ファイルを複数選択
- 検知カテゴリを選択
- カスタム辞書語を入力
- カスタム正規表現を入力
- OCR / LLM を切り替え
- マスキング後ファイル・CSV レポート・ZIP をダウンロード

## ディレクトリ構成

```text
app.py
masking_app/
  __init__.py
  llm.py
  models.py
  processors.py
  text_detection.py
requirements.txt
README.md
```

## 実行方法

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

ブラウザで `http://localhost:7860` を開いてください。

## LLM を使う場合

環境変数で API キーとモデル名を与えるか、画面から入力してください。

```bash
export OPENAI_API_KEY=YOUR_KEY
export OPENAI_MODEL=gpt-4o-mini
python app.py
```

## 出力物

- `*_masked.pdf`
- `*_masked.png` / `*_masked.jpg`
- `*_masked.xlsx` / `*_masked.xlsm`
- `*_masked.csv`
- `detection_report.csv`
- `masked_documents.zip`

## 注意点

- Excel の**数式セル**はこのプロトタイプでは変更しません。
- OCR 精度は画質・言語・レイアウトに依存します。
- PDF の表・複雑レイアウトでは、行単位 OCR により過剰マスキングが起きる場合があります。
- LLM 文脈判定は便利ですが、完全一致で再マッピングしているため、返却語が本文と少し違うと反映されないことがあります。

## 本番化で追加したい項目

- 承認ワークフロー（人手レビュー）
- 検知ルールのバージョン管理
- クライアント別辞書管理
- 監査ログ / RBAC / SSO
- オンプレ LLM / Azure OpenAI 切替
- 非同期ジョブ / バッチ処理
- DOCX / PPTX への拡張
- 誤検知/漏れ検知フィードバック学習
