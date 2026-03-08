from pathlib import Path

import fitz
from openpyxl import Workbook
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent

# PDF
pdf = fitz.open()
page = pdf.new_page(width=595, height=842)
lines = [
    '氏名: 山田 太郎',
    'Email: taro.yamada@example.com',
    '電話番号: 090-1234-5678',
    '顧客名: ACME Holdings',
    '案件名: Project Falcon',
    '契約番号: CUST-2026-001',
]
y = 80
for line in lines:
    page.insert_text((50, y), line, fontsize=12)
    y += 24
pdf.save(OUT / 'sample.pdf')

# Image
img = Image.new('RGB', (1000, 500), 'white')
draw = ImageDraw.Draw(img)
try:
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 28)
except Exception:
    font = ImageFont.load_default()
text_lines = [
    'Name: Jane Doe',
    'Email: jane.doe@example.com',
    'Client: ACME Holdings',
    'Project: Project Falcon',
]
y = 50
for line in text_lines:
    draw.text((50, y), line, fill='black', font=font)
    y += 70
img.save(OUT / 'sample.png')

# Excel
wb = Workbook()
ws = wb.active
ws.title = 'Sheet1'
ws['A1'] = '氏名'
ws['B1'] = '山田 太郎'
ws['A2'] = 'メール'
ws['B2'] = 'taro.yamada@example.com'
ws['A3'] = '電話番号'
ws['B3'] = '090-1234-5678'
ws['A4'] = '顧客名'
ws['B4'] = 'ACME Holdings'
ws['A5'] = '案件名'
ws['B5'] = 'Project Falcon'
ws['A6'] = '契約番号'
ws['B6'] = 'CUST-2026-001'
wb.save(OUT / 'sample.xlsx')
print('created', OUT)
