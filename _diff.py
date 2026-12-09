import io

s = io.open('assets/app_v5_source.html', encoding='utf-8', errors='replace').read()
old = io.open('backup/app_v2_source_20261209_1620.html', encoding='utf-8', errors='replace').read()

print('新版', len(s), '旧版', len(old))
print()
for kw in ['拍', 'OCR', '识别', '导入', 'tesseract', '归因', '迁移', 's0f', 'FSRS',
           'BANK', 'CATS', '照片', '图片', 'canvas', 'camera', 'getUserMedia',
           'file', 'input', 'clipboard', 'paste', 'drop']:
    print(f'  {kw:14s} 新:{s.count(kw):4d}  旧:{old.count(kw):4d}')

print()
print('=== 新版的 function 列表 ===')
import re
fns = [m.group(1) for m in re.finditer(r'function\s+([a-zA-Z_$][\w$]*)\s*\(', s)]
print('  ', ', '.join(fns))

print()
print('=== 新版的 id ===')
ids = [m.group(1) for m in re.finditer(r'id="([\w-]+)"', s)]
print('  ', ', '.join(ids[:80]))
