# 1) base
pip install -r requirements.txt

# 2) install paddleocr without pdf deps
pip install --no-deps "paddleocr==2.7.0.3"

# # 3) quick sanity
# python - <<'PY'
# from paddleocr import PaddleOCR
# PaddleOCR(use_angle_cls=True, lang='en', show_log=False, use_gpu=False)
# print("OK: OCR ready")
# PY
