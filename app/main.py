# app/main.py (เฉพาะส่วน startup/lifespan + helper)
import os, traceback
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from io import BytesIO
from PIL import Image
import numpy as np, cv2, requests

from app.services.paddle_service import PaddleService

paddle: PaddleService | None = None

def _prepare_env():
    # บังคับ cache ไปที่โฮมของผู้ใช้ (กันสิทธิ์)
    home = os.path.expanduser("~")
    os.environ.setdefault("HOME", home)
    os.environ.setdefault("XDG_CACHE_HOME", os.path.join(home, ".cache"))
    # ให้ PaddleOCR เก็บโมเดลไว้ที่นี่
    os.environ.setdefault("PADDLEOCR_HOME", os.path.join(home, ".paddleocr"))

def _try_load_paddle(lang: str = "en") -> bool:
    global paddle
    try:
        paddle = PaddleService(lang=lang)
        print("[ok] PaddleOCR loaded")
        return True
    except Exception as e:
        print("[warn] PaddleOCR not ready:", e)
        traceback.print_exc()
        paddle = None
        return False

@asynccontextmanager
async def lifespan(app: FastAPI):
    _prepare_env()
    _try_load_paddle()
    yield
    # ถ้ามี resource ใน PaddleService ที่ต้องปิด ให้จัดการที่นี่ เช่น:
    # if paddle: paddle.close()

app = FastAPI(title="Captcha/OCR API", version="3.0", lifespan=lifespan)

@app.get("/v3/health")
def v3_health():
    return {"ok": True, "paddle_ready": paddle is not None}

@app.post("/v3/ocr/reload")
def v3_reload(lang: str = "en"):
    if _try_load_paddle(lang=lang):
        return {"ok": True}
    raise HTTPException(status_code=503, detail="Reload failed — check server logs")

@app.post("/v3/ocr/upload")
def v3_ocr_upload(file: UploadFile = File(...)):
    global paddle
    if paddle is None and not _try_load_paddle():
        raise HTTPException(status_code=503, detail="OCR service not ready")

    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    img = Image.open(BytesIO(data)).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return paddle.infer_ndarray(img_bgr)

@app.post("/v3/ocr/url")
def v3_ocr_url(url: str = Query(...)):
    global paddle
    if paddle is None and not _try_load_paddle():
        raise HTTPException(status_code=503, detail="OCR service not ready")

    r = requests.get(url, timeout=15)
    if r.status_code != 200 or not r.content:
        raise HTTPException(status_code=400, detail=f"โหลดรูปไม่ได้: HTTP {r.status_code}")
    img = Image.open(BytesIO(r.content)).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return paddle.infer_ndarray(img_bgr)
