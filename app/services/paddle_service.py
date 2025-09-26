from paddleocr import PaddleOCR

class PaddleService:
    def __init__(self, lang: str = "en"):
        self.ocr = PaddleOCR(
            use_angle_cls=True,
            lang=lang,
            # ห้ามใส่ use_gpu / show_log ในรุ่นนี้
        )

    def infer_ndarray(self, img_bgr):
        result = self.ocr.ocr(img_bgr, cls=True)
        out = []
        for line in result:
            for box, (text, conf) in line:
                out.append({
                    "text": text,
                    "conf": float(conf),
                    "percen": float(conf * 100),
                    "box": [list(map(float, pt)) for pt in box],
                })
        return {"results": out}
