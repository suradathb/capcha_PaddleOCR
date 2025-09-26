# CAPTCHA OCR Service (PaddleOCR + FastAPI)

---

## 📌 Overview (ภาพรวม)
**EN:**  
This service uses **PaddleOCR** with custom preprocessing to read CAPTCHA images. It provides an API (FastAPI) for uploading images or URLs, running OCR, and returning recognized text with a confidence percent score.  

**TH:**  
ระบบนี้ใช้ **PaddleOCR** ร่วมกับการทำ **Preprocessing** (เช่น ลบ Noise, ปรับคมชัด, จัดแนว) เพื่ออ่านข้อความจากภาพ CAPTCHA โดยมี API (ผ่าน FastAPI) สำหรับอัปโหลดภาพหรือส่ง URL แล้ว OCR จะประมวลผลและคืนค่าข้อความพร้อม **เปอร์เซ็นต์ความมั่นใจ (confidence)**

---

## ⚙️ How It Works (การทำงานของระบบ)

### 1. Input (ข้อมูลนำเข้า)
- **EN:** Receive image from upload or URL  
- **TH:** รับภาพเข้ามา (ทั้งไฟล์อัปโหลดหรือ URL)  

### 2. Preprocessing (การประมวลผลเบื้องต้น)
- Convert to grayscale → แปลงเป็นขาวดำ  
- Noise removal & thresholding → ลบจุดรบกวน/ปรับ Threshold  
- Morphological ops (open/close) → ทำ Morphological ปรับรูป  
- Deskew (align text) → จัดข้อความให้ตรง  
- Resize → ปรับขนาดให้เข้ากับโมเดล  

👉 **EN:** Makes text clearer for OCR  
👉 **TH:** เพื่อทำให้ข้อความอ่านง่ายขึ้นสำหรับโมเดล OCR  

### 3. Text Detection (การตรวจจับข้อความ)
- **EN:** DBNet (or similar) detects bounding boxes of text regions  
- **TH:** โมเดลตรวจจับขอบเขตข้อความ (bounding boxes)  

### 4. Text Recognition (การรู้จำข้อความ)
- **EN:** Recognizer (CRNN/Transformer) decodes cropped boxes into text  
- **TH:** ตัวรู้จำข้อความจะแปลงภาพแต่ละกล่องออกมาเป็นข้อความ  

### 5. Postprocessing (การประมวลผลหลัง)
- Merge detected boxes → รวมข้อความ  
- Apply regex/dictionary → ตรวจสอบกฎหรือตัวอักษรที่ถูกต้อง  
- Clean invalid chars → ลบตัวอักษรที่ไม่เกี่ยวข้อง  

### 6. Confidence Scoring (เปอร์เซ็นต์ความมั่นใจ)
- **EN:** Each character has a probability; final percent = product (or geometric mean) of probs  
- **TH:** ค่าความมั่นใจคิดจาก **ความน่าจะเป็นของแต่ละตัวอักษร** แล้วเฉลี่ยออกมาเป็นเปอร์เซ็นต์  
```python
avg_log = mean(log(p1, p2, ..., pN))
score = exp(avg_log)
percent = score * 100

### document All Model

https://www.paddleocr.ai/main/en/version3.x/installation.html