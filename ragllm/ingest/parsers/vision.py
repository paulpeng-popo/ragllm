"""OCR（Apple Vision，透過 ocrmac）與圖片描述（Ollama 上的視覺模型）。
兩者都在本機執行；沒裝或沒開時回傳空字串，不讓匯入失敗。"""
from __future__ import annotations

import base64
import io
import json
import urllib.request

from ...config import settings

PROMPT = "用繁體中文描述這張圖：圖中的文字、標示、數字與用途，200 字以內，不要猜測看不到的內容。"


def ocr(image_bytes: bytes) -> str:
    try:
        from ocrmac import ocrmac
        from PIL import Image
    except ImportError:
        return ""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        lines = ocrmac.OCR(img, language_preference=["zh-Hant", "en-US"]).recognize()
        return "\n".join(t for t, _conf, _box in lines)
    except Exception:
        return ""


def describe(image_bytes: bytes) -> str:
    if not settings.use_vlm or len(image_bytes) < 10_000:      # 太小的圖多半是 icon
        return ""
    body = json.dumps({"model": settings.vlm_model, "prompt": PROMPT, "stream": False,
                       "images": [base64.b64encode(image_bytes).decode()],
                       "options": {"temperature": 0}}).encode()
    req = urllib.request.Request(f"{settings.ollama_url}/api/generate", body,
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read()).get("response", "").strip()
    except Exception:
        return ""
