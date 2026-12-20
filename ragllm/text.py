"""文字正規化與 token 計數。文件與問題都用同一個 normalize，比對才一致。"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

_WS = re.compile(r"[ \t\u3000]+")


@lru_cache(maxsize=1)
def _opencc():
    try:
        import opencc
        try:
            return opencc.OpenCC("s2tw")
        except Exception:
            return opencc.OpenCC("s2tw.json")
    except Exception:
        return None


def normalize(text: str) -> str:
    """NFKC（全形轉半形）→ 簡轉繁（s2tw）→ 英文小寫 → 壓縮空白。"""
    t = unicodedata.normalize("NFKC", text)
    cc = _opencc()
    if cc is not None:
        t = cc.convert(t)
    t = t.lower()
    t = _WS.sub(" ", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf"


def lang_of(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "zh"
    r = sum(is_cjk(c) for c in letters) / len(letters)
    return "zh" if r > 0.3 else ("en" if r < 0.05 else "mixed")


class Tokenizer:
    """用 bge-m3 的 tokenizer 計數；沒裝 transformers 時用近似值（中日韓字 1、英文字 1.3）。"""

    def __init__(self, model: str | None = None):
        self._tok = None
        if model:
            try:
                from transformers import AutoTokenizer
                self._tok = AutoTokenizer.from_pretrained(model)
            except Exception:
                self._tok = None

    def count(self, text: str) -> int:
        if self._tok is not None:
            return len(self._tok.encode(text, add_special_tokens=False))
        cjk = sum(1 for c in text if is_cjk(c))
        words = len(re.findall(r"[A-Za-z0-9]+", text))
        other = sum(1 for c in text if not c.isspace() and not c.isalnum() and not is_cjk(c))
        return cjk + int(words * 1.3 + 0.5) + other // 2
