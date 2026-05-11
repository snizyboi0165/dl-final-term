"""OCR tool using EasyOCR to extract text overlaid on meme images."""
import easyocr
from pathlib import Path
from PIL import Image
from typing import Optional

_reader: Optional[easyocr.Reader] = None

def _get_reader() -> easyocr.Reader:
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(['en'], gpu=True, verbose=False)
    return _reader

def extract_text(img_path: str | Path, min_confidence: float = 0.3) -> str:
    """Extract text from image using EasyOCR. Returns empty string if none found."""
    try:
        reader = _get_reader()
        results = reader.readtext(str(img_path), detail=1)
        lines = [text for (_, text, conf) in results if conf >= min_confidence]
        return ' '.join(lines).strip()
    except Exception:
        return ''
