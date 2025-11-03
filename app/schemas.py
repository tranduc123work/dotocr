from ninja import Schema
from typing import Optional


class OCRQuery(Schema):
    image_url: Optional[str] = None
    prompt: Optional[str] = "Read all text in the image and return plain text."
    max_new_tokens: int = 512


class OCRResp(Schema):
    text: str
    elapsed_ms: int
    device: str
    dtype: str