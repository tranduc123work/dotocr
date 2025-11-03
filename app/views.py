import io
import time
import requests
from PIL import Image
from django.shortcuts import render
from django.conf import settings
from ninja import NinjaAPI, File
from ninja.files import UploadedFile

from .runtime import get_runtime, DEVICE, DTYPE
from .schemas import OCRQuery, OCRResp


api = NinjaAPI(title="DOTSOCR Django‑Ninja API", version="1.0.0")


@api.get("/health")
def health(request):
    return {
        "status": "ok",
        "device": DEVICE,
        "dtype": str(DTYPE),
        "model_dir": settings.MODEL_DIR
    }


@api.post("/ocr", response=OCRResp)
def ocr(request, q: OCRQuery, image: UploadedFile = File(None)):
    runtime = get_runtime()

    # Ưu tiên file upload
    pil = None
    if image is not None:
        try:
            pil = Image.open(io.BytesIO(image.read())).convert("RGB")
        except Exception as e:
            api.logger.error(f"Invalid image: {e}")
            return api.create_response(
                request,
                {"detail": f"Invalid image file: {e}"},
                status=400
            )
    else:
        if not q.image_url:
            return api.create_response(
                request,
                {"detail": "Provide 'image' file or 'image_url'"},
                status=400
            )
        try:
            r = requests.get(q.image_url, timeout=20)
            r.raise_for_status()
            pil = Image.open(io.BytesIO(r.content)).convert("RGB")
        except Exception as e:
            return api.create_response(
                request,
                {"detail": f"Failed to fetch image: {e}"},
                status=400
            )

    prompt = q.prompt or "Read all text in the image and return plain text."
    max_new_tokens = max(1, min(int(q.max_new_tokens or 1024), 4096))

    t0 = time.time()
    text = runtime.run(pil, prompt, max_new_tokens)
    dt = int((time.time() - t0) * 1000)

    return OCRResp(text=text, elapsed_ms=dt, device=DEVICE, dtype=str(DTYPE))
