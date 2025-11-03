import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM
from django.conf import settings

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Use BFloat16 on GPU for better compatibility, Float32 on CPU
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32
MODEL_DIR = getattr(settings, "MODEL_DIR", None)


class _Runtime:
    _inst = None

    def __new__(cls):
        if cls._inst is None:
            cls._inst = super().__new__(cls)
            cls._inst._init()
        return cls._inst

    def _init(self):
        print(f"Using device: {DEVICE}")

        # Enable GPU optimizations
        if DEVICE == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")

        # Load processor
        self.processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
        if hasattr(self.processor, "video_processor"):
            self.processor.video_processor = None

        # Detect flash attention availability
        attn_impl = "sdpa"  # default to SDPA
        if DEVICE == "cuda":
            try:
                import flash_attn  # noqa: F401
                attn_impl = "flash_attention_2"
                print("Flash Attention 2 available, using it")
            except ImportError:
                print("Flash Attention 2 not available, using SDPA")

        # Load model with BFloat16 on GPU
        print(f"Loading model with dtype={DTYPE}, attn_implementation={attn_impl}...")
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR,
            trust_remote_code=True,
            torch_dtype=DTYPE,
            attn_implementation=attn_impl,
        )

        self.model.to(DEVICE)
        self.model.eval()

        # Optimize memory layout for GPU
        if DEVICE == "cuda":
            self.model = self.model.to(memory_format=torch.channels_last)

        # Fix generation_config ids safely
        gc = self.model.generation_config
        tok = getattr(self.processor, "tokenizer", None)

        def _as_int(x, fb=None):
            if x is None:
                x = fb
            if isinstance(x, (list, tuple)):
                x = x[0]
            return int(x) if x is not None else None

        gc.eos_token_id = _as_int(getattr(gc, "eos_token_id", None), getattr(tok, "eos_token_id", None))
        gc.pad_token_id = _as_int(getattr(gc, "pad_token_id", None), getattr(tok, "pad_token_id", None) or gc.eos_token_id)
        gc.bos_token_id = _as_int(getattr(gc, "bos_token_id", None), getattr(tok, "bos_token_id", None))

        # Store model dtype for input conversion
        self.model_dtype = next(self.model.parameters()).dtype
        print(f"Model loaded successfully with dtype: {self.model_dtype}")

    @torch.inference_mode()
    def run(self, image: Image.Image, prompt: str, max_new_tokens: int) -> str:
        # Use chat template
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }]
        prompt_txt = self.processor.apply_chat_template(messages, add_generation_prompt=True)

        # Preprocess
        inputs = self.processor(images=[image], text=[prompt_txt], return_tensors="pt")

        # Handle pixel_values specially
        if "pixel_values" in inputs:
            pv = inputs["pixel_values"]

            # Add batch dim if needed (some processors return 3D)
            if pv.ndim == 3:
                pv = pv.unsqueeze(0)  # (1, C, H, W)

            # Convert to model dtype
            pv = pv.to(self.model_dtype)

            # Pin memory for faster CPU->GPU transfer
            if DEVICE == "cuda" and pv.device.type == "cpu":
                pv = pv.pin_memory()

            inputs["pixel_values"] = pv.to(DEVICE, non_blocking=True)

        # Convert all other tensors to correct device/dtype
        for k, v in list(inputs.items()):
            if k == "pixel_values":
                continue  # Already handled above

            if torch.is_tensor(v):
                # Pin memory for faster transfer
                if DEVICE == "cuda" and v.device.type == "cpu":
                    v = v.pin_memory()

                # Convert dtype only for floating point tensors
                if v.dtype.is_floating_point:
                    inputs[k] = v.to(device=DEVICE, dtype=self.model_dtype, non_blocking=True)
                else:
                    inputs[k] = v.to(DEVICE, non_blocking=True)

        # Generate with autocast for mixed precision
        gen_kwargs = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
            "use_cache": True,
        }

        if DEVICE == "cuda":
            with torch.autocast(device_type="cuda", dtype=self.model_dtype):
                out = self.model.generate(**inputs, **gen_kwargs)
        else:
            out = self.model.generate(**inputs, **gen_kwargs)

        # Decode
        text = self.processor.batch_decode(out, skip_special_tokens=True)[0]
        return text


def get_runtime():
    return _Runtime()
