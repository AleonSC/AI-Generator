"""Loads SDXL models and turns settings into images."""
import gc
import os
from pathlib import Path

import safety

DEFAULT_MODEL = "SDXL Base 1.0 (downloads on first use)"
DEFAULT_REPO = "stabilityai/stable-diffusion-xl-base-1.0"
SAMPLERS = ("DPM++ 2M Karras", "Euler a")


class Cancelled(Exception):
    pass


class EngineError(Exception):
    """A problem the user can fix; the message is shown in the page."""


class Engine:
    def __init__(self, models_dir: Path):
        self.models_dir = models_dir
        self.pipe = None
        self.loaded = None

    def models(self) -> list[str]:
        files = sorted(p.name for p in self.models_dir.glob("*.safetensors"))
        return [DEFAULT_MODEL, *files]

    def load(self, name: str):
        """Load a model by its name in models(); does nothing if it's already loaded."""
        if name == self.loaded:
            return
        if name not in self.models():
            raise EngineError(f"Model not found: {name}")

        import torch
        from diffusers import StableDiffusionXLPipeline

        device = os.environ.get("AIGEN_DEVICE", "cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise EngineError("PyTorch can't see an NVIDIA GPU. Update your NVIDIA driver, "
                              "then delete the .venv folder and run start again.")
        dtype = torch.float16 if device == "cuda" else torch.bfloat16

        self.unload()
        if name == DEFAULT_MODEL:
            pipe = StableDiffusionXLPipeline.from_pretrained(
                DEFAULT_REPO, dtype=dtype, variant="fp16", use_safetensors=True)
        else:
            path = self.models_dir / name
            check_sdxl(path)
            pipe = StableDiffusionXLPipeline.from_single_file(str(path), dtype=dtype)

        if device == "cuda" and torch.cuda.get_device_properties(0).total_memory < 12 * 1024**3:
            pipe.enable_model_cpu_offload()  # slower, but fits smaller cards
        else:
            pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        self.pipe, self.loaded = pipe, name

    def unload(self):
        if self.pipe is None:
            return
        import torch
        self.pipe = self.loaded = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def token_overflow(self, text: str) -> int:
        """How many tokens of the prompt the model will ignore."""
        tok = self.pipe.tokenizer
        return max(0, len(tok(text, truncation=False, verbose=False).input_ids) - tok.model_max_length)

    def generate(self, s: dict, on_step, cancelled):
        """Make one image. on_step(n) runs after each step; cancelled() is checked between steps."""
        import torch
        from diffusers import DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler

        config = self.pipe.scheduler.config
        if s["sampler"] == "Euler a":
            self.pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(config)
        else:
            self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                config, algorithm_type="dpmsolver++", use_karras_sigmas=True)

        def step(_pipe, i, _t, kwargs):
            if cancelled():
                raise Cancelled
            on_step(i + 1)
            return kwargs

        negative = ", ".join(filter(None, [safety.NEGATIVE, s["negative"].strip()]))
        try:
            return self.pipe(
                prompt=s["prompt"], negative_prompt=negative,
                width=s["width"], height=s["height"],
                num_inference_steps=s["steps"], guidance_scale=s["guidance"],
                generator=torch.Generator("cpu").manual_seed(s["seed"]),
                callback_on_step_end=step,
            ).images[0]
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise EngineError("Out of GPU memory. Close games or other GPU apps and try again.") from None


def check_sdxl(path: Path):
    """Give a clear error for LoRAs, SD 1.5, Flux and other files this app can't load."""
    from safetensors import safe_open
    key = "model.diffusion_model.label_emb.0.0.weight"
    try:
        with safe_open(str(path), framework="pt") as f:
            ok = key in f.keys() and f.get_slice(key).get_shape()[-1] == 2816
    except Exception as e:
        raise EngineError(f"{path.name} can't be read; it may be an incomplete download. ({e})") from e
    if not ok:
        raise EngineError(f"{path.name} isn't an SDXL checkpoint. This app only loads SDXL-based models.")
