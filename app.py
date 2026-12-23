"""Local web app for generating images. Run: python app.py"""
import json
import logging
import random
import re
import threading
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

import safety
from engine import SAMPLERS, Cancelled, Engine, EngineError

ROOT = Path(__file__).parent
PORT = 7860
SIZES = ["1024x1024", "832x1216", "1216x832", "896x1152", "1152x896", "768x1344", "1344x768"]
MAX_SEED = 2**32 - 1
NAME = re.compile(r"[\w-]+\.png")
log = logging.getLogger("uvicorn.error")


class Settings(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    negative: str = Field("", max_length=4000)
    model: str
    size: Literal[tuple(SIZES)] = SIZES[0]
    sampler: Literal[SAMPLERS] = SAMPLERS[0]
    steps: int = Field(30, ge=1, le=100)
    guidance: float = Field(6.0, ge=1, le=20)
    seed: int | None = Field(None, ge=0, le=MAX_SEED)
    count: int = Field(1, ge=1, le=20)


class Jobs:
    """Runs one job at a time on a background thread and tracks its progress."""

    def __init__(self, engine: Engine, outputs: Path):
        self.engine, self.outputs = engine, outputs
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.state = {"running": False, "message": "", "error": "", "warning": "", "progress": 0.0, "done": 0}

    def start(self, s: Settings) -> bool:
        with self.lock:
            if self.state["running"]:
                return False
            self.cancel.clear()
            self.state = {"running": True, "message": "Loading model…", "error": "", "warning": "",
                          "progress": 0.0, "done": 0}
        threading.Thread(target=self._run, args=(s,), daemon=True).start()
        return True

    def _run(self, s: Settings):
        st = self.state
        try:
            self.engine.load(s.model)
            if over := self.engine.token_overflow(s.prompt):
                st["warning"] = f"Prompt is too long: the last {over} tokens were ignored."
            width, height = map(int, s.size.split("x"))
            first = random.randint(0, MAX_SEED) if s.seed is None else s.seed
            for i in range(s.count):
                if self.cancel.is_set():
                    raise Cancelled
                st["message"] = f"Image {i + 1} of {s.count}"
                meta = {**s.model_dump(exclude={"count"}), "seed": (first + i) % (MAX_SEED + 1)}

                def on_step(n, i=i):
                    st["progress"] = (i + n / s.steps) / s.count

                image = self.engine.generate({**meta, "width": width, "height": height},
                                             on_step, self.cancel.is_set)
                self._save(image, meta)
                st["done"] = i + 1
            st["message"] = "Done"
        except Cancelled:
            st["message"] = "Cancelled"
        except EngineError as e:
            st["error"] = str(e)
        except Exception as e:
            log.exception("Generation failed")
            st["error"] = f"{type(e).__name__}: {e}"
        finally:
            st["running"] = False

    def _save(self, image: Image.Image, meta: dict):
        info = PngInfo()
        info.add_itxt("settings", json.dumps(meta))
        name = f"{datetime.now():%Y%m%d-%H%M%S-%f}-{meta['seed']}.png"
        tmp = self.outputs / (name + ".tmp")
        image.save(tmp, "PNG", pnginfo=info)
        tmp.replace(self.outputs / name)  # the gallery never sees a half-written file


def read_settings(path: Path) -> dict:
    try:
        with Image.open(path) as im:
            return json.loads(im.info.get("settings", "{}"))
    except (OSError, ValueError):
        return {}


def create_app(engine: Engine, outputs: Path) -> FastAPI:
    outputs.mkdir(exist_ok=True)
    engine.models_dir.mkdir(exist_ok=True)
    app, jobs = FastAPI(), Jobs(engine, outputs)
    # Stops other websites from reaching this app through your browser.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    def image_path(name: str) -> Path:
        path = outputs / name
        if not NAME.fullmatch(name) or not path.is_file():
            raise HTTPException(404, "Image not found")
        return path

    @app.get("/")
    def index():
        return FileResponse(ROOT / "static" / "index.html")

    @app.get("/api/options")
    def options():
        return {"models": engine.models(), "sizes": SIZES, "samplers": SAMPLERS}

    @app.post("/api/generate", status_code=202)
    def generate(s: Settings):
        if safety.is_blocked(s.prompt):
            raise HTTPException(400, safety.MESSAGE)
        if not jobs.start(s):
            raise HTTPException(409, "Already generating")
        return jobs.state

    @app.get("/api/status")
    def status():
        return jobs.state

    @app.post("/api/cancel")
    def cancel():
        jobs.cancel.set()
        return jobs.state

    @app.get("/api/images")
    def images(offset: int = 0, limit: int = 60):
        files = sorted((p for p in outputs.glob("*.png") if NAME.fullmatch(p.name)),
                       key=lambda p: p.name, reverse=True)
        page = files[offset:offset + limit]
        return {"total": len(files),
                "images": [{"name": p.name, "settings": read_settings(p)} for p in page]}

    @app.get("/images/{name}")
    def image(name: str):
        return FileResponse(image_path(name))

    @app.delete("/api/images/{name}", status_code=204)
    def delete(name: str):
        image_path(name).unlink()

    return app


if __name__ == "__main__":
    app = create_app(Engine(ROOT / "models"), ROOT / "outputs")
    url = f"http://localhost:{PORT}"
    print(f"\n  AI Generator: {url}\n  Close this window to stop.\n")
    threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
