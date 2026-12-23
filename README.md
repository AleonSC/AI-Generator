# AI-Generator

Generate images on your own PC with SDXL models. Needs an NVIDIA card (12GB+ recommended).

## Start

1. Install [Python 3.11+](https://www.python.org/downloads/).
2. Double-click `start.bat` (Linux: `./start.sh`).

The page opens at http://localhost:7860. The first run installs about 3 GB, and the first image downloads the 7 GB SDXL model.

## Use

- **More models:** put SDXL `.safetensors` checkpoints in `models/` and refresh the page.
- **Your images:** saved in `outputs/`, with their settings inside the PNG.
- **Same image again:** use the same seed and settings.

| Setting | What it does |
|---|---|
| Avoid | Things to keep out of the image |
| Steps | More detail, but slower (25–35 is typical) |
| Guidance | How strictly to follow the prompt (5–8 is typical) |

Prompts that refer to minors are blocked, and `child, teenager, underage` is always added to "Avoid".

## Code

- `app.py`: web server and job queue
- `engine.py`: loads models, makes images
- `safety.py`: prompt check
- `static/index.html`: the page

Tests: `pip install pytest httpx`, then `python -m pytest`.
