"""Runs the real diffusers pipeline on a tiny random SDXL model (CPU, no downloads)."""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).parents[1]))
import engine as eng
from engine import Cancelled, Engine, EngineError

SETTINGS = {"prompt": "a lighthouse", "negative": "blurry", "width": 64, "height": 64,
            "steps": 3, "guidance": 5.0, "seed": 1, "sampler": eng.SAMPLERS[0]}


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    root = tmp_path_factory.mktemp("tiny")
    chars = list(bytes_to_unicode().values())
    words = chars + [c + "</w>" for c in chars] + ["<|startoftext|>", "<|endoftext|>"]
    (root / "vocab.json").write_text(json.dumps({w: i for i, w in enumerate(words)}), encoding="utf-8")
    (root / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    tok = CLIPTokenizer(str(root / "vocab.json"), str(root / "merges.txt"), model_max_length=77)

    torch.manual_seed(0)
    text = CLIPTextConfig(vocab_size=len(words), hidden_size=32, intermediate_size=37, num_attention_heads=4,
                          num_hidden_layers=3, projection_dim=32, bos_token_id=len(words) - 2,
                          eos_token_id=len(words) - 1, pad_token_id=len(words) - 1)
    unet = UNet2DConditionModel(
        block_out_channels=(32, 64), layers_per_block=1, sample_size=32, in_channels=4, out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        attention_head_dim=(2, 4), use_linear_projection=True, addition_embed_type="text_time",
        addition_time_embed_dim=8, transformer_layers_per_block=(1, 2),
        projection_class_embeddings_input_dim=80, cross_attention_dim=64)
    vae = AutoencoderKL(block_out_channels=(32, 64), down_block_types=("DownEncoderBlock2D",) * 2,
                        up_block_types=("UpDecoderBlock2D",) * 2, latent_channels=4, sample_size=64)
    StableDiffusionXLPipeline(
        vae=vae, unet=unet, text_encoder=CLIPTextModel(text), text_encoder_2=CLIPTextModelWithProjection(text),
        tokenizer=tok, tokenizer_2=tok,
        scheduler=EulerDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear"),
    ).save_pretrained(root / "model", variant="fp16")
    return root / "model"


@pytest.fixture
def engine(tiny_model, tmp_path, monkeypatch):
    monkeypatch.setenv("AIGEN_DEVICE", "cpu")
    monkeypatch.setattr(eng, "DEFAULT_REPO", str(tiny_model))
    e = Engine(tmp_path)
    e.load(eng.DEFAULT_MODEL)
    return e


@pytest.mark.parametrize("sampler", eng.SAMPLERS)
def test_generates_and_seed_is_repeatable(engine, sampler):
    s, steps = {**SETTINGS, "sampler": sampler}, []
    a = engine.generate(s, steps.append, lambda: False)
    b = engine.generate(s, lambda n: None, lambda: False)
    c = engine.generate({**s, "seed": 2}, lambda n: None, lambda: False)
    assert a.size[0] == a.size[1] and steps == [1, 2, 3]
    assert a.tobytes() == b.tobytes() != c.tobytes()


def test_cancel_stops_mid_image_and_engine_still_works(engine):
    steps = []
    with pytest.raises(Cancelled):
        engine.generate(SETTINGS, steps.append, lambda: len(steps) == 1)
    assert steps == [1]
    engine.generate(SETTINGS, steps.append, lambda: False)


def test_token_overflow(engine):
    assert engine.token_overflow("abc") == 0
    assert engine.token_overflow("x" * 100) == 25


def test_missing_gpu_and_wrong_files_give_clear_errors(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    save_file({"lora.weight": torch.zeros(1)}, tmp_path / "lora.safetensors")
    (tmp_path / "partial.safetensors").write_bytes(b"not a model")
    e = Engine(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("AIGEN_DEVICE", raising=False)
    with pytest.raises(EngineError, match="NVIDIA"):
        e.load(eng.DEFAULT_MODEL)
    monkeypatch.setenv("AIGEN_DEVICE", "cpu")
    with pytest.raises(EngineError, match="isn't an SDXL"):
        e.load("lora.safetensors")
    with pytest.raises(EngineError, match="can't be read"):
        e.load("partial.safetensors")
