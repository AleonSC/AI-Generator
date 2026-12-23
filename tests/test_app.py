import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1]))
import safety
from app import create_app
from engine import DEFAULT_MODEL, Cancelled, Engine, EngineError


class FakeEngine(Engine):
    delay = 0

    def load(self, name):
        if name not in self.models():
            raise EngineError(f"Model not found: {name}")

    def token_overflow(self, text):
        return 0

    def generate(self, s, on_step, cancelled):
        for i in range(s["steps"]):
            time.sleep(self.delay)
            if cancelled():
                raise Cancelled
            on_step(i + 1)
        return Image.new("RGB", (s["width"], s["height"]), "teal")


@pytest.fixture
def client(tmp_path):
    engine = FakeEngine(tmp_path / "models")
    c = TestClient(create_app(engine, tmp_path / "outputs"), base_url="http://localhost")
    c.engine, c.tmp = engine, tmp_path
    return c


def run(client, **kw):
    r = client.post("/api/generate", json={"prompt": "a lighthouse", "model": DEFAULT_MODEL, "steps": 2, **kw})
    assert r.status_code == 202, r.text
    for _ in range(500):
        s = client.get("/api/status").json()
        if not s["running"]:
            return s
        time.sleep(0.01)
    raise AssertionError("job never finished")


def test_generate_saves_images_with_settings(client):
    s = run(client, seed=7, count=3, size="832x1216", negative="blurry", prompt="café ☕")
    assert (s["done"], s["progress"], s["error"]) == (3, 1.0, "")
    data = client.get("/api/images").json()
    assert data["total"] == 3
    assert [i["settings"]["seed"] for i in data["images"]] == [9, 8, 7]  # newest first
    assert data["images"][0]["settings"]["prompt"] == "café ☕"
    r = client.get("/images/" + data["images"][0]["name"])
    assert r.headers["content-type"] == "image/png"


def test_seed_wraps_and_random_seed_is_recorded(client):
    run(client, seed=2**32 - 1, count=2)
    assert client.get("/api/images").json()["images"][0]["settings"]["seed"] == 0
    run(client)
    assert client.get("/api/images").json()["images"][0]["settings"]["seed"] is not None


def test_one_job_at_a_time_and_cancel(client):
    client.engine.delay = 0.02
    body = {"prompt": "x", "model": DEFAULT_MODEL, "steps": 100}
    assert client.post("/api/generate", json=body).status_code == 202
    assert client.post("/api/generate", json=body).status_code == 409
    client.post("/api/cancel")
    time.sleep(0.3)
    s = client.get("/api/status").json()
    assert not s["running"] and s["message"] == "Cancelled"
    assert client.get("/api/images").json()["total"] == 0


@pytest.mark.parametrize("bad", [{"prompt": ""}, {"size": "9999x9999"}, {"steps": 0}, {"count": 21}, {"seed": -1}])
def test_bad_settings_are_rejected(client, bad):
    assert client.post("/api/generate", json={"prompt": "x", "model": DEFAULT_MODEL, **bad}).status_code == 422


def test_unknown_model_reports_error(client):
    assert "Model not found" in run(client, model="../../secret.safetensors")["error"]


def test_delete_and_path_traversal(client):
    run(client)
    name = client.get("/api/images").json()["images"][0]["name"]
    (client.tmp / "private.png").write_bytes(b"x")
    assert client.delete("/api/images/..%2Fprivate.png").status_code == 404
    assert client.get("/images/..%2Fprivate.png").status_code == 404
    assert (client.tmp / "private.png").exists()
    assert client.delete(f"/api/images/{name}").status_code == 204
    assert client.get("/api/images").json()["total"] == 0


def test_other_hosts_are_refused(client):
    assert client.get("/api/images", headers={"host": "evil.example"}).status_code == 400


@pytest.mark.parametrize("text", ["a child", "Teen", "16 year old", "sixteen-year-old", "17yo", "aged 15",
                                  "school_girl", "under-age", "ｔｅｅｎ", "young girl", "high-school"])
def test_minors_are_blocked(client, text):
    r = client.post("/api/generate", json={"prompt": f"portrait of {text} outside", "model": DEFAULT_MODEL})
    assert r.status_code == 400


@pytest.mark.parametrize("text", ["25 year old woman", "a man aged 40", "117 year old oak", "a lighthouse",
                                  "eighteen year old whisky", "110 years old house", "canteen", "kidney beans"])
def test_ordinary_prompts_pass(text):
    assert not safety.is_blocked(text)
