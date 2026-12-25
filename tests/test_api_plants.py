"""POST /api/identify, the plant page, the disease search, /health and the documentation, with a
fake gate and model and a small knowledge base."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import tempfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from starlette.formparsers import MultiPartParser

from backend.app.main import HideQuery, create_app
from backend.app.plant.flow import PHOTO_PRIVACY, PlantService
from backend.app.plant.gate import GateResult
from backend.app.plant.lookup import PlantLookup
from backend.app.rag import safety as S
from backend.app.services import Services
from backend.app.settings import Settings
from backend.app.uploads import body_limit
from tests.rag_fixtures import mini_pipeline

#: amounts and dose field names that must never leave these endpoints
DOSE_KEYS = {"dose", "doses", "dose_text", "anupana", "posology"}
AMOUNT = re.compile(r"\d+\s*-?\s*(mg|gm?|ml|tsf|tsp)\b", re.I)
PROBS = [{"species": "Terminalia chebula", "prob": 0.99, "similarity": 0.8}]


class Fakes:
    """Gate, preprocessor and model that answer what the test sets."""

    class_names = ["Terminalia chebula", "Unrecorded species"]
    info = {"run": "r", "backbone": "b", "variant": "aug", "seed": 1, "best_epoch": 2,
            "img_size": 224}
    run_key = "key1"
    mismatches: list[str] = []

    def __init__(self) -> None:
        self.decision, self.species, self.fail = "leaf", "Terminalia chebula", False

    def gate(self, image):
        return GateResult(self.decision, {"leaf": 0.9, "plant": 0.05, "other": 0.05})

    def preprocess(self, image):
        if self.fail:
            raise OSError("no mask model")
        return image, {"status": "ok", "reason": ""}

    def predict(self, image, top_k=3):
        known = self.species is not None
        return {"known": known, "species": self.species, "score": 0.99 if known else 0.5,
                "score_type": "max_softmax", "threshold": 0.94, "top_k": PROBS}


def photo(size=(100, 100), fmt="JPEG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (30, 120, 30)).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def setup(tmp_path):
    pipe = mini_pipeline(tmp_path, show_model_text=False)
    fakes = Fakes()
    pre = type("Pre", (), {"__call__": lambda self, image: fakes.preprocess(image),
                           "run_key": "key1", "mismatches": []})()
    services = Services(Settings(max_upload_mb=0.05), kb=pipe.kb, remedy=pipe,
                        lookup=PlantLookup(pipe.kb, allow_unreviewed=True),
                        plants=PlantService(fakes.gate, pre, fakes))
    with TestClient(create_app(services)) as client:
        yield client, fakes


def identify(client, data=None, lang="en"):
    return client.post("/api/identify", data={"lang": lang},
                       files={"file": ("leaf.jpg", photo() if data is None else data)})


def no_dose(body) -> None:
    def walk(value):
        if isinstance(value, dict):
            assert not DOSE_KEYS & set(value), value.keys()
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)
        elif isinstance(value, str):
            assert not AMOUNT.search(value), value

    walk(body)


def test_an_identified_leaf_comes_with_its_record_and_no_dose(setup):
    client, _ = setup
    body = identify(client).json()
    assert body["status"] == "identified" and body["species"] == "Terminalia chebula"
    assert body["plant"]["id"] == "P0001" and not body["no_record"] and body["disclaimer"]
    assert body["model"]["preprocess_run_key"] == "key1" and body["threshold"] == 0.94
    assert body["plant"]["traditional_uses"][0]["source_ref"]
    no_dose(body)


def test_the_other_replies(setup):
    client, fakes = setup
    fakes.species = None
    unknown = identify(client, lang="bn").json()
    assert unknown["status"] == "unknown_plant" and unknown["species"] is None
    assert unknown["plant"] is None and "২টি" in unknown["message"]
    # no species is named, not even as a candidate
    assert unknown["top_k"] == [] and unknown["warnings"] == []
    assert "Terminalia" not in json.dumps(unknown, ensure_ascii=False)
    fakes.species = "Unrecorded species"
    assert identify(client).json()["no_record"]
    fakes.decision = "whole_plant"
    assert identify(client).json()["status"] == "close_photo"
    fakes.decision = "not_leaf"
    body = identify(client).json()
    assert body["status"] == "not_leaf" and body["message"] and body["top_k"] == []


@pytest.mark.parametrize(("data", "status", "code"), [
    (b"not an image", 415, "unsupported_image"),
    (photo(fmt="BMP"), 415, "unsupported_image"),
    (photo((40, 200)), 422, "image_dimensions"),
    (b"\xff" * 60_000, 413, "file_too_large"),
], ids=["text", "bmp", "narrow", "large"])
def test_bad_uploads(setup, data, status, code):
    client, _ = setup
    r = identify(client, data)
    assert r.status_code == status and r.json()["error"]["code"] == code


def test_a_multi_picture_phone_jpeg_is_accepted(setup):
    client, _ = setup
    buffer = io.BytesIO()
    frames = [Image.new("RGB", (100, 100), c) for c in ((30, 120, 30), (0, 0, 0))]
    frames[0].save(buffer, format="MPO", save_all=True, append_images=frames[1:])
    assert identify(client, buffer.getvalue()).status_code == 200


def test_a_failure_in_the_model_path_is_a_503(setup):
    client, fakes = setup
    fakes.fail = True
    r = identify(client)
    assert r.status_code == 503 and r.json()["disclaimer"] and "mask" not in r.text


def test_the_plant_page(setup):
    client, _ = setup
    body = client.get("/api/plants/P0001", params={"lang": "bn"}).json()
    assert body["scientific_name"] == "Terminalia chebula" and body["source_refs"]
    assert body["contraindications"] == []  # empty, never "none"
    assert body["disclaimer"] and body["uses_withheld_note"] is None
    no_dose(body)
    hazard = client.get("/api/plants/P0002").json()  # Abrus precatorius is on the hazard list
    assert hazard["warnings"] and hazard["traditional_uses"] == [] and hazard["uses_withheld"]
    assert any("toxic" in w for w in hazard["warnings"]) and hazard["uses_withheld_note"]
    assert client.get("/api/plants/P9999").status_code == 404


def test_the_disease_search_names_conditions_and_no_remedy(setup):
    client, _ = setup
    body = client.get("/api/diseases/search", params={"q": "constipation"}).json()
    assert body["matches"][0]["name"] == "Constipation" and body["disclaimer"]
    assert set(body) == {"matches", "messages", "disclaimer"}
    assert body["messages"] == [S.IF_UNSURE["en"]]
    flagged = client.get("/api/diseases/search", params={"q": "Grahani disorder"}).json()
    assert flagged["matches"][0]["red_flag"] and flagged["messages"][0] == S.SEE_DOCTOR["en"]
    pain = client.get("/api/diseases/search", params={"q": "chest pain"}).json()
    assert pain["messages"][0] == S.SEE_DOCTOR["en"]
    assert any("999" in m for m in pain["messages"])
    assert client.get("/api/diseases/search", params={"q": ""}).status_code == 422
    assert client.get("/api/diseases/search", params={"q": "a" * 101}).status_code == 422


def test_health_and_a_missing_part(setup, tmp_path):
    client, _ = setup
    body = client.get("/health").json()
    assert body["parts"] == {"kb": True, "remedy": True, "lookup": True, "gate": True,
                             "preprocessing": True, "model": True}
    assert body["preprocess_run_key"] == "key1" and body["kb_fingerprint"] == "mini"
    empty = Services(Settings(gate_config=tmp_path / "gate.yaml"), parts={"gate": False},
                     failed={"gate": "NotFrozenError"})
    with TestClient(create_app(empty)) as bare:
        state = bare.get("/health").json()
        assert state["status"] == "degraded" and not state["gate_frozen"]
        assert state["failed"] == {"gate": "NotFrozenError"}
        assert identify(bare).status_code == 503
        assert bare.get("/api/plants/P0001").status_code == 503
        assert bare.get("/api/diseases/search", params={"q": "x"}).status_code == 503


def assert_advice(response, lang=None):
    body = response.json()
    for x in (lang,) if lang else ("en", "bn"):
        assert S.DISCLAIMER[x] in body["disclaimer"] and S.IF_UNSURE[x] in body["emergency"], body
    if lang:
        other = "bn" if lang == "en" else "en"
        assert S.DISCLAIMER[other] not in body["disclaimer"]


@pytest.mark.parametrize("lang", ["en", "bn"])
def test_every_error_carries_the_disclaimer_and_the_emergency_line(setup, lang):
    client, fakes = setup
    get = client.get
    assert_advice(get("/api/plants/P9999", params={"lang": lang}), lang)
    assert_advice(get("/api/diseases/search", params={"q": " ", "lang": lang}), lang)
    assert_advice(identify(client, b"not an image", lang=lang), lang)
    assert_advice(client.post("/api/identify", data={"lang": lang},
                              files=[("file", ("a.jpg", photo())), ("file", ("b.jpg", photo()))]),
                  lang)
    fakes.fail = True
    broken = identify(client, lang=lang)
    assert broken.status_code == 503
    assert_advice(broken, lang)


def test_errors_of_an_unread_request_carry_both_languages(setup):
    client, _ = setup
    for response in (client.get("/api/diseases/search", params={"q": "a" * 101}),
                     client.get("/api/plants/" + "P" * 21),
                     client.get("/api/nothing"),
                     client.delete("/api/plants/P0001"),
                     identify(client, b"x" * 500_000)):
        assert response.status_code >= 400
        assert_advice(response)


def test_every_route_is_documented(setup):
    client, _ = setup
    schema = client.get("/openapi.json").json()
    paths = {"/api/remedy", "/api/remedy/checklist", "/api/identify", "/api/plants/{plant_id}",
             "/api/diseases/search", "/health"}
    assert paths <= set(schema["paths"])
    for path, methods in schema["paths"].items():
        for operation in methods.values():
            assert operation["summary"] and operation.get("description"), path
            ok = operation["responses"]["200"]["content"]["application/json"]["schema"]
            assert "$ref" in json.dumps(ok), path


def test_the_access_log_loses_the_query_string():
    record = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, "%s %s %s %s %s",
                               ("h", "GET", "/api/diseases/search?q=private", "1.1", 200), None)
    assert HideQuery().filter(record) and "private" not in record.getMessage()


def test_two_photos_are_refused_and_none_is_looked_at(setup):
    client, fakes = setup
    seen = []
    real = fakes.gate
    client.app.state.services.plants.gate = lambda image: seen.append(1) or real(image)
    for second in ("file", "file2"):  # a repeated field, or another one
        reply = client.post("/api/identify", data={"lang": "bn"},
                            files=[("file", ("a.jpg", photo())), (second, ("b.jpg", photo()))])
        assert reply.status_code == 422
        error = reply.json()["error"]
        assert error["code"] == "too_many_images" and "একটি পাতার ছবি" in error["message_bn"]
    assert not seen
    assert identify(client).status_code == 200 and seen == [1]


def test_the_reply_and_the_form_say_what_happens_to_the_photo(setup):
    client, _ = setup
    assert identify(client).json()["privacy_notice"] == PHOTO_PRIVACY["en"]
    assert identify(client, lang="bn").json()["privacy_notice"] == PHOTO_PRIVACY["bn"]
    form = client.get("/api/remedy/checklist", params={"lang": "bn"}).json()
    assert form["photo_privacy_notice"] == PHOTO_PRIVACY["bn"]


def test_a_photo_is_never_written_to_disk_or_logged(setup, tmp_path, monkeypatch, caplog):
    client, _ = setup
    old = client.app.state.services
    app = create_app(Services(Settings(max_upload_mb=5), kb=old.kb, remedy=old.remedy,
                              lookup=old.lookup, plants=old.plants))
    work, temp = tmp_path / "work", tmp_path / "temp"
    work.mkdir()
    temp.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    rolled = []
    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", lambda self: rolled.append(1))
    noisy = io.BytesIO()
    Image.frombytes("RGB", (900, 900), os.urandom(900 * 900 * 3)).save(noisy, format="PNG")
    assert len(noisy.getvalue()) > 2 * 1024 * 1024  # over the parser's own 1 MB spool limit
    with TestClient(app) as big, caplog.at_level(logging.DEBUG):
        reply = big.post("/api/identify", files={"file": ("secretname.png", noisy.getvalue())})
    assert reply.status_code == 200
    assert not rolled and not list(work.iterdir()) and not list(temp.iterdir())
    assert "secretname" not in caplog.text


def test_a_request_over_the_body_limit_is_refused_before_it_is_parsed(setup):
    client, _ = setup  # max_upload_mb=0.05: the whole request may be three times that
    reply = identify(client, data=b"x" * (body_limit(0.05) + 1))
    assert reply.status_code == 413 and reply.json()["error"]["code"] == "file_too_large"


def test_the_app_keeps_uploads_in_memory():
    create_app(Services(Settings()))
    assert MultiPartParser.spool_max_size == body_limit(Settings().max_upload_mb)
