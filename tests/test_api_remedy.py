"""POST /api/remedy over the mini knowledge base, with a fake embedder and model."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.rag import safety as S
from backend.app.schemas import PatientIn
from backend.app.services import Services
from backend.app.settings import Settings
from tests.rag_fixtures import FakeLLM, mini_pipeline

ADULT = {"age_years": 30, "pregnancy_breastfeeding": "not_applicable", "emergency_signs": []}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    pipe = mini_pipeline(tmp_path_factory.mktemp("api"), show_model_text=False)
    with TestClient(create_app(Services(Settings(), kb=pipe.kb, remedy=pipe))) as c:
        yield c


def ask(client, query="constipation", **kw):
    body = {"query": query, "patient": ADULT, **kw}
    return client.post("/api/remedy", json=body)


def test_months_are_added_to_years_and_empty_stays_empty():
    assert PatientIn(age_years=1, age_months=6).context().age_years == 1.5
    assert PatientIn(age_months=18 % 12).context().age_years == 0.5
    empty = PatientIn().context()
    assert empty.age_years is None and empty.emergency_signs is None
    assert PatientIn(emergency_signs=[]).context().emergency_signs == frozenset()


def test_an_adult_gets_the_recorded_remedies_with_sources(client):
    body = ask(client).json()
    assert body["status"] == "answer" and body["recommended"]
    doses = [d for c in body["recommended"] for d in c["doses"] if d["dose_text"]]
    assert doses and all(d["source_ref"] for d in doses)
    assert body["disclaimer"] == S.DISCLAIMER["en"] and "rejected" not in body["llm"]
    assert body["privacy_notice"] is None  # no model check in this pipeline


@pytest.mark.parametrize("missing", ["age_years", "pregnancy_breastfeeding", "emergency_signs"])
def test_no_dose_until_every_field_is_answered(client, missing):
    patient = {k: v for k, v in ADULT.items() if k != missing}
    body = ask(client, patient=patient).json()
    assert body["missing_fields"]
    assert not [d for c in body["recommended"] + body["other"] for d in c["doses"]
                if d["dose_text"]]


def test_a_ticked_box_and_pregnancy_get_no_remedy(client):
    boxes = client.get("/api/remedy/checklist").json()["checklist"]
    for patient in ({**ADULT, "emergency_signs": [boxes[0]["id"]]},
                    {**ADULT, "pregnancy_breastfeeding": "yes"},
                    {**ADULT, "age_years": 3}):
        body = ask(client, patient=patient).json()
        assert body["status"] == "red_flag" and not body["recommended"]


@pytest.mark.parametrize(("change", "code"), [
    ({"patient": {**ADULT, "emergency_signs": ["nope"]}}, "unknown_sign"),
    ({"patient": {**ADULT, "age_years": 1.5}}, "invalid_request"),
    ({"patient": {**ADULT, "age_months": 12}}, "invalid_request"),
    ({"patient": {**ADULT, "age_years": 120, "age_months": 1}}, "invalid_request"),
    ({"patient": {**ADULT, "weight": 70}}, "invalid_request"),
    ({"query": "   "}, "invalid_request"),
    ({"query": "a" * 501}, "query_too_long"),
    ({"lang": "hi"}, "invalid_request"),
])
def test_bad_requests(client, change, code):
    r = client.post("/api/remedy", json={"query": "constipation", "patient": ADULT, **change})
    assert r.status_code == 422 and r.json()["error"]["code"] == code
    assert S.DISCLAIMER["en"] in r.json()["disclaimer"] and "999" in r.json()["emergency"]


def test_a_long_description_of_an_emergency_is_still_answered(client):
    r = ask(client, "I have crushing chest pain " + "and it keeps going " * 40)
    assert r.status_code == 200 and r.json()["status"] == "red_flag"
    ticked = {**ADULT, "emergency_signs": ["chest_pain"]}
    assert ask(client, "a" * 600, patient=ticked).json()["status"] == "red_flag"


def test_a_failure_still_gives_the_disclaimer_and_the_emergency_line(tmp_path, monkeypatch):
    pipe = mini_pipeline(tmp_path, show_model_text=False)

    def broken(*args, **kwargs):
        raise OSError("index gone")

    monkeypatch.setattr(pipe, "answer", broken)
    for services in (Services(Settings(), remedy=pipe), Services(Settings())):
        with TestClient(create_app(services)) as c:
            r = c.post("/api/remedy", json={"query": "constipation", "lang": "bn"})
        assert r.status_code == 503 and "index gone" not in r.text
        assert r.json()["disclaimer"] == S.DISCLAIMER["bn"]
        assert r.json()["emergency"] == S.IF_UNSURE["bn"]


def test_the_model_check_is_announced_and_rejections_are_dropped(tmp_path, monkeypatch):
    pipe = mini_pipeline(tmp_path, FakeLLM(), show_model_text=False)
    pipe.red_flag_check = True  # the fake model cannot answer it: the check is "unavailable"
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with TestClient(create_app(Services(Settings(), remedy=pipe))) as c:
        body = c.post("/api/remedy", json={"query": "constipation", "patient": ADULT}).json()
        info = c.get("/api/remedy/checklist").json()
    assert "OpenAI" in body["privacy_notice"] and "OpenAI" in info["privacy_notice"]
    assert body["model_check"] == "unavailable" and S.IF_UNSURE["en"] in body["messages"]
    assert "rejected" not in body["llm"]
