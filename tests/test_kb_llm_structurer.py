"""Tests for backend/app/llm.py and kb/extract/llm_structurer.py (no network, fake clients)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.app import llm
from backend.app.llm import LLMConfigError, LLMResult, OpenAIClient
from kb.extract.llm_structurer import (
    SYSTEM_PROMPT,
    MedicineRow,
    PageRows,
    check_value,
    estimate_tokens,
    structure_page,
)

PAGE = """Table 2.5: Medicines at level 3 for Vatadhika Tamaka Swasa
Drugs  Dosage form  Dose  Time of administration  Duration  Anupana
Prabhakra Vati54   Vati   750 mg   Twice daily   One month
Sitopaladi Churna55  Powder  3 to
6 g   Twice daily  15 days  With honey
"""


def row(**kw: str | None) -> MedicineRow:
    """A MedicineRow with every optional field None unless given."""
    base = {f: None for f in MedicineRow.model_fields}
    base.update(kw)
    return MedicineRow(**base)


class FakeLLM:
    """Returns fixed rows and counts calls."""

    model = "fake-model"

    def __init__(self, rows: list[MedicineRow]) -> None:
        self.rows = rows
        self.calls = 0
        self.last: dict = {}

    def structured(self, *, system, schema, text=None, images=None):
        self.calls += 1
        self.last = {"system": system, "text": text, "images": images}
        parsed = schema(rows=self.rows)
        return LLMResult(parsed=parsed, raw_json=parsed.model_dump_json(), model=self.model,
                         input_tokens=100, output_tokens=50)


def test_prompt_forbids_adding_knowledge() -> None:
    p = SYSTEM_PROMPT.lower()
    assert "never add anything that is not printed on this page" in p
    assert "from your own knowledge" in p and "use null" in p


def test_check_value_exact_footnote_and_split_cells() -> None:
    assert check_value("750 mg", PAGE)[0] == "exact"
    assert check_value("Prabhakra Vati", PAGE)[0] == "exact"  # footnote 54 stripped
    assert check_value("3 to 6 g", PAGE)[0] == "exact"  # cell wrapped over two lines
    assert check_value("Sitopaladi Churna", PAGE)[0] == "exact"


def test_check_value_rejects_invented_content() -> None:
    status, detail = check_value("1-2 g", PAGE)
    assert status == "rejected" and "numbers" in detail
    status, detail = check_value("With warm milk", PAGE)
    assert status == "rejected" and "milk" in detail


def test_fuzzy_only_for_ocr_words_never_numbers() -> None:
    ocr = "Jostimodhu (Glycirrhiza glabra) roots 3-6 gm bd/tds for 1-2 months"
    assert check_value("Jostimodhu (Glycyrrhiza glabra)", ocr)[0] == "rejected"
    assert check_value("Jostimodhu (Glycyrrhiza glabra)", ocr, fuzzy=True)[0] == "fuzzy"
    assert check_value("3-8 gm bd", ocr, fuzzy=True)[0] == "rejected"


def test_structure_page_drops_rows_with_added_facts(tmp_path: Path) -> None:
    good = row(drug="Prabhakra Vati", dosage_form="Vati", dose="750 mg", time="Twice daily",
               duration="One month")
    invented = row(drug="Sitopaladi Churna", dose="3 to 6 g", anupana="With ghee")
    fake = FakeLLM([good, invented])
    res = structure_page(fake, text=PAGE, image=None, reference_text=PAGE,
                         cache_dir=tmp_path)
    assert [r.drug for r, _ in res.accepted] == ["Prabhakra Vati"]
    assert [r.drug for r, _ in res.rejected] == ["Sitopaladi Churna"]
    bad = [c for c in res.rejected[0][1] if c.status == "rejected"]
    assert [c.field for c in bad] == ["anupana"]
    assert "Page text layer" in fake.last["text"] and fake.last["system"] == SYSTEM_PROMPT


def test_structure_page_uses_cache(tmp_path: Path) -> None:
    fake = FakeLLM([row(drug="Prabhakra Vati", dose="750 mg")])
    first = structure_page(fake, text=PAGE, image=None, reference_text=PAGE, cache_dir=tmp_path)
    second = structure_page(fake, text=PAGE, image=None, reference_text=PAGE,
                            cache_dir=tmp_path)
    assert fake.calls == 1 and not first.cached and second.cached
    assert second.raw_json == first.raw_json and len(second.accepted) == 1


def test_structure_page_image_mode(tmp_path: Path) -> None:
    fake = FakeLLM([row(drug="Gulonch", dose="3-6 gm bd/tds")])
    ocr = "2.Gulonch (Tinospora cordifolia)- stems 3-6 gm bd/tds for 1-2 months"
    res = structure_page(fake, text=None, image=b"png", reference_text=ocr,
                         cache_dir=tmp_path, fuzzy=True)
    assert fake.last["images"] == [b"png"] and len(res.accepted) == 1


def test_estimate_tokens() -> None:
    est = estimate_tokens(["x" * 4000], n_images=2)
    assert est["pages"] == 3 and est["input_tokens"] > 1000 + 3200


def test_openai_client_builds_request() -> None:
    captured: dict = {}

    def parse(**kw):
        captured.update(kw)
        parsed = kw["text_format"](rows=[])
        usage = SimpleNamespace(input_tokens=7, output_tokens=3)
        return SimpleNamespace(output_parsed=parsed, usage=usage)

    inner = SimpleNamespace(responses=SimpleNamespace(parse=parse))
    client = OpenAIClient("some-model", client=inner)
    res = client.structured(system="S", schema=PageRows, text="T", images=[b"\x89PNG"])
    assert res.input_tokens == 7 and res.parsed.rows == []
    content = captured["input"][0]["content"]
    assert content[0]["type"] == "input_image"
    assert content[0]["image_url"].startswith("data:image/png;base64,")
    assert content[1] == {"type": "input_text", "text": "T"}
    assert captured["instructions"] == "S" and captured["model"] == "some-model"


def test_openai_client_refusal() -> None:
    inner = SimpleNamespace(responses=SimpleNamespace(
        parse=lambda **kw: SimpleNamespace(output_parsed=None, usage=None)))
    with pytest.raises(llm.LLMRefusal):
        OpenAIClient("m", client=inner).structured(system="S", schema=PageRows, text="T")


def test_from_env_requires_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("LLM_PROVIDER", "LLM_MODEL", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(LLMConfigError):
        llm.from_env(dotenv=tmp_path / "missing.env")
    env = tmp_path / ".env"
    env.write_text("LLM_PROVIDER=openai\nLLM_MODEL=m\n", encoding="utf-8")
    with pytest.raises(LLMConfigError, match="OPENAI_API_KEY"):
        llm.from_env(dotenv=env)
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(LLMConfigError, match="unsupported"):
        llm.from_env(dotenv=None)
