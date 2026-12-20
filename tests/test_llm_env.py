"""The `.env` loader, on made-up files (never the real `.env`)."""

import os

from backend.app.llm import load_dotenv


def test_an_empty_entry_does_not_hide_a_filled_one(tmp_path, monkeypatch):
    for name in ("DEMO_KEY", "DEMO_BLANK"):
        monkeypatch.setenv(name, "x")
        monkeypatch.delenv(name)
    env = tmp_path / "demo.env"
    env.write_text("DEMO_KEY=\nDEMO_BLANK=   # to fill\nDEMO_KEY=made-up\n", encoding="utf-8")
    load_dotenv(env)
    assert os.environ["DEMO_KEY"] == "made-up"
    assert "DEMO_BLANK" not in os.environ


def test_an_existing_variable_still_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_KEY", "from-shell")
    env = tmp_path / "demo.env"
    env.write_text("DEMO_KEY=from-file\n", encoding="utf-8")
    load_dotenv(env)
    assert os.environ["DEMO_KEY"] == "from-shell"


def test_a_byte_order_mark_does_not_spoil_the_first_name(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_KEY", "x")
    monkeypatch.delenv("DEMO_KEY")
    env = tmp_path / "demo.env"
    env.write_text("DEMO_KEY=made-up\n", encoding="utf-8-sig")
    load_dotenv(env)
    assert os.environ["DEMO_KEY"] == "made-up"
