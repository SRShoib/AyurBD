"""Tests for kb/extract/pdf_text.py."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from kb.config import SourceSpec
from kb.extract.pdf_text import (
    assign_printed_pages,
    extract_pdf,
    page_number_candidates,
    read_pages,
    running_lines,
)

TITLE = "Standard Treatment Guidelines in Ayurveda"


def test_candidates_standalone_running_and_page_word() -> None:
    running = {TITLE.lower()}
    assert page_number_candidates(["Text", "body", "29"], running) == {29}
    assert page_number_candidates([f"20  | {TITLE}", "body"], running) == {20}
    assert page_number_candidates(["body", f"{TITLE}   35"], running) == {35}
    assert page_number_candidates(["body", "4 | P a g e"], running) == {4}
    # A number inside ordinary text is not a page number.
    assert page_number_candidates(["Take 3 tablets daily", "body"], running) == set()


def test_running_lines_need_repetition() -> None:
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()
    pages = [[f"{TITLE} | {i}", f"{w} body text"] for i, w in enumerate(words)]
    assert running_lines(pages) == {TITLE.lower()}


def test_assign_with_front_matter_and_gaps() -> None:
    # pdf 1-4 roman front matter (no candidates), body from pdf 5 printed 1, pdf 7 blank.
    cands = [set(), set(), set(), set(), {1}, {2}, set(), {4}, {5}, {6}]
    assert assign_printed_pages(cands, window=4, min_votes=3) == [
        None, None, None, None, 1, 2, 3, 4, 5, 6]


def test_assign_switches_offset_at_section_boundary() -> None:
    # Front matter footers 1..5 (offset 0), body restarts at 1 on pdf 6 (offset -5).
    cands = [{1}, {2}, {3}, {4}, {5}, {1}, {2}, {3}, {4}, {5}, {6}, {7}]
    assert assign_printed_pages(cands, window=10, min_votes=3) == [
        1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 6, 7]


BODY = ["Amlapitta introduction", "Pandu treatment", "Kasa medicines", "", "Jwara diet",
        "Prameha yoga"]


def _pdf(path: Path) -> None:
    doc = pymupdf.open()
    for i in range(6):
        page = doc.new_page()
        if i == 3:  # an "image only" page with no text layer
            page.draw_rect(pymupdf.Rect(50, 50, 200, 200), fill=(0, 0, 0))
            continue
        page.insert_text((72, 72), BODY[i])
        page.insert_text((72, 800), f"{TITLE} | {i + 11}")
    doc.save(path)


def test_extract_pdf_writes_text_render_and_pages_csv(tmp_path: Path) -> None:
    pdf = tmp_path / "x.pdf"
    _pdf(pdf)
    out = tmp_path / "raw"
    infos = extract_pdf(SourceSpec("AYUSH_STG_2017", pdf, "pdf", None), out, ocr=False)
    assert [p.printed_page for p in infos] == [11, 12, 13, 14, 15, 16]
    assert [p.needs_ocr for p in infos] == [False, False, False, True, False, False]
    assert "Amlapitta" in (out / "p0001.txt").read_text(encoding="utf-8")
    assert (out / "p0004.png").exists() and not (out / "p0001.png").exists()
    assert infos[3].ocr_status == "skipped"
    assert read_pages(out) == infos


def test_config_offset_overrides_detection(tmp_path: Path) -> None:
    pdf = tmp_path / "x.pdf"
    _pdf(pdf)
    infos = extract_pdf(SourceSpec("BD_TG", pdf, "pdf", 1), tmp_path / "raw", ocr=False)
    assert [p.printed_page for p in infos] == [2, 3, 4, 5, 6, 7]
