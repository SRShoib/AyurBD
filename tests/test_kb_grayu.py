"""Tests for kb/ingest/grayu.py on a synthetic .docx."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from kb.config import load_config
from kb.ingest.grayu import ingest_grayu, read_docx_tables
from tests.kb_fixtures import make_kb_tree

NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def _table(rows: list[list[str]]) -> str:
    def cell(t: str) -> str:
        # Split each cell over two runs to check that runs are joined.
        a, b = t[: len(t) // 2], t[len(t) // 2:]
        return f"<w:tc><w:p><w:r><w:t>{a}</w:t></w:r><w:r><w:t>{b}</w:t></w:r></w:p></w:tc>"
    trs = "".join("<w:tr>" + "".join(cell(c) for c in r) + "</w:tr>" for r in rows)
    return f"<w:tbl>{trs}</w:tbl>"


def make_docx(tables: list[list[list[str]]]) -> bytes:
    """A minimal .docx containing the given tables."""
    body = "<w:p><w:r><w:t>Supplementary Table</w:t></w:r></w:p>".join(_table(t) for t in tables)
    xml = f'<?xml version="1.0"?><w:document {NS}><w:body>{body}</w:body></w:document>'
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", xml)
    return buf.getvalue()


S1 = [["Ayurvedic Term", "Description"], ["Pandu", "Anemia"], ["Amlapitta", "Dyspepsia"]]
S2 = [["Ayurvedic Term", "DOID", "MESH ID", "SYMP ID", "Disease Node Label"],
      ["Abhishyanda", "DOID_6195; DOID_9699", "D003231; D009878", "SYMP_0000128",
       "Conjunctivitis; Ophthalmia Neonatorum"],
      ["Śūla", "", "", "SYMP_0000236", "Colicky Pain"]]
OTHER = [["source_name", "target_name"], ["Myristica", "Asthma"]]


def test_read_docx_tables_joins_runs(tmp_path: Path) -> None:
    p = tmp_path / "x.docx"
    p.write_bytes(make_docx([S1]))
    assert read_docx_tables(p) == [S1]


def test_ingest_finds_tables_by_header(tmp_path: Path) -> None:
    cfg = load_config(make_kb_tree(tmp_path, {"grayu.docx": make_docx([S1, OTHER, S2])}),
                      root=tmp_path)
    rows, stats = ingest_grayu(cfg)
    assert stats["s1_rows"] == 2 and stats["s2_rows"] == 2 and stats["s2_with_mesh"] == 1
    pandu = rows[0]
    assert pandu["terms"] == ["Pandu"] and pandu["description"] == "Anemia"
    assert pandu["ref"] == "GRAYU/S1#1"
    abhi = next(r for r in rows if r["table"] == "S2")
    assert abhi["mesh_ids"] == ["D003231", "D009878"]
    assert abhi["labels"] == ["Conjunctivitis", "Ophthalmia Neonatorum"]
    assert abhi["raw"][0] == "Abhishyanda"


def test_missing_table_is_an_error(tmp_path: Path) -> None:
    cfg = load_config(make_kb_tree(tmp_path, {"grayu.docx": make_docx([S1])}), root=tmp_path)
    with pytest.raises(ValueError, match="expected one table"):
        ingest_grayu(cfg)


def test_s1_terms_split_on_slash_and_breaks_are_spaces() -> None:
    import xml.etree.ElementTree as ET

    from kb.ingest.grayu import _cell_text, split_terms

    assert split_terms("Mootra /Mutra") == ["Mootra", "Mutra"]
    assert split_terms("Ajirna/ Ajeerna; Amajirna") == ["Ajirna", "Ajeerna", "Amajirna"]
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    tc = ET.fromstring(f'<w:tc xmlns:w="{w}"><w:p><w:r><w:t>Renal</w:t><w:br/>'
                       f'<w:t>colic</w:t><w:noBreakHyphen/><w:t>x</w:t></w:r></w:p></w:tc>')
    assert _cell_text(tc) == "Renal colic-x"
