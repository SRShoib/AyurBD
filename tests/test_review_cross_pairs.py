"""Cross-species review page: pair selection and rendering."""

import pandas as pd
from PIL import Image

from ml.tools.review_cross_pairs import render, select_pairs


def _dups(tmp_path):
    rows = []
    for i, (cross, dist) in enumerate([(True, 0), (True, 2), (True, 5), (False, 0)]):
        a, b = tmp_path / f"a{i}.jpg", tmp_path / f"b{i}.jpg"
        for p in (a, b):
            Image.new("RGB", (40, 30), "green").save(p)
        rows.append(dict(path_a=a.name, path_b=b.name, distance=dist, source_a="S1", source_b="S2",
                         species_a="X y", species_b="Z w" if cross else "X y",
                         cross_source=True, cross_species=cross, merged=not cross))
    return pd.DataFrame(rows)


def test_select_keeps_only_cross_species_within_distance(tmp_path):
    sel = select_pairs(_dups(tmp_path), 2)
    assert len(sel) == 2 and (sel["distance"] <= 2).all() and sel["cross_species"].all()
    assert list(sel["distance"]) == [0, 2]


def test_render_has_one_section_per_pair(tmp_path):
    sel = select_pairs(_dups(tmp_path), 2)
    page = render(sel, tmp_path, 2)
    assert page.count("<section") == 2 and "data:image/jpeg;base64," in page
    assert "cross_pair_decisions.csv" in page
