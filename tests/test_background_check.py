"""Picking the photos with the most strongly coloured paper."""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from ml.tools.background_check import background_colour, pick_cases, render


def paper(rgb, leaf=(40, 140, 50)) -> Image.Image:
    arr = np.full((120, 160, 3), rgb, np.uint8)
    arr[30:90, 40:120] = leaf
    return Image.fromarray(arr)


def test_background_colour_reads_the_paper_not_the_leaf() -> None:
    hue, sat = background_colour(paper((180, 190, 240)))
    assert 220 < hue < 240 and 0.2 < sat < 0.3
    hue, _ = background_colour(paper((240, 190, 195)))       # pink, next to the 0/360 wrap
    assert hue > 340 or hue < 10


def test_pick_cases_takes_the_most_saturated_train_photos_of_that_hue(tmp_path) -> None:
    rows = []
    for name, rgb, split in [("a", (190, 198, 240), "train"), ("b", (165, 175, 240), "train"),
                             ("c", (160, 170, 240), "test"), ("d", (240, 235, 190), "train")]:
        paper(rgb).save(tmp_path / f"{name}.png")
        rows.append({"path": f"{name}.png", "species": "Cymbopogon citratus", "group": name,
                     "source": "BDMedicinalPlant", "split": split})
    got = pick_cases(pd.DataFrame(rows), 1, tmp_path)
    blue = got[got["case"].str.contains("blue")]
    assert blue["path"].tolist() == ["b.png"] and blue["matching"].tolist() == [2]
    cream = got[got["case"].str.startswith("Any species")]
    assert cream["path"].tolist() == ["d.png"]
    page = render([{"case": "x", "matching": 1, "of": 2, "bg_hue": 1.0, "bg_sat": 0.5,
                    "name": "n", "orig": "<img>", "masked": "<img>", "note": "ok",
                    "open": "<img>", "open_note": "ok"}])
    assert page.count("<img>") == 3
