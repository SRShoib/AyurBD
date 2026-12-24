"""The gate image list, the licence filter, the picking and the review (no network)."""

from __future__ import annotations

import hashlib

import pandas as pd
import pytest

from ml.tools import gate_images as GI


def test_the_shipped_list_shares_no_class_between_dev_and_test():
    sources = GI.load_sources()
    assert GI.check_sources(sources, set()) == []
    assert "Forsythia suspensa" in GI.plan_text(sources)


def test_known_genera_and_shared_classes_are_reported():
    sources = GI.load_sources()
    sources["openimages"]["dev"]["categories"]["animals"]["classes"].append("Dog")
    problems = GI.check_sources(sources, {"fagus"})
    assert any(p.startswith("Fagus sylvatica") for p in problems)
    assert "Dog: in both dev and test" in problems


def photo(observer, code, n=1):
    return {"user": {"id": observer}, "uri": f"u{n}",
            "photos": [{"id": n, "license_code": code, "url": "http://x/square.jpg",
                        "attribution": "someone"}]}


def test_only_cc0_and_cc_by_one_per_observer():
    found = GI.inat_photos([photo(1, "cc-by", 1), photo(1, "cc0", 2), photo(2, "cc-by-nc", 3),
                            photo(3, None, 4), photo(4, "cc0", 5)], ["cc0", "cc-by"])
    assert [p["id"] for p in found] == [1, 5]
    assert found[0]["image_url"] == "http://x/large.jpg" and found[1]["licence"] == "CC0 1.0"


def test_only_observations_of_the_asked_genus():
    results = [{"taxon": {"name": "Fagus sylvatica"}}, {"taxon": {"name": "Fagopyrum"}}, {}]
    assert GI.of_genus(results, "Fagus sylvatica") == results[:1]


def test_openimages_picks_skip_plants_and_never_reuse_an_image():
    labels = pd.DataFrame({"ImageID": ["a", "a", "b", "c", "c", "d"],
                           "LabelName": ["dog", "plant", "dog", "dog", "cat", "cat"],
                           "Confidence": [1, 1, 1, 1, 1, 0]})
    names = {"dog": "Dog", "cat": "Cat", "plant": "Plant"}
    out = GI.pick_openimages(labels, names, ["Dog", "Cat"], 5, ["Plant"], set(), 1)
    assert sorted(out["Dog"]) == ["b", "c"] and out["Cat"] == []


def listed(file, source="inaturalist", sha="s", **more):
    return dict.fromkeys(GI.MANIFEST_COLUMNS, "") | {
        "file": file, "split": file.split("/")[0], "source": source, "sha256": sha,
        "set": "candidate" if source == "inaturalist" else "non_plant"} | more


def test_downloading_again_keeps_the_review():
    rows = {"test/candidates/a.jpg": listed("test/candidates/a.jpg", set="leaf", reviewed="yes")}
    GI.add_row(rows, listed("test/candidates/a.jpg"))
    assert rows["test/candidates/a.jpg"]["set"] == "leaf"
    with pytest.raises(ValueError, match="differs"):
        GI.add_row(rows, listed("test/candidates/a.jpg", sha="other"))


def test_review_decisions_fit_the_source():
    rows = {"test/a": listed("test/a"), "test/b": listed("test/b", "openimages")}
    out = GI.apply_review(rows, pd.DataFrame({"file": ["a"], "set": ["x"]}).iloc[:0])
    assert out == {"test/not_reviewed": 2}
    out = GI.apply_review(rows, pd.DataFrame({"file": ["test/a", "test/b"],
                                              "set": ["leaf", "drop"]}))
    assert out == {"test/drop": 1, "test/leaf": 1}
    for bad in ({"file": ["test/b"], "set": ["leaf"]}, {"file": ["test/a"], "set": ["non_plant"]},
                {"file": ["nope"], "set": ["drop"]}):
        with pytest.raises(ValueError):
            GI.apply_review(rows, pd.DataFrame(bad))


def test_changed_files_are_found_and_the_set_hash_follows_the_labels(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"1")
    good = {"file": "a.jpg", "set": "leaf", "sha256": hashlib.sha256(b"1").hexdigest()}
    gone = {"file": "b.jpg", "set": "leaf", "sha256": "x"}
    assert GI.changed_files([good, gone], tmp_path) == ["b.jpg"]
    assert GI.rows_sha256([good]) != GI.rows_sha256([good | {"set": "drop"}])


def test_the_manifest_round_trips_and_test_images_wait_for_the_freeze(tmp_path, monkeypatch):
    row = listed("test/candidates/a.jpg")
    GI.write_manifest({row["file"]: row}, tmp_path / "m.csv")
    assert GI.read_manifest(tmp_path / "m.csv") == {row["file"]: row}
    page = GI.review_page([row], "test")
    assert "test/candidates/a.jpg" in page and "whole_plant" in page
    monkeypatch.setattr(GI, "frozen_gate_exists", lambda: False)
    for step in ("download", "review"):
        with pytest.raises(SystemExit, match="freeze"):
            GI.main([step, "--split", "test"])


def test_every_open_images_class_has_a_category_and_the_xray_images_are_confirmed():
    sources = GI.load_sources()
    listing = GI.oi_listing(sources["openimages"]["dev"])
    assert ("xray", "X-ray", 10) in listing and ("animals", "Horse", 6) in listing
    row = listed("dev/non_plant/X_1.jpg", "openimages", category="xray", class_or_taxon="X-ray")
    assert "an X-ray or medical scan" in GI.review_page([row], "dev")
    assert GI.category_of(sources, listed("t", "openimages", class_or_taxon="Dog")) == "animals"
    assert GI.category_of(sources, listed("t", "inaturalist")) == "plant"
    old = {"a": listed("dev/non_plant/Horse_1.jpg", "openimages", class_or_taxon="Horse")}
    GI.fill_categories(sources, old)
    assert old["a"]["category"] == "animals"


def meta(short, artist="Someone", nonfree=None):
    out = {"LicenseShortName": {"value": short}, "Artist": {"value": artist}}
    if nonfree:
        out["NonFree"] = {"value": nonfree}
    return out


def test_only_cc0_public_domain_and_cc_by_are_taken_from_commons():
    for ok in ("CC0", "CC0 1.0 Universal", "Public domain", "PD-old-70", "CC BY 4.0",
               "CC BY 3.0 de"):
        assert GI.commons_licence(meta(ok)) == ok
    for bad in ("CC BY-SA 4.0", "CC BY-NC 2.0", "CC BY-ND 4.0", "GFDL", "Attribution", ""):
        assert GI.commons_licence(meta(bad)) is None
    assert GI.commons_licence(meta("CC BY 4.0", nonfree="true")) is None


def page(pid, mime="image/jpeg", **m):
    return {"pageid": pid, "title": f"File:{pid}.jpg", "imageinfo": [{
        "mime": mime, "url": "http://x/o.jpg", "thumburl": "http://x/t.jpg",
        "descriptionurl": f"http://x/{pid}", "extmetadata": meta(**({"short": "CC BY 4.0"} | m))}]}


def test_commons_files_need_a_licence_a_named_author_and_a_photo_format():
    pages = [page(3), page(2, mime="image/svg+xml"), page(1, artist="<a href='u'>Dr A</a> &amp; B"),
             page(4, short="CC BY-SA 4.0"), page(5, artist="")]
    found = GI.commons_files(pages)
    assert [f["id"] for f in found] == [1, 3]
    assert found[0]["author"] == "Dr A & B" and found[0]["image_url"] == "http://x/t.jpg"


def test_review_page_drops_a_class_that_moved_to_the_other_split():
    row = listed("dev/non_plant/Screenshot_1.jpg", "openimages", class_or_taxon="Screenshot",
                 category="documents")
    page_html = GI.review_page([row], "dev", frozenset({"Screenshot"}))
    assert 'value="drop" checked' in page_html and "moved to the test list" in page_html
    assert 'value="drop" checked' not in GI.review_page([row], "dev")


def test_wikimedia_check_may_run_before_the_freeze_but_not_a_download(monkeypatch):
    monkeypatch.setattr(GI, "frozen_gate_exists", lambda: False)
    with pytest.raises(SystemExit, match="only wikimedia"):
        GI.main(["download", "--split", "test", "--check"])
    with pytest.raises(SystemExit, match="freeze"):
        GI.main(["download", "--split", "test", "--only", "wikimedia"])


def test_review_page_has_group_buttons_that_only_fill_unsorted_images():
    sorted_ = listed("dev/non_plant/A_1.jpg", "openimages", class_or_taxon="A", reviewed="yes",
                     set="drop", category="animals")
    plain = listed("dev/non_plant/B_2.jpg", "openimages", class_or_taxon="B", category="animals")
    scan = listed("dev/non_plant/xray_c_3.jpg", "wikimedia", class_or_taxon="chest",
                  category="xray")
    leaf = listed("dev/candidates/T_4.jpg", category="natural_leaf", class_or_taxon="T")
    page_html = GI.review_page([sorted_, plain, scan, leaf], "dev")
    assert 'data-group="non_plant"' in page_html and 'data-group="xray"' in page_html
    assert 'data-group="leaf"' in page_html
    assert "setAll('non_plant','non_plant')" in page_html
    assert "setAll('xray','non_plant')" in page_html
    # the script fills only figures with no checked radio, so a saved decision is kept
    assert "if(!f.querySelector('input:checked'))" in page_html
    assert page_html.count('value="drop" checked') == 1  # the saved decision stays preselected
