"""The clean Reader manifest (scripts/data/build_clean_reader_manifest.py)."""

from copy import deepcopy

from ocula.data.acquisition import contract_hash
from scripts.data import build_clean_reader_manifest as builder


def question(uid):
    return dict(
        question_uid=uid,
        question_role="train",
        question="What is A?",
        options=["A. red", "B. blue", "C. green"],
        answer="A",
    )


def test_clean_manifest_builder_rehashes_entries_and_keeps_evaluation(tmp_path, monkeypatch):
    records = [question("a"), question("b")]  # b repeats a
    fit = [dict(video=["a", "0"], parent="a:0", source="a", records=records)]
    fit[0]["question_uids"] = ["a", "b"]
    fit[0]["entry_sha256"] = contract_hash(fit[0])
    dev = deepcopy(fit)
    manifest = dict(manifest_sha256="original", splits={"fit": fit, "dev": dev}, fit=fit, dev=dev)
    dev_identity = contract_hash(dev)
    monkeypatch.setattr(builder, "load_acquisition_manifest", lambda *_: manifest)
    source = tmp_path / "source.json"
    output, audit_path = tmp_path / "clean.json", tmp_path / "audit.json"
    builder.build(source, output, audit_path)
    entry = manifest["fit"][0]
    assert entry["question_uids"] == ["a"]
    assert entry["entry_sha256"] == contract_hash(
        {k: v for k, v in entry.items() if k != "entry_sha256"}
    )
    assert contract_hash(manifest["dev"]) == dev_identity
    assert manifest["fit"] == manifest["splits"]["fit"]
    assert manifest["manifest_sha256"] == contract_hash(
        {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    )
