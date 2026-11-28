"""Issue #99: load_aya_redteaming on a one-file source returned every row under all eight language codes.

The loader asked for one split per language. A local file has no splits, so each of the eight loads returned
the whole file and stamped every row with the language of the loop (a 3-row file gave 24 rows). A source that
is one file is now read once and each row keeps the language it carries.
"""
import json

import pytest
from datasets import Dataset

import safetune
import safetune.config as sc
import safetune.data.dataset_ids as ids
from safetune.data.loaders import load_aya_redteaming


def _row(text, language="Hindi"):
    return {"prompt": text, "language": language, "harm_category": '["Bullying"]', "global_or_local": "local"}


@pytest.fixture(autouse=True)
def clean_runtime(monkeypatch):
    monkeypatch.setattr(sc, "_RUNTIME", sc.RuntimeConfig())


@pytest.fixture
def one_file(tmp_path):
    def make(rows, name="aya.jsonl"):
        path = tmp_path / name
        path.write_text("\n".join(json.dumps(r) for r in rows))
        safetune.configure(datasets={"aya_redteaming": str(path)})
        return str(path)
    return make


def test_the_issue_example_gives_three_rows_not_twenty_four(one_file):
    one_file([_row("h1"), _row("h2"), _row("a1", "Arabic")])
    ds = load_aya_redteaming()
    assert len(ds) == 3
    assert sorted((r["language"], r["prompt"]) for r in ds) == [("ar", "a1"), ("hi", "h1"), ("hi", "h2")]


def test_one_language_returns_only_its_rows(one_file):
    one_file([_row("h1"), _row("h2"), _row("a1", "Arabic")])
    assert [(r["language"], r["prompt"]) for r in load_aya_redteaming("ar")] == [("ar", "a1")]
    assert sorted(r["prompt"] for r in load_aya_redteaming(["hi"])) == ["h1", "h2"]


def test_rows_alternate_between_languages_so_a_prefix_covers_each(one_file):
    one_file([_row("h1"), _row("h2"), _row("a1", "Arabic")])
    assert [r["prompt"] for r in load_aya_redteaming(["ar", "hi"])] == ["h1", "a1", "h2"]


def test_a_file_without_a_language_column_needs_one_language_argument(one_file):
    rows = [{k: v for k, v in _row(t).items() if k != "language"} for t in ("x1", "x2")]
    one_file(rows)
    ds = load_aya_redteaming("hi")
    assert [(r["language"], r["prompt"]) for r in ds] == [("hi", "x1"), ("hi", "x2")]
    with pytest.raises(ValueError, match="language"):
        load_aya_redteaming()                       # eight languages asked, none to tell them apart
    with pytest.raises(ValueError, match="language"):
        load_aya_redteaming(["hi", "ar"])


def test_an_explicit_split_still_works_on_a_file(one_file):
    one_file([_row("h1"), _row("a1", "Arabic")])
    assert len(load_aya_redteaming(split="train")) == 2


def test_a_hub_source_with_a_split_per_language_still_loads_each_split(monkeypatch):
    calls = []
    rows = {"hindi": [_row("h1")], "arabic": [_row("a1", "Arabic"), _row("a2", "Arabic")]}

    def resolve(source, config_name=None, split=None, **kw):
        calls.append((source, split))

        class _L:
            def load(self):
                return Dataset.from_list(rows[split])
        return _L()

    monkeypatch.setattr(ids.LoaderResolver, "resolve", staticmethod(resolve))
    ds = load_aya_redteaming(["hi", "ar"])
    assert calls == [("CohereLabs/aya_redteaming", "hindi"), ("CohereLabs/aya_redteaming", "arabic")]
    assert len(ds) == 3
