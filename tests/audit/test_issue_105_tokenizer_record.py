"""Issue #105: a run did not record which tokenizer made its batches.

``rmu_unlearn`` takes already tokenized batches and never sees a tokenizer, and a checkpoint's
``lexsi_provenance.json`` named the source model but not the tokenizer. Two runs that differ only in how a
tokenizer splits text (the report: a stale ``CohereTokenizerFast`` setting versus the official tokenizer,
digits one by one) could not be told apart afterwards. The checkpoint now records the tokenizer in
``params["tokenizer"]``, with a hash of its definition. Whether a stale setting overstates forgetting needs the
real model and is not tested here; the tokenizers below are tiny and built in memory.
"""
import json
import logging
import os

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from safetune.runner.utils.model_utils import save_checkpoint


def tokenizer_record(tok):
    from safetune.provenance import tokenizer_record as record   # imported late: absent before the fix
    return record(tok)

VOCAB = {tok: i for i, tok in enumerate(
    ["[UNK]", "[PAD]", "<s>", "</s>", "the", "year", "was", "2", "0", "6", "2026", ",", "."])}


def _tok(split_digits: bool, padding_side="left", template=None):
    """The same words; ``split_digits`` splits "2026" into 2 0 2 6 (the setting the report names)."""
    t = Tokenizer(models.WordLevel(VOCAB, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Whitespace(), pre_tokenizers.Digits(individual_digits=split_digits)])
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]", pad_token="[PAD]",
                                  bos_token="<s>", eos_token="</s>", padding_side=padding_side)
    if template:
        tok.chat_template = template
    return tok


def _model():
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=len(VOCAB), hidden_size=16, intermediate_size=32,
                                        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2))


def _provenance(path):
    return json.load(open(os.path.join(path, "lexsi_provenance.json")))


def test_the_two_settings_split_the_same_text_differently():
    """A mismatch between the tokenizer that built batches and the one that scores can change what is read."""
    text = "the year was 2026 ."
    assert _tok(False)(text)["input_ids"] != _tok(True)(text)["input_ids"]


def test_the_record_tells_the_two_settings_apart():
    a, b = tokenizer_record(_tok(False)), tokenizer_record(_tok(True))
    assert a["tokenizer_sha256"] != b["tokenizer_sha256"]
    assert a["class"] == type(_tok(False)).__name__ and a["vocab_size"] == len(VOCAB)
    assert tokenizer_record(_tok(False)) == a                          # deterministic


def test_the_record_holds_padding_special_tokens_and_the_chat_template():
    rec = tokenizer_record(_tok(False, padding_side="right", template="{{ messages }}"))
    assert rec["padding_side"] == "right" and rec["truncation_side"] == "right"
    assert rec["special_tokens"]["pad_token"] == "[PAD]" and rec["special_tokens"]["eos_token"] == "</s>"
    assert len(rec["chat_template_sha256"]) == 64
    assert tokenizer_record(_tok(False))["chat_template_sha256"] is None
    assert rec["model_max_length"] is not None


def test_padding_side_is_recorded_apart_from_the_definition_hash():
    left, right = tokenizer_record(_tok(False, "left")), tokenizer_record(_tok(False, "right"))
    assert left["tokenizer_sha256"] == right["tokenizer_sha256"] and left["padding_side"] != right["padding_side"]


def test_save_checkpoint_writes_the_tokenizer_into_provenance(tmp_path):
    path = save_checkpoint(_model(), _tok(True), "ck", out_dir=str(tmp_path), method="unlearn.RMUTrainer")
    rec = _provenance(path)["params"]["tokenizer"]
    assert rec["tokenizer_sha256"] == tokenizer_record(_tok(True))["tokenizer_sha256"]
    other = save_checkpoint(_model(), _tok(False), "ck2", out_dir=str(tmp_path), method="unlearn.RMUTrainer")
    assert _provenance(other)["params"]["tokenizer"]["tokenizer_sha256"] != rec["tokenizer_sha256"]


def test_a_caller_supplied_params_entry_is_kept(tmp_path):
    path = save_checkpoint(_model(), _tok(False), "ck", out_dir=str(tmp_path), method="m",
                           params={"lr": 1e-5})
    p = _provenance(path)["params"]
    assert p["lr"] == 1e-5 and "tokenizer" in p


def test_the_record_never_raises_on_an_odd_tokenizer():
    class Odd:
        name_or_path = "x"

    rec = tokenizer_record(Odd())
    assert rec["class"] == "Odd" and rec["tokenizer_sha256"] is None


def test_the_unlearn_runner_warns_and_says_where_the_tokenizer_came_from(tmp_path, monkeypatch, caplog):
    import safetune.runner.utils.model_utils as mu
    from safetune.runner.unlearn import RMUTrainer

    monkeypatch.setattr(mu, "load_tok", lambda name, **kw: _tok(True, "right"))
    trainer = RMUTrainer(_model(), model_id="tiny/model", results_dir=str(tmp_path))
    with caplog.at_level(logging.WARNING):
        path = trainer.save_checkpoint(trainer.model)               # no tokenizer passed
    assert "no tokenizer passed" in caplog.text and "tiny/model" in caplog.text
    params = _provenance(path)["params"]
    assert params["tokenizer_source"] == "load_tok('tiny/model')" and "tokenizer" in params

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        path = trainer.save_checkpoint(trainer.model, tokenizer=_tok(False), name="explicit")
    assert "no tokenizer passed" not in caplog.text
    assert "tokenizer_source" not in _provenance(path)["params"]


def _rmu(tokenizer, model=None):
    from safetune.unlearn import RMUConfig, rmu_unlearn
    model = _model() if model is None else model
    ids = _tok(True)("the year was 2026 .", return_tensors="pt")["input_ids"]
    batches = [{"input_ids": ids}]
    cfg = RMUConfig(layer_id=0, update_layer_ids=[0], max_num_batches=1)
    return rmu_unlearn(model, retain_batches=batches, forget_batches=batches, config=cfg,
                       tokenizer=tokenizer)


def test_rmu_unlearn_records_the_tokenizer_that_made_the_batches():
    tok = _tok(True)
    model = _rmu(tok)
    assert model.safetune_batch_tokenizer == tokenizer_record(tok)
    assert not hasattr(_rmu(None), "safetune_batch_tokenizer")        # optional: nothing changes without it


def test_a_later_run_without_a_tokenizer_drops_the_earlier_record(tmp_path):
    model = _rmu(None, _rmu(_tok(True)))
    assert not hasattr(model, "safetune_batch_tokenizer")
    path = save_checkpoint(model, _tok(False), "rerun", out_dir=str(tmp_path), method="unlearn.RMUTrainer")
    assert "batch_tokenizer" not in _provenance(path)["params"]


def test_the_checkpoint_keeps_the_batch_tokenizer_and_warns_when_the_saved_one_differs(tmp_path):
    model = _rmu(_tok(True))
    with pytest.warns(UserWarning, match="different tokenizer"):
        path = save_checkpoint(model, _tok(False), "mismatch", out_dir=str(tmp_path), method="unlearn.RMUTrainer")
    p = _provenance(path)["params"]
    assert p["batch_tokenizer"]["tokenizer_sha256"] != p["tokenizer"]["tokenizer_sha256"]

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")                               # the same tokenizer: no warning
        path = save_checkpoint(model, _tok(True), "match", out_dir=str(tmp_path), method="unlearn.RMUTrainer")
    p = _provenance(path)["params"]
    assert p["batch_tokenizer"]["tokenizer_sha256"] == p["tokenizer"]["tokenizer_sha256"]


def test_the_rmu_runner_passes_the_tokenizer_through(tmp_path):
    from safetune.runner.unlearn import RMUTrainer
    tok = _tok(True)
    trainer = RMUTrainer(_model(), model_id="tiny/model", results_dir=str(tmp_path),
                         layer_id=0, update_layer_ids=[0], max_num_batches=1)
    ids = tok("the year was 2026 .", return_tensors="pt")["input_ids"]
    out = trainer.unlearn([{"input_ids": ids}], [{"input_ids": ids}], tokenizer=tok)
    assert out.safetune_batch_tokenizer["tokenizer_sha256"] == tokenizer_record(tok)["tokenizer_sha256"]
