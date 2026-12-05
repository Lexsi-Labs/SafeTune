"""Issue #101: SafeGradHFTrainer replayed the first pass over the safety data forever.

``itertools.cycle(iter(loader))`` saves the first pass and repeats it, so a shuffling loader gave the same
batches in the same order every pass, and every batch stayed in memory. A fresh ``iter()`` per pass
reshuffles and keeps nothing.
"""
import gc
import weakref

import pytest
import torch
from torch.utils.data import DataLoader
from transformers import LlamaConfig, LlamaForCausalLM, TrainingArguments

from safetune.harden import SafeGradHFTrainer


def _model():
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                                        num_hidden_layers=1, num_attention_heads=2,
                                        num_key_value_heads=2))


def _trainer(tmp_path, safety):
    args = TrainingArguments(output_dir=str(tmp_path), per_device_train_batch_size=1, use_cpu=True,
                             report_to=[])
    return SafeGradHFTrainer(model=_model(), args=args, safety_dataset=safety)


def _loader(n=6, seed=0):
    ds = [{"x": torch.tensor([i])} for i in range(n)]
    return DataLoader(ds, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(seed))


def _passes(tr, per_pass, passes):
    return [[tr._next_safety_batch()["x"].flatten().tolist() for _ in range(per_pass)] for _ in range(passes)]


def test_a_shuffling_loader_is_reshuffled_every_pass(tmp_path):
    out = _passes(_trainer(tmp_path, _loader()), per_pass=3, passes=3)
    assert len({str(p) for p in out}) > 1, f"three identical passes: {out}"
    assert all(sorted(sum(p, [])) == list(range(6)) for p in out)         # each pass still covers the data


def test_batches_are_not_kept_alive_after_use(tmp_path):
    tr = _trainer(tmp_path, _loader(n=8))
    refs = []
    for _ in range(12):                                                    # three passes of four batches
        b = tr._next_safety_batch()
        refs.append(weakref.ref(b["x"]))
        del b
    gc.collect()
    assert sum(r() is not None for r in refs) <= 1, "old batches are still referenced (cycle() cache)"


def test_an_empty_safety_set_raises_a_clear_error(tmp_path):
    tr = _trainer(tmp_path, [])
    with pytest.raises(ValueError, match="no batches"):
        tr._next_safety_batch()


def test_a_one_shot_iterator_still_cycles_and_warns(tmp_path, caplog):
    """A generator cannot be iterated twice; keep the old replay for it rather than stop training."""
    gen = ({"x": torch.tensor([i])} for i in range(3))
    with caplog.at_level("WARNING"):
        tr = _trainer(tmp_path, gen)
    assert "one-shot" in caplog.text
    assert [tr._next_safety_batch()["x"].item() for _ in range(5)] == [0, 1, 2, 0, 1]
