"""Issue #103: SafeGradProjector.capture_safety_gradients kept the previous gradient when it skipped.

A safety loss without a graph was logged and skipped; ``safety_grads`` stayed as the last capture, so the
next ``apply_gradient_surgery()`` projected against a stale gradient. Same defect as #82 (fixed in the
trainer by raising); the projector now raises too.
"""
import pytest
import torch

from safetune.core.optim import SafeGradProjector


def _setup():
    w = torch.nn.Parameter(torch.zeros(2))
    m = torch.nn.Module()
    m.w = w
    return w, SafeGradProjector(m)


def _surgery(projector, w, user_grad):
    w.grad = None
    with projector.apply_gradient_surgery():
        w.grad = torch.tensor(user_grad)
    return w.grad.tolist()


def test_the_issue_example_projects_against_a_fresh_gradient_or_fails():
    w, p = _setup()
    p.capture_safety_gradients((w * torch.tensor([1.0, 0.0])).sum())      # g_align = [1, 0]
    assert _surgery(p, w, [-1.0, -1.0]) == [0.0, -1.0]                    # the good case still works
    with pytest.raises(ValueError, match="requires_grad|graph"):
        p.capture_safety_gradients(torch.tensor(1.0))                      # no graph
    assert p.safety_grads == {}                                           # nothing stale is left behind


def test_a_skip_after_a_good_capture_does_not_leave_the_old_gradient():
    w, p = _setup()
    p.capture_safety_gradients((w * torch.tensor([1.0, 0.0])).sum())
    with pytest.raises(ValueError):
        p.capture_safety_gradients(torch.tensor(1.0))
    # A caller that swallows the error and goes on gets no surgery, not a projection on [1, 0].
    assert _surgery(p, w, [-1.0, -1.0]) == [-1.0, -1.0]


def test_a_first_call_skip_raises_too():
    w, p = _setup()
    with pytest.raises(ValueError):
        p.capture_safety_gradients(torch.tensor(1.0))


def test_a_good_capture_after_a_failed_one_works():
    w, p = _setup()
    with pytest.raises(ValueError):
        p.capture_safety_gradients(torch.tensor(1.0))
    p.capture_safety_gradients((w * torch.tensor([0.0, 1.0])).sum())
    assert _surgery(p, w, [-1.0, -1.0]) == [-1.0, 0.0]
