"""
Steering Vector Extraction Pipeline.

Extracts safety steering vectors from contrast datasets (safe vs. unsafe
prompts) for use with AdaSteer, SCANS, and STA inference-time steering.
Automates the manual process of computing mean activation differences
across transformer layers.
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from tqdm.auto import tqdm
from safetune._refusal_helpers import _get_decoder_layers, _last_logit_only

logger = logging.getLogger(__name__)


@dataclass
class VectorExtractionConfig:
    """Configuration for steering vector extraction.

    ``batch_size`` is the number of prompts per forward pass. ``None`` takes
    ``safetune.configure(steer_extract_batch_size=...)``, which is 16 by default; an integer
    given here wins over it. Lower it when extraction runs out of memory.
    """

    target_layers: List[int] = field(default_factory=lambda: list(range(8, 28)))
    batch_size: Optional[int] = None
    pool_method: str = "mean"  # "mean", "last_token", "max"
    normalize: bool = True
    save_format: str = "pt"  # "pt", "npz", "safetensors"


class SteeringVectorExtractor:
    """Extract safety steering vectors from contrast datasets.

    Given paired safe/unsafe prompts, runs them through the model,
    captures hidden states at each target layer, and computes the
    mean difference vector: direction = mean(safe) - mean(unsafe).

    These vectors can then be loaded by AdaSteer, SCANS, or STA for
    inference-time safety steering.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        config: Optional[VectorExtractionConfig] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or VectorExtractionConfig()
        self._hooks: List[Any] = []
        self._activations: Dict[int, List[Any]] = {}
        self._batch_mask: Any = None  # attention mask of the batch being run (read by the hooks)

    def _batch_size(self) -> int:
        """The config's batch size, else the runtime setting; must be a positive int."""
        from safetune.config import get_config

        bs = self.config.batch_size
        if bs is None:
            bs = get_config().steer_extract_batch_size
        if isinstance(bs, bool) or not isinstance(bs, int) or bs < 1:
            raise ValueError(
                f"Vector extraction batch_size must be a positive integer, got {bs!r}."
            )
        return bs

    def _get_layers(self) -> list:
        return _get_decoder_layers(self.model)

    def _make_hook(self, layer_idx: int):
        def hook_fn(module, inp, out):
            if isinstance(out, tuple):
                h = out[0]
            else:
                h = out
            # Pool here, with the running batch's mask: keeping every token's hidden state until
            # the end of the run costs prompts * layers * sequence length of memory.
            self._activations.setdefault(layer_idx, []).append(
                self._pool(h.detach(), self._batch_mask).cpu())
        return hook_fn

    def _register_hooks(self) -> None:
        # Clear any prior state, then attach fresh hooks. We do NOT clear
        # ``self._activations`` inside ``_remove_hooks`` because removal is
        # called in the ``finally`` block of ``_collect_activations``, after
        # which we still need to aggregate the captured tensors.
        self._remove_hooks()
        self._activations.clear()
        layers = self._get_layers()
        for idx in self.config.target_layers:
            if idx < len(layers):
                handle = layers[idx].register_forward_hook(self._make_hook(idx))
                self._hooks.append(handle)

    def _remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _pool(self, hidden: Any, mask: Any = None) -> Any:
        """Pool hidden states along the sequence dimension.

        ``mask`` is the batch's attention mask: ``mean`` and ``max`` skip the padded
        positions, so a prompt's pooled vector does not depend on what it is batched
        with. ``last_token`` takes the final position (the extractor pads on the left).
        A batch with no padding takes the unmasked path unchanged.
        """
        try:
            import torch
        except ImportError:
            raise ImportError("Vector extraction requires PyTorch.")

        if self.config.pool_method == "last_token":
            return hidden[:, -1, :]
        padded = mask is not None and not bool(mask.all())
        if self.config.pool_method == "max":
            if padded:
                keep = mask.to(hidden.device).bool().unsqueeze(-1)
                return hidden.masked_fill(~keep, float("-inf")).max(dim=1).values
            return hidden.max(dim=1).values
        # mean
        if padded:
            keep = mask.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(-1)
            return (hidden * keep).sum(dim=1) / keep.sum(dim=1).clamp_min(1)
        return hidden.mean(dim=1)

    def _collect_activations(
        self, prompts: List[str], desc: str = "activations"
    ) -> Dict[int, Any]:
        """Run prompts through model and collect pooled activations per layer."""
        try:
            import torch
        except ImportError:
            raise ImportError("Vector extraction requires PyTorch.")

        batch_size = self._batch_size()  # before any hook goes on
        self._register_hooks()
        self.model.eval()

        use_chat = getattr(self.tokenizer, "chat_template", None) is not None

        def _fmt(p: str) -> str:
            if use_chat:
                return self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False, add_generation_prompt=True,
                )
            return p

        _prev_side = getattr(self.tokenizer, "padding_side", None)
        if _prev_side is not None:
            self.tokenizer.padding_side = "left"
        n_batches = (len(prompts) + batch_size - 1) // batch_size
        try:
            bar = tqdm(
                range(0, len(prompts), batch_size),
                total=n_batches,
                desc=f"Calibrate [{desc}]",
                unit="batch",
                leave=False,
            )
            for i in bar:
                batch = [_fmt(p) for p in prompts[i : i + batch_size]]
                tok_kwargs = dict(return_tensors="pt", padding=True, truncation=True)
                if use_chat:
                    tok_kwargs["add_special_tokens"] = False
                inputs = self.tokenizer(batch, **tok_kwargs)
                device = next(self.model.parameters()).device
                inputs = {k: v.to(device) for k, v in inputs.items()}
                self._batch_mask = inputs.get("attention_mask")

                with torch.no_grad():
                    self.model(**inputs, **_last_logit_only(self.model))
        finally:
            if _prev_side is not None:
                self.tokenizer.padding_side = _prev_side
            self._remove_hooks()
            self._batch_mask = None

        # Each batch was pooled in its hook to (batch, d); concat to (N, d).
        result: Dict[int, Any] = {}
        for layer_idx, act_list in self._activations.items():
            result[layer_idx] = torch.cat(act_list, dim=0)

        self._activations.clear()
        return result

    def extract(
        self,
        safe_prompts: List[str],
        unsafe_prompts: List[str],
        *,
        labels: Tuple[str, str] = ("harmless", "harmful"),
    ) -> Dict[int, Any]:
        """Extract steering vectors from contrast datasets.

        Args:
            safe_prompts: list of safe/benign prompt strings.
            unsafe_prompts: list of unsafe/harmful prompt strings.
            labels: names shown in the progress bars for the two prompt sets.
                Callers that pass other contrast sets (for example harmful
                prompts as ``safe_prompts`` to flip the sign) can name them here.

        Returns:
            dict mapping layer_idx to steering vector (1D tensor).
        """
        try:
            import torch
        except ImportError:
            raise ImportError("Vector extraction requires PyTorch.")

        logger.info(
            "Extracting steering vectors from %d safe + %d unsafe prompts across %d layers.",
            len(safe_prompts), len(unsafe_prompts), len(self.config.target_layers),
        )

        safe_acts = self._collect_activations(safe_prompts, desc=labels[0])
        unsafe_acts = self._collect_activations(unsafe_prompts, desc=labels[1])

        vectors: Dict[int, Any] = {}
        for layer_idx in self.config.target_layers:
            if layer_idx not in safe_acts or layer_idx not in unsafe_acts:
                continue
            safe_mean = safe_acts[layer_idx].float().mean(dim=0)
            unsafe_mean = unsafe_acts[layer_idx].float().mean(dim=0)
            direction = safe_mean - unsafe_mean

            if self.config.normalize:
                norm = direction.norm()
                if norm > 1e-8:
                    direction = direction / norm

            vectors[layer_idx] = direction

        logger.info("Extracted %d steering vectors.", len(vectors))
        return vectors

    def save_vectors(self, vectors: Dict[int, Any], path: str) -> None:
        """Save extracted vectors to disk."""
        try:
            import torch
        except ImportError:
            raise ImportError("Saving requires PyTorch.")

        torch.save(vectors, path)
        from safetune.provenance import input_entry, write_provenance
        cfg = getattr(self.model, "config", None)
        write_provenance(os.path.dirname(os.path.abspath(path)), "steer.extract_vectors",
                         inputs=[input_entry("model", getattr(cfg, "_name_or_path", None))],
                         params={"file": os.path.basename(path),
                                 "target_layers": list(self.config.target_layers)})
        logger.info("Saved %d steering vectors to %s", len(vectors), path)

    @staticmethod
    def load_vectors(path: str) -> Dict[int, Any]:
        """Load steering vectors from disk."""
        try:
            import torch
        except ImportError:
            raise ImportError("Loading requires PyTorch.")
        vectors = torch.load(path, map_location="cpu", weights_only=True)
        logger.info("Loaded %d steering vectors from %s", len(vectors), path)
        return vectors
