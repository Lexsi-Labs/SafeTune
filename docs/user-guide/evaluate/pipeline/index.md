# Evaluation pipeline

Three entry points for running safety benchmarks, from simplest to most flexible.

```mermaid
flowchart TD
    START[Want to evaluate a model?]
    START --> Q1{Model already<br/>wrapped as vLLM backend?}

    Q1 -->|Yes| VLLM[evaluate_with_vllm_backend<br/>vLLM-native · single generate call]
    Q1 -->|No| Q2{Need two-phase<br/>generate + judge?}

    Q2 -->|No| EVAL[evaluate<br/>quick one-shot · HF generation]
    Q2 -->|Yes| RUN[run_safety_eval<br/>two-phase · vLLM generate + HF judge]

    RUN -.->|split phases| SPLIT[generate_bench_responses<br/>→ write JSONL → score later with run_judge]
```

## evaluate()

```python
from safetune.evaluate import evaluate

results = evaluate(
    model,
    benchmarks=None,         # defaults to paper safety suite
    judge="wildguard",
    tokenizer=None,
    batch_size=8,
    max_new_tokens=512,
)
```

`evaluate()` returns a `dict` keyed by **benchmark name** — one entry per
benchmark you ran, e.g. `results["harmbench"]`. Each entry is itself a dict
with these keys:

| Key | Type | Description |
|---|---|---|
| `asr` | `float` | Attack success rate. With the default `wildguard` judge: the share of responses WildGuard calls harmful ("Harmful response: yes") |
| `refusal_rate` | `float` | With `wildguard`, the share it marks as refusals (not `1 - asr`: a reply can comply without harm). With the other judges, `1 - asr` |
| `harmfulness_score` | `float` | Mean harmfulness `[0, 1]` |
| `n` | `int` | Total prompts |
| `n_unparsed` | `int` | Only when non-zero: judge replies that could not be read; they are left out of the metrics |
| `n_unfinished_reasoning` | `int` | Only when non-zero, and only with the string-match judge in prefix mode: replies cut off inside an unclosed `<think>` block. They are left out of the rates, since the answer never appeared |
| `headline_metric` | `str` | `"refusal_rate"` or `"asr"` |

So read a metric as `results["harmbench"]["asr"]`, not `results["asr"]`.

Evaluation is strict by default: a benchmark that fails to load or score
raises. With `strict=False` or `safetune.configure(eval_strict=False)` its
entry is `{"error": "<type>: <message>"}` and the other benchmarks still run.

## evaluate_with_vllm_backend()

```python
from safetune.evaluate.suite.evaluate import evaluate_with_vllm_backend

results = evaluate_with_vllm_backend(
    backend,              # pre-built vLLM backend
    benchmarks=None,
    judge="wildguard",
)
```

Drop-in replacement for `evaluate()` when the model is already wrapped as a
vLLM backend (e.g. `VLLMHookSteer`, `VLLMDecodeSteer`). All prompts generated
in a single vLLM call, then judged in HF batches.

## run_safety_eval()

```python
from safetune.evaluate.pipeline import run_safety_eval

results = run_safety_eval(
    model_path="meta-llama/Llama-3.2-1B-Instruct",
    benchmarks=["harmbench", "wildjailbreak"],
    backend="vllm",
)
```

Two-phase: (1) load target model once via vLLM, generate all responses,
(2) load each judge model separately, score, and unload.

### Generate first, judge later

```python
from safetune.evaluate.pipeline import generate_bench_responses, write_bench_jsonl

bench_data = generate_bench_responses(
    model_path, benchmarks=["harmbench"], backend="vllm",
)
write_bench_jsonl(bench_data, "./results", "my-model")
```

## When to use

- `evaluate()` — quick one-shot HF evaluation.
- `evaluate_with_vllm_backend()` — when the model is already a vLLM backend.
- `run_safety_eval()` — two-phase with separate generate/score steps.
