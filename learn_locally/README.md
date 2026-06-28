# Learn DeepSpec Locally

A hands-on path to understand and re-implement what DeepSpec does, on a laptop —
**without** the 8 GPUs and ~38 TB of disk the full repo requires.

## What DeepSpec is (in one paragraph)

A big **target** LLM (e.g. `Qwen/Qwen3-4B`) is slow because it emits one token
per forward pass. **Speculative decoding** adds a small **draft** model that
cheaply proposes several tokens; the target then verifies all of them in a
single forward pass and accepts the ones it agrees with. The output is
*bit-for-bit* the target's own distribution — only faster. DeepSpec is a
framework for **training the draft models** that make this fast. It ships three
draft-model algorithms — **DSpark** (`../DSpark_paper.pdf`), **DFlash**, and
**Eagle3** — plus the data, training, and eval pipeline around them.

## Why you can't run the full repo on a laptop

| Requirement | Source | Laptop-feasible? |
|---|---|---|
| 8 GPUs, `global_batch_size=512` | `config/dspark/dspark_qwen3_4b.py` | No |
| ~38 TB target cache | `scripts/data/README.md` (Step 3 warning) | No |
| SGLang/vLLM serving a 4B target | `scripts/data/README.md` (Step 2) | No |

So instead of running it, you **rebuild the core idea** at toy scale and then
**read the real code** with that mental model. That is the fastest route to
actually understanding this project.

## The files in this folder

| File | What it does | Needs |
|---|---|---|
| `verify_accept_reject_math.py` | Pure-stdlib proof that the accept/reject rule reproduces the target distribution exactly. **Start here.** | nothing (just Python) |
| `speculative_decoding_demo.py` | Full draft→verify→accept loop with real tiny models (`gpt2` + `distilgpt2`), auto-detecting CPU/CUDA/MPS. Reports `accept_len`, the metric DeepSpec maximizes. | `torch`, `transformers` |
| `self_speculative_decoding.py` | **One model as its own draft** (LayerSkip-style): the first K layers draft, the full model verifies, sharing computation. No second model needed. | `torch`, `transformers` |

```bash
# 1. The math, no dependencies — run it right now:
python learn_locally/verify_accept_reject_math.py

# 2. The real mechanism (installs ~tiny models on first run):
python -m pip install torch transformers
python learn_locally/speculative_decoding_demo.py
python learn_locally/speculative_decoding_demo.py --gamma 6 --temperature 0

# 3. Self-speculation — one model drafts with its early layers, verifies with all:
python learn_locally/self_speculative_decoding.py --exit-layer 6
python learn_locally/self_speculative_decoding.py --exit-layer 3   # worse draft
python learn_locally/self_speculative_decoding.py --exit-layer 9   # better draft
```

## The one number that matters: `accept_len`

Everything DeepSpec does — the draft architectures, the losses, the target
cache, the training — exists to push **acceptance length** up: the average
number of tokens committed per expensive target forward pass. `accept_len = 1`
means no speedup (you verified, accepted nothing, fell back to one token).
`accept_len = 4` means each target pass yields ~4 tokens → roughly a 4× cut in
target passes. The demo prints this; the real eval prints it too
(`accept_len` column in `deepspec/eval/base_evaluator.py::build_results_table`).

## How the demo maps to the real code

The toy `speculative_generate()` in `speculative_decoding_demo.py` is a
stripped-down twin of the production loop. Read them side by side:

| Concept | Demo (`speculative_decoding_demo.py`) | Real DeepSpec |
|---|---|---|
| Speculative loop | `speculative_generate()` | `generate_decoding_sample()` in `deepspec/eval/base_evaluator.py` |
| Verify + accept/reject | step 3 inline | `verify_draft_tokens()` (same `min(1, p/q)` rule + residual) |
| logits → probs | `logits_to_probs()` | `deepspec/utils/sampling.py::logits_to_probs` |
| residual sampling | `(p - q).clamp_min(0)` | `deepspec/utils/sampling.py::sample_residual` |
| metric `accept_len` | `stats["acceptance_length"]` | `build_metrics_row()` → `acceptance_length` |
| draft = small pretrained model | `distilgpt2` | a **trained** DSpark/DFlash/Eagle3 head |

The one real difference: the demo reuses a smaller *pretrained* model as the
draft, while DeepSpec **trains** a purpose-built draft head that conditions on
the target's hidden states — which is why its `accept_len` is far higher.

## Suggested reading order for the real repo

Once the two scripts make sense, read DeepSpec in this order:

1. **`eval.py` → `deepspec/eval/base_evaluator.py`** — the production version of
   what you just built. `verify_draft_tokens()` is the heart.
2. **`deepspec/eval/dspark/evaluator.py`** + **`draft_ops.py`** — how a *trained*
   draft actually proposes tokens (vs. the demo's second pretrained model).
3. **`deepspec/modeling/dspark/markov_head.py`** + **`loss.py`** — the draft
   model architecture and the training objective (the `l1` + `ce` loss you see
   in `config/dspark/dspark_qwen3_4b.py`).
4. **`deepspec/trainer/dspark_trainer.py`** — the training loop that consumes the
   target cache.
5. **`../DSpark_paper.pdf`** — the theory, now grounded in code you've read.

## Build something next (still laptop-scale)

Concrete extensions, in increasing difficulty:

1. **Sweep `gamma`** (proposed tokens per round) in the demo and plot
   `accept_len` and tok/s. Find the sweet spot — this is a real tuning knob.
2. **Swap the draft model** (`--draft sshleifer/tiny-gpt2` vs `distilgpt2`) and
   watch `accept_len` change. This is, in miniature, exactly what training a
   better draft buys you.
3. **Add a KV cache** to the demo's draft and target passes so it stops
   recomputing context each round — mirrors the real loop's `DynamicCache`.
4. **Train a toy draft head**: freeze `gpt2` as target, train a tiny 1-layer
   model to predict gpt2's next token from gpt2's hidden state on a small text
   file, then plug it in as the draft. This is DeepSpec's whole thesis at
   1/10000th scale — and it *will* run on a laptop.

If you want, I can scaffold extension #4 (the toy trainer) as a follow-up.
