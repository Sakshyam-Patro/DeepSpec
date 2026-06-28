"""Self-speculative decoding: one model is its own draft (no second model).

A standout twist on the basic demo. Instead of a *separate* small draft model
(`distilgpt2`), we use the **early layers of the target itself** as the draft:

    draft   = first K of the model's N layers  + final norm + output head
    target  = all N layers                      + final norm + output head

The draft is literally a *prefix* of the target's computation. So when the
target verifies the draft's tokens, it re-runs the same early layers it would
have run anyway -- the draft work is not wasted, it's the first half of verify.
That shared-compute property is what makes self-speculation elegant: no extra
model to train, store, or load. (This is the core idea behind LayerSkip /
"Draft & Verify"; with a *trained* early-exit it gets much stronger, but even
untrained the early layers carry enough signal to draft usefully.)

The accept/reject rule is identical to standard speculative decoding and to
DeepSpec's `deepspec/eval/base_evaluator.py::verify_draft_tokens`, so the output
is still distributed *exactly* as the full model -- only the speed changes.

Run:
    python -m pip install torch transformers
    python learn_locally/self_speculative_decoding.py
    python learn_locally/self_speculative_decoding.py --exit-layer 4 --gamma 6
    python learn_locally/self_speculative_decoding.py --model gpt2-medium --exit-layer 12

Watch how `accept_len` changes with `--exit-layer`: deeper exit = better draft =
more accepted, but a more expensive draft. That trade-off is the whole game.
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def logits_to_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0.0:
        probs = torch.zeros_like(logits)
        probs.scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1.0)
        return probs
    return F.softmax(logits / temperature, dim=-1)


def sample_from_probs(probs: torch.Tensor) -> torch.Tensor:
    flat = probs.reshape(-1, probs.size(-1))
    idx = torch.multinomial(flat, num_samples=1)
    return idx.reshape(probs.shape[:-1])


def _run_block(block, hidden):
    """Call one GPT2 decoder block defensively across transformers versions.

    GPT2's causal mask is applied inside the block when no attention_mask is
    passed, so a bare call is enough for this teaching demo. The block may
    return a tuple (hidden, ...) or a bare tensor depending on version.
    """
    out = block(hidden)
    return out[0] if isinstance(out, (tuple, list)) else out


@torch.inference_mode()
def forward_to_layer(model, input_ids, exit_layer):
    """Manual GPT2 forward that runs ONLY the first `exit_layer` blocks, then the
    final norm + head. With exit_layer == n_layer this is the full target model.

    Returns logits [1, seq, vocab]. This is the heart of self-speculation: a
    cheap draft (small exit_layer) and the full target (exit_layer = n_layer)
    are the *same code path* truncated at different depths.
    """
    t = model.transformer
    seq = input_ids.size(1)
    positions = torch.arange(seq, device=input_ids.device).unsqueeze(0)
    hidden = t.wte(input_ids) + t.wpe(positions)
    for i in range(exit_layer):
        hidden = _run_block(t.h[i], hidden)
    hidden = t.ln_f(hidden)
    return model.lm_head(hidden)


@torch.inference_mode()
def baseline_generate(model, tokenizer, input_ids, max_new_tokens, temperature, n_layer):
    """Full-model autoregressive decoding (one full forward per token)."""
    ids = input_ids.clone()
    eos = tokenizer.eos_token_id
    for _ in range(max_new_tokens):
        logits = forward_to_layer(model, ids, n_layer)[:, -1, :]
        nxt = sample_from_probs(logits_to_probs(logits, temperature)).unsqueeze(0)
        ids = torch.cat([ids, nxt], dim=1)
        if eos is not None and int(nxt.item()) == eos:
            break
    return ids


@torch.inference_mode()
def self_speculative_generate(
    model, tokenizer, input_ids, max_new_tokens, gamma, exit_layer, temperature, n_layer
):
    """Self-speculative decoding.

    DRAFT  : run only `exit_layer` layers to propose `gamma` tokens.
    VERIFY : run the full model once over prefix + drafts.
    ACCEPT : speculative sampling (min(1, p/q) + residual) -> output ~ full model.
    """
    device = input_ids.device
    ids = input_ids.clone()
    eos = tokenizer.eos_token_id
    prompt_len = ids.size(1)

    acceptance_lengths: list[int] = []
    proposal_lengths: list[int] = []

    while ids.size(1) - prompt_len < max_new_tokens:
        # ---- DRAFT with the early-exit "sub-model" (cheap) ----
        draft_ids = ids.clone()
        draft_probs, proposed = [], []
        for _ in range(gamma):
            q_logits = forward_to_layer(model, draft_ids, exit_layer)[:, -1, :]
            q = logits_to_probs(q_logits, temperature)
            tok = sample_from_probs(q).unsqueeze(0)
            draft_probs.append(q)
            proposed.append(tok)
            draft_ids = torch.cat([draft_ids, tok], dim=1)
        draft_probs = torch.cat(draft_probs, dim=0)      # [gamma, vocab]
        proposed = torch.cat(proposed, dim=1)            # [1, gamma]

        # ---- VERIFY with the FULL model in one pass ----
        # (re-runs the early layers the draft already used -> shared compute.)
        verify_ids = torch.cat([ids, proposed], dim=1)
        t_logits = forward_to_layer(model, verify_ids, n_layer)[0]
        p_all = logits_to_probs(t_logits[ids.size(1) - 1 :], temperature)  # [gamma+1, vocab]

        # ---- ACCEPT / REJECT (exact speculative sampling) ----
        n_accept = 0
        next_token = None
        for i in range(gamma):
            xi = int(proposed[0, i].item())
            p_i, q_i = p_all[i], draft_probs[i]
            if temperature <= 0.0:
                accept = xi == int(p_i.argmax().item())
            else:
                ratio = (p_i[xi] / q_i[xi].clamp_min(1e-8)).clamp(max=1.0)
                accept = bool(torch.rand(1, device=device).item() < ratio.item())
            if accept:
                n_accept += 1
                continue
            residual = (p_i - q_i).clamp_min(0.0)
            residual = residual / residual.sum() if residual.sum() > 0 else p_i
            next_token = sample_from_probs(residual).view(1, 1)
            break

        if next_token is None:  # all accepted -> free bonus token from full model
            next_token = sample_from_probs(p_all[gamma]).view(1, 1)

        accepted = proposed[:, :n_accept]
        ids = torch.cat([ids, accepted, next_token], dim=1)
        proposal_lengths.append(gamma)
        acceptance_lengths.append(n_accept + 1)

        if eos is not None and (
            int(next_token.item()) == eos or (n_accept > 0 and eos in accepted[0].tolist())
        ):
            break

    avg_accept = sum(acceptance_lengths) / max(len(acceptance_lengths), 1)
    stats = {
        "rounds": len(acceptance_lengths),
        "acceptance_length": avg_accept,
        "verify_rate": sum(acceptance_lengths)
        / max(sum(proposal_lengths) + len(proposal_lengths), 1),
        "new_tokens": ids.size(1) - prompt_len,
    }
    return ids, stats


def n_layers(model) -> int:
    return len(model.transformer.h)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="Once upon a time, in a small village,")
    parser.add_argument("--model", default="gpt2", help="single model used as both draft and target")
    parser.add_argument("--exit-layer", type=int, default=6,
                        help="draft uses the first this-many layers (default 6 of 12 for gpt2)")
    parser.add_argument("--gamma", type=int, default=4, help="draft tokens proposed per round")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.7, help="0 = greedy")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device).eval()
    n_layer = n_layers(model)
    exit_layer = max(1, min(args.exit_layer, n_layer))

    print(f"device: {device}")
    print(f"model: {args.model}  ({n_layer} layers)")
    print(f"draft = first {exit_layer} layers   target = all {n_layer} layers   gamma = {args.gamma}\n")

    input_ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)

    torch.manual_seed(args.seed)
    t0 = time.time()
    base_ids = baseline_generate(model, tokenizer, input_ids, args.max_new_tokens, args.temperature, n_layer)
    base_time = time.time() - t0
    base_new = base_ids.size(1) - input_ids.size(1)

    torch.manual_seed(args.seed)
    t0 = time.time()
    spec_ids, stats = self_speculative_generate(
        model, tokenizer, input_ids, args.max_new_tokens, args.gamma, exit_layer, args.temperature, n_layer
    )
    spec_time = time.time() - t0

    print("=" * 70)
    print(f"BASELINE (full {n_layer}-layer model, 1 forward / token)")
    print("-" * 70)
    print(tokenizer.decode(base_ids[0], skip_special_tokens=True))
    print(f"\n  {base_new} tokens in {base_time:.2f}s  ({base_new / base_time:.1f} tok/s)\n")

    print("=" * 70)
    print(f"SELF-SPECULATIVE (draft = first {exit_layer} layers, verify = full)")
    print("-" * 70)
    print(tokenizer.decode(spec_ids[0], skip_special_tokens=True))
    print(f"\n  {stats['new_tokens']} tokens in {spec_time:.2f}s  "
          f"({stats['new_tokens'] / spec_time:.1f} tok/s, {stats['rounds']} full passes)")
    print(f"  accept_len  = {stats['acceptance_length']:.2f}  (tokens per full forward pass)")
    print(f"  verify_rate = {stats['verify_rate']:.3f}")
    print("=" * 70)
    print(
        "\nTry: --exit-layer 3 (worse draft, fewer accepts) vs --exit-layer 9\n"
        "(better draft, more accepts but pricier). The best exit depth is the\n"
        "one that maximizes accepted-tokens-per-unit-compute. With an UNTRAINED\n"
        "early exit, accept_len is modest; LayerSkip's contribution is *training*\n"
        "the model so its early layers draft well -- the same 'make the draft\n"
        "better' goal DeepSpec pursues, but folded into one model.\n"
    )


if __name__ == "__main__":
    main()
