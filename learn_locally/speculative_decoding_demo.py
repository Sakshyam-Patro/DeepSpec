"""Minimal, laptop-runnable speculative decoding demo.

This is a teaching companion to DeepSpec. The real repo trains *learned* draft
models (DSpark / DFlash / Eagle3) against a big target model and measures how
many proposed tokens the target accepts. That requires 8 GPUs and a ~38 TB
target cache, so you can't run it on a laptop.

But the *core mechanism* DeepSpec optimizes -- the draft/propose -> target/verify
-> accept-or-reject loop -- is small, exact, and runs fine on a CPU. This file
implements it with two tiny off-the-shelf models so you can watch it work:

    target model  (slow, authoritative):  gpt2        (~124M params)
    draft model   (fast, approximate):     distilgpt2  (~82M params)

Here, instead of *training* a draft model, we reuse a smaller pretrained model
as the draft. The accept/reject math is identical to what DeepSpec uses in
`deepspec/eval/base_evaluator.py::verify_draft_tokens`. The key guarantee:
**the output distribution is exactly the target model's** -- speculative
decoding only changes *speed*, never *what* gets generated.

Run:
    python -m pip install torch transformers      # if you don't have them
    python learn_locally/speculative_decoding_demo.py
    python learn_locally/speculative_decoding_demo.py --prompt "The future of AI is" --gamma 4

What to watch: the `accept_len` number. That is the single metric the entire
DeepSpec project exists to push higher. A better-trained draft model => higher
accept_len => more target tokens produced per expensive target forward pass.
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device() -> torch.device:
    """Auto-detect the best available device, defaulting to safe CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Apple Silicon (M-series) GPU via Metal.
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def logits_to_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Convert logits to a probability distribution.

    Mirrors deepspec/utils/sampling.py. temperature<=0 means greedy (argmax),
    which we express as a near one-hot distribution so the rest of the math is
    unchanged.
    """
    if temperature <= 0.0:
        probs = torch.zeros_like(logits)
        probs.scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1.0)
        return probs
    return F.softmax(logits / temperature, dim=-1)


def sample_from_probs(probs: torch.Tensor) -> torch.Tensor:
    """Sample one token id from a [.., vocab] probability tensor."""
    flat = probs.reshape(-1, probs.size(-1))
    idx = torch.multinomial(flat, num_samples=1)
    return idx.reshape(probs.shape[:-1])


@torch.inference_mode()
def baseline_generate(target, tokenizer, input_ids, max_new_tokens, temperature, device):
    """Plain autoregressive decoding with the target model only.

    One target forward pass per token. This is the slow baseline that
    speculative decoding speeds up while producing the *same* distribution.
    """
    ids = input_ids.clone()
    eos = tokenizer.eos_token_id
    for _ in range(max_new_tokens):
        logits = target(ids).logits[:, -1, :]
        probs = logits_to_probs(logits, temperature)
        nxt = sample_from_probs(probs).unsqueeze(0)
        ids = torch.cat([ids, nxt], dim=1)
        if eos is not None and int(nxt.item()) == eos:
            break
    return ids


@torch.inference_mode()
def speculative_generate(
    target, draft, tokenizer, input_ids, max_new_tokens, gamma, temperature, device
):
    """Speculative decoding: draft proposes `gamma` tokens, target verifies all
    of them in a single forward pass, accept/reject keeps the target's exact
    distribution.

    This is a from-scratch, cache-free version (recomputes context each step) so
    it is short and easy to read. DeepSpec's production loop in
    base_evaluator.py uses a KV cache and is far more optimized, but the
    accept/reject math below is line-for-line the same idea.

    Returns (output_ids, stats).
    """
    ids = input_ids.clone()
    eos = tokenizer.eos_token_id
    prompt_len = ids.size(1)

    acceptance_lengths: list[int] = []   # accepted draft tokens + 1 bonus, per round
    proposal_lengths: list[int] = []     # draft tokens proposed per round

    while ids.size(1) - prompt_len < max_new_tokens:
        # ---- 1. DRAFT: propose gamma tokens autoregressively, recording q ----
        draft_ids = ids.clone()
        draft_probs = []  # q distribution that each proposed token was drawn from
        proposed = []
        for _ in range(gamma):
            q_logits = draft(draft_ids).logits[:, -1, :]
            q = logits_to_probs(q_logits, temperature)
            tok = sample_from_probs(q).unsqueeze(0)
            draft_probs.append(q)
            proposed.append(tok)
            draft_ids = torch.cat([draft_ids, tok], dim=1)
        draft_probs = torch.cat(draft_probs, dim=0)          # [gamma, vocab]
        proposed = torch.cat(proposed, dim=1)                # [1, gamma]

        # ---- 2. VERIFY: ONE target forward pass over prefix + all gamma drafts.
        # This is the whole point: the target scores gamma+1 positions at the
        # cost of a single (parallel) forward pass instead of gamma sequential
        # passes.
        verify_ids = torch.cat([ids, proposed], dim=1)
        t_logits = target(verify_ids).logits[0]              # [seq, vocab]
        # Target distribution p at each position where a draft token sits, plus
        # one extra position for the "bonus" token after the last draft token.
        p_all = logits_to_probs(t_logits[ids.size(1) - 1 :], temperature)  # [gamma+1, vocab]

        # ---- 3. ACCEPT / REJECT (the exact speculative sampling rule) ----
        # For each draft token x_i ~ q_i, accept with prob min(1, p_i(x_i)/q_i(x_i)).
        # On the first rejection, resample from the residual distribution
        # normalize(max(0, p_i - q_i)) and stop. This guarantees the final
        # samples are distributed exactly as the target p.
        n_accept = 0
        next_token = None
        for i in range(gamma):
            xi = int(proposed[0, i].item())
            p_i = p_all[i]
            q_i = draft_probs[i]
            if temperature <= 0.0:
                # Greedy: accept iff draft picked the target's argmax token.
                accept = xi == int(p_i.argmax().item())
            else:
                ratio = (p_i[xi] / q_i[xi].clamp_min(1e-8)).clamp(max=1.0)
                accept = bool(torch.rand(1, device=device).item() < ratio.item())
            if accept:
                n_accept += 1
                continue
            # Rejected at position i: sample the replacement from the residual.
            residual = (p_i - q_i).clamp_min(0.0)
            if residual.sum() <= 0:
                residual = p_i
            residual = residual / residual.sum()
            next_token = sample_from_probs(residual).view(1, 1)
            break

        if next_token is None:
            # All gamma drafts accepted -> sample a free "bonus" token from the
            # target's distribution at the trailing position. Net: gamma+1 tokens
            # from one target forward pass.
            next_token = sample_from_probs(p_all[gamma]).view(1, 1)

        accepted = proposed[:, :n_accept]
        ids = torch.cat([ids, accepted, next_token], dim=1)
        proposal_lengths.append(gamma)
        acceptance_lengths.append(n_accept + 1)

        if eos is not None and (
            int(next_token.item()) == eos
            or (n_accept > 0 and eos in accepted[0].tolist())
        ):
            break

    avg_accept = sum(acceptance_lengths) / max(len(acceptance_lengths), 1)
    stats = {
        "rounds": len(acceptance_lengths),
        "acceptance_length": avg_accept,              # tokens committed per target pass
        "proposed_per_round": gamma,
        "verify_rate": sum(acceptance_lengths) / max(sum(proposal_lengths) + len(proposal_lengths), 1),
        "new_tokens": ids.size(1) - prompt_len,
    }
    return ids, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="Once upon a time, in a small village,")
    parser.add_argument("--target", default="gpt2", help="authoritative (slow) model")
    parser.add_argument("--draft", default="distilgpt2", help="fast approximate model")
    parser.add_argument("--gamma", type=int, default=4, help="draft tokens proposed per round")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.7, help="0 = greedy")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    print(f"device: {device}")
    print(f"target: {args.target}   draft: {args.draft}   gamma: {args.gamma}\n")

    tokenizer = AutoTokenizer.from_pretrained(args.target)
    target = AutoModelForCausalLM.from_pretrained(args.target).to(device).eval()
    draft = AutoModelForCausalLM.from_pretrained(args.draft).to(device).eval()

    input_ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)

    # --- Baseline: target-only autoregressive decoding ---
    torch.manual_seed(args.seed)
    t0 = time.time()
    base_ids = baseline_generate(
        target, tokenizer, input_ids, args.max_new_tokens, args.temperature, device
    )
    base_time = time.time() - t0
    base_new = base_ids.size(1) - input_ids.size(1)

    # --- Speculative decoding ---
    torch.manual_seed(args.seed)
    t0 = time.time()
    spec_ids, stats = speculative_generate(
        target, draft, tokenizer, input_ids, args.max_new_tokens,
        args.gamma, args.temperature, device,
    )
    spec_time = time.time() - t0

    print("=" * 70)
    print("BASELINE (target only, 1 forward pass / token)")
    print("-" * 70)
    print(tokenizer.decode(base_ids[0], skip_special_tokens=True))
    print(f"\n  {base_new} tokens in {base_time:.2f}s  "
          f"({base_new / base_time:.1f} tok/s, {base_new} target passes)\n")

    print("=" * 70)
    print("SPECULATIVE (draft proposes, target verifies in batches)")
    print("-" * 70)
    print(tokenizer.decode(spec_ids[0], skip_special_tokens=True))
    print(f"\n  {stats['new_tokens']} tokens in {spec_time:.2f}s  "
          f"({stats['new_tokens'] / spec_time:.1f} tok/s, {stats['rounds']} target passes)")
    print(f"  accept_len = {stats['acceptance_length']:.2f}  "
          f"(tokens committed per target forward pass; higher = faster)")
    print(f"  verify_rate = {stats['verify_rate']:.3f}  "
          f"(fraction of proposed work that landed)")
    print("=" * 70)
    print(
        "\nNote: with these tiny CPU models the wall-clock may not beat the\n"
        "baseline -- the overhead of two models on CPU dominates. What matters\n"
        "for learning is `accept_len`: that is exactly the quantity a *trained*\n"
        "DeepSpec draft model maximizes. On real hardware with a good draft\n"
        "model, accept_len of 3-5 turns into a 2-3x real speedup.\n"
    )


if __name__ == "__main__":
    main()
