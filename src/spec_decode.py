import time
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def _truncate_past(past_key_values, new_len: int):
    """Truncate KV cache to sequence length new_len (GPT-like legacy cache)."""
    if past_key_values is None:
        return None
    new_past = []
    for layer in past_key_values:
        k, v = layer[0], layer[1]  # GPT-like: (k, v)
        k = k[:, :, :new_len, :].contiguous()
        v = v[:, :, :new_len, :].contiguous()
        if len(layer) == 2:
            new_past.append((k, v))
        else:
            new_past.append((k, v, *layer[2:]))
    return tuple(new_past)


@torch.inference_mode()
def speculative_greedy_generate(
    prompt: str,
    draft_name: str = "distilgpt2",
    target_name: str = "gpt2-medium",
    max_new_tokens: int = 128,
    k: int = 8,
    device: str = "cuda",
):
    tok = AutoTokenizer.from_pretrained(target_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    draft = AutoModelForCausalLM.from_pretrained(draft_name).to(device).eval()
    target = AutoModelForCausalLM.from_pretrained(target_name).to(device).eval()

    inputs = tok(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]
    prompt_len = input_ids.shape[1]

    stats = {
        "proposed_tokens": 0,
        "accepted_tokens": 0,
        "blocks_verified": 0,
        "target_prefill": 0,
        "target_verify": 0,
        "target_step": 0,
        "draft_prefill": 0,
        "draft_step": 0,
    }

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()

    d_out = draft(input_ids=input_ids, use_cache=True)
    stats["draft_prefill"] += 1
    t_out = target(input_ids=input_ids, use_cache=True)
    stats["target_prefill"] += 1

    d_past, t_past = d_out.past_key_values, t_out.past_key_values

    next_token = t_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    generated = []
    total_len = prompt_len

    while len(generated) < max_new_tokens:
        proposed = []
        cur = next_token
        for _ in range(k):
            d_step = draft(input_ids=cur, past_key_values=d_past, use_cache=True)
            stats["draft_step"] += 1
            d_past = d_step.past_key_values
            cur = d_step.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            proposed.append(cur)
            if len(generated) + len(proposed) >= max_new_tokens:
                break

        prop_ids = torch.cat(proposed, dim=1)
        m = prop_ids.shape[1]
        stats["proposed_tokens"] += m

        t_block = target(input_ids=prop_ids, past_key_values=t_past, use_cache=True)
        stats["target_verify"] += 1
        stats["blocks_verified"] += 1

        t_logits = t_block.logits
        t_past_after_block = t_block.past_key_values

        accept = 0
        for i in range(m):
            pred = t_logits[:, i, :].argmax(dim=-1, keepdim=True)
            if pred.item() == prop_ids[:, i].item():
                accept += 1
            else:
                break

        stats["accepted_tokens"] += accept

        if accept == m:
            generated.extend(prop_ids[0].tolist())
            total_len += m
            t_past = t_past_after_block

            if len(generated) >= max_new_tokens:
                break

            extra = t_logits[:, -1, :].argmax(dim=-1, keepdim=True)

            t_step = target(input_ids=extra, past_key_values=t_past, use_cache=True)
            stats["target_step"] += 1
            t_past = t_step.past_key_values

            d_step = draft(input_ids=extra, past_key_values=d_past, use_cache=True)
            stats["draft_step"] += 1
            d_past = d_step.past_key_values

            generated.append(extra.item())
            total_len += 1

            next_token = t_step.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        else:
            if accept > 0:
                generated.extend(prop_ids[0, :accept].tolist())
                total_len += accept

            t_past = _truncate_past(t_past_after_block, total_len)
            d_past = _truncate_past(d_past, total_len)

            chosen = t_logits[:, accept, :].argmax(dim=-1, keepdim=True)

            t_step = target(input_ids=chosen, past_key_values=t_past, use_cache=True)
            stats["target_step"] += 1
            t_past = t_step.past_key_values

            d_step = draft(input_ids=chosen, past_key_values=d_past, use_cache=True)
            stats["draft_step"] += 1
            d_past = d_step.past_key_values

            generated.append(chosen.item())
            total_len += 1

            next_token = t_step.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        if len(generated) >= max_new_tokens:
            break

    if device == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()

    full = torch.cat(
        [input_ids, torch.tensor([generated], device=device, dtype=input_ids.dtype)],
        dim=1
    )
    text = tok.decode(full[0], skip_special_tokens=True)
    elapsed = t1 - t0

    proposed = stats["proposed_tokens"]
    accepted = stats["accepted_tokens"]
    accept_rate = (accepted / proposed) if proposed > 0 else 0.0
    avg_accept_per_verify = (accepted / stats["blocks_verified"]) if stats["blocks_verified"] > 0 else 0.0

    report = {
        "elapsed": elapsed,
        "new_tokens": len(generated),
        "tokens_per_s": (len(generated) / elapsed) if elapsed > 0 else 0.0,
        **stats,
        "accept_rate": accept_rate,
        "avg_accept_per_verify": avg_accept_per_verify,
    }
    return text, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", default="distilgpt2")
    parser.add_argument("--target", default="gpt2-medium")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--prompt", default="Explain speculative decoding in simple terms:")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    text, r = speculative_greedy_generate(
        prompt=args.prompt,
        draft_name=args.draft,
        target_name=args.target,
        max_new_tokens=args.max_new_tokens,
        k=args.k,
        device=device,
    )

    print(text)
    print(f"\nmode=spec_greedy draft={args.draft} target={args.target} k={args.k} device={device}")
    print(f"new_tokens={r['new_tokens']} time={r['elapsed']:.3f}s tokens/s={r['tokens_per_s']:.2f}")

    target_total = r["target_prefill"] + r["target_verify"] + r["target_step"]
    draft_total = r["draft_prefill"] + r["draft_step"]

    print("\n[stats]")
    print(f"proposed_tokens={r['proposed_tokens']}")
    print(f"accepted_tokens={r['accepted_tokens']}")
    print(f"accept_rate={r['accept_rate']*100:.2f}%")
    print(f"blocks_verified={r['blocks_verified']}  avg_accept_per_verify={r['avg_accept_per_verify']:.2f}")
    print(f"target_calls: prefill={r['target_prefill']} verify={r['target_verify']} step={r['target_step']}  total={target_total}")
    print(f"draft_calls:  prefill={r['draft_prefill']} step={r['draft_step']}  total={draft_total}")


if __name__ == "__main__":
    main()
