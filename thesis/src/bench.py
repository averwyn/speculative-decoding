import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

DEFAULT_LOCAL_CACHE_DIR = r"D:\hf_cache"


@torch.inference_mode()
def bench(model_name="HuggingFaceTB/SmolLM2-360M", prompt="Hello", max_new_tokens=128, device="cuda"):
    common_kwargs = {"cache_dir": DEFAULT_LOCAL_CACHE_DIR, "local_files_only": True}
    tok = AutoTokenizer.from_pretrained(model_name, **common_kwargs)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name, **common_kwargs).to(device).eval()
    inputs = tok(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]

    # Prefill
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    out = model(input_ids=input_ids, use_cache=True)
    if device == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()

    past = out.past_key_values
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    # First decode step (TTFT proxy in token-by-token loop)
    if device == "cuda":
        torch.cuda.synchronize()
    t2 = time.time()
    out = model(input_ids=next_token, past_key_values=past, use_cache=True)
    if device == "cuda":
        torch.cuda.synchronize()
    t3 = time.time()

    past = out.past_key_values
    generated = 1

    # Remaining decode steps
    if device == "cuda":
        torch.cuda.synchronize()
    t4 = time.time()
    cur = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    for _ in range(max_new_tokens - 1):
        out = model(input_ids=cur, past_key_values=past, use_cache=True)
        past = out.past_key_values
        cur = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated += 1
    if device == "cuda":
        torch.cuda.synchronize()
    t5 = time.time()

    prefill = t1 - t0
    ttft = t3 - t2
    decode_total = t5 - t4
    tpot = decode_total / max(generated, 1)

    print(f"model={model_name} device={device}")
    print(f"prefill(s)={prefill:.4f}")
    print(f"ttft(s)={ttft:.4f}")
    print(f"decode_total(s)={decode_total:.4f} for {generated} tokens")
    print(f"tpot(ms/token)={tpot*1000:.2f}  tokens/s={1/tpot:.2f}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bench(
        model_name="HuggingFaceTB/SmolLM2-360M",
        prompt="Explain speculative decoding in simple terms:",
        max_new_tokens=128,
        device=device,
    )
