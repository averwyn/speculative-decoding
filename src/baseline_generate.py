import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "gpt2-medium"
    prompt = "Explain speculative decoding in simple terms:"
    max_new_tokens = 128

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()
    inputs = tok(prompt, return_tensors="pt").to(device)

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    if device == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()

    new_tokens = out.shape[1] - inputs["input_ids"].shape[1]
    elapsed = t1 - t0
    print(f"mode=baseline_generate model={model_name} device={device}")
    print(f"new_tokens={new_tokens} time={elapsed:.3f}s tokens/s={new_tokens/elapsed:.2f}")


if __name__ == "__main__":
    main()
