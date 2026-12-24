"""Wall-clock inference benchmark: BLT vs BPE causal LMs.

Measures prefill (forward over a fixed prompt) and decode (greedy generation)
in bytes/sec so byte-level and token-level models are comparable.

Usage:
    python bench.py --model itazap/blt-1b-hf --label blt-1b
    python bench.py --model meta-llama/Llama-3.2-1B --label llama-3.2-1b

Results are appended as JSON lines to bench_results.jsonl.
"""
import argparse
import json
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = {
    "prose": (
        "The history of the steam engine stretches back into the first century AD, "
        "but it was only in the eighteenth century that practical engines began to "
        "power factories, mines, and locomotives across Britain and then the world. "
    ),
    "code": (
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n"
        "    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n"
        "    middle = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n"
        "    return quicksort(left) + middle + quicksort(right)\n"
    ),
    "multilingual": (
        "人工知能は急速に発展しており、自然言語処理の分野では大きな進歩が見られます。"
        "機械学習モデルは大量のデータを学習し、翻訳や要約などのタスクを実行できます。"
    ),
}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn, repeats):
    times = []
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        out = fn()
        sync()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--prompt-bytes", type=int, default=4096)
    ap.add_argument("--gen-units", type=int, default=512,
                    help="max_new_tokens (bytes for BLT, tokens for BPE)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--use-cache", action="store_true",
                    help="enable KV cache in generate (BLT HF path may require off)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=device
    ).eval()
    n_params = sum(p.numel() for p in model.parameters())

    results = {"label": args.label, "model": args.model, "device": device,
               "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
               "params": n_params, "use_cache": args.use_cache, "prompts": {}}

    for name, seed in PROMPTS.items():
        text = (seed * (args.prompt_bytes // len(seed.encode()) + 1))
        text = text.encode()[: args.prompt_bytes].decode("utf-8", "ignore")
        inputs = tok(text, return_tensors="pt").to(device)
        prompt_bytes = len(text.encode())

        with torch.no_grad():
            # warmup
            model(**inputs, use_cache=False)
            sync()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()

            prefill_s, _ = timed(lambda: model(**inputs, use_cache=False), args.repeats)

            def gen():
                return model.generate(
                    **inputs, max_new_tokens=args.gen_units, do_sample=False,
                    use_cache=args.use_cache,
                    pad_token_id=tok.eos_token_id,
                )

            gen_s, out_ids = timed(gen, max(3, args.repeats // 2 + 1))

        new_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        gen_bytes = len(tok.decode(new_ids).encode())
        decode_s = max(gen_s - prefill_s, 1e-9)
        entry = {
            "prompt_bytes": prompt_bytes,
            "prompt_units": int(inputs["input_ids"].shape[1]),
            "prefill_s": prefill_s,
            "prefill_bytes_per_s": prompt_bytes / prefill_s,
            "gen_units": int(new_ids.shape[0]),
            "gen_bytes": gen_bytes,
            "decode_s_est": decode_s,
            "decode_bytes_per_s": gen_bytes / decode_s,
            "peak_mem_gb": (torch.cuda.max_memory_allocated() / 1e9
                            if device == "cuda" else None),
        }
        results["prompts"][name] = entry
        print(name, json.dumps(entry, indent=2))

    with open("bench_results.jsonl", "a") as f:
        f.write(json.dumps(results) + "\n")
    print("appended to bench_results.jsonl")


if __name__ == "__main__":
    main()
