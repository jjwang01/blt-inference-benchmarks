"""BLT quantization: component-wise FP8/INT8 (torchao) + hash-table INT8/INT4.

Variants applied to fresh loads of itazap/blt-{1b,7b}-hf, measured with
serving2 FastBLT (split B1 / graph B8, eager fallback labeled), WikiText BPB
(22KB, 1000-byte chunks), greedy match vs bf16 reference, resident memory.
Writes quant_results.json incrementally.
"""
import gc, json, math, os, statistics, sys, time, traceback
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from serving2_decode import FastBLT, make_prompts

RESULTS = {}
if os.path.exists("quant_results.json"):
    RESULTS = json.load(open("quant_results.json"))

def save(key, val):
    RESULTS[key] = val
    json.dump(RESULTS, open("quant_results.json", "w"), indent=1)
    print("CELL", key, json.dumps(val)[:600], flush=True)

def sync():
    torch.cuda.synchronize()

def load(mid):
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(
        mid, dtype=torch.bfloat16, device_map="cuda").eval()
    return tok, model

def prompts(tok, B):
    ps = make_prompts(225, 8)
    ids = [tok(p, return_tensors="pt")["input_ids"].to("cuda") for p in ps]
    return [ids[i % 8] for i in range(B)]

def resident_gb(model):
    seen, tot = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        try:
            st = t.untyped_storage()
            if st.data_ptr() in seen:
                continue
            seen.add(st.data_ptr()); tot += st.nbytes()
        except Exception:
            tot += t.numel() * t.element_size()
    return round(tot / 1e9, 3)

# ---------------- hash embedding quantization ----------------
class QuantEmbedding(nn.Module):
    """Per-row symmetric INT8 (or packed INT4) embedding, dequant on gather."""
    def __init__(self, emb, bits=8):
        super().__init__()
        w = emb.weight.detach()
        self.bits = bits
        self.embedding_dim = w.shape[1]
        qmax = 127 if bits == 8 else 7
        dev = w.device
        scales, qs = [], []
        for i in range(0, w.shape[0], 100000):  # chunked, CPU math
            c = w[i:i + 100000].float().cpu()
            s = (c.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)
            q = torch.round(c / s).clamp(-qmax - 1 if bits == 8 else -8, qmax)
            scales.append(s.to(torch.bfloat16))
            if bits == 8:
                qs.append(q.to(torch.int8))
            else:
                qi = (q + 8).to(torch.uint8)
                qs.append(qi[:, 0::2] | (qi[:, 1::2] << 4))
        self.register_buffer("scale", torch.cat(scales).to(dev))
        self.register_buffer("qweight", torch.cat(qs).to(dev))
    def forward(self, idx):
        if self.bits == 8:
            w = self.qweight[idx].to(torch.bfloat16)
        else:
            p = self.qweight[idx]
            lo = (p & 0xF).to(torch.int16) - 8
            hi = (p >> 4).to(torch.int16) - 8
            w = torch.stack([lo, hi], dim=-1).flatten(-2).to(torch.bfloat16)
        return w * self.scale[idx]

def quantize_hash(model, bits):
    b = model.model
    old = b.encoder_hash_tok_embedding
    before = old.weight.numel() * 2
    q = QuantEmbedding(old, bits=bits).to(old.weight.device)
    b.encoder_hash_tok_embedding = q
    after = q.qweight.numel() * q.qweight.element_size() + \
        q.scale.numel() * 2
    return {"hash_bytes_before": before, "hash_bytes_after": int(after)}

# ---------------- torchao linear quantization ----------------
def quantize_linears(model, prefixes, kind):
    from torchao.quantization import (quantize_, Float8DynamicActivationFloat8WeightConfig,
        Int8WeightOnlyConfig)
    cfg = (Float8DynamicActivationFloat8WeightConfig()
           if kind == "fp8" else Int8WeightOnlyConfig())
    def filt(mod, fqn):
        return isinstance(mod, nn.Linear) and any(
            fqn.startswith(p) for p in prefixes)
    quantize_(model, cfg, filter_fn=filt)

GLOBAL = ["model.global_transformer"]
LOCAL = ["model.local_encoder", "model.local_decoder", "model.patcher"]

VARIANTS = {
    "bf16": lambda m: {},
    "global_fp8": lambda m: quantize_linears(m, GLOBAL, "fp8") or {},
    "global_int8wo": lambda m: quantize_linears(m, GLOBAL, "int8") or {},
    "hash_int8": lambda m: quantize_hash(m, 8),
    "hash_int4": lambda m: quantize_hash(m, 4),
    "local_patcher_int8": lambda m: quantize_linears(m, LOCAL, "int8") or {},
    "combined_fp8_hash8_local8": lambda m: (
        quantize_linears(m, GLOBAL, "fp8"),
        quantize_linears(m, LOCAL, "int8"),
        quantize_hash(m, 8))[2],
}

# ---------------- measurement ----------------
def time_decode(model, ids, mode, reps=3):
    pres, decs, out0 = [], [], None
    for r in range(reps):
        fb = FastBLT(model, mode=mode)
        sync(); t0 = time.perf_counter()
        fb.prefill(ids); sync(); pres.append(time.perf_counter() - t0)
        sync(); t0 = time.perf_counter()
        fb.decode_steps(127); sync(); decs.append(time.perf_counter() - t0)
        out0 = fb.out_buf[0, :128].tolist()
    B = len(ids); dec = statistics.median(decs)
    return {"mode": mode, "prefill_s": round(statistics.median(pres), 3),
            "agg_Bps": round(B * 127 / dec), "per_seq_Bps": round(127 / dec, 1),
            "row0": out0}

@torch.no_grad()
def bpb(model, tok, text, chunk=1000):
    raw = text.encode(); tot_nll, tot_b = 0.0, 0
    for i in range(0, len(raw), chunk):
        c = raw[i:i + chunk].decode("utf-8", "ignore")
        if len(c) < 16:
            continue
        ids = tok(c, return_tensors="pt")["input_ids"].to("cuda")
        logits = model(ids, use_cache=False).logits[0].float()
        lp = torch.log_softmax(logits[:-1], -1)
        tgt = ids[0, 1:]
        tot_nll -= lp.gather(1, tgt.unsqueeze(1)).sum().item()
        tot_b += len(c.encode()) - 1
    return round(tot_nll / math.log(2) / tot_b, 4)

def wiki_text(nbytes=22000):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                      split="test", streaming=True)
    out = ""
    for row in ds:
        out += row["text"]
        if len(out.encode()) >= nbytes:
            break
    return out

def run_variant(mid, name, wiki, ref_row0, do_b8):
    if "hash" in name:  # quantize hash on CPU first (7B OOMs otherwise)
        tok = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForCausalLM.from_pretrained(
            mid, dtype=torch.bfloat16).eval()
        bits = 4 if "hash_int4" in name else 8
        extra = quantize_hash(model, bits)
        model = model.to("cuda")
        if name.startswith("combined"):
            quantize_linears(model, GLOBAL, "fp8")
            if "local8" in name:
                quantize_linears(model, LOCAL, "int8")
    else:
        tok, model = load(mid)
        extra = VARIANTS[name](model) or {}
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    res = {"resident_gb": resident_gb(model), **extra}
    ids1 = prompts(tok, 1)
    for mode in ("split", "eager"):
        try:
            r = time_decode(model, ids1, mode)
            res["b1"] = {k: v for k, v in r.items() if k != "row0"}
            res["row0"] = r["row0"]
            break
        except Exception as e:
            res[f"b1_{mode}_error"] = f"{type(e).__name__}: {e}"[:300]
            traceback.print_exc()
            gc.collect(); torch.cuda.empty_cache()
    if ref_row0 and "row0" in res:
        m = sum(a == b for a, b in zip(res["row0"], ref_row0))
        res["greedy_match_frac"] = round(m / len(ref_row0), 3)
        res["first_diverge"] = next((k for k, (a, b) in
            enumerate(zip(res["row0"], ref_row0)) if a != b), None)
    if do_b8:
        try:
            r = time_decode(model, prompts(tok, 8), "graph", reps=2)
            res["b8"] = {k: v for k, v in r.items() if k != "row0"}
        except Exception as e:
            res["b8_graph_error"] = f"{type(e).__name__}: {e}"[:300]
            traceback.print_exc()
            gc.collect(); torch.cuda.empty_cache()
            try:
                r = time_decode(model, prompts(tok, 8), "eager", reps=2)
                res["b8"] = {k: v for k, v in r.items() if k != "row0"}
            except Exception as e2:
                res["b8_eager_error"] = f"{type(e2).__name__}: {e2}"[:300]
    try:
        res["wikitext_bpb"] = bpb(model, tok, wiki)
    except Exception as e:
        res["bpb_error"] = f"{type(e).__name__}: {e}"[:300]
        traceback.print_exc()
    res["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    del model; gc.collect(); torch.cuda.empty_cache()
    return res

def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "1b"
    wiki = wiki_text()
    save("meta", {"gpu": torch.cuda.get_device_name(0),
                  "torch": torch.__version__, "wiki_bytes": len(wiki.encode())})
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    if which == "1b":
        mid = "itazap/blt-1b-hf"
        ref = RESULTS.get("blt1b_bf16", {}).get("row0")
        for name in (only or list(VARIANTS)):
            print("VARIANT", name, flush=True)
            r = run_variant(mid, name, wiki, ref, do_b8=True)
            if name == "bf16":
                ref = r.get("row0")
            save(f"blt1b_{name}", r)
    else:
        mid = "itazap/blt-7b-hf"
        ref = RESULTS.get("blt7b_bf16", {}).get("row0")
        for name in (only or ["bf16", "global_fp8", "hash_int8",
                     "combined_fp8_hash8_local8"]):
            print("VARIANT", name, flush=True)
            r = run_variant(mid, name, wiki, ref, do_b8=False)
            if name == "bf16":
                ref = r.get("row0")
            save(f"blt7b_{name}", r)
    print("DONE", which, flush=True)

if __name__ == "__main__":
    main()
