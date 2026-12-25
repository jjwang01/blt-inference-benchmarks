"""Iso-FLOP BLT vs BPE training comparison (~100M scale).

Same FineWeb-Edu bytes, BPB-vs-cumulative-FLOPs curves.
BLT: HF BltForCausalLM, global d768x12, local enc d512x1 / dec d512x4,
hash tables 6x100k rows, entropy patch lengths precomputed with frozen
facebook/blt-entropy (threshold 1.335), patcher excluded from training.
BPE: Llama d768x10, 32k BPE trained on corpus slice, tied embeddings.
FLOPs analytic: 6 * (active params) * units; BLT active/byte =
global/patch_len + local; BPE active/token = total params (tied head).
"""
import json, math, os, random, time
import numpy as np
import torch
import torch.nn.functional as F

DEV = "cuda"
ROOT = "/workspace"
DATA = f"{ROOT}/data/train.txt"
LOG = f"{ROOT}/curves.jsonl"
RESULTS = f"{ROOT}/train_results.json"
CTX_B = 2048          # bytes context (BLT)
CTX_T = 512           # tokens context (BPE, ~2048 bytes)
VAL_BYTES = 2_000_000
THR = 1.335442066192627
results = {"design": {}, "curves": [], "final_eval": {}}

def log_curve(**kw):
    results["curves"].append(kw)
    with open(LOG, "a") as f:
        f.write(json.dumps(kw) + "\n")
    save_results()
    print("CURVE", kw, flush=True)

def save_results():
    with open(RESULTS, "w") as f:
        json.dump(results, f, indent=1)

# ---------------- data ----------------
def load_corpus():
    raw = np.fromfile(DATA, dtype=np.uint8)
    print("corpus bytes", len(raw), flush=True)
    val = raw[:VAL_BYTES].copy()
    train = raw[VAL_BYTES:]
    return train, val

def byte_chunks(arr, n_chunks, rng):
    starts = rng.integers(0, len(arr) - CTX_B - 1, size=n_chunks)
    x = np.stack([arr[s:s + CTX_B] for s in starts]).astype(np.int64) + 4
    x[:, 0] = 1  # BOS
    return torch.from_numpy(x)

# ---------------- patcher ----------------
def load_patcher():
    # facebook/blt-entropy is gated; patcher weights extracted from
    # public itazap/blt-1b-hf mirror into /workspace/patcher.safetensors
    from safetensors.torch import load_file
    from transformers import BltPatcher, BltPatcherConfig
    conv = load_file("/workspace/patcher.safetensors")
    cfg = BltPatcherConfig(vocab_size=260, hidden_size=768, intermediate_size=2048,
                           num_hidden_layers=14, num_attention_heads=12,
                           max_position_embeddings=8192, tie_word_embeddings=False)
    m = BltPatcher(cfg)
    missing, unexpected = m.load_state_dict(conv, strict=False)
    print("patcher missing", len(missing), "unexpected", len(unexpected), flush=True)
    return m.to(DEV, torch.bfloat16).eval()

@torch.no_grad()
def patch_lengths_for(patcher, x):
    """x: [B,2048] ids. Entropy computed in 512-byte windows (patcher
    degrades beyond ~700 positions); window boundary forces a patch break.
    Returns padded [B,P] lengths summing to 2048, avg patch bytes."""
    B, L = x.shape
    W = 512
    xw = x.reshape(B * (L // W), W).clone()
    xw[:, 0] = 1  # BOS per window
    ent = patcher(input_ids=xw)[0].float().cpu().numpy()
    ent = ent.reshape(B, L // W, W)
    lengths = []
    for b in range(B):
        lens = []
        for w in range(L // W):
            bounds = [0] + [i for i in range(1, W) if ent[b, w, i] > THR] + [W]
            lens.extend(np.diff(bounds).tolist())
        lengths.append(np.array(lens))
    P = max(len(l) for l in lengths)
    pad = np.zeros((B, P), dtype=np.int64)
    for b, l in enumerate(lengths):
        pad[b, :len(l)] = l
    return torch.from_numpy(pad).to(DEV), float(np.mean([l.mean() for l in lengths]))

# ---------------- models ----------------
def make_blt():
    from transformers import BltConfig, BltForCausalLM
    from transformers.models.blt.configuration_blt import (
        BltLocalEncoderConfig, BltLocalDecoderConfig, BltGlobalTransformerConfig)
    enc = BltLocalEncoderConfig(hidden_size=512, hidden_size_global=768, num_hidden_layers=1,
                                num_attention_heads=8, num_key_value_heads=8, intermediate_size=1408)
    dec = BltLocalDecoderConfig(hidden_size=512, hidden_size_global=768, num_hidden_layers=4,
                                num_attention_heads=8, num_key_value_heads=8, intermediate_size=1408)
    glo = BltGlobalTransformerConfig(hidden_size=768, num_hidden_layers=12,
                                     num_attention_heads=12, num_key_value_heads=12,
                                     intermediate_size=2048)
    cfg = BltConfig(encoder_config=enc, decoder_config=dec, global_config=glo,
                    encoder_hash_byte_group_vocab=100002, patching_mode="entropy",
                    patch_size=4, max_position_embeddings=4096)
    m = BltForCausalLM(cfg)
    # remove randomly-init patcher; we supply precomputed patch_lengths
    if hasattr(m.model, "patcher"):
        m.model.patcher = None
    return m.to(DEV)

def make_bpe(vocab=32000):
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=768, intermediate_size=2048,
                      num_hidden_layers=10, num_attention_heads=12, num_key_value_heads=12,
                      max_position_embeddings=1024, tie_word_embeddings=True)
    return LlamaForCausalLM(cfg).to(DEV)

def param_breakdown(m):
    groups = {}
    for n, p in m.named_parameters():
        key = n.split(".")[1] if n.startswith("model.") else n.split(".")[0]
        groups[key] = groups.get(key, 0) + p.numel()
    return {k: round(v / 1e6, 2) for k, v in groups.items()}

# ---------------- eval ----------------
@torch.no_grad()
def eval_blt_bpb(model, patcher, arr, max_bytes=400_000):
    model.eval()
    n = min(len(arr), max_bytes) // CTX_B * CTX_B
    tot_nll, tot_bytes = 0.0, 0
    for s in range(0, n, 8 * CTX_B):
        chunks = []
        for i in range(s, min(s + 8 * CTX_B, n), CTX_B):
            c = arr[i:i + CTX_B].astype(np.int64) + 4
            c[0] = 1
            chunks.append(c)
        x = torch.from_numpy(np.stack(chunks)).to(DEV)
        pl, _ = patch_lengths_for(patcher, x)
        with torch.autocast(DEV, dtype=torch.bfloat16):
            out = model(input_ids=x, patch_lengths=pl)
        logits = out.logits[:, :-1].float()
        tgt = x[:, 1:]
        tot_nll += F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   tgt.reshape(-1), reduction="sum").item()
        tot_bytes += tgt.numel()
    model.train()
    return tot_nll / tot_bytes / math.log(2)

@torch.no_grad()
def eval_bpe_bpb(model, tok, text_bytes, max_bytes=400_000):
    model.eval()
    text = text_bytes[:max_bytes].decode("utf-8", errors="ignore")
    ids = np.array(tok.encode(text).ids, dtype=np.int64)
    tot_nll, tot_tok = 0.0, 0
    for s in range(0, len(ids) - CTX_T, 32 * CTX_T):
        batch = [ids[i:i + CTX_T] for i in range(s, min(s + 32 * CTX_T, len(ids) - CTX_T), CTX_T)]
        if not batch:
            break
        x = torch.from_numpy(np.stack(batch)).to(DEV)
        with torch.autocast(DEV, dtype=torch.bfloat16):
            out = model(input_ids=x)
        logits = out.logits[:, :-1].float()
        tot_nll += F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   x[:, 1:].reshape(-1), reduction="sum").item()
        tot_tok += x[:, 1:].numel()
    model.train()
    bytes_covered = len(text.encode()) * (tot_tok / max(len(ids), 1))
    return tot_nll / bytes_covered / math.log(2)

def get_eval_slices(val):
    slices = {"fineweb_val": val}
    try:
        from datasets import load_dataset
        wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        slices["wikitext"] = "\n".join(wt["text"][:2000]).encode()[:400_000]
    except Exception as e:
        print("wikitext fail", e, flush=True)
    rng = random.Random(0)
    noisy = bytearray(val[:400_000])
    for i in range(len(noisy)):
        if rng.random() < 0.02 and 97 <= noisy[i] <= 122:
            noisy[i] = rng.randint(97, 122)
    slices["noised"] = bytes(noisy)
    for lang in ["ja", "es", "ar"]:
        try:
            from datasets import load_dataset
            ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}",
                              split="train", streaming=True)
            buf = b""
            for ex in ds:
                buf += (ex["text"] + "\n").encode()
                if len(buf) > 400_000:
                    break
            slices[f"wiki_{lang}"] = buf[:400_000]
        except Exception as e:
            print(lang, "fail", e, flush=True)
    try:
        from datasets import load_dataset
        he = load_dataset("openai/openai_humaneval", split="test")
        slices["code"] = "\n".join(p + s for p, s in zip(he["prompt"], he["canonical_solution"])).encode()
    except Exception as e:
        print("code fail", e, flush=True)
    return {k: (np.frombuffer(v, dtype=np.uint8).copy() if isinstance(v, (bytes, bytearray)) else v)
            for k, v in slices.items()}

# ---------------- training ----------------
def train(model, name, steps, batch_fn, eval_fn, flops_per_step, lr=3e-4):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=0.1, fused=True)
    def lr_at(step):
        if step < 100:
            return lr * step / 100
        t = (step - 100) / max(steps - 100, 1)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))
    model.train()
    t0 = time.time(); ema = None
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, extra, nbytes = batch_fn()
        with torch.autocast(DEV, dtype=torch.bfloat16):
            out = model(input_ids=x, labels=x, **extra)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        ema = float(out.loss) if ema is None else 0.98 * ema + 0.02 * float(out.loss)
        if step % 100 == 0:
            print(f"{name} step {step}/{steps} loss {ema:.4f} "
                  f"{(time.time()-t0)/step:.2f}s/step", flush=True)
        if step % 1000 == 0 or step == steps:
            bpb = eval_fn()
            log_curve(model=name, step=step, bytes=int(nbytes * step),
                      cum_flops=flops_per_step * step, val_bpb=round(bpb, 4),
                      train_loss=round(ema, 4), elapsed_s=round(time.time() - t0))
            torch.save(model.state_dict(), f"{ROOT}/{name}_ckpt.pt")
    return time.time() - t0

def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    train_arr, val = load_corpus()
    patcher = load_patcher()
    slices = get_eval_slices(val)
    print("slices", {k: len(v) for k, v in slices.items()}, flush=True)

    # --- BLT first (riskier) ---
    blt = make_blt()
    pb = param_breakdown(blt)
    print("BLT params M", pb, flush=True)
    # probe patch length
    probe = byte_chunks(train_arr, 16, rng).to(DEV)
    _, avg_patch = patch_lengths_for(patcher, probe)
    print("avg patch bytes", avg_patch, flush=True)
    global_m = pb.get("global_transformer", 85) * 1e6
    local_m = (pb.get("local_encoder", 0) + pb.get("local_decoder", 0)) * 1e6
    blt_flops_per_byte = 6 * (global_m / avg_patch + local_m)
    B_BLT, STEPS_BLT = 8, 12000
    blt_bytes = B_BLT * CTX_B * STEPS_BLT
    blt_flops = blt_flops_per_byte * blt_bytes
    results["design"]["blt"] = {"params_M": pb, "avg_patch": avg_patch,
                                "flops_per_byte": blt_flops_per_byte,
                                "bytes": blt_bytes, "total_flops": blt_flops}
    save_results()

    def blt_batch():
        x = byte_chunks(train_arr, B_BLT, rng).to(DEV)
        pl, _ = patch_lengths_for(patcher, x)
        return x, {"patch_lengths": pl}, B_BLT * CTX_B
    t_blt = train(blt, "blt", STEPS_BLT, blt_batch,
                  lambda: eval_blt_bpb(blt, patcher, val),
                  blt_flops_per_byte * B_BLT * CTX_B)
    results["final_eval"]["blt"] = {k: round(eval_blt_bpb(blt, patcher, v), 4)
                                    for k, v in slices.items()}
    results["design"]["blt"]["train_s"] = t_blt
    save_results()
    print("BLT final", results["final_eval"]["blt"], flush=True)
    del blt; torch.cuda.empty_cache()

    # --- BPE tokenizer + encode ---
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    sample = train_arr[:60_000_000].tobytes().decode("utf-8", errors="ignore")
    tok.train_from_iterator([sample[i:i+1_000_000] for i in range(0, len(sample), 1_000_000)],
                            trainers.BpeTrainer(vocab_size=32000, special_tokens=["<bos>"]))
    tok.save(f"{ROOT}/bpe_tokenizer.json")
    print("tokenizer trained", flush=True)
    text = train_arr.tobytes().decode("utf-8", errors="ignore")
    parts = []
    for i in range(0, len(text), 5_000_000):
        parts.append(np.array(tok.encode(text[i:i+5_000_000]).ids, dtype=np.int64))
        print("encoded", sum(len(p) for p in parts), flush=True)
    ids = np.concatenate(parts)
    bytes_per_token = len(train_arr) / len(ids)
    print("tokens", len(ids), "bytes/token", bytes_per_token, flush=True)

    bpe = make_bpe()
    pb2 = param_breakdown(bpe)
    total_m = sum(pb2.values()) * 1e6
    print("BPE params M", pb2, flush=True)
    bpe_flops_per_byte = 6 * total_m / bytes_per_token
    B_BPE = 32
    steps_bpe = int(blt_flops / (bpe_flops_per_byte * B_BPE * CTX_T * bytes_per_token))
    results["design"]["bpe"] = {"params_M": pb2, "bytes_per_token": bytes_per_token,
                                "flops_per_byte": bpe_flops_per_byte,
                                "steps": steps_bpe,
                                "bytes": int(steps_bpe * B_BPE * CTX_T * bytes_per_token),
                                "total_flops": bpe_flops_per_byte * steps_bpe * B_BPE * CTX_T * bytes_per_token}
    save_results()
    def bpe_batch():
        starts = rng.integers(0, len(ids) - CTX_T - 1, size=B_BPE)
        x = torch.from_numpy(np.stack([ids[s:s+CTX_T] for s in starts])).to(DEV)
        return x, {}, B_BPE * CTX_T * bytes_per_token
    t_bpe = train(bpe, "bpe", steps_bpe, bpe_batch,
                  lambda: eval_bpe_bpb(bpe, tok, val.tobytes()),
                  bpe_flops_per_byte * B_BPE * CTX_T * bytes_per_token)
    results["final_eval"]["bpe"] = {k: round(eval_bpe_bpb(bpe, tok, v.tobytes()), 4)
                                    for k, v in slices.items()}
    results["design"]["bpe"]["train_s"] = t_bpe
    save_results()
    print("BPE final", results["final_eval"]["bpe"], flush=True)
    print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
