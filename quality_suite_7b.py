"""BLT-7B vs Llama-3.1-8B quality+latency suite (base models, bf16).

Sections (incremental JSON save after each): BPB slices, MC downstream,
character tasks, generation samples, theta sweep, batch-8 cell.
Scoring: continuation total logprob (+ per-byte normalized). 0-shot MC.
"""
import json, math, os, random, re, string, sys, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cached_decode import CachedBLT

DEV = "cuda"
RESULTS = {"meta": {"blt": "itazap/blt-7b-hf", "llama": "NousResearch/Meta-Llama-3.1-8B",
                    "dtype": "bf16", "mc_shots": 0}}
GEN = []

def save():
    with open("quality_results_7b.json", "w") as f:
        json.dump(RESULTS, f, indent=1)
    with open("quality_generations_7b.json", "w") as f:
        json.dump(GEN, f, indent=1)

def log(*a):
    print(*a, flush=True)

# ---------- model wrappers ----------
class Scorer:
    def __init__(self, name):
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.bfloat16, device_map=DEV).eval()
        log(name, "params", sum(p.numel() for p in self.model.parameters()) / 1e9,
            "bos", self.tok.bos_token_id, "eos", self.tok.eos_token_id,
            "vocab", len(self.tok))

    def encode(self, text):
        return self.tok(text, add_special_tokens=True)["input_ids"]

    @torch.no_grad()
    def logprobs(self, ids):
        """logprob of ids[i] given ids[:i], for i>=1. Returns list len(ids)-1."""
        x = torch.tensor([ids], device=DEV)
        logits = self.model(input_ids=x, use_cache=False).logits[0].float()
        lp = F.log_softmax(logits[:-1], dim=-1)
        tgt = torch.tensor(ids[1:], device=DEV)
        return lp.gather(1, tgt.unsqueeze(1)).squeeze(1).tolist()

    def cont_logprob(self, prompt, cont):
        """(total logprob, n_units) of cont following prompt."""
        p_ids = self.encode(prompt)
        full = self.encode(prompt + cont)
        if full[:len(p_ids)] != p_ids:  # merge across boundary: back off 1 token
            p_ids = p_ids[:-1]
        if len(full) <= len(p_ids):
            return -1e9, 1
        lps = self.logprobs(full)
        return sum(lps[len(p_ids) - 1:]), len(full) - len(p_ids)

    def bpb(self, text, chunk_bytes=1000):  # BLT max seq 1024
        raw = text.encode()
        total_nll, total_bytes = 0.0, 0
        for i in range(0, len(raw), chunk_bytes):
            chunk = raw[i:i + chunk_bytes].decode("utf-8", "ignore")
            if len(chunk) < 16:
                continue
            ids = self.encode(chunk)
            lps = self.logprobs(ids)
            total_nll -= sum(lps)
            # bytes scored: all chunk bytes except those in first token(s);
            # approx: chunk bytes minus first char for BLT (BOS+byte0 unscored
            # is byte0), for Llama first token unscored. Use: bytes of decoded
            # ids[1:] when possible.
            try:
                scored = len(self.tok.decode(ids[1:]).encode())
            except Exception:
                scored = len(chunk.encode()) - 1
            total_bytes += scored
        return total_nll / math.log(2) / total_bytes, total_bytes

# ---------- data ----------
def stream_text(loader, nbytes):
    out, total = [], 0
    for t in loader:
        if not t or len(t) < 50:
            continue
        out.append(t)
        total += len(t.encode())
        if total >= nbytes:
            break
    return "\n".join(out)[:nbytes]

def get_slices():
    from datasets import load_dataset
    slices = {}
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                      split="test", streaming=True)
    wiki = stream_text((r["text"] for r in ds), 70000)
    slices["wikitext"] = wiki
    log("wikitext bytes", len(wiki.encode()))

    rng = random.Random(0)
    def noise(t):
        chars = list(t)
        for i in range(len(chars) - 1):
            r = rng.random()
            if r < 0.02 and chars[i].isalpha() and chars[i + 1].isalpha():
                chars[i], chars[i + 1] = chars[i + 1], chars[i]
            elif r < 0.03 and chars[i].isalpha():
                chars[i] = chars[i].swapcase()
            elif r < 0.035 and chars[i] in "aeiou":
                chars[i] = ""
        return "".join(chars)
    slices["wikitext_noised"] = noise(wiki[:60000])

    try:
        ds = load_dataset("openai/openai_humaneval", split="test", streaming=True)
        code = stream_text(((r["prompt"] + r["canonical_solution"]) for r in ds), 70000)
        slices["code_humaneval"] = code
        log("code bytes", len(code.encode()))
    except Exception as e:
        log("code slice failed", repr(e)[:200])

    for lang in ["ja", "es", "ar"]:
        try:
            ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}",
                              split="train", streaming=True)
            t = stream_text((r["text"] for r in ds), 40000)
            slices[f"wikipedia_{lang}"] = t
            log(lang, len(t.encode()))
        except Exception as e:
            log("wiki", lang, "failed", repr(e)[:200])
    return slices

# ---------- MC ----------
def run_mc(scorers, items, label):
    """items: list of (prompt, [cont,...], gold_idx)"""
    res = {}
    for name, sc in scorers.items():
        correct = correct_norm = 0
        t0 = time.time()
        for prompt, conts, gold in items:
            scores = [sc.cont_logprob(prompt, c) for c in conts]
            if max(range(len(conts)), key=lambda i: scores[i][0]) == gold:
                correct += 1
            if max(range(len(conts)),
                   key=lambda i: scores[i][0] / max(1, len(conts[i].encode()))) == gold:
                correct_norm += 1
        res[name] = {"acc": correct / len(items), "acc_len_norm": correct_norm / len(items),
                     "n": len(items), "secs": round(time.time() - t0, 1)}
        log(label, name, res[name])
    return res

def mc_items():
    from datasets import load_dataset
    out = {}
    for cfg, label in [("ARC-Easy", "arc_easy"), ("ARC-Challenge", "arc_challenge")]:
        ds = load_dataset("allenai/ai2_arc", cfg, split="test", streaming=True)
        items = []
        for r in ds:
            labels = r["choices"]["label"]
            if r["answerKey"] not in labels:
                continue
            items.append((f"Question: {r['question']}\nAnswer:",
                          [" " + t for t in r["choices"]["text"]],
                          labels.index(r["answerKey"])))
            if len(items) >= 500:
                break
        out[label] = items
    ds = load_dataset("Rowan/hellaswag", split="validation", streaming=True)
    items = []
    for r in ds:
        ctx = (r["ctx_a"] + " " + r["ctx_b"]).strip()
        items.append((ctx, [" " + e.strip() for e in r["endings"]], int(r["label"])))
        if len(items) >= 500:
            break
    out["hellaswag"] = items
    try:
        ds = load_dataset("ybisk/piqa", split="validation", streaming=True,
                          trust_remote_code=True)
        items = []
        for r in ds:
            items.append((r["goal"], [" " + r["sol1"], " " + r["sol2"]], int(r["label"])))
            if len(items) >= 500:
                break
        out["piqa"] = items
    except Exception as e:
        log("piqa failed", repr(e)[:200])
    ds = load_dataset("cais/mmlu", "all", split="test", streaming=True)
    items = []
    for r in ds:
        q = r["question"]
        opts = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(r["choices"]))
        items.append((f"Question: {q}\n{opts}\nAnswer:",
                      [f" {chr(65+i)}" for i in range(4)], int(r["answer"])))
        if len(items) >= 500:
            break
    out["mmlu_0shot"] = items
    return out

def char_items():
    rng = random.Random(1)
    words = ("strawberry banana committee Mississippi occurrence embarrassment "
             "bookkeeper necessary accommodation questionnaire rhythm bureau "
             "silhouette conscience millennium questionnaire occurrence").split()
    base = ("the quick brown fox jumps over the lazy dog while the committee "
            "discussed the necessary accommodation for the questionnaire").split()
    vocab = list(dict.fromkeys(words + base +
                 ["parallel", "balloon", "coffee", "letter", "summer", "winter",
                  "garden", "window", "purple", "orange", "silver", "golden",
                  "rabbit", "turtle", "pencil", "school", "friend", "people"]))
    few = ("Q: How many r's are in \"strawberry\"?\nA: 3\n"
           "Q: How many e's are in \"committee\"?\nA: 2\n"
           "Q: How many a's are in \"banana\"?\nA: 3\n")
    count_items = []
    for _ in range(200):
        w = rng.choice(vocab)
        letter = rng.choice(sorted(set(w.lower())))
        gold = w.lower().count(letter)
        if gold > 9:
            continue
        conts = [f" {d}" for d in range(10)]
        count_items.append((few + f"Q: How many {letter}'s are in \"{w}\"?\nA:", conts, gold))
    spell_items = []
    few_s = "Spell: cat -> c-a-t\nSpell: dog -> d-o-g\nSpell: fish -> f-i-s-h\n"
    for _ in range(200):
        w = rng.choice([v for v in vocab if len(v) >= 5])
        correct = "-".join(w)
        i = rng.randrange(len(w) - 1)
        swapped = w[:i] + w[i + 1] + w[i] + w[i + 2:]
        dropped = w[:i] + w[i + 1:]
        conts = [" " + correct, " " + "-".join(swapped), " " + "-".join(dropped)]
        order = list(range(3)); rng.shuffle(order)
        spell_items.append((few_s + f"Spell: {w} ->",
                            [conts[j] for j in order], order.index(0)))
    return {"char_count": count_items, "char_spell_mc": spell_items}

# ---------- generation ----------
PROMPTS = [
    ("qa", "Q: What is the capital of France?\nA: Paris\nQ: What is the capital of Japan?\nA: Tokyo\nQ: What is the capital of Australia?\nA:"),
    ("qa", "Q: Who wrote Romeo and Juliet?\nA: William Shakespeare\nQ: Who painted the Mona Lisa?\nA:"),
    ("qa", "Question: Explain photosynthesis in one sentence.\nAnswer:"),
    ("qa", "Q: What is 17 + 25?\nA: 42\nQ: What is 13 * 6?\nA:"),
    ("code", "def fibonacci(n):\n    \"\"\"Return the nth Fibonacci number.\"\"\"\n"),
    ("code", "import math\n\ndef is_prime(n):\n"),
    ("code", "class Stack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, x):\n"),
    ("code", "# Merge two sorted lists into one sorted list\ndef merge(a, b):\n"),
    ("summary", "Article: The city council voted on Tuesday to approve the new library, ending months of debate. The $12 million project will include reading rooms, a cafe, and space for community events. Construction begins in March.\nSummary:"),
    ("summary", "Article: Scientists reported that ocean temperatures reached record highs for the third consecutive year, raising concerns about coral bleaching and shifting fish populations along the coast.\nSummary:"),
    ("translate", "English: The cat is on the table.\nFrench: Le chat est sur la table.\nEnglish: I would like a coffee, please.\nFrench:"),
    ("translate", "English: Good morning, how are you?\nSpanish: Buenos dias, como estas?\nEnglish: Where is the train station?\nSpanish:"),
    ("translate", "English: Thank you very much.\nJapanese:"),
    ("character", "Q: How many r's are in \"strawberry\"?\nA: 3\nQ: How many s's are in \"Mississippi\"?\nA:"),
    ("character", "Spell: banana -> b-a-n-a-n-a\nSpell: committee ->"),
    ("character", "Reverse the word \"garden\": nedrag\nReverse the word \"purple\":"),
    ("noisy", "Q: Whta is teh captial of Frnace?\nA:"),
    ("noisy", "Teh quik brown fox jmups over teh laxy dog. The next sentence is:"),
    ("noisy", "PLAESE SUMMARIZE: teh meetng was movd to thursday becasue teh room was bookd.\nSummary:"),
    ("reasoning", "If a train travels 60 miles per hour for 2.5 hours, how far does it go? Answer:"),
    ("reasoning", "All roses are flowers. Some flowers fade quickly. Can we conclude that some roses fade quickly? Answer:"),
    ("creative", "The old lighthouse keeper climbed the stairs one last time and"),
    ("creative", "In a small village at the edge of the forest, there lived a clockmaker who"),
    ("list", "Three primary colors are red, blue, and"),
]

def gen_blt(blt):
    for cat, prompt in PROMPTS:
        entry = {"category": cat, "prompt": prompt}
        ids = blt.encode(prompt)
        cached = CachedBLT(blt.model)
        cached._ctx_ids = ids[-7:]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out_ids = cached.generate(torch.tensor([ids], device=DEV), 256)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        entry["blt"] = {"text": blt.tok.decode(torch.tensor(out_ids)),
                        "secs": round(dt, 2), "bytes_per_s": round(256 / dt, 1),
                        "path": "cached_decode eager"}
        GEN.append(entry)
        log("gen", cat, "blt", entry["blt"]["bytes_per_s"])
        save()

def gen_llama(llama):
    for entry, (cat, prompt) in zip(GEN, PROMPTS):
        lids = llama.tok(prompt, return_tensors="pt").to(DEV)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            out = llama.model.generate(**lids, max_new_tokens=64, do_sample=False,
                                       use_cache=True,
                                       pad_token_id=llama.tok.eos_token_id)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        text = llama.tok.decode(out[0, lids["input_ids"].shape[1]:],
                                skip_special_tokens=True)
        entry["llama"] = {"text": text, "secs": round(dt, 2),
                          "bytes_per_s": round(len(text.encode()) / dt, 1),
                          "path": "cached eager generate, 64 tokens"}
        log("gen", cat, "llama", entry["llama"]["bytes_per_s"])
        save()

# ---------- main ----------
def free(scorer):
    del scorer.model
    import gc; gc.collect()
    torch.cuda.empty_cache()
    log("gpu free GB", round(torch.cuda.mem_get_info()[0]/1e9,1))

def batch8_llama(llama):
    prompts = [p for _, p in PROMPTS[:8]]
    enc = llama.tok(prompts, return_tensors="pt", padding=True,
                    padding_side="left").to(DEV)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        out = llama.model.generate(**enc, max_new_tokens=64, do_sample=False,
                                   use_cache=True,
                                   pad_token_id=llama.tok.eos_token_id)
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    gen_bytes = sum(len(llama.tok.decode(o[enc["input_ids"].shape[1]:],
                    skip_special_tokens=True).encode()) for o in out)
    return {"secs": round(dt, 2), "agg_bytes_per_s": round(gen_bytes / dt, 1)}

def batch8_blt(blt):
    prompts = [p for _, p in PROMPTS[:8]]
    enc = blt.tok(prompts, return_tensors="pt", padding=True,
                  padding_side="left").to(DEV)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        out = blt.model.generate(**enc, max_new_tokens=128, do_sample=False,
                                 use_cache=False,
                                 pad_token_id=blt.tok.eos_token_id)
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    return {"secs": round(dt, 2), "agg_bytes_per_s": round(8 * 128 / dt, 1),
            "path": "naive use_cache=False batched"}

def main():
    slices = get_slices()
    mc = mc_items(); char = char_items()
    RESULTS["bpb"] = {}; RESULTS["mc"] = {}; RESULTS["batch8"] = {}

    # ---- BLT phase ----
    blt = Scorer("itazap/blt-7b-hf")
    cfg = blt.model.config
    RESULTS["meta"]["blt_config"] = {
        k: str(getattr(cfg, k, None)) for k in
        ["patching_threshold", "patch_size", "patching_mode", "max_patch_length"]}
    maxseq = {k: str(v) for k, v in vars(cfg).items() if "max" in k and "patch" not in k}
    RESULTS["meta"]["blt_maxseq_fields"] = maxseq
    log("blt config", RESULTS["meta"]["blt_config"], maxseq)
    chunk = 1000
    for k in ["max_position_embeddings", "max_seq_len", "max_sequence_length"]:
        v = getattr(cfg, k, None)
        if isinstance(v, int) and v > 64:
            chunk = min(1000, v - 8)
    RESULTS["meta"]["bpb_chunk_bytes"] = chunk
    log("bpb chunk", chunk)
    probe = "Hello, world! café"
    ids = blt.encode(probe)
    log("blt encode", ids, "decode", repr(blt.tok.decode(ids)))
    RESULTS["meta"]["blt_probe_ids"] = ids
    for name, text in slices.items():
        b, nb = blt.bpb(text, chunk_bytes=chunk)
        RESULTS["bpb"].setdefault(name, {})["blt"] = round(b, 4)
        RESULTS["bpb"][name]["bytes"] = nb
        log("BPB", name, "blt", b, nb); save()
    for label, items in list(mc.items()) + list(char.items()):
        RESULTS["mc"].setdefault(label, {}).update(run_mc({"blt": blt}, items, label))
        save()
    gen_blt(blt)
    # theta sweep
    try:
        default = float(blt.model.config.patching_threshold)
        RESULTS["theta_sweep"] = {"default": default, "points": []}
        prompt = ("The history of the steam engine stretches back into the first "
                  "century, but practical engines only began to power factories "
                  "and locomotives in the eighteenth century. ")
        for mult in [0.5, 0.75, 1.0, 1.5, 2.0]:
            th = default * mult
            blt.model.config.patching_threshold = th
            if hasattr(blt.model, "model"):
                blt.model.model.config.patching_threshold = th
            b, _ = blt.bpb(slices["wikitext"][:22000], chunk_bytes=chunk)
            ids = blt.encode(prompt)
            cached = CachedBLT(blt.model)
            cached._ctx_ids = ids[-7:]
            torch.cuda.synchronize(); t0 = time.perf_counter()
            cached.generate(torch.tensor([ids], device=DEV), 128)
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            pt = {"threshold": th, "mult": mult, "wikitext_bpb_22kb": round(b, 4),
                  "decode_bytes_per_s_incl_prefill": round(128 / dt, 1)}
            RESULTS["theta_sweep"]["points"].append(pt)
            log("theta", pt); save()
        blt.model.config.patching_threshold = default
        blt.model.model.config.patching_threshold = default
    except Exception as e:
        RESULTS["theta_sweep"] = {"error": repr(e)[:300]}
        log("theta sweep failed", repr(e)[:300]); save()
    try:
        RESULTS["batch8"]["blt"] = batch8_blt(blt)
        log("batch8 blt", RESULTS["batch8"]["blt"])
    except Exception as e:
        RESULTS["batch8"]["blt_error"] = repr(e)[:300]
        log("batch8 blt failed", repr(e)[:300])
    save(); free(blt); del blt

    # ---- Llama phase ----
    llama = Scorer("NousResearch/Meta-Llama-3.1-8B")
    for name, text in slices.items():
        b, nb = llama.bpb(text, chunk_bytes=chunk)
        RESULTS["bpb"][name]["llama"] = round(b, 4)
        log("BPB", name, "llama", b, nb); save()
    for label, items in list(mc.items()) + list(char.items()):
        RESULTS["mc"].setdefault(label, {}).update(run_mc({"llama": llama}, items, label))
        save()
    gen_llama(llama)
    try:
        RESULTS["batch8"]["llama"] = batch8_llama(llama)
        log("batch8 llama", RESULTS["batch8"]["llama"])
    except Exception as e:
        RESULTS["batch8"]["llama_error"] = repr(e)[:200]
    RESULTS["generation_note"] = "see quality_generations_7b.json"
    save(); free(llama)
    log("SUITE_DONE")

if __name__ == "__main__":
    main()
