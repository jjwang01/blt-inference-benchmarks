"""Phase-2 bench. Usage: python3 serving2_bench.py <section>
Sections: blt1b_decode | prefill_e2e | llama1b | stale | profile | blt7b | llama8b
Writes serving2_partial.json incrementally, prints CELL lines."""
import gc, json, os, statistics, sys, time
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from cached_decode import CachedBLT
from serving_decode import StaticBLT
from serving2_decode import FastBLT, make_prompts

RESULTS = {}
if os.path.exists("serving2_partial.json"):
    RESULTS = json.load(open("serving2_partial.json"))


def save(key, val):
    RESULTS[key] = val
    json.dump(RESULTS, open("serving2_partial.json", "w"), indent=1)
    print("CELL", key, json.dumps(val), flush=True)


def sync():
    torch.cuda.synchronize()


def load(mid):
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(
        mid, dtype=torch.bfloat16, device_map="cuda").eval()
    return tok, model


def blt_prompts(tok, nbytes, B):
    ps = make_prompts(nbytes, 8)
    ids = [tok(p, return_tensors="pt")["input_ids"].to("cuda") for p in ps]
    return [ids[i % 8] for i in range(B)]


def div_of(out, ref):
    return next((k for k, (a, b) in enumerate(zip(out, ref)) if a != b), None)


def time_fast_decode(model, ids, mode, reps=3, stale_k=4):
    """Returns dict with prefill_s (median, incl capture for graph modes),
    decode agg B/s median, row0 out, max_span, global_runs."""
    pres, decs, out0, extra = [], [], None, {}
    for r in range(reps):
        fb = FastBLT(model, mode=mode, stale_k=stale_k)
        sync(); t0 = time.perf_counter()
        fb.prefill(ids); sync(); pres.append(time.perf_counter() - t0)
        if mode == "compile" and r == 0:
            # compile warmup on this instance, then fresh instance for timing
            sync(); t0 = time.perf_counter()
            fb.decode_steps(16); sync()
            extra["compile_warmup_s"] = round(time.perf_counter() - t0, 1)
            fb = FastBLT(model, mode=mode, stale_k=stale_k)
            fb.prefill(ids); sync()
        sync(); t0 = time.perf_counter()
        fb.decode_steps(127); sync(); decs.append(time.perf_counter() - t0)
        out0 = fb.out_buf[0].tolist()
        extra["max_span"] = int(fb.max_span)
        extra["global_runs"] = fb.stats["global_runs"]
        extra["completed_row0"] = fb.completed_host[0]
    B = len(ids)
    dec = statistics.median(decs)
    return {"prefill_s": round(statistics.median(pres), 3),
            "decode_s": round(dec, 3), "agg_Bps": round(B * 127 / dec),
            "per_seq_Bps": round(127 / dec, 1), "row0": out0, **extra}


def time_phase1_decode(model, ids, mode, reps=2):
    pres, decs, out0 = [], [], None
    for r in range(reps):
        bb = StaticBLT(model, mode=mode)
        if mode == "compile" and r == 0:
            bb.generate(ids, 16); sync()
            bb = StaticBLT(model, mode=mode)
        sync(); t0 = time.perf_counter()
        first = bb.prefill(ids); sync(); pres.append(time.perf_counter() - t0)
        tokens, outs = first, [[t] for t in first]
        sync(); t0 = time.perf_counter()
        for _ in range(127):
            tokens = bb._step(tokens)
            for i, t in enumerate(tokens):
                outs[i].append(t)
        sync(); decs.append(time.perf_counter() - t0)
        out0 = outs[0]
    B = len(ids)
    dec = statistics.median(decs)
    return {"prefill_s": round(statistics.median(pres), 3),
            "decode_s": round(dec, 3), "agg_Bps": round(B * 127 / dec),
            "per_seq_Bps": round(127 / dec, 1), "row0": out0}


section = sys.argv[1]

if section == "blt1b_decode":
    tok, model = load("itazap/blt-1b-hf")
    ids8 = blt_prompts(tok, 225, 8)
    c = CachedBLT(model); c._ctx_ids = ids8[0][0, -7:].tolist()
    ref = c.generate(ids8[0], 128)
    save("blt1b_ref_row0", ref)
    torch.cuda.reset_peak_memory_stats()
    for B in [1, 8, 32]:
        ids = blt_prompts(tok, 225, B)
        reps = 3 if B < 32 else 2
        for mode in ["eager", "compile", "graph"] + (["split"] if B == 1 else []):
            r = time_fast_decode(model, ids, mode, reps=reps)
            r["div_row0_vs_ref"] = div_of(r.pop("row0"), ref)
            save(f"blt1b_fast_{mode}_B{B}", r)
        for mode in (["graph"] if B == 1 else ["compile", "graph"]):
            r = time_phase1_decode(model, ids, mode, reps=2)
            r["div_row0_vs_ref"] = div_of(r.pop("row0"), ref)
            save(f"blt1b_phase1_{mode}_B{B}", r)
    save("blt1b_peak_GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))

elif section == "prefill_e2e":
    tok, model = load("itazap/blt-1b-hf")
    for nbytes in [225, 1024]:
        for B in [8, 32]:
            ids = blt_prompts(tok, nbytes, B)
            # phase1 per-row prefill (eager static, no capture)
            pres = []
            for _ in range(3):
                bb = StaticBLT(model, mode="eager")
                sync(); t0 = time.perf_counter(); bb.prefill(ids); sync()
                pres.append(time.perf_counter() - t0)
            save(f"prefill_phase1_perrow_{nbytes}B_B{B}",
                 {"prefill_s": round(statistics.median(pres), 3)})
            del bb; gc.collect(); torch.cuda.empty_cache()
            # fast batched prefill, eager (no capture) and graph (incl capture)
            r_e = time_fast_decode(model, ids, "eager", reps=2)
            r_e.pop("row0")
            save(f"prefill_fast_batched_{nbytes}B_B{B}", r_e)
            r_g = time_fast_decode(model, ids, "graph", reps=2)
            r_g.pop("row0")
            r_g["e2e_prefill_plus_128B_s"] = round(
                r_e["prefill_s"] + r_g["decode_s"], 3)
            r_g["e2e_incl_capture_s"] = round(
                r_g["prefill_s"] + r_g["decode_s"], 3)
            save(f"e2e_fast_graph_{nbytes}B_B{B}", r_g)

elif section in ("llama1b", "llama8b"):
    mid = "unsloth/Llama-3.2-1B" if section == "llama1b" else "unsloth/Llama-3.1-8B"
    tok, model = load(mid)
    torch.cuda.reset_peak_memory_stats()
    for nbytes in [225, 1024]:
        for B in [8, 32] if section == "llama1b" else [8]:
            ps = make_prompts(nbytes, 8)
            rows = [tok(ps[i % 8], return_tensors="pt")["input_ids"] for i in range(B)]
            T = max(r.shape[1] for r in rows)
            batch = torch.zeros(B, T, dtype=torch.long)
            for i, r in enumerate(rows):
                batch[i, T - r.shape[1]:] = r[0]
            batch = batch.to("cuda")
            attn = (batch != 0).long()
            m = torch.compile(model)
            # warmup compile at this shape
            with torch.no_grad():
                from transformers.cache_utils import DynamicCache
                cache = DynamicCache()
                out = m(input_ids=batch, attention_mask=attn,
                        past_key_values=cache, use_cache=True)
                nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                for _ in range(8):
                    out = m(input_ids=nxt, past_key_values=cache, use_cache=True)
                    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            sync()
            pres, decs, nb = [], [], 0
            for _ in range(2):
                with torch.no_grad():
                    cache = DynamicCache()
                    sync(); t0 = time.perf_counter()
                    out = m(input_ids=batch, attention_mask=attn,
                            past_key_values=cache, use_cache=True)
                    sync(); pres.append(time.perf_counter() - t0)
                    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                    gens = [nxt]
                    sync(); t0 = time.perf_counter()
                    for _ in range(127):
                        out = m(input_ids=nxt, past_key_values=cache,
                                use_cache=True)
                        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                        gens.append(nxt)
                    sync(); decs.append(time.perf_counter() - t0)
                nb = len(tok.decode(torch.cat(gens, 1)[0].tolist()).encode())
            pre, dec = statistics.median(pres), statistics.median(decs)
            save(f"{section}_e2e_{nbytes}B_B{B}", {
                "prompt_tokens": T, "prefill_s": round(pre, 3),
                "decode128tok_s": round(dec, 3), "decoded_bytes_row0": nb,
                "decode_agg_Bps": round(B * nb / dec),
                "e2e_prefill_plus_128tok_s": round(pre + dec, 3),
                "e2e_prefill_plus_128B_est_s": round(pre + dec * 128 / nb, 3)})
    save(f"{section}_peak_GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))

elif section == "stale":
    tok, model = load("itazap/blt-1b-hf")
    ids8 = blt_prompts(tok, 225, 8)
    fb = FastBLT(model, mode="graph")
    exact = fb.generate(ids8, 128); sync()
    for B in [8, 32]:
        ids = blt_prompts(tok, 225, B)
        for kk in [2, 4, 8]:
            r = time_fast_decode(model, ids, "stale", reps=2, stale_k=kk)
            r.pop("row0")
            save(f"stale_k{kk}_B{B}_eager", r)
    # divergence at B8
    for kk in [2, 4, 8]:
        fb = FastBLT(model, mode="stale", stale_k=kk)
        out = fb.generate(ids8, 128); sync()
        divs = [div_of(out[i], exact[i]) for i in range(8)]
        match = sum(a == b for i in range(8) for a, b in zip(out[i], exact[i]))
        save(f"stale_k{kk}_divergence_B8",
             {"first_div_per_row": divs, "token_match_frac": round(match / (8 * 128), 3)})
    # teacher-forced BPB on held-out prose slice (seeds 2+3+4, not prompt row0)
    from serving2_decode import PROMPT_SEEDS
    text = (PROMPT_SEEDS[2] + PROMPT_SEEDS[3] + PROMPT_SEEDS[4] +
            PROMPT_SEEDS[5] + PROMPT_SEEDS[7]).encode()
    text = (text * 3)[:224 + 512]
    ids = tok(text[:224].decode(), return_tensors="pt")["input_ids"].to("cuda")
    assert ids.shape[1] == 225, ids.shape
    for label, mode, kk in [("exact", "graph", 1), ("stale_k2", "stale", 2),
                            ("stale_k4", "stale", 4), ("stale_k8", "stale", 8)]:
        fb = FastBLT(model, mode=mode, max_new=600, stale_k=kk)
        fb.prefill([ids]); sync()
        nll, cnt = 0.0, 0
        # prefill logits predict byte 225
        lp = torch.log_softmax(fb.last_logits.float(), -1)
        nll += -float(lp[0, text[224] + 4]); cnt += 1
        for i in range(511):
            fb.token.copy_(torch.tensor([[text[224 + i] + 4]], device="cuda"))
            fb.decode_steps(1); sync()
            lp = torch.log_softmax(fb.last_logits.float(), -1)
            nll += -float(lp[0, text[225 + i] + 4]); cnt += 1
        save(f"bpb_{label}", {"bytes": cnt, "bpb": round(nll / cnt / 0.6931471805599453, 4),
                              "nll_per_byte": round(nll / cnt, 4)})

elif section == "profile":
    from torch.profiler import profile, ProfilerActivity
    tok, model = load("itazap/blt-1b-hf")

    def prof(fn, steps=60):
        sync()
        with profile(activities=[ProfilerActivity.CPU,
                                 ProfilerActivity.CUDA]) as pr:
            fn(steps)
            sync()
        cpu = sum(e.self_cpu_time_total for e in pr.key_averages()) / 1000
        cuda = sum(e.self_device_time_total for e in pr.key_averages()) / 1000
        return {"cpu_ms_step": round(cpu / steps, 2),
                "cuda_ms_step": round(cuda / steps, 2)}

    ids8 = blt_prompts(tok, 225, 8)
    for mode in ["compile", "graph"]:
        bb = StaticBLT(model, mode=mode, max_new=256)
        first = bb.prefill(ids8)
        tokens = first
        for _ in range(16):
            tokens = bb._step(tokens)
        state = {"t": tokens}
        def run(n, bb=bb, state=state):
            for _ in range(n):
                state["t"] = bb._step(state["t"])
        save(f"profile_phase1_{mode}_B8", prof(run))
    for mode in ["eager", "compile", "graph"]:
        fb = FastBLT(model, mode=mode, max_new=256)
        fb.prefill(ids8); fb.decode_steps(16); sync()
        save(f"profile_fast_{mode}_B8", prof(lambda n, fb=fb: fb.decode_steps(n)))
    ids1 = blt_prompts(tok, 225, 1)
    bb = StaticBLT(model, mode="graph", max_new=256)
    first = bb.prefill(ids1); tokens = first
    for _ in range(16):
        tokens = bb._step(tokens)
    state = {"t": tokens}
    def run1(n):
        for _ in range(n):
            state["t"] = bb._step(state["t"])
    save("profile_phase1_graph_B1", prof(run1))
    for mode in ["graph", "split"]:
        fb = FastBLT(model, mode=mode, max_new=256)
        fb.prefill(ids1); fb.decode_steps(16); sync()
        save(f"profile_fast_{mode}_B1", prof(lambda n, fb=fb: fb.decode_steps(n)))

elif section == "blt7b":
    tok, model = load("itazap/blt-7b-hf")
    ids8 = blt_prompts(tok, 225, 8)
    c = CachedBLT(model); c._ctx_ids = ids8[0][0, -7:].tolist()
    sync(); t0 = time.perf_counter(); ref = c.generate(ids8[0], 128); sync()
    save("blt7b_ref", {"secs": round(time.perf_counter() - t0, 1), "row0": ref})
    torch.cuda.reset_peak_memory_stats()
    for B, modes in [(1, ["graph", "split", "compile"]), (8, ["graph", "compile"])]:
        ids = blt_prompts(tok, 225, B)
        for mode in modes:
            r = time_fast_decode(model, ids, mode, reps=2)
            r["div_row0_vs_ref"] = div_of(r.pop("row0"), ref)
            save(f"blt7b_fast_{mode}_B{B}", r)
        for mode in ["graph", "compile"]:
            r = time_phase1_decode(model, ids, mode, reps=1)
            r["div_row0_vs_ref"] = div_of(r.pop("row0"), ref)
            save(f"blt7b_phase1_{mode}_B{B}", r)
    # prefill B8 per-row vs batched
    bb = StaticBLT(model, mode="eager")
    sync(); t0 = time.perf_counter(); bb.prefill(ids8); sync()
    save("blt7b_prefill_phase1_perrow_B8",
         {"prefill_s": round(time.perf_counter() - t0, 3)})
    fb = FastBLT(model, mode="eager")
    sync(); t0 = time.perf_counter(); fb.prefill(ids8); sync()
    save("blt7b_prefill_fast_batched_B8",
         {"prefill_s": round(time.perf_counter() - t0, 3)})
    save("blt7b_peak_GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))

elif section == "stale2":
    tok, model = load("itazap/blt-1b-hf")
    for B in [8, 32]:
        ids = blt_prompts(tok, 225, B)
        for kk in [2, 4, 8]:
            r = time_fast_decode(model, ids, "stale_graph", reps=2, stale_k=kk)
            r.pop("row0")
            save(f"stale_k{kk}_B{B}_graph", r)
    # BPB (same code as stale section, BOS-corrected)
    from serving2_decode import PROMPT_SEEDS
    text = (PROMPT_SEEDS[2] + PROMPT_SEEDS[3] + PROMPT_SEEDS[4] +
            PROMPT_SEEDS[5] + PROMPT_SEEDS[7]).encode()
    text = (text * 3)[:224 + 512]
    ids = tok(text[:224].decode(), return_tensors="pt")["input_ids"].to("cuda")
    assert ids.shape[1] == 225, ids.shape
    for label, mode, kk in [("exact", "graph", 1), ("stale_k2", "stale", 2),
                            ("stale_k4", "stale", 4), ("stale_k8", "stale", 8)]:
        fb = FastBLT(model, mode=mode, max_new=600, stale_k=kk)
        fb.prefill([ids]); sync()
        nll, cnt = 0.0, 0
        lp = torch.log_softmax(fb.last_logits.float(), -1)
        nll += -float(lp[0, text[224] + 4]); cnt += 1
        for i in range(511):
            fb.token.copy_(torch.tensor([[text[224 + i] + 4]], device="cuda"))
            fb.decode_steps(1); sync()
            lp = torch.log_softmax(fb.last_logits.float(), -1)
            nll += -float(lp[0, text[225 + i] + 4]); cnt += 1
        save(f"bpb_{label}", {"bytes": cnt, "bpb": round(nll / cnt / 0.6931471805599453, 4),
                              "nll_per_byte": round(nll / cnt, 4)})

print("FINAL_DONE", section, flush=True)
