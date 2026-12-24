import json, sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
exec(open('bench_m1.py').read().split('def sync')[0])
def sync(): torch.cuda.synchronize()
section = sys.argv[1]

if section == "llama":
    from graph_decode import llama_eager, llama_graph
    tok = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B")
    model = AutoModelForCausalLM.from_pretrained("unsloth/Llama-3.2-1B", dtype=torch.bfloat16, device_map="cuda").eval()
    ids = tok(PROMPTS[0], return_tensors="pt")["input_ids"].to("cuda")
    llama_eager(model, ids)
    gen, pre, dec = llama_eager(model, ids)
    nb = len(tok.decode(gen).encode())
    print(f"llama1b B1 eager decode {nb/dec:.0f} B/s prefill {pre:.3f}s", flush=True)
    gen, pre, dec = llama_graph(model, ids)
    print(f"llama1b B1 graph decode {nb/dec:.0f} B/s prefill {pre:.3f}s", flush=True)
    for B in [8, 32]:
        batch = ids.repeat(B, 1)
        for mode in ["eager", "compile"]:
            m = model
            if mode == "compile":
                m = torch.compile(model)
            # warmup
            with torch.no_grad():
                cache = DynamicCache()
                out = m(input_ids=batch, past_key_values=cache, use_cache=True)
                nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                for _ in range(8):
                    out = m(input_ids=nxt, past_key_values=cache, use_cache=True)
                    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            with torch.no_grad():
                cache = DynamicCache()
                sync(); t0 = time.perf_counter()
                out = m(input_ids=batch, past_key_values=cache, use_cache=True)
                sync(); pre = time.perf_counter() - t0
                nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                gens = [nxt]
                sync(); t0 = time.perf_counter()
                for _ in range(127):
                    out = m(input_ids=nxt, past_key_values=cache, use_cache=True)
                    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                    gens.append(nxt)
                sync(); dec = time.perf_counter() - t0
            gen_ids = torch.cat(gens, dim=1)[0].tolist()
            nb = len(tok.decode(gen_ids).encode())
            print(f"llama1b B{B} {mode} prefill {pre:.2f}s decode agg {B*nb/dec:.0f} B/s "
                  f"per-seq {nb/dec:.0f} B/s ({128/dec:.0f} tok/s/seq)", flush=True)
    print("peak GB", torch.cuda.max_memory_allocated()/1e9)

elif section == "blt7b":
    from cached_decode import CachedBLT
    from serving_decode import StaticBLT
    tok = AutoTokenizer.from_pretrained("itazap/blt-7b-hf")
    model = AutoModelForCausalLM.from_pretrained("itazap/blt-7b-hf", dtype=torch.bfloat16, device_map="cuda").eval()
    prompts = [tok(p, return_tensors="pt")["input_ids"].to("cuda") for p in PROMPTS]
    print("prompt lens", [p.shape[1] for p in prompts], flush=True)
    c = CachedBLT(model); c._ctx_ids = prompts[0][0, -7:].tolist()
    sync(); t0 = time.perf_counter(); ref = c.generate(prompts[0], 128); sync()
    print(f"blt7b cached-ref total {time.perf_counter()-t0:.2f}s ids={ref[:8]}", flush=True)
    for mode in ["eager", "compile", "graph"]:
        for B in [1, 8]:
            ps = [prompts[i % 8] for i in range(B)]
            try:
                bb = StaticBLT(model, mode=mode); bb.generate(ps, 16)
                bb = StaticBLT(model, mode=mode)
                sync(); t0 = time.perf_counter(); first = bb.prefill(ps); sync(); pre = time.perf_counter()-t0
                tokens = first; outs = [[t] for t in first]
                sync(); t0 = time.perf_counter()
                for _ in range(127):
                    tokens = bb._step(tokens)
                    for i, t in enumerate(tokens): outs[i].append(t)
                sync(); dec = time.perf_counter()-t0
                match = outs[0] == ref
                div = next((k for k,(a,b) in enumerate(zip(outs[0],ref)) if a!=b), None)
                print(f"blt7b {mode} B{B} prefill {pre:.2f}s agg {B*127/dec:.0f} B/s "
                      f"per-seq {127/dec:.1f} B/s match_row0={match} div={div} "
                      f"peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"blt7b {mode} B{B} FAILED {e!r}", flush=True)
print("FINAL_DONE", section)
