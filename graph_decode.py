"""Static-cache + CUDA-graph decode experiment (transformers 4.57.3, bf16, batch=1).

Llama-3.2-1B: eager DynamicCache manual loop vs StaticCache + one captured
decode-step CUDA graph replayed per token (static input/position tensors
updated via copy_ between replays; attention mask derived from the static
cache_position tensor inside the graph).

BLT-1B: eager cached_decode.CachedBLT baseline vs
  (a) torch.compile(mode="reduce-overhead") on the four submodules, and
  (b) CUDA-graph capture of the individual submodule byte-steps
      (patcher / local encoder / local decoder / global) with static inputs
      and StaticCaches, timed by replay; sum = estimated graph byte-step.
Full BLT step graph capture is not attempted: the step branches on patch
closure (host sync on entropy), mutates Python lists, and cross-state shapes
vary with open-patch length. See final report caveats.

Greedy, 128 generated units, decode-only B/s excludes prefill.
"""
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache, StaticCache
from cached_decode import CachedBLT, causal_mask

PROMPT = ("The history of the steam engine stretches back into the first century, "
          "but practical engines only began to power factories and locomotives in the "
          "eighteenth century, transforming industry across Britain and then the world. ")
N_NEW = 128


def sync():
    torch.cuda.synchronize()


# ---------------- Llama ----------------
@torch.no_grad()
def llama_eager(model, ids):
    cache = DynamicCache()
    sync(); t0 = time.perf_counter()
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    sync(); prefill_t = time.perf_counter() - t0
    nxt = out.logits[0, -1].argmax().view(1, 1)
    gen = [int(nxt)]
    sync(); t0 = time.perf_counter()
    for _ in range(N_NEW - 1):
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
        nxt = out.logits[0, -1].argmax().view(1, 1)
        gen.append(int(nxt))
    sync(); decode_t = time.perf_counter() - t0
    return gen, prefill_t, decode_t


@torch.no_grad()
def llama_graph(model, ids):
    T = ids.shape[1]
    max_len = T + N_NEW + 8
    cache = StaticCache(config=model.config, max_cache_len=max_len,
                        max_batch_size=1, device="cuda", dtype=torch.bfloat16)
    sync(); t0 = time.perf_counter()
    out = model(input_ids=ids, past_key_values=cache, use_cache=True,
                cache_position=torch.arange(T, device="cuda"))
    sync(); prefill_t = time.perf_counter() - t0
    gen = [int(out.logits[0, -1].argmax())]

    static_token = torch.tensor([[gen[0]]], device="cuda")
    static_pos = torch.tensor([T], device="cuda")

    arange = torch.arange(max_len, device="cuda")
    def step():
        mask = torch.where(arange > static_pos[0],
                           torch.full_like(arange, 0, dtype=torch.bfloat16) + torch.finfo(torch.bfloat16).min,
                           torch.zeros((), dtype=torch.bfloat16, device="cuda"))
        return model(input_ids=static_token, past_key_values=cache, use_cache=True,
                     cache_position=static_pos, position_ids=static_pos.unsqueeze(0),
                     attention_mask=mask.view(1, 1, 1, max_len)).logits

    # warmup (writes cache slot T repeatedly; overwritten by first real replay)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(s)
    sync()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_logits = step()

    sync(); t0 = time.perf_counter()
    for i in range(N_NEW - 1):
        static_token.fill_(gen[-1])
        static_pos.fill_(T + i)
        graph.replay()
        gen.append(int(static_logits[0, -1].argmax()))
    sync(); decode_t = time.perf_counter() - t0
    return gen, prefill_t, decode_t


# ---------------- BLT ----------------
def blt_run(model, ids, ctx):
    c = CachedBLT(model)
    c._ctx_ids = ctx
    sync(); t0 = time.perf_counter()
    got = c.generate(ids, N_NEW)
    sync(); total_t = time.perf_counter() - t0
    c1 = CachedBLT(model)
    c1._ctx_ids = ctx
    sync(); t0 = time.perf_counter()
    c1.generate(ids, 1)
    sync(); prefill_t = time.perf_counter() - t0
    decode_t = total_t - prefill_t  # 127 steps
    return got, prefill_t, decode_t, total_t


@torch.no_grad()
def blt_submodule_graphs(model, ids):
    """Capture each submodule byte-step with static inputs; time replays."""
    b = model.model
    cfg = b.config
    dev = "cuda"
    results = {}

    def time_graph(name, fn, reps=200):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s); sync()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        sync(); t0 = time.perf_counter()
        for _ in range(reps):
            g.replay()
        sync(); graph_t = (time.perf_counter() - t0) / reps
        sync(); t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        sync(); eager_t = (time.perf_counter() - t0) / reps
        results[name] = (eager_t, graph_t)
        print(f"  {name}: eager {eager_t*1e3:.3f} ms/step, graph {graph_t*1e3:.3f} ms/step",
              flush=True)

    T = ids.shape[1]
    max_len = T + N_NEW + 8
    # patcher step: 1 byte, static cache prefilled to T
    c = CachedBLT(model)
    p_cache = StaticCache(config=cfg.patcher_config, max_cache_len=max_len,
                          max_batch_size=1, device=dev, dtype=torch.bfloat16)
    prefill_layers(b.patcher, b.patcher.embed_tokens(ids), p_cache, max_len)
    tok1 = ids[:, -1:]
    p = b.patcher
    ppos = torch.tensor([[T]], device=dev)
    ppe = p.rotary_emb(p.embed_tokens(tok1), ppos)
    def patcher_step():
        h = p.embed_tokens(tok1)
        for layer in p.layers:
            h = layer(h, position_embeddings=ppe, attention_mask=None,
                      past_key_values=p_cache, cache_position=ppos[0])
        logits = p.lm_head(p.norm(h)).float()
        return -(torch.softmax(logits, -1) * torch.log_softmax(logits, -1)).sum(-1)
    time_graph("patcher", patcher_step)

    # encoder step: 1 byte embed
    from transformers.models.blt.modeling_blt import compute_hash_embeddings
    embeds = compute_hash_embeddings(
        ids, b.local_encoder, b.encoder_hash_tok_embedding,
        cfg.encoder_hash_byte_group_nb_functions, cfg.encoder_hash_byte_group_size,
        cfg.encoder_hash_byte_group_vocab)
    e_cache = StaticCache(config=cfg.encoder_config, max_cache_len=max_len,
                          max_batch_size=1, device=dev, dtype=torch.bfloat16)
    enc_hidden = prefill_layers(b.local_encoder, embeds, e_cache, max_len)
    e = b.local_encoder
    epos = torch.tensor([[T]], device=dev)
    epe = e.rotary_emb(embeds[:, -1:], epos)
    def encoder_step():
        h = embeds[:, -1:]
        for layer in e.layers:
            h = layer(h, position_embeddings=epe, attention_mask=None,
                      past_key_values=e_cache, cache_position=epos[0])
        return h
    time_graph("encoder", encoder_step)

    # global step: 1 patch cross-state, static cache with ~T/4 patches
    n_patch = max(T // 4, 1)
    g_cache = StaticCache(config=cfg.global_config, max_cache_len=n_patch + 64,
                          max_batch_size=1, device=dev, dtype=torch.bfloat16)
    cs = c._patch_cross_state(enc_hidden[:, -4:])
    g = b.global_transformer
    pos = torch.arange(n_patch, device=dev).unsqueeze(0)
    g(input_embeds=cs.expand(1, n_patch, -1).contiguous(),
      attention_mask=wide_causal_mask(n_patch, n_patch + 64, cs.dtype, dev),
      position_ids=pos, past_key_values=g_cache, cache_position=pos[0])
    gpos = torch.tensor([[n_patch]], device=dev)
    time_graph("global", lambda: g(input_embeds=cs, attention_mask=None,
                                    position_ids=gpos, past_key_values=g_cache,
                                    cache_position=gpos[0]))

    # decoder step: 1 byte
    d_cache = StaticCache(config=cfg.decoder_config, max_cache_len=max_len,
                          max_batch_size=1, device=dev, dtype=torch.bfloat16)
    g_state = g(input_embeds=cs, attention_mask=None, position_ids=gpos,
                past_key_values=g_cache, cache_position=gpos[0])
    # prefill decoder cache with enc_hidden (patch_embeds broadcast approx for timing)
    d = b.local_decoder
    d(input_ids=ids, inputs_embeds=enc_hidden,
      patch_embeds=g_state.expand(1, 1, -1).contiguous(),
      attention_mask=wide_causal_mask(T, max_len, enc_hidden.dtype, dev),
      position_ids=torch.arange(T, device=dev).unsqueeze(0),
      past_key_values=d_cache, cache_position=torch.arange(T, device=dev),
      encoder_attention_mask=None)
    dpos = torch.tensor([[T]], device=dev)
    def decoder_step():
        out = d(input_ids=None, inputs_embeds=enc_hidden[:, -1:], patch_embeds=g_state,
                attention_mask=None, position_ids=dpos, past_key_values=d_cache,
                cache_position=dpos[0], encoder_attention_mask=None)
        return model.lm_head(out).float()
    time_graph("decoder", decoder_step)
    return results



def wide_causal_mask(T, max_len, dtype, device):
    m = torch.full((1, 1, T, max_len), torch.finfo(dtype).min, dtype=dtype, device=device)
    q = torch.arange(T, device=device).unsqueeze(1)
    k = torch.arange(max_len, device=device).unsqueeze(0)
    return torch.where(k <= q, torch.zeros((), dtype=dtype, device=device), m)


def prefill_layers(mod, h, cache, max_len):
    T = h.shape[1]
    pos = torch.arange(T, device=h.device).unsqueeze(0)
    pe = mod.rotary_emb(h, pos)
    mask = wide_causal_mask(T, max_len, h.dtype, h.device)
    for layer in mod.layers:
        h = layer(h, position_embeddings=pe, attention_mask=mask,
                  past_key_values=cache, cache_position=pos[0])
    return h

def main():
    print("prompt chars", len(PROMPT), flush=True)
    # --- Llama ---
    tok = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B")
    model = AutoModelForCausalLM.from_pretrained(
        "unsloth/Llama-3.2-1B", dtype=torch.bfloat16, device_map="cuda").eval()
    ids = tok(PROMPT, return_tensors="pt")["input_ids"].to("cuda")
    print("llama prompt tokens", ids.shape[1], flush=True)
    llama_eager(model, ids)  # warmup
    gen_e, pre_e, dec_e = llama_eager(model, ids)
    nbytes = len(tok.decode(gen_e).encode())
    print(f"llama eager: prefill {pre_e:.3f}s decode {dec_e:.3f}s "
          f"{(N_NEW-1)/dec_e:.1f} tok/s {nbytes/dec_e:.1f} B/s ids={gen_e[:16]}", flush=True)
    gen_g, pre_g, dec_g = llama_graph(model, ids)
    # static cache, same mask, no graph: isolates graph vs static/mask numerics
    cache = StaticCache(config=model.config, max_cache_len=ids.shape[1]+N_NEW+8,
                        max_batch_size=1, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        out = model(input_ids=ids, past_key_values=cache, use_cache=True,
                    cache_position=torch.arange(ids.shape[1], device="cuda"))
        gen_s = [int(out.logits[0,-1].argmax())]
        arange = torch.arange(ids.shape[1]+N_NEW+8, device="cuda")
        for i in range(N_NEW-1):
            p = ids.shape[1]+i
            mask = torch.where(arange > p, torch.full_like(arange,0,dtype=torch.bfloat16)+torch.finfo(torch.bfloat16).min,
                               torch.zeros((),dtype=torch.bfloat16,device="cuda"))
            out = model(input_ids=torch.tensor([[gen_s[-1]]],device="cuda"),
                        past_key_values=cache, use_cache=True,
                        cache_position=torch.tensor([p],device="cuda"),
                        position_ids=torch.tensor([[p]],device="cuda"),
                        attention_mask=mask.view(1,1,1,-1))
            gen_s.append(int(out.logits[0,-1].argmax()))
    print("llama static-eager MATCH dynamic", gen_s==gen_e, "MATCH graph", gen_s==gen_g, flush=True)
    print(f"llama graph: prefill {pre_g:.3f}s decode {dec_g:.3f}s "
          f"{(N_NEW-1)/dec_g:.1f} tok/s {nbytes/dec_g:.1f} B/s ids={gen_g[:16]}", flush=True)
    div = next((i for i,(a,b) in enumerate(zip(gen_e,gen_g)) if a!=b), None)
    print("llama MATCH", gen_e == gen_g, "divergence", div, flush=True)
    del model
    torch.cuda.empty_cache()

    # --- BLT ---
    tok = AutoTokenizer.from_pretrained("itazap/blt-1b-hf")
    model = AutoModelForCausalLM.from_pretrained(
        "itazap/blt-1b-hf", dtype=torch.bfloat16, device_map="cuda").eval()
    ids = tok(PROMPT, return_tensors="pt")["input_ids"].to("cuda")
    ctx = ids[0, -7:].tolist()
    print("blt prompt tokens(bytes)", ids.shape[1], flush=True)
    blt_run(model, ids, ctx)  # warmup
    got, pre, dec, tot = blt_run(model, ids, ctx)
    print(f"blt eager cached: prefill {pre:.3f}s decode {dec:.3f}s total {tot:.3f}s "
          f"{127/dec:.1f} B/s ids={got[:16]}", flush=True)

    print("blt submodule graphs:", flush=True)
    try:
        res = blt_submodule_graphs(model, ids)
        eager_sum = sum(v[0] for v in res.values())
        graph_sum = sum(v[1] for v in res.values())
        print(f"  sum eager {eager_sum*1e3:.3f} ms/step ({1/eager_sum:.1f} B/s) "
              f"sum graph {graph_sum*1e3:.3f} ms/step ({1/graph_sum:.1f} B/s) "
              f"ratio {eager_sum/graph_sum:.2f}x", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc()
        print("SUBMODULE_GRAPH_FAILED", repr(e), flush=True)

    print("blt torch.compile reduce-overhead submodules:", flush=True)
    try:
        b = model.model
        for name in ["patcher", "local_encoder", "local_decoder", "global_transformer"]:
            mod = getattr(b, name)
            compiled = torch.compile(mod.forward, mode="reduce-overhead")
            def clone_tree(x):
                if torch.is_tensor(x): return x.clone()
                if isinstance(x, (tuple, list)): return type(x)(clone_tree(v) for v in x)
                return x
            def make_wrapped(compiled):
                def wrapped(*a, **k):
                    torch.compiler.cudagraph_mark_step_begin()
                    return clone_tree(compiled(*a, **k))
                return wrapped
            mod.forward = make_wrapped(compiled)
        got2, pre2, dec2, tot2 = blt_run(model, ids, ctx)  # includes compile warmup in prefill-ish
        got3, pre3, dec3, tot3 = blt_run(model, ids, ctx)
        print(f"blt compiled run1: total {tot2:.3f}s decode {dec2:.3f}s {127/dec2:.1f} B/s", flush=True)
        print(f"blt compiled run2: prefill {pre3:.3f}s decode {dec3:.3f}s total {tot3:.3f}s "
              f"{127/dec3:.1f} B/s ids={got3[:16]}", flush=True)
        print("blt compiled MATCH eager", got3 == got, flush=True)
    except Exception as e:
        import traceback; traceback.print_exc()
        print("COMPILE_FAILED", repr(e), flush=True)

    print("blt torch.compile default mode submodules (fresh model):", flush=True)
    del model; torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(
        "itazap/blt-1b-hf", dtype=torch.bfloat16, device_map="cuda").eval()
    b = model.model
    for name in ["patcher", "local_encoder", "local_decoder", "global_transformer"]:
        mod = getattr(b, name)
        mod.forward = torch.compile(mod.forward)  # default: fusion, no cudagraphs
    got4, pre4, dec4, tot4 = blt_run(model, ids, ctx)  # compile warmup
    got5, pre5, dec5, tot5 = blt_run(model, ids, ctx)
    print(f"blt compile-default: decode {127/dec5:.1f} B/s total {tot5:.3f}s "
          f"MATCH eager {got5 == got}", flush=True)
    print("GRAPH_DONE", flush=True)


if __name__ == "__main__":
    main()
