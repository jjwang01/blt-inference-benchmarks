"""BLT serving phase 2: GPU-resident batched decode + batched prefill.

Phase-1 (serving_decode.StaticBLT) bottlenecks addressed:
L1  Host orchestration: phase 1 built cross-span idx/valid and the global
    qmask on CPU every step (torch.zeros + per-row Python loops + H2D copies)
    and synced entropy + argmax (.tolist()) twice per byte. Here ALL decode
    state lives in GPU buffers (token, entropies, open-patch start, completed
    count, current/pending global state, ctx window, position/slot counters,
    g_valid). Masks/indices are built on GPU inside the step. The whole byte
    step is one CUDA graph (mode='graph'), one torch.compile unit
    (mode='compile'), or eager with zero host syncs (mode='eager'). Host loop
    is graph.replay() / step() only; outputs accumulate in out_buf.
L3-exact  Temp/close merge: the decoder needs the open patch's global state
    only on the patch's final byte (entropy of that byte > thr). That temp
    state is *identical* to the permanent state appended when the patch
    closes on the next byte (same cross-state bytes, same attended cache,
    same position_id). Phase 1 computed both (2 global queries/row/step).
    Here one query/row/step computes the temp state; its KV slot is simply
    unmasked (g_valid) on the closing step. Exact in exact arithmetic; bf16
    batch-composition numerics caveat as in phase 1. This halves global
    queries and cross-state spans (2B -> B) and, at B1 with the split-graph
    conditional path, halves global *runs* (only temp steps, ~1/avg_patch_len
    of bytes, vs close-or-temp ~2/avg_patch_len in phase 1).
    No further exact deferral exists: a patch's global state is first needed
    by its final byte, the earliest step it is computable (needs that byte's
    encoder hidden). See stale-k approximate variant below.
L2  Batched prefill: left-padded prompts, one batched pass per module
    (patcher / hash-embed+encoder / span cross-states / global / decoder),
    per-row patch lengths from batched entropies, static caches fed by
    copying the dynamic prefill caches. Left pad byte 0 makes hash windows
    identical to HF's implicit zero padding. Decoder prefill needs no temp
    global state (decoder patch id <= completed-1 for every prompt byte).
L4  B1 split graphs: graph A = patcher+encoder, one scalar entropy sync,
    graph B = cross+global+decoder (temp steps only) or graph C = decoder
    only. Argmax fused in decoder graph, token never leaves GPU.

Approximate stale-k (mode='stale', k=stale_k): global runs every k byte
steps with up to k recorded temp-patch queries/row; decoder reuses the last
computed global state in between (stale by up to k-1 bytes). Clearly
approximate; divergence/BPB quantified in serving2_bench.py.

Limitations: greedy, entropy patching, no max_patch_length, cross_lmax caps
temp span length (tracked max reported; must exceed longest patch),
transformers 4.57.3 internals, bf16.
"""
import torch
from transformers.cache_utils import DynamicCache, StaticCache
from transformers.models.blt.modeling_blt import compute_hash_embeddings

PROMPT_SEEDS = [
    "The history of the steam engine stretches back into the first century, "
    "but practical engines only began to power factories and locomotives in "
    "the eighteenth century, transforming industry across Britain and then "
    "the world. Steam power soon drove ships, pumps, and mills of every kind. ",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n"
    "    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n"
    "    middle = [x for x in arr if x == pivot]\n"
    "    right = [x for x in arr if x > pivot]\n"
    "    return quicksort(left) + middle + quicksort(right)\n",
    "In a small village at the edge of the forest, there lived a clockmaker "
    "who repaired tower clocks for every parish in the valley. Each morning "
    "he wound the great clock above the market square and listened for the "
    "bell, which told the farmers when to bring their carts to town. ",
    "The city council voted on Tuesday to approve the new library, ending "
    "months of debate. The twelve million dollar project will include "
    "reading rooms, a cafe, and space for community events. Construction "
    "begins in March and is expected to finish within two years, officials said. ",
    "Photosynthesis is the process by which green plants convert sunlight, "
    "water, and carbon dioxide into oxygen and glucose. The light-dependent "
    "reactions take place in the thylakoid membranes of chloroplasts, where "
    "pigments absorb photons and drive the production of ATP and NADPH. ",
    "To make the sauce, melt butter in a wide pan over medium heat, add the "
    "minced garlic, and cook until fragrant but not browned. Pour in the "
    "cream, simmer gently for five minutes, then stir in grated parmesan, "
    "black pepper, and a pinch of nutmeg. Toss with hot pasta and serve. ",
    "Q: What is the capital of France?\nA: Paris\nQ: What is the capital of "
    "Japan?\nA: Tokyo\nQ: What is the capital of Australia?\nA: Canberra\n"
    "Q: What is the capital of Canada?\nA: Ottawa\nQ: What is the capital "
    "of Brazil?\nA: Brasilia\nQ: What is the capital of Egypt?\nA:",
    "The quarterly report showed revenue growth of eight percent, driven by "
    "strong demand in cloud services and advertising. Operating margins "
    "expanded despite higher infrastructure spending, and the company "
    "announced a new share repurchase program. Shares rose in after-hours "
    "trading following the announcement on Thursday afternoon. ",
]


def make_prompts(nbytes, count=8):
    out = []
    for i in range(count):
        if nbytes <= 400:
            seed = PROMPT_SEEDS[i % len(PROMPT_SEEDS)]
            text = (seed * (nbytes // len(seed.encode()) + 1)).encode()[:nbytes]
        else:
            # natural long prompt: concatenate distinct seeds (rotated),
            # avoiding repetition-degenerate entropy/patch lengths
            parts, j = [], i
            while sum(len(p.encode()) for p in parts) < nbytes:
                parts.append(PROMPT_SEEDS[j % len(PROMPT_SEEDS)])
                j += 1
            text = "".join(parts).encode()[:nbytes]
        out.append(text.decode("utf-8", "ignore"))
    return out


def patch_lengths_host(ent, thr):
    """Replicates BltPatcher.patch_lengths_from_entropies for one row.
    ent: list of entropies per prompt byte. Returns (lengths>0, next_is_new)."""
    T = len(ent)
    starts = [0, 1] + [t + 1 for t in range(1, T) if ent[t] > thr]
    ends = [s - 1 for s in starts[1:]] + [T - 1]
    raw = [e - s + 1 for s, e in zip(starts, ends)]
    next_new = bool(raw and raw[-1] == 0)
    return [L for L in raw if L > 0], next_new


def _entropy(logits):
    logp = torch.log_softmax(logits.float(), -1)
    return -(logp.exp() * logp).sum(-1)


class FastBLT:
    def __init__(self, model, mode="graph", max_new=128, cross_lmax=64,
                 stale_k=4):
        assert mode in ("eager", "compile", "graph", "split", "stale", "stale_graph")
        self.m, self.b = model, model.model
        self.cfg = self.b.config
        assert self.cfg.max_patch_length is None
        self.dev = next(model.parameters()).device
        self.thr = float(self.cfg.patching_threshold)
        self.mode, self.max_new = mode, max_new
        self.cross_lmax, self.stale_k = cross_lmax, stale_k
        prime = 1000000007
        powers, v = [], 1
        for _ in range(8):
            powers.append(v if v < 2**63 else v - 2**64)
            v = (v * prime) % 2**64
        self.prime_powers = torch.tensor(powers, dtype=torch.int64,
                                         device=self.dev)

    # ---------------- batched prefill ----------------
    def _static_from(self, dyn, config, max_len):
        sc = StaticCache(config=config, max_cache_len=max_len,
                         max_batch_size=self.B, device=self.dev,
                         dtype=torch.bfloat16)
        for li, layer in enumerate(dyn.layers):
            L = layer.keys.shape[2]
            shape = (self.B, layer.keys.shape[1], max_len, layer.keys.shape[3])
            sc.layers[li].keys = torch.zeros(shape, device=self.dev,
                                             dtype=torch.bfloat16)
            sc.layers[li].values = torch.zeros(shape, device=self.dev,
                                               dtype=torch.bfloat16)
            sc.layers[li].keys[:, :, :L] = layer.keys
            sc.layers[li].values[:, :, :L] = layer.values
            sc.layers[li].is_initialized = True
        return sc

    @torch.no_grad()
    def prefill(self, prompts_ids):
        """prompts_ids: list of [1,Ti] tensors (Ti may differ; left-padded).
        Returns first generated tokens (list)."""
        dev, B = self.dev, len(prompts_ids)
        self.B = B
        lens = [p.shape[1] for p in prompts_ids]
        Tmax = max(lens)
        self.Tmax, self.prompt_lens = Tmax, lens
        ids = torch.zeros(B, Tmax, dtype=torch.long, device=dev)
        pad = torch.tensor([Tmax - L for L in lens], device=dev)
        for i, p in enumerate(prompts_ids):
            ids[i, Tmax - lens[i]:] = p[0]
        self.pad = pad
        pos_ids = (torch.arange(Tmax, device=dev).unsqueeze(0)
                   - pad.unsqueeze(1)).clamp(min=0)
        cache_pos = torch.arange(Tmax, device=dev)
        # self-attention mask [B,1,Tmax,Tmax]: key>=pad and key<=query
        q = torch.arange(Tmax, device=dev)
        if int(pad.max()) == 0:
            valid = q.view(1, 1, 1, Tmax) <= q.view(1, 1, Tmax, 1)
        else:
            valid = (q.view(1, 1, 1, Tmax) >= pad.view(B, 1, 1, 1)) & \
                    (q.view(1, 1, 1, Tmax) <= q.view(1, 1, Tmax, 1))
        neg = torch.finfo(torch.bfloat16).min
        self_mask = torch.where(valid, torch.zeros((), dtype=torch.bfloat16,
                                                   device=dev),
                                torch.full((), neg, dtype=torch.bfloat16,
                                           device=dev))
        # patcher
        p = self.b.patcher
        h = p.embed_tokens(ids)
        pe = p.rotary_emb(h, pos_ids)
        p_dyn = DynamicCache()
        for layer in p.layers:
            h = layer(h, position_embeddings=pe, attention_mask=self_mask,
                      past_key_values=p_dyn, cache_position=cache_pos)
        ent = _entropy(p.lm_head(p.norm(h)))  # [B,Tmax]
        ent_rows = ent.tolist()
        lengths, next_new, completed = [], [], []
        for i in range(B):
            e = ent_rows[i][Tmax - lens[i]:]
            L, nn = patch_lengths_host(e, self.thr)
            lengths.append(L); next_new.append(nn)
            completed.append(len(L) if nn else len(L) - 1)
        assert min(completed) >= 1, completed
        self.lengths, self.completed_host = lengths, completed
        Pmax = max(completed)
        self.Pmax = Pmax
        # encoder
        embeds = compute_hash_embeddings(
            ids, self.b.local_encoder, self.b.encoder_hash_tok_embedding,
            self.cfg.encoder_hash_byte_group_nb_functions,
            self.cfg.encoder_hash_byte_group_size,
            self.cfg.encoder_hash_byte_group_vocab)
        e = self.b.local_encoder
        h = embeds
        pe = e.rotary_emb(h, pos_ids)
        e_dyn = DynamicCache()
        for layer in e.layers:
            h = layer(h, position_embeddings=pe, attention_mask=self_mask,
                      past_key_values=e_dyn, cache_position=cache_pos)
        enc_hidden = h
        # cross-states for completed patches (span gather)
        spans = []  # (row, start_slot, end_slot)
        for i in range(B):
            acc = Tmax - lens[i]
            for j, L in enumerate(lengths[i][:completed[i]]):
                spans.append((i, acc, acc + L)); acc += L
            for _ in range(completed[i], Pmax):
                spans.append((i, 0, 0))
        lmax_pre = max(1, max(en - st for _, st, en in spans))
        self.prefill_max_patch = lmax_pre
        cross = self._cross_states(enc_hidden, spans, lmax_pre)  # [B*Pmax,1,kd]
        cross = cross.view(B, Pmax, -1)
        # global prefill
        g = self.b.global_transformer
        gq = torch.arange(Pmax, device=dev)
        comp_t = torch.tensor(completed, device=dev)
        # causal only: valid query j<completed_i attends keys<=j (all valid
        # patches); invalid rows produce garbage states/KV masked in decode
        gvalid = gq.view(1, 1, 1, Pmax) <= gq.view(1, 1, Pmax, 1)
        gmask = torch.where(gvalid, torch.zeros((), dtype=torch.bfloat16,
                                                device=dev),
                            torch.full((), neg, dtype=torch.bfloat16,
                                       device=dev))
        g_dyn = DynamicCache()
        g_states = g(input_embeds=cross, attention_mask=gmask,
                     position_ids=gq.unsqueeze(0).expand(B, Pmax),
                     past_key_values=g_dyn, cache_position=gq)
        # decoder prefill: patch_embeds = completed states, mask picks dec id
        dec_ids = torch.zeros(B, Tmax, dtype=torch.long)
        for i in range(B):
            full = lengths[i] + ([0] if next_new[i] else [])
            shifted = full[1:]
            acc, bounds = 0, []
            for L in shifted:
                acc += L; bounds.append(acc)
            for pos in range(lens[i]):
                d = next((j for j, a in enumerate(bounds) if pos < a),
                         len(full) - 2)
                dec_ids[i, Tmax - lens[i] + pos] = min(d, completed[i] - 1)
        k = self.cfg.cross_attn_k
        dmask_bool = (dec_ids.unsqueeze(-1).to(dev)
                      == gq.view(1, 1, Pmax)).repeat_interleave(k, dim=-1)
        dmask = torch.where(dmask_bool.unsqueeze(1),
                            torch.zeros((), dtype=torch.bfloat16, device=dev),
                            torch.full((), neg, dtype=torch.bfloat16,
                                       device=dev))
        d_dyn = DynamicCache()
        out = None
        for st in range(0, Tmax, 256):
            en = min(Tmax, st + 256)
            out = self.b.local_decoder(
                input_ids=None, inputs_embeds=enc_hidden[:, st:en],
                patch_embeds=g_states,
                attention_mask=self_mask[:, :, st:en],
                position_ids=pos_ids[:, st:en],
                past_key_values=d_dyn, cache_position=cache_pos[st:en],
                encoder_attention_mask=dmask[:, :, st:en])
        logits = self.m.lm_head(out).float()
        self.prefill_logits = logits[:, -1]
        first = logits[:, -1].argmax(-1)  # [B]
        # ---- static caches + GPU decode state ----
        self.max_len = Tmax + self.max_new + 8
        self.max_patches = Pmax + self.max_new + 8
        self.p_cache = self._static_from(p_dyn, self.cfg.patcher_config,
                                         self.max_len)
        self.e_cache = self._static_from(e_dyn, self.cfg.encoder_config,
                                         self.max_len)
        self.d_cache = self._static_from(d_dyn, self.cfg.decoder_config,
                                         self.max_len)
        self.g_cache = self._static_from(g_dyn, self.cfg.global_config,
                                         self.max_patches)
        d_enc = enc_hidden.shape[-1]
        dg = g_states.shape[-1]
        self.enc_buf = torch.zeros(B, self.max_len, d_enc, device=dev,
                                   dtype=torch.bfloat16)
        self.enc_buf[:, :Tmax] = enc_hidden
        self.token = first.view(B, 1).clone()
        self.ent_prev = ent[:, -1].clone()          # [B] float32
        self.ent_cur = torch.zeros(B, device=dev)
        self.open_start = torch.tensor(
            [(Tmax if next_new[i] else Tmax - lengths[i][-1])
             for i in range(B)], device=dev)
        self.open_empty = torch.tensor(next_new, dtype=torch.bool, device=dev)
        self.completed = comp_t.clone()
        self.cur_g = g_states[torch.arange(B, device=dev),
                              comp_t - 1].view(B, 1, dg).clone()
        self.pending_g = self.cur_g.clone()
        self.ctx = torch.zeros(B, 8, dtype=torch.long, device=dev)
        for i, pr in enumerate(prompts_ids):
            tail = pr[0, -7:]
            self.ctx[i, 8 - len(tail):] = tail
        self.pos_slot = torch.tensor([Tmax], device=dev)
        self.pos_id = torch.tensor(lens, device=dev).view(B, 1)
        self.g_slot = torch.tensor([Pmax], device=dev)
        self.g_valid = (torch.arange(self.max_patches, device=dev).unsqueeze(0)
                        < comp_t.unsqueeze(1))
        self.out_buf = torch.zeros(B, self.max_new, dtype=torch.long,
                                   device=dev)
        self.out_buf[:, 0] = first
        self.out_idx = torch.tensor([1], device=dev)
        self.max_span = torch.zeros((), dtype=torch.long, device=dev)
        self.ar_len = torch.arange(self.max_len, device=dev)
        self.ar_patch = torch.arange(self.max_patches, device=dev)
        self.ar_lmax = torch.arange(self.cross_lmax, device=dev)
        self.ar_B = torch.arange(B, device=dev)
        self.last_logits = self.prefill_logits.clone()
        self._mask_step = torch.zeros(B, 1, 1, self.max_len,
                                      dtype=torch.bfloat16, device=dev)
        self._enc_step = torch.zeros(B, 1, d_enc, dtype=torch.bfloat16,
                                     device=dev)
        self.stats = {"global_runs": 0, "temp_rows": 0}
        if self.mode in ("stale", "stale_graph"):
            kk = self.stale_k
            self.rec_start = torch.zeros(B, kk, dtype=torch.long, device=dev)
            self.rec_end = torch.zeros(B, kk, dtype=torch.long, device=dev)
            self.rec_patch = torch.zeros(B, kk, dtype=torch.long, device=dev)
            self.rec_valid = torch.zeros(B, kk, dtype=torch.bool, device=dev)
            self.step_in_window = 0
        if self.mode == "compile":
            self._compile_pieces()
        elif self.mode == "graph":
            self._capture_whole()
        elif self.mode == "split":
            self._capture_split()
        elif self.mode == "stale_graph":
            snap = self._snapshot()
            self.stale_graphs = []
            for j in range(self.stale_k):
                self.step_in_window = j
                self.stale_graphs.append(self._capture(self._step_stale))
            self._restore(snap)
            self.step_in_window = 0
        return first.tolist()

    def _cross_states(self, enc, spans, lmax):
        """enc [B,T,d]; spans list of (row,start,end). Returns [len,1,k*d]."""
        e = self.b.local_encoder
        k = self.cfg.cross_attn_k
        n = len(spans)
        idx = torch.zeros(n, lmax, dtype=torch.long, device=self.dev)
        rows = torch.zeros(n, dtype=torch.long, device=self.dev)
        valid = torch.zeros(n, lmax, dtype=torch.bool, device=self.dev)
        for j, (r, st, en) in enumerate(spans):
            en = min(en, st + lmax)
            if en > st:
                rows[j] = r
                idx[j, :en - st] = torch.arange(st, en, device=self.dev)
                valid[j, :en - st] = True
        return self._cross_from_idx(enc, idx, rows, valid)

    def _cross_from_idx(self, enc, idx, rows, valid):
        e = self.b.local_encoder
        k = self.cfg.cross_attn_k
        n, lmax = idx.shape
        d = e.config.hidden_size
        dtype = enc.dtype
        padded = enc[rows.unsqueeze(1), idx]
        padded = padded.masked_fill(~valid.unsqueeze(-1), 0)
        reduced = padded.masked_fill(
            ~valid.unsqueeze(-1), torch.finfo(dtype).min).amax(1, keepdim=True)
        reduced = torch.where(valid.any(1, keepdim=True).unsqueeze(-1),
                              reduced, torch.zeros_like(reduced))
        pe = e.patch_embedding_projection(reduced).reshape(n, k, d)
        neg = torch.finfo(dtype).min
        cmask = torch.where(valid.view(n, 1, 1, lmax),
                            torch.zeros((), dtype=dtype, device=self.dev),
                            torch.full((), neg, dtype=dtype, device=self.dev))
        cmask = cmask.expand(n, 1, k, lmax).contiguous()
        out, _ = e.cross_attn_layers[0](hidden_states=pe,
                                        cross_attention_states=padded,
                                        attention_mask=cmask)
        return (pe + out).reshape(n, 1, -1)

    # ---------------- decode step pieces (GPU state) ----------------
    def _mask(self):
        valid = (self.ar_len.view(1, 1, 1, -1) <= self.pos_slot.view(1, 1, 1, 1)) & \
                (self.ar_len.view(1, 1, 1, -1) >= self.pad.view(-1, 1, 1, 1))
        neg = torch.finfo(torch.bfloat16).min
        return torch.where(valid, torch.zeros((), dtype=torch.bfloat16,
                                              device=self.dev),
                           torch.full((), neg, dtype=torch.bfloat16,
                                      device=self.dev))

    def _begin(self):
        """Boundary bookkeeping from ent_prev. Returns (closing, start_new)."""
        boundary = (self.ent_prev > self.thr) & (self.pos_id.view(-1) > 1)
        closing = boundary & ~self.open_empty
        # unmask temp KV slot written last step for closing rows
        prev_slot = self.g_slot - 1
        self.g_valid.copy_(torch.where(
            (self.ar_patch.view(1, -1) == prev_slot.view(1, 1))
            & closing.view(-1, 1),
            torch.ones((), dtype=torch.bool, device=self.dev), self.g_valid))
        self.completed.add_(closing.long())
        self.open_start.copy_(torch.where(boundary,
                                          self.pos_slot.expand(self.B),
                                          self.open_start))
        self.open_empty.copy_(self.open_empty & ~boundary)
        return closing, boundary

    def _patcher_encoder(self, mask):
        p = self.b.patcher
        h = p.embed_tokens(self.token)
        pe = p.rotary_emb(h, self.pos_id)
        for layer in p.layers:
            h = layer(h, position_embeddings=pe, attention_mask=mask,
                      past_key_values=self.p_cache,
                      cache_position=self.pos_slot)
        self.ent_cur.copy_(_entropy(p.lm_head(p.norm(h)))[:, -1])
        # ctx roll + hash embeds (graph-safe, in-place state)
        self.ctx.copy_(torch.cat([self.ctx[:, 1:], self.token], dim=1))
        e = self.b.local_encoder
        embeds = e.embed_tokens(self.ctx[:, -1:])
        vocab = self.cfg.encoder_hash_byte_group_vocab
        for idx, gsz in enumerate(self.cfg.encoder_hash_byte_group_size):
            window = self.ctx[:, 8 - gsz:]
            hh = (window * self.prime_powers[:gsz]).sum(-1, keepdim=True) % vocab
            embeds = embeds + self.b.encoder_hash_tok_embedding(hh + idx * vocab)
        h = embeds
        pe = e.rotary_emb(h, self.pos_id)
        for layer in e.layers:
            h = layer(h, position_embeddings=pe, attention_mask=mask,
                      past_key_values=self.e_cache,
                      cache_position=self.pos_slot)
        self.enc_buf.index_copy_(1, self.pos_slot, h)
        return h

    def _global_temp(self):
        """One query/row: temp state for rows whose byte is patch-final."""
        need_temp = self.ent_cur > self.thr
        span_start = torch.where(need_temp, self.open_start,
                                 self.pos_slot.expand(self.B))
        span_len = (self.pos_slot + 1 - span_start).clamp(min=1)
        self.max_span.copy_(torch.maximum(self.max_span, span_len.max()))
        idx = (span_start.unsqueeze(1) + self.ar_lmax.unsqueeze(0)) \
            .clamp(max=self.max_len - 1)
        valid = self.ar_lmax.unsqueeze(0) < span_len.unsqueeze(1)
        cross = self._cross_from_idx(self.enc_buf, idx, self.ar_B, valid)
        qvalid = torch.where(
            self.ar_patch.view(1, 1, 1, -1) == self.g_slot.view(1, 1, 1, 1),
            need_temp.view(-1, 1, 1, 1),
            self.g_valid.view(self.B, 1, 1, -1))
        neg = torch.finfo(torch.bfloat16).min
        qmask = torch.where(qvalid, torch.zeros((), dtype=torch.bfloat16,
                                                device=self.dev),
                            torch.full((), neg, dtype=torch.bfloat16,
                                       device=self.dev))
        states = self.b.global_transformer(
            input_embeds=cross, attention_mask=qmask,
            position_ids=self.completed.view(-1, 1),
            past_key_values=self.g_cache, cache_position=self.g_slot)
        m = need_temp.view(-1, 1, 1)
        self.cur_g.copy_(torch.where(m, states, self.cur_g))
        self.pending_g.copy_(torch.where(m, states, self.pending_g))
        self.g_slot.add_(1)
        return need_temp

    def _decoder_finish(self, enc_h, mask):
        out = self.b.local_decoder(
            input_ids=None, inputs_embeds=enc_h, patch_embeds=self.cur_g,
            attention_mask=mask, position_ids=self.pos_id,
            past_key_values=self.d_cache, cache_position=self.pos_slot,
            encoder_attention_mask=None)
        logits = self.m.lm_head(out).float()
        self.last_logits.copy_(logits[:, -1])
        self.token.copy_(logits[:, -1].argmax(-1, keepdim=True))
        self.out_buf.index_copy_(1, self.out_idx, self.token)
        self.out_idx.add_(1)
        self.ent_prev.copy_(self.ent_cur)
        self.pos_slot.add_(1)
        self.pos_id.add_(1)

    def _step_gpu(self):
        self._begin()
        mask = self._mask()
        enc_h = self._patcher_encoder(mask)
        self._global_temp()
        self._decoder_finish(enc_h, mask)

    # split graphs (B1 conditional global)
    def _step_a(self):
        self._begin()
        self._mask_step.copy_(self._mask())
        self._enc_step.copy_(self._patcher_encoder(self._mask_step))

    def _step_b(self):  # with global
        self._global_temp()
        self._decoder_finish(self._enc_step, self._mask_step)

    def _step_c(self):  # decoder only; g slot consumed only by global runs.
        # _begin unmasks g_slot-1 on closing; closing implies previous step
        # ran global (temp), so the slot arithmetic stays correct.
        self._decoder_finish(self._enc_step, self._mask_step)

    # stale-k approximate step (host branch, no sync)
    def _step_stale(self):
        self._begin_stale()
        mask = self._mask()
        enc_h = self._patcher_encoder(mask)
        need_temp = self.ent_cur > self.thr
        j = self.step_in_window
        self.rec_start[:, j] = torch.where(need_temp, self.open_start,
                                           self.pos_slot.expand(self.B))
        self.rec_end[:, j] = self.pos_slot + 1
        self.rec_patch[:, j] = self.completed
        self.rec_valid[:, j] = need_temp
        if j == self.stale_k - 1:
            self._global_stale()
            self.step_in_window = 0
        else:
            self.step_in_window = j + 1
        self._decoder_finish(enc_h, mask)

    def _begin_stale(self):
        boundary = (self.ent_prev > self.thr) & (self.pos_id.view(-1) > 1)
        closing = boundary & ~self.open_empty
        self.completed.add_(closing.long())
        self.open_start.copy_(torch.where(boundary,
                                          self.pos_slot.expand(self.B),
                                          self.open_start))
        self.open_empty.copy_(self.open_empty & ~boundary)

    def _global_stale(self):
        kk, B = self.stale_k, self.B
        starts = self.rec_start.reshape(B * kk)
        lens = (self.rec_end - self.rec_start).clamp(min=1).reshape(B * kk)
        self.max_span.copy_(torch.maximum(self.max_span, lens.max()))
        idx = (starts.unsqueeze(1) + self.ar_lmax.unsqueeze(0)) \
            .clamp(max=self.max_len - 1)
        valid = (self.ar_lmax.unsqueeze(0) < lens.unsqueeze(1)) & \
            self.rec_valid.reshape(B * kk, 1)
        rows = self.ar_B.repeat_interleave(kk)
        cross = self._cross_from_idx(self.enc_buf, idx, rows, valid)
        cross = cross.view(B, kk, -1)
        # qmask [B,1,kk,max_patches]: prior valid + causal recorded queries
        slot0 = self.g_slot  # first of kk new slots
        prior = self.g_valid.view(B, 1, 1, -1).expand(B, 1, kk, self.max_patches)
        qpos = self.ar_patch.view(1, 1, 1, -1) - slot0.view(1, 1, 1, 1)
        # recorded validity indexed by query slot offset (GPU slot arith.)
        off = (self.ar_patch.view(1, 1, 1, -1) - slot0.view(1, 1, 1, 1))
        in_win = (off >= 0) & (off < kk)
        rec_by_off = self.rec_valid[:, off.clamp(0, kk - 1).view(-1)] \
            .view(B, 1, 1, self.max_patches)
        causal = off <= torch.arange(kk, device=self.dev).view(1, 1, kk, 1)
        recv = in_win & rec_by_off & causal
        qvalid = prior | recv
        neg = torch.finfo(torch.bfloat16).min
        qmask = torch.where(qvalid, torch.zeros((), dtype=torch.bfloat16,
                                                device=self.dev),
                            torch.full((), neg, dtype=torch.bfloat16,
                                       device=self.dev))
        states = self.b.global_transformer(
            input_embeds=cross, attention_mask=qmask,
            position_ids=self.rec_patch,
            past_key_values=self.g_cache,
            cache_position=slot0 + torch.arange(kk, device=self.dev))
        # g_valid: recorded slots become permanent (their patches close or
        # will close next byte; unmasking now is safe because future global
        # queries should attend them once closed, and no global runs until
        # next window end, by which time all recorded patches have closed)
        self.g_valid.copy_(torch.where(
            in_win.view(1, -1), rec_by_off.view(B, -1), self.g_valid))
        self.g_slot.add_(kk)
        # cur_g := state of latest recorded patch <= current dec patch.
        # dec patch now = completed (if need_temp) else completed-1; the
        # latest recorded temp has patch idx <= that in all cases where the
        # decoder needs a state from this window.
        dec_patch = torch.where(self.ent_cur > self.thr, self.completed,
                                self.completed - 1)
        ok = self.rec_valid & (self.rec_patch <= dec_patch.unsqueeze(1))
        pick = torch.where(ok, torch.arange(kk, device=self.dev).unsqueeze(0),
                           torch.full((B, kk), -1, device=self.dev))
        pick = pick.max(dim=1).values
        has = pick >= 0
        chosen = states[self.ar_B, pick.clamp(min=0)].view(B, 1, -1)
        self.cur_g.copy_(torch.where(has.view(-1, 1, 1), chosen, self.cur_g))
        self.rec_valid.zero_()

    # compiled pieces (whole-step compile hits an Inductor/Triton
    # scalar-broadcast bug on GPU counter buffers; pieces take explicit
    # tensor args like phase 1, bookkeeping stays eager GPU ops, no syncs)
    def _piece_patcher(self, token, pos_id, mask):
        p = self.b.patcher
        h = p.embed_tokens(token)
        pe = p.rotary_emb(h, pos_id)
        for layer in p.layers:
            h = layer(h, position_embeddings=pe, attention_mask=mask,
                      past_key_values=self.p_cache,
                      cache_position=self.pos_slot)
        return _entropy(p.lm_head(p.norm(h)))[:, -1]

    def _piece_encoder(self, ctx, pos_id, mask):
        e = self.b.local_encoder
        embeds = e.embed_tokens(ctx[:, -1:])
        vocab = self.cfg.encoder_hash_byte_group_vocab
        for idx, gsz in enumerate(self.cfg.encoder_hash_byte_group_size):
            window = ctx[:, 8 - gsz:]
            hh = (window * self.prime_powers[:gsz]).sum(-1, keepdim=True) % vocab
            embeds = embeds + self.b.encoder_hash_tok_embedding(hh + idx * vocab)
        h = embeds
        pe = e.rotary_emb(h, pos_id)
        for layer in e.layers:
            h = layer(h, position_embeddings=pe, attention_mask=mask,
                      past_key_values=self.e_cache,
                      cache_position=self.pos_slot)
        return h

    def _piece_cross_global(self, idx, valid, qmask, positions):
        cross = self._cross_from_idx(self.enc_buf, idx, self.ar_B, valid)
        return self.b.global_transformer(
            input_embeds=cross, attention_mask=qmask, position_ids=positions,
            past_key_values=self.g_cache, cache_position=self.g_slot)

    def _piece_decoder(self, enc_h, cur_g, pos_id, mask):
        out = self.b.local_decoder(
            input_ids=None, inputs_embeds=enc_h, patch_embeds=cur_g,
            attention_mask=mask, position_ids=pos_id,
            past_key_values=self.d_cache, cache_position=self.pos_slot,
            encoder_attention_mask=None)
        return self.m.lm_head(out).float()[:, -1]

    def _compile_pieces(self):
        self._piece_patcher = torch.compile(self._piece_patcher)
        self._piece_encoder = torch.compile(self._piece_encoder)
        self._piece_cross_global = torch.compile(self._piece_cross_global)
        self._piece_decoder = torch.compile(self._piece_decoder)

    def _step_compile(self):
        self._begin()
        mask = self._mask()
        self.ent_cur.copy_(self._piece_patcher(self.token, self.pos_id, mask))
        self.ctx.copy_(torch.cat([self.ctx[:, 1:], self.token], dim=1))
        enc_h = self._piece_encoder(self.ctx, self.pos_id, mask)
        self.enc_buf.index_copy_(1, self.pos_slot, enc_h)
        need_temp = self.ent_cur > self.thr
        span_start = torch.where(need_temp, self.open_start,
                                 self.pos_slot.expand(self.B))
        span_len = (self.pos_slot + 1 - span_start).clamp(min=1)
        self.max_span.copy_(torch.maximum(self.max_span, span_len.max()))
        idx = (span_start.unsqueeze(1) + self.ar_lmax.unsqueeze(0)) \
            .clamp(max=self.max_len - 1)
        valid = self.ar_lmax.unsqueeze(0) < span_len.unsqueeze(1)
        qvalid = torch.where(
            self.ar_patch.view(1, 1, 1, -1) == self.g_slot.view(1, 1, 1, 1),
            need_temp.view(-1, 1, 1, 1),
            self.g_valid.view(self.B, 1, 1, -1))
        neg = torch.finfo(torch.bfloat16).min
        qmask = torch.where(qvalid, torch.zeros((), dtype=torch.bfloat16,
                                                device=self.dev),
                            torch.full((), neg, dtype=torch.bfloat16,
                                       device=self.dev))
        states = self._piece_cross_global(idx, valid, qmask,
                                          self.completed.view(-1, 1))
        m = need_temp.view(-1, 1, 1)
        self.cur_g.copy_(torch.where(m, states, self.cur_g))
        self.pending_g.copy_(torch.where(m, states, self.pending_g))
        self.g_slot.add_(1)
        logits = self._piece_decoder(enc_h, self.cur_g, self.pos_id, mask)
        self.last_logits.copy_(logits)
        self.token.copy_(logits.argmax(-1, keepdim=True))
        self.out_buf.index_copy_(1, self.out_idx, self.token)
        self.out_idx.add_(1)
        self.ent_prev.copy_(self.ent_cur)
        self.pos_slot.add_(1)
        self.pos_id.add_(1)

    # ---------------- graph capture ----------------
    def _snapshot(self):
        snap = {}
        for name in ("token", "ent_prev", "ent_cur", "open_start",
                     "open_empty", "completed", "cur_g", "pending_g", "ctx",
                     "pos_slot", "pos_id", "g_slot", "g_valid", "enc_buf",
                     "out_buf", "out_idx", "max_span"):
            snap[name] = getattr(self, name).clone()
        if hasattr(self, "rec_valid"):
            for name in ("rec_start", "rec_end", "rec_patch", "rec_valid"):
                snap[name] = getattr(self, name).clone()
        for cname in ("p_cache", "e_cache", "d_cache", "g_cache"):
            cache = getattr(self, cname)
            snap[cname] = [(l.keys.clone(), l.values.clone())
                           for l in cache.layers]
        return snap

    def _restore(self, snap):
        for name, val in snap.items():
            if name.endswith("_cache"):
                cache = getattr(self, name)
                for layer, (k, v) in zip(cache.layers, val):
                    layer.keys.copy_(k); layer.values.copy_(v)
            else:
                getattr(self, name).copy_(val)

    def _capture(self, fn):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        return g

    def _capture_whole(self):
        snap = self._snapshot()
        self.graph = self._capture(self._step_gpu)
        self._restore(snap)

    def _capture_split(self):
        snap = self._snapshot()
        self.graph_a = self._capture(self._step_a)
        self.graph_b = self._capture(self._step_b)
        self._restore(snap)
        self.graph_c_only = self._capture(self._step_c)
        self._restore(snap)

    # ---------------- public generate ----------------
    @torch.no_grad()
    def generate(self, prompts_ids, max_new=None):
        max_new = max_new or self.max_new
        first = self.prefill(prompts_ids)
        self.decode_steps(max_new - 1)
        return self.out_buf[:, :max_new].tolist()

    @torch.no_grad()
    def decode_steps(self, n):
        if self.mode == "graph":
            for _ in range(n):
                self.graph.replay()
            self.stats["global_runs"] += n
        elif self.mode == "split":
            for _ in range(n):
                self.graph_a.replay()
                ent = float(self.ent_cur[0])  # B1 scalar sync
                if ent > self.thr:
                    self.graph_b.replay()
                    self.stats["global_runs"] += 1
                else:
                    self.graph_c_only.replay()
        elif self.mode == "compile":
            for _ in range(n):
                self._step_compile()
            self.stats["global_runs"] += n
        elif self.mode == "stale":
            for _ in range(n):
                self._step_stale()
            self.stats["global_runs"] += n // self.stale_k
        elif self.mode == "stale_graph":
            for _ in range(n):
                self.stale_graphs[self.step_in_window].replay()
                self.step_in_window = (self.step_in_window + 1) % self.stale_k
            self.stats["global_runs"] += n // self.stale_k
        else:
            for _ in range(n):
                self._step_gpu()
            self.stats["global_runs"] += n
