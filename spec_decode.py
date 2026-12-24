"""BLT speculative decoding: draft k bytes cheaply, verify in one parallel
chunk pass through the full model, accept longest matching prefix + bonus.

Draft candidates:
  patcher : entropy/patcher model alone as a byte LM (14 layers, hidden 768
            at 1B). Draft steps write patcher KV at the same slots the verify
            chunk recomputes, so rollback is free.
  stale   : patcher+encoder+decoder steps with global state frozen (skip
            global temp steps). Exact until the first patch-final byte in
            the draft span; diverges only via stale cur_g afterwards.
            Draft KV is overwritten by the verify chunk; scalar state is
            snapshot/restored.

Verify: chunk of [pending_token] + draft[0:k] through patcher/encoder in
parallel, global queries only for patches ending inside the chunk (parallel),
decoder in parallel with per-position patch embeds. Logits at position i
predict byte i+1; accept draft prefix matching argmax, bonus = argmax at
first mismatch (or after last draft byte). State advances by fed bytes
(pending + accepted); rejected global query slots are invalidated and
g_slot rewound; byte caches are overwritten by the next chunk (masks bound
keys to current slot), so no cache copying on rollback.

Exactness: greedy output must match FastBLT split-graph reference byte for
byte (bf16 chunk-vs-step numerics may flip near-ties; divergence reported).
"""
import json, os, statistics, sys, time
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from serving2_decode import FastBLT, make_prompts, _entropy

DEV = "cuda"
RESULTS = {}
if os.path.exists("spec_partial.json"):
    RESULTS = json.load(open("spec_partial.json"))

def save(key, val):
    RESULTS[key] = val
    json.dump(RESULTS, open("spec_partial.json", "w"), indent=1)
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
    ids = [tok(p, return_tensors="pt")["input_ids"].to(DEV) for p in ps]
    return [ids[i % 8] for i in range(B)]


class SpecBLT:
    """Batch-1 speculative decode on top of FastBLT eager state."""

    def __init__(self, model, draft="patcher", k=4, max_new=128,
                 compile_verify=False, graph_draft=False, graph_verify=False):
        self.fb = FastBLT(model, mode="eager", max_new=max_new + 64)
        self.m, self.b = model, model.model
        self.cfg = self.b.config
        self.thr = float(self.cfg.patching_threshold)
        self.draft_mode, self.k = draft, k
        self.max_new = max_new
        self.compile_verify = compile_verify
        self.graph_draft = graph_draft
        self.graph_verify = graph_verify
        self.pending_slot = None
        self.stats = {"rounds": 0, "accepted": 0, "draft_bytes": 0,
                      "accept_hist": {}, "draft_s": 0.0, "verify_s": 0.0,
                      "advance_s": 0.0}
        self._verify_compiled = None
        self._pieces = None

    # ---------- draft: patcher LM ----------
    def _draft_patcher(self, t0, s, pad):
        fb, p = self.fb, self.b.patcher
        neg = torch.finfo(torch.bfloat16).min
        tok = torch.tensor([[t0]], device=DEV)
        out = []
        for j in range(self.k):
            slot = s + j
            valid = (fb.ar_len.view(1, 1, 1, -1) <= slot) & \
                    (fb.ar_len.view(1, 1, 1, -1) >= pad)
            mask = torch.where(valid, torch.zeros((), dtype=torch.bfloat16,
                                                  device=DEV),
                               torch.full((), neg, dtype=torch.bfloat16,
                                          device=DEV))
            h = p.embed_tokens(tok)
            pe = p.rotary_emb(h, torch.tensor([[fb.prompt_lens[0] + (slot - fb.Tmax)]],
                                              device=DEV))
            for layer in p.layers:
                h = layer(h, position_embeddings=pe, attention_mask=mask,
                          past_key_values=fb.p_cache,
                          cache_position=torch.tensor([slot], device=DEV))
            nxt = p.lm_head(p.norm(h))[:, -1].argmax(-1)
            out.append(int(nxt[0]))
            tok = nxt.view(1, 1)
        return out

    # ---------- draft: patcher LM, graphed ----------
    def _patcher_draft_step(self):
        fb, pp = self.fb, self.b.patcher
        neg = torch.finfo(torch.bfloat16).min
        valid = (fb.ar_len.view(1, 1, 1, -1) <= self.pd_slot.view(1, 1, 1, 1)) & \
                (fb.ar_len.view(1, 1, 1, -1) >= self.pd_pad)
        mask = torch.where(valid, torch.zeros((), dtype=torch.bfloat16,
                                              device=DEV),
                           torch.full((), neg, dtype=torch.bfloat16,
                                      device=DEV))
        h = pp.embed_tokens(self.pd_tok)
        pe = pp.rotary_emb(h, self.pd_pos)
        for layer in pp.layers:
            h = layer(h, position_embeddings=pe, attention_mask=mask,
                      past_key_values=fb.p_cache,
                      cache_position=self.pd_slot)
        nxt = pp.lm_head(pp.norm(h))[:, -1].argmax(-1)
        self.draft_buf.index_copy_(0, self.draft_idx, nxt)
        self.draft_idx.add_(1)
        self.pd_tok.copy_(nxt.view(1, 1))
        self.pd_slot.add_(1)
        self.pd_pos.add_(1)

    def _draft_patcher_graph(self, t0, s, pad):
        fb = self.fb
        if not hasattr(self, "_pd_graph"):
            self.draft_buf = torch.zeros(64, dtype=torch.long, device=DEV)
            self.draft_idx = torch.zeros(1, dtype=torch.long, device=DEV)
            self.pd_tok = torch.zeros(1, 1, dtype=torch.long, device=DEV)
            self.pd_pos = torch.zeros(1, 1, dtype=torch.long, device=DEV)
            self.pd_slot = torch.zeros(1, dtype=torch.long, device=DEV)
            self.pd_pad = pad
            self.pd_tok.fill_(t0); self.pd_slot.fill_(s)
            self.pd_pos.fill_(int(fb.pos_id[0, 0]))
            self._pd_graph = fb._capture(self._patcher_draft_step)
        self.draft_idx.zero_()
        self.pd_tok.fill_(t0); self.pd_slot.fill_(s)
        self.pd_pos.fill_(int(fb.pos_id[0, 0]))
        for _ in range(self.k):
            self._pd_graph.replay()
        return self.draft_buf[:self.k].tolist()

    # ---------- draft: stale-global decoder steps ----------
    def _scalar_snap(self):
        fb = self.fb
        names = ("token", "ent_prev", "ent_cur", "open_start", "open_empty",
                 "completed", "cur_g", "pending_g", "ctx", "pos_slot",
                 "pos_id", "g_slot", "g_valid", "out_idx")
        return {n: getattr(fb, n).clone() for n in names}

    def _scalar_restore(self, snap):
        for n, v in snap.items():
            getattr(self.fb, n).copy_(v)

    def _stale_step(self):
        fb = self.fb
        fb._begin()
        mask = fb._mask()
        enc_h = fb._patcher_encoder(mask)
        fb._decoder_finish(enc_h, mask)  # cur_g frozen: no _global_temp

    def _stale_step_buf(self):
        self._stale_step()
        self.draft_buf.index_copy_(0, self.draft_idx,
                                   self.fb.token.view(-1))
        self.draft_idx.add_(1)

    def _draft_stale(self):
        snap = self._scalar_snap()
        if self.graph_draft:
            if not hasattr(self, "_draft_graph"):
                self.draft_buf = torch.zeros(64, dtype=torch.long, device=DEV)
                self.draft_idx = torch.zeros(1, dtype=torch.long, device=DEV)
                self._draft_graph = self.fb._capture(self._stale_step_buf)
                self._scalar_restore(snap)
            self.draft_idx.zero_()
            for _ in range(self.k):
                self._draft_graph.replay()
            out = self.draft_buf[:self.k].tolist()
        else:
            out = []
            for _ in range(self.k):
                self._stale_step()
                out.append(int(self.fb.token[0, 0]))
        self._scalar_restore(snap)
        return out

    # ---------- verify chunk ----------
    def _build_pieces(self):
        fb, b = self.fb, self.b
        L = self.k + 1
        neg = torch.finfo(torch.bfloat16).min

        def piece_patcher(ids, mask, slots, pos_ids):
            pp = b.patcher
            h = pp.embed_tokens(ids)
            pe = pp.rotary_emb(h, pos_ids)
            for layer in pp.layers:
                h = layer(h, position_embeddings=pe, attention_mask=mask,
                          past_key_values=fb.p_cache, cache_position=slots)
            return _entropy(pp.lm_head(pp.norm(h)))[0]

        def piece_encoder(ids, seq, mask, slots, pos_ids):
            e = b.local_encoder
            embeds = e.embed_tokens(ids)
            vocab = self.cfg.encoder_hash_byte_group_vocab
            for idx_g, gsz in enumerate(
                    self.cfg.encoder_hash_byte_group_size):
                widx = (torch.arange(L, device=DEV).unsqueeze(1)
                        + torch.arange(gsz, device=DEV).unsqueeze(0)
                        + (8 - gsz + 1))
                wins = seq[widx]
                hh = (wins * fb.prime_powers[:gsz]).sum(-1, keepdim=True) % vocab
                embeds = embeds + b.encoder_hash_tok_embedding(
                    hh + idx_g * vocab).view(1, L, -1)
            h = embeds
            pe = e.rotary_emb(h, pos_ids)
            for layer in e.layers:
                h = layer(h, position_embeddings=pe, attention_mask=mask,
                          past_key_values=fb.e_cache, cache_position=slots)
            return h

        def piece_cross(idx, valid):
            rows = torch.zeros(idx.shape[0], dtype=torch.long, device=DEV)
            return fb._cross_from_idx(fb.enc_buf, idx, rows, valid)

        def piece_global(cross, qmask, qpos, qslots):
            return b.global_transformer(
                input_embeds=cross, attention_mask=qmask,
                position_ids=qpos, past_key_values=fb.g_cache,
                cache_position=qslots)

        def piece_decoder(h, patch_embeds, mask, pos_ids, slots, dmask):
            out = b.local_decoder(
                input_ids=None, inputs_embeds=h, patch_embeds=patch_embeds,
                attention_mask=mask, position_ids=pos_ids,
                past_key_values=fb.d_cache, cache_position=slots,
                encoder_attention_mask=dmask)
            return self.m.lm_head(out).float()[0]

        pieces = {"patcher": piece_patcher, "encoder": piece_encoder,
                  "cross": piece_cross, "global": piece_global,
                  "decoder": piece_decoder}
        if self.compile_verify:
            pieces = {n: torch.compile(f) for n, f in pieces.items()}
        self._pieces = pieces
        kk = self.cfg.cross_attn_k
        dmask_bool = torch.eye(L, dtype=torch.bool, device=DEV) \
            .repeat_interleave(kk, dim=-1)
        self._dmask = torch.where(
            dmask_bool.view(1, 1, L, L * kk),
            torch.zeros((), dtype=torch.bfloat16, device=DEV),
            torch.full((), neg, dtype=torch.bfloat16, device=DEV))

    def _verify_chunk(self, chunk):
        """chunk: list of byte ids, chunk[0]=pending token. Returns dict with
        pred argmax per position, entropies, and state-advance info."""
        fb = self.fb
        if self._pieces is None:
            self._build_pieces()
        P = self._pieces
        L = len(chunk)
        s = int(fb.pos_slot[0]); p0 = int(fb.pos_id[0, 0]); pad = int(fb.pad[0])
        neg = torch.finfo(torch.bfloat16).min
        ids = torch.tensor([chunk], device=DEV)
        slots = torch.arange(s, s + L, device=DEV)
        pos_ids = torch.arange(p0, p0 + L, device=DEV).unsqueeze(0)
        valid = (fb.ar_len.view(1, 1, 1, -1) <= slots.view(1, 1, L, 1)) & \
                (fb.ar_len.view(1, 1, 1, -1) >= pad)
        mask = torch.where(valid, torch.zeros((), dtype=torch.bfloat16,
                                              device=DEV),
                           torch.full((), neg, dtype=torch.bfloat16,
                                      device=DEV))
        ent = P["patcher"](ids, mask, slots, pos_ids)
        ent_list = ent.tolist()
        ent_prev = float(fb.ent_prev[0])
        boundary = [ent_prev > self.thr and p0 > 1] + \
                   [ent_list[i - 1] > self.thr for i in range(1, L)]
        open_start = int(fb.open_start[0]); open_empty = bool(fb.open_empty[0])
        completed = int(fb.completed[0])
        queries = []
        completed_after, open_start_at = [], []
        for i in range(L):
            if boundary[i]:
                if not open_empty:
                    completed += 1
                open_start = s + i
                open_empty = False
            completed_after.append(completed)
            open_start_at.append(open_start)
            if ent_list[i] > self.thr:
                queries.append((i, open_start, s + i + 1, completed))
        seq = torch.tensor(fb.ctx[0].tolist() + chunk, device=DEV)
        h = P["encoder"](ids, seq, mask, slots, pos_ids)
        fb.enc_buf[:, s:s + L] = h
        g_slot0 = int(fb.g_slot[0])
        Q = len(queries); Qpad = L
        # cross states, padded to Qpad queries, fixed lmax
        lmax = fb.cross_lmax
        idx = torch.zeros(Qpad, lmax, dtype=torch.long, device=DEV)
        cvalid = torch.zeros(Qpad, lmax, dtype=torch.bool, device=DEV)
        for qi, (i, st, en, pidx) in enumerate(queries):
            ln = min(en - st, lmax)
            assert en - st <= lmax, "patch longer than cross_lmax"
            idx[qi, :ln] = torch.arange(st, st + ln, device=DEV)
            cvalid[qi, :ln] = True
        cross = P["cross"](idx, cvalid).view(1, Qpad, -1)
        gvalid = fb.g_valid.clone()
        if boundary[0] and self.pending_slot is not None:
            gvalid[0, self.pending_slot] = True
        qslots = torch.arange(g_slot0, g_slot0 + Qpad, device=DEV)
        key_is_query = (fb.ar_patch.view(1, 1, 1, -1) >= g_slot0) & \
                       (fb.ar_patch.view(1, 1, 1, -1) < g_slot0 + Q)
        causal_q = fb.ar_patch.view(1, 1, 1, -1) <= qslots.view(1, 1, Qpad, 1)
        qvalid = gvalid.view(1, 1, 1, -1).expand(1, 1, Qpad, -1).clone()
        qvalid = qvalid | (key_is_query & causal_q)
        if Q < Qpad:  # dummy rows attend slot 0 (avoid NaN), output ignored
            qvalid[0, 0, Q:, :] = False
            qvalid[0, 0, Q:, 0] = True
        qmask = torch.where(qvalid, torch.zeros((), dtype=torch.bfloat16,
                                                device=DEV),
                            torch.full((), neg, dtype=torch.bfloat16,
                                       device=DEV))
        qpos = torch.zeros(1, Qpad, dtype=torch.long, device=DEV)
        for qi, (i, st, en, pidx) in enumerate(queries):
            qpos[0, qi] = pidx
        states = P["global"](cross, qmask, qpos, qslots)
        query_states = {}
        for qi, (i, st, en, pidx) in enumerate(queries):
            query_states[i] = (g_slot0 + qi, states[0, qi])
        cur = fb.cur_g[0, 0]
        cur_g_at = []
        for i in range(L):
            if i in query_states:
                cur = query_states[i][1]
            cur_g_at.append(cur)
        patch_embeds = torch.stack(cur_g_at).view(1, L, -1)
        logits = P["decoder"](h, patch_embeds, mask, pos_ids, slots,
                              self._dmask)
        return {"pred": logits.argmax(-1).tolist(), "ent": ent_list,
                "boundary": boundary, "queries": queries,
                "query_states": query_states, "cur_g_at": cur_g_at,
                "completed_after": completed_after,
                "open_start_at": open_start_at, "s": s, "g_slot0": g_slot0,
                "Qpad": Qpad}

    # ---------- verify: graphed pieces with static buffers ----------
    def _build_verify_graphs_buffers_only(self):
        fb = self.fb
        if self._pieces is None:
            self._build_pieces()
        # use eager pieces inside graphs
        self._pieces_eager = self._pieces
        if self.compile_verify:
            self.compile_verify = False
            self._pieces = None
            self._build_pieces()
            self._pieces_eager = self._pieces
        P = self._pieces_eager
        L = self.k + 1; Qpad = L; lmax = fb.cross_lmax
        dg = fb.cur_g.shape[-1]
        self.v_ids = torch.zeros(1, L, dtype=torch.long, device=DEV)
        self.v_mask = torch.zeros(1, 1, L, fb.max_len, dtype=torch.bfloat16,
                                  device=DEV)
        self.v_slots = torch.zeros(L, dtype=torch.long, device=DEV)
        self.v_pos = torch.zeros(1, L, dtype=torch.long, device=DEV)
        self.v_seq = torch.zeros(8 + L, dtype=torch.long, device=DEV)
        self.v_ent = torch.zeros(L, device=DEV)
        self.v_h = torch.zeros(1, L, fb.enc_buf.shape[-1],
                               dtype=torch.bfloat16, device=DEV)
        self.v_idx = torch.zeros(Qpad, lmax, dtype=torch.long, device=DEV)
        self.v_cvalid = torch.zeros(Qpad, lmax, dtype=torch.bool, device=DEV)
        self.v_qmask = torch.zeros(1, 1, Qpad, fb.max_patches,
                                   dtype=torch.bfloat16, device=DEV)
        self.v_qpos = torch.zeros(1, Qpad, dtype=torch.long, device=DEV)
        self.v_qslots = torch.zeros(Qpad, dtype=torch.long, device=DEV)
        self.v_sel = torch.zeros(L, dtype=torch.long, device=DEV)
        self.v_logits = torch.zeros(L, self.m.lm_head.weight.shape[0],
                                    device=DEV)
        self.v_states = torch.zeros(1, Qpad, dg, dtype=torch.bfloat16,
                                    device=DEV)

        def graph1():
            ent = P["patcher"](self.v_ids, self.v_mask, self.v_slots,
                               self.v_pos)
            self.v_ent.copy_(ent)
            h = P["encoder"](self.v_ids, self.v_seq, self.v_mask,
                             self.v_slots, self.v_pos)
            self.v_h.copy_(h)
            fb.enc_buf.index_copy_(1, self.v_slots, h)

        def graph2():
            cross = P["cross"](self.v_idx, self.v_cvalid).view(1, Qpad, -1)
            states = P["global"](cross, self.v_qmask, self.v_qpos,
                                 self.v_qslots)
            self.v_states.copy_(states)
            all_states = torch.cat([states[0], fb.cur_g.view(1, -1)], dim=0)
            patch_embeds = all_states[self.v_sel].view(1, L, -1)
            logits = P["decoder"](self.v_h, patch_embeds, self.v_mask,
                                  self.v_pos, self.v_slots, self._dmask)
            self.v_logits.copy_(logits)

        self._vg1_fn, self._vg2_fn = graph1, graph2

    def _capture_verify_graphs(self):
        fb = self.fb
        snap = fb._snapshot()
        self._vg1 = fb._capture(self._vg1_fn)
        fb._restore(snap)
        self._vg2 = fb._capture(self._vg2_fn)
        fb._restore(snap)

    def _verify_chunk_graph(self, chunk):
        fb = self.fb
        L = len(chunk); Qpad = L; lmax = fb.cross_lmax
        s = int(fb.pos_slot[0]); p0 = int(fb.pos_id[0, 0]); pad = int(fb.pad[0])
        neg = torch.finfo(torch.bfloat16).min
        if not hasattr(self, "_vg1"):
            # prime buffers with this chunk for capture shapes
            self._build_verify_graphs_prime(chunk, s, p0, pad)
        slots = torch.arange(s, s + L, device=DEV)
        valid = (fb.ar_len.view(1, 1, 1, -1) <= slots.view(1, 1, L, 1)) & \
                (fb.ar_len.view(1, 1, 1, -1) >= pad)
        self.v_ids.copy_(torch.tensor([chunk], device=DEV))
        self.v_mask.copy_(torch.where(
            valid, torch.zeros((), dtype=torch.bfloat16, device=DEV),
            torch.full((), neg, dtype=torch.bfloat16, device=DEV)))
        self.v_slots.copy_(slots)
        self.v_pos.copy_(torch.arange(p0, p0 + L, device=DEV).unsqueeze(0))
        self.v_seq.copy_(torch.tensor(fb.ctx[0].tolist() + chunk, device=DEV))
        self._vg1.replay()
        ent_list = self.v_ent.tolist()
        ent_prev = float(fb.ent_prev[0])
        boundary = [ent_prev > self.thr and p0 > 1] + \
                   [ent_list[i - 1] > self.thr for i in range(1, L)]
        open_start = int(fb.open_start[0]); open_empty = bool(fb.open_empty[0])
        completed = int(fb.completed[0])
        queries, completed_after, open_start_at = [], [], []
        for i in range(L):
            if boundary[i]:
                if not open_empty:
                    completed += 1
                open_start = s + i
                open_empty = False
            completed_after.append(completed)
            open_start_at.append(open_start)
            if ent_list[i] > self.thr:
                queries.append((i, open_start, s + i + 1, completed))
        g_slot0 = int(fb.g_slot[0]); Q = len(queries)
        idx = torch.zeros(Qpad, lmax, dtype=torch.long, device=DEV)
        cvalid = torch.zeros(Qpad, lmax, dtype=torch.bool, device=DEV)
        for qi, (i, st, en, pidx) in enumerate(queries):
            ln = min(en - st, lmax)
            assert en - st <= lmax
            idx[qi, :ln] = torch.arange(st, st + ln, device=DEV)
            cvalid[qi, :ln] = True
        self.v_idx.copy_(idx); self.v_cvalid.copy_(cvalid)
        gvalid = fb.g_valid.clone()
        if boundary[0] and self.pending_slot is not None:
            gvalid[0, self.pending_slot] = True
        qslots = torch.arange(g_slot0, g_slot0 + Qpad, device=DEV)
        key_is_query = (fb.ar_patch.view(1, 1, 1, -1) >= g_slot0) & \
                       (fb.ar_patch.view(1, 1, 1, -1) < g_slot0 + Q)
        causal_q = fb.ar_patch.view(1, 1, 1, -1) <= qslots.view(1, 1, Qpad, 1)
        qvalid = gvalid.view(1, 1, 1, -1).expand(1, 1, Qpad, -1).clone()
        qvalid = qvalid | (key_is_query & causal_q)
        if Q < Qpad:
            qvalid[0, 0, Q:, :] = False
            qvalid[0, 0, Q:, 0] = True
        self.v_qmask.copy_(torch.where(
            qvalid, torch.zeros((), dtype=torch.bfloat16, device=DEV),
            torch.full((), neg, dtype=torch.bfloat16, device=DEV)))
        qpos = torch.zeros(1, Qpad, dtype=torch.long, device=DEV)
        for qi, (i, st, en, pidx) in enumerate(queries):
            qpos[0, qi] = pidx
        self.v_qpos.copy_(qpos); self.v_qslots.copy_(qslots)
        # sel: query index for patch-final positions (cumulative), else Qpad
        # (= cur_g appended slot); after a query, later positions use it
        sel, cur_sel = [], Qpad
        q_at = {q[0]: qi for qi, q in enumerate(queries)}
        for i in range(L):
            if i in q_at:
                cur_sel = q_at[i]
            sel.append(cur_sel)
        self.v_sel.copy_(torch.tensor(sel, device=DEV))
        self._vg2.replay()
        pred = self.v_logits.argmax(-1).tolist()
        states = self.v_states.clone()
        query_states = {i: (g_slot0 + qi, states[0, qi])
                        for qi, (i, st, en, pidx) in enumerate(queries)}
        cur = fb.cur_g[0, 0]; cur_g_at = []
        for i in range(L):
            if i in query_states:
                cur = query_states[i][1]
            cur_g_at.append(cur)
        return {"pred": pred, "ent": ent_list, "boundary": boundary,
                "queries": queries, "query_states": query_states,
                "cur_g_at": cur_g_at, "completed_after": completed_after,
                "open_start_at": open_start_at, "s": s, "g_slot0": g_slot0,
                "Qpad": Qpad}

    def _build_verify_graphs_prime(self, chunk, s, p0, pad):
        # build buffers, fill with chunk, capture; state restored inside
        self._build_verify_graphs_buffers_only()
        L = len(chunk)
        neg = torch.finfo(torch.bfloat16).min
        fb = self.fb
        slots = torch.arange(s, s + L, device=DEV)
        valid = (fb.ar_len.view(1, 1, 1, -1) <= slots.view(1, 1, L, 1)) & \
                (fb.ar_len.view(1, 1, 1, -1) >= pad)
        self.v_ids.copy_(torch.tensor([chunk], device=DEV))
        self.v_mask.copy_(torch.where(
            valid, torch.zeros((), dtype=torch.bfloat16, device=DEV),
            torch.full((), neg, dtype=torch.bfloat16, device=DEV)))
        self.v_slots.copy_(slots)
        self.v_pos.copy_(torch.arange(p0, p0 + L, device=DEV).unsqueeze(0))
        self.v_seq.copy_(torch.tensor(fb.ctx[0].tolist() + chunk, device=DEV))
        self.v_qslots.copy_(torch.arange(int(fb.g_slot[0]),
                                         int(fb.g_slot[0]) + L, device=DEV))
        self.v_qmask.fill_(0)
        self._capture_verify_graphs()

    def _advance(self, chunk, ver, fed, bonus):
        """Advance scalar state by fed chunk bytes; pending token = bonus."""
        fb = self.fb
        s, g_slot0 = ver["s"], ver["g_slot0"]
        # g_valid / pending slot
        if ver["boundary"][0] and self.pending_slot is not None:
            fb.g_valid[0, self.pending_slot] = True
            self.pending_slot = None
        kept_queries = [q for q in ver["queries"] if q[0] < fed]
        for qi, (i, st, en, pidx) in enumerate(ver["queries"]):
            slot = g_slot0 + qi
            if i < fed - 1:
                fb.g_valid[0, slot] = True  # closed by next boundary
            elif i == fed - 1:
                fb.g_valid[0, slot] = False  # temp pending
                self.pending_slot = slot
            else:
                fb.g_valid[0, slot] = False
        fb.g_valid[0, g_slot0 + len(kept_queries):g_slot0 + ver["Qpad"]] = False
        fb.g_slot.fill_(g_slot0 + len(kept_queries))
        fb.completed.fill_(ver["completed_after"][fed - 1])
        fb.open_start.fill_(ver["open_start_at"][fed - 1])
        fb.open_empty.fill_(False)
        fb.cur_g[0, 0] = ver["cur_g_at"][fed - 1]
        fb.pending_g[0, 0] = ver["cur_g_at"][fed - 1]
        seq = fb.ctx[0].tolist() + chunk[:fed]
        fb.ctx[0] = torch.tensor(seq[-8:], device=DEV)
        fb.token.fill_(bonus)
        fb.ent_prev.fill_(ver["ent"][fed - 1])
        fb.ent_cur.fill_(ver["ent"][fed - 1])
        fb.pos_slot.add_(fed)
        fb.pos_id.add_(fed)
        new_out = chunk[1:fed] + [bonus]
        oi = int(fb.out_idx[0])
        fb.out_buf[0, oi:oi + len(new_out)] = torch.tensor(new_out,
                                                           device=DEV)
        fb.out_idx.add_(len(new_out))
        return new_out

    @torch.no_grad()
    def generate(self, prompt_ids, reuse=False):
        fb = self.fb
        if reuse and hasattr(self, "_full_snap"):
            fb._restore(self._full_snap)
            self.pending_slot = None
        else:
            first = fb.prefill([prompt_ids])
            self._full_snap = fb._snapshot()
        sync(); self._t_decode0 = time.perf_counter()
        self.pending_slot = None
        produced = 1
        while produced < self.max_new:
            t0 = int(fb.token[0, 0]); s = int(fb.pos_slot[0])
            sync(); ta = time.perf_counter()
            if self.draft_mode == "patcher":
                if self.graph_draft:
                    draft = self._draft_patcher_graph(t0, s, int(fb.pad[0]))
                else:
                    draft = self._draft_patcher(t0, s, int(fb.pad[0]))
            else:
                draft = self._draft_stale()
            sync(); tb = time.perf_counter()
            chunk = [t0] + draft
            ver = self._verify_chunk_graph(chunk) if self.graph_verify \
                else self._verify_chunk(chunk)
            sync(); tc = time.perf_counter()
            pred = ver["pred"]
            a = 0
            while a < self.k and pred[a] == draft[a]:
                a += 1
            bonus = pred[a]
            fed = 1 + a
            # don't overshoot max_new: trim acceptance if needed
            if produced + a + 1 > self.max_new:
                a = self.max_new - produced - 1
                bonus = pred[a]; fed = 1 + a
            self._advance(chunk, ver, fed, bonus)
            sync(); td = time.perf_counter()
            st = self.stats
            st["rounds"] += 1; st["accepted"] += a
            st["draft_bytes"] += self.k
            st["accept_hist"][a] = st["accept_hist"].get(a, 0) + 1
            st["draft_s"] += tb - ta; st["verify_s"] += tc - tb
            st["advance_s"] += td - tc
            produced += a + 1
        sync(); self.decode_s = time.perf_counter() - self._t_decode0
        return fb.out_buf[0, :self.max_new].tolist()


def div_of(out, ref):
    return next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), None)


def run_cell(model, tok, mid_label, draft, k, graph_draft=False, prompts=4,
             compile_verify=False):
    ids_list = blt_prompts(tok, 225, 8)[:prompts]
    outs, times, agg = [], [], None
    if compile_verify:  # warmup compile on throwaway instance
        sp = SpecBLT(model, draft=draft, k=k, max_new=32,
                     graph_draft=graph_draft, compile_verify=True)
        sp.generate(ids_list[0])
    for ids in ids_list:
        sp = SpecBLT(model, draft=draft, k=k, max_new=128,
                     graph_draft=graph_draft, compile_verify=compile_verify,
                 graph_verify=graph_verify)
        out = sp.generate(ids)
        times.append(sp.decode_s)
        outs.append(out)
        if agg is None:
            agg = dict(sp.stats); agg["accept_hist"] = dict(sp.stats["accept_hist"])
        else:
            for kk in ("rounds", "accepted", "draft_bytes"):
                agg[kk] += sp.stats[kk]
            for kk in ("draft_s", "verify_s", "advance_s"):
                agg[kk] += sp.stats[kk]
            for a, c in sp.stats["accept_hist"].items():
                agg["accept_hist"][a] = agg["accept_hist"].get(a, 0) + c
    return outs, times, agg


def run_cell_opt(model, tok, draft, k, graph_draft=False,
                 compile_verify=False, reps=3, graph_verify=False):
    ids = blt_prompts(tok, 225, 8)[0]
    sp = SpecBLT(model, draft=draft, k=k, max_new=128,
                 graph_draft=graph_draft, compile_verify=compile_verify,
                 graph_verify=graph_verify)
    sp.generate(ids)  # warmup: compile + graph capture
    outs, times = [], []
    for r in range(reps):
        sp.stats = {"rounds": 0, "accepted": 0, "draft_bytes": 0,
                    "accept_hist": {}, "draft_s": 0.0, "verify_s": 0.0,
                    "advance_s": 0.0}
        out = sp.generate(ids, reuse=True)
        outs.append(out); times.append(sp.decode_s)
    return outs, times, sp.stats


def main():
    section = sys.argv[1] if len(sys.argv) > 1 else "blt1b"
    if section == "blt1b":
        tok, model = load("itazap/blt-1b-hf")
        # exact reference + split baseline timing (prompt 0..3, B1)
        refs = []
        for ids in blt_prompts(tok, 225, 8)[:4]:
            fb = FastBLT(model, mode="split", max_new=128)
            refs.append(fb.generate([ids])[0])
        save("refs_blt1b", {"row0_head": refs[0][:16]})
        for draft in ("patcher", "stale"):
            for k in (2, 4, 8, 16):
                outs, times, agg = run_cell(model, tok, "blt1b", draft, k)
                divs = [div_of(o, r) for o, r in zip(outs, refs)]
                rounds = agg["rounds"]
                save(f"spec_blt1b_{draft}_k{k}", {
                    "e2e_s_median": round(statistics.median(times), 3),
                    "decode_Bps_est": round(127 / statistics.median(times)),
                    "mean_accepted": round(agg["accepted"] / rounds, 2),
                    "mean_new_per_round": round(
                        (agg["accepted"] + rounds) / rounds, 2),
                    "accept_rate": round(agg["accepted"] /
                                         agg["draft_bytes"], 3),
                    "accept_hist": agg["accept_hist"],
                    "draft_ms_per_round": round(agg["draft_s"] / rounds * 1e3, 2),
                    "verify_ms_per_round": round(agg["verify_s"] / rounds * 1e3, 2),
                    "advance_ms_per_round": round(agg["advance_s"] / rounds * 1e3, 2),
                    "divergence": divs})
        # graph-draft stale variant at best-ish k
        for k in (4, 8):
            outs, times, agg = run_cell(model, tok, "blt1b", "stale", k,
                                        graph_draft=True)
            divs = [div_of(o, r) for o, r in zip(outs, refs)]
            rounds = agg["rounds"]
            save(f"spec_blt1b_stale_graph_k{k}", {
                "e2e_s_median": round(statistics.median(times), 3),
                "decode_Bps_est": round(127 / statistics.median(times)),
                "mean_accepted": round(agg["accepted"] / rounds, 2),
                "accept_rate": round(agg["accepted"] / agg["draft_bytes"], 3),
                "draft_ms_per_round": round(agg["draft_s"] / rounds * 1e3, 2),
                "verify_ms_per_round": round(agg["verify_s"] / rounds * 1e3, 2),
                "divergence": divs})
    elif section == "opt1b":
        tok, model = load("itazap/blt-1b-hf")
        refs = []
        for ids in blt_prompts(tok, 225, 8)[:4]:
            fb = FastBLT(model, mode="split", max_new=128)
            refs.append(fb.generate([ids])[0])
        for draft, k, gd, cv, label in (
                ("stale", 4, True, True, "stale_graph_compileverify"),
                ("stale", 8, True, True, "stale_graph_compileverify"),
                ("stale", 16, True, True, "stale_graph_compileverify"),
                ("patcher", 4, True, True, "patcher_graph_compileverify"),
                ("patcher", 8, True, True, "patcher_graph_compileverify"),
                ("patcher", 16, True, True, "patcher_graph_compileverify")):
            outs, times, agg = run_cell_opt(model, tok, draft, k,
                                            graph_draft=gd, compile_verify=cv)
            divs = [div_of(outs[0], refs[0])]
            rounds = agg["rounds"]
            save(f"spec_blt1b_{label}_k{k}", {
                "decode_s_median": round(statistics.median(times), 3),
                "decode_Bps": round(127 / statistics.median(times)),
                "mean_accepted": round(agg["accepted"] / rounds, 2),
                "mean_new_per_round": round((agg["accepted"] + rounds) / rounds, 2),
                "accept_rate": round(agg["accepted"] / agg["draft_bytes"], 3),
                "draft_ms_per_round": round(agg["draft_s"] / rounds * 1e3, 2),
                "verify_ms_per_round": round(agg["verify_s"] / rounds * 1e3, 2),
                "advance_ms_per_round": round(agg["advance_s"] / rounds * 1e3, 2),
                "divergence": divs})
    elif section == "opt2_1b":
        tok, model = load("itazap/blt-1b-hf")
        fb = FastBLT(model, mode="split", max_new=128)
        ref = fb.generate([blt_prompts(tok, 225, 8)[0]])[0]
        for draft, k in (("patcher", 4), ("patcher", 8), ("patcher", 12),
                         ("stale", 8)):
            outs, times, agg = run_cell_opt(model, tok, draft, k,
                                            graph_draft=True,
                                            graph_verify=True)
            rounds = agg["rounds"]
            save(f"spec_blt1b_{draft}_graph_graphverify_k{k}", {
                "decode_s_median": round(statistics.median(times), 3),
                "decode_Bps": round(127 / statistics.median(times)),
                "mean_accepted": round(agg["accepted"] / rounds, 2),
                "mean_new_per_round": round((agg["accepted"] + rounds) / rounds, 2),
                "accept_rate": round(agg["accepted"] / agg["draft_bytes"], 3),
                "draft_ms_per_round": round(agg["draft_s"] / rounds * 1e3, 2),
                "verify_ms_per_round": round(agg["verify_s"] / rounds * 1e3, 2),
                "advance_ms_per_round": round(agg["advance_s"] / rounds * 1e3, 2),
                "divergence": [div_of(outs[0], ref)]})
    elif section == "blt7b":
        tok, model = load("itazap/blt-7b-hf")
        fb = FastBLT(model, mode="split", max_new=128)
        ref = fb.generate([blt_prompts(tok, 225, 8)[0]])[0]
        for draft, k in (("stale", 8), ("patcher", 8), ("patcher", 4)):
            outs, times, agg = run_cell_opt(model, tok, draft, k,
                                            graph_draft=True,
                                            compile_verify=True)
            rounds = agg["rounds"]
            save(f"spec_blt7b_{draft}_graph_compileverify_k{k}", {
                "decode_s_median": round(statistics.median(times), 3),
                "decode_Bps": round(127 / statistics.median(times)),
                "mean_accepted": round(agg["accepted"] / rounds, 2),
                "mean_new_per_round": round((agg["accepted"] + rounds) / rounds, 2),
                "accept_rate": round(agg["accepted"] / agg["draft_bytes"], 3),
                "draft_ms_per_round": round(agg["draft_s"] / rounds * 1e3, 2),
                "verify_ms_per_round": round(agg["verify_s"] / rounds * 1e3, 2),
                "divergence": [div_of(outs[0], ref)]})
    elif section == "b8model":
        # Modeled B8 spec throughput: measured batched draft-step and
        # batched verify-chunk GPU times + B1 acceptance stats. NOT an
        # end-to-end ragged implementation (per-row rollback not built);
        # labeled upper-bound model.
        tok, model = load("itazap/blt-1b-hf")
        B, k, L = 8, 8, 9
        ids_list = blt_prompts(tok, 225, B)
        fb = FastBLT(model, mode="eager", max_new=192)
        fb.prefill(ids_list)
        b = model.model
        neg = torch.finfo(torch.bfloat16).min
        s = int(fb.pos_slot[0]); pad = 0
        # --- patcher draft step B8, graphed ---
        pd_tok = fb.token.clone()
        pd_pos = fb.pos_id.clone()
        pd_slot = fb.pos_slot.clone()
        draft_buf = torch.zeros(B, 64, dtype=torch.long, device=DEV)
        draft_idx = torch.zeros(1, dtype=torch.long, device=DEV)
        def pd_step():
            pp = b.patcher
            valid = (fb.ar_len.view(1, 1, 1, -1) <= pd_slot.view(1, 1, 1, 1))
            mask = torch.where(valid, torch.zeros((), dtype=torch.bfloat16,
                                                  device=DEV),
                               torch.full((), neg, dtype=torch.bfloat16,
                                          device=DEV))
            h = pp.embed_tokens(pd_tok)
            pe = pp.rotary_emb(h, pd_pos)
            for layer in pp.layers:
                h = layer(h, position_embeddings=pe, attention_mask=mask,
                          past_key_values=fb.p_cache,
                          cache_position=pd_slot)
            nxt = pp.lm_head(pp.norm(h))[:, -1].argmax(-1)
            draft_buf.index_copy_(1, draft_idx, nxt.view(B, 1))
            draft_idx.add_(1)
            pd_tok.copy_(nxt.view(B, 1)); pd_slot.add_(1); pd_pos.add_(1)
        snap = fb._snapshot()
        g = fb._capture(pd_step)
        fb._restore(snap)
        def timeit(fn, reps=20):
            fn(); sync(); t0 = time.perf_counter()
            for _ in range(reps):
                fn()
            sync(); return (time.perf_counter() - t0) / reps * 1e3
        draft_step_ms = timeit(lambda: g.replay())
        # --- verify chunk B8 (tensor work, prebuilt inputs, Qpad=L/row) ---
        chunk = torch.randint(4, 260, (B, L), device=DEV)
        slots = torch.arange(s, s + L, device=DEV)
        pos_ids = torch.arange(226, 226 + L, device=DEV).unsqueeze(0).expand(B, L).contiguous()
        valid = (fb.ar_len.view(1, 1, 1, -1) <= slots.view(1, 1, L, 1))
        mask = torch.where(valid, torch.zeros((), dtype=torch.bfloat16,
                                              device=DEV),
                           torch.full((), neg, dtype=torch.bfloat16,
                                      device=DEV)).expand(B, 1, L, fb.max_len).contiguous()
        seq = torch.cat([fb.ctx, chunk], dim=1)  # [B,8+L]
        Qpad, lmax = L, fb.cross_lmax
        idx = torch.zeros(B * Qpad, lmax, dtype=torch.long, device=DEV)
        cvalid = torch.zeros(B * Qpad, lmax, dtype=torch.bool, device=DEV)
        for r in range(B):
            for qi in range(2):  # ~2 real queries/row, rest dummy
                idx[r * Qpad + qi, :4] = torch.arange(s, s + 4, device=DEV)
                cvalid[r * Qpad + qi, :4] = True
        gvalid = fb.g_valid.clone()
        qslots = torch.arange(int(fb.g_slot[0]), int(fb.g_slot[0]) + Qpad,
                              device=DEV)
        qmask = torch.where(
            gvalid.view(B, 1, 1, -1).expand(B, 1, Qpad, -1),
            torch.zeros((), dtype=torch.bfloat16, device=DEV),
            torch.full((), neg, dtype=torch.bfloat16, device=DEV)).contiguous()
        qpos = torch.zeros(B, Qpad, dtype=torch.long, device=DEV)
        kk = fb.cfg.cross_attn_k
        dmask_bool = torch.eye(L, dtype=torch.bool, device=DEV) \
            .repeat_interleave(kk, dim=-1)
        dmask = torch.where(dmask_bool.view(1, 1, L, L * kk),
                            torch.zeros((), dtype=torch.bfloat16, device=DEV),
                            torch.full((), neg, dtype=torch.bfloat16,
                                       device=DEV)).expand(B, 1, L, L * kk).contiguous()
        def verify_b8():
            pp = b.patcher
            h = pp.embed_tokens(chunk)
            pe = pp.rotary_emb(h, pos_ids)
            for layer in pp.layers:
                h = layer(h, position_embeddings=pe, attention_mask=mask,
                          past_key_values=fb.p_cache, cache_position=slots)
            ent = _entropy(pp.lm_head(pp.norm(h)))
            e = b.local_encoder
            embeds = e.embed_tokens(chunk)
            vocab = fb.cfg.encoder_hash_byte_group_vocab
            for idx_g, gsz in enumerate(fb.cfg.encoder_hash_byte_group_size):
                widx = (torch.arange(L, device=DEV).unsqueeze(1)
                        + torch.arange(gsz, device=DEV).unsqueeze(0)
                        + (8 - gsz + 1))
                wins = seq[:, widx]
                hh = (wins * fb.prime_powers[:gsz]).sum(-1, keepdim=True) % vocab
                embeds = embeds + b.encoder_hash_tok_embedding(
                    hh + idx_g * vocab).view(B, L, -1)
            h = embeds
            pe = e.rotary_emb(h, pos_ids)
            for layer in e.layers:
                h = layer(h, position_embeddings=pe, attention_mask=mask,
                          past_key_values=fb.e_cache, cache_position=slots)
            fb.enc_buf[:, s:s + L] = h
            rows = torch.arange(B, device=DEV).repeat_interleave(Qpad)
            cross = fb._cross_from_idx(fb.enc_buf, idx, rows, cvalid)
            cross = cross.view(B, Qpad, -1)
            states = b.global_transformer(
                input_embeds=cross, attention_mask=qmask, position_ids=qpos,
                past_key_values=fb.g_cache, cache_position=qslots)
            patch_embeds = states[:, :1].expand(B, L, -1).contiguous()
            out = b.local_decoder(
                input_ids=None, inputs_embeds=h, patch_embeds=patch_embeds,
                attention_mask=mask, position_ids=pos_ids,
                past_key_values=fb.d_cache, cache_position=slots,
                encoder_attention_mask=dmask)
            return model.lm_head(out).float().argmax(-1)
        verify_ms_eager = timeit(verify_b8)
        verify_compiled = torch.compile(verify_b8)
        for _ in range(3):
            verify_compiled()
        sync()
        verify_ms = timeit(verify_compiled)
        # acceptance from B1 patcher k8 eager cell: mean_new 4.84 (4 prompts)
        # and opt prompt0 5.29; use 4.84 conservative
        mean_new = 4.84
        round_ms = k * draft_step_ms + verify_ms
        save("spec_blt1b_b8_modeled", {
            "draft_step_ms_B8": round(draft_step_ms, 2),
            "verify_chunk_ms_B8_compiled": round(verify_ms, 2),
            "verify_chunk_ms_B8_eager": round(verify_ms_eager, 2),
            "round_ms_modeled": round(round_ms, 2),
            "mean_new_per_row_assumed": mean_new,
            "agg_Bps_modeled": round(B * mean_new / round_ms * 1e3),
            "baseline_graph_B8_agg": 808,
            "note": "modeled upper bound: measured batched draft/verify "
                    "tensor times + B1 acceptance; ragged per-row rollback "
                    "host overhead not included"})
    print("DONE", section, flush=True)


if __name__ == "__main__":
    main()
