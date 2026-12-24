"""BLT serving decode: batched cached decode (BatchedBLT) + static-cache
compile/graph decode (StaticBLT, mode eager|compile|graph).

M1 design (batched cached decode, greedy, entropy patching):
- Prefill per sequence with the exact batch-1 CachedBLT prototype, then stack
  the four KV caches along the batch dim. Patcher/encoder/decoder caches have
  uniform length (same prompt byte length, lockstep byte decode). The global
  cache is zero-padded to the max completed-patch count with a per-row
  validity mask; rows append global KV at a shared slot index but with their
  own position_ids (rotary is applied at write time), and dummy/hole slots
  stay masked forever.
- Decode step is fully batched: patcher, hash embeddings, encoder, decoder
  run on [B,1] for all rows. Sequences close patches at different steps:
  when any row closes, one batched global step runs for the full batch
  (closing rows get their real cross-state, others a dummy whose KV slot is
  masked out). Weight reads dominate the global step, so full-batch dummy
  rows cost little vs subset execution and keep shapes static.
- Open-patch temp global states (decoder attending the not-yet-completed
  patch) are handled the same way: batched global step with mask, cache
  truncated back afterwards.
- One host sync per byte (argmax token + next entropy stacked, .tolist()).

Limitations: same prompt length for all rows, greedy, entropy patching,
no max_patch_length, transformers 4.57.3 internals.
"""
import time
import torch
from transformers.cache_utils import DynamicCache
from transformers.models.blt.modeling_blt import compute_hash_embeddings
from cached_decode import CachedBLT, causal_mask


class _RecordingCachedBLT(CachedBLT):
    def _patcher_step(self, ids, cache, pos0):
        ent = super()._patcher_step(ids, cache, pos0)
        self.last_entropies = ent
        return ent


def _stack_caches(caches, pad_len=None):
    new = DynamicCache()
    for li in range(len(caches[0].layers)):
        ks, vs = [], []
        for c in caches:
            k, v = c.layers[li].keys, c.layers[li].values
            if pad_len is not None and k.shape[2] < pad_len:
                pad = pad_len - k.shape[2]
                k = torch.cat([k, k.new_zeros(k.shape[0], k.shape[1], pad, k.shape[3])], dim=2)
                v = torch.cat([v, v.new_zeros(v.shape[0], v.shape[1], pad, v.shape[3])], dim=2)
            ks.append(k); vs.append(v)
        new.update(torch.cat(ks, 0), torch.cat(vs, 0), li)
    return new


class BatchedBLT:
    def __init__(self, model):
        self.m = model
        self.b = model.model
        self.cfg = self.b.config
        assert self.cfg.max_patch_length is None
        self.dev = next(model.parameters()).device
        self.thr = self.cfg.patching_threshold

    # ---------- prefill (per-row exact prototype, then stack) ----------
    @torch.no_grad()
    def prefill(self, prompts_ids):
        """prompts_ids: list of [1,T] tensors, same T. Returns first tokens list."""
        self.B = len(prompts_ids)
        self.T = prompts_ids[0].shape[1]
        assert all(p.shape[1] == self.T for p in prompts_ids)
        rows, first = [], []
        for ids in prompts_ids:
            c = _RecordingCachedBLT(self.m)
            c._ctx_ids = ids[0, -7:].tolist()
            first.append(c.generate(ids, 1)[0])
            c.next_entropy = float(c.last_entropies[0, -1])
            rows.append(c)
        self.p_cache = _stack_caches([c.p_cache for c in rows])
        self.e_cache = _stack_caches([c.e_cache for c in rows])
        self.d_cache = _stack_caches([c.d_cache for c in rows])
        self.completed = [len(c.global_states) for c in rows]
        pmax = max(self.completed)
        self.g_cache = _stack_caches([c.g_cache for c in rows], pad_len=pmax)
        self.g_valid = torch.zeros(self.B, pmax, dtype=torch.bool, device=self.dev)
        for i, n in enumerate(self.completed):
            self.g_valid[i, :n] = True
        dg = rows[0].global_states[0].shape[-1]
        self.G = torch.zeros(self.B, pmax + 4096, dg, device=self.dev,
                             dtype=rows[0].global_states[0].dtype)
        for i, c in enumerate(rows):
            for j, s in enumerate(c.global_states):
                self.G[i, j] = s[0, 0]
        self.lengths = [list(c.lengths) for c in rows]
        self.open_empty = [c.open_empty for c in rows]
        self.next_new = [c.next_is_new_patch for c in rows]
        d_enc = rows[0].enc_hidden[0].shape[-1]
        self.enc_buf = torch.zeros(self.B, self.T + 4096, d_enc, device=self.dev,
                                   dtype=rows[0].enc_hidden[0].dtype)
        for i, c in enumerate(rows):
            self.enc_buf[i, :self.T] = torch.cat(c.enc_hidden, dim=1)[0]
        self.ctx_t = torch.tensor([list(c._ctx_ids) for c in rows], device=self.dev)
        self.next_entropy = [c.next_entropy for c in rows]
        self.pos = self.T
        self.stats = {"global_close_steps": 0, "global_temp_steps": 0, "closes": 0}
        return first

    # ---------- helpers ----------
    def _full_lengths(self, i):
        return self.lengths[i] + ([0] if self.next_new[i] else [])

    def _decoder_patch_id(self, i, pos):
        full = self._full_lengths(i)
        acc = 0
        for j, L in enumerate(full[1:]):
            acc += L
            if pos < acc:
                return j
        return len(full) - 2

    def _open_start(self, i):
        return sum(self.lengths[i][:-1])

    def _cross_states(self, spans):
        """spans: list of (row, start, end) into enc_buf, or None (zero patch).
        Returns [len(spans),1,k*d] encoder cross-states."""
        e = self.b.local_encoder
        k = self.cfg.cross_attn_k
        n = len(spans)
        Lmax = max(1, max((en - st if sp is not None else 1)
                          for sp in spans for (r, st, en) in [sp or (0, 0, 1)]))
        d = e.config.hidden_size
        dtype = self.enc_buf.dtype
        idx = torch.zeros(n, Lmax, dtype=torch.long, device=self.dev)
        rows_idx = torch.zeros(n, dtype=torch.long, device=self.dev)
        valid = torch.zeros(n, Lmax, dtype=torch.bool, device=self.dev)
        for i, sp in enumerate(spans):
            if sp is not None:
                r, st, en = sp
                rows_idx[i] = r
                idx[i, :en - st] = torch.arange(st, en, device=self.dev)
                valid[i, :en - st] = True
        padded = self.enc_buf[rows_idx.unsqueeze(1), idx]  # [n,Lmax,d]
        padded = padded.masked_fill(~valid.unsqueeze(-1), 0)
        reduced = padded.masked_fill(~valid.unsqueeze(-1),
                                     torch.finfo(dtype).min).amax(dim=1, keepdim=True)
        reduced = torch.where(valid.any(dim=1, keepdim=True).unsqueeze(-1),
                              reduced, torch.zeros_like(reduced))
        pe = e.patch_embedding_projection(reduced).reshape(n, k, d)
        mask = torch.where(valid.view(n, 1, 1, Lmax),
                           torch.zeros((), dtype=dtype, device=self.dev),
                           torch.full((), torch.finfo(dtype).min, dtype=dtype, device=self.dev))
        mask = mask.expand(n, 1, k, Lmax).contiguous()
        out, _ = e.cross_attn_layers[0](hidden_states=pe, cross_attention_states=padded,
                                        attention_mask=mask)
        return (pe + out).reshape(n, 1, -1)

    def _global_batched(self, cross, positions, append_rows):
        """One batched global step. positions: per-row patch index.
        append_rows: bool list; non-append rows' KV slot is masked out.
        Returns output states [B,1,dg]. Cache always grows by one slot;
        caller truncates if this was a temp step."""
        g = self.b.global_transformer
        L = self.g_cache.layers[0].keys.shape[2]
        valid = torch.cat([self.g_valid,
                           torch.ones(self.B, 1, dtype=torch.bool, device=self.dev)], dim=1)
        dtype = cross.dtype
        mask = torch.where(valid.view(self.B, 1, 1, L + 1),
                           torch.zeros((), dtype=dtype, device=self.dev),
                           torch.full((), torch.finfo(dtype).min, dtype=dtype, device=self.dev))
        pos = torch.tensor([positions], device=self.dev).t()  # [B,1]
        out = g(input_embeds=cross, attention_mask=mask, position_ids=pos,
                past_key_values=self.g_cache,
                cache_position=torch.tensor([L], device=self.dev))
        self.g_valid = torch.cat(
            [self.g_valid,
             torch.tensor(append_rows, dtype=torch.bool, device=self.dev).view(self.B, 1)], dim=1)
        return out

    def _truncate_global(self, L):
        for layer in self.g_cache.layers:
            layer.keys = layer.keys[:, :, :L]
            layer.values = layer.values[:, :, :L]
        self.g_valid = self.g_valid[:, :L]

    # ---------- batched module steps ----------
    def _patcher_step(self, ids1, pos):
        p = self.b.patcher
        h = p.embed_tokens(ids1)
        pos_t = torch.tensor([[pos]], device=self.dev)
        pe = p.rotary_emb(h, pos_t)
        for layer in p.layers:
            h = layer(h, position_embeddings=pe, attention_mask=None,
                      past_key_values=self.p_cache, cache_position=pos_t[0])
        logits = p.lm_head(p.norm(h))
        logp = torch.log_softmax(logits, -1)
        return -(logp.exp() * logp).sum(-1)  # bf16, matches Categorical to ~0.01

    def _encoder_step(self, embeds, pos):
        e = self.b.local_encoder
        h = embeds
        pos_t = torch.tensor([[pos]], device=self.dev)
        pe = e.rotary_emb(h, pos_t)
        for layer in e.layers:
            h = layer(h, position_embeddings=pe, attention_mask=None,
                      past_key_values=self.e_cache, cache_position=pos_t[0])
        return h

    def _decoder_step(self, enc_h, g_state, pos):
        d = self.b.local_decoder
        out = d(input_ids=None, inputs_embeds=enc_h, patch_embeds=g_state,
                attention_mask=None,
                position_ids=torch.full((self.B, 1), pos, device=self.dev),
                past_key_values=self.d_cache,
                cache_position=torch.tensor([pos], device=self.dev),
                encoder_attention_mask=None)
        return self.m.lm_head(out).float()

    # ---------- decode ----------
    @torch.no_grad()
    def generate(self, prompts_ids, max_new):
        first = self.prefill(prompts_ids)
        out = [[t] for t in first]
        tokens = first
        for step in range(max_new - 1):
            tokens = self._step(tokens)
            for i, t in enumerate(tokens):
                out[i].append(t)
        return out

    @torch.no_grad()
    def _step(self, tokens):
        pos = self.pos
        # 1. boundary decision per row (replicates CachedBLT._step)
        closing = [False] * self.B
        close_span = [None] * self.B
        for i in range(self.B):
            if self.next_entropy[i] > self.thr and pos > 1:
                if self.open_empty[i]:
                    self.lengths[i].append(1)
                    self.open_empty[i] = False
                else:
                    closing[i] = True
                    close_span[i] = (i, sum(self.lengths[i][:-1]), pos)
                    self.lengths[i].append(1)
            else:
                self.lengths[i][-1] += 1
        # 2. patcher, hash embeds, encoder (independent of global)
        ids1 = torch.tensor([[t] for t in tokens], device=self.dev)
        ent = self._patcher_step(ids1, pos)
        self.next_entropy = ent[:, -1].tolist()
        self.next_new = [e > self.thr for e in self.next_entropy]
        self.ctx_t = torch.cat([self.ctx_t[:, 1:], ids1], dim=1)
        embeds = compute_hash_embeddings(
            self.ctx_t, self.b.local_encoder, self.b.encoder_hash_tok_embedding,
            self.cfg.encoder_hash_byte_group_nb_functions,
            self.cfg.encoder_hash_byte_group_size,
            self.cfg.encoder_hash_byte_group_vocab)[:, -1:]
        enc_h = self._encoder_step(embeds, pos)
        self.enc_buf[:, pos:pos + 1] = enc_h
        # 3. decoder patch state: combined global step if any close/temp.
        # Query 0 = closing patch (appended), query 1 = temp open patch
        # (attends completed + query0, truncated after). One weight read.
        dec_patch = [self._decoder_patch_id(i, pos) for i in range(self.B)]
        completed_after = [self.completed[i] + (1 if closing[i] else 0)
                           for i in range(self.B)]
        need_temp = [dec_patch[i] >= completed_after[i] for i in range(self.B)]
        g_state = self.G[torch.arange(self.B, device=self.dev),
                         torch.tensor([min(dec_patch[i], max(completed_after[i] - 1, 0))
                                       for i in range(self.B)], device=self.dev)].unsqueeze(1)
        if any(closing) or any(need_temp):
            self.stats["global_close_steps"] += 1
            self.stats["closes"] += sum(closing)
            self.stats["global_temp_steps"] += int(any(need_temp))
            spans = []
            for i in range(self.B):
                spans.append(close_span[i] if closing[i] else (i, pos, pos + 1))
            for i in range(self.B):
                if need_temp[i] and dec_patch[i] >= len(self.lengths[i]):
                    spans.append(None)
                elif need_temp[i]:
                    spans.append((i, self._open_start(i), pos + 1))
                else:
                    spans.append((i, pos, pos + 1))
            cross = self._cross_states(spans)  # [2B,1,kd]
            cross = torch.cat([cross[:self.B], cross[self.B:]], dim=1)  # [B,2,kd]
            g = self.b.global_transformer
            L = self.g_cache.layers[0].keys.shape[2]
            valid = torch.cat([self.g_valid,
                               torch.zeros(self.B, 2, dtype=torch.bool, device=self.dev)], dim=1)
            valid[:, L] = torch.tensor(closing, dtype=torch.bool, device=self.dev)
            # query0 mask: valid cache + self if closing; query1: + slot L if
            # closing + self if temp
            qmask = valid.unsqueeze(1).expand(self.B, 2, L + 2).clone()
            qmask[:, 0, L] = torch.tensor(closing, dtype=torch.bool, device=self.dev)
            qmask[:, 0, L + 1] = False
            qmask[:, 1, L + 1] = torch.tensor(need_temp, dtype=torch.bool, device=self.dev)
            dtype = cross.dtype
            mask = torch.where(qmask.view(self.B, 1, 2, L + 2),
                               torch.zeros((), dtype=dtype, device=self.dev),
                               torch.full((), torch.finfo(dtype).min, dtype=dtype, device=self.dev))
            positions = torch.tensor(
                [[self.completed[i] if closing[i] else 0,
                  dec_patch[i] if need_temp[i] else 0] for i in range(self.B)],
                device=self.dev)
            states = g(input_embeds=cross, attention_mask=mask, position_ids=positions,
                       past_key_values=self.g_cache,
                       cache_position=torch.tensor([L, L + 1], device=self.dev))
            # keep slot L (closing appends), truncate temp slot L+1
            self.g_valid = torch.cat(
                [self.g_valid,
                 torch.tensor(closing, dtype=torch.bool, device=self.dev).view(self.B, 1)], dim=1)
            self._truncate_global(L + 1)
            for i in range(self.B):
                if closing[i]:
                    self.G[i, self.completed[i]] = states[i, 0]
                    self.completed[i] += 1
                if need_temp[i]:
                    g_state[i] = states[i, 1]
                elif closing[i] and dec_patch[i] == self.completed[i] - 1:
                    g_state[i] = states[i, 0]
        logits = self._decoder_step(enc_h, g_state, pos)
        nxt = logits[:, -1].argmax(dim=-1).tolist()
        self.pos += 1
        return [int(t) for t in nxt]


# ===================== static-cache + compile/graph =====================
from transformers.cache_utils import StaticCache


class StaticBLT(BatchedBLT):
    """BatchedBLT with preallocated static KV caches and fixed-shape steps,
    enabling torch.compile and/or CUDA-graph capture of step pieces.
    mode: 'eager' | 'compile' | 'graph'"""

    def __init__(self, model, mode="eager", max_new=256, cross_lmax=128):
        super().__init__(model)
        self.mode = mode
        self.max_new = max_new
        self.cross_lmax = cross_lmax

    def _to_static(self, dyn_cache, config, max_len):
        sc = StaticCache(config=config, max_cache_len=max_len,
                         max_batch_size=self.B, device=self.dev, dtype=torch.bfloat16)
        for li, layer in enumerate(dyn_cache.layers):
            L = layer.keys.shape[2]
            shape = (self.B, layer.keys.shape[1], max_len, layer.keys.shape[3])
            sc.layers[li].keys = torch.zeros(shape, device=self.dev, dtype=torch.bfloat16)
            sc.layers[li].values = torch.zeros(shape, device=self.dev, dtype=torch.bfloat16)
            sc.layers[li].keys[:, :, :L] = layer.keys
            sc.layers[li].values[:, :, :L] = layer.values
            sc.layers[li].is_initialized = True
        return sc

    @torch.no_grad()
    def prefill(self, prompts_ids):
        first = super().prefill(prompts_ids)
        self.max_len = self.T + self.max_new + 8
        self.p_cache = self._to_static(self.p_cache, self.cfg.patcher_config, self.max_len)
        self.e_cache = self._to_static(self.e_cache, self.cfg.encoder_config, self.max_len)
        self.d_cache = self._to_static(self.d_cache, self.cfg.decoder_config, self.max_len)
        self.max_patches = self.g_cache.layers[0].keys.shape[2] + self.max_new + 8
        g_dyn = self.g_cache
        self.g_cache = self._to_static(g_dyn, self.cfg.global_config, self.max_patches)
        self.g_slot = g_dyn.layers[0].keys.shape[2]
        self.g_valid_list = [[bool(x) for x in row] + [False] * (self.max_patches - len(row))
                             for row in self.g_valid.tolist()]
        # additive mask table for byte modules: mask_table[pos] = arange<=pos
        ar = torch.arange(self.max_len, device=self.dev)
        self.mask_table = torch.where(
            ar.view(1, -1) <= ar.view(-1, 1),
            torch.zeros((), dtype=torch.bfloat16, device=self.dev),
            torch.full((), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16,
                       device=self.dev)).view(self.max_len, 1, 1, self.max_len)
        self.ctx_t = torch.cat([torch.zeros(self.B, 1, dtype=torch.long, device=self.dev),
                                self.ctx_t], dim=1)  # [B,8], roll in step
        prime = 1000000007
        powers = []
        v = 1
        for _ in range(8):
            powers.append(v if v < 2**63 else v - 2**64)
            v = (v * prime) % 2**64
        self.prime_powers = torch.tensor(powers, dtype=torch.int64, device=self.dev)
        if self.mode == "compile":
            self._compile_pieces()
        elif self.mode == "graph":
            self._capture_graphs()
        return first

    # ---- fixed-shape pieces (shared by eager/compile/graph) ----
    def _piece_patcher(self, ids1, pos_t, mask):
        p = self.b.patcher
        h = p.embed_tokens(ids1)
        pe = p.rotary_emb(h, pos_t)
        for layer in p.layers:
            h = layer(h, position_embeddings=pe, attention_mask=mask,
                      past_key_values=self.p_cache, cache_position=pos_t[0])
        logits = p.lm_head(p.norm(h))
        logp = torch.log_softmax(logits, -1)
        return -(logp.exp() * logp).sum(-1)

    def _piece_encoder(self, ctx_t, pos_t, mask):
        # graph-safe equivalent of compute_hash_embeddings(ctx_t)[:, -1:]
        # (HF version allocates tensors, which breaks CUDA-graph capture)
        e0 = self.b.local_encoder
        embeds = e0.embed_tokens(ctx_t[:, -1:])
        vocab = self.cfg.encoder_hash_byte_group_vocab
        for idx, gsz in enumerate(self.cfg.encoder_hash_byte_group_size):
            window = ctx_t[:, 8 - gsz:]
            h = (window * self.prime_powers[:gsz]).sum(dim=-1, keepdim=True) % vocab
            embeds = embeds + self.b.encoder_hash_tok_embedding(h + idx * vocab)
        e = self.b.local_encoder
        h = embeds
        pe = e.rotary_emb(h, pos_t)
        for layer in e.layers:
            h = layer(h, position_embeddings=pe, attention_mask=mask,
                      past_key_values=self.e_cache, cache_position=pos_t[0])
        return h

    def _piece_cross_global(self, idx, rows_idx, valid, qmask, positions, slot_t):
        # cross-states for 2B spans -> [B,2,kd]
        e = self.b.local_encoder
        k = self.cfg.cross_attn_k
        n = idx.shape[0]
        d = e.config.hidden_size
        dtype = self.enc_buf.dtype
        padded = self.enc_buf[rows_idx.unsqueeze(1), idx]
        padded = padded.masked_fill(~valid.unsqueeze(-1), 0)
        reduced = padded.masked_fill(~valid.unsqueeze(-1),
                                     torch.finfo(dtype).min).amax(dim=1, keepdim=True)
        reduced = torch.where(valid.any(dim=1, keepdim=True).unsqueeze(-1),
                              reduced, torch.zeros_like(reduced))
        pe = e.patch_embedding_projection(reduced).reshape(n, k, d)
        cmask = torch.where(valid.view(n, 1, 1, -1),
                            torch.zeros((), dtype=dtype, device=self.dev),
                            torch.full((), torch.finfo(dtype).min, dtype=dtype, device=self.dev))
        cmask = cmask.expand(n, 1, k, idx.shape[1]).contiguous()
        out, _ = e.cross_attn_layers[0](hidden_states=pe, cross_attention_states=padded,
                                        attention_mask=cmask)
        cross = (pe + out).reshape(n, 1, -1)
        cross = torch.cat([cross[:self.B], cross[self.B:]], dim=1)
        g = self.b.global_transformer
        return g(input_embeds=cross, attention_mask=qmask, position_ids=positions,
                 past_key_values=self.g_cache, cache_position=slot_t)

    def _piece_decoder(self, enc_h, g_state, pos_t, mask):
        d = self.b.local_decoder
        out = d(input_ids=None, inputs_embeds=enc_h, patch_embeds=g_state,
                attention_mask=mask, position_ids=pos_t.expand(self.B, 1),
                past_key_values=self.d_cache, cache_position=pos_t[0],
                encoder_attention_mask=None)
        return self.m.lm_head(out).float()

    def _compile_pieces(self):
        self._piece_patcher = torch.compile(self._piece_patcher)
        self._piece_encoder = torch.compile(self._piece_encoder)
        self._piece_cross_global = torch.compile(self._piece_cross_global)
        self._piece_decoder = torch.compile(self._piece_decoder)

    # ---- graph capture ----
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
            out = fn()
        return g, out

    def _capture_graphs(self):
        B, dev = self.B, self.dev
        self.buf_ids = torch.zeros(B, 1, dtype=torch.long, device=dev)
        self.buf_pos = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.buf_mask = torch.zeros(1, 1, 1, self.max_len, dtype=torch.bfloat16, device=dev)
        self.buf_ctx = self.ctx_t.clone()
        self.buf_idx = torch.zeros(2 * B, self.cross_lmax, dtype=torch.long, device=dev)
        self.buf_rows = torch.zeros(2 * B, dtype=torch.long, device=dev)
        self.buf_valid = torch.zeros(2 * B, self.cross_lmax, dtype=torch.bool, device=dev)
        self.buf_qmask = torch.zeros(B, 1, 2, self.max_patches, dtype=torch.bfloat16, device=dev)
        self.buf_positions = torch.zeros(B, 2, dtype=torch.long, device=dev)
        self.buf_slot = torch.zeros(2, dtype=torch.long, device=dev)
        self.buf_enc = torch.zeros(B, 1, self.enc_buf.shape[-1], dtype=torch.bfloat16, device=dev)
        dg = self.G.shape[-1]
        self.buf_gstate = torch.zeros(B, 1, dg, dtype=torch.bfloat16, device=dev)
        # warmup/capture writes into static caches at pos0/slot0 slots; those
        # slots are overwritten by real steps and masked until then. Use a
        # scratch position = max_len-1 / slot = max_patches-2 to avoid
        # corrupting real cache contents.
        self.buf_pos.fill_(self.max_len - 1)
        self.buf_slot.copy_(torch.tensor([self.max_patches - 2, self.max_patches - 1], device=dev))
        self.graph_patcher, self.out_ent = self._capture(
            lambda: self._piece_patcher(self.buf_ids, self.buf_pos, self.buf_mask))
        self.graph_encoder, self.out_enc = self._capture(
            lambda: self._piece_encoder(self.buf_ctx, self.buf_pos, self.buf_mask))
        self.graph_global, self.out_states = self._capture(
            lambda: self._piece_cross_global(self.buf_idx, self.buf_rows, self.buf_valid,
                                             self.buf_qmask, self.buf_positions, self.buf_slot))
        self.graph_decoder, self.out_logits = self._capture(
            lambda: self._piece_decoder(self.buf_enc, self.buf_gstate, self.buf_pos, self.buf_mask))

    # ---- step ----
    @torch.no_grad()
    def _step(self, tokens):
        pos = self.pos
        closing = [False] * self.B
        close_span = [None] * self.B
        for i in range(self.B):
            if self.next_entropy[i] > self.thr and pos > 1:
                if self.open_empty[i]:
                    self.lengths[i].append(1); self.open_empty[i] = False
                else:
                    closing[i] = True
                    close_span[i] = (i, sum(self.lengths[i][:-1]), pos)
                    self.lengths[i].append(1)
            else:
                self.lengths[i][-1] += 1
        graph = self.mode == "graph"
        if graph:
            self.buf_ids.copy_(torch.tensor([[t] for t in tokens], device=self.dev))
            self.buf_pos.fill_(pos)
            self.buf_mask.copy_(self.mask_table[pos])
            self.graph_patcher.replay()
            ent = self.out_ent
        else:
            ids1 = torch.tensor([[t] for t in tokens], device=self.dev)
            pos_t = torch.tensor([[pos]], device=self.dev)
            ent = self._piece_patcher(ids1, pos_t, self.mask_table[pos])
        self.next_entropy = ent[:, -1].tolist()
        self.next_new = [e > self.thr for e in self.next_entropy]
        if graph:
            self.buf_ctx.copy_(torch.cat([self.buf_ctx[:, 1:],
                                          self.buf_ids], dim=1))
            self.graph_encoder.replay()
            enc_h = self.out_enc
        else:
            self.ctx_t = torch.cat([self.ctx_t[:, 1:], ids1], dim=1)
            enc_h = self._piece_encoder(self.ctx_t, pos_t, self.mask_table[pos])
        self.enc_buf[:, pos:pos + 1] = enc_h
        dec_patch = [self._decoder_patch_id(i, pos) for i in range(self.B)]
        completed_after = [self.completed[i] + (1 if closing[i] else 0) for i in range(self.B)]
        need_temp = [dec_patch[i] >= completed_after[i] for i in range(self.B)]
        g_state = self.G[torch.arange(self.B, device=self.dev),
                         torch.tensor([min(dec_patch[i], max(completed_after[i] - 1, 0))
                                       for i in range(self.B)], device=self.dev)].unsqueeze(1)
        if any(closing) or any(need_temp):
            self.stats["global_close_steps"] += 1
            self.stats["closes"] += sum(closing)
            self.stats["global_temp_steps"] += int(any(need_temp))
            spans = [close_span[i] if closing[i] else (i, pos, pos + 1) for i in range(self.B)]
            for i in range(self.B):
                if need_temp[i] and dec_patch[i] >= len(self.lengths[i]):
                    spans.append(None)
                elif need_temp[i]:
                    spans.append((i, self._open_start(i), pos + 1))
                else:
                    spans.append((i, pos, pos + 1))
            Lmax = self.cross_lmax
            idx = torch.zeros(2 * self.B, Lmax, dtype=torch.long)
            rows_idx = torch.zeros(2 * self.B, dtype=torch.long)
            valid = torch.zeros(2 * self.B, Lmax, dtype=torch.bool)
            for j, sp in enumerate(spans):
                if sp is not None:
                    r, st, en = sp
                    en = min(en, st + Lmax)
                    rows_idx[j] = r
                    idx[j, :en - st] = torch.arange(st, en)
                    valid[j, :en - st] = True
            slot = self.g_slot
            for i in range(self.B):
                self.g_valid_list[i][slot] = closing[i]
                self.g_valid_list[i][slot + 1] = False
            qmask_bool = torch.tensor(self.g_valid_list, dtype=torch.bool)
            qmask = torch.zeros(self.B, 2, self.max_patches, dtype=torch.bool)
            qmask[:, 0] = qmask_bool
            qmask[:, 1] = qmask_bool
            qmask[:, 1, slot + 1] = torch.tensor(need_temp)
            qmask_add = torch.where(
                qmask.view(self.B, 1, 2, self.max_patches),
                torch.zeros((), dtype=torch.bfloat16),
                torch.full((), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16))
            positions = torch.tensor(
                [[self.completed[i] if closing[i] else 0,
                  dec_patch[i] if need_temp[i] else 0] for i in range(self.B)])
            if graph:
                self.buf_idx.copy_(idx.to(self.dev))
                self.buf_rows.copy_(rows_idx.to(self.dev))
                self.buf_valid.copy_(valid.to(self.dev))
                self.buf_qmask.copy_(qmask_add.to(self.dev))
                self.buf_positions.copy_(positions.to(self.dev))
                self.buf_slot.copy_(torch.tensor([slot, slot + 1], device=self.dev))
                self.graph_global.replay()
                states = self.out_states
            else:
                states = self._piece_cross_global(
                    idx.to(self.dev), rows_idx.to(self.dev), valid.to(self.dev),
                    qmask_add.to(self.dev), positions.to(self.dev),
                    torch.tensor([slot, slot + 1], device=self.dev))
            self.g_slot = slot + 1
            for i in range(self.B):
                if closing[i]:
                    self.G[i, self.completed[i]] = states[i, 0]
                    self.completed[i] += 1
                if need_temp[i]:
                    g_state[i] = states[i, 1]
                elif closing[i] and dec_patch[i] == self.completed[i] - 1:
                    g_state[i] = states[i, 0]
        if graph:
            self.buf_enc.copy_(enc_h)
            self.buf_gstate.copy_(g_state)
            self.graph_decoder.replay()
            logits = self.out_logits
        else:
            logits = self._piece_decoder(enc_h, g_state, pos_t, self.mask_table[pos])
        nxt = logits[:, -1].argmax(dim=-1).tolist()
        self.pos += 1
        return [int(t) for t in nxt]
