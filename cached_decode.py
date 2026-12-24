"""Cached/incremental BLT decode prototype (transformers 4.57.3, batch=1, greedy).

Scheme (exact in exact arithmetic; bf16 rounding may differ slightly):
- Patcher, local encoder, local decoder: per-module DynamicCache KV, one byte/step.
  (HF BltModel only passes past_key_values to the decoder, and BltPatcher.forward
  never passes its cache to its layers, so we drive submodules directly.)
- Global transformer: KV cache over *completed* patches only. When a patch closes
  (next byte's patcher entropy > threshold), compute its encoder cross-state from
  cached encoder hidden states of its bytes and append one global step.
- Open patch: the decoder cross-attends patch index derived from shifted patch
  lengths; only near a patch's end does a byte attend its own (open) patch. In
  that case we recompute the open patch's encoder cross-state + one global step
  against the completed-patch KV cache, then truncate the cache back.
- Cross-attention is restricted to a single patch by mask in the full model, so
  passing only that patch's states (mask=None) is equivalent.

Limitations: batch=1, greedy only, entropy patching only, no max_patch_length
splitting (asserted), relies on transformers 4.57.3 BLT internals.
"""
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.blt.modeling_blt import compute_hash_embeddings, process_patch_lengths


def causal_mask(T, dtype, device):
    m = torch.full((1, 1, T, T), torch.finfo(dtype).min, dtype=dtype, device=device)
    return torch.triu(m, diagonal=1)


class CachedBLT:
    def __init__(self, model):
        self.m = model
        self.b = model.model
        self.cfg = self.b.config
        assert self.cfg.max_patch_length is None
        self.dev = next(model.parameters()).device

    # --- module helpers -------------------------------------------------
    def _patcher_step(self, ids, cache, pos0):
        p = self.b.patcher
        h = p.embed_tokens(ids)
        pos = torch.arange(pos0, pos0 + ids.shape[1], device=self.dev).unsqueeze(0)
        pe = p.rotary_emb(h, pos)
        mask = causal_mask(ids.shape[1], h.dtype, self.dev) if ids.shape[1] > 1 else None
        for layer in p.layers:
            h = layer(h, position_embeddings=pe, attention_mask=mask,
                      past_key_values=cache, cache_position=pos[0])
        logits = p.lm_head(p.norm(h))
        return torch.distributions.Categorical(logits=logits).entropy()

    def _encoder_step(self, embeds, cache, pos0):
        e = self.b.local_encoder
        h = embeds
        pos = torch.arange(pos0, pos0 + h.shape[1], device=self.dev).unsqueeze(0)
        pe = e.rotary_emb(h, pos)
        mask = causal_mask(h.shape[1], h.dtype, self.dev) if h.shape[1] > 1 else None
        for layer in e.layers:
            h = layer(h, position_embeddings=pe, attention_mask=mask,
                      past_key_values=cache, cache_position=pos[0])
        return h

    def _patch_cross_state(self, enc_hidden_patch):
        """enc_hidden_patch: [1, patch_len, d] -> encoder_cross_states [1, k*d]"""
        e = self.b.local_encoder
        reduced = enc_hidden_patch.amax(dim=1, keepdim=True)  # patch_reduce amax
        pe = e.patch_embedding_projection(reduced)
        k = self.cfg.cross_attn_k
        pe = pe.reshape(1, k, e.config.hidden_size)
        out, _ = e.cross_attn_layers[0](hidden_states=pe,
                                        cross_attention_states=enc_hidden_patch,
                                        attention_mask=None)
        pe = pe + out
        return pe.reshape(1, 1, -1)

    def _global_step(self, cross_state, cache, patch_idx, append=True):
        g = self.b.global_transformer
        pos = torch.tensor([[patch_idx]], device=self.dev)
        lens = [l.keys.shape[2] if getattr(l, "keys", None) is not None else 0
                for l in cache.layers]
        out = g(input_embeds=cross_state, attention_mask=None, position_ids=pos,
                past_key_values=cache, cache_position=pos[0])
        if not append:  # truncate temporary open-patch entry
            for layer, ln in zip(cache.layers, lens):
                if getattr(layer, "keys", None) is not None:
                    layer.keys = layer.keys[:, :, :ln]
                    layer.values = layer.values[:, :, :ln]
        return out

    def _decoder_step(self, enc_hidden_1, global_state_1, cache, pos):
        d = self.b.local_decoder
        out = d(input_ids=None, inputs_embeds=enc_hidden_1, patch_embeds=global_state_1,
                attention_mask=None, position_ids=torch.tensor([[pos]], device=self.dev),
                past_key_values=cache, cache_position=torch.tensor([pos], device=self.dev),
                encoder_attention_mask=None)
        return self.m.lm_head(out).float()

    # --- prefill + decode ----------------------------------------------
    @torch.no_grad()
    def generate(self, input_ids, max_new):
        ids = input_ids.clone()
        T = ids.shape[1]
        self.p_cache, self.e_cache = DynamicCache(), DynamicCache()
        self.g_cache, self.d_cache = DynamicCache(), DynamicCache()

        entropies = self._patcher_step(ids, self.p_cache, 0)
        patch_lengths = self.b.patcher.patch_lengths_from_entropies(
            entropies=entropies, sequence_length=T,
            patch_size=self.cfg.patch_size, threshold=self.cfg.patching_threshold)
        patch_lengths = process_patch_lengths(patch_lengths, None)
        raw = patch_lengths[0].tolist()
        self.next_is_new_patch = bool(raw and raw[-1] == 0)
        self.open_empty = self.next_is_new_patch
        self.lengths = [L for L in raw if L > 0]
        embeds = compute_hash_embeddings(
            ids, self.b.local_encoder, self.b.encoder_hash_tok_embedding,
            self.cfg.encoder_hash_byte_group_nb_functions,
            self.cfg.encoder_hash_byte_group_size, self.cfg.encoder_hash_byte_group_vocab)
        enc_hidden = self._encoder_step(embeds, self.e_cache, 0)
        self.enc_hidden = [enc_hidden[:, i:i + 1] for i in range(T)]

        # global prefill over completed patches (all but open last patch)
        self.global_states = []
        completed = len(self.lengths) if self.next_is_new_patch else len(self.lengths) - 1
        # batched encoder cross-states for completed patches + batched global
        # prefill (populates global KV cache in one pass)
        from transformers.models.blt.modeling_blt import _prepare_patch_cross_attention_mask
        patch_ids = self.b._patch_ids_from_lengths(
            torch.tensor([self.lengths], device=self.dev), T)
        e = self.b.local_encoder
        reduced = e.patch_reduce(enc_hidden, completed, patch_ids.clamp(max=completed - 1))
        pe = e.patch_embedding_projection(reduced)
        k = self.cfg.cross_attn_k
        pe = pe.reshape(1, completed * k, e.config.hidden_size)
        mask = _prepare_patch_cross_attention_mask(
            patch_ids=patch_ids, num_patches=completed, sequence_length=T,
            patches_as_queries=True, cross_attn_k=k, dtype=enc_hidden.dtype)
        out, _ = e.cross_attn_layers[0](hidden_states=pe,
                                        cross_attention_states=enc_hidden,
                                        attention_mask=mask)
        cross = (pe + out).view(1, completed, -1)
        g = self.b.global_transformer
        pos = torch.arange(completed, device=self.dev).unsqueeze(0)
        g_out = g(input_embeds=cross, attention_mask=causal_mask(completed, cross.dtype, self.dev),
                  position_ids=pos, past_key_values=self.g_cache, cache_position=pos[0])
        self.global_states = [g_out[:, j:j + 1] for j in range(completed)]

        # decoder prefill: full decoder with per-byte attended patch states.
        # Build patch_embeds for all patches (completed + open temp) and mask.
        logits = self._decoder_prefill(ids, enc_hidden)
        next_entropy = entropies[0, -1].item()
        out_ids = []
        for _ in range(max_new):
            nxt = int(logits[0, -1].argmax())
            out_ids.append(nxt)
            if len(out_ids) == max_new:
                break
            logits, next_entropy = self._step(nxt, next_entropy)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=self.dev)], dim=1)
        return out_ids

    def _full_lengths(self):
        return self.lengths + ([0] if self.next_is_new_patch else [])

    def _decoder_patch_id(self, pos):
        # patch_ids from shifted lengths patch_lengths[1:]
        full = self._full_lengths()
        acc = 0
        for j, L in enumerate(full[1:]):
            acc += L
            if pos < acc:
                return j
        return len(full) - 2  # shifted lengths: max decoder patch id

    def _open_patch_start(self):
        return sum(self.lengths[:-1])

    def _zero_patch_cross_state(self):
        # trailing zero-length patch: patch_reduce gives zeros; encoder cross-attn
        # row is fully masked in the full model (softmax over finfo.min = uniform)
        e = self.b.local_encoder
        reduced = torch.zeros(1, 1, e.config.hidden_size, device=self.dev,
                              dtype=self.enc_hidden[0].dtype)
        pe = e.patch_embedding_projection(reduced)
        k = self.cfg.cross_attn_k
        pe = pe.reshape(1, k, e.config.hidden_size)
        all_hidden = torch.cat(self.enc_hidden, dim=1)
        mask = torch.full((1, 1, k, all_hidden.shape[1]),
                          torch.finfo(all_hidden.dtype).min,
                          dtype=all_hidden.dtype, device=self.dev)
        out, _ = e.cross_attn_layers[0](hidden_states=pe,
                                        cross_attention_states=all_hidden,
                                        attention_mask=mask)
        return (pe + out).reshape(1, 1, -1)

    def _global_state_for(self, patch_idx):
        if patch_idx < len(self.global_states):
            return self.global_states[patch_idx]
        if patch_idx >= len(self.lengths):  # zero-length placeholder patch
            cs = self._zero_patch_cross_state()
            return self._global_step(cs, self.g_cache, patch_idx, append=False)
        # open patch: temporary global step, cache truncated back
        s = self._open_patch_start()
        cs = self._patch_cross_state(torch.cat(self.enc_hidden[s:], dim=1))
        return self._global_step(cs, self.g_cache, patch_idx, append=False)

    def _decoder_prefill(self, ids, enc_hidden):
        # replicate full-model decoder: patch_embeds = global states for all
        # patches; mask selects decoder_patch_id per byte.
        P = len(self._full_lengths())
        states = [self._global_state_for(j) for j in range(P)]
        patch_embeds = torch.cat(states, dim=1)
        T = ids.shape[1]
        dec_ids = torch.tensor([[self._decoder_patch_id(i) for i in range(T)]], device=self.dev)
        from transformers.models.blt.modeling_blt import _prepare_patch_cross_attention_mask
        mask = _prepare_patch_cross_attention_mask(
            patch_ids=dec_ids, num_patches=P, sequence_length=T,
            patches_as_queries=False, cross_attn_k=self.cfg.cross_attn_k,
            dtype=enc_hidden.dtype)
        out = self.b.local_decoder(
            input_ids=ids, inputs_embeds=enc_hidden, patch_embeds=patch_embeds,
            attention_mask=causal_mask(T, enc_hidden.dtype, self.dev),
            position_ids=torch.arange(T, device=self.dev).unsqueeze(0),
            past_key_values=self.d_cache,
            cache_position=torch.arange(T, device=self.dev),
            encoder_attention_mask=mask)
        return self.m.lm_head(out).float()

    def _step(self, token_id, entropy_for_this_byte):
        pos = len(self.enc_hidden)
        # patch boundary?
        if entropy_for_this_byte > self.cfg.patching_threshold and pos > 1:
            if self.open_empty:
                self.lengths.append(1)  # fills the zero-length placeholder
                self.open_empty = False
            else:
                # close open patch: append its global state permanently
                s = self._open_patch_start()
                cs = self._patch_cross_state(torch.cat(self.enc_hidden[s:], dim=1))
                j = len(self.global_states)
                self.global_states.append(self._global_step(cs, self.g_cache, j))
                self.lengths.append(1)
        else:
            self.lengths[-1] += 1
        ids1 = torch.tensor([[token_id]], device=self.dev)
        ent = self._patcher_step(ids1, self.p_cache, pos)
        self.next_is_new_patch = ent[0, -1].item() > self.cfg.patching_threshold
        # hash embeddings need up to max group-size context
        ctx = self._ctx_ids[-7:] + [token_id] if hasattr(self, "_ctx_ids") else [token_id]
        self._ctx_ids = ctx
        ctx_t = torch.tensor([ctx], device=self.dev)
        embeds = compute_hash_embeddings(
            ctx_t, self.b.local_encoder, self.b.encoder_hash_tok_embedding,
            self.cfg.encoder_hash_byte_group_nb_functions,
            self.cfg.encoder_hash_byte_group_size, self.cfg.encoder_hash_byte_group_vocab)
        enc_h = self._encoder_step(embeds[:, -1:], self.e_cache, pos)
        self.enc_hidden.append(enc_h)
        dec_patch = self._decoder_patch_id(pos)
        g_state = self._global_state_for(dec_patch)
        logits = self._decoder_step(enc_h, g_state, self.d_cache, pos)
        return logits, ent[0, -1].item()


def main():
    tok = AutoTokenizer.from_pretrained("itazap/blt-1b-hf")
    model = AutoModelForCausalLM.from_pretrained(
        "itazap/blt-1b-hf", dtype=torch.bfloat16, device_map="cuda").eval()
    prompt = ("The history of the steam engine stretches back into the first century, "
              "but practical engines only began to power factories and locomotives in the "
              "eighteenth century, transforming industry across Britain and then the world. ")
    inputs = tok(prompt, return_tensors="pt").to("cuda")
    print("config", model.config.encoder_hash_byte_group_size,
          model.config.cross_attn_k, model.config.patching_threshold, flush=True)

    with torch.no_grad():  # naive
        model.generate(**inputs, max_new_tokens=8, do_sample=False, use_cache=False,
                       pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        naive = model.generate(**inputs, max_new_tokens=128, do_sample=False,
                               use_cache=False, pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize(); naive_t = time.perf_counter() - t0
    naive_ids = naive[0, inputs["input_ids"].shape[1]:].tolist()
    print(f"naive {naive_t:.2f}s {128/naive_t:.1f} B/s ids={naive_ids}", flush=True)

    cached = CachedBLT(model)
    cached._ctx_ids = inputs["input_ids"][0, -7:].tolist()
    cached.generate(inputs["input_ids"], 8)  # warmup
    cached = CachedBLT(model)
    cached._ctx_ids = inputs["input_ids"][0, -7:].tolist()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    got = cached.generate(inputs["input_ids"], 128)
    torch.cuda.synchronize(); cached_t = time.perf_counter() - t0
    print(f"cached {cached_t:.2f}s {128/cached_t:.1f} B/s ids={got}", flush=True)
    match = got == naive_ids
    div = next((i for i, (a, b) in enumerate(zip(got, naive_ids)) if a != b), None)
    print(f"MATCH={match} first_divergence={div} speedup={naive_t/cached_t:.2f}x", flush=True)
    print("TEXT:", tok.decode(torch.tensor(got)), flush=True)
    print("TASK2_DONE", flush=True)


if __name__ == "__main__":
    main()
