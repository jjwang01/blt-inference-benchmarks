# BLT Inference Benchmarks

Measured wall-clock, quality, and serving results for the Byte Latent Transformer vs BPE (Llama) at 1B and 7B. Companion visualizer: [blt-patch-visualizer](https://github.com/jjwang01/blt-patch-visualizer).

*December 23, 2026. All experiments run on rented RunPod GPUs (mostly NVIDIA
L40S 48GB, bf16) for a total spend of ~$3.41. Code and raw data for every
number below are in this repo.*

## TL;DR

The [BLT paper](https://arxiv.org/abs/2412.09871) reports efficiency in
FLOPs and never measures wall-clock inference time (the word "latency"
does not appear; "wall-clock" appears once, in limitations). We measured it.

- **Out of the box, BLT decode is 10–20× slower than Llama per byte**,
  because Hugging Face's BLT has no working KV cache (`use_cache=True`
  crashes; generation is full recompute per byte).
- **Quality is competitive at 1B, slightly behind at 7B** — with the large
  caveat that the Llama checkpoints trained on far more data.
- **Serving work closes most of the single-stream gap**: batch-1 BLT-7B
  decode went 14.6 → 120 B/s, within **1.4×** of graphed Llama-3.1-8B.
- **Batched throughput remains ~9× behind**, and that part looks
  structural: with independent patch boundaries, some row in the batch
  closes a patch nearly every byte, so the global transformer runs every
  byte-step for the whole batch.

![Decode progression](assets/decode_progression.png)

## Methodology

**Models** (all base models, bf16):

| Pair | BLT | BPE baseline |
|---|---|---|
| 1B | `itazap/blt-1b-hf` (4.63B resident incl. hash tables) | `unsloth/Llama-3.2-1B` (1.24B) |
| 7B | `itazap/blt-7b-hf` (10.65B resident) | `NousResearch/Meta-Llama-3.1-8B` (8.03B) |

**Stack**: transformers 4.57.3 (5.27.1 crashes BLT prefill), PyTorch 2.8,
L40S unless noted. Speeds are bytes/sec so byte- and token-level models
compare directly. Decode is greedy; correctness of every optimized path
was checked for exact greedy match against the naive reference (bf16
batch-numerics divergence noted where it occurs).

**Quality suite** (`quality_suite.py`, `quality_suite_7b.py`):
bits-per-byte on held-out slices (WikiText-103 test, deterministically
noised WikiText, HumanEval code, Wikipedia ja/es/ar; 1000-byte chunks,
same bytes both models); 0-shot multiple-choice downstream (ARC-Easy/
Challenge, HellaSwag, PIQA, MMLU, first 500 items, total-logprob and
per-byte-normalized scoring); character tasks (letter counting, spelling
MC, n=200); 24 generation prompts across QA/code/summary/translation/
character/noisy/reasoning/creative, judged pairwise; entropy-threshold
(θ) sweep; batch-8 throughput.

**Serving work** (`cached_decode.py`, `graph_decode.py`,
`serving_decode.py`, `serving2_decode.py`): incremental cached decode,
static caches, `torch.compile`, CUDA graphs, batched decode/prefill —
each step validated exact before benchmarking.

## 1. Baseline wall-clock (`bench.py`, `bench_results.jsonl`)

1024-byte prompt, 128 generated units, median of 3:

| Model | Prefill B/s | Decode B/s | Peak GB |
|---|---:|---:|---:|
| BLT-7B (no cache) | 17,691 | 14.6 | 21.4 |
| Llama-3.1-8B (cache) | 30,316 | 207 | 16.2 |
| BLT-1B (no cache) | 33,698 | 30.6 | 9.3 |
| Llama-3.2-1B (cache) | 115,379 | 603 | 2.6 |

`use_cache=True` for BLT crashes immediately in `DynamicCache`
construction (`'BltConfig' object has no attribute 'num_hidden_layers'`).
HF BLT has no working cache path; the flag is broken, not ignored.

## 2. Quality (`quality_results*.json`, `quality_generations*.json`)

![BPB](assets/bpb.png)

Llama wins BPB on every slice at both scales. Smallest gap on noised text
(+0.14, BLT's claimed home turf), largest on code and Japanese.
**Confound**: Llama-3.2-1B / 3.1-8B trained on far more data than the BLT
checkpoints (~15T tokens vs ~4.5T bytes at 7B), so BPB is not
architecture-pure. This is the comparison a practitioner faces, not the
paper's FLOP-matched one.

Downstream (0-shot, total-logprob accuracy):

| Task | BLT-1B | Llama-1B | BLT-7B | Llama-8B |
|---|---:|---:|---:|---:|
| ARC-Easy | **0.682** | 0.640 | 0.766 | **0.818** |
| ARC-Challenge | **0.346** | 0.290 | 0.454 | **0.526** |
| HellaSwag | **0.446** | 0.432 | 0.494 | 0.494 |
| PIQA | 0.754 | **0.762** | 0.800 | **0.806** |
| MMLU | 0.286 | **0.424** | 0.402 | **0.604** |
| Letter counting | 0.180 | **0.415** | 0.260 | **0.415** |
| Spelling MC | **0.950** | 0.810 | **0.975** | 0.970 |

At 1B BLT wins ARC/HellaSwag/spelling despite worse BPB; at 7B Llama wins
or ties nearly everything. Letter counting favors Llama at both scales —
surprising given BLT's character-awareness claims (spelling does favor
BLT, strongly at 1B). Generation judging: Llama ahead at 1B (arithmetic,
noisy QA, translation), roughly even at 7B (BLT better code/noisy-input
normalization/reversal; Llama better arithmetic/counting/fluency).

![Theta sweep](assets/theta_sweep.png)

θ cannot trade its way to Llama's latency: BPB is flat near the default
threshold and degrades sharply by 2×, while decode gains only ~30–50%.

## 3. Serving systems: closing the gap

**Cached decode** (`cached_decode.py`): per-module KV for
patcher/encoder/decoder, global-transformer KV over completed patches
only, temporary open-patch steps truncated back. Exact greedy match vs
naive; 1.7× at short prompt, no win at long prompt (prefill dominates,
launch overhead eats FLOP savings).

**Static cache + CUDA graphs** (`graph_decode.py`): Llama-1B 477 → 865 B/s
(1.82×) with one captured decode-step graph. BLT's full byte step can't be
one graph (branches on patch closure); compiled submodules reach 72.9 B/s
exact; graphed submodules sum to a ~128 B/s bound, global transformer the
bottleneck.

**Phase 1** (`serving_decode.py`): batched cached decode (patch-close +
open-patch-temp fused into one batched global step, 2 queries/row) +
static caches with compile/graph per step piece. BLT-1B batch-1 180 B/s,
batch-8 757 agg, batch-32 2162 agg; BLT-7B batch-1 101 B/s.

**Phase 2** (`serving2_decode.py`): GPU-resident state (whole byte-step =
one CUDA graph, zero host syncs); exact temp/close merge (decoder needs
the open patch's global state only on its final byte, and that state
equals next byte's close-append state — one global query/row/step, and no
further exact deferral exists); split graphs at batch-1 (global+decoder
graph only on temp steps, ~30/127); batched prefill (5.7× at B8, 10.5×
at B32 for 225B prompts).

| Decode B/s (best path) | BLT-1B | Llama-1B | BLT-7B | Llama-8B |
|---|---:|---:|---:|---:|
| Batch-1 | 228 | 936 | 120 | 167 |
| Batch-8 agg | 808 | 7,280 | 342 | 1,795 |
| Batch-32 agg | 2,540 | 23,230 | — | — |

![Batched throughput](assets/batched_throughput.png)

Approximate stale-k global steps (run global every k-th byte) roughly
double batched throughput but collapse greedy match to 0.26–0.40 and
worsen BPB by +0.04 (k=2) to +0.32 (k=8). Not a free lunch.

## Conclusions

1. The paper's FLOP-level parity does not survive contact with current
   implementations; out of the box the wall-clock gap is 10–20×.
2. Most of the single-stream gap is engineering, and it closes: 1.4× at
   7B batch-1 after cached decode + static/graph serving.
3. The batched gap (~9×) looks structural to independent patch
   boundaries: global weight reads every byte-step. Only stale or
   speculative schemes avoid it, at measurable quality cost.
4. Quality with released checkpoints: competitive at 1B, behind at 7B,
   confounded by training data. A fair architecture verdict still needs
   the paper's FLOP-matched pretraining — plus wall-clock measurement
   the paper omits.

## Reproducing

Each script is self-contained against the checkpoints above:
`bench.py` (baseline), `cached_decode.py`, `graph_decode.py`,
`quality_suite.py` / `quality_suite_7b.py`, `serving_bench.py`,
`serving2_bench.py`. Raw outputs: `bench_results.jsonl`,
`quality_results*.json`, `quality_generations*.json`,
`serving_results.json`, `serving2_results.json`. Charts:
`make_charts.py`. Pin `transformers==4.57.3`.

## Speculative decoding

`spec_decode.py` / `spec_results.json`. Draft k bytes, verify
`[pending] + draft` in one parallel chunk through the full model (global
queries only for patches ending in the chunk), accept longest
argmax-matching prefix + bonus byte; rollback nearly free (byte caches
overwritten next chunk, rejected global slots invalidated). Two drafts:
patcher LM (entropy model alone as byte LM, graphed 1.4ms/step) and
stale-global (patcher+encoder+decoder with global state frozen, 3.1ms/step).
L40S, bf16, 225B prompt, greedy 128B, decode-only B/s, exact vs reference.

| Cell | B/s | vs exact | Mean new/round |
|---|---:|---:|---:|
| BLT-1B patcher k8 | **242** | 228 split-graph (+6%) | 5.29 |
| BLT-1B patcher k4 | 224 | -2% | 3.63 |
| BLT-1B stale k8 | 186 | -18% | 6.68 |
| BLT-7B patcher k8 | **142** | 120 split-graph (+18%) | 5.29 |
| BLT-7B stale k8 | 129 | +8% | 6.35 |

Acceptance: patcher 0.78/0.64/0.48/0.31 at k=2/4/8/16; stale higher
(0.90/0.85/0.77/0.56) but draft costs 2.2x, so stale loses. Exactness:
identical to split-graph reference in optimized cells (one bf16 near-tie
divergence in sweep at k<8). Batch-8 modeled from measured components:
819 agg B/s vs 808 baseline before ragged overhead — no batched win.

Diagnosis: acceptance is not the problem, verify cost is. Verify chunk
~10.4ms (1B) / 25.7ms (7B) regardless of k — global weight reads, padded
global queries, hash gathers. Spec wins more at 7B because exact steps
get pricier while the patcher draft doesn't. Batched exact decode already
amortizes weight reads across rows, leaving speculation nothing to
reclaim: the same structural wall. Next levers: cheaper verify (unpadded
global queries, fused hash/cross-attention), distilled draft, tree drafting.

## Iso-FLOP training: small BLT vs BPE

`train_isoflop.py` / `train_results.json` / `assets/isoflop_curves.png`.
Both trained from scratch on the same FineWeb-Edu stream (English only),
context 2048 bytes (BLT) / 512 tokens (BPE), same AdamW/cosine, bf16.
BLT: HF BltForCausalLM, global d768x12 (85.7M), local enc d512x1 + dec
d512x4 (22.8M), hash tables 6x100k rows (307M sparse, ~0 FLOPs), entropy
patching (frozen patcher from itazap/blt-1b-hf; facebook/blt-entropy is
gated), avg patch 3.99 bytes, patch lengths computed in 512-byte windows
(full-2048 patcher context collapses avg patch to 1.3 bytes). BPE: Llama
d768x10, 32k BPE trained on corpus slice, tied embeddings, 95.4M,
4.57 bytes/token. FLOPs analytic 6*active-params*units; hash lookups and
patcher forward excluded. RTX 4090, total spend ~$1.24.

![Iso-FLOP curves](assets/isoflop_curves.png)

Final val BPB at 5.22e16 training FLOPs each: **BLT 1.188 vs BPE 1.299**
(-0.111), despite BLT training on less than half the bytes (197MB vs
417MB; 265 vs 125 MFLOP/byte). BLT below BPE at every comparable FLOP
checkpoint; no crossover in range.

Final slice BPB (BLT / BPE): FineWeb val 1.188/1.299, WikiText
1.537/1.709, noised 1.478/1.772, wiki_es 2.571/2.911, wiki_ja
4.886/3.592, wiki_ar 2.741/2.454, code 2.711/2.284. BLT wins
English/noised/Spanish; BPE wins Japanese/Arabic/code (English-only
training; byte models pay full UTF-8 cost on ja/ar).

Caveats: single seed, ~100M scale, English-only, far from
Chinchilla-optimal, not iso-data (BPE saw 2.1x bytes at iso-FLOP).
Directionally clean, not a scaling law.

## Quantization

`quant_decode.py` / `quant_results.json`. RTX 4090 (bf16 remeasured on
this pod: BLT-1B B1 256 / B8 909 agg, BLT-7B B1 144 — 4090 beats L40S
here), serving2 split/graph paths, torchao 0.13 FP8-dynamic /
INT8-weight-only, manual per-row hash INT8/INT4. Spend ~$0.20.

BLT-1B (B1 / B8 agg / WikiText BPB / resident GB): bf16 256/909/1.1896/9.27;
global FP8 246/851/1.1910 (slower); global INT8wo 230/730 (slower);
**hash INT8 253/905/1.1896/6.20** (free 3.1GB); **hash INT4
250/901/1.1925/4.67** (half memory, +0.003 BPB); local+patcher INT8
204/812 (much slower); combined 195/763.

BLT-7B B1: bf16 144, BPB 0.9950, peak 21.7GB; **global FP8 199 (+38%)**,
BPB 0.9954, peak 15.3GB; hash INT8 144, BPB 0.9948, resident
21.3->17.5GB; **FP8+hash INT8 192 (+33%)**, BPB 0.9956, peak **11.5GB**.

Read: same scale law as speculative decoding — quantizing linears pays
only when the global transformer dominates the step (7B yes, 1B no;
kernel overhead eats it). Local/patcher INT8 is a clear loss. Hash
tables are the free lunch: INT8 lossless in BPB and speed at both
scales, INT4 nearly so. Caveats: torchao resident GB undercounts, peak
GB is honest; greedy match drops after first near-tie flip though BPB
barely moves.

### 4x retrain

`train4x_results.json` / `assets/isoflop_curves_4x.png` (1x dashed).
Same design, 4x FLOPs (2.084e17 each), cosine stretched. Spend ~$4.33.

Final FineWeb val BPB: **BLT 0.984 vs BPE 1.137 (-0.154)**, up from
-0.111 at 1x — BLT's lead widens with scale. BLT 786MB vs BPE 1.66GB.
Below BPE at every checkpoint in both runs, no crossover.

Slices (BLT/BPE, 1x in parentheses): FineWeb 0.984/1.137 (1.188/1.299),
WikiText 1.249/1.460, noised 1.237/1.639, wiki_es 2.047/2.487, code
1.653/1.895 (flipped: BLT now wins code), wiki_ja 3.211/3.132 (gap
narrowed sharply), wiki_ar 2.344/2.212. BLT wins 5 of 7; BPE keeps
ja/ar on English-only training. Caveats unchanged: single seed, ~100M,
still ~5-10x under Chinchilla.
