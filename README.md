# BLT Patch Visualizer

> **Measured results:** [RESULTS.md](RESULTS.md) — wall-clock inference,
> quality (BPB/downstream/generation), and serving-systems work for BLT vs
> Llama at 1B and 7B, with charts, methodology, code, and raw data.
> Headline: out-of-the-box BLT decode is 10-20x slower per byte than Llama
> (HF has no working KV cache); serving work closes single-stream 7B to
> within 1.4x; batched throughput remains ~9x behind, structurally.

An interactive tool for inspecting how the **Byte Latent Transformer (BLT)**
segments raw bytes into patches, compared against BPE tokenization on the same
text.

Type or paste text and the visualizer shows, aligned on one shared byte axis:

- **Next-byte entropy** from Meta's real `facebook/blt-entropy` model, with the
  patching threshold θ drawn as a line
- **BLT patches** — where the entropy rule cuts, and how wide each patch is
- **Raw bytes** (with a hex toggle, so UTF-8 splitting is visible)
- **BPE tokens** (`o200k_base`, via tiktoken) for direct comparison

Hovering any byte shows its entropy, the effective number of equally likely
next bytes (e^H), the probability the model assigned to the byte that actually
occurred, and the model's top-5 predictions — entropy as a distribution, not
just a number. Dragging θ re-slices patches client-side from cached entropies
(no model rerun), and a threshold-sweep chart shows patch count vs θ with the
BPE token count as a reference line, plus a readout of latent-step and
attention-work multipliers relative to the θ = 1.34 default.

## Running it

```bash
uv run uvicorn main:app --reload --port 8000
# then open http://localhost:8000
```

The backend is a small FastAPI app. On startup it downloads Meta's
`facebook/blt-entropy` checkpoint, remaps the weights into Hugging Face's
`BltPatcher`, and serves `POST /analyze`, which returns per-byte entropies,
top-5 next-byte predictions, patch groupings, and BPE tokens. The frontend is
a single vanilla HTML/CSS/JS file with no CDN dependencies.

Note what this tool is and isn't: it runs only BLT's **entropy model** — the
patching front door. There is no local encoder, latent transformer, or local
decoder here, so patch count is a proxy for latent compute, not a benchmark of
a full BLT model.

---

# Background: what BLT is trying to do

## The problem with tokenization

A conventional LLM doesn't read text; it reads tokens — chunks from a fixed
vocabulary built by BPE merge statistics. The big transformer takes one step
per token, so compute allocation is decided in advance by corpus frequency,
not by how hard the text actually is. This causes well-known pathologies:
spelling and character manipulation are hard because character structure is
hidden inside tokens; typos and noise fragment text into unfamiliar token
sequences; low-resource languages pay a "token tax" of many more tokens per
byte; numbers and IDs chunk inconsistently.

The naive fix — run the transformer directly on bytes — preserves all
structure but makes sequences ~4–5× longer, spending expensive transformer
steps on bytes that are nearly deterministic (the `e` at the end of
"unbelievabl**e**").

## BLT's answer: patches

BLT (Pagnoni et al., 2024) is a three-module architecture operating at two
resolutions:

1. **Local encoder** (small): reads bytes, pools each patch's bytes into one
   latent vector.
2. **Latent transformer** (large): autoregressive self-attention over patch
   vectors. This is where almost all FLOPs go, one step per patch.
3. **Local decoder** (small): expands patch representations back into
   individual byte predictions.

A **patch** is a contiguous span of bytes treated as one unit by the latent
transformer. It resembles a token in role (one big-model step) but not in
kind: there is no vocabulary and no ID. Its representation is *computed* from
its actual bytes by the local encoder, its length varies per input, and its
boundaries are decided by content, not by a merge table.

## Entropy patching

Boundaries come from a separate small byte-level LM (the entropy model,
~100M params). At each position it produces a probability distribution over
the next byte; the **entropy** H of that distribution measures how torn the
model is:

- After `unbelievabl`, nearly all probability mass is on `e` → H ≈ 0.1 nats.
  Note entropy is about the *next byte*, not the word: "unbelievable" vs
  "unbelievably" is still ambiguous, but both agree on `e`, so H is low.
- After `the ca`, mass spreads over `t`, `r`, `n`, `p`, … → H ≈ 1.5 nats.

A useful intuition: **e^H is the effective number of equally likely options.**
H = 0.1 → ~1.1 options (basically forced). H = 1.34 → ~3.8 options.
H = 2.3 → 10 options.

The patching rule (global-threshold form, as in this visualizer): **a byte
whose entropy exceeds θ starts a new patch.** Hard, surprising bytes open
patches; predictable bytes get bundled into the current patch for free. The
paper's main runs used a variant, the approximate-monotonicity rule (split
when entropy *jumps* by more than θ_r relative to the previous byte), which
behaves better on repetitive structured text. Either way, θ controls average
patch size, hence latent steps per byte, hence cost.

Two subtleties worth knowing:

- **Entropy is expected difficulty, not realized surprise.** The model can be
  uncertain and still guess right, or confident and wrong. Patching is based
  on the spread of the distribution *before* seeing the byte.
- **θ is an external policy, not part of the model.** The model only sees
  boundaries. So you can train at one θ and infer at another: lowering θ
  cuts finer patches (more latent steps, better quality), raising it cuts
  coarser (cheaper, worse). The paper did exactly this for downstream eval,
  lowering the threshold at inference to buy task performance. It works
  because training already exposes the model to a wide range of patch
  lengths; it breaks if you push θ far outside that distribution. BPE has no
  equivalent dial — segmentation is baked into the vocabulary.

## The supporting machinery

Two components turned out to be load-bearing in the paper's ablations:

**Hash n-gram embeddings.** A byte embedding alone is context-free, and the
local encoder is only ~1 layer — too shallow to build substring identity from
scratch. So at each byte position i, BLT takes every n-gram ending at i for
n = 3..8, hashes each (rolling polynomial hash, order-sensitive) into its own
embedding table (~500k rows per n in the released config), and adds those
embeddings to the byte embedding. Frequent substrings like `ing` or `http`
effectively get learned representations — token-like knowledge without
committing to a tokenization. Hashing gives every possible n-gram a row
(unlike frequency tables, which leave rare n-grams unrepresented) at the price
of collisions, which mostly hurt rare n-grams. The cost is memory, not
FLOPs: 6 tables × 500k rows × encoder width is ~3.1B parameters at the 1B
scale and ~3.8B at 8B — excluded from the model-size naming because they're
sparse lookups.

**Cross-attention at the interfaces.** BLT is three transformers, and
self-attention preserves sequence length. The two cardinality changes —
many bytes → one patch, one patch → many bytes — are done with
cross-attention (Perceiver-style): in the encoder, patch vectors are queries
attending to their own bytes (learned, content-weighted pooling); in the
decoder, byte vectors are queries attending to latent patch outputs
(injecting global context into each byte position). The local encoder/decoder
and latent transformer themselves use ordinary self-attention.

---

# What the paper showed

FLOP-controlled scaling study, 400M–8B parameters, up to 4T training bytes,
against Llama 2/3-tokenizer BPE baselines trained on the same data:

- **Compute-optimal scaling:** BLT matched or beat BPE in bits-per-byte at
  every scale from 1B to 8B — the first byte-level architecture to do so.
  Both dynamic patching *and* the architectural additions (hash embeddings,
  cross-attention) were necessary; space-patching alone stayed well behind.
- **Larger patches at scale:** BLT held parity at average patch sizes of
  6–8 bytes vs 4.4 bytes/token for the Llama 3 tokenizer. Patch-size-8 BLT
  started behind BPE at 1B but ended ahead at 7B.
- **8B downstream:** FLOP-matched, BLT-Entropy averaged 61.1 across ARC-E/C,
  HellaSwag, PIQA, MMLU, MBPP, HumanEval vs 60.0 for the BPE baseline
  (biggest gains on code). BLT-Space (6.1 bytes/patch) scored 58.0 with
  substantially fewer latent steps. Caveat: BLT-Entropy's eval lowered θ at
  inference, spending extra steps.
- **Fixed-inference-FLOP scaling (the title claim):** at a fixed inference
  budget, BPE pins the model size, but BLT can grow model *and* patch size
  together. BPE won at small training budgets; BLT overtook it at ~2.5–3×
  the compute-optimal data budget — well within modern training regimes.
- **Robustness:** on noised HellaSwag, BLT averaged 64.3 vs 56.9 for
  same-data BPE, matching a BPE model trained on 16× more data. On the CUTE
  character-manipulation benchmark, BLT beat BPE by 25+ points (99.9% on
  spelling tasks where BPE scored ~1–30%). Low-resource machine translation
  also favored BLT.
- **Byte-ifying pretrained models:** initializing BLT's latent transformer
  from Llama 3.1 weights and training briefly beat from-scratch baselines at
  equal FLOPs, though it still trailed the original model — conversion works
  but isn't free.

---

# Cost analysis

BLT is **not** a capacity- or parameter-saving method. The honest framing:
spend extra parameters, memory, and system complexity to buy quality and
robustness at roughly matched training FLOPs, with a dial (θ) to trade
quality back for inference FLOPs.

## How cost scales with θ

Lower θ → more patches → more latent steps. With N_p(θ) patches, latent
FLOPs ≈ α·N_p + β·N_p², where α ≈ 2·P_latent (per-patch weight-matrix work,
forward pass) and β ≈ 2·L·d (attention). At typical context lengths the
linear term dominates; attention only takes over past tens of thousands of
patches. Total cost is

```
Cost(θ) ≈ C_entropy(N_bytes) + C_local(N_bytes) + C_latent(N_p(θ))
```

Only the last term depends on θ — the entropy model and local encoder/decoder
run per byte regardless. This visualizer's cost readout shows the latent-step
and attention multipliers as you drag θ.

## Everything BLT adds over an equivalent BPE model

| Addition | Cost |
|---|---|
| Hash n-gram tables | ~3.8B params at 8B scale; ~0 FLOPs but resident memory, random access (6 rows/byte), optimizer state |
| Entropy model | ~100M params; separate pretraining; runs over every byte at inference before patching |
| Local encoder + decoder | ~140M params at 8B; per-byte compute that doesn't shrink with longer patches; cross-attention at both interfaces |
| Training pipeline | Entropy computation in the dataloader, variable-length patch packing, FlexAttention for dynamic masks |
| Serving | Variable patch lengths complicate batching; generation needs incremental patching decisions; immature kernel ecosystem |

What you get back: a smaller KV cache per byte *if* you run long patches, and
the θ dial.

## The overhead shrinks with scale

Most additions are fixed-cost. The entropy model is ~100M at any latent size;
local modules roughly doubled while total size grew 20× (400M→8B) in the
paper; hash tables grow only with encoder width, which can be capped. So the
overhead *fraction* collapses with scale — at 1B the hash tables are 3× the
latent transformer, at 8B ~60% on top, at a hypothetical 70B ~5%. BLT's
economics only really work if you're already training big. The absolute
memory tax never goes away.

## Inference latency: the unmeasured part

The paper reports **no wall-clock latency or throughput** — every efficiency
claim is FLOP accounting, and the limitations section concedes the
implementation "may yet not be at parity with tokenizer-based models in terms
of wall-clock time."

Analytic estimate at 8B, per byte, forward FLOPs: BPE ≈ 3.64 GFLOPs/byte
(8B ÷ 4.4 bytes/token). BLT-Entropy ≈ 3.32 (latent 6.4B ÷ 4.5 = 2.84, plus
0.48 of per-byte overhead) — slightly *cheaper* in FLOPs because its latent
transformer is smaller. But latency diverges from FLOPs by regime:

- **Prefill / large batch (compute-bound):** latency tracks FLOPs; optimized
  BLT should be near parity to modestly faster, more so at patch size 6–8.
  The entropy pre-pass adds a serial stage (~5% of prefill FLOPs, more in
  wall-clock for short prompts).
- **Decode, batch 1 (memory-bound):** BLT likely loses. BPE does one big
  weight-read per token; BLT adds a local-decoder step and entropy step per
  byte, with patch boundaries depending on entropy output, so stages can't
  fully overlap. Naive implementations plausibly run 1.2–2× decode latency;
  fused kernels and CUDA graphs could close much of that, but nobody has
  published the benchmark.

BLT's costs are exactly the kind FLOPs undercount (small sequential modules,
kernel launches, variable-length batching, random-access lookups), while
BPE's are the kind serving stacks have optimized for years. The FLOP frontier
is an upper bound on the real advantage.

## Comparing fairly against a BPE model

You can't bolt the patcher onto a pretrained BPE model — patch
representations are a learned interface, so the local encoder, latent
transformer, and local decoder must be pretrained together on bytes (only the
entropy model is separate). A fair comparison therefore means pretraining
both sides:

- Same corpus, budgets measured in **bytes**; context windows matched in bytes
- Quality in **bits-per-byte**, not token perplexity (incomparable across
  tokenizations)
- Report a **Pareto frontier** (iso-training-FLOPs, iso-inference-FLOPs/byte,
  iso-latency give different answers), sweeping θ as its own axis
- Count **all** overhead: entropy model, local modules, hash-table memory
- Separate **FLOPs from wall-clock**; kernel maturity is a confound
- Include character-level, noise-robustness, and low-resource-language evals,
  where byte models should win, not just standard benchmarks

One comparison the paper doesn't run: iso-total-parameters *including* hash
tables. Forcing BLT into Llama's ~8B resident budget would shrink the latent
transformer by roughly the tables' 3.8B; whether the quality gain survives is
unknown.

---

# Pros and cons

## Pros

- **Dynamic compute allocation:** latent steps go where text is hard, not
  where BPE merges happened to land. Predictable text rides in long patches.
- **No fixed vocabulary:** no token tax for low-resource languages, no
  fragmentation under typos/noise, character structure (spelling, counting,
  manipulation) is directly visible to the model.
- **The θ dial:** one checkpoint, adjustable cost/quality tradeoff at
  inference, including per-deployment or per-request. BPE segmentation is
  frozen at tokenizer-training time.
- **Better scaling at fixed inference FLOPs** (paper's central result):
  grow model and patch size together; crossover shortly past compute-optimal
  training budgets.
- **Robustness and long-tail generalization:** large measured gains on noisy
  input, character tasks, low-resource translation.
- **Overhead fraction shrinks with scale:** fixed-cost additions amortize as
  the latent transformer grows.

## Cons

- **Parameter and memory bloat:** hash tables alone exceed the latent
  transformer at small scale and add ~60% at 8B; excluded from headline
  model sizes. Worst exactly where most people can afford to train.
- **A second model in the loop:** the entropy model must be pretrained,
  served, and run over every byte; patching quality depends on it, and it has
  its own failure modes (e.g. entropy drift on repetitive structured text,
  which the paper worked around with context resets).
- **Per-byte tax:** local encoder/decoder compute doesn't shrink when patches
  grow, capping how much longer patches can save.
- **Unproven wall-clock efficiency:** all published gains are FLOP-based;
  decode latency in particular is likely worse in current implementations,
  and the serving ecosystem (kernels, batching, speculative decoding) is
  built for tokens.
- **Training complexity:** variable-length packing, dynamic attention masks,
  entropy in the dataloader; scaling-law ratios borrowed from BPE may be
  suboptimal for BLT.
- **No drop-in path:** adopting BLT means pretraining from bytes (or
  byte-ifying with a quality hit), not swapping a tokenizer.
- **Threshold sensitivity:** quality depends on θ staying near the training
  regime; the headline downstream number already spends extra inference steps
  via a lowered threshold.

## Bottom line

BLT is a quality-and-robustness purchase with an inference-cost dial, not a
free lunch. At large scale, where its fixed overheads amortize and training
budgets run well past compute-optimal, the paper's evidence says the frontier
genuinely shifts in its favor. At small scale, or where single-stream decode
latency and serving maturity dominate, BPE's simplicity is hard to beat. The
missing experiment — wall-clock latency and throughput in a production-grade
inference engine — is the one that would settle how much of the FLOP
advantage is real.

---

# References

- Pagnoni et al., *Byte Latent Transformer: Patches Scale Better Than
  Tokens*, 2024. https://arxiv.org/abs/2412.09871
- BLT code: https://github.com/facebookresearch/blt
- Entropy model checkpoint: https://huggingface.co/facebook/blt-entropy

## Measured wall-clock inference (2026-12-23)

We benchmarked the released checkpoints on a rented NVIDIA L40S (48GB, bf16,
transformers 4.57.3, 1024-byte prompt, 128 generated units, median of 3;
`bench.py`, raw data in `bench_results.jsonl`):

| Model | Resident params | Prefill (prose) | Decode (prose) | Peak mem |
|---|---|---|---|---|
| BLT-7B (no KV cache) | 10.65B | 17.7 KB/s | 14.6 B/s | 21.4 GB |
| Llama-3.1-8B (KV cache) | 8.03B | 30.3 KB/s | 207 B/s | 16.2 GB |
| Llama-3.1-8B (no cache) | 8.03B | 30.3 KB/s | 136 B/s | 16.2 GB |
| BLT-1B (no KV cache) | 4.63B | 33.7 KB/s | 30.6 B/s | 9.3 GB |
| Llama-3.2-1B (KV cache) | 1.24B | 115 KB/s | 603 B/s | 2.6 GB |

Caveats: BLT's Hugging Face path generates with `use_cache=False` (full
recompute per byte), so decode measures implementation maturity, not the
architecture's ceiling. Even so, no-cache Llama decode beats BLT decode
~7-9x, and BLT prefill is ~0.6x Llama-8B at 7B scale (~0.29x at 1B scale,
where hash tables dominate resident params). This is the wall-clock gap the
paper's FLOP accounting does not capture.

### Can BLT use a KV cache?

Not through HF: `generate(use_cache=True)` crashes in transformers 4.57.3
(`BltConfig` has no `num_hidden_layers`, so `DynamicCache` construction
fails) — the flag is broken, not just ignored.

`cached_decode.py` prototypes an exact incremental decoder driving the
submodules directly: per-module KV caches for patcher/local encoder/local
decoder (one byte per step), a global-transformer KV cache over completed
patches only, and temporary open-patch global steps truncated back out.
Greedy output matched naive full-recompute exactly over 128 bytes.
Speed on an RTX 4090 (BLT-1B, 128 bytes incl. prefill): 1.7-1.8x at a
224-byte prompt (34-35 vs 19-21 B/s), but ~1.0x at a 1785-byte prompt —
prefill dominates and per-step Python/kernel-launch overhead across
patcher+decoder+global single-token steps eats the FLOP savings.
Realizing the theoretical decode win needs fused/compiled steps or CUDA
graphs, not just KV caching.

### Static cache + CUDA graphs (measured, L40S)

Follow-up: how much of the decode gap is Python/kernel-launch overhead? Same
setup (bf16, 223-char prose prompt, greedy 128 units, decode-only B/s):

| Model | Eager | Static cache + CUDA graph |
|---|---|---|
| Llama-3.2-1B | 476–478 B/s (119 tok/s) | **863–866 B/s** (216 tok/s), 1.82× |
| BLT-1B (cached prototype) | 48–53 B/s | **72.9 B/s** via `torch.compile` default mode, exact match |

Llama: one captured decode-step graph replayed per token (StaticCache
preallocated, static token/position tensors, mask computed inside the graph).
Graph output exactly matches static-cache eager; both diverge from
DynamicCache eager at token 61 due to static-mask bf16 numerics, not the graph.

BLT: the full byte step can't be captured as one graph — it branches on patch
closure (host sync), mutates Python lists, and has variable open-patch shapes.
Capturing submodule steps individually: patcher 6.39→1.18 ms, encoder
0.44→0.08, global 10.56→5.18, decoder 6.42→1.35 — sum 23.8→7.8 ms/step
(≈128 B/s, 3.06×), but that assumes a global step every byte and excludes
orchestration, so it's an upper bound, not an end-to-end decoder. The global
transformer becomes the bottleneck (5.2 of 7.8 ms): 1B latent weights,
memory-bound, graphs help it least (2×). `torch.compile(mode="reduce-overhead")`
failed on the global transformer's rotary (cudagraph-trees output overwrite);
default-mode compile on submodule forwards works with exact greedy match and
is the practical win today (72.9 B/s after ~133s compile warmup). Gotcha:
`Categorical(...).entropy()` syncs for validation and breaks graph capture;
manual softmax entropy captures fine. Code: `graph_decode.py`.

Even at the 128 B/s graph-sum bound, BLT-1B decode is ~6.7× behind graphed
Llama-1B in bytes/sec. Graphs shrink the gap (BLT gains more, ~3× vs 1.82×,
because it has more launch overhead to remove) but don't close it: per byte,
BLT still runs patcher + encoder + decoder + amortized global steps, while
Llama runs one 1.24B model per ~4 bytes.

### Quality vs latency suite (measured, L40S, 1B pair)

BLT-1B vs Llama-3.2-1B, bf16, base models. Code: `quality_suite.py`,
raw: `quality_results.json`, generations: `quality_generations.json`.

**Bits-per-byte** (lower better; 1000-byte chunks, same bytes both models):
WikiText BLT 1.185 vs Llama **0.998**; noised WikiText 1.590 vs **1.451**;
code 0.961 vs **0.611**; Wikipedia ja 1.608 vs **1.024**, es 1.165 vs
**0.900**, ar 1.264 vs **0.872**. Llama wins everywhere; smallest gap on
noised text, largest on code/Japanese. Caveat: Llama-3.2-1B is trained on
far more data than BLT-1B, so this is not architecture-pure.

**Downstream MC** (0-shot, first 500 items, total-logprob / per-byte-norm):
ARC-Easy BLT **0.682/0.644** vs 0.640/0.618; ARC-Challenge **0.346/0.366**
vs 0.290/0.362; HellaSwag **0.446/0.562** vs 0.432/0.532; PIQA 0.754/**0.774**
vs **0.762**/0.760; MMLU 0.286 vs **0.424**; letter counting 0.180 vs
**0.415**; spelling MC **0.950** vs 0.810. BLT wins ARC/HellaSwag/spelling
despite worse BPB; Llama wins MMLU and, surprisingly, counting.

**Generation** (24 prompts, greedy): judged pairs favor Llama overall
(arithmetic, noisy-input QA, translation accents, creative fluency), BLT
wins spelling; both fail letter counting and word reversal, both copy
instead of summarizing. Median decode in this run: BLT 41.8 B/s (cached
eager) vs Llama 350.9 B/s (cached eager); best-known paths are 72.9
(compiled BLT) vs 865 (graphed Llama). Batch-8 eager aggregate: Llama
1702 B/s vs BLT 154 B/s (no batched cached BLT path exists).

**θ sweep** (default θ=1.335): WikiText BPB 1.170 @0.5×, **1.166 @0.75×**,
1.169 @1×, 1.199 @1.5×, 1.357 @2×; decode 28.9→43.0 B/s across that range.
The quality/latency curve is flat near default and degrades sharply by 2×;
no θ reaches Llama's latency point. At 1B scale with released checkpoints,
BLT's quality is competitive-to-better on some downstream tasks but its
wall-clock cost is ~8-12× Llama's per byte, and θ cannot trade its way out.

### Quality vs latency at 7B (measured, L40S)

Same protocol, BLT-7B (10.65B resident) vs Llama-3.1-8B (8.03B).
Code: `quality_suite_7b.py`, raw: `quality_results_7b.json`,
generations: `quality_generations_7b.json`.

**BPB:** WikiText 0.981 vs **0.826**; noised 1.343 vs **1.203**; code
0.890 vs **0.543**; ja 1.456 vs **0.843**; es 0.941 vs **0.750**; ar
1.114 vs **0.691**. Llama wins everywhere, gaps similar to 1B (training
data confound remains: Llama-3.1-8B saw ~15T tokens vs BLT-7B ~4.5T bytes).

**Downstream MC** (0-shot, 500 items): ARC-Easy 0.766 vs **0.818**;
ARC-Challenge 0.454 vs **0.526**; HellaSwag 0.494/**0.668** vs 0.494/0.658;
PIQA 0.800 vs **0.806**; MMLU 0.402 vs **0.604**; counting 0.260 vs
**0.415**; spelling **0.975** vs 0.970. Unlike 1B, Llama wins or ties
nearly everything at 7B.

**Generation:** much closer than 1B — judged pairs roughly even. BLT
better on merge-two-lists, is_prime, one summary, noisy-input
normalization, and generalizing word reversal; Llama better on arithmetic
(13*6: 78 vs 81), letter counting (Mississippi s's: 4 vs 11), one noisy
summary, creative fluency. Median decode: BLT 41.7 B/s (cached eager,
same as BLT-1B — launch overhead dominates) vs Llama 152.2 B/s, ~3.7x.
Batch-8 eager aggregate: 64.3 vs **904.6 B/s** (no batched cached BLT).

**θ sweep:** monotonic at 7B — BPB 0.979 @0.5x → 1.185 @2x, decode
28.7→45.1 B/s. No θ reaches Llama's latency.

Bottom line across both scales: with released checkpoints and today's
serving paths, BLT quality is competitive at 1B (wins some downstream)
and slightly behind at 7B, while costing ~4-12x wall-clock per byte
depending on regime. The paper's FLOP-level parity does not survive
contact with current implementations; closing it is a serving-systems
project (batched cached decode, fused/graph steps), not a θ tweak.

### Serving-systems project: batched + static/compiled/graph decode

`serving_decode.py` / `serving_bench.py` / `serving_results.json`.
L40S, bf16, 225-byte prompts, 128 generated bytes, decode-only B/s.

Design: batched cached decode stacks all four KV caches; patcher/encoder/
decoder run lockstep, global cache padded with per-row validity mask.
Patch-close + open-patch-temp combine into one batched global step with
2 queries/row, so global weights are read once per byte-step regardless
of which rows close. Static variant: preallocated KV buffers, fixed-shape
step pieces, torch.compile per piece or CUDA-graph capture per piece
(required graph-safe hash embeddings + StaticLayer lazy-init fix).

BLT-1B decode B/s (agg = aggregate across batch):
batched eager B1 57 / B8 307 / B32 1121; static compile **167 / 757 /
2162**; static graph **180** / 728 / 1975. Llama-3.2-1B: B1 599 eager /
936 graph; B8 5123 / 7280 compile; B32 18920 / 23230.
BLT-7B: static compile B1 **98** / B8 306; graph 101 / 297.
Llama-3.1-8B: B1 159 eager / 167 graph; B8 1241 / 1795 compile.

Correctness: BLT-1B B1 exact vs cached reference all modes; BLT-7B row 0
exact incl. B8; BLT-1B B8/B32 diverge ~token 54 from bf16 batch numerics
(near-tie argmax), verified not a logic bug. Peak memory BLT-7B 25.7GB
vs Llama-8B 17.6GB.

Assessment: batch-1 BLT-1B 41.8 -> 180 B/s (4.3x), now 5.2x behind graphed
Llama (was ~20x); BLT-7B B1 only 1.65x behind graphed Llama-8B, closest
cell. Batched still loses ~10x at B8: some row needs a global step nearly
every byte (123/127 steps), so global runs per byte for the whole batch,
plus patcher+decoder per byte, vs Llama one model per ~4.3 bytes. Host
orchestration remains the B1 bottleneck (CPU > CUDA ms/step). Graph <=
compile at B>=8 (host mask/index construction). Prefill still per-row
sequential — batched prefill, deferring global steps across bytes via
decoder patch lag, and on-GPU mask construction are the next levers.

### Serving phase 2: GPU-resident state, split graphs, batched prefill

`serving2_decode.py` / `serving2_bench.py` / `serving2_results.json`.
L40S, bf16, 225B prompts, greedy 128B, decode agg B/s.

Design wins: all decode state in GPU buffers, masks/indices built on GPU,
whole byte-step one CUDA graph with zero host syncs (graph now beats
compile at B8/B32 for 1B). Exact temp/close merge: decoder needs open
patch's global state only on its final byte, and that temp state equals
next byte's close-append state — one global query/row/step instead of
two, exact; no further exact deferral exists. Split graphs at B1:
patcher+encoder graph, one scalar entropy sync, global+decoder graph
only on temp steps (~30/127), else decoder-only; token never leaves GPU.
Batched prefill: left-padded, one pass/module, per-row patch lengths.

BLT-1B: B1 split **228** (phase1 180; Llama graph 936, 4.1x behind);
B8 graph **808** agg, B32 **2540** (Llama compile 7280 / 23230).
BLT-7B: B1 split **120** (phase1 101; Llama-8B graph 167, 1.4x behind);
B8 compile **342** agg (Llama 1795).
Prefill 225B: B8 per-row 0.372s -> batched **0.065s** (5.7x), B32 10.5x,
7B B8 6.1x; 1024B only ~1.4x (global compute dominates; entropy patcher
degrades beyond ~700 positions, avg patch 1.87B vs 4.8B).
E2E prefill+128B BLT-1B graph B8 1.32s / B32 1.74s vs Llama-1B compile
est. 0.60s / 0.78s.
Approximate stale-k global (every k-th byte): ~2x exact throughput at
k=8 but greedy match 0.26-0.40, BPB +0.04 (k2) to +0.32 (k8) — not free.
Correctness: 1B B1 exact all modes, B8 7/8 rows exact (bf16), 7B row0
exact. Remaining bottleneck: global weight reads every byte-step at
B>=8; only stale/speculative schemes avoid it, at quality cost.
