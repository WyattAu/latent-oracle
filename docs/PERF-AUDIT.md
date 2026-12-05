# Performance & memory audit — 50 improvements

(2026-11-21 audit; evidence = the code reads + the measured benchmarks:
the eval 122-174ms, the AB ladder -489, the training ~185 steps/min fp32,
the perft d5 = 4.86M nodes. The DB ids cross-reference ideas.db.)

## A. netq / eval path (the dominant cost: ~122ms value-only, ~174ms full)

| # | ID | Improvement | Expected | Effort |
|---|-----|-------------|----------|--------|
| A1 | ARC-002 | Batched-64-square int8 GEMM (the weights L2-hot across squares; the weight traffic /64) | 6-15x eval | days |
| A2 | ARC-004 | NNUE-style incremental accumulator (make/unmake updates only the changed squares' embeddings) | ~10x incremental eval | weeks |
| A3 | new | Value-only fused trunk: skip building q_h policy features in the leaves (the trunk reuses the same buffers — verify the split) | 5-10% | hours |
| A4 | new | AVX2 attention: QK dots (64x64x32 scalar today), AV accumulation, exp via the fast vectorized approx | 2-4x attention | days |
| A5 | new | Vectorized softmax_inplace (exp: the libm scalar → the AVX2 exp approx) | ~2ms/eval | hours |
| A6 | new | Vectorized layernorm (the mean/var + the affine per 256 floats scalar today) | ~1-2ms/eval | hours |
| A7 | new | Vectorized gelu (524k scalar erff calls/eval ≈ 10-15ms! — the A-S polynomial or the tanh approx, AVX2) | 10-15ms off | hours |
| A8 | new | Requant fusion: quantize q_vec ONCE for Wq/Wk/Wv (3 identical requant passes per square today); fuse into the layernorm output | ~2-4ms/eval | hours |
| A9 | SERV-001 | Per-channel int8 scales | the accuracy ↑ | days |
| A10 | SERV-006 | SmoothQuant outlier handling | the accuracy ↑ | days |
| A11 | ARC-023 | int8 attention matmuls | the bandwidth ↓ | days |
| A12 | SERV-017 | Quantized policy head (the searchless move latency) | the bot responsiveness | hours |
| A13 | ARC-013 | LoRA adapters: the cheap variant fine-tunes | the GPUh 10x ↓ | days |
| A14 | new | int8 activations between the layers (the accuracy-gated) | the bandwidth 2-4x | days |
| A15 | new | Persistent parallel pool for the AB ROOT move evals (the 33 children in parallel — the pool exists, the AB is single-threaded!) | the depth 1.5-2x | days |

## B. search (the correctness now ✓; the speed next)

| # | ID | Improvement | Expected | Effort |
|---|-----|-------------|----------|--------|
| B1 | SEARCH-003 | LMR | the depth 1.5-2x | hours |
| B2 | SEARCH-004 | Null-move (the zugzwang-verified) | the depth 1.3x | hours |
| B3 | SEARCH-005 | SEE in qsearch | the tactical qsearch | hours |
| B4 | SEARCH-006 | Aspiration windows | the nodes -20% | hours |
| B5 | SEARCH-007 | Killers + history ordering | with LMR, the multiply | hours |
| B6 | SEARCH-021 | Futility pruning | the nodes -30% | hours |
| B7 | SEARCH-022 | IIR | the nodes -10% | hours |
| B8 | new | ab(): pass PositionState by CONST-REF (the current BY VALUE = a 128B memcpy per node × the millions of nodes = ~100s MB copied!) | the search 10-20% | minutes |
| B9 | new | rep_stack reserve(depth*32) (the push_back reallocs per node) | ~5% | minutes |
| B10 | SEARCH-017 | The time manager v2 (the 8s budget underuse in the t60 ladder) | the practical TC | hours |
| B11 | SEARCH-023 | The uncertainty-guided node allocation | the tactical strength | days |

## C. movegen / position (the per-node cost)

| # | ID | Improvement | Expected | Effort |
|---|-----|-------------|----------|--------|
| C1 | new | generate_legal WITHOUT apply-per-move (the pin-aware filter: the classic legal movegen = the pseudo + the pin mask + the king-ban mask — O(moves) not O(moves×apply+attack)) | the movegen 5-20x | days |
| C2 | new | Cache the occupancy per node in the locals (occupancy(p,c) = the 6-way OR per call, called everywhere — the millions of calls) | ~5-10% | minutes |
| C3 | new | The attacked()-per-legal check: replace with the king-attack-map computed once per node (the attacked-king-squares bitboard) | the movegen 2-3x | days |
| C4 | new | The pawn moves: the bitboard shifts (the push/capture/double via the shifts — no per-pawn loops) | the pawn gen 4-8x | days |
| C5 | new | PositionState +2 u64: the cached occupancies (breaks the 128B contract — the 192B trade; measure!) | the evals/movegen 5-15% | hours |
| C6 | new | The zobrist: the incremental ✓ exists; verify the make/unmake parity via perft (the silent corruption check) | the correctness | hours |
| C7 | new | The MoveList: the union to-square encoding (the from<<6|to ✓ compact) — fine as-is; keep | — | — |

## D. trainer / GPU (the fp32-only, the python-loop batch building)

| # | ID | Improvement | Expected | Effort |
|---|-----|-------------|----------|--------|
| D1 | new | bf16 autocast (the fp16 nan-issues → bf16: the range-safe) — the flag exists as fp16-only | 1.5-2.5x training | hours |
| D2 | new | numpy-vectorized batch building (the per-record python loops: castle/ep/policy parsing line 67-69 etc.) | the loader 3-10x | days |
| D3 | new | 4-worker prefetch pool (the current: 1 ThreadPoolExecutor) | the loader 3-4x | hours |
| D4 | new | pin_memory + non_blocking=True H2D | ~10-20% step | hours |
| D5 | new | torch.compile (the model forward/backward fusion) | 1.3-2x | days |
| D6 | new | mmap the shards (the 8MB reads ✓ decent; mmap = the page-cache share) | minor | hours |
| D7 | new | The distributed data sampler (the multi-GPU future) | the readiness | days |
| D8 | new | The fused optimizer (foreach/fused AdamW) | ~10-15% step | hours |
| D9 | new | The TF32 matmul allowance (the Ampere+; the RTX 2060 = Turing — fp16 tensor cores ✓ bf16 ✗) | pairs with D1 | hours |

## E. memory (the allocations, the copies, the footprint)

| # | ID | Improvement | Expected | Effort |
|---|-----|-------------|----------|--------|
| E1 | B8 | ab() by-value → const-ref (the 128B copy/node) | the bandwidth | minutes |
| E2 | new | The thread_local scratch: verify the worker-thread coverage (the pool threads' first-touch pages) | the NUMA/first-touch | hours |
| E3 | new | g_tt: reserve(2M) upfront (the rehash spikes) | the latency spikes | minutes |
| E4 | new | The weights: mmap the blob (SERV-012) — the multi-process page sharing | the RAM -8MB/instance | hours |
| E5 | new | The trainer: the pinned staging buffers reused (the per-batch allocs today) | the allocator pressure | hours |
| E6 | new | The checkpoint mmap-load (the 103MB .pt load = the full read; mmap for the resume) | the resume speed | hours |
| E7 | new | The eval-scratch reuse across the qsearch recursions (the thread_locals ✓ — audit the sizes: kMaxD=512? the d=256 → 2x oversized?) | the cache fit | hours |
| E8 | new | The TT: the entry packing (the 24B → 16B: the score int16 + the depth int8 + the flag + the move + the key — verify the padding) | the TT 2x entries | hours |

## F. serving / UCI (the bot responsiveness)

| # | ID | Improvement | Expected | Effort |
|---|-----|-------------|----------|--------|
| F1 | SERV-017 | The quantized policy head for the instant play | the latency | hours |
| F2 | SERV-012 | mmap the weights | the RAM share | hours |
| F3 | new | The UCI: the input ring (the spsc_ring.hpp exists — use for the stdin parsing) | the stall-proof | hours |
| F4 | new | The pondering support (the think-on-opponent-time) | the TC strength | days |

## The priority order (the yield × the certainty ÷ the effort)

**Immediate (minutes-hours):** B8 (the const-ref — the minutes!), C2 (the occupancy locals), E1=E8, E3, A8 (the requant fusion), D4+D3+D8 (the trainer quick wins).
**This week:** A7 (the vectorized gelu), A4-A6 (the AVX2 attention/softmax/layernorm), C1+C3 (the legal movegen), B1-B7 (the classical search stack), D1-D5 (the trainer GPU stack), OBJ-001 (the aux-material head — the resolution fix).
**The strategic:** A1 (the batched GEMM), A2 (the incremental accumulator), ARC-001 (the conv trunk), SEARCH-010 (the MCTS).

The composite expectation: the eval 122ms → 5-15ms (A1+A4-A8+the threads), the search depth 1 → 4-6 (B1-B7 + the eval speed), the training 185 → 400-600 steps/min (D1-D5), the AB-vs-policy ladder flip from −489 to the positive band. THE 2400-2500 PATH = A+B+C stacked.
