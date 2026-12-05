# Stack audit — maintainability, rigor, robustness, performance, memory

(2026-11-21; covers latent-oracle (the engine, ~3.8k lines C++) and
latent-oracle-data (the training stack, ~7.3k lines Python + 79 ops
scripts). Evidence: the session code reads + the measured benchmarks +
the production incidents Nov 7-21.)

## The verdict per dimension

| Dimension | Grade | Summary |
|---|---|---|
| Measurement rigor | **A-** | sign-audited, INT8-normalized, SF-anchored, selftest-gated; gaps: the fixed-150 ladders (no SPRT), the single-seed runs, the openings diversity unmeasured |
| Robustness | **B+** | checkpoint/resume production-proven, disk guards, flap-tolerant waits, atomic ckpt saves; gaps: the orphaned-process handling, the stale-binary builds (the flap), the unit-name collisions |
| Performance | **C+** (the engine) | the eval 122-174ms (20-30x too slow for search), the scalar attention/gelu/layernorm, the by-value 128B copies per node, the apply-per-move legality — the 50-item plan (PERF-AUDIT.md) |
| Performance | **B** (trainer) | ~185 steps/min fp32, the 1-worker prefetch, the per-record python loops — the D1-D9 plan (bf16, the vectorized batches, 4 workers, torch.compile) |
| Memory | **B+** | the engine INT8 ~50MB ✓; the TT 2M entries fine; the gaps: the kMaxD 2x-oversized scratch, the g_tt rehash, the un-pinned transfers |
| Maintainability | **B** | the docs strong (RESULTS/ROADMAP/PROVENANCE/PERF-AUDIT), the tests present (perft/fuzz/parity/selftest); gaps: the 806-line train.py monolith (working — do not split), the 79 ops scripts ~80% duplicated, the stale TODO comments, the ungated debug prints |

## The findings (severity-ordered)

### HIGH
1. **Stale known-bug TODO (search.cpp:17)** — describes the AB root
   misread; the real root cause was the startpos-moves handler (fixed
   ba4212f) + the POV sign (fixed b581494). The comment misleads the
   next debugger. REMOVE with the resolved-note. [the minutes]
2. **ab() passes PositionState BY VALUE (search.cpp:120)** — a 128B
   memcpy per node; the millions of nodes = ~100s of MB copied per
   search. CONST-REF + the explicit child copy. [the minutes]
3. **occupancy(p,c) re-derived (the 6-way OR) at every call site** —
   attacked/movegen/search call it constantly. Cache per node in the
   locals; consider the +2-u64 PositionState (the 128→192B contract
   trade — measure). [the minutes-days]
4. **The load-aware scheduling gap (the ops)** — the ETAs committed
   during another session's build waves (the load 26 → 3.8 steps/min
   vs 189). The skill fix: the load-aware ETA bands. The ops fix: the
   R730 offload for the CPU-heavy stages (the policy encoded). [done
   in the skill; the ops scripts to adopt]
5. **The ckpt integrity verification missing (INFRA-012)** — the corrupt
   ckpt resume = the silent training poison. The hash + the load-test
   on the save. [the hours]

### MEDIUM
6. **The ops script duplication (~80%)** — the ladder recipes repeated
   across 79 scripts; extract ops/ladder_lib.sh (the run_ladder
   function, the attribution-checked recount, the disk guard). [the
   half-day; prevents the drift bugs (the +9 parse class)]
7. **The debug prints ungated (search.cpp the [ab] ply=1, uci.cpp the
   [apply])** — the instrumentation noise in the release binaries.
   Gate behind LO_SEARCH_DEBUG env. [the minutes]
8. **The SPRT automation missing (EVAL-021)** — the fixed-150 ladders
   waste games on the decisive results; SPRT stops early. [the hours]
9. **The seed-variance unmeasured** — the single-seed claims per the
   skill's own rule ("a single-seed win is a hypothesis"). The mean ±
   spread for the headline claims (the ft_elite +194: 1 seed!). [the
   GPUh — the policy: 2 seeds for the claims that matter]
10. **The ideas_db.py default-path confusion** — the query defaults to
    docs/ideas.db; the build defaults elsewhere. Unify. [the minutes]

### LOW
11. **The kMaxD=512 scratch vs d=256** — the 2x-oversized thread_local
    buffers (the cache-fit). [the hours]
12. **The TT entry packing** (24B → 16B: the key/score/depth/flag/move
    field audit). [the hours]
13. **The mate-in-2 gate in selftest is weak** (the presence-of-move
    check with the commented `|| true`) — tighten to the known-answer
    or drop. [the minutes]
14. **train.py 806 lines** — the working experiment code; split only if
    the second trainer lands. DO NOT refactor now (the risk/benefit).
15. **The CMake presets ✓ 15 named** — fine as-is.

## What is already strong (do not churn)

- The measurement stack: the sign audit, the INT8-normalized ladders,
  the SF anchoring, the selftest instrument gate, the eval-sign battery
  (the POV-aware), the pre-registration headers, the results ledger.
- The robustness stack: the ckpt/resume (production-validated: the
  resume skipped 80.6M records exactly), the atomic saves, the disk
  guards, the flap-tolerant builds, the resume-after-kill (the orphan
  pattern documented + handled).
- The perft/movegen: d5 = 4.86M exact, the kiwipete suite PASS, the
  divide parity vs python-chess ✓ — the rules core is sound.
- The dual-track roadmap + the 205-idea DB + the 50-item perf plan.

## The hygiene actions (immediate, minutes)

- Remove the stale TODO (search.cpp:17) with the resolved-note.
- Gate the [ab]/[apply] prints behind LO_SEARCH_DEBUG.
- Unify the ideas_db default paths.
- .gitignore: .cargo/, asm/, config.json (the junk commit f97e91f
  already fixed; the ignore prevents the recurrence).
