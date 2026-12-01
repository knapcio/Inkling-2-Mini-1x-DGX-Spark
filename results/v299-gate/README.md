# v2.9.9 release receipts

**Rehit is opt-in (`REHIT=1`); the default is `REHIT=0`. Concurrency and eviction qualification is still missing.**
The sequential matrix does not qualify eligible concurrent replays, shared/distinct salts under concurrency,
eviction pressure, flush/reuse or SWA-boundary lifecycle behavior. The default-off agent/stress runs do not activate
those paths. Changed schedules can change greedy output; first-divergence token/logit diagnostics were not captured,
so the differences are not established near-ties. Keep the feature opt-in pending that work (Astra B2).

The release retains the **first completed replay matrix, before the Spark_06 requalification**, on each box:
five independent paired startups, eight samples per arm/cell (three in startup 1, two in startup 2, one each in 3–5).
Spark_05 uses base/ON order and Spark_06 ON/base. Each start has a discarded screen warm-up; cold requests use fresh
salts and identical replays reuse the salt and input. Requests use raw `/v1/completions` token-ID lists, eight outputs,
T=0 and ignore-eos. Tokenization and JSON encoding are outside TTFT. This independently written protocol credits
RigMark (Alex Ellis) / SparkModelBench; see [CREDITS](../../CREDITS.md).
Controls: context 270336, memory fraction 0.85, SWA ratio 0.037, page 128, prefill chunk/max 8192,
matched global/SWA pools 1330432/49152 and cache reporting enabled. Cached + new rows and usage are checked.
Medians below summarize all eight samples; `matrix-summary.json` retains startup-cluster bootstrap intervals and samples.
Historical unrelated CPU-container overlap prompted replacement runs; the owner retained these first matrices as
descriptive sequential evidence. Small timing deltas are not isolated causal estimates. Replacement data is excluded.

**Spark_06 full gate is superseded because a foreign container overlapped. Its numbers are excluded from this release.**
Only the clean Spark_05 full gate and compatibility smokes qualify the final default-off release. No GPU rerun was
performed to finish the release; Sparks 05/06 belong to the drafter program.

| Raw input tokens | Spark_05 base → Rehit, s | Spark_06 base → Rehit, s | Cached / new rows: base → Rehit |
|---:|---:|---:|---|
| 30,000 | 0.168 → 0.170 | 0.166 → 0.167 | 29952/48 → 29952/48 |
| 32,767 | 0.197 → 0.198 | 0.194 → 0.190 | 32640/127 → 32640/127 |
| 32,768 | 1.667 → 0.195 | 1.668 → 0.192 | 24576/8192 → 32640/128 |
| 32,769 | 0.108 → 0.107 | 0.106 → 0.105 | 32768/1 → 32768/1 |
| 262,143 | 0.457 → 0.450 | 0.434 → 0.432 | 262016/127 → 262016/127 |
| 262,144 | 4.624 → 0.468 | 4.574 → 0.447 | 253952/8192 → 262016/128 |
| 262,145 | 0.344 → 0.348 | 0.336 → 0.330 | 262144/1 → 262144/1 |

| Original tokens | Cumulative append | Spark_05 base → Rehit, s | Spark_06 base → Rehit, s | Cached / new rows: base → Rehit |
|---:|---:|---:|---:|---|
| 32,768 | +128 | 0.188 → 0.224 | 0.183 → 0.218 | 32768/128 → 32640/256 |
| 32,768 | +256 | 0.187 → 0.198 | 0.184 → 0.195 | 32896/128 → 32768/256 |
| 32,768 | +384 | 0.172 → 0.214 | 0.172 → 0.204 | 33024/128 → 32896/256 |
| 262,144 | +128 | 0.462 → 0.516 | 0.449 → 0.487 | 262144/128 → 262016/256 |
| 262,144 | +256 | 0.458 → 0.487 | 0.440 → 0.465 | 262272/128 → 262144/256 |
| 262,144 | +384 | 0.461 → 0.487 | 0.443 → 0.464 | 262400/128 → 262272/256 |

| Spark_05 gate | v2.9.8 base | v2.9.9 RC (Rehit off) |
|---|---:|---:|
| Full decode, tok/s | 74.25 | 74.22 |
| Quality guard | 30/30 | 30/30 |
| Sanity + 240K needle | 11/11 + 1/1 | 11/11 + 1/1 |
| Agent failures / requests | 0 / 48 | 0 / 48 |
| Whole-session MemAvailable minimum, GiB | 4.53453 | 4.00521 |

Full greedy response hashes match **77/77** (73 measurements + four sentinels); captured sanity response bytes
match **10/10**. Hashes cover complete reasoning/content/tool names and arguments, excluding random tool-call IDs;
missing hashes fail analysis. Thinking, decode, long-context and c24/240K-needle stress have zero failures.
The stress needle is proven cold from actual cached/new/pending accounting. MM image checks pass **8/8**;
oversize input is refused and the API recovers. DSpark sanity passes **11/11**.
The full gate ran pristine v2.9.8 `426bc928f46a245212f72f2dfe776283b80307da` then RC on one Spark_05 boot,
unchanged `bench/full.sh`, default context 262144, memory fraction 0.88, SWA ratio 0.037, DFlash2, Rehit off.
Each startup had a discarded warm-up. The −0.04% full throughput difference is descriptive run variation.
Agent load: 24 agents, nominal 64K document inputs (about 72K actual tokens), two turns, max 2048 outputs, T=0.8.
The full gate disables API cache reporting: the legacy agent helper's cached-usage zeroes mean unknown usage,
not measured cache misses. The 3.5 GiB guard and two-second memory sampling cover startup, warm-up and all loads.
MM uses its existing 0.85 memory default; DSpark uses its existing 0.89 default, both at context 262144.
Source/environment pins and the Spark_05 container-event history are checked separately in the receipts.

| Raw matrix output identity | Spark_05 | Spark_06 |
|---|---:|---:|
| Cold | 72/72 | 72/72 |
| Unchanged schedule | 40/40 | 40/40 |
| Changed schedule | 40/64 | 40/64 |

Cold and unchanged-schedule mismatches now add qualification errors and produce a failing exit status.
Negative controls independently change both output classes and verify rejection. Changed-schedule differences
remain visible and prevent claims of universal greedy identity; there are 24 such divergences per box.

## CPU verification and provenance

The earlier pinned-image repository qualification completed **591 passed, 18 conditional skips**, with no unresolved
suite. The retained logs show setup retries: explicit `Optional` in the new rehit fixture, CUDA-driver access for an
existing capture-state query, and isolated Python startup for the existing prefill subprocess fixture. Those were
collected before the CPU/docs-only release finish; no new container or GPU run was used here.

The final local CPU-only rerun completed **568 passed, 41 conditional skips** across all 21 suites. Linux launcher tests skip on macOS and passed in the retained image run. Pillow was installed for image header
tests; prefill uses isolated Python startup. The existing phoist CPU tests need a CUDA capture-state query:
the local harness binds that query to `False` while all tensors stay on CPU. Production code is unchanged.
The initial local failure log and corrected retry log are retained. Local and pinned-image counts differ because
of the conditional Linux/CUDA/source-tree tests. Analyzer negative controls pass 8/8 checks: original/restored
receipts accepted, cold and unchanged mismatches rejected, changed and missing greedy hashes rejected.

The `protocol/` directory retains raw-token replay, gate/smoke analyzers and their negative controls. Run:

```bash
python3 protocol/analyze_matrix.py .
python3 protocol/test_analyze_matrix.py .
python3 protocol/analyze_gate.py .
python3 protocol/test_analyze_gate.py .
python3 protocol/analyze_smoke.py .
```

`Spark_05/matrix` and `Spark_06/matrix` contain only the first completed five-pair matrices; `Spark_05/gate` and
`Spark_05/smoke` contain the clean retained final-default gate and compatibility smokes. There is no Spark_06 gate
in the published evidence. `decision.json` fixes the evidence scope and off default. `source-audit.json` authenticates
both gate arms and defaults. `operational-audit.json` retains anonymous overlap counts and sample windows,
including the first-matrix historical overlap caveat. The Spark_05 gate and smoke windows have zero foreign
container overlap in the retained history. Original raw records and the excluded Spark_06 gate remain outside
the release repository. Replacement run data is excluded.

`development-rehit-audit/summary.json` is the earlier 192-state correctness audit, not a release-performance gate.
Production Python/JSON files match that implementation byte-for-byte; see `production-manifest.json`.
The launch script matches the default-off source measured by the clean gate. Earlier final-container/lock receipts
are historical at smoke completion; they do not describe the current drafter-owned machines. No current cleanup
or GPU census is claimed by this release finish.

Published receipts redact addresses, contact emails and machine paths. The publication manifest records original
and published file hashes; timings and counts are preserved. Response hashes were computed before redaction.
Only cache-accounting/hook lines of per-workload server logs are published; full engine logs remain private.
No code from the rejected upstream MoE ports ships. Their development receipts live in `../v299-upmoe-rejected/`.
