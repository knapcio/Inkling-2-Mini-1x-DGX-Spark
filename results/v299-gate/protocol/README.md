# v2.9.9 qualification protocol

`replay.py` is the independently written raw-token harness used in the replay matrix. Set `INKLING_BENCH_URL`
to the local endpoint before running the helpers. The published helper replaces the qualification copy's literal endpoint
with that environment input; request construction, timing and accounting are unchanged.

For each arm, start the released launcher with `REHIT=0` or `REHIT=1`, context 270336, maximum total tokens
1330432 and cache reporting enabled. Hold the GPU lock, wait for the API, and discard `bench/screen.sh warm`.
The context increase selects the launcher's existing 0.85 memory fraction. Keep the image, model, all other
levers and pool sizes matched. Record boot IDs and MemAvailable; enforce the 3.5 GiB guard. Stop the server
and release the lock after each arm.

Run raw replay with lengths `30000,32767,32768,32769,262143,262144,262145`, eight outputs, and the required
sample count. Run the separate direct append chain with lengths `32768,262144`, `--skip-replay`, and
`--append 128,256,384`. The append values are cumulative from the original prompt: each later call adds
128 more tokens to the preceding call, without inserting a generated answer or an exact replay.
Every cold pair has a fresh salt; the replay and its cold request share that salt. Tokenization and JSON encoding
are outside TTFT. Receipts retain actual server-log cached/new rows, usage, complete outputs and original hashes.

Five paired server starts run base/rehit on Spark_05 and rehit/base on Spark_06. Each
startup contributes 3, 2, 1, 1 and 1 samples respectively: eight samples per arm and cell. These are the first completed matrices, before Spark_06 requalification. Historical unrelated CPU-container overlap is disclosed in the release provenance; small deltas are descriptive.
`analyze_matrix.py` checks paired inputs, cache accounting, output identity and sample counts, then reports
median TTFT and bootstrap intervals over paired startup means. The bootstrap has only five startup pairs per box;
retain the complete samples when interpreting noise.

For the final-default gate, run unchanged `bench/full.sh` on the pristine v2.9.8 tree and RC, with a discarded
screen warm-up after every start. The retained order is base/RC on Spark_05. The Spark_06 gate was superseded after foreign-container overlap and is excluded. Gate and smoke analyzers default to Spark_05 only; the matrix analyzer checks both boxes. Then use
`sanity_capture.py bench/sanity.py all --tokens 120000 --out OUT/identity-sanity.json` for full greedy bytes;
`agent_loops.py --agents 24 --long-tokens 64000 --phases long --turns 2 --speedbench speedbench --out OUT`
for the documented agent workload; and thinking c24 (48 × 2048) alongside a cold 240K needle for memory stress.
Run image checks with `MM=1` and sanity with `SPEC=dspark` in separate locked sessions, each with a discarded
warm-up and guaranteed shutdown. `analyze_gate.py` validates result fields directly. It compares speedbench full-response hashes over
reasoning/content/tool arguments (excluding random tool IDs), and the complete captured sanity responses. Missing
hashes fail qualification; the unchanged full harness does not use `--keep-text`.

Published receipts redact addresses, emails and machine paths. Original hashes identify the unredacted files;
text hashes inside request receipts refer to the original output bytes. Timings and counts are unchanged.
The release's identity check uses original text or full-response hashes computed before publication redaction. Source-file and
publication hashes are retained in `PUBLISH-MANIFEST.json`.

`test_analyze_matrix.py RECEIPT_ROOT` is a negative-control check: it accepts the retained receipts,
mutates a cold output and an unchanged-schedule output separately, verifies that each fails qualification,
and accepts the restored receipts. Changed-schedule differences remain explicit F-class measurements.
This sequential replay qualification does not replace concurrent eligible replay, eviction, flush/reuse,
SWA-boundary or first-divergence-logit tests; those remain follow-up work for the opt-in feature.

`cold_stress_proof.py GATE_DIRECTORY` reads retained engine logs before publication and checks the concurrent
needle's actual first prefill chunk: new + cached + pending equals the needle's input length, with cached zero.
The published `cold-stress-proof.json` preserves that exact accounting line; full engine logs remain outside the
release tree to avoid publishing unrelated request and machine data.

`test_analyze_gate.py RECEIPT_ROOT` accepts the final gate, rejects a changed full-response hash and a missing
hash, then accepts the restored data. It prevents missing optional text fields from turning into a false identity pass.

The full gate leaves API cache reporting disabled. The legacy agent helper coerces missing cached-usage values
to zero in `cached_tokens_median`; those zeroes mean unknown usage, not measured misses or a hit-rate.
The cold and second-turn TTFT measurements remain direct. The separate replay matrix enables cache reporting
and validates its usage against actual engine-log cached/new rows.

For each paired startup, use `REPS=3` in block 1, `REPS=2` in block 2 and `REPS=1` in blocks 3–5:

```bash
python3 replay.py --out OUT/replay --lengths 30000,32767,32768,32769,262143,262144,262145 --reps "$REPS" --outputs 8
python3 replay.py --out OUT/chain --lengths 32768,262144 --reps "$REPS" --outputs 8 --skip-replay --append 128,256,384
```
