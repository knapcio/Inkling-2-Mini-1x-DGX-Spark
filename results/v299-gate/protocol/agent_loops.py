#!/usr/bin/env python3
"""ag64.py: N concurrent agents with long distinct contexts, then a second turn on the same contexts (prefix hits),
plus the same two rounds with short contexts as the reference. Thinking on (template default effort), T 0.8,
max_tokens fixed, streamed. Writes one JSON with per-request records and per-phase summaries; samples
MemAvailable every second while it runs.

Per phase:
  aggregate decode tok/s = all completion tokens / (last token time - first token time over the phase)
  aggregate wall tok/s   = all completion tokens / phase wall time (prefill included)
  per-agent decode tok/s = (tokens - 1) / (last - first token) of that request
"""
import argparse
import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.request

FOLLOW_UP = "Thanks. Now list the three facts from the document that mattered most for your answer, one line each."


def stream(url, model, messages, max_tokens, temperature, seed, timeout):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "seed": seed, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    first = last = None
    usage, finish, err, text = {}, None, None, []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                ch = json.loads(line[5:])
                for c in ch.get("choices") or []:
                    d = c.get("delta") or {}
                    if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                        now = time.monotonic()
                        first = first or now
                        last = now
                    if d.get("content"):
                        text.append(d["content"])
                    finish = c.get("finish_reason") or finish
                usage = ch.get("usage") or usage
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    n = usage.get("completion_tokens") or 0
    return {"t_start": t0, "t_first": first, "t_last": last, "tokens": n, "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "finish": finish, "error": err, "ttft_s": (first - t0) if first else None,
            "decode_tok_s": (n - 1) / (last - first) if first and last and last > first and n > 1 else None,
            "answer": "".join(text)}


def phase(a, convs, tag, seed0):
    out = [None] * len(convs)
    t0 = time.monotonic()

    def run(i):
        out[i] = stream(a.url, a.model, convs[i], a.max_tokens, a.temperature, seed0 + i, a.timeout)
    th = [threading.Thread(target=run, args=(i,)) for i in range(len(convs))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    wall = time.monotonic() - t0
    ok = [r for r in out if not r["error"] and r["finish"]]
    firsts = [r["t_first"] for r in ok if r["t_first"]]
    lasts = [r["t_last"] for r in ok if r["t_last"]]
    tot = sum(r["tokens"] for r in ok)
    ttft = sorted(r["ttft_s"] for r in ok if r["ttft_s"] is not None)
    dec = sorted(r["decode_tok_s"] for r in ok if r["decode_tok_s"])

    def q(v, p):
        return round(v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))], 3) if v else None
    summ = {"phase": tag, "requests": len(out), "failed": len(out) - len(ok), "wall_s": round(wall, 1),
            "completion_tokens": tot,
            "prompt_tokens_median": statistics.median([r["prompt_tokens"] for r in ok if r["prompt_tokens"]] or [0]),
            "cached_tokens_median": statistics.median([r["cached_tokens"] or 0 for r in ok] or [0]),
            "aggregate_decode_tok_s": round(tot / (max(lasts) - min(firsts)), 1) if firsts and lasts else None,
            "aggregate_wall_tok_s": round(tot / wall, 1),
            "per_agent_decode_tok_s": {"min": q(dec, 0), "median": q(dec, 0.5), "max": q(dec, 1)},
            "ttft_s": {"min": q(ttft, 0), "p50": q(ttft, 0.5), "p90": q(ttft, 0.9), "max": q(ttft, 1)},
            "length_finishes": sum(r["finish"] == "length" for r in ok)}
    print(json.dumps(summ), flush=True)
    for r in out:
        r["phase"] = tag
    return summ, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("INKLING_BENCH_URL"), required="INKLING_BENCH_URL" not in os.environ)
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--agents", type=int, default=24)
    ap.add_argument("--long-tokens", type=int, default=64000)
    ap.add_argument("--short-tokens", type=int, default=1000)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--cpt", type=float, default=3.275)
    ap.add_argument("--speedbench", default=os.path.expanduser("~/inkling/repo/speedbench"))
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--out", required=True)
    ap.add_argument("--turns", type=int, default=2, help="turns per conversation (>= 2); each later turn appends the answer and FOLLOW_UP")
    ap.add_argument("--phases", default="short,long", help="which context sizes to run, comma list of short,long")
    a = ap.parse_args()
    sys.path.insert(0, a.speedbench)
    from speedbench import longdoc  # noqa: E402

    mem, stop = [], threading.Event()

    def sampler():
        while not stop.is_set():
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        mem.append((time.time(), int(line.split()[1]) / 1048576))
            stop.wait(1.0)
    st = threading.Thread(target=sampler, daemon=True)
    st.start()

    def convs_for(n_tokens, base_seed):
        cs = []
        for i in range(a.agents):
            q = longdoc.QUESTIONS[i % len(longdoc.QUESTIONS)]
            doc = longdoc.document(max(200, int(n_tokens * a.cpt) - len(q) - 16), seed=base_seed + i,
                                   salt="ag64-%d-%d" % (n_tokens, i))
            cs.append(longdoc.messages(doc, q))
        return cs

    res = {"agents": a.agents, "long_tokens": a.long_tokens, "short_tokens": a.short_tokens,
           "max_tokens": a.max_tokens, "temperature": a.temperature, "effort": "template default (high)",
           "phases": [], "records": []}
    wanted = [p.strip() for p in a.phases.split(",") if p.strip()]
    for size, tag in ((a.short_tokens, "short"), (a.long_tokens, "long")):
        if tag not in wanted:
            continue
        convs = convs_for(size, 1000 if tag == "short" else 5000)
        s1, r1 = phase(a, convs, tag + "-cold", 100)
        res["phases"].append(s1)
        prev = r1
        for r in r1:
            res["records"].append({k: v for k, v in r.items() if k != "answer"})
        for t in range(2, max(2, a.turns) + 1):
            convs = [c + [{"role": "assistant", "content": r["answer"] or "(no answer)"},
                          {"role": "user", "content": FOLLOW_UP}] for c, r in zip(convs, prev)]
            st_, rt = phase(a, convs, tag + "-turn%d" % t, 100 * t)
            res["phases"].append(st_)
            for r in rt:
                res["records"].append({k: v for k, v in r.items() if k != "answer"})
            prev = rt
    res["mem_series"] = [(round(t_, 1), round(v, 2)) for t_, v in mem[::10]]
    stop.set()
    res["mem_available_min_gib"] = round(min(v for _, v in mem), 2) if mem else None
    with open(os.path.join(a.out, "ag64.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"mem_available_min_gib": res["mem_available_min_gib"]}), flush=True)


if __name__ == "__main__":
    main()
