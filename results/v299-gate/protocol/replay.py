#!/usr/bin/env python3
"""Raw token-ID replay receipts; RigMark/SparkModelBench protocol, independent code."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import time
import urllib.request

URL = os.environ["INKLING_BENCH_URL"]
UNIT = "The repository contains a service, tests, documentation, and release notes. Each observation records behaviour, evidence, constraints, and the next action. "


def post(path, payload):
    req = urllib.request.Request(URL + path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)


def tokenize(text):
    with post("/tokenize", {"model": "inkling-2-mini", "prompt": text, "add_special_tokens": False}) as r:
        return json.load(r)["tokens"]


def request(tokens, salt, max_tokens, label, directory):
    payload = dict(model="inkling-2-mini", prompt=tokens, add_special_tokens=False,
                   max_tokens=max_tokens, ignore_eos=True, temperature=0, stream=True,
                   stream_options={"include_usage": True}, cache_salt=salt)
    http = urllib.request.Request(URL + "/v1/completions", json.dumps(payload).encode(),
                                  {"Content-Type": "application/json"})
    since = datetime.datetime.now(datetime.timezone.utc).isoformat()
    start = time.perf_counter()
    first = None
    output = []
    usage = None
    events = []
    with urllib.request.urlopen(http, timeout=600) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            data = json.loads(line[6:])
            if "error" in data:
                raise RuntimeError(data)
            now = time.perf_counter()
            for choice in data.get("choices", []):
                text = choice.get("text", "")
                if text:
                    first = now if first is None else first
                    output.append(text)
            if data.get("usage"):
                usage = data["usage"]
            events.append(data)
    end = time.perf_counter()
    if first is None or usage is None or usage["prompt_tokens"] != len(tokens):
        raise RuntimeError((label, first, usage))
    logs = subprocess.run(["docker", "logs", "--since", since, "inkling-2-mini"], capture_output=True, text=True, check=True)
    server = logs.stdout + logs.stderr
    (directory / (label + ".server.log")).write_text(server)
    (directory / (label + ".events.json")).write_text(json.dumps(events, ensure_ascii=False))
    rows = [(int(a), int(b)) for a, b in re.findall(r"#new-token:\s*(\d+),\s*#cached-token:\s*(\d+)", server)]
    result = dict(label=label, n=len(tokens), ttft_s=first-start, total_s=end-start,
                  usage=usage, server_prefills=rows, new=sum(a for a, b in rows),
                  cached=rows[0][1] if rows else None, since=since,
                  input_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                  salt_sha256=hashlib.sha256(salt.encode()).hexdigest(),
                  output="".join(output), output_sha256=hashlib.sha256("".join(output).encode()).hexdigest())
    print(json.dumps({k: result[k] for k in ("label", "n", "ttft_s", "cached", "new")}), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--lengths", default="32767,32768,32769,32895,32896,262143,262144,262145,262271,262272,32000,30000")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--outputs", type=int, default=8)
    p.add_argument("--replays", type=int, default=1, help="identical calls after each cold request (protocol default: one)")
    p.add_argument("--plan", help="JSON extra_lengths; default: OUT/request-plan.json when present")
    p.add_argument("--append", default="", help="extra raw tokens on a third call, same salt (agent-shaped shared prefix)")
    p.add_argument("--skip-replay", action="store_true", help="agent chain directly after cold prefill")
    a = p.parse_args()
    if a.replays < 1:
        p.error("--replays must be positive")
    directory = Path(a.out).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    lengths = list(map(int, a.lengths.split(",")))
    plan = Path(a.plan) if a.plan else directory / "request-plan.json"
    if plan.exists():
        extra_lengths = json.loads(plan.read_text())["extra_lengths"]
        if not isinstance(extra_lengths, list) or not all(type(n) is int and 0 < n <= 1048576 for n in extra_lengths):
            raise RuntimeError("invalid request-plan extra_lengths")
        lengths.extend(n for n in extra_lengths if n not in lengths)
        print(f"Using {plan}: lengths={lengths}", flush=True)
    unit = tokenize(UNIT)
    with (directory / "receipts.jsonl").open("a") as f:
        for n in lengths:
            for rep in range(a.reps):
                nonce = hashlib.sha256(f"rehit-v1:{n}:{rep}".encode()).hexdigest()[:32]
                prefix = tokenize(f"Unique cold-prefill nonce {nonce}.\n")
                tokens = (prefix + unit * ((n + len(unit)-1)//len(unit)))[:n]
                salt = secrets.token_hex(32)
                kinds = ["cold"] if a.skip_replay else ["cold", "replay"] + [f"replay{i}" for i in range(1, a.replays)]
                for kind in kinds:
                    row = request(tokens, salt, a.outputs, f"n{n}-r{rep}-{kind}", directory)
                    if kind == "cold" and row["cached"] != 0:
                        raise RuntimeError("salt isolation did not produce a cold request")
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                for extra in filter(None, a.append.split(",")):
                    k = int(extra)
                    extension = tokenize("\nTool result: the operation succeeded. Continue with the next action. ")
                    more = (extension * ((k + len(extension)-1)//len(extension)))[:k]
                    row = request(tokens + more, salt, a.outputs, f"n{n}-r{rep}-append{k}", directory)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
    # Outside all request timers, after the complete raw workload in this process.
    with urllib.request.urlopen(URL + "/get_server_info", timeout=60) as response:
        info = json.load(response)
    (directory / "server-info-after.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
