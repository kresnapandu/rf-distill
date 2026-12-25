"""INACTIVE - Claude API reference teacher (Claude Opus 5.6). Not part of the pipeline.

Every command spends money on the Claude API, so the script refuses to run unless
the owner has approved that specific run and passes --approved:

  python run_claude.py pilot --per_class 1 --approved   # synchronous, a few requests, cost estimate
  python run_claude.py submit --approved                # one Message Batch for all scenarios (50% price)
  python run_claude.py status --approved                # poll the saved batch
  python run_claude.py collect --approved               # download results -> data/teacher_raw.jsonl

Pilot result kept in claude_pilot.jsonl (12/12 correct, $0.29).

Credentials: ANTHROPIC_API_KEY from the environment; on Windows, falls back to the
user-level environment variable in the registry (set it there yourself; this
script never prints it).
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "teacher"))
import prompt  # noqa: E402

DATA = os.path.join(HERE, "..", "data")
BATCH_FILE = os.path.join(DATA, "teacher_batch.json")

# USD per 1M tokens, Claude Opus 5.6 standard rates (batch = 50% of these)
PRICE = {"input": 4.00, "cache_write": 5.00, "cache_read": 0.20, "output": 20.00}


def make_client():
    if not os.environ.get("ANTHROPIC_API_KEY") and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                os.environ["ANTHROPIC_API_KEY"] = winreg.QueryValueEx(k, "ANTHROPIC_API_KEY")[0]
        except FileNotFoundError:
            pass
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY not found (environment or user-level variable).")
    return anthropic.Anthropic()


def load_scenarios():
    recs = []
    for split in ("train", "test"):
        with open(os.path.join(DATA, f"scenarios_{split}.jsonl"), encoding="utf-8") as f:
            recs += [json.loads(line) for line in f]
    return recs


def usage_cost(u, batch=False):
    cost = (u.input_tokens * PRICE["input"]
            + (u.cache_creation_input_tokens or 0) * PRICE["cache_write"]
            + (u.cache_read_input_tokens or 0) * PRICE["cache_read"]
            + u.output_tokens * PRICE["output"]) / 1e6
    return cost * (0.5 if batch else 1.0)


def parse_message(msg):
    """Return (answer_dict or None, problem string or None)."""
    if msg.stop_reason != "end_turn":
        return None, f"stop_reason={msg.stop_reason}"
    text = next((b.text for b in reversed(msg.content) if b.type == "text"), "")
    try:
        return json.loads(text), None
    except json.JSONDecodeError as e:
        return None, f"bad_json: {e}"


def check(answer, label):
    rc_ok = answer["root_cause"] == label["root_cause"]
    got = sorted(f"{i['type']}:{i['field']}" for i in answer["data_quality"]["issues"])
    flags_ok = got == sorted(label["data_quality_flags"])
    return rc_ok, flags_ok


# ---------------------------------------------------------------- commands
def cmd_pilot(a):
    client = make_client()
    rng = random.Random(a.seed)
    by_cls = defaultdict(list)
    for r in load_scenarios():
        if r["split"] == "train":
            by_cls[r["label"]["root_cause"]].append(r)
    picks = []
    for cls, rs in by_cls.items():
        noisy = [r for r in rs if r["label"]["data_quality_flags"]]
        pool = rng.sample(rs, a.per_class)
        if noisy and a.per_class >= 1:
            pool[0] = rng.choice(noisy) if rng.random() < 0.5 else pool[0]
        picks += pool

    out = os.path.join(HERE, "claude_pilot.jsonl")
    tot_cost, tot_out, n_rc, n_fl, n_ok = 0.0, 0, 0, 0, 0
    with open(out, "w", encoding="utf-8") as f:
        for r in picks:
            msg = client.messages.create(**prompt.request_params(r["snapshot"]))
            u = msg.usage
            cost = usage_cost(u)
            tot_cost += cost
            tot_out += u.output_tokens
            ans, problem = parse_message(msg)
            rc_ok = fl_ok = False
            if ans:
                rc_ok, fl_ok = check(ans, r["label"])
                n_ok += 1
            n_rc += rc_ok
            n_fl += fl_ok
            print(f"{r['id']} {r['label']['root_cause']:22s} -> "
                  f"{(ans or {}).get('root_cause', problem):22s} rc={'OK' if rc_ok else 'X'} "
                  f"flags={'OK' if fl_ok else 'X'} out_tok={u.output_tokens} "
                  f"cache_r={u.cache_read_input_tokens} ${cost:.4f}")
            f.write(json.dumps({"id": r["id"], "label": r["label"], "answer": ans, "problem": problem,
                                "usage": u.model_dump()}, ensure_ascii=False) + "\n")
    n = len(picks)
    n_all = len(load_scenarios())
    print(f"\npilot {n} req | valid JSON {n_ok}/{n} | root_cause {n_rc}/{n} | flags {n_fl}/{n}")
    print(f"pilot cost ${tot_cost:.3f} (sync) | mean output {tot_out / n:.0f} tok")
    print(f"estimate for {n_all} via batch (50%): ~${tot_cost / n * n_all * 0.5:.0f}")
    print("saved", os.path.abspath(out))


def cmd_submit(a):
    if os.path.exists(BATCH_FILE) and not a.force:
        sys.exit(f"batch already submitted: {BATCH_FILE} (use --force to submit again)")
    client = make_client()
    recs = load_scenarios()
    if a.limit:
        recs = recs[: a.limit]
    reqs = [Request(custom_id=r["id"], params=MessageCreateParamsNonStreaming(**prompt.request_params(r["snapshot"])))
            for r in recs]
    batch = client.messages.batches.create(requests=reqs)
    with open(BATCH_FILE, "w") as f:
        json.dump({"batch_id": batch.id, "n": len(reqs), "model": prompt.MODEL,
                   "created": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)
    print(f"submitted batch {batch.id} with {len(reqs)} requests; status {batch.processing_status}")


def cmd_status(a):
    client = make_client()
    bid = json.load(open(BATCH_FILE))["batch_id"]
    b = client.messages.batches.retrieve(bid)
    c = b.request_counts
    print(f"{bid}: {b.processing_status} | processing {c.processing} succeeded {c.succeeded} "
          f"errored {c.errored} canceled {c.canceled} expired {c.expired}")


def cmd_collect(a):
    client = make_client()
    bid = json.load(open(BATCH_FILE))["batch_id"]
    b = client.messages.batches.retrieve(bid)
    if b.processing_status != "ended":
        sys.exit(f"batch not finished yet: {b.processing_status}")
    labels = {r["id"]: r for r in load_scenarios()}
    out = os.path.join(DATA, "teacher_raw.jsonl")
    stats, cost = Counter(), 0.0
    with open(out, "w", encoding="utf-8") as f:
        for res in client.messages.batches.results(bid):
            rec = labels[res.custom_id]
            row = {"id": res.custom_id, "split": rec["split"], "label": rec["label"],
                   "answer": None, "problem": None, "usage": None}
            if res.result.type == "succeeded":
                msg = res.result.message
                row["usage"] = msg.usage.model_dump()
                cost += usage_cost(msg.usage, batch=True)
                row["answer"], row["problem"] = parse_message(msg)
                if row["answer"]:
                    rc_ok, fl_ok = check(row["answer"], rec["label"])
                    stats["valid"] += 1
                    stats["rc_ok"] += rc_ok
                    stats["both_ok"] += rc_ok and fl_ok
            else:
                row["problem"] = res.result.type
                stats[res.result.type] += 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(dict(stats), f"| cost ~${cost:.2f}")
    print("saved", os.path.abspath(out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pilot"); p.add_argument("--per_class", type=int, default=1); p.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("submit"); s.add_argument("--limit", type=int, default=0); s.add_argument("--force", action="store_true")
    st = sub.add_parser("status")
    co = sub.add_parser("collect")
    for x in (p, s, st, co):
        x.add_argument("--approved", action="store_true",
                       help="owner approved this specific paid run")
    a = ap.parse_args()
    if not a.approved:
        sys.exit("INACTIVE: Claude API runs need the owner's explicit approval for this run (--approved).")
    {"pilot": cmd_pilot, "submit": cmd_submit, "status": cmd_status, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    main()
