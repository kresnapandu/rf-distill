"""Check that every label is recoverable from the (possibly noisy) input.

For each record: detect_quality_issues(snapshot) must find exactly the injected
flags, and label(cleaned snapshot) must equal the stored root cause.
Also prints per-class medians of key KPIs as a sanity view.
"""
import json
import os
import statistics as st
import sys
from collections import defaultdict

import rules

data = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "data")
bad_label, bad_flag, n = [], [], 0
vals = defaultdict(lambda: defaultdict(list))
for split in ("train", "test"):
    with open(os.path.join(data, f"scenarios_{split}.jsonl"), encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            n += 1
            cleaned, flags = rules.detect_quality_issues(rec["snapshot"])
            want = rec["label"]
            if sorted(flags) != sorted(want["data_quality_flags"]):
                bad_flag.append((rec["id"], flags, want["data_quality_flags"]))
            got = rules.label(cleaned)
            if got != want["root_cause"]:
                bad_label.append((rec["id"], got, want["root_cause"]))
            k = cleaned["kpi"]
            for key in ("rsrp_avg_dbm", "sinr_avg_db", "prb_dl_util_pct", "dl_thr_user_mbps", "rrc_user"):
                if k[key] is not None:
                    vals[want["root_cause"]][key].append(k[key])

print(f"records {n} | label mismatches {len(bad_label)} | flag mismatches {len(bad_flag)}")
for x in (bad_label + bad_flag)[:10]:
    print("  ", x)
print(f"\n{'median per class':24s} {'rsrp':>7s} {'sinr':>6s} {'prb':>6s} {'thr':>6s} {'users':>6s}")
for c in rules.CLASSES:
    v = vals[c]
    print(f"{c:24s} " + " ".join(f"{st.median(v[k]):6.1f}" for k in
          ("rsrp_avg_dbm", "sinr_avg_db", "prb_dl_util_pct", "dl_thr_user_mbps", "rrc_user")))
sys.exit(1 if bad_label or bad_flag else 0)
