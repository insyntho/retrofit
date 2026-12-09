"""Merge everyone's label files into one table.

    python human-battery/merge_labels.py ~/Downloads/hb_*.json > all_labels.json

The app downloads one JSON per graph (format "human-battery-label"): the true curve and its
generating params, the dots, the string, and the labeller's rulers + blue/red segments. Each
curve is also reproducible from its `seed` (generator version in `generator`). Calibration
curves (calibration: true) are the same 10 for everyone, so they measure agreement.
"Export all" files (format "human-battery-index") only hold seeds + marks; they're merged too.
Same person + same curve: the latest label wins. Different people are all kept.
"""

import json
import sys

out: dict[tuple[str, str], dict] = {}
for path in sys.argv[1:]:
    data = json.load(open(path))
    recs = data["labels"] if "labels" in data else [data]
    for rec in recs:
        rec.setdefault("labeler", data.get("labeler", "anon"))
        k = (rec["labeler"], rec["curve_id"])
        # a full per-graph record beats an index entry for the same curve
        better = "true_curve" in rec and "true_curve" not in out.get(k, {})
        if k not in out or better or ("true_curve" in rec) == ("true_curve" in out[k]) and rec["ts"] > out[k]["ts"]:
            out[k] = rec
rows = sorted(out.values(), key=lambda r: (not r.get("calibration", False), r["curve_id"], r["labeler"]))
json.dump({"format": "human-battery-merged", "n": len(rows), "labels": rows}, sys.stdout)
