"""The 46 CalibAll DROID runs (bench_droid.sh: <runs>/droid_<k>_<tag>/result.json) -> one results.json for UniHeC
tools/research/eval_droid_reprojection.py.

Row per pair: scene = meta name, trial 0, method caliball, failed (no result.json or a non-finite estimate),
per_view [{views 1, rot_deg, centre_mm}] of the refined w2c vs meta T_gt, w2c, frames = meta frames,
seconds = the runner's wall time (<runs>/times.tsv: k seconds exit), else result.json seconds.total.

    python3 unihec_adapter/collect_droid.py --pairs /data0/.../droid_baselines --runs /data0/.../caliball/bench_droid \
        --out /data0/.../caliball/bench_droid/results.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def errors(W, W_gt):
    dR = W[:3, :3] @ W_gt[:3, :3].T
    rot = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
    c, c_gt = -W[:3, :3].T @ W[:3, 3], -W_gt[:3, :3].T @ W_gt[:3, 3]
    return float(rot), float(np.linalg.norm(c - c_gt) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--tag", default="auto")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    times = {}
    tf = a.runs / "times.tsv"
    if tf.exists():
        for line in tf.read_text().split("\n"):
            if line.strip():
                k, s, *_ = line.split()
                times[int(k)] = float(s)
    rows = []
    for d in sorted(p for p in a.pairs.iterdir() if (p / "meta.json").exists()):
        meta = json.loads((d / "meta.json").read_text())
        k = int(d.name)
        W_gt = np.asarray(meta["T_gt"], np.float64)
        rf = a.runs / f"droid_{k:02d}_{a.tag}" / "result.json"
        row = dict(scene=meta["name"], trial=0, method="caliball", failed=True, per_view=[], w2c=[],
                   frames=meta["frames"], seconds=times.get(k))
        if rf.exists():
            r = json.loads(rf.read_text())
            W = np.asarray(r["w2c_refined"], np.float64)
            if row["seconds"] is None:
                row["seconds"] = r["seconds"]["total"]
            if np.isfinite(W).all():
                rot, cen = errors(W, W_gt)
                row.update(failed=False, per_view=[dict(views=1, rot_deg=rot, centre_mm=cen)], w2c=W.tolist())
        rows.append(row)
        pv = row["per_view"]
        err = "FAILED" if row["failed"] else "%7.2f deg %8.1f mm" % (pv[0]["rot_deg"], pv[0]["centre_mm"])
        print(f"{k:02d} {err}  {row['seconds']}")
    out = {"config": {"joint_offsets": False}, "pipeline": {"joints": {"joints": []}}, "rows": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    ok = [r for r in rows if not r["failed"]]
    sr = [r for r in ok if r["per_view"][0]["rot_deg"] < 2 and r["per_view"][0]["centre_mm"] < 20]
    print(f"{len(rows)} pairs, {len(ok)} estimates, SR(2 deg, 20 mm) {len(sr)}/{len(rows)}")


if __name__ == "__main__":
    main()
