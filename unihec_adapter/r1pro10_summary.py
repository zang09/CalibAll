"""CalibAll on the R1 Pro head camera, scenes 0-9 (r1pro10.sh): per scene the refined error (result.json "refined"), and per
setting SR (rot < 1 deg and centre < 10 mm; no result.json = no estimate = failure), medians over the successes and over
all cameras (no estimate = inf).   python3 r1pro10_summary.py [bench dir] [out json]"""
import json, sys
from pathlib import Path
from statistics import median

B = Path(sys.argv[1] if len(sys.argv) > 1 else "/data0/haebeom/RSS27/caliball/bench")
out = Path(sys.argv[2]) if len(sys.argv) > 2 else B / "r1pro10_summary.json"
INF = float("inf")
res = {}
for tag, name in (("auto", lambda s: "r1pro_s0_head_auto_d405" if s == 0 else f"r1pro_s{s}_head_auto"),
                  ("auto_m5", lambda s: f"r1pro_s{s}_head_auto_m5")):
    rows = []
    for s in range(10):
        f = B / name(s) / "result.json"
        row = dict(scene=s, name=name(s), rot_deg=INF, centre_mm=INF)
        if f.exists():
            d = json.loads(f.read_text())
            row.update(status="ok", rot_deg=d["refined"]["rot_deg"], centre_mm=d["refined"]["centre_mm"], coarse=d["coarse"],
                       tracking_point_err_px=d["tracking_point_err_px"], mask_iou=d["mask_iou"], mask_frames=d["mask_frames"],
                       frames_used=d["frames_used"], seconds=d["seconds"])
            row["success"] = bool(row["rot_deg"] < 1 and row["centre_mm"] < 10)
        else:
            lg = B / f"{name(s)}.log"
            tail = [l for l in lg.read_text(errors="replace").splitlines() if l.strip()][-1][:200] if lg.exists() else "not run"
            row.update(status="no estimate", success=False, log_tail=tail)
        rows.append(row)
    ok = [r for r in rows if r["success"]]; est = [r for r in rows if r["status"] == "ok"]
    res[tag] = dict(per_camera=rows, summary=dict(
        n=len(rows), no_estimate=len(rows) - len(est), success=len(ok), SR=len(ok) / len(rows),
        rot_median_success=median(r["rot_deg"] for r in ok) if ok else None,
        centre_median_success=median(r["centre_mm"] for r in ok) if ok else None,
        rot_median_all=median(r["rot_deg"] for r in rows), centre_median_all=median(r["centre_mm"] for r in rows),
        coarse_rot_median=median(r["coarse"]["rot_deg"] for r in est) if est else None,
        tracking_point_err_px_median=median(r["tracking_point_err_px"] for r in est) if est else None,
        mask_iou_mean=sum(sum(r["mask_iou"]) / len(r["mask_iou"]) for r in est) / len(est) if est else None,
        total_seconds_mean=sum(r["seconds"]["total"] for r in est) / len(est) if est else None,
        pipeline_seconds_mean=sum(r["seconds"]["pipeline"] for r in est) / len(est) if est else None))
    print(f"== {tag}")
    for r in rows:
        if r["status"] == "ok":
            print(f"s{r['scene']} refined {r['rot_deg']:8.3f} deg {r['centre_mm']:8.1f} mm {'OK' if r['success'] else 'x '} | coarse {r['coarse']['rot_deg']:7.2f} deg "
                  f"{r['coarse']['centre_mm']:7.1f} mm | point {r['tracking_point_err_px']:6.1f} px off | mask IoU {min(r['mask_iou']):.2f}-{max(r['mask_iou']):.2f} | {r['seconds']['total']:.0f} s")
        else:
            print(f"s{r['scene']} no estimate: {r['log_tail']}")
    print(json.dumps(res[tag]["summary"], indent=1))
out.write_text(json.dumps(res, indent=1))
