"""CalibAll's robot model rendered (its own nvdiffrast RBSolver) at the TRUE camera vs the scene server's robot mask.

Per model and frame: IoU, and the boundary distance (px): mean / 95th percentile of the symmetric distance between the
two masks' contours.  Also the IoU of the gripper region alone (true mask pixels within --grip-radius px of the true
panda_link8 projection ... the TCP projection's box), where the models differ.

    python unihec_adapter/validate_model.py --gt /data0/.../panda_bench_cam0_gt.npz --out /data0/.../validate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent

MODELS = {"franka_robotiq (upstream default)": ("franka_robotiq", {}),
          "franka_robotiq yaw45": ("franka_robotiq", {"gripper_mount_yaw_deg": 45.0}),
          "franka_robotiq_unihec (matched)": ("franka_robotiq_unihec", {})}
R1PRO = {"r1pro_unihec": ("r1pro_unihec", {})}


def contour_dist(a, b):
    def edge(m):
        m = m.astype(np.uint8)
        return (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0
    ea, eb = edge(a), edge(b)
    if not ea.any() or not eb.any():
        return float("nan"), float("nan")
    da = cv2.distanceTransform((~ea).astype(np.uint8), cv2.DIST_L2, 5)
    db = cv2.distanceTransform((~eb).astype(np.uint8), cv2.DIST_L2, 5)
    d = np.r_[db[ea], da[eb]]
    return float(d.mean()), float(np.percentile(d, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--frames", default="0,25,50,75,99")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--robot", default="panda", choices=["panda", "r1pro"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from caliball.robots import build_robot
    from caliball.algorithms.rendering_optimizer import RBSolver

    g = np.load(a.gt)
    W, K = g["w2c"], g["K"]
    T, H, Wd = g["mask_shape"]
    gm = np.unpackbits(g["masks"], axis=-1)[..., :Wd].reshape(T, H, Wd).astype(bool)
    frames = [int(f) for f in a.frames.split(",")]
    Kt = torch.as_tensor(K, dtype=torch.float32, device="cuda")
    res = {}
    for label, (rt, kw) in (MODELS if a.robot == "panda" else R1PRO).items():
        robot = build_robot(rt, **kw)
        solver = RBSolver([str(ROOT / p) for p in robot.MESH_PATHS], H, Wd, W, device="cuda").cuda().eval()
        rows = []
        for fi in frames:
            q = np.r_[g["q"][fi], 0.0] if a.robot == "panda" else g["q"][fi]
            lp = torch.as_tensor(robot.fkine_all(q), dtype=torch.float32, device="cuda")
            with torch.no_grad():
                out, _ = solver.forward({"global_step": 0, "mask": torch.zeros((1, H, Wd), device="cuda"),
                                         "link_poses": lp, "K": Kt[None]})
            m = out["rendered_masks"][0].cpu().numpy() > 0.5
            t = gm[fi]
            # gripper region: the box around the true projections of panda_link8 and the 2F-85 (link8 + 0.16 m along z);
            # R1 Pro: the boxes of both grippers (the model's gripper links, exact by the IoU)
            if a.robot == "r1pro":
                Tg = robot._fkine_tcp_raw(q)
                P = np.concatenate([np.stack([T_ @ np.r_[0, 0, z, 1.0] for z in np.linspace(-0.05, 0.15, 10)]) for T_ in Tg])[:, :3]
            else:
                P = np.stack([g["link8"][fi] @ np.r_[0, 0, z, 1.0] for z in np.linspace(-0.02, 0.17, 20)])[:, :3]
            pc = P @ W[:3, :3].T + W[:3, 3]
            uv = pc[:, :2] / pc[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]
            pad = 90
            x0, y0 = np.clip(uv.min(0) - pad, 0, [Wd, H]).astype(int)
            x1, y1 = np.clip(uv.max(0) + pad, 0, [Wd, H]).astype(int)
            mb, tb = m[y0:y1, x0:x1], t[y0:y1, x0:x1]
            iou = (m & t).sum() / max((m | t).sum(), 1)
            iou_g = (mb & tb).sum() / max((mb | tb).sum(), 1)
            dm, d95 = contour_dist(m, t)
            rows.append(dict(frame=fi, iou=float(iou), iou_gripper_box=float(iou_g), bd_mean_px=dm, bd_p95_px=d95))
            vis = np.zeros((H, Wd, 3), np.uint8)
            vis[t & ~m] = (0, 0, 255); vis[m & ~t] = (255, 0, 0); vis[m & t] = (180, 180, 180)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.imwrite(str(a.out / f"{rt}{'_yaw45' if kw else ''}_f{fi:03d}.png"), vis)
        res[label] = dict(rows=rows, **{k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "frame"})
        print(f"{label:36s} IoU {res[label]['iou']:.4f} | gripper-box IoU {res[label]['iou_gripper_box']:.4f} | "
              f"boundary mean {res[label]['bd_mean_px']:.2f} px, p95 {res[label]['bd_p95_px']:.2f} px", flush=True)
        del solver
        torch.cuda.empty_cache()
    (a.out / "validate.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
