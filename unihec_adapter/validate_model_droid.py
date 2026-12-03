"""CalibAll's Panda + 2F-85 models rendered at the DROID reference camera (meta T_gt) on real DROID frames.

No true robot mask on DROID: the reference is SAM3's "robotic arm" mask (CalibAll's own auto mask).  Per model and
frame: IoU with it over the whole image and inside a box around the gripper (the projections of panda_link8 + 0..0.17 m
along its z).  Overlays (model contour red, SAM3 contour green) are written for inspection.

    python unihec_adapter/validate_model_droid.py --dataset /data0/.../data_droid/droid_00 \
        --gt /data0/.../data_droid/droid_00_gt.npz --out /data0/.../validate_droid/00
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "sam3"))

MODELS = {"franka_robotiq (upstream DROID)": ("franka_robotiq", {}),
          "franka_robotiq yaw45": ("franka_robotiq", {"gripper_mount_yaw_deg": 45.0}),
          "franka_robotiq_unihec (UniHeC DROID URDF)": ("franka_robotiq_unihec", {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--frames", default="0,60,120,180")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from omegaconf import OmegaConf
    from caliball.robots import build_robot
    from caliball.algorithms.rendering_optimizer import RBSolver
    from caliball.dataset.lerobot_dataset import LeRobotDataset
    from caliball.dataset.state_processors import SliceProcessor
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    g = np.load(a.gt)
    W, K, cam = g["w2c"], g["K"], str(g["camera"])
    T, H, Wd = g["mask_shape"]
    ep = LeRobotDataset(str(a.dataset), state_keys="observation.state", state_processor=SliceProcessor(stop=8),
                        episodes=[0])[0]
    video, states = ep["videos"][cam], ep["states"]
    frames = [min(int(f), len(video) - 1) for f in a.frames.split(",")]

    cfg = OmegaConf.load(str(ROOT / "src/caliball/config/models.yaml"))
    sam = build_sam3_image_model(bpe_path=str(ROOT / cfg.bpe_path), checkpoint_path=str(ROOT / cfg.ckpt_path),
                                 device="cuda", enable_inst_interactivity=True)
    proc = Sam3Processor(sam, device="cuda")
    ref = {}
    for fi in frames:
        out = proc.set_text_prompt(state=proc.set_image(Image.fromarray(video[fi])), prompt="robotic arm")
        m = out["masks"][0] if len(out["masks"]) else np.zeros((H, Wd))
        ref[fi] = np.asarray(m.cpu().numpy() if hasattr(m, "cpu") else m).squeeze() > 0
    del sam, proc
    torch.cuda.empty_cache()

    Kt = torch.as_tensor(K, dtype=torch.float32, device="cuda")
    l8m = build_robot("franka_robotiq")
    res = {}
    for label, (rt, kw) in MODELS.items():
        robot = build_robot(rt, **kw)
        solver = RBSolver([str(ROOT / p) for p in robot.MESH_PATHS], H, Wd, W, device="cuda").cuda().eval()
        rows = []
        for fi in frames:
            q = np.asarray(states[fi], np.float64)
            lp = torch.as_tensor(robot.fkine_all(q), dtype=torch.float32, device="cuda")
            with torch.no_grad():
                o, _ = solver.forward({"global_step": 0, "mask": torch.zeros((1, H, Wd), device="cuda"),
                                       "link_poses": lp, "K": Kt[None]})
            m = o["rendered_masks"][0].cpu().numpy() > 0.5
            t = ref[fi]
            l8 = l8m.fkine_flange(q)[0]
            P = np.stack([l8 @ np.r_[0, 0, z, 1.0] for z in np.linspace(-0.02, 0.17, 20)])[:, :3]
            pc = P @ W[:3, :3].T + W[:3, 3]
            uv = pc[:, :2] / pc[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]
            pad = 45
            x0, y0 = np.clip(uv.min(0) - pad, 0, [Wd, H]).astype(int)
            x1, y1 = np.clip(uv.max(0) + pad, 0, [Wd, H]).astype(int)
            mb, tb = m[y0:y1, x0:x1], t[y0:y1, x0:x1]
            rows.append(dict(frame=fi, iou=float((m & t).sum() / max((m | t).sum(), 1)),
                             iou_gripper_box=float((mb & tb).sum() / max((mb | tb).sum(), 1))))
            vis = cv2.cvtColor(video[fi], cv2.COLOR_RGB2BGR).copy()
            for mk, col in ((t, (0, 255, 0)), (m, (0, 0, 255))):
                cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(vis, cs, -1, col, 1)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 0), 1)
            cv2.imwrite(str(a.out / f"{rt}{'_yaw45' if kw else ''}_f{fi:03d}.png"), vis)
        res[label] = dict(rows=rows, iou=float(np.mean([r["iou"] for r in rows])),
                          iou_gripper_box=float(np.mean([r["iou_gripper_box"] for r in rows])))
        print(f"{label:44s} IoU vs SAM3 {res[label]['iou']:.4f} | gripper-box IoU {res[label]['iou_gripper_box']:.4f}",
              flush=True)
        del solver
        torch.cuda.empty_cache()
    (a.out / "validate.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
