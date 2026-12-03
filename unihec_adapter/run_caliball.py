"""CalibAll's extrinsic calibration, non-interactive, on one LeRobot episode (unihec_adapter/make_episode.py), and its
error against the true camera.

Mirrors scripts/caliball_web.py (config -> annotate -> pipeline) with the web page's automatic buttons instead of clicks:
  tracking point  --tracking auto:   "Auto (DINOv2)" (Recognizer with the repo's default reference, assets/test_img/source.png)
                  --tracking oracle: panda_link8's origin (the point CalibAll's PnP uses) projected with the TRUE camera
  masks           --masks auto:      "SAM3 Auto" (text prompt "robotic arm", first instance) on each mask frame
                  --masks oracle:    the scene server's robot masks
  intrinsics      --intrinsics given: the bench K typed into the page (intrinsicAuto off); moge: MoGe-2 estimate
then ExtrinsicPipeline.run (CoTracker -> EPnP on panda_link8 origins -> nvdiffrast mask refinement, --max-steps).

    python unihec_adapter/run_caliball.py --dataset /data0/.../panda_bench_cam0 --gt /data0/.../panda_bench_cam0_gt.npz \
        --out /data0/.../runs/cam0_auto
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent           # CalibAll (the image's /workspace/CalibAll)
sys.path.insert(0, str(ROOT / "third_party" / "sam3"))


LEVELS = {"LP": (2.0, 20.0), "MP": (5.0, 50.0), "HP": (10.0, 100.0)}     # rms rotation deg, translation mm


def se3_exp(xi):
    """numpy port of UniHeC unihec/model/drrobot.py se3_exp: xi = (rho [m], omega [rad]) -> 4x4"""
    rho, om = np.asarray(xi[:3], np.float64), np.asarray(xi[3:], np.float64)
    th2 = float(om @ om); th = np.sqrt(th2 + 1e-24)
    Wm = np.array([[0, -om[2], om[1]], [om[2], 0, -om[0]], [-om[1], om[0], 0]]); W2 = Wm @ Wm
    if th2 < 1e-8:
        A, B, C = 1 - th2 / 6, 0.5 - th2 / 24, 1 / 6 - th2 / 120
    else:
        A, B, C = np.sin(th) / th, (1 - np.cos(th)) / th2, (th - np.sin(th)) / (th2 * th)
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + A * Wm + B * W2
    T[:3, 3] = (np.eye(3) + B * Wm + C * W2) @ rho
    return T


def perturbed_init(W_true, level, s, k):
    """the benchmark's shared draw (seed 0): W0 = se3_exp(w) @ W_true, w ~ N(0, 1)^6 scaled per axis to the level's rms"""
    rot_deg, trans_mm = LEVELS[level]
    rng = np.random.default_rng([0, s, 29, k])
    w = rng.standard_normal(6)
    w[:3] *= trans_mm / 1000 / np.sqrt(3)
    w[3:] *= np.deg2rad(rot_deg) / np.sqrt(3)
    return se3_exp(w) @ W_true


def errors(W, W_gt):
    dR = W[:3, :3] @ W_gt[:3, :3].T
    rot = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
    c, c_gt = -W[:3, :3].T @ W[:3, 3], -W_gt[:3, :3].T @ W_gt[:3, 3]
    return float(rot), float(np.linalg.norm(c - c_gt) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--robot-type", default="franka_robotiq")
    ap.add_argument("--strike", type=int, default=1, help="frame subsampling (the web page's 'strike', default 4 there)")
    ap.add_argument("--mask-frames", default="0", help="comma-separated frame indices (after strike) to segment; web default: 0")
    ap.add_argument("--tracking", default="auto", choices=["auto", "oracle"])
    ap.add_argument("--masks", default="auto", choices=["auto", "oracle"])
    ap.add_argument("--intrinsics", default="given", choices=["given", "moge"])
    ap.add_argument("--max-steps", type=int, default=10000, help="refinement iterations (caliball_web.py default 10000)")
    ap.add_argument("--gripper-yaw", type=float, default=None, help="gripper_mount_yaw_deg of the robot model (the web "
                    "pipeline builds the default, 0; our bench's 2F-85 sits at +45 deg from CalibAll's Panda-hand mount)")
    ap.add_argument("--state-dim", type=int, default=8, help="joint state columns used (Panda: 7 + gripper; R1 Pro: 14)")
    ap.add_argument("--arm-index", type=int, default=0, help="dual arm: the tracked arm (web page's selector, default 0 = Left)")
    ap.add_argument("--init-pose", default="none", choices=["none", *LEVELS],
                    help="none: CalibAll's coarse stage (tracking point + PnP); LP/MP/HP: skip it and refine from the true "
                         "camera perturbed at that level (the benchmark's shared draw for scene/camera from the gt file)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0, help="python / numpy / torch seeds")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    import random
    import torch
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    from omegaconf import OmegaConf
    from PIL import Image
    from caliball.dataset.lerobot_dataset import LeRobotDataset
    from caliball.dataset.state_processors import SliceProcessor
    from caliball.robots import build_robot
    from caliball.pipeline import CoarseInit, Refinement
    from caliball.pipeline.extrinsic_pipeline import ExtrinsicPipeline
    from caliball.algorithms.recognizer import Recognizer, build_feature_extractor
    from caliball.algorithms.tracker import build_tracker
    from caliball.algorithms.pose_estimator import solve_pnp
    from caliball.algorithms.intrinsic_estimator import build_intrinsic_estimator

    gt = np.load(a.gt)
    W_gt, K_gt, cam = gt["w2c"], gt["K"], str(gt["camera"])
    T, Hd, Wd = gt["mask_shape"]
    gt_masks = np.unpackbits(gt["masks"], axis=-1)[..., :Wd].reshape(T, Hd, Wd)

    # --- dataset (caliball_web: DatasetBuilder(default.yaml) = LeRobotDataset + SliceProcessor) ---
    ds = LeRobotDataset(str(a.dataset), state_keys="observation.state", state_processor=SliceProcessor(stop=a.state_dim),
                        episodes=[0])
    ep = ds[0]
    video, joints = ep["videos"][cam][::a.strike], ep["states"][::a.strike]
    idx = np.arange(T)[::a.strike]
    n = len(video)
    print(f"video {video.shape}, joints {joints.shape}", flush=True)

    # --- models (caliball_web._load_models) ---
    t0 = time.time()
    cfg = OmegaConf.load(str(ROOT / "src/caliball/config/models.yaml"))
    for k in ("dinov2_ckpt_path", "repo_dir", "tracker_repo_dir", "tracker_ckpt_path", "bpe_path", "ckpt_path", "moge_model_path"):
        cfg[k] = str(ROOT / cfg[k])
    cfg.robot_type = a.robot_type
    robot = build_robot(a.robot_type, **({} if a.gripper_yaw is None else {"gripper_mount_yaw_deg": a.gripper_yaw}))
    recognizer = Recognizer(build_feature_extractor(cfg))
    tracker = build_tracker(cfg)
    intr_est = build_intrinsic_estimator(model_id=cfg.moge_model_path) if a.intrinsics == "moge" else None
    coarse = CoarseInit(robot, recognizer, tracker, solve_pnp, intrinsic_estimator=intr_est)
    coarse.to(a.device)
    mesh_paths = [str(ROOT / p) for p in robot.MESH_PATHS]
    refinement = Refinement(robot, None, mesh_paths, device=a.device)
    pipe = ExtrinsicPipeline(coarse_init=coarse, refinement=refinement, device=a.device, max_steps=a.max_steps)
    t_models = time.time() - t0

    # --- sanity: CalibAll's FK against the scene server's (panda_link8, base frame) ---
    fk8 = np.stack([robot.fkine_flange(q)[min(a.arm_index, robot.n_arms - 1)] for q in joints])   # the tracked flange
    if "link8" in gt:
        fk_err_mm = float(np.abs(fk8[:, :3, 3] - gt["link8"][idx][:, :3, 3]).max() * 1000)
        print(f"FK check: max |link8 CalibAll - server| = {fk_err_mm:.3f} mm", flush=True)
    else:
        fk_err_mm = None                                        # (no /links on this server: validate_model.py instead)

    # --- annotations (the web page's automatic buttons, or the oracle) ---
    t0 = time.time()
    mask_ids = [int(x) for x in a.mask_frames.split(",")]
    if a.tracking == "auto":
        ref = ROOT / "assets/test_img/source.png"              # caliball_web: the default EEF reference
        coarse._init_recognizer(Image.open(ref).convert("RGB"), (376, 131))
        tp = tuple(float(v) for v in coarse.recognizer.get_uv(target_img_pil=Image.fromarray(video[0])))
    else:
        pc = W_gt[:3, :3] @ fk8[0, :3, 3] + W_gt[:3, 3]
        tp = (float(K_gt[0, 0] * pc[0] / pc[2] + K_gt[0, 2]), float(K_gt[1, 1] * pc[1] / pc[2] + K_gt[1, 2]))
    l8_true = gt["link8_shown"][idx[0], :3, 3] if "link8_shown" in gt else fk8[0, :3, 3]   # as rendered (q + dq)
    # (CoarseInit takes fkine_flange(q)[0]: for a dual-arm robot always the LEFT arm, whatever arm_index says)
    pc = W_gt[:3, :3] @ l8_true + W_gt[:3, 3]
    tp_true = (K_gt[0, 0] * pc[0] / pc[2] + K_gt[0, 2], K_gt[1, 1] * pc[1] / pc[2] + K_gt[1, 2])
    tp_err = float(np.hypot(tp[0] - tp_true[0], tp[1] - tp_true[1]))
    print(f"tracking point {tp} (true link8 {tp_true[0]:.1f},{tp_true[1]:.1f}; {tp_err:.1f} px off)", flush=True)

    masks, mask_iou = [], []
    if a.masks == "auto":
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        sam = build_sam3_image_model(bpe_path=cfg.bpe_path, checkpoint_path=cfg.ckpt_path, device=a.device,
                                     enable_inst_interactivity=True)
        proc = Sam3Processor(sam, device=a.device)
    for mi in mask_ids:
        if a.masks == "auto":                                   # caliball_web /api/auto_detect
            out = proc.set_text_prompt(state=proc.set_image(Image.fromarray(video[mi])), prompt="robotic arm")
            if len(out["masks"]) == 0:
                raise SystemExit(f"SAM3 found no robotic arm in frame {mi}")
            m = out["masks"][0]
            m = np.asarray(m.cpu().numpy() if hasattr(m, "cpu") else m, dtype=np.uint8).squeeze()
        else:
            m = gt_masks[idx[mi]].astype(np.uint8)
        g = gt_masks[idx[mi]]
        mask_iou.append(float((g & (m > 0)).sum() / max((g | (m > 0)).sum(), 1)))
        masks.append(m)
    print(f"masks on frames {mask_ids}: IoU with the true robot mask {np.round(mask_iou, 3).tolist()}", flush=True)
    if a.masks == "auto":
        del sam, proc
        torch.cuda.empty_cache()
    t_annot = time.time() - t0

    if a.intrinsics == "given":                                 # the page's manual intrinsics
        coarse._init_intrinsic(np.asarray(K_gt, np.float64))

    W_init = None
    if a.init_pose != "none":       # the coarse stage replaced by the given initial pose (adapter-side; algorithm untouched)
        s_id, k_id = int(gt["scene"]), int(gt["cam_k"])
        assert s_id >= 0, "--init-pose needs a bench episode (make_episode.py --scene/--cam)"
        W_init = perturbed_init(W_gt, a.init_pose, s_id, k_id)
        ri, ci = errors(W_init, W_gt)
        print(f"init pose {a.init_pose} (scene {s_id} cam {k_id}): {ri:.3f} deg {ci:.1f} mm from the truth", flush=True)
        K_use = np.asarray(coarse._intrinsic if coarse._intrinsic is not None else coarse._get_intrinsic(Image.fromarray(video[0])))

        def _given(video=None, joint_angles=None, return_details=False, **kw):
            d = {"points_2d": np.zeros((0, 2)), "points_3d": np.zeros((0, 3))}
            return (W_init.copy(), K_use, d) if return_details else (W_init.copy(), K_use)
        coarse.get_extrinsic = _given

    # --- pipeline (caliball_web Phase 2: clip = all frames, tracking from frame 0) ---
    t0 = time.time()
    output = pipe.run(video, joints, tp, masks, mask_ids, a.out / "pipeline",
                      progress_fn=lambda stage, message, **kw: print(f"[{stage}] {message}", flush=True)
                      if stage != "refine" or kw.get("step", 0) % 1000 == 0 else None,
                      arm_index=a.arm_index, full_video=video, full_joint_angles=joints, tracking_img_idx=0)
    t_pipe = time.time() - t0

    Wc, Wr, K = np.asarray(output["extrinsic_coarse"]), np.asarray(output["extrinsic_refined"]), np.asarray(output["intrinsic"])
    rc, cc = errors(Wc, W_gt)
    rr, cr = errors(Wr, W_gt)
    res = dict(dataset=str(a.dataset), camera=cam, robot_type=a.robot_type,
               arm_index=a.arm_index, scene=int(gt["scene"]) if "scene" in gt else None, scene_id=int(gt["scene_id"]),
               dq_deg=np.rad2deg(gt["dq"]).tolist() if "dq" in gt else None, frames_total=int(T), strike=a.strike, frames_used=n,
               mask_frames=mask_ids, tracking=a.tracking, masks=a.masks, intrinsics=a.intrinsics, gripper_yaw=a.gripper_yaw, max_steps=a.max_steps,
               tracking_point=tp, tracking_point_err_px=tp_err, mask_iou=mask_iou, fk_link8_err_mm=fk_err_mm,
               init_pose=a.init_pose,
               init=None if W_init is None else dict(zip(("rot_deg", "centre_mm"), errors(W_init, W_gt))),
               coarse=dict(rot_deg=rc, centre_mm=cc), refined=dict(rot_deg=rr, centre_mm=cr),
               K=K.tolist(), K_gt=K_gt.tolist(),
               f_err_pct=float(100 * (K[0, 0] / K_gt[0, 0] - 1)),
               w2c_refined=Wr.tolist(), w2c_coarse=Wc.tolist(), w2c_gt=W_gt.tolist(),
               seconds=dict(models=t_models, annotate=t_annot, pipeline=t_pipe, total=time.time() - t_start))
    (a.out / "result.json").write_text(json.dumps(res, indent=1))
    print(f"\nRESULT {cam} init={a.init_pose} tracking={a.tracking} masks={a.masks} K={a.intrinsics}: coarse {rc:.3f} deg {cc:.1f} mm | "
          f"refined {rr:.3f} deg {cr:.1f} mm | fx {K[0, 0]:.1f} (true {K_gt[0, 0]:.1f}) | {n} frames | "
          f"pipeline {t_pipe:.0f} s, total {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
