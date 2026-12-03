"""UniHeC R1 Pro scene server (tools/research/r1pro_sim.py, :8775) -> one LeRobot 2.1 episode of the HEAD camera.

Both arms move: cosine-eased interpolation between --keyframes poses of the bench's own pool for the scene
(tools/research/bench_r1pro_joint.py: random arm poses without self-collision, both arms >= 4 % of the head image;
its pool cache outputs/r1pro/pool_cache/s{s}_100_0.04_0.03.json, copied to --pool), a nearest-neighbour chain from a
seeded start, starting from a pose with both arms' flanges in view, each segment keeping the LEFT flange (CalibAll's tracked point
on a dual-arm robot) inside the image on every frame; both arms move (only 4 of the 100 pool poses of scene 0 show both
flanges, so the right one leaves the image at times).  Rendered with offsets=false (the robot at exactly q; the
episode's joint states are that q; the server's own per-scene encoder offsets are off).

Writes <out>/r1pro_s{s}_head/ (LeRobot 2.1, state = 14 arm joints: left 1-7, right 1-7) and <out>/r1pro_s{s}_head_gt.npz
(true w2c = torso_link4 -> OpenCV camera, K, q, robot masks).

    python unihec_adapter/make_episode_r1pro.py --scene 0 --pool /data0/.../r1pro_pool_s0.json --out /data0/.../data
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image


def post(url, path, req):
    r = urllib.request.Request(f"{url}/{path}", data=json.dumps(req).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=600).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-url", default=os.environ.get("R1_SIM_URL", "http://127.0.0.1:8775"))
    ap.add_argument("--name", default=None, help="the episode's folder name (default r1pro_s{scene}_head)")
    ap.add_argument("--scene", type=int, default=0)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--keyframes", type=int, default=5)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--margin", type=float, default=30.0, help="px: both flanges this far inside the image, every frame")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    name = a.name or f"r1pro_s{a.scene}_head"
    cam = "observation.images.head"
    sc = json.loads(urllib.request.urlopen(f"{a.sim_url}/scene?id={a.scene}", timeout=60).read())
    W2C, K, Wd, Hd = np.asarray(sc["w2c"]), np.asarray(sc["K"]), int(sc["width"]), int(sc["height"])

    pool = [np.asarray(q, np.float64) for q in json.loads(a.pool.read_text())["pool"]]
    # the arms' flanges (left/right_arm_link7) inside the head image by --margin (the matched model's FK in torso_link4, the server's w2c frame; exact: validate_model)
    from caliball.robots import build_robot
    robot = build_robot("r1pro_unihec")

    def in_view(q, arms=(0,)):
        F = robot.fkine_flange(q)[list(arms), :3, 3]
        pc = F @ W2C[:3, :3].T + W2C[:3, 3]
        if (pc[:, 2] < 0.15).any():
            return False
        uv = pc[:, :2] / pc[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]
        return bool(((uv > a.margin) & (uv < [Wd - a.margin, Hd - a.margin])).all())

    def segment(q0, q1, n=20):
        return [q0 + (0.5 - 0.5 * np.cos(np.pi * t)) * (q1 - q0) for t in np.linspace(0, 1, n)]

    ok = [j for j in range(len(pool)) if in_view(pool[j])]                  # the left flange in view
    both = [j for j in ok if in_view(pool[j], (0, 1))]
    assert ok, "no pool pose with the left flange in the head image"
    rng = np.random.default_rng([a.seed, a.scene, 101])
    chain = [int(rng.choice(both or ok))]                                    # start: both flanges in view if any
    while len(chain) < a.keyframes:      # the nearest unused pool pose whose whole segment keeps both flanges in view
        cand = sorted((np.abs(pool[j] - pool[chain[-1]]).max(), j) for j in ok if j not in chain)
        nxt = next((j for _, j in cand if all(in_view(q) for q in segment(pool[chain[-1]], pool[j]))), None)
        assert nxt is not None, f"no feasible next keyframe after {chain}"
        chain.append(nxt)
    keys = [pool[j] for j in chain]
    seg = len(keys) - 1
    qs = []
    for ti in np.linspace(0, seg, a.frames):
        k = min(int(ti), seg - 1)
        s = 0.5 - 0.5 * np.cos(np.pi * (ti - k))
        qs.append((1 - s) * keys[k] + s * keys[k + 1])
    qs = np.stack(qs)
    assert all(in_view(q) for q in qs)
    both_frac = float(np.mean([in_view(q, (0, 1)) for q in qs]))
    print(f"left flange in view on every frame; both flanges on {both_frac:.0%} of the frames; "
          f"joint range over the motion: left {np.ptp(qs[:, :7], 0).max():.2f} rad, right {np.ptp(qs[:, 7:], 0).max():.2f} rad", flush=True)

    root = a.out / name
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    vdir = root / "videos/chunk-000" / cam
    vdir.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as iio
    frames, masks = [], []
    for i, q in enumerate(qs):
        r = post(a.sim_url, "render", {"scene": a.scene, "q": list(map(float, q)), "offsets": False})
        frames.append(np.asarray(Image.open(io.BytesIO(base64.b64decode(r["image"]))).convert("RGB")))
        masks.append(np.asarray(Image.open(io.BytesIO(base64.b64decode(r["mask"])))) > 127)
        if i % 20 == 0:
            print(f"render {i}/{len(qs)}", flush=True)
    w = iio.get_writer(vdir / "episode_000000.mp4", fps=a.fps, codec="libx264", quality=None,
                       ffmpeg_params=["-crf", "18", "-g", "1"], macro_block_size=8, pixelformat="yuv420p")
    for f in frames:
        w.append_data(f)
    w.close()

    import pyarrow as pa
    import pyarrow.parquet as pq
    T = len(qs)
    state = qs.astype(np.float32)
    tbl = pa.table({
        "observation.state": pa.array(list(state), type=pa.list_(pa.float32(), 14)),
        "action": pa.array(list(state), type=pa.list_(pa.float32(), 14)),
        "timestamp": pa.array((np.arange(T) / a.fps).astype(np.float32)),
        "frame_index": pa.array(np.arange(T, dtype=np.int64)),
        "episode_index": pa.array(np.zeros(T, np.int64)),
        "index": pa.array(np.arange(T, dtype=np.int64)),
        "task_index": pa.array(np.zeros(T, np.int64)),
    })
    pq.write_table(tbl, root / "data/chunk-000/episode_000000.parquet")
    names = [f"left_arm_joint{i}" for i in range(1, 8)] + [f"right_arm_joint{i}" for i in range(1, 8)]
    info = {
        "codebase_version": "v2.1", "robot_type": "r1pro", "total_episodes": 1, "total_frames": T, "total_tasks": 1,
        "total_videos": 1, "total_chunks": 1, "chunks_size": 1000, "fps": a.fps, "splits": {"train": "0:1"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            cam: {"dtype": "video", "shape": [Hd, Wd, 3], "names": ["height", "width", "channels"],
                  "info": {"video.fps": float(a.fps), "video.height": Hd, "video.width": Wd, "video.channels": 3,
                           "video.codec": "h264", "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "has_audio": False}},
            "observation.state": {"dtype": "float32", "shape": [14], "names": names},
            "action": {"dtype": "float32", "shape": [14], "names": names},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info, indent=2))
    (root / "meta/episodes.jsonl").write_text(json.dumps({"episode_index": 0, "tasks": ["move"], "length": T}) + "\n")
    (root / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "move"}) + "\n")
    np.savez_compressed(a.out / f"{name}_gt.npz", w2c=W2C, K=K, q=qs, keys=np.stack(keys), pool_idx=np.array(chain),
                        masks=np.packbits(np.stack(masks), axis=-1), mask_shape=np.array([T, Hd, Wd]),
                        dq=np.zeros(14), scene=a.scene, scene_id=a.scene, camera=cam)
    print(f"wrote {root} ({T} frames, {cam}, keyframes = pool {chain}; robot mask {np.mean([m.mean() for m in masks]):.3f} of the image)")


if __name__ == "__main__":
    main()
