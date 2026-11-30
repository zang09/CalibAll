"""UniHeC SAPIEN Panda bench -> one LeRobot 2.1 episode for CalibAll (one external camera).

A short continuous trajectory: smooth (cosine-eased) interpolation between a few joint keyframes around the bench's
start configuration, each keyframe checked to keep every link origin inside the camera's image.  Rendered by the scene
server (tools/research/easyhec_sim.py --layout bench, our Panda + Robotiq 2F-85; gripper fixed open = 0).

Writes <out>/<name>/ (LeRobot 2.1: meta/info.json, meta/episodes.jsonl, meta/tasks.jsonl, data/chunk-000/
episode_000000.parquet, videos/chunk-000/observation.images.<cam>/episode_000000.mp4) and <out>/<name>_gt.npz
(true w2c base->OpenCV camera, K, q, robot masks, panda_link8 poses) for evaluation / oracle annotations.

    python unihec_adapter/make_episode.py --scene 0 --cam 0 --frames 100 --out /data0/haebeom/RSS27/caliball/data

Bench conditions (tools/research/bench_franka_joint.py): bench scene s has the cameras ids 3s..3s+2 (--cam k -> id 3s+k);
one robot motion per scene, the same for its three cameras (keyframes seeded by s, checked in all three cameras); the
robot is rendered at the recorded q, the episode's joint states (default).  --q-offset-deg x > 0: encoder offsets, the
robot rendered at q + dq (dq = deg2rad(U(-x, x)) on joints 1..5, rng [seed, s, 13]) while the episode keeps q.  --scene-id i (legacy): one camera id i, its own motion, no offsets.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

START = np.array([0.0, -0.7848, -0.0003, -2.3577, -0.0001, 1.5705, 0.0])   # easyhec_sim.START["franka"]
LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


def post(url, path, req):
    r = urllib.request.Request(f"{url}/{path}", data=json.dumps(req).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-url", default="http://127.0.0.1:8774")
    ap.add_argument("--scene-id", type=int, default=None, help="legacy: one bench camera id, no offsets")
    ap.add_argument("--scene", type=int, default=None, help="bench scene s")
    ap.add_argument("--cam", type=int, default=0, help="external camera k of scene s (id 3s+k)")
    ap.add_argument("--q-offset-deg", type=float, default=0.0, help="encoder offsets: the robot rendered at q + dq, dq U(-x, x) deg (0: none)")
    ap.add_argument("--q-offset-joints", default="1,2,3,4,5")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--keyframes", type=int, default=5)
    ap.add_argument("--amp", type=float, default=0.5, help="keyframes: START + U(-amp, amp) rad on joints 1-6, 1.5 amp on 7")
    ap.add_argument("--margin", type=float, default=40.0, help="px: every link origin this far inside the image")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    bench = a.scene is not None
    if bench:
        sid, check_ids = 3 * a.scene + a.cam, [3 * a.scene + k for k in range(3)]
        name = a.name or f"panda_bench_s{a.scene}_c{a.cam}"
        J = [int(v) for v in a.q_offset_joints.split(",")]
        dq = np.zeros(7)
        dq[J] = np.deg2rad(np.random.default_rng([a.seed, a.scene, 13]).uniform(-a.q_offset_deg, a.q_offset_deg, len(J)))
        rng = np.random.default_rng([a.seed, a.scene, 101])
    else:
        sid = a.scene_id if a.scene_id is not None else 0
        check_ids = [sid]
        name = a.name or f"panda_bench_cam{sid}"
        dq = np.zeros(7)
        rng = np.random.default_rng([a.seed, sid])
    cam = f"observation.images.ext{sid % 3}"

    def scene(i):
        sc = json.loads(urllib.request.urlopen(f"{a.sim_url}/scene?id={i}", timeout=60).read())
        return np.asarray(sc["w2c"]), np.asarray(sc["K"]), int(sc["width"]), int(sc["height"])
    W2C, K, Wd, Hd = scene(sid)
    CHECK = [scene(i)[0] for i in check_ids]

    def links(q):
        r = post(a.sim_url, "links", {"q": list(map(float, q))})
        return dict(zip(r["names"], [np.asarray(P) for P in r["poses"]]))

    def inside_one(q, W2C, frac=0.7):
        """the bench's own check (>= 70% of the link origins in the image), plus the flange (panda_link8, CalibAll's
        tracked point) and the TCP inside by --margin"""
        L = links(q)
        P = np.stack([T[:3, 3] for T in L.values()])
        pc = P @ W2C[:3, :3].T + W2C[:3, 3]
        if (pc[:, 2] < 0.3).any():
            return False
        uv = pc[:, :2] / pc[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        ok = ((uv > a.margin) & (uv < [Wd - a.margin, Hd - a.margin])).all(1)
        names = list(L)
        return bool(ok.mean() >= frac and ok[names.index("panda_link8")] and ok[names.index("tcp")])

    def inside(q):                                     # the robot as rendered (q + dq), in every camera of the scene
        return all(inside_one(q + dq, Wc) for Wc in CHECK)

    keys = [START] if inside(START) else []
    tries = 0
    amp = np.r_[np.full(6, a.amp), 1.5 * a.amp]
    while len(keys) < a.keyframes:
        q = np.clip(START + rng.uniform(-amp, amp), LO, HI)
        tries += 1
        assert tries < 20000, "no keyframes inside all the cameras"
        if inside(q):
            keys.append(q)
    # interpolation: equal frames per segment, cosine easing (zero velocity at keyframes)
    seg = len(keys) - 1
    t = np.linspace(0, seg, a.frames)
    qs = []
    for ti in t:
        k = min(int(ti), seg - 1)
        s = 0.5 - 0.5 * np.cos(np.pi * (ti - k))
        qs.append((1 - s) * keys[k] + s * keys[k + 1])
    qs = np.stack(qs)

    root = a.out / name
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    vdir = root / "videos/chunk-000" / cam
    vdir.mkdir(parents=True, exist_ok=True)

    import imageio.v2 as iio
    frames, masks, l8, l8s = [], [], [], []
    for i, q in enumerate(qs):
        r = post(a.sim_url, "render", {"scene": sid, "q": list(map(float, q + dq))})
        frames.append(np.asarray(Image.open(io.BytesIO(base64.b64decode(r["image"]))).convert("RGB")))
        masks.append(np.asarray(Image.open(io.BytesIO(base64.b64decode(r["mask"])))) > 127)
        l8.append(links(q)["panda_link8"])            # at the method's q (CalibAll's FK check)
        l8s.append(links(q + dq)["panda_link8"])      # as rendered
        if i % 20 == 0:
            print(f"render {i}/{len(qs)}", flush=True)
    w = iio.get_writer(vdir / "episode_000000.mp4", fps=a.fps, codec="libx264", quality=None,
                       ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p", "-g", "1"], macro_block_size=8)
    for f in frames:
        w.append_data(f)
    w.close()

    import pyarrow as pa
    import pyarrow.parquet as pq
    T = len(qs)
    state = np.c_[qs, np.zeros(T)].astype(np.float32)          # 7 arm joints + Robotiq gripper (0 = open, as rendered)
    tbl = pa.table({
        "observation.state": pa.array(list(state), type=pa.list_(pa.float32(), 8)),
        "action": pa.array(list(state), type=pa.list_(pa.float32(), 8)),
        "timestamp": pa.array((np.arange(T) / a.fps).astype(np.float32)),
        "frame_index": pa.array(np.arange(T, dtype=np.int64)),
        "episode_index": pa.array(np.zeros(T, np.int64)),
        "index": pa.array(np.arange(T, dtype=np.int64)),
        "task_index": pa.array(np.zeros(T, np.int64)),
    })
    pq.write_table(tbl, root / "data/chunk-000/episode_000000.parquet")
    names = [f"joint{i + 1}" for i in range(7)] + ["gripper"]
    info = {
        "codebase_version": "v2.1", "robot_type": "franka_robotiq", "total_episodes": 1, "total_frames": T,
        "total_tasks": 1, "total_videos": 1, "total_chunks": 1, "chunks_size": 1000, "fps": a.fps,
        "splits": {"train": "0:1"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            cam: {"dtype": "video", "shape": [Hd, Wd, 3], "names": ["height", "width", "channels"],
                  "info": {"video.fps": float(a.fps), "video.height": Hd, "video.width": Wd, "video.channels": 3,
                           "video.codec": "h264", "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
                           "has_audio": False}},
            "observation.state": {"dtype": "float32", "shape": [8], "names": names},
            "action": {"dtype": "float32", "shape": [8], "names": names},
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
    np.savez_compressed(a.out / f"{name}_gt.npz", w2c=W2C, K=K, q=qs, keys=np.stack(keys),
                        masks=np.packbits(np.stack(masks), axis=-1), mask_shape=np.array([T, Hd, Wd]),
                        link8=np.stack(l8), link8_shown=np.stack(l8s), dq=dq, scene_id=sid,
                        scene=-1 if a.scene is None else a.scene, cam_k=a.cam, camera=cam)
    print(f"wrote {root} ({T} frames, camera {cam}, {len(keys)} keyframes)")


if __name__ == "__main__":
    main()
