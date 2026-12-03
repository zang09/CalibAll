"""One exported DROID episode-camera pair (UniHeC tools/research/droid_baseline_export.py) -> one LeRobot 2.1 episode
for CalibAll (one external camera) + the <name>_gt.npz run_caliball.py reads.

Input <pair>/: frames/000000.png ... (640x360, consecutive episode frames), meta.json (name, uuid, role, frames, K
at 640x360, joints (T, 7), gripper_position (T,) 0 open .. 1 closed, T_gt world->camera 4x4).
Output <out>/droid_<k>/ (meta/info.json, meta/episodes.jsonl, meta/tasks.jsonl, data/chunk-000/episode_000000.parquet,
videos/chunk-000/observation.images.<role>/episode_000000.mp4) and <out>/droid_<k>_gt.npz.

observation.state = 7 arm joints + the Robotiq 2F-85 driver angle in rad: CalibAll's franka_robotiq takes the gripper
in [0 open, 0.8 closed] (FrankaRobotiqTF.GRIPPER_CLOSED; the ros-industrial 2F-85 knuckle joint), so 0.8 * gripper_position.
The gt file: w2c = T_gt (evaluation only), K (= the given intrinsics), camera, dummy masks (all zero; --masks auto
does not read them, mask_iou is then 0), scene_id = k.

    python unihec_adapter/make_droid_episode.py --pair /data0/.../droid_baselines/00 --out /data0/.../caliball/data_droid
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

GRIPPER_CLOSED = 0.8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=int, default=15, help="DROID records at 15 Hz")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    meta = json.loads((a.pair / "meta.json").read_text())
    k = int(meta.get("index", int(a.pair.name)))
    name = a.name or f"droid_{k:02d}"
    cam = f"observation.images.{meta['role']}"
    Wd, Hd = int(meta["width"]), int(meta["height"])
    files = sorted((a.pair / "frames").glob("*.png"))
    T = len(meta["frames"])
    assert len(files) == T == len(meta["joints"]) == len(meta["gripper_position"]), (len(files), T)
    frames = [np.asarray(Image.open(f).convert("RGB")) for f in files]
    assert frames[0].shape == (Hd, Wd, 3), frames[0].shape

    root = a.out / name
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    vdir = root / "videos/chunk-000" / cam
    vdir.mkdir(parents=True, exist_ok=True)

    import imageio.v2 as iio
    w = iio.get_writer(vdir / "episode_000000.mp4", fps=a.fps, codec="libx264", quality=None,
                       ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p", "-g", "1"], macro_block_size=8)
    for f in frames:
        w.append_data(f)
    w.close()

    import pyarrow as pa
    import pyarrow.parquet as pq
    q = np.asarray(meta["joints"], np.float64)
    g = GRIPPER_CLOSED * np.clip(np.asarray(meta["gripper_position"], np.float64), 0, 1)
    state = np.c_[q, g].astype(np.float32)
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
    (root / "meta/episodes.jsonl").write_text(json.dumps({"episode_index": 0, "tasks": ["droid"], "length": T}) + "\n")
    (root / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "droid"}) + "\n")
    masks = np.zeros((T, Hd, Wd), bool)
    np.savez_compressed(a.out / f"{name}_gt.npz", w2c=np.asarray(meta["T_gt"], np.float64),
                        K=np.asarray(meta["K"], np.float64), q=q, gripper=g,
                        masks=np.packbits(masks, axis=-1), mask_shape=np.array([T, Hd, Wd]),
                        scene_id=k, camera=cam, droid_name=meta["name"], frames=np.asarray(meta["frames"]))
    print(f"wrote {root} ({T} frames, camera {cam}, gripper {g.min():.2f}..{g.max():.2f} rad)")


if __name__ == "__main__":
    main()
