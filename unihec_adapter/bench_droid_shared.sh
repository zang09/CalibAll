#!/usr/bin/env bash
# (12-02 copy for the 30 shared-calibration pairs, outputs/droid_shared) CalibAll on the DROID episode-camera pairs (UniHeC tools/research/droid_baseline_export.py), server101.
# The authors' DROID robot model (upstream franka_robotiq, config/droid.yaml: gripper_mount_yaw_deg 0), the web page's
# defaults (strike 4, 10000 refinement steps), fully automatic (DINOv2 point + SAM3 mask), the given K (640x360).
#   GPU=0 bash unihec_adapter/bench_droid.sh <k> [run_caliball.py args...]      # one pair
#   GPU=0 bash unihec_adapter/bench_droid.sh validate <k>                        # robot models vs SAM3 on pair k
# Pairs in $SRC/<k:02d>/ (rsync'ed from my_desktop outputs/droid_baselines/).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)                 # baselines/CalibAll
GPU=${GPU:-0}
BIG=/data0/haebeom/RSS27/caliball
SRC=${SRC:-/data0/haebeom/RSS27/droid_baselines_shared}
DATA=$BIG/data_droid_shared
IMG=${CALIBALL_IMAGE:-ghcr.io/sii-dannyxsc/caliball:cuda12.8}
TAG=${TAG:-auto}
source ~/Workspace/RSS27/UniHeC/outputs/s101/env.sh
mkdir -p $DATA $BIG/bench_droid_shared $BIG/cache/torch_ext $BIG/cache/hf $BIG/cache/home
run() {
  docker run --rm --gpus "\"device=$GPU\"" --network host --shm-size 16g -u $(id -u):$(id -g) $MACHA_DOCKER_ARGS \
    -e HOME=$BIG/cache/home -e TORCH_EXTENSIONS_DIR=$BIG/cache/torch_ext -e HF_HOME=$BIG/cache/hf \
    -e HUGGINGFACE_HUB_CACHE=$BIG/cache/hf/hub -e MPLCONFIGDIR=$BIG/cache/home/mpl -e PYTHONUNBUFFERED=1 \
    -v $BIG/ckpt:/workspace/CalibAll/ckpt:ro -v $HERE/src:/workspace/CalibAll/src:ro \
    -v $HERE/unihec_adapter:/workspace/CalibAll/unihec_adapter:ro \
    -v $HERE/third_party/urdf/unihec_panda_2f85:/workspace/CalibAll/third_party/urdf/unihec_panda_2f85:ro \
    -w /workspace/CalibAll $IMG "$@"
}
episode() {   # $1 = k
  local K2; K2=$(printf %02d $((10#$1)))
  [ -f $DATA/droid_${K2}/meta/info.json ] || run python unihec_adapter/make_droid_episode.py --pair $SRC/$K2 --out $DATA >&2
  echo $K2
}
if [ "$1" = validate ]; then
  K2=$(episode $2)
  run python unihec_adapter/validate_model_droid.py --dataset $DATA/droid_$K2 --gt $DATA/droid_${K2}_gt.npz \
    --out $BIG/bench_droid_shared/validate_$K2 2>&1 | tee $BIG/bench_droid_shared/validate_$K2.log
  exit
fi
K2=$(episode $1); shift
NAME=droid_${K2}_${TAG}
run python unihec_adapter/run_caliball.py --dataset $DATA/droid_$K2 --gt $DATA/droid_${K2}_gt.npz --out $BIG/bench_droid_shared/$NAME \
  --robot-type franka_robotiq --tracking auto --masks auto --intrinsics given --strike 4 --max-steps 10000 \
  "$@" 2>&1 | tee $BIG/bench_droid_shared/$NAME.log
