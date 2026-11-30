#!/usr/bin/env bash
# CalibAll on the UniHeC R1 Pro head camera (EtH), scene s (server101, R1 Pro scene server on :8775).
# The authors' defaults (web frame step 4, 10000 refinement steps), fully automatic (DINOv2 point + SAM3 mask), true K,
# the matched model r1pro_unihec (dual arm: CalibAll tracks the LEFT arm's flange, left_arm_link7), no encoder offsets.
#   GPU=3 bash unihec_adapter/bench_r1pro.sh <s> [validate | run_caliball.py args overriding the defaults...]
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)                 # baselines/CalibAll
S=$1; shift
GPU=${GPU:-3}
BIG=/data0/haebeom/RSS27/caliball
IMG=${CALIBALL_IMAGE:-ghcr.io/sii-dannyxsc/caliball:cuda12.8}
TAG=${TAG:-auto}
R1URDF=$HOME/Workspace/RSS27/UniHeC/data/behavior/r1pro/urdf          # read-only mount (not modified)
POOL=$BIG/data/r1pro_pool_s${S}.json                                   # bench_r1pro_joint.py's pool cache, copied
source ~/Workspace/RSS27/UniHeC/outputs/s101/env.sh
mkdir -p $BIG/data $BIG/bench $BIG/cache/torch_ext $BIG/cache/hf $BIG/cache/home
run() {
  docker run --rm --gpus "\"device=$GPU\"" --network host --shm-size 16g -u $(id -u):$(id -g) $MACHA_DOCKER_ARGS \
    -e HOME=$BIG/cache/home -e TORCH_EXTENSIONS_DIR=$BIG/cache/torch_ext -e HF_HOME=$BIG/cache/hf \
    -e HUGGINGFACE_HUB_CACHE=$BIG/cache/hf/hub -e MPLCONFIGDIR=$BIG/cache/home/mpl -e PYTHONUNBUFFERED=1 \
    -v $BIG/ckpt:/workspace/CalibAll/ckpt:ro -v $HERE/src:/workspace/CalibAll/src:ro \
    -v $HERE/unihec_adapter:/workspace/CalibAll/unihec_adapter:ro \
    -v $HERE/third_party/urdf/unihec_panda_2f85:/workspace/CalibAll/third_party/urdf/unihec_panda_2f85:ro \
    -v $R1URDF:/workspace/CalibAll/third_party/urdf/unihec_r1pro:ro \
    -w /workspace/CalibAll $IMG "$@"
}
DS=$BIG/data/r1pro_s${S}_head
if [ ! -f $DS/meta/info.json ]; then
  run python unihec_adapter/make_episode_r1pro.py --scene $S --pool $POOL --frames 100 --out $BIG/data
fi
if [ "${1:-}" = validate ]; then
  run python unihec_adapter/validate_model.py --robot r1pro --gt ${DS}_gt.npz --out $BIG/bench/validate_r1pro_s${S} 2>&1 \
    | tee $BIG/bench/validate_r1pro_s${S}.log
  exit
fi
NAME=r1pro_s${S}_head_${TAG}
run python unihec_adapter/run_caliball.py --dataset $DS --gt ${DS}_gt.npz --out $BIG/bench/$NAME \
  --robot-type r1pro_unihec --state-dim 14 --arm-index 0 --tracking auto --masks auto --intrinsics given \
  --strike 4 --max-steps 10000 "$@" 2>&1 | tee $BIG/bench/$NAME.log
