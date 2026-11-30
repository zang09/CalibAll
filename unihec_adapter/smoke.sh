#!/usr/bin/env bash
# CalibAll smoke test on the UniHeC SAPIEN Panda bench (server101, GPU 3, scene server on :8774).
#   bash unihec_adapter/smoke.sh <scene_id> <run_name> [run_caliball.py args...]
#   bash unihec_adapter/smoke.sh <scene_id> validate          # robot-model check vs the server's masks
# e.g. bash unihec_adapter/smoke.sh 0 cam0_matched_auto_givenK --robot-type franka_robotiq_unihec \
#        --tracking auto --masks auto --intrinsics given
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)                 # baselines/CalibAll
SID=${1:-0}; NAME=${2:-cam${SID}_auto}; shift $(( $# >= 2 ? 2 : $# ))
BIG=/data0/haebeom/RSS27/caliball
IMG=${CALIBALL_IMAGE:-ghcr.io/sii-dannyxsc/caliball:cuda12.8}
source ~/Workspace/RSS27/UniHeC/outputs/s101/env.sh
mkdir -p $BIG/data $BIG/runs $BIG/cache/torch_ext $BIG/cache/hf $BIG/cache/home
run() {
  docker run --rm --gpus '"device=3"' --network host --shm-size 16g -u $(id -u):$(id -g) $MACHA_DOCKER_ARGS \
    -e HOME=$BIG/cache/home -e TORCH_EXTENSIONS_DIR=$BIG/cache/torch_ext -e HF_HOME=$BIG/cache/hf \
    -e HUGGINGFACE_HUB_CACHE=$BIG/cache/hf/hub -e MPLCONFIGDIR=$BIG/cache/home/mpl -e PYTHONUNBUFFERED=1 \
    -v $BIG/ckpt:/workspace/CalibAll/ckpt:ro -v $HERE/src:/workspace/CalibAll/src:ro \
    -v $HERE/unihec_adapter:/workspace/CalibAll/unihec_adapter:ro \
    -v $HERE/third_party/urdf/unihec_panda_2f85:/workspace/CalibAll/third_party/urdf/unihec_panda_2f85:ro \
    -w /workspace/CalibAll $IMG "$@"
}
DS=$BIG/data/panda_bench_cam${SID}
if [ ! -f $DS/meta/info.json ]; then
  run python unihec_adapter/make_episode.py --scene-id $SID --frames 100 --out $BIG/data
fi
if [ "$NAME" = validate ]; then
  run python unihec_adapter/validate_model.py --gt ${DS}_gt.npz --out $BIG/runs/validate_cam${SID} "$@" 2>&1 \
    | tee $BIG/runs/validate_cam${SID}.log
  exit
fi
run python unihec_adapter/run_caliball.py --dataset $DS --gt ${DS}_gt.npz --out $BIG/runs/$NAME "$@" 2>&1 | tee $BIG/runs/$NAME.log
