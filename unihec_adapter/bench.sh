#!/usr/bin/env bash
# CalibAll on the UniHeC Panda bench, one external camera: scene s, camera k (bench id 3s+k), server101.
# The authors' defaults (web page frame step 4, 10000 refinement steps), fully automatic (DINOv2 point + SAM3 mask),
# the matched robot model, the true K; the episode: one 100-frame motion per scene, rendered at q (no encoder offsets; make_episode.py --q-offset-deg).
#   GPU=3 bash unihec_adapter/bench.sh <s> <k> [run_caliball.py args overriding the defaults...]
# e.g. the 10-scene run: for s in $(seq 0 9); do for k in 0 1 2; do GPU=3 bash unihec_adapter/bench.sh $s $k; done; done
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)                 # baselines/CalibAll
S=$1; KC=$2; shift 2
GPU=${GPU:-3}
BIG=/data0/haebeom/RSS27/caliball
IMG=${CALIBALL_IMAGE:-ghcr.io/sii-dannyxsc/caliball:cuda12.8}
TAG=${TAG:-auto}
source ~/Workspace/RSS27/UniHeC/outputs/s101/env.sh
mkdir -p $BIG/data $BIG/bench $BIG/cache/torch_ext $BIG/cache/hf $BIG/cache/home
run() {
  docker run --rm --gpus "\"device=$GPU\"" --network host --shm-size 16g -u $(id -u):$(id -g) $MACHA_DOCKER_ARGS \
    -e HOME=$BIG/cache/home -e TORCH_EXTENSIONS_DIR=$BIG/cache/torch_ext -e HF_HOME=$BIG/cache/hf \
    -e HUGGINGFACE_HUB_CACHE=$BIG/cache/hf/hub -e MPLCONFIGDIR=$BIG/cache/home/mpl -e PYTHONUNBUFFERED=1 \
    -v $BIG/ckpt:/workspace/CalibAll/ckpt:ro -v $HERE/src:/workspace/CalibAll/src:ro \
    -v $HERE/unihec_adapter:/workspace/CalibAll/unihec_adapter:ro \
    -v $HERE/third_party/urdf/unihec_panda_2f85:/workspace/CalibAll/third_party/urdf/unihec_panda_2f85:ro \
    -w /workspace/CalibAll $IMG "$@"
}
DS=$BIG/data/panda_bench_s${S}_c${KC}
if [ ! -f $DS/meta/info.json ]; then
  run python unihec_adapter/make_episode.py --scene $S --cam $KC --frames 100 --out $BIG/data
fi
NAME=s${S}_c${KC}_${TAG}
run python unihec_adapter/run_caliball.py --dataset $DS --gt ${DS}_gt.npz --out $BIG/bench/$NAME \
  --robot-type franka_robotiq_unihec --tracking auto --masks auto --intrinsics given --strike 4 --max-steps 10000 \
  "$@" 2>&1 | tee $BIG/bench/$NAME.log
