#!/usr/bin/env bash
# CalibAll, R1 Pro head camera, scenes 0-9 (2026-12-03): per scene the episode (bench_r1pro.sh's, the server's r1pro_d405
# model, the bench's pool cache) + the model check (validate), then two settings, both fully automatic, 4-frame step,
# 10000 refinement steps, exact encoders:
#   auto     the web page's default: SAM3 mask on frame 0 only              -> bench/r1pro_s<S>_head_auto (s0: ..._auto_d405,
#            the older r1pro_s0_head_auto was rendered with the earlier BEHAVIOR wrist-camera model and is kept)
#   auto_m5  the Panda table's setting (logs/panda10.sh): SAM3 masks on 5 frames (--mask-frames 0,6,12,18,24) -> ..._auto_m5
# Scene servers must be up: R1 Pro on GPU g at port 8775 + 20000 + 100 g (start_servers.sh r1 with PORT_OFFSET).
#   bash unihec_adapter/r1pro10.sh [GPUS="2 3"] [WORKERS_PER_GPU=2] [SCENES="0 1 ... 9"]
set -u
cd "$(dirname "$0")/.."
GPUS=${1:-"2 3"}; WPG=${2:-2}; SCENES=${3:-"0 1 2 3 4 5 6 7 8 9"}
L=/data0/haebeom/RSS27/caliball/logs; Q=$L/r1pro10_queue; LOG=$L/r1pro10.log
G0=${GPUS%% *}
url() { echo http://127.0.0.1:$((8775 + 20000 + 100 * $1)); }
for s in $SCENES; do      # episodes + model check, one at a time
  GPU=$G0 R1_SIM_URL=$(url $G0) bash unihec_adapter/bench_r1pro.sh $s validate > $L/r1pro10_validate_s$s.log 2>&1
  echo "$(date +%T) episode s$s: $(grep -a "IoU" $L/r1pro10_validate_s$s.log | tail -1)" >> $LOG
done
rm -f $Q; for v in auto auto_m5; do for s in $SCENES; do echo "$s $v" >> $Q; done; done
worker() { G=$1
  while true; do
    J=$(flock $Q.lock bash -c "head -1 $Q; sed -i 1d $Q"); [ -z "$J" ] && break
    set -- $J; t=$(date +%s)
    if [ $2 = auto ]; then
      N=r1pro_s$1_head_auto; [ $1 = 0 ] && N=r1pro_s0_head_auto_d405
      NAME=$N GPU=$G R1_SIM_URL=$(url $G) bash unihec_adapter/bench_r1pro.sh $1 > /dev/null 2>&1
    else
      N=r1pro_s$1_head_auto_m5
      NAME=$N GPU=$G R1_SIM_URL=$(url $G) bash unihec_adapter/bench_r1pro.sh $1 --mask-frames 0,6,12,18,24 > /dev/null 2>&1
    fi
    echo "$(date +%T) done s$1 $2 gpu$G $(( $(date +%s) - t )) s: $(grep -a RESULT /data0/haebeom/RSS27/caliball/bench/$N.log | tail -1 || echo "no RESULT ($(tail -1 /data0/haebeom/RSS27/caliball/bench/$N.log | cut -c1-160))")" >> $LOG
  done; }
for g in $GPUS; do for k in $(seq $WPG); do worker $g & sleep 7; done; done; wait
echo R1PRO10DONE >> $LOG
