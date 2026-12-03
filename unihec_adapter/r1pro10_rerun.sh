#!/usr/bin/env bash
# r1pro10.sh's runs that died of CUDA out of memory (auto_m5 takes ~14 GB; two per GPU next to Kalib did not fit), again,
# one per GPU.   bash unihec_adapter/r1pro10_rerun.sh [GPUS="2 3"]
set -u
cd "$(dirname "$0")/.."
GPUS=${1:-"2 3"}
B=/data0/haebeom/RSS27/caliball/bench; L=/data0/haebeom/RSS27/caliball/logs; Q=$L/r1pro10_rerun_queue; LOG=$L/r1pro10.log
rm -f $Q
for s in 0 1 2 3 4 5 6 7 8 9; do
  N=r1pro_s${s}_head_auto; [ $s = 0 ] && N=r1pro_s0_head_auto_d405
  [ ! -f $B/$N/result.json ] && grep -qa "out of memory" $B/$N.log 2>/dev/null && echo "$s auto $N" >> $Q
  N=r1pro_s${s}_head_auto_m5
  [ ! -f $B/$N/result.json ] && grep -qa "out of memory" $B/$N.log 2>/dev/null && echo "$s auto_m5 $N" >> $Q
done
[ -f $Q ] || { echo "nothing to rerun" >> $LOG; exit 0; }
worker() { G=$1
  while true; do
    J=$(flock $Q.lock bash -c "head -1 $Q; sed -i 1d $Q"); [ -z "$J" ] && break
    set -- $J; t=$(date +%s); cp $B/$3.log $B/$3.oom.log
    X=""; [ $2 = auto_m5 ] && X="--mask-frames 0,6,12,18,24"
    NAME=$3 GPU=$G R1_SIM_URL=http://127.0.0.1:$((28775 + 100 * G)) bash unihec_adapter/bench_r1pro.sh $1 $X > /dev/null 2>&1
    echo "$(date +%T) rerun done s$1 $2 gpu$G $(( $(date +%s) - t )) s: $(grep -a RESULT $B/$3.log | tail -1 || echo "no RESULT ($(tail -1 $B/$3.log | cut -c1-160))")" >> $LOG
  done; }
for g in $GPUS; do worker $g & sleep 7; done; wait
echo R1PRO10RERUNDONE >> $LOG
