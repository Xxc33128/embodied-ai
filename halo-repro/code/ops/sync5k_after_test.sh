#!/bin/bash
# Starts the formal run when the layout handover test is green (2026-12-08; on NPU-A's host side, detached, so that a
# lost link of the operator's machine leaves no cards idle). Waits for the last line of ops/sync5k_handover_test.sh:
# green — every comparison within the registered tolerances — starts the run at 8 x 40 on the node SYNC5K_NODE names
# (default: the second host, whose cards are the free ones), then the supervisor and the step-600 readout. Anything
# else (FAILED, stopped at a step): nothing is started, the test's log says why.
#   A5_ADDR=... SYNC5K_NODE=there setsid nohup bash sync5k_after_test.sh > /dev/null 2>&1 &
# Log: sync5k/logs/after_test_chain.log
S=/data/halo/diag/vla2/sync5k
LOG=$S/logs/after_test_chain.log
: "${A5_ADDR:?A5_ADDR is not set}"
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | sed -E "s/${A5_ADDR}/a5-host/g" >> $LOG; }
log "chain up (pid $$): waiting for the handover test's last line"
until grep -a -q -E "handover test green|handover test FAILED|test stopped at|not starting|was not started" $S/logs/handover_test.log 2>/dev/null; do sleep 20; done
sleep 30                                                   # the test's last processes are gone
if grep -a -q "handover test green" $S/logs/handover_test.log; then
  log "the handover test is green: starting the formal run"
  A5_ADDR=$A5_ADDR bash /data/halo/ops/sync5k_formal.sh start8 >> $LOG 2>&1; log "formal.sh start8 rc=$?"
  sleep 90
  A5_ADDR=$A5_ADDR setsid nohup bash /data/halo/ops/sync5k_supervisor.sh start 120 > /dev/null 2>&1 < /dev/null &
  A5_ADDR=$A5_ADDR setsid nohup bash /data/halo/ops/sync5k_readout.sh 600 > /dev/null 2>&1 < /dev/null &
  log "supervisor and the step-600 readout started"
else
  log "the handover test did not pass: nothing started"
fi
