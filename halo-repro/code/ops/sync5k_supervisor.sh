#!/bin/bash
# Keeps the formal run of the second batch going and widens it when cards free up (host side of NPU-A; 2026-12-03,
# layout-aware since 2026-12-08). A host daemon killed nsenter-started processes twice on 2026-12-03, so the run is
# supervised: every CHECK_EVERY_S seconds both nodes are read with ops/sync5k_cards.sh (cards other processes hold,
# our processes), and
#  - when no process of the run is alive on either node, the run has not ended and nobody asked it to stop, it is
#    continued with ops/sync5k_formal.sh auto — from the latest complete full checkpoint (every 600 successful
#    updates), at the widest layout the free cards allow: best_k ranks a card on a free node; over both nodes only
#    when sync5k/best_k2 exists, the ranks a card of a layout validated over the cross link;
#  - when our processes run on one node only and the other node has been free of other processes for SWITCH_FREE_S
#    seconds (default 1800) while the run progresses, it is switched to both nodes at best_k2 a card (formal.sh
#    switch: STOP at the next update boundary, a full checkpoint, resume over both nodes) — only when sync5k/best_k2
#    exists: without it two nodes at one rank a card are not faster than one node at best_k (20.8 against 20.2 s an
#    update on d1000, 2026-12-08) and the run stays where it is. The wait is long because the other users' batches on these
#    machines leave gaps of minutes: a switch into a gap that closes costs the ranks on that node and, with them, up to
#    600 updates. A hung job is left alone (it would not read the STOP file); when no node is free the supervisor
#    keeps looking (that is waiting, not a failure);
#  - over two nodes, when another job holds cards on one of them for two rounds in a row, the run yields that node
#    (formal.sh shrink: STOP at the next update boundary, a full checkpoint, resume on the other node alone at best_k a
#    card) — at several ranks a card there is no room beside the run on a card (54 of 64 GB), and the cards are shared.
#  Three continuations in a row that end without a new update stop the supervisor (the attempts' records and logs say
#  why); nothing is ever killed. From 40 updates before the milestone of ops/sync5k_readout.sh to the end of that
#  readout the layout is left alone (tmp/readout_pending).
#   A5_ADDR=... setsid nohup bash sync5k_supervisor.sh start [CHECK_EVERY_S] > /dev/null 2>&1 &     detached; 120 s
#   sync5k_supervisor.sh stop              stop supervising (the run itself is untouched)
#   sync5k_supervisor.sh status
S=/data/halo/diag/vla2/sync5k
RUN=${SYNC5K_RUN:-$S/runs/d5000_s42}
NAME=$(basename $RUN)
PIDF=$S/supervisor.pid
LOG=$S/logs/supervisor.log
EVERY=${2:-120}
FREE_S=${SYNC5K_SWITCH_FREE_S:-1800}
SINCE=$S/tmp/switch_free_since
YIELD=$S/tmp/yield_since
KEY=~/.ssh/id_rsa_jump
MASK(){ sed -E "s/${A5_ADDR:-none-set}/a5-host/g"; }
cards(){ # cards here|there: "<cards other processes hold> <our processes>" (ops/sync5k_cards.sh)
  if [ "$1" = here ]; then bash /data/halo/ops/sync5k_cards.sh $NAME
  else echo "$(ssh -n -i $KEY -o BatchMode=yes -o ConnectTimeout=15 "${A5_ADDR:?A5_ADDR is not set}" \
                "bash /data/halo/ops/sync5k_cards.sh $NAME" 2>/dev/null | tail -n 1)"; fi
}
ended(){ python3 -c "
import json
r = json.load(open('$RUN/ckpt/run_record.json'))
print(1 if r.get('status') == 'ended' and r.get('why') == 'budget' else 0)" 2>/dev/null; }
nupdates(){ local n; n=$(wc -l < $RUN/updates.jsonl 2>/dev/null); echo "${n:-0}"; }
age(){ python3 -c "import os, time; print(int(time.time() - os.path.getmtime('$RUN/updates.jsonl')))" 2>/dev/null || echo 999999; }
log(){ echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
say(){ if [ "$*" != "${last:-}" ]; then log "$*"; last="$*"; fi; }        # once per change, not every round
widen(){ # widen OTHER_NODE: our processes on one node, the other free — for SWITCH_FREE_S s, then both nodes
  local other=$1 k2; k2=$(cat $S/best_k2 2>/dev/null); rm -f $YIELD
  if [ -z "$k2" ]; then rm -f $SINCE; say "the other node ($other) is free, but no layout over two nodes is registered (sync5k/best_k2 is not set: two nodes at one rank a card are not faster than this node): staying on one node"; return; fi
  if [ -e $S/tmp/readout_pending ]; then rm -f $SINCE; return; fi      # a readout is about to stop the job (ops/sync5k_readout.sh)
  if [ ! -e $SINCE ]; then
    date +%s > $SINCE
    log "the run is on one node and the other node ($other) is free: switching to both at $k2 a card if it stays free for ${FREE_S}s"
  elif [ $(( $(date +%s) - $(cat $SINCE 2>/dev/null || echo 0) )) -ge $FREE_S ]; then
    if [ "$(age)" -lt 900 ]; then
      rm -f $SINCE
      log "the other node has been free for ${FREE_S}s and the last update is $(age) s old: switching to both nodes at $k2 a card"
      A5_ADDR=$A5_ADDR bash /data/halo/ops/sync5k_formal.sh switch 2>&1 | MASK | tee -a $LOG; log "formal.sh switch rc=${PIPESTATUS[0]}"
      sleep 300
    else
      say "the other node is free but the last update is $(age) s old: not switching (a hung job does not read a STOP file)"
    fi
  fi
}
case ${1:-} in
start)  : "${A5_ADDR:?A5_ADDR is not set}"
        echo $$ > $PIDF; rm -f $SINCE $YIELD; last=; stuck=0; launched=0; n_launch=
        log "supervisor up (pid $$): every ${EVERY}s; both nodes at the ranks a card of sync5k/best_k2 ($(cat $S/best_k2 2>/dev/null || echo "not set: one node")) once the other node has been free for ${FREE_S}s"
        while :; do
          if [ -e $RUN/STOP ]; then
            say "STOP file: not resuming"; rm -f $SINCE
          elif [ "$(ended 2>/dev/null)" = 1 ]; then
            log "the run ended at its budget"; break
          else
            read -r ht ho <<< "$(cards here)"; read -r tt to <<< "$(cards there)"
            ht=${ht:-?}; ho=${ho:-?}; tt=${tt:-?}; to=${to:-?}
            a=0; [ "$ht" != 0 ] && a=1; b=0; [ "$tt" != 0 ] && b=1      # on which nodes another job holds cards
            u=0; case "$ht $ho $tt $to" in *\?*) u=1 ;; esac           # a node could not be read: nothing is decided on it
            if [ "$ho" = 0 ] && [ "$to" = 0 ]; then            # nobody alive: continue where the cards allow
              rm -f $SINCE $YIELD; last=
              n=$(nupdates)
              if [ "$launched" = 1 ]; then                     # the continuation started last time ended: did it get an update in?
                if [ "$n" = "$n_launch" ]; then stuck=$((stuck + 1)); else stuck=0; fi
              fi
              launched=0
              if [ $stuck -ge 3 ]; then
                log "three continuations in a row ended without a new update (updates $n; see $RUN/attempts and $S/logs/formal_*.log): giving up"
                exit 1
              fi
              log "no process of $NAME alive (cards held by others / our processes: here $ht $ho, second host $tt $to): continuing (updates so far $n)"
              A5_ADDR=$A5_ADDR bash /data/halo/ops/sync5k_formal.sh auto 2>&1 | MASK | tee -a $LOG; rc=${PIPESTATUS[0]}; log "formal.sh auto rc=$rc"
              if [ "$rc" = 0 ]; then launched=1; n_launch=$n; sleep 300; fi      # not started (no node free): look again next round
            elif [ "$ho" != 0 ] && [ "$to" = 0 ] && [ "$ht" = 0 ] && [ "$tt" = 0 ]; then widen "the second host"
            elif [ "$to" != 0 ] && [ "$ho" = 0 ] && [ "$tt" = 0 ] && [ "$ht" = 0 ]; then widen "this host"
            elif [ "$u" = 0 ] && [ "$ho" != 0 ] && [ "$to" != 0 ] && [ $((a + b)) = 1 ]; then     # over both nodes, another job on one of them
              if [ -e $YIELD ] && [ $(( $(date +%s) - $(cat $YIELD 2>/dev/null || echo 0) )) -ge $EVERY ]; then
                rm -f $YIELD
                log "another job has held cards on a node of the run for two rounds (here $ht $ho, second host $tt $to): the run yields that node"
                A5_ADDR=$A5_ADDR bash /data/halo/ops/sync5k_formal.sh shrink 2>&1 | MASK | tee -a $LOG; log "formal.sh shrink rc=${PIPESTATUS[0]}"
                sleep 300
              elif [ ! -e $YIELD ]; then
                date +%s > $YIELD
                say "another job holds cards on a node where the run has ranks (here $ht $ho, second host $tt $to): if it is still there next round, the run yields that node"
              fi
            else rm -f $SINCE $YIELD
            fi
          fi
          sleep $EVERY
        done ;;
stop)   if [ -f $PIDF ] && kill "$(cat $PIDF)" 2>/dev/null; then echo "supervisor $(cat $PIDF) stopped"; else echo "no live supervisor"; fi
        rm -f $PIDF ;;
status) if [ -f $PIDF ] && kill -0 "$(cat $PIDF)" 2>/dev/null; then echo "supervisor: running, pid $(cat $PIDF)"; else echo "supervisor: not running"; fi
        echo "cards (held by others / ours): here '$(cards here)', second host '$(cards there)'"
        A5_ADDR=${A5_ADDR:-} bash /data/halo/ops/sync5k_formal.sh status 2>&1 | MASK ;;
*) echo "usage: A5_ADDR=... sync5k_supervisor.sh start [CHECK_EVERY_S] | stop | status" >&2; exit 2 ;;
esac
