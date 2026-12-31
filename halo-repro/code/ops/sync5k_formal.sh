#!/bin/bash
# The formal run of the second batch (2026-12-03, HALO-VLA转向执行单 sections 5-6; layouts 2026-12-08): one job whose
# global batch is 5120 however the cards are laid out — ranks x micro-batches a rank x 16 = 5120 — over one or two nodes
# and with one or several ranks a card: 8 x 40 on one node; 16 x 20 (eight a node over two nodes, or two a card on one
# node's eight cards); 32 x 10 (four a card on one node, or two a card over two nodes). An update is the same 320
# micro-batches with the same seeds in every layout (data/sync_order.py), and a checkpoint made at one layout is resumed
# at another (training/sync_trainer.py resume; ops/sync5k_handover_test.sh). Several ranks a card
# (SYNC5K_RANKS_PER_CARD) exist because one rank leaves a card idle most of the time — at 8 x 40 on 2026-12-08 a rank
# spent 35% of an update reading data and the AICore mean was 25% —; the speed series ops/sync5k_k_series.sh decides how
# many, kept in sync5k/best_k (default 1).
# Host side of NPU-A. The ranks run in the EXISTING halo-npu containers — the driver's UDA layer rejects NPU opens from
# the host network namespace (so no --network host container, no nsenter) and also rejects freshly created containers
# while another container holds the cards — and the two containers talk over the VXLAN link of ops/sync5k_crossnet.sh
# (host-to-host UDP, which the cloud passes; the cloud's virtual switch eats macvlan/ipvlan frames). The master is node
# 0's container address on that link; the second host's address comes from the environment (A5_ADDR) and is never
# written down. Who holds the cards is read with ops/sync5k_cards.sh; a start is refused on a card another process
# holds, and where ranks of this run are still alive.
# Layouts are written "nodes, ranks a card". STOP_AFTER ends the attempt, with a full checkpoint, once that many updates
# are consumed.
#   A5_ADDR=... sync5k_formal.sh start [STOP_AFTER]       a new run at the widest layout the free cards allow
#   A5_ADDR=... sync5k_formal.sh resume [STOP_AFTER]      continue at the widest layout the free cards allow
#   A5_ADDR=... sync5k_formal.sh start1 K [STOP_AFTER]    on one node, K ranks a card: SYNC5K_NODE=there (default) | here
#   A5_ADDR=... sync5k_formal.sh resume1 K [STOP_AFTER]
#   A5_ADDR=... sync5k_formal.sh start2 K [STOP_AFTER]    over two nodes, K ranks a card on each
#   A5_ADDR=... sync5k_formal.sh resume2 K [STOP_AFTER]
#   A5_ADDR=... sync5k_formal.sh switch                   one node -> two: STOP at the next update boundary, a full
#                                                        checkpoint, resume over both nodes at best_k2 a card — only
#                                                        when sync5k/best_k2 exists (a validated two-node layout)
#   A5_ADDR=... sync5k_formal.sh switch1 K                the same node, another count a card (the same stop and resume)
#   A5_ADDR=... sync5k_formal.sh shrink                   over two nodes, another job holds cards on one of them: STOP at
#                                                        the next update boundary, a full checkpoint, resume on the other
#                                                        node alone at best_k a card (several ranks a card leave no
#                                                        room beside them: 54 of 64 GB a card)
#   sync5k_formal.sh stop                                STOP file: checkpoint and exit at the next update boundary
#   sync5k_formal.sh status                              cursor, published weights, throughput, ranks and cards per node
#   SYNC5K_RUN/CFG/PREP/MAXUPD/MILESTONE override the defaults; SYNC5K_EXTRA appends train_sync arguments.
#   SYNC5K_DRY=1                                         print the commands of start1/resume1/start2/resume2, start nothing
#   SYNC5K_LOG_HERE, SYNC5K_LOG_NODE0, SYNC5K_LOG_NODE1   other logs for a run in another directory (SYNC5K_RUN)
# Since 2026-12-09 the arguments reach the launcher as an array, one element an argument, and quoted on the second host's
# shell: a learning-rate segment in SYNC5K_EXTRA (--extend-plan, a next training package) is one word that begins with "[",
# which an unquoted expansion would split and take for a pattern. The segment still carries no spaces: args() joins the
# arguments with spaces and splits them again.
S=/data/halo/diag/vla2/sync5k
RUN=${SYNC5K_RUN:-$S/runs/d5000_s42}
CFG=${SYNC5K_CFG:-$S/cfg/d5000_sync.yaml}
PREP=${SYNC5K_PREP:-$S/prep/d5000}
PORT=${PORT:-29500}
MASTER=$(bash /data/halo/ops/sync5k_crossnet.sh ip)
KEY=~/.ssh/id_rsa_jump
NAME=$(basename $RUN)
NODE=${SYNC5K_NODE:-there}
there(){ # there COMMAND: on the second host; its output without the address (SYNC5K_DRY: the command is only printed)
  if [ -n "${SYNC5K_DRY:-}" ]; then echo "DRY [there] $1"; return 0; fi
  ssh -n -i $KEY -o BatchMode=yes -o ConnectTimeout=15 "${A5_ADDR:?A5_ADDR is not set}" "$1" 2>&1 | sed -E "s/${A5_ADDR}/a5-host/g"
}
cards(){ # cards here|there: "<cards another process holds> <our processes>" (ops/sync5k_cards.sh)
  if [ "$1" = here ]; then bash /data/halo/ops/sync5k_cards.sh $NAME
  elif [ -n "${SYNC5K_DRY:-}" ]; then echo "0 0"            # a dry run does not ask the second host
  else echo "$(there "bash /data/halo/ops/sync5k_cards.sh $NAME" | tail -n 1)"; fi
}
free(){ # free here|there: no card of that host is held by another job
  local t o; read -r t o <<< "$(cards $1)"; [ "${t:-x}" = 0 ]
}
idle(){ # idle here|there: no process of this run is left on that host
  local t o; read -r t o <<< "$(cards $1)"; [ "${o:-x}" = 0 ]
}
node_ok(){ # node_ok here|there: a new attempt may start there
  local t o; read -r t o <<< "$(cards $1)"
  [ "${o:-x}" = 0 ] || { echo "$1: ${o} processes of $NAME are still alive: not starting another attempt" >&2; exit 3; }
  [ "${t:-x}" = 0 ] || { echo "$1: ${t} cards are held by other processes: not starting there" >&2; exit 3; }
}
both_ok(){
  [ -n "$MASTER" ] || { echo "this host's cross link is down" >&2; exit 1; }
  [ -n "$(there "bash /data/halo/ops/sync5k_crossnet.sh ip" | tail -n 1)" ] || { echo "the second host's cross link is down" >&2; exit 1; }
  node_ok here; node_ok there
}
bestk(){ local k; k=$(cat $S/best_k 2>/dev/null); echo "${k:-1}"; }
bestk2(){ local k; k=$(cat $S/best_k2 2>/dev/null); echo "${k:-1}"; }   # over two nodes: one rank a card until several are validated over the cross link
accum(){ # accum NODES K: micro-batches a rank; the 320 of an update over the ranks
  local r=$((8 * $1 * $2))
  [ $((320 % r)) = 0 ] || { echo "$1 node(s) with $2 ranks a card make $r ranks: 320 micro-batches do not split evenly" >&2; return 1; }
  echo $((320 / r))
}
args(){ # args ACCUM [EXTRA...]: train_sync's arguments
  local a=$1; shift
  echo "--config $CFG --run-dir $RUN --prep-dir $PREP --max-updates ${SYNC5K_MAXUPD:-6000} --accum $a --milestone-every ${SYNC5K_MILESTONE:-600} --log-every 10 --record-keys${SYNC5K_EXTRA:+ $SYNC5K_EXTRA}${*:+ $*}"
}
start(){ # start LOG COMMAND...: detached on this host, its output appended to LOG; SYNC5K_DRY only prints the command
  if [ -n "${SYNC5K_DRY:-}" ]; then echo "DRY [here] ${*:2}"; else setsid nohup "${@:2}" >> "$1" 2>&1 < /dev/null & fi
}
words(){ # words VAR ACCUM [EXTRA...]: train_sync's arguments in the array VAR, one element an argument
  local __line; __line=$(args "$2" "${@:3}")
  read -ra "$1" <<< "$__line"
}
runN(){ # runN NODE K [EXTRA...]: one node's eight cards, K ranks a card, inside its halo-npu container
  local node=$1 k=$2 a; shift 2
  a=$(accum 1 "$k") || exit 2
  local -a x; words x "$a" "$@"
  if [ "$node" = here ]; then
    start $S/logs/formal_here.launch.log env SYNC5K_RANKS_PER_CARD=$k SYNC5K_LOG=${SYNC5K_LOG_HERE:-$S/logs/formal_here.log} \
      bash /data/halo/ops/sync5k_launch.sh incontainer $((8 * k)) -- "${x[@]}"
    echo "$((8 * k)) ranks, $k a card, $a micro-batches a rank, started on this host; log ${SYNC5K_LOG_HERE:-$S/logs/formal_here.log}"
  else
    there "SYNC5K_RANKS_PER_CARD=$k SYNC5K_LOG=$S/logs/formal_there.log setsid nohup bash /data/halo/ops/sync5k_launch.sh \
           incontainer $((8 * k)) -- $(printf '%q ' "${x[@]}")>> $S/logs/formal_there.launch.log 2>&1 < /dev/null & echo started"
    echo "$((8 * k)) ranks, $k a card, $a micro-batches a rank, started on the second host; log $S/logs/formal_there.log"
  fi
}
run2(){ # run2 K [EXTRA...]: node 0 on this host, node 1 on the second, K ranks a card on each, over the cross link
  local k=$1 a; shift
  a=$(accum 2 "$k") || exit 2
  local -a x; words x "$a" "$@"
  local qx; qx=$(printf '%q ' "${x[@]}")              # quoted for the second host's shell
  start $S/logs/formal_node0.launch.log env SYNC5K_RANKS_PER_CARD=$k SYNC5K_NPROC=$((8 * k)) \
    SYNC5K_LOG=${SYNC5K_LOG_NODE0:-$S/logs/formal_node0.log} SYNC5K_NNODES=2 SYNC5K_NODE_RANK=0 \
    SYNC5K_MASTER=$MASTER SYNC5K_PORT=$PORT bash /data/halo/ops/sync5k_launch.sh crossnet 8 -- "${x[@]}"
  echo "node 0 (this host) started, log ${SYNC5K_LOG_NODE0:-$S/logs/formal_node0.log}"
  [ -n "${SYNC5K_DRY:-}" ] || sleep 15
  there "IP=\$(bash /data/halo/ops/sync5k_crossnet.sh ip);
        [ -n \"\$IP\" ] || { echo node-1-cross-link-down; exit 1; };
        SYNC5K_RANKS_PER_CARD=$k SYNC5K_NPROC=$((8 * k)) SYNC5K_LOG=${SYNC5K_LOG_NODE1:-$S/logs/formal_node1.log} SYNC5K_NNODES=2 SYNC5K_NODE_RANK=1 \
          SYNC5K_MASTER=$MASTER SYNC5K_PORT=$PORT setsid nohup bash /data/halo/ops/sync5k_launch.sh crossnet 8 -- $qx\
          >> $S/logs/formal_node1.launch.log 2>&1 < /dev/null &
        echo node-1-started"
  echo "node 1 (the second host) started: $((16 * k)) ranks over both, $k a card, $a micro-batches a rank"
}
two(){ [ -n "$(cat $S/best_k2 2>/dev/null)" ]; }   # a layout over two nodes is registered: without it two nodes at one rank a card are not faster than one node at best_k (20.8 against 20.2 s an update on d1000, 2026-12-08), and the run stays on one node
widest(){ # widest [EXTRA...]: the widest layout the free cards allow; best_k a card on one node, best_k2 over two nodes
  local k k2; k=$(bestk); k2=$(bestk2)
  idle here && idle there || { echo "processes of $NAME are still alive" >&2; exit 3; }
  if two && why=$( (both_ok) 2>&1 ); then echo "both nodes are free and linked: $((16 * k2)) ranks, $k2 a card"; run2 "$k2" "$@"
  elif free there; then echo "one node ($why): the second host, $((8 * k)) ranks, $k a card"; runN there "$k" "$@"
  elif free here; then echo "one node ($why): this host, $((8 * k)) ranks, $k a card"; runN here "$k" "$@"
  else echo "no node is free of other jobs ($why): nothing started" >&2; exit 4; fi
}
standstill(){ # standstill: STOP, wait until no rank is left on either node, lift the STOP again
  touch $RUN/STOP; echo "STOP written: the ranks checkpoint and exit at the next update boundary"
  local t0=$(date +%s)
  until idle here && idle there; do
    if [ $(( $(date +%s) - t0 )) -gt ${SYNC5K_SWITCH_WAIT_S:-2700} ]; then
      echo "the ranks did not exit within ${SYNC5K_SWITCH_WAIT_S:-2700} s; the STOP file stays" >&2; exit 5
    fi
    sleep 15
  done
  rm -f $RUN/STOP
}
where(){ # where: the one node our ranks run on ("here" | "there"), or nothing
  local ht ho tt to; read -r ht ho <<< "$(cards here)"; read -r tt to <<< "$(cards there)"
  if [ "${ho:-1}" = 0 ] && [ "${to:-1}" = 0 ]; then echo "no rank of $NAME is alive: resume or auto" >&2; return 2; fi
  if [ "${ho:-0}" != 0 ] && [ "${to:-0}" != 0 ]; then echo "ranks of $NAME run on both nodes already" >&2; return 2; fi
  [ "${ho:-1}" = 0 ] || [ "${ht:-1}" = 0 ] || { echo "this host: $ht cards are held by other processes" >&2; return 3; }
  [ "${to:-1}" = 0 ] || [ "${tt:-1}" = 0 ] || { echo "the second host: $tt cards are held by other processes" >&2; return 3; }
  [ "${ho:-0}" = 0 ] && echo there || echo here
}
case ${1:-} in
start)  widest ${2:+--stop-after $2} ;;
resume|auto) widest --resume ${2:+--stop-after $2} ;;
start1) k=${2:?ranks a card}; node_ok "$NODE"; runN "$NODE" "$k" ${3:+--stop-after $3} ;;
resume1) k=${2:?ranks a card}; node_ok "$NODE"; runN "$NODE" "$k" --resume ${3:+--stop-after $3} ;;
start2) k=${2:?ranks a card}; both_ok; run2 "$k" ${3:+--stop-after $3} ;;
resume2) k=${2:?ranks a card}; both_ok; run2 "$k" --resume ${3:+--stop-after $3} ;;
switch) [ -e $RUN/STOP ] && { echo "STOP file present: the run is being stopped by hand; switch does not resume over it" >&2; exit 2; }
        where >/dev/null || exit $?
        two || { echo "no layout over two nodes is registered (sync5k/best_k2 is not set): the run stays on one node"; exit 4; }
        standstill
        k=$(bestk2); why=$( (both_ok) 2>&1 ) || { echo "not resumed over two nodes ($why): the STOP is lifted, auto resumes when a node is free" >&2; exit 4; }
        echo "resumed over two nodes at $k a card"; run2 "$k" --resume ;;
shrink) [ -e $RUN/STOP ] && { echo "STOP file present: the run is being stopped by hand; shrink does not resume over it" >&2; exit 2; }
        node=
        if free here && ! free there; then node=here; elif free there && ! free here; then node=there; fi
        [ -n "$node" ] || { echo "no node is free of other processes on its own: the run is left as it is"; exit 4; }
        standstill
        node_ok "$node" || { echo "the STOP is lifted; auto resumes when a node is free"; exit 4; }
        echo "resumed on $node alone at $(bestk) a card"; runN "$node" "$(bestk)" --resume ;;
switch1) [ -e $RUN/STOP ] && { echo "STOP file present: the run is being stopped by hand; switch1 does not resume over it" >&2; exit 2; }
        k=${2:?ranks a card}; [ $((320 % (8 * k))) = 0 ] || { echo "$k ranks a card make $((8 * k)) ranks: 320 micro-batches do not split evenly" >&2; exit 2; }
        node=$(where) || exit $?
        standstill
        node_ok "$node" || { echo "the STOP is lifted; auto resumes when the node is free" >&2; exit 4; }
        runN "$node" "$k" --resume ;;
stop)   touch $RUN/STOP; echo "STOP written: the job checkpoints and exits at the next update boundary" ;;
status) echo "latest: $(cat $RUN/train_ckpt/latest 2>/dev/null || echo none)"
        python3 -c "
import json, sys
p = '$RUN/train_ckpt/' + open('$RUN/train_ckpt/latest').read().strip() + '/meta.json'
m = json.load(open(p))
print('checkpoint', m['checkpoint'], 'why', m['why'], '| successful', m['successful'], 'consumed', m['consumed'], 'skips', m['skips'], '| lr', m['lr'], '| made at', m['world_size'], 'ranks x', m['accum'], '| hosts', len(m['hosts']))
rows = [json.loads(l) for l in open('$RUN/updates.jsonl')]
r = rows[-1]
print('last update', r['update'], 'loss %.4f' % r['loss_mean'], 'norm %.3f' % r['grad_norm'], 'stepped', r['stepped'], '| %.1f s/update (slowest rank)' % max(r['time_s_by_rank']), '| data wait %.0f%%' % (100 * max(r['data_wait_s_by_rank']) / max(max(r['time_s_by_rank']), 1e-9)), '| %d ranks' % len(r['grad_norm_by_rank']))
n = len(rows)
print('updates recorded here:', n, '| mean %.1f s/update over the last 50' % (sum(max(x['time_s_by_rank']) for x in rows[-50:]) / min(50, n)))
left = m['successful'] and (6000 - m['successful']) * sum(max(x['time_s_by_rank']) for x in rows[-50:]) / min(50, n)
print('about %.1f h of updates left to 6000 at that pace' % (left / 3600 if left else -1))
" 2>/dev/null
        echo "published: $(cat $RUN/ckpt/PUBLISHED 2>/dev/null)"
        echo "best ranks a card: $(bestk); over two nodes: $(bestk2); cards here (held by others / ours): $(cards here); on the second host: $(cards there 2>/dev/null || echo unreachable)" ;;
*) echo "usage: A5_ADDR=... sync5k_formal.sh start|resume [STOP_AFTER] | start1|resume1 K [STOP_AFTER] | start2|resume2 K [STOP_AFTER] | switch | switch1 K | shrink | stop | status" >&2; exit 2 ;;
esac
