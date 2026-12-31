#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# R27 (Mac side): a FRESH start of the real training run: GPU-A's share server and driver, GPU-B's worker, from
# random weights. It refuses when a driver state already exists (a restart after a crash must keep it: start the
# driver by hand as this script's last step does, without the removals).
#   r27_start.sh [NENV_PER_NODE]        default 1024 (2,048 environments over the two T4s)
W=$HALO_WORKSPACE
IP2=$GPU_B_ADDR
IP1=$(ssh -o ConnectTimeout=25 -o BatchMode=yes "$GPU_A_SSH" 'hostname -I | awk "{print \$1}"')
NENV=${1:-1024}
MASK='s/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g'
# GPU-A: dry run off, share directory and addresses, share server on
ssh -o BatchMode=yes "$GPU_A_SSH" "for p in \$(pgrep -f 'r27_driver.s[h]'); do kill \$p 2>/dev/null; done; sleep 1
  for q in \$(pgrep -f 'r27_ddp_nod[e]|r27_train_singl[e]|scripts/rsl_rl/train.p[y]|bin/torchru[n]|scripts/rsl_rl/r27_eval.p[y]'); do G=\$(ps -o pgid= -p \$q | tr -d ' '); kill -KILL -- -\$G 2>/dev/null; done
  [ -e /data/halo/diag/r27/driver_state.json ] && { echo 'GPU-A: a driver state exists already: not a fresh start, nothing done'; exit 1; }
  rm -f /data/halo/diag/r27/job_number /data/halo/diag/r27/progress.jsonl /data/halo/diag/r27/STOP /data/halo/diag/r27/PAUSE; rm -rf /data/halo/diag/r27/eval/* /data/halo/diag/r27/logs/motion_report_seg*
  R27=/data/halo/diag/r27_dry bash /data/halo/ops/r27_share_server.sh stop >/dev/null
  D=/data/halo/diag/r27; mkdir -p \$D/share/ctrl \$D/share/ckpt \$D/share/xfer \$D/logs \$D/tmp \$D/eval
  [ -d \$D/xfer ] && [ ! -d \$D/share/xfer ] && mv \$D/xfer \$D/share/xfer
  mkdir -p /data/halo/_to_delete/r27_xfer_tars_20261201; mv \$D/share/xfer/*.tar \$D/share/xfer/SHA256SUMS /data/halo/_to_delete/r27_xfer_tars_20261201/ 2>/dev/null
  ls -d /data/halo/data/r27/train_p* | wc -l
  echo $IP1 > \$D/master_addr; echo $IP2 > \$D/${GPU_B}_addr
  R27=\$D bash /data/halo/ops/r27_share_server.sh start
  echo \"${GPU_A}: driver_state=\$(cat \$D/driver_state.json 2>/dev/null | tr -d '\n ' | cut -c1-80)\"" 2>&1 | sed -E "$MASK"
# GPU-B: dry-run worker and its status server off, real worker on
ssh -o BatchMode=yes "$NPU_A_SSH" "ssh -o BatchMode=yes -o ConnectTimeout=15 root@$IP2 'R27=/data/halo/diag/r27_dry bash /data/halo/ops/r27_worker_ctl.sh stop >/dev/null; for p in \$(pgrep -f \"r27_worker.s[h]\"); do kill \$p 2>/dev/null; done; P=\$(ss -ltnp 2>/dev/null | grep \":18766 \" | grep -oE \"pid=[0-9]+\" | head -1 | cut -d= -f2); [ -n \"\$P\" ] && kill \$P; sleep 2; D=/data/halo/diag/r27; mkdir -p \$D/logs \$D/tmp \$D/eval \$D/status; echo $IP1 > \$D/master_addr; R27=\$D bash /data/halo/ops/r27_worker_ctl.sh start; sleep 2; tail -n 1 \$D/worker.log'" 2>&1 | sed -E "$MASK"
# GPU-A: the driver (the training folders as they exist after the split)
TRAIN_DIRS=$(ssh -o BatchMode=yes "$GPU_A_SSH" "ls -d /data/halo/data/r27/train_p* | tr '\n' ' '")
ssh -o BatchMode=yes "$GPU_A_SSH" "D=/data/halo/diag/r27; setsid -f bash -c \"R27=\$D NENV=$NENV NENV_SINGLE=2048 EVAL_N=40 FIRST_EVAL=200 EVAL_EVERY=500 RUN=r27_main_s42 DATA_ARGS='--motion_data_folder $TRAIN_DIRS' exec bash /data/halo/ops/r27_driver.sh > \$D/driver.log 2>&1\"; sleep 4; echo \"${GPU_A}: driver pid \$(pgrep -f 'r27_driver.s[h]' | head -1)\"; tail -n 3 \$D/driver.log | cut -c1-200" 2>&1 | sed -E "$MASK"
echo "real run started $(date -Iseconds)"
