#!/bin/bash
# Run a command with our halo-npu container's filesystem, devices and environment, but the HOST's network (2026-12-03).
#   sync5k_exec.sh COMMAND [ARG ...]          (host side of NPU-A or of the second NPU host; run as root)
# The containers are on a docker bridge without published ports, so the ranks of a cross-node job could not accept
# each other's connections from inside them (torchrun's store and HCCL's rank-to-rank sockets). This starts the
# command on the host and enters the container's mount, UTS, IPC and PID namespaces with nsenter, leaving the network
# that of the host; the environment is the container's own (docker inspect). Nothing is added to the host and no
# second container is needed. The user chose this form on 2026-12-03 ("那就先用 1").
# The command runs with the container's working directory conventions unset: give absolute paths.
# SYNC5K_ENV="K=V K=V" adds variables on top of the container's environment (e.g. HCCL_OVER_TCP=1).
set -u
NAME=${HALO_CONTAINER:-halo-npu}
D=/data/halo/diag/vla2/sync5k/tmp; mkdir -p "$D"
[ $# -ge 1 ] || { echo "usage: sync5k_exec.sh COMMAND [ARG ...]" >&2; exit 2; }
PID=$(docker inspect -f '{{.State.Pid}}' "$NAME") || exit 1
[ -n "$PID" ] && [ "$PID" != 0 ] || { echo "container $NAME is not running" >&2; exit 1; }
ENVF=$D/env_$(hostname | tr -c 'A-Za-z0-9._-' '_').sh
docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$NAME" | grep -a '=' | sed -e 's/'"'"'/'"'"'\\'"'"''"'"'/g' -e "s/^/export '/" -e 's/$/'"'"'/' > "$ENVF"
CMD=$(printf '%q ' "$@")
LOOP=""                                        # SYNC5K_ENV="K=V K=V": a few variables on top of the container's environment
if [ -n "${SYNC5K_ENV:-}" ]; then LOOP="for kv in $(printf '%q ' $SYNC5K_ENV); do export \"\$kv\"; done;"; fi
exec nsenter -t "$PID" -m -u -i -p -- /bin/bash -c "set -a; . '$ENVF'; set +a; unset HALO_CONTAINER; $LOOP exec $CMD"
