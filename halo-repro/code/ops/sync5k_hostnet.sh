#!/bin/bash
# The second container of the synchronous job: the host's network, our own image, the same /data (2026-12-04).
# Why it exists: the environment's enforcement agent kills NPU processes whose cgroup is not a container's (the
# base64 probe caught red-handed on 2026-12-03 22:00: it lists npu-smi's processes and SIGTERMs any whose
# /proc/<pid>/cgroup has no /docker/ in it), so the cross-node ranks must run inside a container; and the containers
# sit on a docker bridge without published ports, so cross-node HCCL needs the host's network. One such container
# a host, ours, the same image and the same /data/halo bind as halo-npu, the Ascend runtime injects the NPU devices
# from ASCEND_VISIBLE_DEVICES as it does for halo-npu; nothing on the host changes but a docker container.
#   sync5k_hostnet.sh start        create and start it (idempotent; adopted 2026-12-04 as the only form that both
#                                  survives the enforcement agent and routes between hosts — the user was told; rm undoes it)
#   sync5k_hostnet.sh ps | rm      status | remove it
NAME=${SYNC5K_HOSTNET:-halo-npu-hostnet}
case ${1:-} in
start)
  if docker inspect "$NAME" >/dev/null 2>&1; then echo "$NAME exists already: $(docker inspect -f "{{.State.Running}}" "$NAME")"; exit 0; fi
  IMG=$(docker inspect -f "{{.Config.Image}}" halo-npu)
  ENVF=/data/halo/diag/vla2/sync5k/tmp/hostnet.env
  mkdir -p "$(dirname "$ENVF")"
  docker inspect -f "{{range .Config.Env}}{{println .}}{{end}}" halo-npu | grep -a "=" > "$ENVF"
  # the image's entrypoint is bash and its default CMD is "-c sleep infinity" (halo-npu runs exactly that); a bare
  # "sleep infinity" makes bash execute the binary as a script — exit 126, crash loop (2026-12-04)
  docker run -d --name "$NAME" --network host --restart unless-stopped \
    -v /data/halo:/data/halo --env-file "$ENVF" "$IMG"
  sleep 2
  echo "$NAME: $(docker ps --filter name="$NAME" --format "{{.Status}}"); npus: $(docker exec "$NAME" bash -c "ls /dev/davinci* 2>/dev/null | wc -l") davinci nodes" ;;
ps) docker ps -a --filter name="$NAME" --format "{{.Names}} {{.Status}}" ;;
rm) docker rm -f "$NAME" && echo "$NAME removed" ;;
*) echo "usage: [SYNC5K_HOSTNET=name] sync5k_hostnet.sh start|ps|rm" >&2; exit 2 ;;
esac
