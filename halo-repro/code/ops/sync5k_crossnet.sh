#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# The cross-node link of the synchronous job (2026-12-04, after the night's findings, in order of elimination):
#  - a --network host container cannot touch the NPUs: the driver's UDA layer rejects every open from the host
#    network namespace ("uda_occupy_dev_by_ns Conflict open udevid", aclInit error 507899, identical on both hosts);
#  - a FRESHLY created container fails too (any network mode; same image, env, mounts — full inspect diff verified),
#    while another container holds the cards, so new containers are a gamble;
#  - the hosts are cloud VMs whose virtual switch filters: macvlan frames (unknown source MAC) never leave the VM,
#    and ipvlan's ARP requests arrive but the replies are swallowed (port security / security groups);
#  - so the ranks run in the EXISTING halo-npu containers (proven device access) and the cross-node traffic goes
#    through a VXLAN tunnel between the two HOSTS — outer packets are plain host-to-host UDP, which the cloud
#    passes (proven) — bridged into the containers with a veth. One tunnel, one bridge, one veth per host, all
#    reversible with "rm"; the interface inside the containers is always peer-halo, and HCCL pins to it
#    (HCCL_SOCKET_IFNAME in ops/sync5k_launch.sh crossnet).
#   SYNC5K_CROSS_IP=<address on that subnet> SYNC5K_PEER=<the other host's LAN address> sync5k_crossnet.sh start
#   sync5k_crossnet.sh ip     the container's address on the link (empty = not up)
#   sync5k_crossnet.sh rm     take it all down
NET=${CROSSNET_SUBNET:?the subnet of the tunnel between the two NPU hosts, from hosts.env}
VX=vx-halo
BR=br-halo
VETH=veth-halo
PEERIF=peer-halo
case ${1:-} in
start)
  : "${SYNC5K_CROSS_IP:?SYNC5K_CROSS_IP is not set (the container's address on $NET)}"
  : "${SYNC5K_PEER:?SYNC5K_PEER is not set (the other host's LAN address)}"
  DEV=$(ip route get "$SYNC5K_PEER" | awk '{for (i = 1; i <= NF; i++) if ($i == "dev") {print $(i + 1); exit}}')
  [ -n "$DEV" ] || { echo "no route to $SYNC5K_PEER" >&2; exit 1; }
  ip link show $VX >/dev/null 2>&1 || ip link add $VX type vxlan id 2026 dstport 8472 remote "$SYNC5K_PEER" dev $DEV
  ip link show $BR >/dev/null 2>&1 || ip link add $BR type bridge
  ip link set $VX master $BR 2>/dev/null
  ip link set $BR up
  ip link set $VX up
  CPID=$(docker inspect -f "{{.State.Pid}}" halo-npu)
  if ! nsenter -t $CPID -n ip link show $PEERIF >/dev/null 2>&1; then
    ip link add $VETH type veth peer name $PEERIF
    ip link set $VETH master $BR
    ip link set $VETH up
    ip link set $PEERIF netns $CPID
    nsenter -t $CPID -n ip addr add "$SYNC5K_CROSS_IP/24" dev $PEERIF
  fi
  nsenter -t $CPID -n ip link set $PEERIF up
  # The path's details that cost the night of 2026-12-04: the bridge and veth default to MTU 1500 while the VXLAN
  # device is 1450 (oversized frames die silently); veth checksum offload produces bad TCP checksums under VXLAN;
  # and with net.bridge.bridge-nf-call-iptables=1 (docker's setting) the host's FORWARD chain — policy DROP, rules
  # only for docker's own bridges — eats every IP packet crossing this one while ARP passes. All three are set per
  # link here and undone by rm.
  ip link set $BR mtu 1450
  ip link set $VETH mtu 1450
  nsenter -t $CPID -n ip link set $PEERIF mtu 1450
  ethtool -K $VETH rx off tx off tso off gso off gro off 2>/dev/null
  nsenter -t $CPID -n ethtool -K $PEERIF rx off tx off tso off gso off gro off 2>/dev/null
  iptables -C FORWARD -i $BR -j ACCEPT 2>/dev/null || iptables -I FORWARD -i $BR -j ACCEPT
  iptables -C FORWARD -o $BR -j ACCEPT 2>/dev/null || iptables -I FORWARD -o $BR -j ACCEPT
  sleep 2
  echo "halo-npu: $(bash "$0" ip) on $PEERIF; tunnel $VX over $DEV -> $SYNC5K_PEER"
  ;;
ip)
  CPID=$(docker inspect -f "{{.State.Pid}}" halo-npu)
  nsenter -t $CPID -n ip -4 -o addr show $PEERIF 2>/dev/null | awk '{split($4, a, "/"); print a[1]}'
  ;;
rm)
  while iptables -C FORWARD -i $BR -j ACCEPT 2>/dev/null; do iptables -D FORWARD -i $BR -j ACCEPT; done
  while iptables -C FORWARD -o $BR -j ACCEPT 2>/dev/null; do iptables -D FORWARD -o $BR -j ACCEPT; done
  ip link del $VETH 2>/dev/null
  ip link del $BR 2>/dev/null
  ip link del $VX 2>/dev/null
  echo "cross link down"
  ;;
*) echo "usage: SYNC5K_CROSS_IP=... SYNC5K_PEER=... sync5k_crossnet.sh start|ip|rm" >&2; exit 2 ;;
esac
