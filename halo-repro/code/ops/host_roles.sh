#!/bin/bash
# Role names of the four machines (code/README.md §2).  Sourced by every script that runs on the NPU and T4 hosts.
# The four values are the short aliases this line uses in labels and in file names: ledger directories, markers like
# release/done_<alias>, control files like <alias>_addr.  They come from hosts.env next to this file, or from
# $HALO_HOSTS.  Without a hosts.env the placeholders below are used, and nothing that reads an existing file finds it.
f="${HALO_HOSTS:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/hosts.env}"
[ -r "$f" ] && . "$f"
: "${NPU_A:=npu-a}" "${NPU_B:=npu-b}" "${GPU_A:=gpu-a}" "${GPU_B:=gpu-b}"
export NPU_A NPU_B GPU_A GPU_B
