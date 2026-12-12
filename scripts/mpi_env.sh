# Sourced by the MPI scripts: HPC-X plus settings that work on art1/art2.
HPCX=${HPCX:-/opt/nvidia/hpc_sdk/Linux_x86_64/26.3/comm_libs/13.1/hpcx/hpcx-2.25.1}
set +u; source "$HPCX/hpcx-init.sh"; hpcx_load; set -u
# UCX's TCP transport hangs in MPI_Init on these nodes: use InfiniBand (rc) and shared memory only.
export UCX_TLS=rc,sm,self UCX_WARN_UNUSED_ENV_VARS=n
# Plain Open MPI collectives, so results do not depend on hcoll/ucc algorithm selection.
MPI_FLAGS=(--mca coll ^hcoll,ucc --mca coll_hcoll_enable 0)
