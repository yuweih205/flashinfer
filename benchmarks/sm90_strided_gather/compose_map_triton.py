"""Private benchmark-only fusion of logical-route to physical-row mapping."""

import triton
import triton.language as tl


@triton.jit
def _compose_map(
    logical_map, recv_rows, physical_map, n, TOPK: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = row < n
    expanded = tl.load(logical_map + row, active, other=0)
    physical = tl.load(recv_rows + expanded // TOPK, active, other=0)
    result = physical * TOPK + expanded % TOPK
    tl.store(physical_map + row, result.to(tl.int32), active)


def compose_physical_map(logical_map, recv_rows, out, topk):
    n = logical_map.numel()
    if n:
        _compose_map[(triton.cdiv(n, 256),)](
            logical_map, recv_rows, out, n, TOPK=topk, BLOCK=256, num_warps=4
        )
