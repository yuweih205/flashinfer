"""Single-GPU synthetic receive-slab consumer; no DeepEP dispatch/combine.

Run with an installed FlashInfer 0.7.4+ runtime. Only the two pinned SM90
modules are loaded from this private bundle; site-packages is never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

UPSTREAM = "8b95baaf18fca504ec438732b5f4258d13aadf92"
HOST = "flashinfer.fused_moe.cute_dsl.sm90_contiguous_gather_grouped_gemm_act_fusion"
KERNEL = (
    "flashinfer.fused_moe.cute_dsl.hopper.contiguous_gather_grouped_gemm_act_fusion"
)


def rank_segment_layout(tokens, hidden, topk, peers=8):
    """DeepEP v2.6 non-deterministic compact layout, with synthetic counts."""
    assert tokens > 0 and peers > 0 and hidden * 2 % 32 == 0
    counts = [tokens // peers + int(rank < tokens % peers) for rank in range(peers)]
    capacity = (2 * tokens + peers - 1) // peers
    indices = [
        rank * capacity + row
        for rank, count in enumerate(counts)
        for row in range(count)
    ]
    # TokenLayout(hidden_bytes, num_sf_bytes=0, topk, with_metadata=True),
    # get_num_bytes<false>(): align each field to 32 B, total to 64 B.
    metadata_bytes = topk * 8 + (1 + topk) * 4
    metadata_aligned = (metadata_bytes + 31) // 32 * 32
    stride_bytes = (hidden * 2 + metadata_aligned + 63) // 64 * 64
    return indices, {
        "row_order": "rank-segmented",
        "peers": peers,
        "recv_counts_per_peer": counts,
        "num_max_tokens_per_rank": capacity,
        "physical_rows": peers * capacity,
        "row_stride_elements": stride_bytes // 2,
        "storage_offset_elements": 0,
        "metadata_bytes": metadata_bytes,
        "token_stride_bytes": stride_bytes,
        "formula": "rank * num_max_tokens_per_rank + local_row",
        "scope": "synthetic balanced counts; native non-deterministic compact row order and TokenLayout stride",
    }


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_backends(bundle):
    # Import shared helpers from the existing wheel first. The kernel body at
    # this pin is identical to v0.7.4; the baseline host retains main's TVM-FFI.
    importlib.import_module("flashinfer.fused_moe.cute_dsl.hopper")
    modules = {}
    hashes = {}
    for arm, directory in (("baseline", "baseline"), ("candidate", "overlay")):
        for name in (KERNEL, HOST):
            path = bundle / directory / (name.replace(".", "/") + ".py")
            hashes[f"{directory}/{name}"] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            module = load_file(name + "_borrowed_" + arm, path)
            sys.modules[name] = module
        modules[arm] = module
    # The saved baseline function retains its original globals/class/cache.
    return modules, hashes


def digest(tensor):
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def exact(a, b, label):
    assert a.shape == b.shape and a.dtype == b.dtype, label
    if a.numel():
        assert torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        ), label


def summarize_pairs(raw, pairs, cycles):
    summaries = []
    for a, b in pairs:
        paired = []
        for cycle in range(cycles):
            rows = [r for r in raw if r["pair"] == [a, b] and r["cycle"] == cycle]
            assert len(rows) == 4 and sorted(r["leg"] for r in rows) == [0, 1, 2, 3]
            record = {"cycle": cycle}
            for metric in ("gpu_ms_per_call", "wall_ms_per_call"):
                lhs = [r[metric] for r in rows if r["arm"] == a]
                rhs = [r[metric] for r in rows if r["arm"] == b]
                assert len(lhs) == len(rhs) == 2
                ma, mb = statistics.mean(lhs), statistics.mean(rhs)
                record[metric] = {
                    "baseline": ma,
                    "candidate": mb,
                    "candidate_over_baseline": mb / ma,
                    "delta_percent": 100 * (mb / ma - 1),
                }
            paired.append(record)
        summary = {"pair": [a, b], "cycles": paired}
        for metric in ("gpu_ms_per_call", "wall_ms_per_call"):
            ratios = [r[metric]["candidate_over_baseline"] for r in paired]
            summary[metric] = {
                "median_candidate_over_baseline": statistics.median(ratios),
                "min_candidate_over_baseline": min(ratios),
                "max_candidate_over_baseline": max(ratios),
                "candidate_faster_cycles": sum(r < 1 for r in ratios),
                "total_cycles": cycles,
            }
        summaries.append(summary)
    return summaries


class Case:
    def __init__(
        self,
        modules,
        tokens,
        hidden,
        intermediate,
        experts,
        topk,
        seed,
        row_padding=32,
        offset=8,
        skew=False,
        row_order="random",
    ):
        self.tokens, self.hidden, self.intermediate = tokens, hidden, intermediate
        self.experts, self.topk, self.seed = experts, topk, seed
        self.modules = modules
        self.tile = 128
        g = torch.Generator(device="cpu").manual_seed(seed)
        # Each logical received row has unique storage; routing may read it
        # repeatedly. Holes, row padding and offset are poisoned with NaNs.
        physical_rows = tokens * 2 + 17
        physical_cpu = torch.randperm(physical_rows, generator=g)[:tokens]
        self.layout = {
            "row_order": "random",
            "physical_rows": physical_rows,
            "row_stride_elements": hidden + row_padding,
            "storage_offset_elements": offset,
        }
        if row_order == "rank-segmented":
            # Consume the same RNG draw above even though this map replaces it:
            # logical input, weights and routes retain the r1 fingerprints.
            indices, self.layout = rank_segment_layout(tokens, hidden, topk)
            physical_cpu = torch.tensor(indices, dtype=torch.int64)
            physical_rows = self.layout["physical_rows"]
            row_padding = self.layout["row_stride_elements"] - hidden
            offset = 0
        logical_cpu = (
            torch.randn(tokens, hidden, generator=g) / hidden**0.25
        ).bfloat16()
        self.storage = torch.full(
            (physical_rows, hidden + row_padding),
            float("nan"),
            dtype=torch.bfloat16,
            device="cuda",
        )
        self.slab = self.storage[:, offset : offset + hidden]
        self.physical = physical_cpu.cuda()
        self.slab[self.physical] = logical_cpu.cuda()
        self.compact = torch.empty(tokens, hidden, dtype=torch.bfloat16, device="cuda")
        torch.index_select(self.slab, 0, self.physical, out=self.compact)
        self.compact_reference = self.compact.clone()
        wg_cpu = (
            torch.randn(experts, 2 * intermediate, hidden, generator=g) / hidden**0.25
        ).bfloat16()
        self.wg = wg_cpu.cuda()
        self.weights = modules["candidate"].interleave_up_gate_sm90(self.wg)
        if skew:
            ids = torch.arange(topk).expand(tokens, -1).clone()
        else:
            ids = torch.rand(tokens, experts, generator=g).topk(topk, dim=1).indices

        # Fixed expert-sorted metadata has moe_sort's contract. Construct on
        # CPU to keep this consumer-only test independent of C++ routing JIT.
        expanded = ids.reshape(-1)
        tile_experts, limits, mapping, valid, row_expert = [], [], [], [], []
        for e in range(experts):
            entries = torch.nonzero(expanded == e).flatten().tolist()
            padded = (len(entries) + self.tile - 1) // self.tile * self.tile
            base = len(mapping)
            tile_experts.extend([e] * (padded // self.tile))
            limits.extend([base + len(entries)] * (padded // self.tile))
            mapping.extend(entries + [0] * (padded - len(entries)))
            valid.extend([True] * len(entries) + [False] * (padded - len(entries)))
            row_expert.extend([e] * padded)
        self.permuted_m = len(mapping)
        self.tile_experts = torch.tensor(tile_experts, dtype=torch.int32, device="cuda")
        self.limits = torch.tensor(limits, dtype=torch.int32, device="cuda")
        self.logical_map = torch.tensor(mapping, dtype=torch.int32, device="cuda")
        self.valid = torch.tensor(valid, dtype=torch.bool, device="cuda")
        self.row_expert = torch.tensor(row_expert, device="cuda")
        self.num_tiles = torch.tensor(
            [len(tile_experts)], dtype=torch.int32, device="cuda"
        )
        self.logical_rows = (self.logical_map.long() // topk).contiguous()
        self.slots = (self.logical_map.long() % topk).contiguous()
        self.map_tmp64 = torch.empty(self.permuted_m, dtype=torch.int64, device="cuda")
        self.physical_map = torch.empty_like(self.logical_map)
        self.compose_map()
        self.expected_physical_map = self.physical_map.clone()
        self.outputs = {
            a: torch.full(
                (self.permuted_m, intermediate),
                float("nan"),
                dtype=torch.bfloat16,
                device="cuda",
            )
            for a in (
                "materialized",
                "borrowed",
                "borrowed_map_each_call",
                "borrowed_triton_map_each_call",
                "compact_control",
                "patched_compact_control",
            )
        }
        self.fingerprints = {
            "logical_input": digest(logical_cpu),
            "weights": digest(wg_cpu),
            "routes": digest(ids),
            "physical_rows": digest(physical_cpu),
        }

    def compose_map(self):
        # An explicit, conservative four-op integration cost. A framework can
        # instead produce this map together with its existing routing metadata.
        torch.index_select(self.physical, 0, self.logical_rows, out=self.map_tmp64)
        self.map_tmp64.mul_(self.topk).add_(self.slots)
        self.physical_map.copy_(self.map_tmp64)

    def run(self, arm):
        if arm == "materialized":
            torch.index_select(self.slab, 0, self.physical, out=self.compact)
        if arm == "borrowed_map_each_call":
            self.compose_map()
        if arm == "borrowed_triton_map_each_call":
            self.modules["compose_map"].compose_physical_map(
                self.logical_map, self.physical, self.physical_map, self.topk
            )
        borrowed = arm.startswith("borrowed")
        module = self.modules[
            "candidate" if borrowed or arm == "patched_compact_control" else "baseline"
        ]
        return module.sm90_contiguous_gather_grouped_gemm_act_fusion(
            self.slab if borrowed else self.compact,
            self.weights,
            self.tile_experts,
            self.limits,
            self.physical_map if borrowed else self.logical_map,
            self.num_tiles,
            out=self.outputs[arm],
            topk=self.topk,
            permuted_m=self.permuted_m,
            tile_shape_mn=(self.tile, 128),
            cluster_shape_mn=(1, 1),
            swizzle_size=1,
            enable_pdl=False,
        )

    def validate(self):
        baseline = self.run("materialized")[self.valid].clone()
        for arm in self.outputs:
            exact(self.run(arm)[self.valid], baseline, arm)
            if arm == "borrowed_triton_map_each_call":
                exact(
                    self.physical_map, self.expected_physical_map, "fused physical map"
                )
        torch.cuda.synchronize()
        # Independent torch FP32 projection + SiLU, with a single BF16 output
        # rounding. This follows FlashInfer's fusion, not DeepGEMM's BF16 FC1.
        max_abs, error_sq, ref_sq = 0.0, 0.0, 0.0
        for e in range(self.experts):
            rows = torch.nonzero(self.valid & (self.row_expert == e)).flatten()
            if rows.numel() == 0:
                continue
            x = self.compact_reference[self.logical_rows[rows]].float()
            gate = x @ self.wg[e, : self.intermediate].float().T
            up = x @ self.wg[e, self.intermediate :].float().T
            ref = (torch.nn.functional.silu(gate) * up).bfloat16().float()
            actual = self.outputs["borrowed"][rows].float()
            torch.testing.assert_close(actual, ref, atol=0.2, rtol=0.03)
            delta = actual - ref
            max_abs = max(max_abs, float(delta.abs().max()))
            error_sq += float(delta.square().sum())
            ref_sq += float(ref.square().sum())
        self.reference = baseline
        return {
            "bytewise_all_five_arms": True,
            "bytewise_all_six_arms": True,
            "triton_physical_map_bytewise_equal": True,
            "valid_rows": int(self.valid.sum()),
            "oracle": "FP32 torch projections and SiLU; BF16 final output; TF32 disabled",
            "oracle_atol": 0.2,
            "oracle_rtol": 0.03,
            "max_abs": max_abs,
            "relative_l2": (error_sq / max(ref_sq, 1e-30)) ** 0.5,
            "valid_output_sha256": digest(baseline),
        }

    def time_block(self, arm, repeats):
        begin, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        torch.cuda.synchronize()
        before = time.perf_counter()
        begin.record()
        for _ in range(repeats):
            self.run(arm)
        end.record()
        end.synchronize()
        wall = (time.perf_counter() - before) * 1000 / repeats
        gpu = begin.elapsed_time(end) / repeats
        # Outside the timed region; every timed block checks the final output.
        exact(self.outputs[arm][self.valid], self.reference, f"timed {arm}")
        if arm == "borrowed_triton_map_each_call":
            exact(
                self.physical_map,
                self.expected_physical_map,
                "timed fused physical map",
            )
        return {
            "arm": arm,
            "repeats": repeats,
            "gpu_ms_per_call": gpu,
            "wall_ms_per_call": wall,
            "final_output_bytewise_checked": True,
        }

    def check_consumer_stream(self):
        ready, read_done = torch.cuda.Event(), torch.cuda.Event()
        producer = torch.cuda.current_stream()
        consumer = torch.cuda.Stream()
        ready.record(producer)
        with torch.cuda.stream(consumer):
            consumer.wait_event(ready)
            self.run("borrowed")
            read_done.record(consumer)
        producer.wait_event(read_done)
        self.storage.fill_(float("nan"))
        torch.cuda.synchronize()
        exact(
            self.outputs["borrowed"][self.valid],
            self.reference,
            "consumer stream before reuse",
        )
        self.slab[self.physical] = self.compact_reference
        return {
            "event_ordered_synthetic_slab_reuse": True,
            "real_deepep_lease_tested": False,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--tokens", type=int, nargs="+", default=[1024, 8192])
    p.add_argument("--cycles", type=int, default=8)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument(
        "--row-order", choices=("random", "rank-segmented"), default="random"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if min(args.tokens + [args.cycles, args.repeats, args.warmup]) <= 0:
        p.error("tokens/cycles/repeats/warmup must be positive")
    os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    global torch
    import torch

    assert torch.cuda.is_available(), "CUDA required"
    assert torch.cuda.get_device_capability() == (9, 0), "SM90 only"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    modules, hashes = load_backends(args.bundle.resolve())
    map_path = args.bundle.resolve() / "compose_map_triton.py"
    modules["compose_map"] = load_file("_fi_borrowed_compose_map", map_path)
    hashes["compose_map_triton.py"] = hashlib.sha256(map_path.read_bytes()).hexdigest()
    report = {
        "status": "RUNNING",
        "upstream": UPSTREAM,
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "row_order": args.row_order,
        "source_sha256": hashes,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": importlib.metadata.version("triton"),
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": [9, 0],
        "flashinfer_distribution": importlib.metadata.version("flashinfer-python"),
        "scope": "single GPU synthetic received slab, GEMM1 + fused SwiGLU only",
        "excluded": [
            "DeepEP communication",
            "GEMM2",
            "route weighting/combine",
            "full model",
            "CUDA Graph",
            "real receive-buffer lease",
        ],
        "timing": "CUDA events and synchronized wall clock, warm fixed buffers; no L2 flush",
        "mapping": "precomputed, four-torch-op per-call, and one-Triton-kernel per-call maps all reported; map rebuild included in each timed call",
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    hidden, intermediate, experts, topk = (
        (256, 256, 4, 2) if args.smoke else (2048, 768, 16, 8)
    )
    tokens_list = [23, 129] if args.smoke else args.tokens
    cycles, repeats, warmup = (
        (2, 3, 2) if args.smoke else (args.cycles, args.repeats, args.warmup)
    )
    for tokens in tokens_list:
        case = Case(
            modules,
            tokens,
            hidden,
            intermediate,
            experts,
            topk,
            args.seed + tokens,
            row_order=args.row_order,
        )
        checks = case.validate()
        checks.update(case.check_consumer_stream())
        for _ in range(warmup):
            for arm in case.outputs:
                case.run(arm)
        raw = []
        pairs = [
            ("materialized", "borrowed"),
            ("materialized", "borrowed_map_each_call"),
            ("materialized", "borrowed_triton_map_each_call"),
            ("compact_control", "patched_compact_control"),
        ]
        for cycle in range(cycles):
            for a, b in pairs:
                order = (a, b, b, a) if cycle % 2 == 0 else (b, a, a, b)
                for leg, arm in enumerate(order):
                    raw.append(
                        {
                            "cycle": cycle,
                            "pair": [a, b],
                            "leg": leg,
                            **case.time_block(arm, repeats),
                        }
                    )
        medians = {
            arm: statistics.median(r["gpu_ms_per_call"] for r in raw if r["arm"] == arm)
            for arm in case.outputs
        }
        report["cases"].append(
            {
                "tokens_logical_received": tokens,
                "hidden": hidden,
                "intermediate": intermediate,
                "experts": experts,
                "topk": topk,
                "slab_shape": list(case.slab.shape),
                "slab_stride": list(case.slab.stride()),
                "storage_offset": case.slab.storage_offset(),
                "receive_layout": case.layout,
                "fingerprints": case.fingerprints,
                "checks": checks,
                "cycles": cycles,
                "raw_blocks": raw,
                "paired_cycle_metrics": summarize_pairs(raw, pairs, cycles),
                "median_gpu_ms": medians,
                "materialized_over_borrowed": medians["materialized"]
                / medians["borrowed"],
                "materialized_over_borrowed_map_each_call": medians["materialized"]
                / medians["borrowed_map_each_call"],
                "materialized_over_borrowed_triton_map_each_call": medians[
                    "materialized"
                ]
                / medians["borrowed_triton_map_each_call"],
            }
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps({"tokens": tokens, "checks": checks, "median_gpu_ms": medians}),
            flush=True,
        )
        del case
    # Separate skew/tail/offset controls; these are correctness-only.
    report["extra_correctness"] = []
    for padding, offset in ((8, 0), (32, 8)):
        case = Case(modules, 17, 264, 64, 4, 2, 987, padding, offset, skew=True)
        report["extra_correctness"].append(
            {
                "padding": padding,
                "offset": offset,
                "receive_layout": case.layout,
                **case.validate(),
            }
        )
        del case
    report["status"] = "PASS"
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("FLASHINFER_BORROWED_SM90_ALL_PASS", flush=True)


if __name__ == "__main__":
    main()
