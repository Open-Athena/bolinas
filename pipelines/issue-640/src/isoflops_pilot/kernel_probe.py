"""Micro-profiler for small/medium Bi-Mamba-2 MoE widths (d=384, 512, 768) on 1x H100."""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as F
from marin_dna.backends.engine import BiMamba2MoeRuntime
from marin_dna.backends.ops import (
    BackendConfig,
    ConvBackendKind,
    MoeBackendKind,
    SsdBackendKind,
    TritonGroupedBlockOps,
)
from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
from marin_dna.models.bimamba_moe.flops import compute_flops
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic
from torch.profiler import ProfilerActivity, profile

from isoflops_pilot.runner import ensure_python_include_path
from isoflops_pilot.s3_bus import BusClient

BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp640/r1a"


def bench_width(d: int, mb: int, *, compile_blocks: bool = False) -> dict[str, Any]:
    h = ScalingHeuristic()
    spec = h.build_model_spec(d)
    fb = compute_flops(spec)
    device = torch.device("cuda:0")
    cfg = BiMamba2MoeConfig.from_spec(spec)
    model = BiMamba2MoeForMaskedLM(cfg).to(device)
    ops = TritonGroupedBlockOps(
        BackendConfig(
            ssd=SsdBackendKind.TRITON,
            moe=MoeBackendKind.GROUPED_MM,
            conv=ConvBackendKind.TRITON,
        )
    )
    runtime = BiMamba2MoeRuntime(model, block_ops=ops)

    compiled_ok = False
    compile_err = ""
    if compile_blocks:
        try:
            for i in range(len(model.model.layers)):
                model.model.layers[i] = torch.compile(model.model.layers[i])
            compiled_ok = True
        except (RuntimeError, ValueError, TypeError) as exc:
            compile_err = f"{type(exc).__name__}: {exc}"

    seq_len = 8192
    x = torch.randint(0, 10, (mb, seq_len), device=device)
    labels = torch.randint(0, 10, (mb, seq_len), device=device)
    labels[torch.rand((mb, seq_len), device=device) > 0.15] = -100

    def step() -> torch.Tensor:
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = runtime(input_ids=x)
            logits = out.logits.float()
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
        loss.backward()
        return loss

    # Warmup
    try:
        for _ in range(5):
            step()
        torch.cuda.synchronize()
    except (RuntimeError, ValueError, TypeError) as exc:
        return {
            "d": d,
            "mb": mb,
            "compile_blocks": compile_blocks,
            "error": f"{type(exc).__name__}: {exc}",
        }

    # Measure 15 steps
    t0 = time.perf_counter()
    for _ in range(15):
        step()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / 15.0
    tps = (mb * seq_len) / (ms / 1000.0)
    mfu = fb.mfu_percent(tps)

    top_ops: list[dict[str, Any]] = []
    if not compile_blocks:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(3):
                step()
            torch.cuda.synchronize()
        avgs = prof.key_averages()
        by_cuda = sorted(avgs, key=lambda e: e.self_device_time_total, reverse=True)[:20]
        total_cuda = sum(e.self_device_time_total for e in avgs) or 1.0
        for e in by_cuda:
            top_ops.append(
                {
                    "name": e.key[:80],
                    "cuda_ms": e.self_device_time_total / 3000.0,
                    "cuda_pct": 100.0 * e.self_device_time_total / total_cuda,
                    "cpu_ms": e.self_cpu_time_total / 3000.0,
                    "calls": e.count // 3,
                }
            )
    torch.cuda.empty_cache()
    return {
        "d": d,
        "mb": mb,
        "compile_blocks": compile_blocks,
        "compiled_ok": compiled_ok,
        "compile_err": compile_err,
        "step_ms": ms,
        "tps": tps,
        "mfu_pct": mfu,
        "top_cuda_ops": top_ops,
    }


def main() -> None:
    ensure_python_include_path()
    results = []
    for d, mb in [(384, 16), (512, 16), (768, 8)]:
        r_eager = bench_width(d, mb, compile_blocks=False)
        print("EAGER", d, mb, r_eager.get("step_ms"), r_eager.get("mfu_pct"), flush=True)
        results.append(r_eager)
        r_comp = bench_width(d, mb, compile_blocks=True)
        print("COMPILE", d, mb, r_comp.get("step_ms"), r_comp.get("mfu_pct"), r_comp.get("error", ""), flush=True)
        results.append(r_comp)
    bus = BusClient(BUS_ROOT)
    bus.write_json("results/kernel_probe.json", {"results": results})
    print("WROTE kernel_probe.json", flush=True)


if __name__ == "__main__":
    main()
