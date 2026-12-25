"""Launch Round 1A multi-scale H100 profiling suite for Issue #640."""

from __future__ import annotations

import dataclasses
import subprocess

from isoflops_pilot.s3_bus import BusClient, CoreWeaveS3Session
from isoflops_pilot.spec import IsoFlopRunSpec, build_isoflop_run_spec
from isoflops_pilot.submit import build_gpu_submit_argv, resolve_git_sha, resolve_repo_root

BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp640/r1a"


def make_profile_spec(
    *,
    run_id: str,
    hidden_size: int,
    budget_flops: float,
    gbs: int,
    nproc: int,
    ep: int,
    ga: int,
    act_ckpt: bool = False,
    steps: int = 35,
    eval_val: bool = False,
    val_bs: int = 32,
) -> IsoFlopRunSpec:
    base = build_isoflop_run_spec(
        run_id=run_id,
        stage="r1a_profile",
        hidden_size=hidden_size,
        budget_flops=budget_flops,
        nproc_per_node=nproc,
        ep=ep,
        grad_accum_steps=ga,
        batch_size_override=gbs,
        activation_checkpointing=act_ckpt,
        val_batch_size=val_bs,
        run_validation=eval_val,
        collect_step_profile=not eval_val,
        label="r1a_profile",
    )
    return dataclasses.replace(
        base,
        total_steps=steps,
        warmup_steps=min(5, steps),
        horizons=(),
        eval_final_live=eval_val,
    )


def build_groups() -> dict[str, tuple[int, list[IsoFlopRunSpec]]]:
    p1_1gpu = [
        make_profile_spec(run_id="prof-d384-1g-ep1-b32-ga8", hidden_size=384, budget_flops=1e18, gbs=32, nproc=1, ep=1, ga=8),
        make_profile_spec(run_id="prof-d384-1g-ep1-b32-ga4", hidden_size=384, budget_flops=1e18, gbs=32, nproc=1, ep=1, ga=4),
        make_profile_spec(run_id="prof-d384-1g-ep1-b32-ga2", hidden_size=384, budget_flops=1e18, gbs=32, nproc=1, ep=1, ga=2),
        make_profile_spec(run_id="prof-d384-1g-ep1-b32-ga1", hidden_size=384, budget_flops=1e18, gbs=32, nproc=1, ep=1, ga=1),
        make_profile_spec(run_id="prof-d384-1g-ep1-b64-ga4", hidden_size=384, budget_flops=1e18, gbs=64, nproc=1, ep=1, ga=4),
        make_profile_spec(run_id="prof-d384-1g-ep1-b128-ga8", hidden_size=384, budget_flops=1e18, gbs=128, nproc=1, ep=1, ga=8),
        make_profile_spec(run_id="prof-d512-1g-ep1-b32-ga8", hidden_size=512, budget_flops=1e18, gbs=32, nproc=1, ep=1, ga=8),
        make_profile_spec(run_id="prof-d512-1g-ep1-b32-ga4", hidden_size=512, budget_flops=1e18, gbs=32, nproc=1, ep=1, ga=4),
        make_profile_spec(run_id="prof-d512-1g-ep1-b32-ga2", hidden_size=512, budget_flops=1e18, gbs=32, nproc=1, ep=1, ga=2),
        make_profile_spec(run_id="prof-d384-1g-val32", hidden_size=384, budget_flops=1e18, gbs=32, nproc=1, ep=1, ga=4, steps=5, eval_val=True, val_bs=32),
        make_profile_spec(run_id="prof-d384-1g-val64", hidden_size=384, budget_flops=1e18, gbs=32, nproc=1, ep=1, ga=4, steps=5, eval_val=True, val_bs=64),
    ]
    p2_4gpu = [
        make_profile_spec(run_id="prof-d384-4g-ep4-b32-ga1", hidden_size=384, budget_flops=1e18, gbs=32, nproc=4, ep=4, ga=1),
        make_profile_spec(run_id="prof-d384-4g-ep1-b32-ga1", hidden_size=384, budget_flops=1e18, gbs=32, nproc=4, ep=1, ga=1),
        make_profile_spec(run_id="prof-d384-4g-ep4-b64-ga1", hidden_size=384, budget_flops=1e18, gbs=64, nproc=4, ep=4, ga=1),
        make_profile_spec(run_id="prof-d512-4g-ep4-b32-ga1", hidden_size=512, budget_flops=1e18, gbs=32, nproc=4, ep=4, ga=1),
        make_profile_spec(run_id="prof-d512-4g-ep1-b32-ga1", hidden_size=512, budget_flops=1e18, gbs=32, nproc=4, ep=1, ga=1),
        make_profile_spec(run_id="prof-d512-4g-ep4-b64-ga1", hidden_size=512, budget_flops=3e18, gbs=64, nproc=4, ep=4, ga=1),
        make_profile_spec(run_id="prof-d640-4g-ep4-b64-ga2", hidden_size=640, budget_flops=3e18, gbs=64, nproc=4, ep=4, ga=2),
        make_profile_spec(run_id="prof-d640-4g-ep4-b64-ga1", hidden_size=640, budget_flops=3e18, gbs=64, nproc=4, ep=4, ga=1),
    ]
    p3_8gpu_mid = [
        make_profile_spec(run_id="prof-d512-8g-ep8-b64-ga1", hidden_size=512, budget_flops=3e18, gbs=64, nproc=8, ep=8, ga=1),
        make_profile_spec(run_id="prof-d512-8g-ep1-b64-ga1", hidden_size=512, budget_flops=3e18, gbs=64, nproc=8, ep=1, ga=1),
        make_profile_spec(run_id="prof-d512-8g-ep8-b128-ga1", hidden_size=512, budget_flops=3e18, gbs=128, nproc=8, ep=8, ga=1),
        make_profile_spec(run_id="prof-d640-8g-ep8-b64-ga1", hidden_size=640, budget_flops=3e18, gbs=64, nproc=8, ep=8, ga=1),
        make_profile_spec(run_id="prof-d640-8g-ep8-b128-ga1", hidden_size=640, budget_flops=1e19, gbs=128, nproc=8, ep=8, ga=1),
        make_profile_spec(run_id="prof-d768-8g-ep8-b64-ga1", hidden_size=768, budget_flops=3e18, gbs=64, nproc=8, ep=8, ga=1),
        make_profile_spec(run_id="prof-d768-8g-ep1-b64-ga1", hidden_size=768, budget_flops=3e18, gbs=64, nproc=8, ep=1, ga=1),
        make_profile_spec(run_id="prof-d768-8g-ep8-b128-ga2", hidden_size=768, budget_flops=1e19, gbs=128, nproc=8, ep=8, ga=2),
        make_profile_spec(run_id="prof-d768-8g-ep8-b128-ga1", hidden_size=768, budget_flops=1e19, gbs=128, nproc=8, ep=8, ga=1),
        make_profile_spec(run_id="prof-d1024-8g-ep8-b64-ga1", hidden_size=1024, budget_flops=1e19, gbs=64, nproc=8, ep=8, ga=1),
        make_profile_spec(run_id="prof-d1024-8g-ep8-b128-ga2", hidden_size=1024, budget_flops=3e19, gbs=128, nproc=8, ep=8, ga=2),
        make_profile_spec(run_id="prof-d1024-8g-ep8-b256-ga4", hidden_size=1024, budget_flops=3e19, gbs=256, nproc=8, ep=8, ga=4),
        make_profile_spec(run_id="prof-d768-8g-val32", hidden_size=768, budget_flops=1e19, gbs=64, nproc=8, ep=8, ga=1, steps=5, eval_val=True, val_bs=32),
        make_profile_spec(run_id="prof-d768-8g-val64", hidden_size=768, budget_flops=1e19, gbs=64, nproc=8, ep=8, ga=1, steps=5, eval_val=True, val_bs=64),
    ]
    p4_8gpu_large = [
        make_profile_spec(run_id="prof-d1152-8g-ep8-b128-ga2", hidden_size=1152, budget_flops=3e19, gbs=128, nproc=8, ep=8, ga=2),
        make_profile_spec(run_id="prof-d1152-8g-ep8-b128-ga4", hidden_size=1152, budget_flops=3e19, gbs=128, nproc=8, ep=8, ga=4),
        make_profile_spec(run_id="prof-d1280-8g-ep8-b128-ga4", hidden_size=1280, budget_flops=3e19, gbs=128, nproc=8, ep=8, ga=4),
        make_profile_spec(run_id="prof-d1280-8g-ep8-b128-ga2", hidden_size=1280, budget_flops=3e19, gbs=128, nproc=8, ep=8, ga=2),
        make_profile_spec(run_id="prof-d1280-8g-ep8-b128-ga2-ac", hidden_size=1280, budget_flops=3e19, gbs=128, nproc=8, ep=8, ga=2, act_ckpt=True),
        make_profile_spec(run_id="prof-d1408-8g-ep8-b64-ga2", hidden_size=1408, budget_flops=3e19, gbs=64, nproc=8, ep=8, ga=2),
        make_profile_spec(run_id="prof-d1408-8g-ep8-b64-ga4", hidden_size=1408, budget_flops=3e19, gbs=64, nproc=8, ep=8, ga=4),
        make_profile_spec(run_id="prof-d1408-8g-ep8-b64-ga2-ac", hidden_size=1408, budget_flops=3e19, gbs=64, nproc=8, ep=8, ga=2, act_ckpt=True),
        make_profile_spec(run_id="prof-d1536-8g-ep8-b128-ga8", hidden_size=1536, budget_flops=1e20, gbs=128, nproc=8, ep=8, ga=8),
        make_profile_spec(run_id="prof-d1536-8g-ep8-b128-ga4-ac", hidden_size=1536, budget_flops=1e20, gbs=128, nproc=8, ep=8, ga=4, act_ckpt=True),
    ]
    return {
        "p1-1gpu": (1, p1_1gpu),
        "p2-4gpu": (4, p2_4gpu),
        "p3-8gpu-mid": (8, p3_8gpu_mid),
        "p4-8gpu-large": (8, p4_8gpu_large),
    }


def main() -> None:
    repo_root = resolve_repo_root()
    git_sha = resolve_git_sha(repo_root)
    s3_sess = CoreWeaveS3Session(iris_bin="iris")
    # Mint credentials via uvx marin-iris
    import os
    proc = subprocess.run(
        ["uvx", "--from", "marin-iris", "--with", "marin-finelog==0.2.101.dev50424389447", "iris", "--cluster=marin", "auth", "cw-s3-creds"],
        capture_output=True, text=True, check=True,
    )
    import json
    import tempfile
    from pathlib import Path
    payload = json.loads(proc.stdout[proc.stdout.find("{"):])
    ak = payload["AccessKeyId"]
    sk = payload["SecretAccessKey"]
    st = payload.get("SessionToken", "")
    cfile = Path(tempfile.mkdtemp(prefix="cw_s3_")) / "credentials"
    cfile.write_text(
        f"[default]\naws_access_key_id = {ak}\n"
        f"aws_secret_access_key = {sk}\n"
        f"aws_session_token = {st}\n",
        encoding="utf-8",
    )
    os.environ["AWS_SHARED_CREDENTIALS_FILE"] = str(cfile)
    os.environ["AWS_ACCESS_KEY_ID"] = payload["AccessKeyId"]
    os.environ["AWS_SECRET_ACCESS_KEY"] = payload["SecretAccessKey"]
    if payload.get("SessionToken"):
        os.environ["AWS_SESSION_TOKEN"] = payload["SessionToken"]
    os.environ.setdefault("AWS_ENDPOINT_URL", "https://cwobject.com")
    os.environ.setdefault("AWS_REGION", "us-east-1")
    _ = s3_sess

    bus = BusClient(BUS_ROOT)
    groups = build_groups()
    clusters = {
        "p1-1gpu": "cw-rno2a",
        "p2-4gpu": "cw-rno2a",
        "p3-8gpu-mid": "cw-rno2a",
        "p4-8gpu-large": "cw-us-east-02a",
    }
    for gname, (nproc, specs) in groups.items():
        rels: list[str] = []
        for s in specs:
            rel = f"specs/{s.run_id}.json"
            bus.write_json(rel, s.to_dict())
            rels.append(rel)
        argv = build_gpu_submit_argv(
            job_name=f"mdna-exp640-r1a-{gname}",
            bus_root=BUS_ROOT,
            spec_rels=rels,
            target_cluster=clusters[gname],
            nproc_per_node=nproc,
            priority="batch",
            timeout_seconds=7200,
            git_sha=git_sha,
            no_wait=True,
        )
        print(f"Submitting {gname} ({len(specs)} configs, {nproc}x H100 on {clusters[gname]})...", flush=True)
        subprocess.run(argv, cwd=repo_root, check=True)


if __name__ == "__main__":
    main()
