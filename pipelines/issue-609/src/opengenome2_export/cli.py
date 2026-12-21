"""CLI entrypoint for indexing, planning, exporting, finalizing, and verifying OpenGenome2."""

import argparse
import json
import logging
import os

from iris.cluster.client.job_info import get_job_info

from opengenome2_export.exporter import (
    build_selection_plan,
    export_shards,
    finalize_export,
    index_shards,
    verify_savanna_comparison,
)
from opengenome2_export.strata import (
    DEFAULT_OUTPUT_PREFIX,
    DEFAULT_SEED,
    DEFAULT_TARGET_TOKENS,
    InputShard,
    load_input_manifest,
)

logger = logging.getLogger(__name__)


def _resolve_task_parallelism(
    cli_task_index: int | None, cli_num_tasks: int | None
) -> tuple[int, int]:
    if cli_task_index is not None and cli_num_tasks is not None:
        return cli_task_index, cli_num_tasks

    job_info = get_job_info()
    if job_info is not None:
        task_index = cli_task_index if cli_task_index is not None else job_info.task_index
        num_tasks = cli_num_tasks if cli_num_tasks is not None else job_info.num_tasks
        return task_index, num_tasks

    task_index = (
        cli_task_index
        if cli_task_index is not None
        else int(os.environ.get("IRIS_TASK_INDEX", "0"))
    )
    num_tasks = (
        cli_num_tasks if cli_num_tasks is not None else int(os.environ.get("IRIS_NUM_TASKS", "1"))
    )
    return task_index, num_tasks


def _filter_shards(
    shards: list[InputShard],
    *,
    strata: list[str] | None,
    max_shards_per_stratum: int | None,
) -> list[InputShard]:
    selected = shards
    if strata:
        allowed = set(strata)
        selected = [s for s in selected if s.stratum_id in allowed]
        missing = allowed - {s.stratum_id for s in selected}
        if missing:
            raise ValueError(f"Unknown strata requested: {sorted(missing)}")
    if max_shards_per_stratum is not None:
        if max_shards_per_stratum <= 0:
            raise ValueError(
                f"max_shards_per_stratum must be positive, got {max_shards_per_stratum}"
            )
        counts: dict[str, int] = {}
        trimmed: list[InputShard] = []
        for s in selected:
            cnt = counts.get(s.stratum_id, 0)
            if cnt < max_shards_per_stratum:
                trimmed.append(s)
                counts[s.stratum_id] = cnt + 1
        selected = trimmed
    return selected


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="OpenGenome2 Phase 1 Parquet exporter")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--staging-prefix", required=True)
        p.add_argument("--strata", nargs="*", default=None, help="Optional subset of stratum IDs")
        p.add_argument("--max-shards-per-stratum", type=int, default=None)

    p_index = sub.add_parser(
        "index", help="Scan HF shards via UrlDataSource and record byte lengths"
    )
    add_common(p_index)
    p_index.add_argument("--task-index", type=int, default=None)
    p_index.add_argument("--num-tasks", type=int, default=None)

    p_plan = sub.add_parser(
        "plan", help="Compute deterministic selection cutoffs from shard indices"
    )
    add_common(p_plan)
    p_plan.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    p_plan.add_argument("--seed", type=int, default=DEFAULT_SEED)

    p_export = sub.add_parser("export", help="Stream selected records into Zstd Parquet shards")
    p_export.add_argument("--staging-prefix", required=True)
    p_export.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    p_export.add_argument("--task-index", type=int, default=None)
    p_export.add_argument("--num-tasks", type=int, default=None)

    p_finalize = sub.add_parser(
        "finalize", help="Assemble sources.parquet, verify shards, write manifest.json"
    )
    p_finalize.add_argument("--staging-prefix", required=True)
    p_finalize.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)

    p_verify = sub.add_parser(
        "verify", help="Verify exported records against HF source and Savanna tokenizer"
    )
    p_verify.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    p_verify.add_argument("--samples-per-stratum", type=int, default=2)
    p_verify.add_argument("--report-path", default=None)

    args = parser.parse_args(argv)

    if args.command == "index":
        shards = _filter_shards(
            load_input_manifest(),
            strata=args.strata,
            max_shards_per_stratum=args.max_shards_per_stratum,
        )
        task_index, num_tasks = _resolve_task_parallelism(args.task_index, args.num_tasks)
        res = index_shards(shards, args.staging_prefix, task_index=task_index, num_tasks=num_tasks)
        logger.info("Indexed %d shards for task %d/%d", len(res), task_index, num_tasks)
        return 0

    if args.command == "plan":
        shards = _filter_shards(
            load_input_manifest(),
            strata=args.strata,
            max_shards_per_stratum=args.max_shards_per_stratum,
        )
        plan = build_selection_plan(
            shards,
            args.staging_prefix,
            target_tokens=args.target_tokens,
            seed=args.seed,
        )
        print(json.dumps({k: v for k, v in plan.items() if k != "shards"}, indent=2))
        return 0

    if args.command == "export":
        task_index, num_tasks = _resolve_task_parallelism(args.task_index, args.num_tasks)
        res = export_shards(
            args.staging_prefix,
            args.output_prefix,
            task_index=task_index,
            num_tasks=num_tasks,
        )
        logger.info("Exported %d shards for task %d/%d", len(res), task_index, num_tasks)
        return 0

    if args.command == "finalize":
        manifest = finalize_export(args.staging_prefix, args.output_prefix)
        print(json.dumps({"totals": manifest["totals"], "strata": manifest["strata"]}, indent=2))
        return 0

    if args.command == "verify":
        report = verify_savanna_comparison(
            args.output_prefix,
            samples_per_stratum=args.samples_per_stratum,
        )
        rendered = json.dumps(report, indent=2)
        if args.report_path:
            with open(args.report_path, "w", encoding="utf-8") as fh:
                fh.write(rendered + "\n")
        print(rendered)
        return 0

    raise AssertionError(f"Unhandled command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
