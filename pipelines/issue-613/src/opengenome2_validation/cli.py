"""CLI entrypoint for official and disjoint 5B sampled OpenGenome2 Phase 1 validation exports."""

import argparse
import json
import logging
import os

from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.storage_path import StoragePath

from opengenome2_validation.exporter import (
    build_selection_plan,
    export_official_valid,
    export_shards,
    finalize_sampled_export,
    index_shards,
    prepare_exclusions,
)
from opengenome2_validation.strata import (
    EXCLUSION_SOURCES_URI,
    OFFICIAL_OUTPUT_PREFIX,
    SAMPLED_OUTPUT_PREFIX,
    SAMPLED_SEED,
    SAMPLED_TARGET_TOKENS,
    InputShard,
    load_train_manifest,
    load_valid_manifest,
)
from opengenome2_validation.verifier import (
    verify_disjointness,
    verify_official_completeness,
    verify_savanna_comparison,
    verify_savanna_comparison_both,
    verify_schema_and_contiguity,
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
    parser = argparse.ArgumentParser(description="OpenGenome2 Phase 1 validation Parquet exporter")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_shard_filters(p: argparse.ArgumentParser) -> None:
        p.add_argument("--staging-prefix", required=True)
        p.add_argument("--strata", nargs="*", default=None, help="Optional subset of stratum IDs")
        p.add_argument("--max-shards-per-stratum", type=int, default=None)

    p_official = sub.add_parser(
        "export-official",
        help="Export 100% of all 9 official valid shards and finalize manifest.json",
    )
    add_shard_filters(p_official)
    p_official.add_argument("--output-prefix", default=OFFICIAL_OUTPUT_PREFIX)

    p_index = sub.add_parser(
        "index", help="Scan train HF shards via UrlDataSource and record byte lengths"
    )
    add_shard_filters(p_index)
    p_index.add_argument("--task-index", type=int, default=None)
    p_index.add_argument("--num-tasks", type=int, default=None)

    p_excl = sub.add_parser(
        "prepare-exclusions",
        help="Bucket excluded record_index sets from phase1-300b-v1/sources.parquet",
    )
    add_shard_filters(p_excl)
    p_excl.add_argument("--exclusion-sources-uri", default=EXCLUSION_SOURCES_URI)

    p_plan = sub.add_parser(
        "plan", help="Compute deterministic disjoint selection plan with >1% skip rule"
    )
    add_shard_filters(p_plan)
    p_plan.add_argument("--exclusion-sources-uri", default=EXCLUSION_SOURCES_URI)
    p_plan.add_argument("--target-tokens", type=int, default=SAMPLED_TARGET_TOKENS)
    p_plan.add_argument("--seed", type=int, default=SAMPLED_SEED)

    p_export = sub.add_parser("export", help="Stream selected train records to Zstd Parquet")
    p_export.add_argument("--staging-prefix", required=True)
    p_export.add_argument("--output-prefix", default=SAMPLED_OUTPUT_PREFIX)
    p_export.add_argument("--task-index", type=int, default=None)
    p_export.add_argument("--num-tasks", type=int, default=None)

    p_finalize = sub.add_parser(
        "finalize-sampled", help="Assemble sources.parquet, verify shards, write manifest.json"
    )
    p_finalize.add_argument("--staging-prefix", required=True)
    p_finalize.add_argument("--output-prefix", default=SAMPLED_OUTPUT_PREFIX)

    p_verify_int = sub.add_parser(
        "verify-integrity", help="Verify schema, ZSTD, text/bp, and source_id contiguity"
    )
    p_verify_int.add_argument("--output-prefix", required=True)
    p_verify_int.add_argument("--check-official-completeness", action="store_true")

    p_verify_disj = sub.add_parser(
        "verify-disjointness",
        help="Verify zero overlap against phase1-300b-v1/sources.parquet",
    )
    p_verify_disj.add_argument("--sampled-prefix", default=SAMPLED_OUTPUT_PREFIX)
    p_verify_disj.add_argument("--exclusion-sources-uri", default=EXCLUSION_SOURCES_URI)
    p_verify_disj.add_argument("--official-prefix", default=None)
    p_verify_disj.add_argument("--report-path", default=None)

    p_verify_sav = sub.add_parser(
        "verify-savanna",
        help="Spot-check records against HF source and Savanna CharLevelTokenizer",
    )
    p_verify_sav.add_argument("--output-prefix", default=None)
    p_verify_sav.add_argument("--official-prefix", default=OFFICIAL_OUTPUT_PREFIX)
    p_verify_sav.add_argument("--sampled-prefix", default=SAMPLED_OUTPUT_PREFIX)
    p_verify_sav.add_argument("--samples-per-stratum", type=int, default=3)
    p_verify_sav.add_argument("--report-path", default=None)

    args = parser.parse_args(argv)

    if args.command == "export-official":
        shards = _filter_shards(
            load_valid_manifest(),
            strata=args.strata,
            max_shards_per_stratum=args.max_shards_per_stratum,
        )
        manifest = export_official_valid(shards, args.staging_prefix, args.output_prefix)
        print(json.dumps({"totals": manifest["totals"], "strata": manifest["strata"]}, indent=2))
        return 0

    if args.command == "index":
        shards = _filter_shards(
            load_train_manifest(),
            strata=args.strata,
            max_shards_per_stratum=args.max_shards_per_stratum,
        )
        task_index, num_tasks = _resolve_task_parallelism(args.task_index, args.num_tasks)
        res = index_shards(shards, args.staging_prefix, task_index=task_index, num_tasks=num_tasks)
        logger.info("Indexed %d shards for task %d/%d", len(res), task_index, num_tasks)
        return 0

    if args.command == "prepare-exclusions":
        shards = _filter_shards(
            load_train_manifest(),
            strata=args.strata,
            max_shards_per_stratum=args.max_shards_per_stratum,
        )
        summary = prepare_exclusions(
            shards,
            args.staging_prefix,
            exclusion_sources_uri=args.exclusion_sources_uri,
        )
        print(
            json.dumps(
                {k: v for k, v in summary.items() if k != "per_shard_excluded_records"}, indent=2
            )
        )
        return 0

    if args.command == "plan":
        shards = _filter_shards(
            load_train_manifest(),
            strata=args.strata,
            max_shards_per_stratum=args.max_shards_per_stratum,
        )
        plan = build_selection_plan(
            shards,
            args.staging_prefix,
            exclusion_sources_uri=args.exclusion_sources_uri,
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

    if args.command == "finalize-sampled":
        manifest = finalize_sampled_export(args.staging_prefix, args.output_prefix)
        print(json.dumps({"totals": manifest["totals"], "strata": manifest["strata"]}, indent=2))
        return 0

    if args.command == "verify-integrity":
        result = {"integrity": verify_schema_and_contiguity(args.output_prefix)}
        if args.check_official_completeness:
            result["official_completeness"] = verify_official_completeness(args.output_prefix)
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "verify-disjointness":
        report = verify_disjointness(
            args.sampled_prefix,
            args.exclusion_sources_uri,
            official_prefix=args.official_prefix,
        )
        rendered = json.dumps(report, indent=2)
        if args.report_path:
            out = StoragePath(args.report_path)
            out.parent.mkdirs()
            out.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0

    if args.command == "verify-savanna":
        if args.output_prefix:
            report = verify_savanna_comparison(
                args.output_prefix, samples_per_stratum=args.samples_per_stratum
            )
        else:
            report = verify_savanna_comparison_both(
                args.official_prefix,
                args.sampled_prefix,
                samples_per_stratum=args.samples_per_stratum,
            )
        rendered = json.dumps(report, indent=2)
        if args.report_path:
            out = StoragePath(args.report_path)
            out.parent.mkdirs()
            out.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0

    raise AssertionError(f"Unhandled command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
