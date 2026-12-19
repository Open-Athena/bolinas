---
name: develop-snakemake-pipelines
description: Change MarinDNA Snakemake execution, investigate reruns, or plan and execute a pipeline run. Covers changes to rules, profiles, pipeline code, and dependency environments.
---

# Develop Snakemake Pipelines

## Work in the owning project

Use the README alongside the owning project's `workflow/Snakefile` for commands, dependency groups, and targets. Read `workflow/profiles/default/config.yaml` to see which executor, resources, and storage the project selects.

The [CI layout check](../../../.github/workflows/static-checks.yml) defines the required files and directories for a new pipeline.

## Dry-run the affected targets

Dry-run changes that can alter job selection, rerun reasons, or resource requests. Pass `--default-storage-provider none` to disable the default storage provider for a local DAG check. Use the affected profile when checking its executor or storage behavior.

Before a real run, inspect the dry-run's jobs, inputs, outputs, resources, and rerun reasons. Stop if it includes unintended upstream, expensive, or destructive jobs. Timestamp changes and default rerun triggers do not establish intent.

When running a new script or compute configuration, check progress, devices, mounts, and authentication during startup.
