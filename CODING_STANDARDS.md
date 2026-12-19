# Coding standards

## Genomic coordinates

Use 0-based, half-open genomic coordinates internally.
Convert formats such as GTF, VCF, SAM, and samtools-style regions at the tool or file boundary.
Document any deviation.

## Testing

Follow Marin's [Slop Tests To Reject](https://github.com/marin-community/marin-style/blob/d855d6304ad0532c131ef2e208db84ed7acf4721/src/marin_style/assets/agents/TESTING-core.md#L43) and [Mocks And Fakes](https://github.com/marin-community/marin-style/blob/d855d6304ad0532c131ef2e208db84ed7acf4721/src/marin_style/assets/agents/TESTING-core.md#L92).

For numerical code, also follow [Numerical Tests](https://github.com/marin-community/marin-style/blob/d855d6304ad0532c131ef2e208db84ed7acf4721/src/marin_style/assets/agents/TESTING-core.md#numerical-tests).

## Snakemake

- In inline `run:` blocks, delegate data transformations to importable package functions. Expose standalone workflow commands as package entry points.
- Set pipeline-wide defaults in the checked-in profile. Declare external bioinformatics tools in the rule's Conda environment.
- When extending pipelines that share data or storage on S3, preserve existing rule names, inputs, outputs, parameters, and the behavior of the code they call. Give the new path its own output namespace. Producer-keyed paths alone do not make an in-place change safe. Get explicit approval before changing the contract of an existing shared path.

Follow the [Snakemake dry-run and execution procedure](.agents/skills/develop-snakemake-pipelines/SKILL.md#dry-run-the-affected-targets) when validating or running a workflow.

## Marin lint criteria

Read the linked rule and its exceptions before applying it.

- Abstractions: [`ml-speculative-abstraction`](https://github.com/marin-community/marin-style/blob/d855d6304ad0532c131ef2e208db84ed7acf4721/src/marin_style/lint/cruft.md#L74).
- Compatibility and reuse: [`ml-compat-shim-not-migration`](https://github.com/marin-community/marin-style/blob/d855d6304ad0532c131ef2e208db84ed7acf4721/src/marin_style/lint/meta.md#L151) and [`ml-reinvents-existing-helper`](https://github.com/marin-community/marin-style/blob/d855d6304ad0532c131ef2e208db84ed7acf4721/src/marin_style/lint/meta.md#L185).
- Error handling: [`ml-try-except-fallback`](https://github.com/marin-community/marin-style/blob/d855d6304ad0532c131ef2e208db84ed7acf4721/src/marin_style/lint/robustness.md#L75).
- Docstrings: [`ml-impl-narration-docstring`](https://github.com/marin-community/marin-style/blob/d855d6304ad0532c131ef2e208db84ed7acf4721/src/marin_style/lint/prose.md#L139).
