# MarinDNA agent guidelines

## Repository standards

- Read [CODING_STANDARDS.md](CODING_STANDARDS.md) for code and test standards and [REVIEW.md](REVIEW.md) for review rules.
- Follow directory-scoped `AGENTS.md` files when working inside them (for example, [docs/research/AGENTS.md](docs/research/AGENTS.md)). Use domain skills in `.agents/skills/` when relevant.
- Run the checks in [.pre-commit-config.yaml](.pre-commit-config.yaml) (its `mypy` hook checks the entire root `marin_dna` package) and targeted tests for touched behavior before finishing.

## Debugging, testing, and review

- **Debug one falsifiable hypothesis at a time:** Establish the symptom and evidence first, state one falsifiable hypothesis and the smallest check that distinguishes it, run the check, and repeat until the cause is established. Never weaken checks, tests, or numerical tolerances to make failures pass.
- **Write a failing regression test before fixing a bug** when a test can catch it. Keep routine progress logs out of the tracked tree; do not commit datasets, run outputs, or result dumps (publish to object storage or Hugging Face and commit a reference; small test fixtures are fine).
- **Review before publishing:** Audit substantive diffs against [CODING_STANDARDS.md](CODING_STANDARDS.md) and [REVIEW.md](REVIEW.md), and resolve or explain findings. Repeat when design, scope, or risk changes materially.

## Publishing

- A PR description is the squash-merge commit message. Keep every fact a future reader needs to understand the behavior and rationale, including measured results and caveats, and link extended history to an issue or source artifact. Link inline GitHub issue and PR references with explicit Markdown links (for example, `[#123](https://github.com/org/repo/issues/123)`) so they stay compact and clickable without triggering GitHub's full-title chip expansion; reserve bare `#123` references for standalone header lines like `Issue:` or `Depends on:`.
- Review the exact text before publishing. Do not publish raw implementation notes, test narration, prompt-shaped headings, emoji, or claims that use emphasis in place of evidence.
- Never credit yourself in commits, issues, or PR bodies: no `Co-Authored-By` trailer, no tool branding, no agent attribution.

## Operating boundaries

### Forbidden actions

MarinDNA submits jobs to shared clusters such as Iris. **Never administer shared infrastructure. Stopping, restarting, reconfiguring, or tearing down a shared cluster is forbidden.**

### Actions requiring explicit user approval

- Launching paid remote compute (unless authorized by an approved Spec).
- Reading or writing large amounts of data across cloud regions or over the public internet, including transfers initiated by a job (unless authorized by an approved Spec).
- Pushing directly to the default branch, merging a PR, or closing a PR.
