# Review policy

Review code and test diffs against [CODING_STANDARDS.md](CODING_STANDARDS.md) (including [its test review checklist](CODING_STANDARDS.md#review-checklist)) and any applicable directory `AGENTS.md`.

## Scope and precision

- Review changed hunks plus enough enclosing context to judge intent. Do not flag pre-existing issues in untouched regions.
- Skip lockfiles, binaries, generated stubs, and vendored third-party code.
- Respect explicit `# noqa` suppressions as author-approved exceptions.
- Do not pad. Empty output is correct. False positives are the failure mode that erodes trust.

## Evidence for findings

- **Compatibility shims:** Before flagging a shim as unnecessary, verify that the old form is internal and cite the remaining in-repo callers that can be migrated.
- **Reused helpers:** Before flagging a new helper as redundant, read the existing implementation and cite its file path and signature. Check that it covers the same behavior and respects package and optional-dependency boundaries.
