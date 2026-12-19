# Review policy

@CODING_STANDARDS.md

## Evidence for findings

- **Compatibility shims.** Before flagging a shim as unnecessary, verify that
  the old form is internal and cite the remaining in-repo callers that can be
  migrated.
- **Reused helpers.** Before flagging a new helper as redundant, read the
  existing implementation and cite its file path and signature. Check that it
  covers the same behavior and that the proposed import respects package and
  optional dependency boundaries.
