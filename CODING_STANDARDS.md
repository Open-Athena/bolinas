# Coding standards

## Code style and naming

- Keep imports at the top of the file. Use local imports only to handle an
  optional dependency or break a runtime import cycle. Fix type-level cycles
  with shared types or a `Protocol` in place of `TYPE_CHECKING` guards.
- Prefer top-level functions when code does not mutate shared state. Keep
  inheritance shallow and use early returns to reduce nesting.
- Use named module-level constants for magic strings and numbers. Separate
  computation from I/O, such as uploading or writing its result. Use context
  managers to manage resources.
- Prefer logging over `print` outside scripts and debugging.
- Give new modules descriptive names such as `text_cleaning.py`. Avoid
  catch-all `*_utils.py` modules. Name query functions for what they return,
  such as `task_status` for a function returning a status.
- Use seconds for durations by default and omit a redundant `_s` suffix. Spell
  out units where they would otherwise be ambiguous. Use `exec` or full words
  rather than abbreviations such as `exe`.

## Types, configuration, and APIs

- Prefer dataclasses or named tuples for fixed records, `StrEnum` for a closed
  set of string identifiers, and an enum for states encoded by several booleans.
- Use a `Protocol` to decouple consumers from a concrete implementation when
  there is a real interface boundary. Prefer a small concrete helper over a
  speculative union, protocol, or generic wrapper with one implementation.
  A second variant already in flight or an extension the user explicitly
  designed can justify the seam. A single-caller forwarding helper needs to add
  clarity.
- Choose one input type instead of `X | str` plus internal type dispatch.
  Normalize input once at the boundary. Accept only what the API needs. Use
  meaningful parameters such as `num_workers` in place of `parallel`, and use
  separate implementations for variants selected by flags such as `docker=True`.
- Require critical parameters explicitly. Keep defaults in one canonical
  location, resolve environment-dependent defaults once, and reject unknown
  inputs early. Prefer explicit constructor or config parameters over new
  environment variables. Avoid `default_*` wrappers that hide the actual
  defaults or mechanism.
- Compose configurations with nested configs. Use `dataclasses.replace` to
  derive a new config without mutating a caller-owned config in place.

## Errors and compatibility

- Let exceptions propagate by default. Catch a specific exception to add
  meaningful context and re-raise, or to implement intentional control flow.
  Graceful degradation at an I/O or deserialization boundary needs a documented,
  tested fallback. For example, a parse failure must remain distinguishable
  from an empty result.
- Avoid defensive `None` checks and broad exception handlers that hide broken
  invariants. Assert internal invariants and raise `ValueError` for invalid
  inputs that should fail. Silencing an exception requires an explicit request.
- Migrate editable in-repo callers in the same change and remove old aliases,
  `hasattr` compatibility branches, and forwarding properties. Preserve
  published interfaces, serialized formats, and downstream caller contracts,
  or agree on a migration first. Retain a temporary adapter only when the
  existing contract requires it or the user has agreed. Give it an owner and
  a removal trigger.

## Reuse and removal

- Before adding a helper or data structure, search the codebase, its shared
  packages, and the owning `pyproject.toml` for an available implementation.
  Reuse an existing implementation when the relevant behavior matches and the
  import respects the project boundary and its optional dependencies.
- Delete dead code, unused parameters, obsolete options, and abandoned
  experiment code. Check for dynamic callers before removing a path that loses
  its last static reference. Keep the artifacts needed to reproduce accepted
  research results.
- Avoid redundant `__all__` lists that merely repeat the names imported by
  `__init__.py`.

## Documentation and comments

- Use concise Google-style docstrings for public APIs. Omit docstrings for
  trivial functions with clear names. Explain the caller contract, including
  meaningful edge cases or ordering guarantees. Put a load-bearing implementation
  detail in a comment beside the code it explains.
- Use comments to explain module or class behavior and subtle logic. Clarify an
  unavoidable non-obvious boolean argument with an inline comment. Delete stale
  comments when found.
- Keep Markdown documentation in sync with behavior. Use standard links and
  write docs that stand alone without the authoring conversation.

## Genomic coordinates

Use 0-based, half-open genomic coordinates internally.
Convert formats such as GTF, VCF, SAM, and samtools-style regions at the tool or file boundary.
Document any deviation.

## Snakemake

- In inline `run:` blocks, delegate data transformations to importable package functions. Expose standalone workflow commands as package entry points.
- Set pipeline-wide defaults in the checked-in profile. Declare external bioinformatics tools in the rule's Conda environment.
- When extending pipelines that share data or storage on S3, preserve existing rule names, inputs, outputs, parameters, and the behavior of the code they call. Give the new path its own output namespace. Producer-keyed paths alone do not make an in-place change safe. Get explicit approval before changing the contract of an existing shared path.

Follow the [Snakemake dry-run and execution procedure](.agents/skills/develop-snakemake-pipelines/SKILL.md#dry-run-the-affected-targets) when validating or running a workflow.

## Testing

### Core rule

A test must fail when behavior is wrong. It should not fail only because an
implementation detail, wording choice, helper call, or command assembly changed.

Do not add a test for every validation branch. A scalar or configuration guard
such as `count > 0`, enum membership, a required field, or a simple range check
does not justify a checked-in test by itself. Test such a guard only when it
reproduces a reported regression or protects a compatibility-critical public
contract. Otherwise, test the consequential behavior on the valid path or omit
the test.

Prefer integration-style tests that validate externally observable behavior:

- public API return values
- structured output or machine-readable fields
- persisted state
- real side effects in a temp directory or in-memory fake
- state transitions visible through the public event/status API
- numerical value parity and, for differentiable code, gradient parity against an
  independent reference

Skip a test if its assertions would add no evidence about behavior.

### Good targets

- A regression for a reported bug.
- A boundary case where user-visible behavior changes: empty input, duplicate
  names, incompatible shapes, quota or capacity limits, timeout behavior, failed
  workers, bad files, or invalid configs.
- A round trip through the public API: submit a job, observe status, write
  chunks, read chunks, serialize, deserialize, reload.
- A stable contract: wire format, schema field, CLI JSON output, checkpoint
  layout, or public exception type.
- For numerical code, parity against an obvious reference implementation across
  a small shape/dtype grid.

### Slop tests to reject

Delete or rewrite tests with negative value:

- Tautologies: constant equals itself, method exists, object constructor assigns
  attributes, `len(list) >= 0`, type exists. This definition should be construed
  broadly.
- Private state: assertions on private attributes or `_`-prefixed state.
- Incidental strings: assertions on human log text, progress messages, command
  fragments, or copied prose.
- Internal helper dispatch: assertions on `assert_called_once_with`, call count,
  or "helper X was invoked" for in-process helpers.
- Reimplementation: Tests that reimplement the production logic and compare the
  implementation to itself.
- Obvious error-condition behavior: tests that only prove a type checker,
  dataclass constructor, or standard library function works. Infrastructure
  failure modes are valid when the failure is externally observable.
- Scalar and configuration guards: standalone tests that only set a count,
  timeout, enum, boolean, or other config value outside an obvious allowed range
  and assert that construction raises. Keep one only for a reported regression
  or a compatibility-critical public contract.
- Tests for Python language semantics.
- Registration tests: Tests that check that specific items are registered in
  global registries.
- Permanently skipped tests or empty test files.
- Screenshot-only tests without behavioral assertions.
- "Does not raise" tests without a comment explaining why that is the contract.
- "Does raise" tests if the exception type is not part of the contract or an
  important regression signal.

Disposable smoke probes are different from checked-in tests. During development,
use scratch scripts, REPL snippets, or temporary local assertions to confirm
imports, object construction, or fixture wiring. Do not leave those as pytest
tests. Before a PR-ready commit, replace them with behavior assertions or delete
them.

String assertions are allowed when the string is the contract: a wire format,
machine-readable output, a downstream-parsed log line, or an exact user-facing
error promised by the API. Assert on structured fields when possible.

Command construction is rarely the contract. Prefer to run through the boundary
and assert the effect. If the command line is the contract, assert the parsed
argv or structured command object, not a substring in rendered shell text.

Exact dependency versions, default scalar values, and serialized configuration
text are not contracts by default. Test the compatibility behavior they enable.
Assert an exact value or representation only when external consumers depend on
it.

### Mocks and fakes

Default to real behavior. Use mocks only at I/O boundaries:

- subprocesses such as `samtools` or `sky`
- HTTP or remote APIs
- S3, Hugging Face, W&B, or other external services
- filesystem boundaries that would be slow, expensive, or destructive

Prefer fakes over mocks when practical: in-memory services, temp directories,
local clients, fake schedulers, and fake clocks. Check for existing fakes before
adding a new one.

Do not mock internal functions to prove wiring. If a side effect matters, expose
or observe it through a public API or use a fake that records stable state. If
this is difficult, it may be a sign that you shouldn't test that behavior or that
the API needs to be redesigned to make it testable without mocks.

### Timing

Do not use `time.sleep()` in tests. Inject a callable clock such as
`now=time.time` and substitute a fake in tests, or use existing deadline/backoff
helpers.

Use deadline, backoff, polling, or fake-clock helpers when they exist. A single
short sleep to let a background thread start is acceptable only with a comment
that names the race being avoided.

### Numerical tests

Do not relax tolerances without human agreement. Exact tolerance values may be
component-specific; the global rule is that agents do not weaken them without
explicit agreement from the user.

Use slow-test markers and optional-dependency markers as appropriate.

For kernels, start from an obvious reference: existing in-repo code, a PyTorch
reference, Optax/JAX baseline, or clear pseudocode. Check:

- value parity over a small shape/dtype grid
- gradient parity on small shapes for differentiable kernels
- CPU numerics and accelerator-aligned fast paths when applicable
- pointwise deviation metrics such as max and mean absolute difference, not only
  `allclose`
- If sharding is relevant, check parallelization and shard-local numerics
  separately.

Keep the reference independent and simple. A clever reference that shares the
same bug as the implementation is not useful.

### Pytest style

- Prefer top-level `def test_*` functions with fixtures over test classes.
- Name tests as `test_<subject>_<scenario>_<expected_outcome>`.
- Use parametrization for meaningful behavior variation.
- Extend existing test files before creating new ones.
- Every test must check an outcome, such as with an assertion, `pytest.raises`,
  or `pytest.warns`.
- Remove dead helpers, unused fakes, unused imports, and empty stubs.
- Mark slow, Docker, and cluster-dependent tests with the package's established
  markers.
- For non-trivial public classes with protocols, test the protocol behavior
  rather than concrete private state.

### MarinDNA tests

- Test genomic coordinate conversions at the format boundary with explicit
  expected coordinates or bases. A point query at VCF `POS=100` maps to the
  bigWig interval `[99, 100)`. Give adjacent positions different values so an
  off-by-one error changes the result. For strand-aware sequence tests, use a
  sequence whose reverse complement differs and assert the exact reverse-strand
  output.
- Put pipeline tests in the owning Snakemake project's `tests/` directory so
  they use that project's locked dependencies. The repo-root pytest configuration
  only collects the root project's tests.

### Review checklist

When reviewing tests, flag the test if the answer to any question is "yes":

- Would this test pass if the behavior were wrong?
- Would this test fail only because a helper was renamed or a log line changed?
- Is it asserting on private state, call counts, or internal dispatch?
- Does it duplicate the implementation instead of checking an independent oracle
  or observable behavior?
- Does it only mirror a scalar or config guard without a reported regression or
  compatibility-critical public contract?
- Does it pin an exact dependency version, default, or serialized config detail
  instead of the compatibility behavior that matters?
- Is the mock inside the system under test rather than at an external boundary?
- Does it sleep, skip permanently, or lack a real assertion?
- Did the change relax a numerical tolerance without explicit user agreement,
  or weaken another test expectation without explaining why?

Ask for low-value tests to be deleted or rewritten. More tests are not better
when they pin implementation details and miss real regressions.

## Sources

These standards draw on `marin-community/marin-style` at
`d855d6304ad0532c131ef2e208db84ed7acf4721` (Apache-2.0).

| Upstream source | Guidance adapted |
| --- | --- |
| [AGENTS-core.md](https://github.com/marin-community/marin-style/blob/d855d6304ad0532c131ef2e208db84ed7acf4721/src/marin_style/assets/agents/AGENTS-core.md) | Code style, types, APIs, configuration, errors, compatibility, documentation, and reuse. It also informed selected publishing and infrastructure rules in [AGENTS.md](AGENTS.md). |
| [TESTING-core.md](https://github.com/marin-community/marin-style/blob/d855d6304ad0532c131ef2e208db84ed7acf4721/src/marin_style/assets/agents/TESTING-core.md) | Test design, tests to reject, mocks and fakes, timing, numerical checks, pytest style, and review checklist. |
| [lint/cruft.md](https://github.com/marin-community/marin-style/blob/d855d6304ad0532c131ef2e208db84ed7acf4721/src/marin_style/lint/cruft.md#L74) | `ml-speculative-abstraction` for premature abstractions and forwarding helpers. |
| [lint/meta.md, caller migration](https://github.com/marin-community/marin-style/blob/d855d6304ad0532c131ef2e208db84ed7acf4721/src/marin_style/lint/meta.md#L151) and [helper reuse](https://github.com/marin-community/marin-style/blob/d855d6304ad0532c131ef2e208db84ed7acf4721/src/marin_style/lint/meta.md#L185) | `ml-compat-shim-not-migration` and `ml-reinvents-existing-helper`, including the evidence requirements in [REVIEW.md](REVIEW.md). |
| [lint/robustness.md](https://github.com/marin-community/marin-style/blob/d855d6304ad0532c131ef2e208db84ed7acf4721/src/marin_style/lint/robustness.md#L75) | `ml-try-except-fallback` for fail-fast behavior and documented fallback exceptions. |
| [lint/prose.md](https://github.com/marin-community/marin-style/blob/d855d6304ad0532c131ef2e208db84ed7acf4721/src/marin_style/lint/prose.md#L139) | `ml-impl-narration-docstring` for caller-facing docstrings and where to explain implementation details. |

## Maintaining these standards

Ground new rules in a fixed review finding, a fix commit, a cleanup that removed
the pattern across the repo, or a verified solution record. State a condition a
reviewer can see in a diff. Retire the rule when an automated check enforces it.
