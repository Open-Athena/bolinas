# Project guidelines

*Adapted for MarinDNA from `marin-community/marin-style`’s `AGENTS-core.md` at `d855d6304ad0532c131ef2e208db84ed7acf4721` (Apache-2.0).*

## Compound Engineering

Use [Compound Engineering](https://github.com/EveryInc/compound-engineering-plugin#install) by default.
If a needed skill is unavailable, tell the user before editing. Let them choose whether to get help setting it up for their agent host or continue without it for the session.

| Task | CE skill |
| --- | --- |
| Draft or revise prose | `ce-noslop` |
| Plan a multi-file change or resolve a design decision | `ce-plan` |
| Diagnose a failure with an unknown cause | `ce-debug` |
| Implement an agreed change | `ce-work` within the requested delivery scope |
| Review a code change | `ce-code-review` |
| Create a local commit | `ce-commit` |
| Draft or publish a PR | `ce-commit-push-pr` in the mode the user requested |
| Hand off to another agent or session | `ce-handoff` |

When a prior decision, incident, or exact error could inform the work, search `.ce/solutions/` by `module`, `tags`, or `problem_type`.

When verified work corrects a mistaken assumption about how the system behaves, offer once at completion to run `ce-compound`. Run it only with approval and let it decide whether and how to capture the lesson.

## Development and review

Read [CODING_STANDARDS.md](CODING_STANDARDS.md) before writing or reviewing code.
The [pre-commit configuration](.pre-commit-config.yaml) defines the lint, formatting, and type checks. Its `mypy` hook checks the entire root `marin_dna` package.

Run `ce-code-review` before opening a substantive PR and resolve or explain its findings. Use targeted verification for small follow-up fixes. Repeat the review when the branch's design, scope, or risk changes materially, or when the user asks.

## Communication and publishing

Never say “You're absolutely right!”

Add `agent-generated` to issues and pull requests created by an agent.
Begin agent-authored PR and issue comments with `🤖` unless the user approved the exact text. Reserve that marker for comments.
Omit agent attribution in commit messages and PR and issue bodies, including `Co-Authored-By` trailers naming the agent, “Generated with …” footers, and attribution emoji.

Inspect the exact titles, bodies, and comments before publishing. Cut raw implementation notes, test narration, prompt-shaped headings, and claims that rely on emphasis for credibility.
Write the PR description to stand on its own as a squash-commit message. Preserve what changed, why, and the measured results and caveats a future reader needs. Remove boilerplate headings, diff narration, and implementation inventories. Link extended history to an issue or source artifact.

Direct pushes to the default branch, merges, and PR closure require explicit user approval.

## Shared knowledge and task records

Use CE plans for design proposals and link the canonical plan or learning from the relevant issue or PR when it explains a decision. Keep product documentation and subsystem runbooks with the code they govern.
Use `ce-handoff` for session continuity. Keep routine progress logs out of `.agents/` and the tracked tree.

## Shared infrastructure

Get explicit approval before moving large amounts of data across cloud regions or over the public internet, including read-heavy jobs that would incur those transfers.
Get explicit approval before stopping or restarting a shared cluster.
