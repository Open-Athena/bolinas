# Project guidelines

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
| Draft or publish a PR | `ce-commit-push-pr` in the mode the user requested |
| Hand off to another agent or session | `ce-handoff` |

CE learnings go in `.ce/solutions/`, searchable by `module`, `tags`, and `problem_type`.

When verified work corrects a mistaken assumption about how the system behaves, offer once at completion to run `ce-compound`. Run it only with approval and let it decide whether and how to capture the lesson.

## Contributing

Read [CODING_STANDARDS.md](CODING_STANDARDS.md) before writing or reviewing code.

Add `agent-generated` to issues and pull requests created by an agent.
Inspect the exact text of agent-authored commits, issues, pull requests, and comments before publishing.
Write the PR description to stand on its own as a squash-commit message. Preserve what changed, why, and any results or caveats needed to understand the change.
Direct pushes to the default branch, merges, and PR closure require explicit user approval.
