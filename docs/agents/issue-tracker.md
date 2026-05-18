# Issue tracker: Linear

Issues and PRDs for this repo live in Linear. Use the `linear` CLI for all issue tracker operations.

## Conventions

- **Create an issue**: `linear issue create --title "..." --description-file <path> --label "..."`
- **Read an issue**: `linear issue view <issueId>`
- **List/query issues**: `linear issue query --label "..." --state "..." --json --no-pager`
- **Comment on an issue**: `linear issue comment add <issueId>`
- **Apply labels or update state**: `linear issue update <issueId> --label "..." --state "..."`
- **List labels**: `linear label list`

Use `--description-file` for markdown bodies and PRDs.

## When a skill says "publish to the issue tracker"

Create a Linear issue.

## When a skill says "fetch the relevant ticket"

Run `linear issue view <issueId>` and, when comments matter, `linear issue comment list <issueId>`.
