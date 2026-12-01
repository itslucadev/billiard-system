# Issue tracker: GitHub

Issues and specs for this repo live as GitHub issues in `itslucadev/billiard-system`. Use the `gh-axi` CLI (an agent wrapper around `gh`) for all operations, never plain `gh`. Run `gh-axi <command> --help` for flags.

## Conventions

- **Create an issue**: `gh-axi issue create --title "..." --body-file <path>` (or `--body "..."` for short bodies). Add `--label <name>` (repeatable).
- **Read an issue**: `gh-axi issue view <number> --comments --full`.
- **List issues**: `gh-axi issue list --state open --label <name> --fields number,title,labels,assignees`.
- **Make an issue a sub-issue of a parent**: `gh-axi issue subissue add <parent> <child> [<child> ...]`; list with `gh-axi issue subissue list <parent>`.
- **Blocking**: GitHub's **native issue dependencies**, the canonical, UI-visible representation. Add an edge with `gh-axi api POST /repos/itslucadev/billiard-system/issues/<child>/dependencies/blocked_by --field issue_id=<blocker-db-id>`, where `<blocker-db-id>` is the blocker's numeric **database id** (`gh-axi api /repos/itslucadev/billiard-system/issues/<n> --jq .id`, _not_ the `#number` or `node_id`). Remove with `gh-axi api DELETE /repos/itslucadev/billiard-system/issues/<child>/dependencies/blocked_by/<blocker-db-id>`. A ticket is unblocked when every blocker is closed.
- **Count open blockers**: `gh-axi api /repos/itslucadev/billiard-system/issues/<n> --jq .issue_dependencies_summary.blocked_by` (open blockers only; 0 means startable). List them with `gh-axi api /repos/itslucadev/billiard-system/issues/<n>/dependencies/blocked_by --jq '[.[] | select(.state == "open") | .number]'`.
- **Comment on an issue**: `gh-axi issue comment <number> --body "..."` (or `--body-file`).
- **Apply / remove labels**: `gh-axi issue edit <number> --add-label "..."` / `--remove-label "..."`.
- **Close**: post the explanation with `gh-axi issue comment <number> --body "..."`, then `gh-axi issue close <number>`.

File issues only into `itslucadev/billiard-system`.

## Pull requests as a triage surface

**PRs as a request surface: no.** _(Set to `yes` if this repo treats external PRs as feature requests; `/triage` reads this flag.)_

When set to `yes`, PRs run through the same labels and states as issues, using the `gh-axi pr` equivalents (`gh-axi pr view`, `gh-axi pr diff`, `gh-axi pr comment`, `gh-axi pr edit --add-label`, `gh-axi pr close`). List external PRs with `gh-axi api --paginate '/repos/itslucadev/billiard-system/pulls?state=open' --jq '.[] | select(.author_association | IN("OWNER","MEMBER","COLLABORATOR") | not) | {number, title, author: .user.login, labels: [.labels[].name]}'`.

GitHub shares one number space across issues and PRs, so a bare `#42` may be either: resolve with `gh-axi pr view 42` and fall back to `gh-axi issue view 42`.

## When a skill says "publish to the issue tracker"

Create a GitHub issue.

## When a skill says "fetch the relevant ticket"

Read it as in **Read an issue** above.

## Wayfinding operations

Used by `/wayfinder`. The **map** is a single issue with **child** issues as tickets.

- **Map**: a single issue labelled `wayfinder:map`, holding the Notes / Decisions-so-far / Fog body. `gh-axi issue create --label wayfinder:map --title "..." --body-file <path>`.
- **Child ticket**: an issue linked to the map as a GitHub sub-issue (`gh-axi issue subissue add <map> <child>`). Labels: `wayfinder:<type>` (`wayfinder:research` / `wayfinder:prototype` / `wayfinder:grilling` / `wayfinder:task`). Once claimed, the ticket is assigned to the driving dev.
- **Blocking**: native issue dependencies, see **Blocking** under Conventions.
- **Frontier query**: `gh-axi issue subissue list <map>` for the map's children; keep the open ones, drop any with an assignee or an open blocker (see **Count open blockers**); first in map order wins.
- **Claim**: `gh-axi issue edit <n> --add-assignee @me`, the session's first write.
- **Resolve**: `gh-axi issue comment <n> --body "<answer>"`, then `gh-axi issue close <n>`, then append a context pointer (gist + link) to the map's Decisions-so-far.
