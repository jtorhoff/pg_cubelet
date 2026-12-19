---
name: cubelet-code-review
description: "Review this branch's changes with specialized agents before a PR. Use when asked to review the branch, the diff or the changes, or to run a PR review, code review, security review or pre-PR review (e.g. \"run pr review\", \"review my changes\", \"security review my changes\", \"review before the PR\"), and before opening a PR, as CLAUDE.md requires."
argument-hint: "[bugs|rules|security|errors|tests|comments|types|simplify]"
license: "Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0). Copyright Anthropic, PBC; modified for pg_cubelet."
allowed-tools: ["Bash", "Glob", "Grep", "Read", "Agent"]
---

# Review

Aspects requested: "$ARGUMENTS" (empty = every applicable one).
`code`, the old name, means `bugs` and `rules`. Named aspects without
`simplify` skip step 4; `simplify` alone is step 4 with no reviewers
to wait for.

1. **Scope, once.** Run `git fetch -q origin main`, then
   `git diff --stat $(git merge-base origin/main HEAD)` for committed
   and uncommitted changes and `git status --short` for untracked
   files (`??`). Both together are the scope. Stop if it is empty.

2. **Pick agents** from what the diff touches:

   | aspect   | agent                 | run when                                   |
   |----------|-----------------------|--------------------------------------------|
   | bugs     | bug-hunter            | always                                     |
   | rules    | rules-checker         | always                                     |
   | security | security-reviewer     | ACLs, SQL text, page reads, `unsafe`, GUCs |
   | errors   | silent-failure-hunter | error paths, `SqlError`, `Result`, fallbacks change |
   | tests    | pr-test-analyzer      | behavior or tests change                   |
   | comments | comment-analyzer      | comments or docs change, or behavior does  |
   | types    | type-design-analyzer  | a `struct`/`enum`/`trait` is added or reshaped |
   | simplify | code-simplifier       | always, last (step 4); it edits code       |

   Skip an aspect whose trigger is absent and say so in one line.

3. **Launch the picked reviewers in parallel**, in one message. Give
   each the merge-base sha, the file list from step 1 and one line on
   what the change does. Tell it to read `git diff <sha>` and only the
   code it needs around it, and to read untracked files whole. Hold
   code-simplifier back: it edits the files they read.

4. **Simplify, then check the edits.** Once the reviewers finish, run
   `git stash create` and keep the sha it prints (nothing printed = a
   clean tree: use `HEAD`). Run code-simplifier with the same brief;
   its edits stay uncommitted. If it lists no change and
   `git diff <sha>` is empty, the step is done. Otherwise launch a
   second bug-hunter on `git diff <sha>` alone, and tell it the edits
   claim to change no behavior, so any difference is a finding. That
   diff leaves out untracked files: for an edit in one, give it the
   simplifier's `file:line` line instead.

5. **Merge the findings.** Drop duplicates and anything you can refute
   from the code. Settle each **check** finding in the code yourself:
   file it under must or should if it holds, drop it if not, and list
   it under "Unsettled" if you can't tell. If a `Checked:` line shows
   a reviewer skipped what its prompt asks for, send it back. The
   reviewers' line numbers predate the simplifier's edits: report the
   current ones. Report:

   ```markdown
   ## Must fix
   - file:line: issue (agent). Fix: ...
   ## Should fix
   - ...
   ## Unsettled
   - file:line: issue (agent). Would settle it: ...
   ## Simplified
   - file:line: what and why
   ## Skipped aspects
   - types: no new types
   ```

   No strengths section, no restating the diff. "No findings" is a valid
   report.

6. **Review the fixes.** If you are asked to fix the findings and a fix
   changes behavior, rerun the reviewers it concerns on the fix diff
   alone, once. Take `git stash create` again before the first fix
   (nothing printed: `HEAD`), so the simplifier's edits stay out of
   it: the fix diff is `git diff <that sha>`, plus the files and lines
   you changed in untracked files. Report anything they find.
