# Multi-agent contribution guide

Read this page before changing a shared checkout. Keep the applicable project and subproject instructions in effect. Task-specific notes and machine locations belong in the private handoff.

## Before edits

1. Confirm the repository and the requested branch. Check `git remote -v`, `git status -sb`, `git diff --cached --stat`, `git rev-parse HEAD` and `git worktree list`. Check whether active work uses that source directory.
2. Record the exact base commit. Fetch the requested source branch, verify the handed-off SHA with `git show --stat <SHA>` and check ancestry before integration. Review snapshots and independent histories may lack dependencies.
3. Agree on one writer for each path. Use an isolated worktree for concurrent tasks. Preserve staged and unstaged work. Never update an active computation's checkout or start jobs from historical notes.
4. Keep the owner of each module responsible for its tests. Coordinate shared interfaces with their consumers before changing contracts. The project maintainer reviews cross-module changes and consolidates current instructions.

## Keep the repository small

- Search existing commands, modules, tests and documents first. Extend the relevant entry point and update its current documentation in place.
- Use one branch per responsibility. Keep one current handoff per topic. Use Git history for previous versions. Avoid new per-round reports, copied source trees, wrappers around equivalent commands and filename suffixes that duplicate a role.
- Keep raw inputs, annotations, weights, machine settings, logs, results and credentials out of Git. Verify dependencies, unique evidence and recovery before removing generated files. Never use broad cleanup commands on shared workspaces.
- Stage specific paths only. Check the complete staged diff and run `git diff --cached --check`. Run the root and affected module tests. On branches with the integration publication checker, run `python tools/check_publish.py --staged` before committing and `python tools/check_publish.py --ref HEAD` before publishing.
- Use focused commits. Push only to the designated branch, never force-push or merge unrelated histories. Report unrun checks and unresolved failures. Keep private details in the authorized private channel.

## Use one handoff format

Return the following five lines in the existing task channel. A new tracking file is unnecessary.

1. Task, owner, scope and status
2. Repository, branch, base and delivery SHAs, changed paths, outstanding local work
3. Reproduction command, environment, tests and artifact checksums
4. Verified findings, coverage, missing evidence and limits
5. Next discriminating check, owner, active work and stop conditions

A process exit code alone does not validate its output. Verify actual artifacts and preserve failures and missing observations.
