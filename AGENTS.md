# AGENTS.md

Open Interpreter — Python CLI (3.11+) that lets LLMs execute code locally. Uses LiteLLM, ipykernel/jupyter-client, Rich, FastAPI.

This repo (`endolith/open-interpreter`) is the community-maintained home of OI Classic (Python). Contributions belong here (branches `main` and `classic/develop`). The original home [openinterpreter/openinterpreter](https://github.com/openinterpreter/openinterpreter) is now an unrelated Rust coding agent (Codex fork). Do not treat it as upstream or copy its architecture. OpenInterpreter.com is now dedicated to an unrelated desktop tool.

These rules apply to anyone — human or agent — changing the code.

## Quick commands

- `pytest -m "not integration"` – fast local unit tests (skip LLM calls)
- `pytest -k "test_name"` – run a single test
- `ruff check .` – lint
- `ruff format .` – auto-format
- `OI_RUN_INTEGRATION=1 pytest -m integration` – integration tests (also needs the provider key for the model: `OPENAI_API_KEY` by default, or the key matching `OI_INTEGRATION_MODEL`; use sparingly locally)

## Development setup

See `docs/CONTRIBUTING.md` for setup instructions. CI workflow in `.github/workflows/python-package.yml` is the source of truth for how to install, lint, and test.

The build backend is hatchling with PEP 621 metadata (`[project]` in `pyproject.toml`); there is no lock file — CI installs via pip. The package manager may change — always check `pyproject.toml` and CI for the current approach.

## Before writing code

- **Don't reinvent the wheel.** Check other branches, old PRs and issues, upstream projects, and existing implementations on the web first. If a working implementation exists, port it instead of writing a second, weaker one. Always give attribution and links for anything borrowed, and verify license compatibility.
- **Check `classic/develop` and `velinxs/rework` first.** They carry newer, often better implementations that have not reached `main`. Before writing a fix, fetch and search them — `git fetch origin classic/develop` (or, if `origin` is a default-branch-only fork, `git fetch https://github.com/endolith/open-interpreter.git classic/develop:refs/remotes/origin/classic/develop`), and `git fetch https://github.com/velinxs/open-interpreter.git rework:refs/remotes/velinxs/rework` (or add the public fork as a `velinxs` remote and run `git fetch velinxs rework`) — then `git show <branch>:<path>` or `git grep <symbol> <branch>` — and port the existing implementation if it's better, instead of inventing a second, weaker one. `velinxs/rework` is generally a superset of `classic/develop`.
  - There are also old Issues and PRs on https://github.com/openinterpreter/openinterpreter (typically with `label:"Legacy Python"`) that contain work for this Python project, from before that repo was replaced with an unrelated Rust project.  Although they have all been closed, some contain unfinished work that never made it into this repo.
- **Search the web for existing implementations.** When you encounter a problem, check whether someone else has already encountered and resolved it. Get inspiration and precedent from similar open-source projects like [OpenCode](https://github.com/anomalyco/opencode), [gptme](https://github.com/gptme/gptme), [Aider](https://github.com/Aider-AI/aider), [Nanobot](https://github.com/HKUDS/nanobot), [CowAgent](https://github.com/zhayujie/CowAgent), [Cherry Studio](https://github.com/cherryhq/cherry-studio), etc.
- If there's an existing library that implements something you need, don't be afraid to suggest it instead of rolling your own solution.
- **Read the documentation for the APIs, formats, and tools you touch** (or check `--help`/source when documentation is missing) before implementing; don't rely on memory for external contracts. In this repo, streaming and LLM-shape code must match the real contract: check litellm's types/source (e.g. `litellm/types/utils.py` `Delta`), OpenAI's `chat.completion.chunk` schema (`tool_calls[].index`/`id`/`function.arguments`), and the provider's own streaming docs (e.g. OpenRouter's `reasoning_details`).

## Code changes

- **Match existing conventions exactly.** When changing or adding code, follow the closest existing example as precisely as possible: copy wording, parameter descriptions, section structure, naming, and formatting from the nearest function of the same kind rather than paraphrasing or inventing new phrasing.
- **Keep diffs minimal and readable.** Reviewers should see only the changes the task requires. Don't move, rename, reorder, or reformat unrelated code, tests, comments, or documentation. If a move or rename is genuinely needed, do it in its own commit and explain why. Don't mix behavior changes with refactoring or renaming: combining them makes the diff unreadable.
- **Inspect the staged diff before committing.** Check `git diff --cached --stat` and the actual diff for deleted tests, comments, moved blocks, and formatting-only changes. Every deletion or move must be intentional and called out in the commit message; formatting-only changes should not be mixed with behavior changes.

## Testing and verification

- **Don't rewrite or replace test files wholesale.** Keep existing test names and docstrings; update expectations and docstrings minimally when behavior changes, and append regression cases. Delete a test only when its behavior is demonstrably obsolete, and explain the deletion in the commit message.
- **Always write or update tests** when changing code. New functions/methods need tests; bug fixes need regression tests. **Every test function must have a docstring** explaining what behavior it verifies and why.
- **Don't write tautological tests.** Tests should exercise real behavior — the production path, an actual parser/validator, or a built artifact — not merely replace the thing being tested with a stub and assert the stub received the arguments you expected.
- **Don't weaken tests or validation just to make a change pass.** If a test encodes behavior you are intentionally changing (e.g. a characterization test pinning a bug), update or remove it and explain why in the commit message. If it's unclear whether the old behavior is a bug or intended, ask first.
- **Verify changes by running them**, not by reasoning about the diff. Run the relevant test, validator, or command; if it can't be tested automatically, say so and give a manual command or example.

- **Autonomous agents must monitor CI** after pushing: keep checking the workflow status until it passes, fixing any failures before considering the work complete.
- **Integration tests** (`@pytest.mark.integration`) call an LLM and auto-execute generated code. Locally they need `OI_RUN_INTEGRATION=1` and the provider key for the model under test: `OPENAI_API_KEY` by default, or the key matching `OI_INTEGRATION_MODEL` (`OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, …). Without both, pytest skips them. CI sets `OI_INTEGRATION_MODEL` to `openrouter/~deepseek/deepseek-flash-latest` by default, so it uses `OPENROUTER_API_KEY` (see `docs/CONTRIBUTING.md`).
- **Optional test gates skip; they do not fail.** Integration tests, OS markers (`linux_ci` / `windows_ci` / `darwin_ci`), and missing external binaries should produce a pytest skip with a clear reason—not a test failure—when prerequisites are absent.
- **Shell tests on Unix** that feed bash-syntax snippets to `subprocess_language` should call `require_bash_compatible_shell()` from `tests.helpers`: Non-bash `$SHELL` (e.g. fish) hangs instead of failing.
- **Shared test helpers** live in `tests/helpers.py` (import `from tests.helpers import …`). Do not import from `conftest.py` — it is not a stable import path on all platforms.
- **Computer tool subsystems** — keep `Computer.__init__` and `_get_all_computer_tools_list()` explicit. `tests/core/computer/test_computer.py` discovers subsystems from the `computer/` subpackages/modules and public `Computer` properties and fails if any is not wired or missing from the ordered tools list. Registry-driven `__init__` was rejected in [#121](https://github.com/endolith/open-interpreter/issues/121).
- Most of the unit tests were written after the fact by AI, with the assumption that the current state of the code was correct (which is likely not true in all cases).  Keep that in mind when a test fails.  Is your code actually wrong, or was the test written to validate incorrect code?
- **Platform-specific tests** use `linux_ci`, `windows_ci`, or `darwin_ci` markers. Add OS-only coverage to `tests/test_platform_ci.py` (or the appropriate language file) rather than running the full suite on every CI runner.
- **Manual harness tests** in `tests/test_interpreter.py` (e.g. `@pytest.mark.skip(reason="Mac only")`) are legacy developer smokes — they `assert False`, read private data (SMS), or need a display. **Do not enable them in macOS CI**; write deterministic `darwin_ci` tests in `test_platform_ci.py` instead (AppleScript and shell quoting are already covered there).

## Comments and documentation

- **Code comments explain *why*** — intent, edge cases, trade-offs — not *what*. If a comment only restates the code, make the code clearer instead. Don't delete, reword, or reformat comments, TODOs, or docs that are still accurate; keep the author's wording while it remains accurate, and avoid wording-only changes. Write comments for any future reader, not the current task: no meta-commentary about the development process (e.g. "fixing my commit according to instructions"), no comments that address the user's prompt, and no added comments on copied code that weren't there originally. Keep process discussions in chat, not in comments or commit messages.
- **Update all affected documentation** in the same change: README, code comments/docstrings, and any guides the change affects. If the project has translated READMEs, update them too when a change affects the English README.

- **`docs/` folder** — update any affected documentation pages.
- **README files** — the project has READMEs in multiple languages (`README.md`, `docs/README_ZH.md`, `docs/README_JA.md`, `docs/README_ES.md`, …). If you change something documented in the English README, update the translated versions too.

- **Keep each fact in one home.** Put cross-cutting behavior in reference docs, repository process in contributor docs, and module-private contracts beside the code. Document current shipped behavior; put decision history and rejected alternatives in commit messages, PRs, or notes.

- **Keep docs free of process narration.** Remove reasoning transcripts, implementation narration, review history, and duplicated rationale; preserve behavior, failure modes, timing, ownership, exceptions, and consequences the reader needs.

## Hygiene and privacy

- **Don't hand-edit generated artifacts.** Edit the sources they are built from instead.
- **Never commit credentials, secrets, or scratch files** (summary notes, chat dumps, session logs). Credentials come from the environment; never write API keys or tokens into files that are committed, uploaded, or published. If a scratch file is accidentally committed in an unmerged branch, remove it from history with `git rebase -i` rather than adding a "delete file" commit that leaves an add-then-delete pair.
- **Keep private names and personal details out of public artifacts.** Never name private downstream projects or codebases, real names, usernames, machine-specific paths, or internal document/case IDs in public code, tests, docs, commits, PRs, or issues. Describe the requirement generically and scrub private data before publishing. Public contributor identities, copyright/license notices, and attribution links for borrowed work are allowed; the restriction is on private or non-public details.

## Commits

- Make every commit a **small, self-contained, working unit** that completes one coherent idea and nothing else. Its tests, documentation, and related configuration belong in the same commit.
- **Fold follow-up fixes into the commit that caused them** (`git rebase -i` with `fixup`) instead of stacking "fix" commits. History should read as if each commit was correct the first time.
- **Use Conventional Commits** (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `perf:`, `build:`, `chore:`).
- Reference related issues in commits (`Fixes #N`, `Partially addresses #N`), and cross-link related PRs and issues with `#123` in both directions. When understanding a change, follow those links and treat the linked thread as one context.
- The human is the author; an AI agent helping is co-author (`Co-authored-by:` trailer).

## Writing commit messages and PR descriptions

Write for someone who has never opened the files, has no access to the conversation that produced the change, and will read this months later. The diff shows *what* changed; the message must supply the model of the system in which the change makes sense.

**Plain writing:** Write plainly and say things once. Use concrete subjects and verbs and short, direct sentences. Every sentence should add a new fact, reason, or instruction; cut filler, throat-clearing, and restatements of the same point. Avoid canned emphasis, rule-of-three lists, "not just X but Y" constructions, boilerplate summaries, unexplained jargon, and stale dates.

1. **Lead with the change.** One sentence: what changed and where. Then explain it properly.
2. **State the old behaviour as a spec.** What did the code assume, and what actually happens at runtime? Do not assume the reader can reconstruct it from function names or from the new code.
3. **Describe mechanisms, not verdicts.** Replace "flaky", "racy", "wrong" and "broken" with the sequence of events that produces the failure, quoting real input and output where possible. A label says something is bad; a mechanism says why.
4. **Explain how the old behaviour could look fine.** Where a false positive is possible, say what the passing case was actually measuring. That is usually the central insight, and it is the part a future reader cannot recover from the diff.
5. **Make the causal chain explicit and ordered.** Because A, B had no value; because B was absent, C could only guess. Use concrete nouns instead of "this" or "it" when the referent was a sentence or two back.
6. **Separate what changed from what deliberately did not.** Name the non-goal, and say where displaced responsibility or coverage now lives ("we no longer check X here; X is covered in Y"), so the next reader does not assume a gap.
7. **Keep it self-contained.** Describe the problem in words before citing issue or PR numbers, define terms on first use, and do not rely on the reader having followed the history. Links are supporting evidence, never the explanation: if understanding the change requires opening another issue or PR, the message is incomplete.
8. **Use prose for reasoning, bullets for parallel facts.** Complete sentences, one idea each. Length is not the constraint; clarity is. Chopping prose into Simple English does not make it clearer.

If you had to ask questions to understand your own change, those questions and their answers belong in the message.

Use these PR section headings: **Background** (what should work), **Problem** (what is wrong), **Visible symptoms**, **What this changes** (scope and non-goals), **Why you might not want to merge this**, **Tests**, **Related work** (when stacked PRs or merge order matter). The description should stand alone for a reviewer who has not read the issue or agent chat.

**Template:**

```
<one sentence: what changed, and where>
<background: how the thing behaves today, in terms a newcomer can follow>
<problem: the concrete failure, with real evidence, and why it could look fine>
<change: what now happens, what deliberately does not, and where that moved>
```

## PRs and issues

- **Update the PR description in the same push as the code.** Whenever an agent changes code in a pull request, it must update that PR's description in the same push. Any push that changes what the PR does updates the description, not only the first push; cover the summary, the what-changed list, the tests section, and any claim that there is no behavior change. If the scope of the change shrank during review, the description says what is actually in the diff now, and what was dropped. A PR description that contradicts the code is a bug, the same as a stale docstring or comment.

- **Call out new dependencies in the PR.** If a change adds, removes, or upgrades a dependency, say which one and why in the PR description.
- **Open a PR for every change; use a topic branch, not the default branch.** All changes must be submitted as PRs so they can be revised independently. If you are not the maintainer, do not merge or close PRs or issues, and do not delete branches that would close PRs; leave a comment with your recommended action and let the maintainer handle it. Maintainers may merge or close as appropriate.
- **Rework an existing PR in place.** Usually keep the existing PR and push updates to it rather than closing it and opening a new PR for the same idea — closing loses the review history and discussion. Replace the PR only when the approach is fundamentally different or the maintainer asks. Before force-pushing, capture the current remote head once and back up that SHA, not the rebased local branch (`remote_sha=$(git rev-parse FETCH_HEAD)` immediately after `git fetch origin <head-branch>`, then `git push origin "$remote_sha":refs/heads/backup/<head-branch>` and confirm the backup ref points to `$remote_sha`), then force-push with `--force-with-lease=<head-branch>:$remote_sha` so the push fails if the remote branch has moved since the backup; if anything goes wrong, restore from the backup. Exception: if the old head contains credentials, secrets, or committed scratch files, do not push that content to a remote backup — keep the backup locally, remove it from history, and rotate any exposed credential. Rebase standalone PRs on the default branch when updating an existing remote branch; rebase a stacked PR onto its updated parent branch instead.
- **Prefer small, reviewable PRs.** Split large efforts into stacked PRs with a clear merge order and list commits and what each one does in the description so reviewers can read commit-by-commit. Each PR should have one scope; split unrelated fixes into separate PRs and cross-link siblings. If a reviewer points out a problem outside this PR's scope, file it as a separate issue or PR and decline the suggestion for this PR rather than expanding scope.
- **Docstring wording and architecture changes are their own repo-wide PR.** Changing existing docstring text, docstring conventions, or the repository's structure/pipeline that is not required by the current behavior change is not a follow-up to tack onto an unrelated PR; open a separate PR that applies the change consistently across the whole repository, not just the files the current PR touches. Updates needed to keep docstrings and comments accurate for the behavior change in the current PR belong in that PR.
- **Say why the user might not want to merge it.** Every PR description must include a plain-English **Why you might not want to merge this** section, written for the person deciding whether to merge: state the tradeoffs, what it deliberately does not handle, and simpler alternatives considered. If there is genuinely no meaningful downside, say so in one line.
- **Address automated review comments (e.g. CodeRabbit) before flagging the PR for human review.** Verify each finding against the current code before acting; some comments are stale or out of scope. Reply with the reason when addressing a thread, and don't manually resolve threads your push already fixes — automated review re-runs on push and supersedes them. Manually resolve only stale, superseded, or out-of-scope threads, with an explanatory reply first.
- **Keep the PR a draft until CI passes**, then mark it ready for review; don't spend review attention (human or automated) on a red build.

## Done checklist

- [ ] Local tests pass (`pytest -m "not integration"`)
- [ ] CI is green (monitor until it passes)
- [ ] New logic has a test with a docstring
- [ ] All affected docs updated (READMEs, `docs/`, docstrings, AGENTS.md)
- [ ] PR references related issues with `Fixes #` only for fully resolved issues, or `Partially addresses #` for partial work

## Maintaining this file

- **Update it with the code.** When architecture, entry points, commands, environment, or conventions change, update the relevant AGENTS.md in the same commit or PR. Keep any subsystem AGENTS.md files consistent with the root, and remove instructions that no longer match the code.
- **Treat contradictions as bugs.** If two rules conflict or a rule is outdated, stop and fix the contradiction first — or bring it up for a decision if fixing it is not yours to make — then follow whatever survives. Don't silently pick a rule or layer exceptions on top. If you can't follow a rule for a task, say so and what you did instead.
- **Keep this file concise and verified.** Check paths, commands, and architectural claims against the current checkout before adding them. Prefer repo-specific rules and link to other docs instead of duplicating them.
