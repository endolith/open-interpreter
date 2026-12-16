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

## Code change guidelines

### Don't reinvent the wheel

Before writing your own bug fixes and features:

- **Check `classic/develop` and `velinxs/rework` first.** They carry newer, often better implementations that have not reached `main`. Before writing a fix, fetch and search them — `git fetch origin classic/develop`, `git fetch velinxs rework`, then `git show <branch>:<path>` or `git grep <symbol> <branch>` — and port the existing implementation if it's better, instead of inventing a second, weaker one. `velinxs/rework` is generally a superset of `classic/develop`.  
  - There are also old Issues and PRs on https://github.com/openinterpreter/openinterpreter (typically with `label:"Legacy Python"`) that contain work for this Python project, from before that repo was replaced with an unrelated Rust project.  Although they have all been closed, some contain unfinished work that never made it into this repo.
- **Read any provider/API documentation before implementing.** Streaming and LLM-shape code must match the real contract: check litellm's types/source (e.g. `litellm/types/utils.py` `Delta`), OpenAI's `chat.completion.chunk` schema (`tool_calls[].index`/`id`/`function.arguments`), and the provider's own streaming docs (e.g. OpenRouter's `reasoning_details`).
- **Search the web for existing implementations.**  When you encounter a problem, check whether someone else has already encountered and resolved it.  Get inspiration and precedent from similar open source projects like [OpenCode](https://github.com/anomalyco/opencode), [gptme](https://github.com/gptme/gptme), [Aider](https://github.com/Aider-AI/aider), [Nanobot](https://github.com/HKUDS/nanobot), [CowAgent](https://github.com/zhayujie/CowAgent), [Cherry Studio](https://github.com/cherryhq/cherry-studio), etc.
- If there's an existing library that implements something you need, don't be afraid to suggest it instead of rolling your own solution.
- **Ask first** before adding a dependency; propose it rather than silently adding one.
- Always remember to give attribution and links for anything borrowed, and verify license compatibility.

### Keep diffs minimal and readable

Reviewers should see only the changes the task requires; unrelated churn hides bugs and makes review slower.

- **Do not move, rename, reorder, or reformat existing code, tests, documentation, or comments for tidiness.** Change them only when the task requires it. If a move or rename is genuinely necessary, put it in its own commit and explain why. Don't mix behavior changes with refactoring or renaming: combining them makes the diff unreadable.
- **Do not rewrite or replace test files wholesale.** Preserve existing test names and docstrings; when behavior changes, update expectations minimally and append new regression tests. Delete a test only when its behavior is demonstrably obsolete, and explain the deletion in the commit message.
- **Do not delete or paraphrase existing comments or documentation.** Keep the author's wording while it remains accurate; edit only what the change makes wrong. Wording-only changes are churn.
- **Inspect the staged diff before committing.** Check `git diff --cached --stat` and the actual diff for deleted tests, comments, moved blocks, and formatting-only changes. Every deletion or move must be intentional and called out in the commit message; formatting-only changes should not be mixed with behavior changes.

### Testing

- **Always write or update unit tests** when changing code. New functions/methods need tests; bug fixes need regression tests.
- **Verify behavior by running it**, not by reading the diff. When a change is hard to test, say so and give a manual command or example.
- **Preserve existing tests.** Only delete a test when its behavior is demonstrably obsolete; otherwise keep it and append new cases. Do not rename or drop tests while reorganizing a file.
- **Every test function must have a docstring** explaining what behavior it verifies and why. Someone who breaks the test must be able to understand what they broke and what the intended behavior is.
- **Autonomous agents must monitor CI** after pushing: keep checking the workflow status until it passes, fixing any failures before considering the work complete.
- **Integration tests** (`@pytest.mark.integration`) call an LLM and auto-execute generated code. Locally they need `OI_RUN_INTEGRATION=1` and the provider key for the model under test: `OPENAI_API_KEY` by default, or the key matching `OI_INTEGRATION_MODEL` (`OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, …). Without both, pytest skips them. CI sets `OI_INTEGRATION_MODEL` to `openrouter/~deepseek/deepseek-flash-latest` by default, so it uses `OPENROUTER_API_KEY` (see `docs/CONTRIBUTING.md`).
- **Optional test gates skip; they do not fail.** Integration tests, OS markers (`linux_ci` / `windows_ci` / `darwin_ci`), and missing external binaries should produce a pytest skip with a clear reason—not a test failure—when prerequisites are absent.
- **Shell tests on Unix** that feed bash-syntax snippets to `subprocess_language` should call `require_bash_compatible_shell()` from `tests.helpers`: Non-bash `$SHELL` (e.g. fish) hangs instead of failing.
- **Shared test helpers** live in `tests/helpers.py` (import `from tests.helpers import …`). Do not import from `conftest.py` — it is not a stable import path on all platforms.
- **Computer tool subsystems** — keep `Computer.__init__` and `_get_all_computer_tools_list()` explicit. `tests/core/computer/test_computer.py` discovers subsystems from the `computer/` subpackages/modules and public `Computer` properties and fails if any is not wired or missing from the ordered tools list. Registry-driven `__init__` was rejected in [#121](https://github.com/endolith/open-interpreter/issues/121).
- Most of the unit tests were written after the fact by AI, with the assumption that the current state of the code was correct (which is likely not true in all cases).  Keep that in mind when a test fails.  Is your code actually wrong, or was the test written to validate incorrect code?
- **Platform-specific tests** use `linux_ci`, `windows_ci`, or `darwin_ci` markers. Add OS-only coverage to `tests/test_platform_ci.py` (or the appropriate language file) rather than running the full suite on every CI runner.
- **Manual harness tests** in `tests/test_interpreter.py` (e.g. `@pytest.mark.skip(reason="Mac only")`) are legacy developer smokes — they `assert False`, read private data (SMS), or need a display. **Do not enable them in macOS CI**; write deterministic `darwin_ci` tests in `test_platform_ci.py` instead (AppleScript and shell quoting are already covered there).

### Documentation

When changing code, update **all** relevant documentation:

- **Code comments and docstrings** — keep them accurate and up-to-date.
- **`docs/` folder** — update any affected documentation pages.
- **README files** — the project has READMEs in multiple languages (`README.md`, `docs/README_ZH.md`, `docs/README_JA.md`, `docs/README_ES.md`, …). If you change something documented in the English README, update the translated versions too.
- **`AGENTS.md`** — update this file if the development guidelines change or there is something non-obvious that an agent needs to know in future jobs.

### Commits

- **Make every commit a small, self-contained, working unit that completes one coherent idea—and nothing else** (i.e., both atomic and logical). Unrelated edits belong in separate commits even when each is small (e.g. a workflow trigger change and a pytest marker are two commits). A commit's idea includes everything that supports it—its tests, documentation, and any CI/workflow changes for it—so keep those in the same commit as the code they describe, not in a later commit for a different feature, and reviewers can read commit-by-commit while `git revert <commit>` undoes one idea cleanly.
- **Fold follow-up fixes into the commit that caused the problem.** If a commit in an unmerged branch needs a small fix (e.g. it broke CI), squash that fix into the original commit with `git rebase -i` (mark it `fixup`) rather than stacking a "fix CI" commit on top. History should read as if each commit was correct the first time, so every commit is one coherent, CI-green unit.
- **Never commit agent-generated scratch files.** AI assistants sometimes write summary/status notes into the repo (e.g. `*_summary.md`, session notes, chat dumps); these are not part of the codebase and must not be committed. If one is accidentally committed in an unmerged branch, remove it from history with `git rebase -i` rather than adding a "delete file" commit that leaves an add-then-delete pair.
- **Write comprehensive commit messages.** The subject line is a concise summary; the body must explain the problem being solved, the chosen approach, and any trade-offs. Provide the *context* that makes the diff understandable—why each change exists and what it achieves. Avoid meta-commentary about the commit itself (e.g., "fixing my commit according to instructions"). Keep process discussion in chat. What that context must contain is spelled out in *Writing commit messages and PR descriptions* below.
- **Use Conventional Commits** (e.g., `feat:`, `fix:`, `docs:`, `test:`, `chore:`) to categorize changes and enable automated changelog generation.
- Reference related issues (`Fixes #N`, `Partially addresses #N`).
- **Authorship:** In this repo, the human is author and AI is coauthor. Use `Co-authored-by:` trailer in commit message.

### Writing commit messages and PR descriptions

Write for someone who has never opened the files, has no access to the conversation that produced the change, and will read this months later. The diff shows *what* changed; the message must supply the model of the system in which the change makes sense.

1. **Lead with the change.** One sentence: what changed and where. Then explain it properly.
2. **State the old behaviour as a spec.** What did the code assume, and what actually happens at runtime? Do not assume the reader can reconstruct it from function names or from the new code.
3. **Describe mechanisms, not verdicts.** Replace "flaky", "racy", "wrong" and "broken" with the sequence of events that produces the failure, quoting real input and output where possible. A label says something is bad; a mechanism says why.
4. **Explain how the old behaviour could look fine.** Where a false positive is possible, say what the passing case was actually measuring. That is usually the central insight, and it is the part a future reader cannot recover from the diff.
5. **Make the causal chain explicit and ordered.** Because A, B had no value; because B was absent, C could only guess. Use concrete nouns instead of "this" or "it" when the referent was a sentence or two back.
6. **Separate what changed from what deliberately did not.** Name the non-goal, and say where displaced responsibility or coverage now lives ("we no longer check X here; X is covered in Y"), so the next reader does not assume a gap.
7. **Keep it self-contained.** Describe the problem in words before citing issue or PR numbers, define terms on first use, and do not rely on the reader having followed the history. Links are supporting evidence, never the explanation: if understanding the change requires opening another issue or PR, the message is incomplete.
8. **Use prose for reasoning, bullets for parallel facts.** Complete sentences, one idea each. Length is not the constraint; clarity is. Chopping prose into Simple English does not make it clearer.

If you had to ask questions to understand your own change, those questions and their answers belong in the message.

**Template:**

```
<one sentence: what changed, and where>
<background: how the thing behaves today, in terms a newcomer can follow>
<problem: the concrete failure, with real evidence, and why it could look fine>
<change: what now happens, what deliberately does not, and where that moved>
```

### Comments


- **Code comments** explain *why*: the intent, non-obvious reasoning, edge cases, and business logic. If a comment is needed to restate what the code does, rewrite the code to be clearer instead. Historical context that explains current behavior is acceptable. Remove meta-commentary about the development process (e.g., "fixing my commit according to instructions" or "now following the directions"). Keep process discussions in chat, not in comments or commit messages.
- Don't delete, omit, or paraphrase comments while changing things. Comments are just as important as code.
- **Don't hand-edit generated artifacts.** Edit the sources they are built from instead.
- **Never commit credentials or secrets.**

### PRs and Issues

- **Always open a PR for your work.** All changes must be submitted as PRs so they can be revised independently. This applies to every agent, including cloud agents working in ephemeral sandboxed sessions: never finish a task without opening a PR, since the sandbox filesystem is lost when the session ends.
- **Rework an existing PR in place.** When asked to rebase or fix a PR, modify the PR's actual head branch and force-push with `--force-with-lease`—don't create a new parallel branch and point people at it. First push a backup of the head branch to the remote (e.g. `git push origin <head-branch>:backup/<head-branch>`) and confirm the backup ref exists, so the original is recoverable even if the local environment is lost; only then rewrite the branch. If anything goes wrong, restore from the backup.
- **Rebase on main.** When editing an existing remote branch you should typically rebase on `main`, so it runs against the latest test suite and the merge history is less messy.
- **Prefer small, reviewable PRs.** Split large efforts into stacked PRs with a clear merge order. Each PR should have one scope that is easy to review and merge; the description should list commits and what each one does so reviewers can read commit-by-commit.
- **Don't expand a PR's scope because a reviewer pointed something out.** Reviewer comments may flag pre-existing or out-of-scope issues; if a comment isn't about code this PR changed, fix it in its own PR and rebase on top of that, rather than scope-creeping the PR under review.
- **Unrelated docstring wording and architecture changes are their own repo-wide PR.** Changing existing docstring text, docstring conventions, or the repository's structure/pipeline is not a follow-up to tack onto an unrelated PR; open a separate PR that applies the change consistently across the whole repository, not just the files the current PR touches. Corrections required by the current change (for example, keeping a docstring accurate when its behavior changes) stay in that PR.
- Check if there are any Issues related to the change you are making, and if so, mention it in the PR. If the change fully resolves the Issue, write `Fixes #…` in the relevant commit message so that the Issue is auto-closed on merge. If the change only partly resolves the Issue, write `Partially addresses #…` instead.
- **PR descriptions** should stand alone for a reviewer who has not read the issue or agent chat. Use short sections: **Background** (what should work), **Problem** (what is wrong), **Visible symptoms** (what users or CI observe), **What this changes** (scope and non-goals), **Why you might not want to merge this**, **Tests** (what was added or updated). Add **Related work** only when stacked PRs or merge order matter. Split unrelated fixes into separate PRs; cross-link siblings when you do.
- **Say why the user might not want to merge it.** Every PR description must include a plain-English **Why you might not want to merge this** section, written for the person deciding whether to merge rather than for someone auditing the diff. State the tradeoffs the change accepts (a new dependency, a behavior or public-API change, extra latency, migration cost, new failure modes), what it deliberately does not handle, and any simpler or alternative ways to get the same result that were considered and why they were not chosen. If there is genuinely no meaningful downside, say so in one line rather than leaving the section out. This is the case against taking the change, not a restatement of it.
- **Agents must not merge or close PRs or issues, or delete branches that would close PRs.** Maintainers can take those actions. Agents must leave a comment with the recommended action and let a maintainer handle it.

#### CodeRabbit review workflow

CodeRabbit auto-reviews on every push and posts a new review each round. It re-reviews each commit, so expect a fresh "Actionable comments posted" summary after every force-push; older review threads stay open even after they're superseded.

- **Verify each finding against the current code before acting.** Some comments are stale (superseded by a later push) or out of scope (e.g. a comment pointing at code that belongs to a different open PR — fix it there, not in the PR under review).
- **When a thread is addressed, resolve it WITH an explanatory reply** stating why it's resolved — don't just mark it resolved silently.
- Each round only surfaces new or still-unresolved findings, and may re-flag a finding as a "duplicate" when it iterates on its own earlier suggestion.
- CodeRabbit's "🪄 Autofix" checkboxes and "🤖 Prompt for AI agents" sections are optional conveniences; the `🤖 Prompt for AI agents` block is a machine-readable list of the findings to verify/fix.

### Done checklist

- [ ] Local tests pass (`pytest -m "not integration"`)
- [ ] CI is green (monitor until it passes)
- [ ] Behavior verified (command run, tests, or a clear reason it can't be)
- [ ] New logic has a test with a docstring
- [ ] All affected docs updated (READMEs, `docs/`, docstrings, AGENTS.md)
- [ ] No credentials, secrets, or scratch files in the diff
- [ ] Commits are atomic and their messages explain why
- [ ] PR description includes "Why you might not want to merge this"
- [ ] PR references related Issue with `Fixes #` (or `Partially addresses #` for a partial fix)
