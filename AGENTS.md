# AGENTS.md

Open Interpreter — Python CLI (3.11+) that lets LLMs execute code locally. Uses LiteLLM, ipykernel/jupyter-client, Rich, FastAPI.

This repo (`endolith/open-interpreter`) is the community-maintained home of OI Classic (Python). Contributions belong here (branches `main` and `classic/develop`). The original home [openinterpreter/openinterpreter](https://github.com/openinterpreter/openinterpreter) is now an unrelated Rust coding agent (Codex fork). Do not treat it as upstream or copy its architecture. OpenInterpreter.com is now dedicated to an unrelated desktop tool.

## Quick commands

- `pytest -m "not integration"` – fast local unit tests (skip LLM calls)
- `pytest -k "test_name"` – run a single test
- `ruff check .` – lint
- `ruff format .` – auto-format
- `OI_RUN_INTEGRATION=1 pytest -m integration` – integration tests (also needs the provider key for the model: `OPENAI_API_KEY` by default, or the key matching `OI_INTEGRATION_MODEL`; use sparingly locally)

## Development setup

Features from this branch will eventually be merged into `main`.

Any feature branches that target `classic/develop` should have a `develop/` prefix.  Most changes should just be committed directly to `classic/develop`, though.

Tests **do** run on this branch — run them. The suite is currently green
(`python -m pytest -m "not integration"` — 583 passed, 0 failed), so a failure is
yours until shown otherwise. Skips are expected and legitimate: they gate on
things a given machine does not have (`pwsh`, `R`, `yq`, `gawk`, `patch`, `poke`), and each says which.

Most unit tests here were written after the fact by an AI, assuming the code was
correct — so a surprising failure is more often a bad test than a regression (see
Testing below). Check which before assuming either way.

**CI runs on pull requests into any branch, but not on direct pushes to
`classic/develop`.** `.github/workflows/python-package.yml` triggers on `push` only
for `main`, while its bare `pull_request:` trigger has no branch filter — so a PR
targeting `classic/develop` does run the full lint/test matrix, and its checks are
real. Direct pushes to `classic/develop` start nothing. Verify a direct commit
locally:

    python -m ruff check interpreter tests     # the same lint gate CI runs
    python -m pytest -m "not integration" -q

The workflow installs `.[server,dev,web]`; a dependency a test needs must be
declared in one of those extras or the test must skip with a clear reason when
it is absent — never rely on the developer's machine having it.

The branch **is** lint-clean: `ruff check interpreter tests` passes, so any error it
reports is one you introduced. That was not always true. Six standing
`F821`/`F601` errors used to be documented here as an accepted baseline, and all
six have since been fixed — and all six were real defects, not style:

- `display.py` called `get_monitors()`, a name never imported (the module lazy-imports
  `screeninfo`), so `toolbox.display.view()` raised `NameError` on every call.
- `point.py` read `model_path` three times and never assigned it. It never fired
  because `fast_model = True` made the block dead, so it sat latent behind a flag.
- `terminal_interface.py`'s edit `extension_map` listed `cmd`/`bash` twice. The
  duplicates agreed, so nothing broke — but disagreeing duplicates would have
  silently changed which syntax highlighting the editor used.

If you hit lint errors and believe they predate your work, check `git log` before
dismissing them. Do not reintroduce the "standing baseline" framing to avoid a
drive-by fix; give the fix its own commit instead.

## Codebase map

- `interpreter/terminal_interface/start_terminal_interface.py:main` — CLI entry
  (`interpreter` command). Parses args, builds the `Interpreter`, starts it.
- `interpreter/terminal_interface/terminal_interface.py` — the interactive REPL
  (chat loop, confirmations, display). `%`-commands in `magic_commands.py`;
  profiles (`--profile os`, `--local`, …) in `profiles/defaults` +
  `validate_llm_settings.py`.
- `interpreter/core/core.py` — the `Interpreter` object (config, `chat()`).
- `interpreter/core/respond.py` — the respond loop (LLM chunks → code blocks →
  execution → approval). `_respond_and_store` is the seam most tests patch.
- `interpreter/core/llm/` — LiteLLM wrapper (`llm.py`; see Model providers above),
  streaming runners (`run_tool_calling_llm.py`, `run_text_llm.py`),
  message conversion in `utils/`
  (`convert_to_openai_messages`, `merge_deltas`, `parse_partial_json`), and
  `utils/provider_quirks.py` — the per-route `Quirks` table (stream options,
  thinking parameters) resolved once from the truthful route name. Add a row
  there for a new provider instead of another check on the model string.
  `utils/reasoning_lines.py` drops reasoning lines that are only a hollow
  directive ("Run.", "Execute.", "Let's do it.") from both the live stream and
  the history echoed back on later turns.
- `interpreter/core/async_core.py` — the async HTTP/WebSocket server
  (`AsyncInterpreter`, `Server`, `create_router`; FastAPI + janus queues + worker
  threads). Owns the approval handshake (`pending_confirmation`, `_approval_event`),
  the output queue, and the OpenAI-compatible endpoints. Largest under-covered
  file; `docs/ROADMAP.md` Phase 1b has the workflow (pin behaviour first, flip
  pins in the fix PR).
- `interpreter/core/computer/` — execution backends. Shell/Python/etc. go through
  `terminal/languages/subprocess_language.py`); desktop control lives in
  `core/toolbox/` (`mouse/`, `keyboard/`, `display/`, `vision/`, `mail/`, `sms/`,
  `calendar/`, `contacts/`, `clipboard/`, `files/`, `history/`, `browser/`, `web/`,
  `os/`) and
  is the mostly-uncovered OS-integration cluster. `interpreter/computer_use/` at
  top level is the deprecated Anthropic demo — excluded from coverage, do not
  touch. **There is no `core/computer/` on this branch**; that layout is `main`'s.
- `interpreter/core/utils/` — small helpers (`truncate_output`, `prompt_choice`
  for y/n prompts, telemetry, `introspect` — the bare-kernel `introspect(obj,
  'keyword')` signature lister, loaded by path in `jupyter_language.py`).
  `prompt_choice` takes only exact single letters and re-prompts on anything
  else.
- `interpreter/core/code_evaluation/` — the optional, display-only safety
  annotation. Sends the code block, its language, the tracked cwd, and a policy
  string to a decision model through `litellm.systemone()` (Jev, Clef, Luna, or a
  local/self-hosted server), asks atomic effect questions, and derives red /
  yellow / green from **one** threshold in `ontology.py`. It never authorizes
  execution; `would_allow` is computed for a future allowlist rule. Literal
  secrets are redacted with the same `sanitize_secrets` path as chat, and every
  provider error becomes `unknown`, never `green`.
- `interpreter/core/tools/file_edit.py` — file-editing tool.
- `scripts/wtf.py` — standalone "fix my last terminal error" CLI.
- **Dead or fragile live code**: `Skills.run()` (in `core/toolbox/skills`),
  `api.openinterpreter.com` callers, torch-based icon
  grounding. macOS-only (AppleScript/DB-gated): mail, sms, calendar, contacts.
  Moondream/EasyOCR vision is **not** present here — that is `main`.

## Model providers

Prefixes that route to a specific provider are wired in `Llm.load()`
(`interpreter/core/llm/llm.py`), next to the dashscope and deepseek blocks:

- `openai/…`, `openrouter/…`, `anthropic/…` etc. — resolved by LiteLLM itself, no OI code.
- `dashscope-us/`, `dashscope-intl/`, `deepseek/` — OI sets `api_base`/`api_key` from env vars.
- `opencode_go/…` — as above, plus a required `x-opencode-session` header, a hard
  requirement on `OPENCODE_GO_API_KEY` (never `OPENAI_API_KEY`), a refusal for the
  Go models that are not served over chat completions, and a hardcoded answer for
  the one vision-capable model. See `docs/settings/all-settings.mdx`.
- `i` — the free hosted model was shut down; selecting it now fails loudly instead of pointing at a dead endpoint.

Three things to know before adding another prefix:

- **Do not rewrite the model name to make LiteLLM route it.** `self.model` is
  read by every provider gate in the codebase — tool-call format, reasoning
  padding, vision, secret sanitising — so overwriting it with a different
  provider's name makes all of them decide wrongly and quietly. `opencode_go/`
  used to be rewritten to `openai/<model>`, and that single overloading caused a
  run of unrelated-looking misroutings. The correct shape is: keep `self.model`
  truthful, and pass the wire name plus `custom_llm_provider` in the params
  inside `run()`. LiteLLM has no `opencode_go` provider, so both parts are
  needed. The outgoing request is identical to the rewritten form — verified
  against the gateway.
- **A provider prefix that LiteLLM does not know needs its metadata supplied
  explicitly.** LiteLLM has no entry for these ids, so anything it would
  otherwise answer (context window, vision support, tool-call format) comes back
  as a miss. A miss is worse than an answer when the consequence is silent: an
  unknown context window means trimming to 8000 tokens, and unknown vision means
  images replaced by text descriptions. `opencode_go/` hardcodes the endpoint
  split and the one vision-capable model, and reads context/output limits from
  the upstream catalog (`models.dev`, provider `opencode-go`) with a static copy
  as fallback. Note the gateway's own `/zen/go/v1/models` returns ids only — it
  carries no limits, which is why the upstream catalog is used instead.
- Pointing a model at an `api_base` makes LiteLLM resolve an unset `api_key` from
  the environment, so an ambient `OPENAI_API_KEY` gets sent as `Authorization:
  Bearer` to that host. A prefix with its own credential must set `api_key`
  explicitly or fail loudly.
- `start_terminal_interface.py` has a hardcoded allowlist of prefixes that must not be
  re-prefixed when `--api_base` is set; a new prefix needs adding there too.

The build backend is hatchling with PEP 621 metadata (`[project]` in `pyproject.toml`); there is no lock file — CI installs via pip. The package manager may change — always check `pyproject.toml` and CI for the current approach.

## Code change guidelines

### Don't reinvent the wheel

Before writing your own bug fixes and features:

- **Check `classic/develop` and `velinxs/rework` first.** They carry newer, often better implementations that have not reached `main`. Before writing a fix, fetch and search them — `git fetch origin classic/develop`, `git fetch velinxs rework`, then `git show <branch>:<path>` or `git grep <symbol> <branch>` — and port the existing implementation if it's better, instead of inventing a second, weaker one. `velinxs/rework` is generally a superset of `classic/develop`.  
  - There are also old Issues and PRs on https://github.com/openinterpreter/openinterpreter (typically with `label:"Legacy Python"`) that contain work for this Python project, from before that repo was replaced with an unrelated Rust project.  Although they have all been closed, some contain unfinished work that never made it into this repo.
- **Read any provider/API documentation before implementing.** Streaming and LLM-shape code must match the real contract: check litellm's types/source (e.g. `litellm/types/utils.py` `Delta`), OpenAI's `chat.completion.chunk` schema (`tool_calls[].index`/`id`/`function.arguments`), and the provider's own streaming docs (e.g. OpenRouter's `reasoning_details`).
- **Search the web for existing implementations.**  When you encounter a problem, check whether someone else has already encountered and resolved it.  Get inspiration and precedent from similar open source projects like [OpenCode](https://github.com/anomalyco/opencode), [gptme](https://github.com/gptme/gptme), [Aider](https://github.com/Aider-AI/aider), [Nanobot](https://github.com/HKUDS/nanobot), [CowAgent](https://github.com/zhayujie/CowAgent), [Cherry Studio](https://github.com/cherryhq/cherry-studio), etc.
- If there's an existing library that implements something you need, don't be afraid to suggest it instead of rolling your own solution.
- Always remember to give attribution and links for anything borrowed, and verify license compatibility.

### Keep diffs minimal and readable

Reviewers should see only the changes the task requires; unrelated churn hides bugs and makes review slower.

- **Do not move, rename, reorder, or reformat existing code, tests, documentation, or comments for tidiness.** Change them only when the task requires it. If a move or rename is genuinely necessary, put it in its own commit and explain why.
- **Do not rewrite or replace test files wholesale.** Preserve existing test names and docstrings; when behavior changes, update expectations minimally and append new regression tests. Delete a test only when its behavior is demonstrably obsolete, and explain the deletion in the commit message.
- **Do not delete or paraphrase existing comments or documentation.** Keep the author's wording while it remains accurate; edit only what the change makes wrong. Wording-only changes are churn.
- **Inspect the staged diff before committing.** Check `git diff --cached --stat` and the actual diff for deleted tests, comments, moved blocks, and formatting-only changes. Every deletion or move must be intentional and called out in the commit message; formatting-only changes should not be mixed with behavior changes.

### Testing

- **Always write or update unit tests** when changing code. New functions/methods need tests; bug fixes need regression tests.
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
- **Fold follow-up fixes into the commit that caused the problem.** If a commit in an unmerged branch needs a small fix (e.g. it broke CI), squash that fix into the original commit with `git rebase -i` (mark it `fixup`) rather than stacking a "fix CI" commit on top. History should read as if each commit was correct the first time, so every commit is one coherent, CI-green unit.  (Actually in `develop` if the fix is several commits later, just leave it clearly marked so it can be folded into the feature PR later.)
- **Never commit agent-generated scratch files.** AI assistants sometimes write summary/status notes into the repo (e.g. `*_summary.md`, session notes, chat dumps); these are not part of the codebase and must not be committed. If one is accidentally committed in an unmerged branch, remove it from history with `git rebase -i` rather than adding a "delete file" commit that leaves an add-then-delete pair.
- **Write comprehensive commit messages.** The subject line is a concise summary; the body must explain the problem being solved, the chosen approach, and any trade-offs. Provide the *context* that makes the diff understandable—why each change exists and what it achieves. Avoid meta-commentary about the commit itself (e.g., "fixing my commit according to instructions"). Keep process discussion in chat.
- **Use Conventional Commits** (e.g., `feat:`, `fix:`, `docs:`, `test:`, `chore:`) to categorize changes and enable automated changelog generation.

### Comments

- **Code comments** explain *why*: the intent, non-obvious reasoning, edge cases, and business logic. If a comment is needed to restate what the code does, rewrite the code to be clearer instead. Historical context that explains current behavior is acceptable. Remove meta-commentary about the development process (e.g., "fixing my commit according to instructions" or "now following the directions"). Keep process discussions in chat, not in comments or commit messages.
- Don't delete, omit, or paraphrase comments while changing things. Comments are just as important as code.

### PRs and Issues

- In the develop branch, don't create PRs. Features will be merged into `main` as PRs eventually.
- **When a feature does go to `main`, open a PR for it.** All changes must be submitted as PRs so they can be revised independently.
- **Rework an existing PR in place.** When asked to rebase or fix a PR, modify the PR's actual head branch and force-push with `--force-with-lease`—don't create a new parallel branch and point people at it. First push a backup of the head branch to the remote (e.g. `git push origin <head-branch>:backup/<head-branch>`) and confirm the backup ref exists, so the original is recoverable even if the local environment is lost; only then rewrite the branch. If anything goes wrong, restore from the backup.
- **Rebase on main.** When editing an existing remote branch you should typically rebase on `main`, so it runs against the latest test suite and the merge history is less messy.
- **Prefer small, reviewable PRs.** Split large efforts into stacked PRs with a clear merge order. Each PR should have one scope that is easy to review and merge.
- **Don't expand a PR's scope because a reviewer pointed something out.** Reviewer comments may flag pre-existing or out-of-scope issues; if a comment isn't about code this PR changed, fix it in its own PR and rebase on top of that, rather than scope-creeping the PR under review.
- Check if there are any Issues related to the change you are making, and if so, mention it in the PR and write `Fixes #…` in the relevant commit message, so that the Issue will be auto-closed on merge.
- **PR descriptions** should stand alone for a reviewer who has not read the issue or agent chat. Use short sections: **Background** (what should work), **Problem** (what is wrong), **Visible symptoms** (what users or CI observe), **What this PR changes** (scope and non-goals), **Why you might not want to merge this**, **Tests** (what was added or updated). Add **Related work** only when stacked PRs or merge order matter. Split unrelated fixes into separate PRs; cross-link siblings when you do.
- **Say why the user might not want to merge it.** Every PR description must include a plain-English **Why you might not want to merge this** section, written for the person deciding whether to merge rather than for someone auditing the diff. State the tradeoffs the change accepts (a new dependency, a behavior or public-API change, extra latency, migration cost, new failure modes), what it deliberately does not handle, and any simpler or alternative ways to get the same result that were considered and why they were not chosen. If there is genuinely no meaningful downside, say so in one line rather than leaving the section out. This is the case against taking the change, not a restatement of it.
- **Agents never merge or delete or close PRs, or delete branches that would close PRs.** Leave a comment with your recommended action and let a maintainer handle it.

#### CodeRabbit review workflow

No PRs, so no CodeRabbit. :D
