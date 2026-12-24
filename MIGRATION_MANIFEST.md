# Migration manifest: Claude Code to Google Antigravity

Audited 2026-12-24 on the owner's laptop. Nothing in `.claude/` was changed.

**Result:** there is almost nothing to convert. Stratal has no custom skills, commands, subagents, hooks, permission rules, JS workflows or MCP servers. Its rules were prose in `CLAUDE.md`, now in [AGENTS.md](AGENTS.md), which Antigravity loads by itself.

| Scanned | Found |
|---|---|
| `.claude/skills/`, `commands/`, `agents/`, `rules/`, `hooks/`, `workflows/`, `output-styles/` | None exist |
| `.claude/settings.json`, `.claude/settings.local.json` | Neither exists |
| `.claude/launch.json` | One local web server ([section 3](#3-hooks-permissions--scripts-manual-migration-needed)); untracked |
| `workflows/*.js`, `output-styles/` in the repo root | None exist |
| `.mcp.json` | Does not exist, and never did in git history |
| `~/.claude.json`, this project's entry | No MCP servers, no allowed tools; only the folder-trust flag |
| `~/.claude/settings.json` | Two Claude model preferences; no hooks, permissions or environment variables |
| `~/.claude/` `skills`, `commands`, `agents`, `rules`, `hooks`, `workflows`, `output-styles` | None exist |

Antigravity's paths and formats below come from its documentation, read on 2026-12-24. Nothing here has been tried in Antigravity.

## 1. Skills & Slash Commands

**Project and personal skills or commands: none.** So no file uses `$ARGUMENTS` or `$1`, and none lacks a `description`.

The Claude app supplied plugin skills to its sessions. Only two were ever invoked in this project, both guidance for Claude's own browser tools:

| Skill | What it does | Action |
|---|---|---|
| `anthropic-skills:built-in-browser` | How to use the Claude app's browser pane | Drop. Antigravity has a built-in `browser` subagent |
| `anthropic-skills:chrome-browser` | How to use the Claude in Chrome extension | Drop, for the same reason |

These skills are not stored in the scanned folders, so their frontmatter and arguments were not checked.

**Optional: procedures worth turning into skills.** They exist only as prose today. An Antigravity skill is `.agents/skills/<name>/SKILL.md` with a `description`.

| Suggested skill | Source |
|---|---|
| `full-gate`: run and record the milestone gate | AGENTS.md §2, `scripts/check.ps1` |
| `design-gate`: G0 to G3 and the approval log | AGENTS.md §4, SPEC §9.2 to §9.6 |
| `milestone-close`: docs, notes, merge OK, tag, push | AGENTS.md §4, ADR-0012 |
| `db-migration`: autogenerate, read, apply | AGENTS.md §2 |

## 2. Subagents

**None defined, and none were used** in this project's recorded sessions. No agent file needs its tools remapped.

If you write agents or hooks later, these are the names for the Claude tools the project relied on:

| Claude Code | Antigravity |
|---|---|
| `Read` | `read_file` |
| `Write` | `write_file` |
| `Edit` | `edit_file` |
| `Bash`, `PowerShell` | `run_command` |
| `WebSearch` | `search_web` |
| `mcp__<server>__<tool>` | `call_mcp_tool`, or `mcp_<server>_<tool>` when loaded eagerly |
| `Agent` | `invoke_subagent` |
| `Grep`, `Glob` | No separate tool in the hooks reference; search through `run_command` |
| `AskUserQuestion` | `ask_question` |

Custom agents go in `.agents/agents/<name>.md` and need `name` and `description`.

## 3. Hooks, Permissions & Scripts (Manual Migration Needed)

### What exists

| Item | Status | Migration |
|---|---|---|
| Claude hooks | None | Nothing to recreate |
| Custom permission rules (allow, ask, deny) | None. Sessions relied on the Claude app's permission mode | Choose an Antigravity preset; see below |
| JS workflows | None | Nothing to recreate |
| `~/.claude/settings.json` | `autoCompactWindow` per Claude model; `switchModelsOnFlag: false` | Drop: Claude only |

**`.claude/launch.json`** holds one configuration, `mockups`. It is started by hand, not by an event, to view the HTML mockups in `docs/design/screens/`. Run it from the repo root with the host's Python:

```powershell
python -m http.server 8765 --bind 127.0.0.1
```

Then open `http://127.0.0.1:8765/docs/design/screens/<file>.html`. While it runs, it serves the whole repository folder to this machine only.

### Scripts that do not depend on the agent

They keep working unchanged.

| Script | Trigger | Behaviour |
|---|---|---|
| `scripts/check.ps1` (`-Fast`, `-Gpu`, `-Bench`) | By hand, before a merge | Runs every quality gate in containers; stops at the first failure |
| `host/stratal-host.ps1` | By hand, during jobs or tests | Checks every 15 s. Keeps Windows awake while jobs or `docker compose run` containers run, and reports sleeps to the API |
| `.pre-commit-config.yaml` | `git commit`, **only if installed; it is not** | Ruff format check, Ruff lint and Pyright, in the `dev` container |
| `.github/workflows/ci.yml` | Push to `main`, or a pull request | Format, lint, types, unit and integration tests |

### Rules that only prose enforces

Claude was told these; nothing blocked a mistake. Antigravity can enforce them. **These are suggestions, not a copy of existing configuration.**

Its rules are `action(target)` in Deny, Ask and Allow lists, and Deny wins over Ask, which wins over Allow.

| Rule in AGENTS.md | Suggested list | Suggested targets |
|---|---|---|
| Never stage everything | Deny | `command(git add -A)`, `command(git add .)`, `command(git commit -a)` |
| Never force-push | Deny | `command(git push --force)`, `command(git push -f)` |
| Never delete the data volumes | Deny | `command(docker compose down -v)`, `command(docker volume rm)` |
| Push and merge only with the owner's OK | Ask | `command(git push)`, `command(git merge)` |
| Ask before restarting WSL | Ask | `command(wsl --shutdown)` |
| Ask before downloads | Ask | `command(docker compose build)`, `command(docker pull)` |

Limits to know about:
- **Matching is by leading words.** `git push origin main --force` or `docker compose --profile gpu build` would not match these targets. A hook that reads the whole command line is more reliable.
- **Windows is untested.** The documentation describes prefix matching for POSIX shells; check it with PowerShell.

A `PreToolUse` hook in `.agents/hooks.json`, with the matcher `run_command`, can inspect `toolCall.args.CommandLine`. Two traps:
- To block, it must exit 0 and print `{"decision": "deny", "reason": "..."}`. If it crashes or times out, **the command runs anyway**.
- On Windows, hooks run through `cmd.exe`, so a `.sh` script will not work.

**Do not add a format-on-save hook with Prettier.** It is not this project's formatter and rewrites whole files.

**Sandbox:** Antigravity's default preset runs commands in a sandbox without network access. Almost every Stratal command goes through Docker, so test `docker compose ps` first. It may need approval outside the sandbox.

## 4. MCP Servers

**None are configured for this project,** so there is no transport, command, environment variable or `${VAR}` placeholder to carry over. No secrets were found in the project's configuration.

Project sessions used only tool servers built into the Claude app. They cannot be moved:

| Server | Used for | In Antigravity |
|---|---|---|
| `Claude_Browser` | Checking screens at `http://127.0.0.1:5173` and viewing mockups | The built-in `browser` subagent |
| `claude-in-chrome` | The same, in Chrome; rarely | `/browser` |
| `ccd_turn`, `ccd_session`, `ccd_session_mgmt`, `ccd_view`, `ccd_host` | The Claude app's task list, sessions and panes | Drop |

The owner's Claude account also offers general connectors and plugin servers. No project session used them, and Stratal does not need them. They are not named here because this repository is public.

If Stratal needs an MCP server later, it goes in `.agents/mcp_config.json`. Keep credentials out of that file, since it would be committed. Repository-level servers and hooks stay blocked until you trust the folder.

## Not covered by the four sections

- **Claude's memory notes** (`~/.claude/projects/…/memory/`) do not move. Their lasting content is in AGENTS.md, and the current state is in [HANDOFF.md](HANDOFF.md).
- **`CLAUDE.md`** is not on the list of files Antigravity loads. It can be retired once its long commands have moved to `README.md`.

## Checklist

- [ ] Open `D:\Stratal` in Antigravity and trust the folder.
- [ ] Confirm that `AGENTS.md` is loaded: ask which commands are banned in this project.
- [ ] Run `docker compose ps`, then `.\scripts\check.ps1 -Fast`, to test the sandbox and permissions.
- [ ] Choose a permission preset, and add the Deny and Ask rules you want.
- [ ] Optional: create the suggested skills.

## Sources

Antigravity documentation: [rules](https://antigravity.google/docs/rules), [skills](https://antigravity.google/docs/skills), [subagents](https://antigravity.google/docs/subagents), [hooks](https://antigravity.google/docs/hooks), [permissions](https://antigravity.google/docs/permissions), [MCP](https://antigravity.google/docs/mcp), [customization discovery](https://antigravity.google/docs/customization-discovery).
