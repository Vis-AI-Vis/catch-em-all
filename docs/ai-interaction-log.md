# AI Interaction Log — Phase II

Chronological record of working with the AI agent (Claude Code) in this repository, for the final project report.

It complements OpenSpec: the `openspec/` change proposals record **what** was planned and built and why. This log records **how we got there**: the requests, what the agent did, decisions, dead ends and feedback between iterations.

**Format:** one section per session (newest at the bottom). Per entry: the request (short paraphrase or quote), what the agent did, the outcome or decision, and links to commits, OpenSpec changes or notebook sections.

---

## 2026-11-27: Project setup for Phase II

| # | Request | What the agent did | Outcome / decision |
|---|---------|-------------------|--------------------|
| 1 | "Is openspec available?" | Checked for the CLI and project setup. | OpenSpec CLI 2.2.0 is installed. The repo is not yet initialised (`openspec init` still to do). |
| 2 | Move `phase2_analysis_AI.ipynb` to a new feature branch `chris/phase2-analysis`. | Created the branch from `chris/phase1-analysis` and committed the notebook. | Commit `2781cf7`. The branch includes the Phase I history. |
| 3 | "How can I give you context?" | Explained the options: chat, @-mentions, editor selection, images/PDFs, URLs, `CLAUDE.md`, memory, OpenSpec. | Decided to use `CLAUDE.md` as the persistent project context. |
| 4 | `/init`: create `CLAUDE.md`. | Read the README, the `src/` modules, the notebooks and the prediction files. Merged the user's existing notes with commands, architecture, the data/caching layout and the Phase I findings. | Flagged a pitfall: the prediction cache is keyed only by dataset name, so a Phase II base-model comparison needs a separate cache name. |
| 5 | Add a requirements file and this log. The environment is the pyenv virtualenv `ai-and-vis`. | Collected the imports from `src/` and all notebooks and pinned their versions from the `ai-and-vis` environment into `requirements.txt`. Created this log. Updated `CLAUDE.md`. | Interaction is tracked in OpenSpec **and** in this log. |
| 6 | `openspec init` | Ran `openspec init` for Claude Code (`spec-driven` schema, skills installed globally). `openspec doctor` reports OK. The first draft of the config, which had extra rules and log reminders, was rejected. Asked the user to choose a wording instead. | User chose "context only": 5 project-context lines in `openspec/config.yaml`, no per-artifact rules. |
