# apertus-common agent guide

`CLAUDE.md` is a symlink to this file. Edit `AGENTS.md`, never both.

## Project references

`apertus-common` is a typed reference library for the Apertus conversation
format. The text-only implementation targets the Apertus 2 profile; external rollout
gates are tracked in DEVELOPMENT.md.

- Read `DEVELOPMENT.md`, when available, before implementing changes. This
  ignored, local-only file owns scope, plans, open decisions, and module/API
  conventions; it is not included in fresh clones.
- [docs/design.md](docs/design.md) records implemented behavior. Keep it in
  sync with code. Unplanned library ideas belong in
  [program issue #856](https://github.com/swiss-ai/apertus-program/issues/856);
  development plans belong in local `DEVELOPMENT.md`, when available.
- [README.md](README.md) provides the overview, next tasks, upstream links,
  and canonical development commands.
- Format and profile repository:
  [swiss-ai/apertus-2-format-spec-proposal](https://github.com/swiss-ai/apertus-2-format-spec-proposal).
  Read its `spec.md` and `profile/apertus_2/apertus_2.md` from upstream `v1`
  (in a checkout, `origin/v1`; a local `v1` branch may be stale).
  The implemented revision is recorded in `docs/design.md`. This repository is a
  read-only source of truth; raise conflicts instead of silently deviating.
- Tokenizer repository: [apertus-omni-tokenizer](https://github.com/swiss-ai/apertus-omni-tokenizer)
  (Python package `omnitok`). It holds each model's
  canonical tokenizer files (`tokenizers/<name>/`), the recipes and registry
  that build them (`omnitok/registry.py`) and checksums (`validation/<name>.md5`).
  The verified instruct baseline is recorded in README.md and
  `docs/design.md` (and pinned once in CI). Check upstream `main` and the registry for
  suitable updates; select and record the revision matching the model/profile.
  Loader requirements are in `docs/design.md`; source revisions/checksums are
  not enforced. Consume artifacts through `load_encoding`; never vendor or
  hand-edit tokenizer files here.
- Framework integrations: [swiss-ai/transformers](https://github.com/swiss-ai/transformers)
  and [swiss-ai/vllm](https://github.com/swiss-ai/vllm); status and open
  findings are in DEVELOPMENT.md.
- Core interface references: [openai-harmony](https://github.com/openai/harmony)
  and [mistral-common](https://github.com/mistralai/mistral-common).
- Local checkout paths of these repositories are machine-specific; keep them in
  an untracked `CLAUDE.local.md` or `AGENTS.override.md`.
- Program tracking issues are listed in the local `DEVELOPMENT.md`, when available.

## Working conventions

- Use the `Makefile` for installation, formatting, linting, type checking,
  repository checks, tests, and the full CI gate. Commands are maintained in
  the [README development section](README.md#development).
- Python >= 3.13; use `uv` for dependencies and execution.
- Follow the module and API conventions in local `DEVELOPMENT.md`, when available.
- Keep documentation and comments concise and free of em dashes.
- No Jinja maintenance or generation. Multimodal integration is out of scope.
