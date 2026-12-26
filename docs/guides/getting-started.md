# Getting started

Active Assembly Theory and Practice: assembly-code observations for active inference demonstrations (version 0.1.0 archival identifier 10.5281/zenodo.23484108).

## Install and run local checks

```bash
uv sync --locked
uv run python scripts/00_preflight.py
```

## Verification

```bash
uv run pytest tests/ -q
# or run the deterministic gate suite:
bash scripts/run_full_verification.sh
```

Inspect [../verification.md](../verification.md) for what each check proves and
[../repository-standard.md](../repository-standard.md) for the repository
contract. See [../README.md](../README.md) for the documentation front door.
