# Testing

CI (`.github/workflows/ci.yml`) runs the repository verification gates; the scheduled full-verification workflow exercises native and template toolchains.

Run the local test checks with:

```bash
uv run pytest tests/ -q
# or run the deterministic gate suite:
bash scripts/run_full_verification.sh
```

Keep tests deterministic, offline, and based on real files or crafted temporary fixtures.
