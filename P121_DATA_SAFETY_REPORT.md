# P1.2.1 Data Safety Report

## Issue found
P1.1.1 added 44 real reference observations (rights unconfirmed, local-demo only) into tracked:
- `python-backend/pricing_reference_data.py`
- P1.1.1 report/register docs

This is a data-rights/compliance risk (reuse rights not confirmed).

## Forward fix applied (no history rewrite)
- Removed embedded real observations from tracked `python-backend/pricing_reference_data.py`.
- Loader now reads local gitignored file only: `python-backend/.local/pricing_reference_observations.json`.
- If file is absent, system returns empty real-reference set and continues (synthetic fixtures still available).
- Added safe format example: `python-backend/pricing_reference_observations.example.json`.
- Local backup/data file kept locally in `.local/` (gitignored).

## Git/history status
- Forward fix removes restricted data from current tracked version only.
- **Old commits still contain the data** (history not rewritten, no force push).
- Legal review required. If owner approves, history cleanup can be done later as a separate controlled operation (with explicit approval), not in this task.

## Verification
- `.local/` ignored by `.gitignore`.
- Local JSON exists locally (44 records) and is not staged.
- App/tests work when local file missing (real-data tests skip).
