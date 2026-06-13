# Space Collision Prediction & Mitigation System

An AI pipeline that screens satellite conjunction events and ranks them by collision
risk, so operators can prioritise the encounters that matter. Built on the public
**ESA Kelvins Collision Avoidance Challenge** dataset.

## What it does

Data (CDMs) → feature engineering → risk model → **ranked per-event risk scores** → dashboard.

The backend emits a single `events.json` the frontend renders: KPI summary, a risk-ranked
event table, and per-event detail. See [`CONTRACT.md`](CONTRACT.md) for the exact schema.

## Quick start

```bash
# 1. environment
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. data (~221 MB, official ESA release on Zenodo, CC-BY-4.0)
chmod +x download_kelvins.sh && ./download_kelvins.sh

# 3. generate the dashboard data
python score_events.py "data/.../train_data.csv" -o events.json
```

`events_sample.json` is committed as a ready example so the frontend can be built
without downloading anything.

## Repo contents

| file | what it is |
|------|------------|
| `score_events.py`        | scoring service — CDMs in, ranked risk JSON out |
| `kelvins_loader.py`      | dataset loader + sanity profiler |
| `download_kelvins.sh`    | fetches the official dataset from Zenodo |
| `kelvins_model.ipynb`    | the model: features, cross-validation, significance test |
| `CONTRACT.md`            | frontend data contract (the `events.json` schema) |
| `MODEL_REPORT.md`        | **how good the model is, honestly** — read this |
| `events_sample.json`     | example output for the frontend |

## The model result, in one line

A latest-risk-prediction (LRP) baseline is a very strong benchmark on this problem;
our model incorporates encounter-geometry signal but does **not** significantly beat
LRP in cross-validation — a finding consistent with the original ESA challenge, where
most teams also failed to beat it. Full numbers and reasoning in
[`MODEL_REPORT.md`](MODEL_REPORT.md).

## Scope & honesty note

Risk scores here are a **screening / triage** signal for prioritising operator attention,
derived from public tracking data — not a certified probability of collision. Operational
collision avoidance uses precise Conjunction Data Messages with full covariance.
