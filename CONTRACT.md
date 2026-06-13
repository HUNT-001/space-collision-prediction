# Collision Risk Dashboard — Data Contract

The backend emits a single JSON file (`events.json`) that the frontend renders.
Build against `events_sample.json` — it's real output and matches this schema exactly.

## Top-level shape

```json
{
  "generated_at": "2026-06-13T...Z",        // ISO timestamp, for a "last updated" label
  "model": "lrp+0.25*correction",            // shown in footer/about
  "threshold_high_risk": -6.0,               // risk >= this => "high"
  "score_meaning": "predicted_risk is log10(probability of collision); screening/triage score, not a certified Pc",
  "summary": { ... },                        // for KPI cards
  "events": [ ... ]                          // for the ranked table + detail view
}
```

## summary  (KPI cards at top of dashboard)

| field                 | type | meaning                                  |
|-----------------------|------|------------------------------------------|
| `total_events`        | int  | total conjunction events scored          |
| `high_risk_count`     | int  | how many are high-risk                   |
| `max_predicted_risk`  | float| highest (worst) risk score in the set    |

## events[]  (already sorted worst-first; `rank` 1 = most dangerous)

| field                          | type   | UI use                                          |
|--------------------------------|--------|-------------------------------------------------|
| `event_id`                     | int    | row key, detail-view id                         |
| `rank`                         | int    | table order (1 = highest risk)                  |
| `predicted_risk`               | float  | the score; log10(Pc). Higher = worse. Range ~ -30 .. -1 |
| `collision_probability`        | float  | `10**predicted_risk`, human-readable Pc         |
| `risk_level`                   | string | `"high"` or `"low"` — drives row color/badge    |
| `time_to_tca_days`             | float  | days until closest approach (freshness)         |
| `n_cdms`                       | int    | how many tracking messages informed this event  |
| `key_features.miss_distance_m` | float  | closest predicted separation, meters            |
| `key_features.relative_speed_m_s` | float | closing speed, m/s                            |
| `key_features.mahalanobis_distance` | float | statistical separation (low = concerning)   |
| `key_features.chaser_object_type` | string | DEBRIS / PAYLOAD / ROCKET BODY / UNKNOWN / TBA |

## Suggested views (maps cleanly to the project's dashboard plan)

- **KPI cards** — `summary.total_events`, `summary.high_risk_count`, `summary.max_predicted_risk`.
- **Ranked table** — iterate `events`; color rows by `risk_level`; columns: rank, event_id,
  predicted_risk, miss_distance_m, time_to_tca_days, chaser_object_type.
- **Detail panel** — on row click, show all `key_features` + `collision_probability` + `n_cdms`.
- **Risk heatmap / chart** — bucket `events` by `predicted_risk` (e.g. -30..-12..-6..0).

## Notes for the demo
- Present `predicted_risk` as a **screening/triage** score for prioritizing operator attention,
  not a certified collision probability. The `score_meaning` field says this verbatim — surface it.
- The list is pre-sorted; the frontend can render `events` in order with no extra sorting.
- Regenerate anytime: `python score_events.py train_data.csv -o events.json`.
