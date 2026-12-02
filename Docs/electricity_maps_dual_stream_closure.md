# Electricity Maps Dual-Stream Collection and PatchTST Integration

**Validation date:** 1 December 2026
**Status:** Implementation verified; fresh live inference currently blocked by source-data freshness.

## 1. Objective

Separate recent Electricity Maps observations into two datasets with different purposes:

1. A monitoring dataset that retains both measured and estimated observations, including provenance.
2. A measured-only dataset used by the measured-trained GREEN and BROWN PatchTST forecasting models.

Estimated observations must not enter the measured-trained PatchTST input window.

## 2. Data streams

The collector writes two independent CSV files.

| File | Purpose | Provenance |
|---|---|---|
| `data/carbon_live_observations.csv` | Monitoring and operational inspection | Measured and estimated |
| `data/carbon_measured_observations.csv` | PatchTST inference input | Measured only |

Both datasets cover the five configured Indian zones:

- IN-EA
- IN-NE
- IN-NO
- IN-SO
- IN-WE

The collector requests the monitoring stream with estimations enabled and the measured-only stream with `disableEstimations=true`.

The measured-only merge also filters provenance locally. Only records explicitly marked `is_estimated=false` are retained. Estimated, missing, and unknown provenance values are excluded.

If a measured-only collection returns no observations, the existing measured-only file is preserved rather than overwritten with an empty dataset.

## 3. Collection validation

The one-shot collection used a 168-hour request window:

`2026-11-24T15:00:00Z` to `2026-12-01T14:00:00Z`

### Monitoring stream

- 840 stored rows.
- 168 API records returned for each of the five zones.
- 124 measured and 44 estimated observations accepted per zone.
- All five zones present.
- Zero duplicate timestamp-zone pairs.
- Estimated provenance retained.

### Measured-only stream

- 620 stored rows.
- 124 measured observations accepted per zone.
- Zero estimated observations.
- All five zones present.
- Zero duplicate timestamp-zone pairs.
- Every stored record passed the `is_estimated=false` provenance check.

The measured-only data ranged from `2026-11-24T15:00:00Z` to `2026-11-29T18:00:00Z`.

These counts describe the collector's stored observations, not a complete 168-hour measured window.

## 4. PatchTST input integration

The PatchTST service now reads:

`data/carbon_measured_observations.csv`

The measured-only input loader enforces the following requirements:

- Required timestamp, zone, carbon-intensity, and provenance columns.
- Explicit measured provenance.
- No negative carbon-intensity values.
- No duplicate timestamp-zone observations.
- Complete measured observations across the requested zones.
- A 168-hour consecutive hourly input window.
- Latest complete measured observation within the configured maximum age of two hours.
- Finite model input values.

Estimated records are excluded before aggregation and window construction. Estimated observations cannot advance the latest valid measured timestamp.

The GREEN and BROWN PatchTST checkpoints loaded successfully during the dry-run.

## 5. Dry-run result and operational limitation

The PatchTST dry-run was executed with:

`--once --dry-run`

Result:

- GREEN and BROWN checkpoints loaded.
- Dry-run mode was enabled.
- Forecast publication was blocked because the latest complete measured observation was stale.
- Latest complete measured timestamp: `2026-11-29 18:00:00 UTC`.
- Reported age: 44.5 hours.
- Configured maximum age: two hours.
- No forecast was published.

This is the expected fail-closed behaviour.

Electricity Maps support previously confirmed that Indian grid measurements are generally published once daily, covering the preceding day, and that recent observations may be estimated until measured values become available. Therefore, the observed delay is consistent with the provider's reporting schedule.

The two-hour freshness policy was not relaxed. Estimated values were not substituted into the measured-trained forecasting pipeline.

**Operational status:** The dual-stream collection and measured-only input integration are verified. Fresh live PatchTST inference remains unavailable when the provider has not yet supplied sufficiently recent measured observations.

## 6. Automated validation

New collector tests were added in:

`integration/tests/test_electricity_maps_collector.py`

They verify:

1. The measured-only API request rejects estimated and unknown-provenance records.
2. The monitoring stream retains measured and estimated observations.
3. The measured-only merge excludes estimated and unknown-provenance records.
4. An empty measured-only response preserves the existing measured dataset.

The PatchTST measured-input tests in:

`integration/tests/test_patchtst_measured_input.py`

verify estimated-record exclusion, required provenance, complete measured-window enforcement, and acceptance of a complete fresh measured window.

The full regression command was:

```bash
environment/.venv/bin/python -m pytest -q integration/tests INFRA/Monitoring/tests INFRA/Simulation/tests
```

Result:

**45 passed, 1 warning in 2.90 seconds.**

The warning was the existing urllib3/OpenSSL compatibility warning caused by the Python environment using LibreSSL. It did not cause test failures.

The PatchTST service also passed Python compilation:

```bash
environment/.venv/bin/python -m py_compile ml_models/patchtst/serve_patchtst.py
```

## 7. Scope and claims

This validation establishes that:

- Monitoring and measured-only data are stored separately.
- The measured-only dataset enforces explicit measured provenance.
- PatchTST reads the measured-only dataset.
- Stale measured observations block inference and publication.
- The collector, measured-input, monitoring, and simulation regression tests pass.

This validation does **not** establish that a fresh live forecast was generated or published. It does not establish continuous collector uptime, continuous forecast availability, or improved forecasting accuracy on newly collected live data.

The measured-trained checkpoints were loaded but not retrained or modified during this work.

## 8. Closure decision

**Implementation closure: PASS**

**Live fresh-inference availability: BLOCKED BY MEASURED-DATA FRESHNESS**

Retain the two-hour freshness gate and measured-only input contract. Resume live inference only when a complete, consecutive, sufficiently recent measured window is available.

## Freshness Recheck — 2026-12-01 17:12 UTC

A further one-shot Electricity Maps collection was completed.

- Monitoring stream: 840 observations across five zones.
- Measured-only stream: 620 observations, 121 per zone.
- Latest complete measured timestamp: 2026-11-29 18:00 UTC.
- Measured observation age at verification: 47.21 hours.
- Required maximum age for live PatchTST publication: 2 hours.
- Result: freshness gate NOT PASSED.

The collector executed successfully, but the provider had not supplied
newer measured observations. No PatchTST forecast was published and no
Redis carbon snapshot was refreshed from this collection.

The live placement demonstration remains externally blocked by measured
data freshness. Existing freshness and provenance safeguards were retained.
No estimated observations were substituted for measured observations.
