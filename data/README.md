# Workload dataset

`datacenter_workload_300s.csv` is derived from a real production data-center
trace. It is used to train the next-interval CPU load forecaster.

## Source and license

- **Dataset:** DataCenter-Traces-Datasets
- **Authors:** Alejandro Fernández-Montes, Damián Fernández Cerero
- **Publisher:** Zenodo (2024-12-28)
- **DOI:** [10.5281/zenodo.14564935](https://doi.org/10.5281/zenodo.14564935)
- **License:** [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Original file:** `instance_usage_grouped_300_seconds_month.csv` (8,064 rows)

The trace aggregates VM usage across a data center every 300 seconds for about
28 days: average CPU, average memory, assigned memory, and cycles per
instruction.

## Derived schema

| Column | Meaning |
|---|---|
| `cpu_lag3` | average CPU utilization three intervals ago |
| `cpu_lag2` | average CPU utilization two intervals ago |
| `cpu_lag1` | average CPU utilization one interval ago |
| `mem_lag1` | average memory utilization one interval ago |
| `load_class` | next-interval CPU load: `low`, `medium`, or `high` |

Bucket cutoffs are terciles of the first 80% of the timeline (chronological
split), so the label definition never looks at the held-out tail. The exact
cutoffs are printed when the dataset is generated.

## Regenerate

```bash
python data/prepare_workload.py
```

This downloads the raw trace to `data/raw_instance_usage.csv` (gitignored) and
writes the derived CSV used by training.
