"""Prepare a real workload-forecasting dataset from a public production trace.

Source: Fernández-Montes, A.; Fernández Cerero, D. (2024),
"DataCenter-Traces-Datasets", Zenodo, DOI 10.5281/zenodo.14564935, CC-BY 4.0.
The CSV aggregates real data-center VM usage every 300 seconds for ~28 days
(8,064 samples: avg CPU, memory, assigned memory, cycles-per-instruction).

The model forecasts the *next* interval's CPU load class from recent history:
  features: cpu[t-3], cpu[t-2], cpu[t-1], mem[t-1]
  label:    low / medium / high bucket of cpu[t]

Buckets use terciles computed on the first 80% of the timeline (chronological
split) so the label definition does not peek at the held-out tail.

Usage:
    python data/prepare_workload.py [--raw data/raw_instance_usage.csv]
                                    [--output data/datacenter_workload_300s.csv]
"""

import argparse
import csv
import urllib.request
from pathlib import Path

SOURCE_URL = (
    "https://zenodo.org/records/14564935/files/"
    "instance_usage_grouped_300_seconds_month.csv?download=1"
)
REQUIRED = ["avg_cpu", "avg_mem", "avg_assigned_mem", "avg_cycles_per_instruction"]


def ensure_raw(path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading source trace -> {path}")
    urllib.request.urlretrieve(SOURCE_URL, path)


def terciles(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    n = len(ordered)
    return ordered[int(n / 3)], ordered[int(2 * n / 3)]


def build(raw: Path, output: Path) -> dict:
    with open(raw, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Source trace missing columns: {missing}")
        rows = list(reader)

    cpu = [float(r["avg_cpu"]) for r in rows]
    mem = [float(r["avg_mem"]) for r in rows]
    if len(cpu) < 100:
        raise ValueError("Source trace is too short")

    split = int(len(cpu) * 0.8)
    low_cut, high_cut = terciles(cpu[:split])

    def bucket(value: float) -> str:
        if value <= low_cut:
            return "low"
        if value <= high_cut:
            return "medium"
        return "high"

    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {"low": 0, "medium": 0, "high": 0}
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cpu_lag3", "cpu_lag2", "cpu_lag1", "mem_lag1", "load_class"])
        for t in range(3, len(cpu)):
            label = bucket(cpu[t])
            counts[label] += 1
            writer.writerow([cpu[t - 3], cpu[t - 2], cpu[t - 1], mem[t - 1], label])

    stats = {
        "source": SOURCE_URL,
        "rows": len(cpu),
        "training_rows": len(cpu) - 3,
        "bucket_thresholds": {"low_max": round(low_cut, 6), "medium_max": round(high_cut, 6)},
        "label_counts": counts,
    }
    print(f"wrote {output} ({stats['training_rows']} rows)")
    print(f"thresholds: {stats['bucket_thresholds']}  counts: {counts}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the workload dataset")
    parser.add_argument("--raw", default="data/raw_instance_usage.csv")
    parser.add_argument("--output", default="data/datacenter_workload_300s.csv")
    args = parser.parse_args()
    raw_path, output_path = Path(args.raw), Path(args.output)
    ensure_raw(raw_path)
    build(raw_path, output_path)
