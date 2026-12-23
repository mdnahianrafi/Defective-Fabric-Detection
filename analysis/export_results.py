"""Export paper results from archived CSVs without inference or training."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def rows(source):
    with (ROOT / "evidence" / source).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            for key, value in row.items():
                if value == "":
                    row[key] = None
                elif key not in {"model", "arm", "point", "source", "group", "detector", "run", "panel"}:
                    row[key] = int(value) if value.isdigit() else float(value)
            yield row


def export(name, data, expected):
    if len(data) != expected:
        raise ValueError(f"{name}: expected {expected} rows, got {len(data)}")
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fixed = [r for r in rows("study3/metrics.csv") if r["point"] == "0.25"]
    for r in fixed:
        if r["TP"] + r["FN"] != 10 or r["TN"] + r["FP"] != 18:
            raise ValueError("Unexpected Pathirana totals")
    export("model_comparison.json", [r for r in fixed if r["seed"] == 20261213], 6)
    export("additional_yolo_runs.json", [r for r in fixed if r["seed"] != 20261213], 4)
    export("auroc_sensitivity.json", list(rows("study3/sensitivity.csv")), 6)
    export("external_evaluation.json", list(rows("external/summary.csv")), 21)
    export("alarm_counts.json", list(rows("external/alarm_counts.csv")), 80)
