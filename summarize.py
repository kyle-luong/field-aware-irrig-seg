"""Roll all results/*.json into a single CSV (one row per run x test_state)."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    rows = []
    for p in sorted((ROOT / "results").glob("*.json")):
        d = json.loads(p.read_text())
        a = d["args"]
        for state, m in d["test_per_state"].items():
            rows.append({
                "run_id":     d["run_id"],
                "split":      f'{d["split"]["train_state"]}->{state}',
                "model":      a["model"],
                "input":      a["input"],
                "loss":       a["loss"],
                "test_state": state,
                "iou_macro":  m.get("test_iou_macro"),
                "f1_macro":   m.get("test_f1_macro"),
                "iou_c0":     m.get("test_iou_c0"),
                "iou_c1":     m.get("test_iou_c1"),
                "iou_c2":     m.get("test_iou_c2"),
                "iou_c3":     m.get("test_iou_c3"),
                "best_val":   d.get("best_val"),
            })
    if not rows:
        print("no results yet"); return
    out = ROOT / "results_summary.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
