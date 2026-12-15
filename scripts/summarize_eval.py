"""Collect lerobot-eval outputs into one results table (markdown + CSV).

Each eval run writes eval_info.json. This prints, per run and task:
successes / episodes, success rate and LeRobot's 95% Wilson interval.

Usage: python scripts/summarize_eval.py RUN_DIR [RUN_DIR ...] [--csv results.csv]
A RUN_DIR's name is used as the row label, e.g. eval/act_task0_20k.
"""
import argparse, csv, json, math, pathlib

def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n (same formula LeRobot reports)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0.0, c - h), 100 * min(1.0, c + h))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    rows = []
    for r in a.runs:
        info = json.loads((pathlib.Path(r) / "eval_info.json").read_text())
        for t in info.get("per_task", []):
            k, n = t["metrics"]["successes"].count(True), len(t["metrics"]["successes"])
            lo, hi = wilson(k, n)
            rows.append(dict(run=pathlib.Path(r).name, suite=t["task_group"], task_id=t["task_id"],
                             successes=k, episodes=n, success_pct=round(100 * k / n, 1) if n else 0.0,
                             ci95_low=round(lo, 1), ci95_high=round(hi, 1)))
    print("| run | suite | task | success | rate | 95% CI |")
    print("|---|---|---|---|---|---|")
    for x in rows:
        print(f"| {x['run']} | {x['suite']} | {x['task_id']} | {x['successes']}/{x['episodes']} | "
              f"{x['success_pct']}% | {x['ci95_low']}-{x['ci95_high']}% |")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    main()
