"""Find which episodes of a LeRobot dataset belong to one task.

lerobot/libero mixes 40 tasks from four LIBERO suites. ACT has no language input,
so we train it on one task at a time by passing --dataset.episodes=[...].

Usage:
  python scripts/select_episodes.py --repo-id lerobot/libero --task "pick up the alphabet soup and place it in the basket"
  python scripts/select_episodes.py --repo-id local/x --root /path/to/dataset --list
Prints a JSON list of episode indices (or the task table with --list).
"""
import argparse, json, re, sys
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-id", required=True)
    p.add_argument("--root", default=None)
    p.add_argument("--revision", default=None)
    p.add_argument("--task", default=None, help="exact task sentence (case and spacing ignored)")
    p.add_argument("--list", action="store_true", help="print every task with its episode count")
    a = p.parse_args()
    meta = LeRobotDatasetMetadata(a.repo_id, root=a.root, revision=a.revision)
    by_task = {}
    for row in meta.episodes:
        for t in row["tasks"]:
            by_task.setdefault(norm(t), []).append(int(row["episode_index"]))
    if a.list:
        for t, eps in sorted(by_task.items()):
            print(f"{len(eps):4d}  {t}")
        return
    if not a.task:
        sys.exit("pass --task or --list")
    eps = by_task.get(norm(a.task))
    if not eps:
        close = [t for t in by_task if norm(a.task)[:25] in t]
        sys.exit(f"no episodes for task {a.task!r}. Similar: {close[:5]}")
    print(json.dumps(sorted(eps)))
    print(f"# {len(eps)} episodes, {sum(meta.episodes[i]['length'] for i in eps)} frames", file=sys.stderr)

if __name__ == "__main__":
    main()
