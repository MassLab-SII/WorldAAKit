"""Shared task aggregation for RoboTwin evaluation."""
from .tasks import ROBOTWIN_TASKS

OFFICIAL_EPISODES = 100 * len(ROBOTWIN_TASKS)   # 100 sealed episodes per task


def aggregate_robotwin(rows):
    """Equal-weight task success rate, with coverage of the official tasks and episodes."""
    if not rows or len({r["episode_id"] for r in rows}) != len(rows):
        raise ValueError("RoboTwin episodes must be nonempty and unique")
    tasks = {}
    for task in dict.fromkeys(r["task"] for r in rows):
        selected = [r for r in rows if r["task"] == task]
        tasks[task] = {"episodes": len(selected), "successes": sum(r["success"] for r in selected),
                       "success_rate": sum(r["success"] for r in selected) / len(selected)}
    return {"success_rate": sum(t["success_rate"] for t in tasks.values()) / len(tasks),
            "episode_success_rate": sum(r["success"] for r in rows) / len(rows),
            "episodes": float(len(rows)), "task_coverage": len(tasks) / len(ROBOTWIN_TASKS),
            "coverage": len(rows) / OFFICIAL_EPISODES}, tasks

