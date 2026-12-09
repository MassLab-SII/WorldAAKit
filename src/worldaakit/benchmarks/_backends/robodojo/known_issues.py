"""RoboDojo tasks with a known upstream simulator defect at the pinned revision.

These tasks swap articulated models (toaster, laptop) between layouts, but RoboDojo's scene reload
moves existing articulations instead of respawning them; a later layout can then hang or crash the
simulator at startup (CUDA 700, Vulkan ERROR_DEVICE_LOST, segmentation fault). Not every run hits
it. Listing a task here changes nothing by itself: it prints a notice when the task is selected,
records the notice in the result metadata, and is the default scope of the opt-in
``simulator_failure_classes`` accounting.
"""

UPSTREAM = ("https://github.com/RoboDojo-Benchmark/RoboDojo/issues/10",
            "https://github.com/RoboDojo-Benchmark/RoboDojo/pull/58")
SYMPTOM = ("articulated model swapped between layouts is not respawned on reset; the simulator can "
           "hang or crash at startup of a later layout")

KNOWN_SIMULATOR_DEFECTS = {
    task: {"symptom": SYMPTOM, "upstream": UPSTREAM, "revision": "c3af1ac6ad7302c0c09d17f4b050fd3a5c68c921"}
    for task in ("make_toast", "make_toast_random", "store_laptop_and_headphones_random")
}


def known_defects(task_ids):
    """The known-defect records of the selected tasks, in task order."""
    return {task: KNOWN_SIMULATOR_DEFECTS[task] for task in task_ids if task in KNOWN_SIMULATOR_DEFECTS}


def notice(defects):
    tasks = ", ".join(defects)
    return (f"RoboDojo known upstream simulator issue for {tasks}: a later layout can hang or crash the "
            f"simulator ({UPSTREAM[0]}, {UPSTREAM[1]}). Unresolved slots stay execution errors unless "
            "simulator_failure_classes opts in to scoring them as failures.")
