"""Progress lines printed by the RoboTwin harness (a hook for ``audited_entry``)."""
import re

from worldaakit.harness.activity import output_progress


def parse(text, state):
    decision = re.fullmatch(r"feedback decision completed: ([1-9]\d*)", text)
    if decision:
        # A completed decision with measured feedback is progress even when planning
        # rejects the move and the native action count stays put.
        current = int(decision[1])
        if current <= state.get("feedback_decision", 0):
            return None
        state["feedback_decision"] = current
        state["unit"] = "control events"
        return state["unit"]
    match = re.fullmatch(r"step:\s*(?P<step>\d+)\s*/\s*(?P<total>\d+)", text)
    if not match:
        return None
    current = (int(match["step"]), int(match["total"]))
    if not 0 < current[0] <= current[1] or state.get("single") == current:
        return None
    state["single"] = current
    return state.get("unit", "action events")


def progress():
    return output_progress(parse)
