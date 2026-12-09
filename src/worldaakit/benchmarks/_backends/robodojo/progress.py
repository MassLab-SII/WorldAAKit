"""Progress lines printed by the RoboDojo harness, one counter per environment."""
import re

from worldaakit.harness.activity import output_progress


def parse(text, state):
    match = re.fullmatch(r"(?:env(?P<env>\d+) )?step:\s*(?P<step>\d+)\s*/\s*(?P<total>\d+)", text)
    if not match:
        return None
    current = (int(match["step"]), int(match["total"]))
    key = match["env"] or "single"
    if not 0 < current[0] <= current[1] or state.get(key) == current:
        return None
    state[key] = current
    return "action events"


def progress():
    return output_progress(parse)
