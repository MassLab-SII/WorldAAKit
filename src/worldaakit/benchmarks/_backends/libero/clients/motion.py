"""Measured evidence about a native, non-learned motion: pose progress and gripper settling.

Mechanisms follow RoboProbe's grasp-point/path/gripper sequencing and
RoboDawn's measured post-motion feedback. Native physics is never modified.
"""

from collections import deque
import copy
import math

import numpy as np


class PoseProgressMonitor:
    """Detect sustained lack of measured progress, without naming its cause."""

    def __init__(self, position_error, rotation_error, *, hz):
        if not np.isfinite(hz) or hz <= 0:
            raise ValueError("invalid native control rate")
        self.minimum = int(math.ceil(hz))
        self.patience = int(math.ceil(0.75 * hz))
        self.best_position = float(position_error)
        self.best_rotation = float(rotation_error)
        self.steps = 0
        self.last_progress = 0
        self.samples = []

    def update(self, position_error, rotation_error):
        values = np.array([position_error, rotation_error], dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("invalid measured pose error")
        self.steps += 1
        # Accumulate small improvements until they exceed the noise margins.
        improved = (self.best_position - position_error >= 0.001
                    or self.best_rotation - rotation_error >= np.deg2rad(0.5))
        if improved:
            self.best_position = min(self.best_position, float(position_error))
            self.best_rotation = min(self.best_rotation, float(rotation_error))
            self.last_progress = self.steps
        self.samples.append([self.steps, float(position_error), float(rotation_error)])
        return self.steps >= self.minimum and self.steps - self.last_progress >= self.patience

    def report(self):
        return {"minimum_steps": self.minimum, "patience_steps": self.patience,
                "last_progress_step": self.last_progress,
                "position_progress_margin_m": 0.001,
                "rotation_progress_margin_rad": float(np.deg2rad(0.5)),
                "error_samples": self.samples, "cause": "not_inferred"}


class GripperMonitor:
    """Finite observed settling, with no claim about whether an object is held."""

    def __init__(
        self,
        measured,
        targets,
        *,
        hz,
        min_seconds=0.5,
        stable_seconds=0.2,
        max_seconds=2.5,
    ):
        if not np.isfinite(hz) or hz <= 0:
            raise ValueError("invalid native control rate")
        self.hz = float(hz)
        self.minimum = int(math.ceil(min_seconds * hz))
        self.window = max(2, int(math.ceil(stable_seconds * hz)))
        self.maximum = max(self.minimum, int(math.ceil(max_seconds * hz)))
        self.targets = copy.deepcopy(targets)
        self.samples = {
            a: deque([float(measured[a])], maxlen=self.window) for a in targets
        }
        self.initial = dict(measured)
        self.steps = 0
        self.status = {a: "pending" for a in targets}

    def update(self, measured):
        self.steps += 1
        for arm, values in self.samples.items():
            value = float(measured[arm])
            if not np.isfinite(value):
                raise ValueError("invalid measured gripper opening")
            values.append(value)
            stable = len(values) == self.window and max(values) - min(values) <= 0.002
            # Stability is an observation, not proof the requested opening was
            # reached. Mechanical limits/contact can leave a stable residual.
            if self.steps >= self.minimum and stable:
                self.status[arm] = "settled"
            elif self.steps >= self.maximum:
                self.status[arm] = "timeout"
        return all(v != "pending" for v in self.status.values())

    def report(self):
        return {
            a: {
                "status": self.status[a],
                "measured_opening": values[-1],
                "target": self.targets[a],
                "target_error": abs(values[-1] - self.targets[a]),
                "moved": abs(values[-1] - self.initial[a]) > 0.002,
                "elapsed_seconds": self.steps / self.hz,
                "grasp_verified": False,
            }
            for a, values in self.samples.items()
        }
