"""Explicit MassWorld variant: preserve reference plans, bound local joint jumps."""

import numpy as np
from worldaakit.harness.geometry import bounded_joint_path


def bounded_policy(base, *, step_scale=1.0):
    if not 0 < step_scale <= 1:
        raise ValueError("diagnostic step scale must lie in (0,1]")

    class BoundedEEF(base):
        def _arm_steps(self, paths):
            self._bounded_paths = {
                id(path): bounded_joint_path(
                    path,
                    path[0],
                    limit=self._arm_step_limits[arm] * step_scale,
                    max_steps=self._max_steps,
                )
                for arm, path in paths.items()
            }
            return max((len(x) for x in self._bounded_paths.values()), default=0)

        def _resample_path(self, path, steps):
            value = self._bounded_paths[id(path)]
            if len(value) > steps:
                raise ValueError("synchronization would compress bounded path")
            if len(value) < steps:
                value = np.vstack(
                    [value, np.repeat(value[-1:], steps - len(value), axis=0)]
                )
            return value

        def audit_config(self):
            value = super().audit_config()
            value["massworld_execution_variant"] = "bounded_joint_path_v1"
            value["diagnostic_step_scale"] = step_scale
            return value

    return BoundedEEF
