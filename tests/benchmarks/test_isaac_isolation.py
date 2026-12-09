from pathlib import Path
import importlib.util
import tempfile
import unittest

BASE = Path(__file__).resolve().parents[2] / "src/worldaakit"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


iso = load("iso", BASE / "benchmarks/_backends/robodojo/isaac.py")
diag = load("diag", BASE / "benchmarks/_backends/robodojo/diagnostics.py")


class Isolation(unittest.TestCase):
    def test_worker_caches_separate_retries_share(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            a, e = iso.isolated_kit(p / "cache", "worker-a", p / "try1")
            b, f = iso.isolated_kit(p / "cache", "worker-a", p / "try2")
            c, g = iso.isolated_kit(p / "cache", "worker-b", p / "try3")
            self.assertEqual(e["CUDA_CACHE_PATH"], f["CUDA_CACHE_PATH"])
            self.assertNotEqual(e["CUDA_CACHE_PATH"], g["CUDA_CACHE_PATH"])
            self.assertNotEqual(
                e["WORLDAAKIT_ISAAC_RECEIPT"], f["WORLDAAKIT_ISAAC_RECEIPT"]
            )
            self.assertIn("--/app/settings/loadUserConfig=false", a)
            self.assertIn("--/app/settings/persistent=false", a)

    def test_refuses_unrepresentable_or_relative_paths(self):
        for root in ("relative", "/tmp/a b"):
            with self.assertRaises(ValueError):
                iso.isolated_kit(root, "test", "/tmp/attempt")

    def test_worker_identifier_cannot_escape(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            _, e = iso.isolated_kit(p / "cache", "../../other", p / "try")
            self.assertTrue(Path(e["CUDA_CACHE_PATH"]).is_relative_to(p / "cache"))

    def test_passive_serialization_preserves_values(self):
        raw = [{"left_arm_joint_state": [1.25, -2.75], "left_ee_joint_state": [1.1]}]
        self.assertEqual(diag.serial(raw), raw)
        out = diag.serial(raw)
        out[0]["left_arm_joint_state"][0] = 9
        self.assertEqual(raw[0]["left_arm_joint_state"][0], 1.25)

    def test_nonfinite_values_preserved_as_evidence(self):
        self.assertEqual(
            diag.serial([float("nan"), float("inf")]),
            [{"nonfinite": "nan"}, {"nonfinite": "inf"}],
        )


if __name__ == "__main__":
    unittest.main()
