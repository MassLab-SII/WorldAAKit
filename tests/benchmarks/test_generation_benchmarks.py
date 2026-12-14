from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from model_fixtures import model_call
from role_fixtures import FakeRole, RoleContext
from worldaakit.benchmarks.phyground import PhyGround
from worldaakit.benchmarks.physics_iq import PhysicsIQVerified
from worldaakit.benchmarks.worldmodelbench import (
    WorldModelBenchI2V,
    WorldModelBenchT2V,
)
from worldaakit.contracts import Artifact, ArtifactBundle, Request
from worldaakit.io import read_json, write_json
from worldaakit._engine.invocation import invoke_model
from worldaakit.models.wan2p2 import Wan2p2TI2V5B
from worldaakit.models.wan2p2 import Wan2p2TI2V5BOfficial
from worldaakit._engine.planner import bind
from worldaakit.registry import Registry


def prediction(case_id: str, name: str, type_id: str, path: Path) -> ArtifactBundle:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fixture")
    return ArtifactBundle(
        case_id=case_id,
        outputs={name: Artifact.file(type_id, path)},
    )


class FakeContext:
    def __init__(self, root: Path, callback):
        self.run_dir = root
        self.model_spec = SimpleNamespace(id="fixture-model")
        self.callback = callback
        self.commands = []
        self.progress = []

    def report_progress(self, completed, total=None, **kwargs):
        self.progress.append((completed, total, kwargs))

    def command(self, arguments, **kwargs):
        self.commands.append((arguments, kwargs))
        return self.callback(arguments, kwargs)

    def call(self, target, payload, **kwargs):
        self.commands.append((target, kwargs))
        return self.callback(payload, kwargs)


class GenerationBenchmarkIntegrationTest(unittest.TestCase):
    def test_physics_iq_verified_cases_use_switch_frames_and_bpp(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "physics-IQ-benchmark-verified"
            frames = data / "switch-frames"
            frames.mkdir(parents=True)
            frame = frames / "0001_switch-frames_anyFPS_perspective-left_demo.jpg"
            frame.write_bytes(b"image")
            benchmark = PhysicsIQVerified(
                {
                    "data": str(data),
                    "limit": 1,
                }
            )
            cases = tuple(benchmark.cases(None))
            self.assertEqual(len(cases), 1)
            self.assertIn("Static locked-off single-shot", cases[0].inputs["prompt"].data)
            self.assertEqual(cases[0].inputs["image"].uri, str(frame.resolve()))
            self.assertEqual(cases[0].parameters["prompt_setting"], "bpp")

    def test_huggingface_models_default_to_shared_environment(self):
        wan = Wan2p2TI2V5B({"checkpoint": "/models/wan2.2-diffusers"})
        self.assertEqual(
            wan.requirements_for_run()[wan.runtime_id]["env_name"],
            "worldaakit-core",
        )

        official = Wan2p2TI2V5BOfficial(
            {"checkpoint": "/models/wan2.2"}
        )
        self.assertEqual(
            official.requirements_for_run()[official.runtime_id]["env_name"],
            "worldaakit-wan",
        )

    def test_wan_declares_distinct_t2v_and_i2v_endpoints(self):
        endpoints = Wan2p2TI2V5B.spec().endpoints
        self.assertEqual(set(endpoints), {"t2v", "i2v"})
        self.assertEqual(set(endpoints["t2v"].inputs), {"prompt"})
        self.assertEqual(set(endpoints["i2v"].inputs), {"prompt", "image"})
        with self.assertRaisesRegex(ValueError, "missing required ports: image"):
            endpoints["i2v"].validate_request(
                Request(
                    case_id="missing-image",
                    endpoint="i2v",
                    inputs={"prompt": Artifact.value("core.text", "prompt")},
                    outputs=("video",),
                )
            )
        self.assertEqual(
            bind(Wan2p2TI2V5B.spec(), PhyGround.spec()).endpoint,
            "i2v",
        )

    def test_registry_discovers_models_and_benchmarks(self):
        registry = Registry.discover(strict=True)
        self.assertTrue(
            {
                "wan2.2-ti2v-5b",
                "wan2.2-ti2v-5b-official",
            }
            <= set(registry.model_ids())
        )
        self.assertTrue(
            {
                "worldmodelbench-t2v",
                "worldmodelbench-i2v",
                "phyground",
            }
            <= set(registry.benchmark_ids())
        )

    def test_wan_batch_worker_shards_and_preserves_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()

            def generate(job):
                responses = []
                for item in job["requests"]:
                    output = Path(item["output_path"])
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_bytes(b"mp4")
                    responses.append(
                        {
                            "id": item["id"],
                            "case_id": item["case_id"],
                            "output_path": str(output),
                            "duration_seconds": 0.1,
                            "error": None,
                        }
                    )
                write_json(job["responses"], responses)

            context = FakeContext(
                root / "run", lambda args, kwargs: model_call(args, generate)
            )
            model = Wan2p2TI2V5B(
                {"checkpoint": str(checkpoint), "environment": "test", "gpus": 2}
            )
            model.start(context)
            requests = tuple(
                Request(
                    id=f"request-{index}",
                    case_id=f"case-{index}",
                    endpoint="t2v",
                    inputs={"prompt": Artifact.value("core.text", f"p{index}")},
                    outputs=("video",),
                )
                for index in range(3)
            )
            bundles = invoke_model(context, model, requests)
            self.assertEqual(
                [item.case_id for item in bundles], [f"case-{i}" for i in range(3)]
            )
            self.assertEqual(len(context.commands), 2)

    def test_worldmodelbench_t2v_and_i2v_cases_and_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            (data / "images").mkdir(parents=True)
            (data / "images" / "frame.jpg").write_bytes(b"image")
            write_json(
                data / "worldmodelbench.json",
                [
                    {
                        "domain": "physics",
                        "subdomain": "gravity",
                        "text_first_frame": "A ball is visible.",
                        "text_instruction": "The ball falls.",
                        "first_frame": "images/frame.jpg",
                    }
                ],
            )
            options = {"data": str(data), "expected_samples": 1}
            t2v = WorldModelBenchT2V(options)
            i2v = WorldModelBenchI2V(options)
            t2v_cases = tuple(t2v.cases(None))
            i2v_cases = tuple(i2v.cases(None))
            self.assertEqual(tuple(t2v_cases[0].inputs), ("prompt",))
            self.assertEqual(set(i2v_cases[0].inputs), {"prompt", "image"})
            predictions = (
                prediction(t2v_cases[0].id, "video", "core.video", root / "v.mp4"),
            )
            fixture_eval = data / "evaluation.py"
            fixture_eval.write_text(
                'from enum import Enum\n'
                'class EvaluationType(Enum):\n'
                '    INSTRUCTION = "instruction"\n'
                '    PHYSICAL_LAWS = "physical_laws"\n'
                '    COMMON_SENSE = "common_sense"\n'
                'def get_default_prompt_templates():\n'
                '    return {\n'
                '        EvaluationType.INSTRUCTION.value: "Check instruction: \'{instruction}\'. Let\'s analyze step-by-step and conclude with \'Score: [score]\'.".strip(),\n'
                '        EvaluationType.PHYSICAL_LAWS.value: "Check physics: \'{physical_laws}\'. Let\'s think step-by-step and conclude with \\"Yes\\" or \\"No\\".".strip(),\n'
                '        EvaluationType.COMMON_SENSE.value: "Check common sense: \'{common_sense}\'? Let\'s think step-by-step and conclude with \\"Yes\\" or \\"No\\".".strip(),\n'
                '    }\n'
                'def get_default_question_pool():\n'
                '    return {\n'
                '        EvaluationType.INSTRUCTION.value: None,\n'
                '        EvaluationType.PHYSICAL_LAWS.value: ["newton", "mass", "fluid", "penetration", "gravity"],\n'
                '        EvaluationType.COMMON_SENSE.value: ["aesthetics", "temporal"],\n'
                '    }\n',
                encoding="utf-8",
            )
            import hashlib
            from unittest.mock import patch
            from worldaakit.benchmarks._backends.worldmodelbench import judge as wmb_mod

            def judge(inputs, parameters):
                self.assertEqual(Path(inputs["video"].uri).name, "v.mp4")
                self.assertEqual(parameters, {})
                prompt = inputs["prompt"]
                if "Check instruction:" in prompt:
                    return "Score: 3."
                return "No" if any(word in prompt for word in ("newton", "mass", "penetration", "aesthetics")) else "Yes"

            role = FakeRole(judge)
            t2v.judges = {"judge": role}
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                t2v.evaluate(t2v_cases, predictions, RoleContext(root / "run-bad"))
            fixture_sha = hashlib.sha256(fixture_eval.read_bytes()).hexdigest()
            with patch.object(wmb_mod, "EVALUATION_PY_SHA256", fixture_sha):
                result = t2v.evaluate(t2v_cases, predictions, RoleContext(root / "run"))
            self.assertEqual(len(role.calls), 8)
            self.assertTrue(all("step-by-step" not in call[0]["prompt"] for call in role.calls))
            raw = read_json(root / "run/official/worldmodelbench-t2v/raw.json")
            self.assertEqual(raw["accs"]["instruction"], [3])
            self.assertEqual(raw["accs"]["common_sense"], [True, False])
            self.assertEqual(raw["accs"]["physical_laws"], [True, True, False, True, False])
            self.assertEqual(result.metrics["total"], 7.0)
            self.assertEqual(result.metrics["coverage"], 1 / 350)

    def test_phyground_fixture_scores_each_metric_and_law_through_the_judge(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            (data / "prompts").mkdir(parents=True)
            (data / "first_images").mkdir()
            write_json(
                data / "prompts" / "phyground.json",
                [
                    {
                        "id_stem": f"sample{i}",
                        "prompt": "A ball falls.",
                        "physical_laws": ["gravity"],
                    }
                    for i in range(3)
                ],
            )
            for i in range(3):
                (data / "first_images" / f"sample{i}.png").write_bytes(b"image")
            benchmark = PhyGround({"data": str(data), "expected_samples": 3})
            self.assertEqual(benchmark.scorers["judge"][0][0].id, "phyjudge-9b")
            prompt_config = Path(benchmark.runtime_for_run().assets[0])
            self.assertTrue(prompt_config.is_file(), prompt_config)  # the bundled official prompts
            cases = tuple(benchmark.cases(None))
            predictions = tuple(
                prediction(case.id, "video", "core.video", root / f"{case.id}.mp4")
                for case in cases
            )
            import json
            import re

            def judge(inputs, parameters):
                self.assertEqual(parameters["max_tokens"], 1024)
                self.assertIn("Sub-questions to consider in your mind", inputs["prompt"])
                self.assertEqual(inputs["system"][:20], "You are a strict vid"[:20])
                key = re.search(r"exactly one key: ([A-Za-z_]+)\.", inputs["prompt"])[1]
                # The first SA answer of sample0 is unparseable; the retry carries a seed.
                if key == "SA" and Path(inputs["video"].uri).stem == "sample0" and "seed" not in parameters:
                    return "no json here"
                return json.dumps({key: 3 if key == "gravity" else 4})

            role = FakeRole(judge)
            benchmark.judges = {"judge": role}
            result = benchmark.evaluate(cases, predictions, RoleContext(root / "run"))
            self.assertEqual(len(role.calls), 3 * 4 + 1)
            self.assertEqual(role.calls[-1][1], {"max_tokens": 1024, "seed": 1})
            raw = read_json(root / "run/official/phyground/scores/raw.json")
            self.assertEqual([row["video"] for row in raw["results"]], [case.id for case in cases])
            self.assertEqual(raw["results"][0]["SA"], 4)
            self.assertEqual(raw["results"][0]["physical"]["laws"]["gravity"], {"score": 3, "status": "scored"})
            self.assertEqual(raw["expected_laws"], {case.id: ["gravity"] for case in cases})
            self.assertEqual(raw["inference_config"]["prompt_revision"], "222c77403e30f7fa1b663834379cac1d5122fc42")
            self.assertNotIn("reference_judge", result.metadata)  # the run records the judge role's identity
            self.assertEqual(result.metrics["general"], 4.0)
            self.assertEqual(result.metrics["physics"], 3)
            self.assertAlmostEqual(result.metrics["overall"], 3.5)
            self.assertEqual(result.metrics["coverage"], 3 / 250)
            self.assertEqual(result.metadata["aggregation"]["physics_coverage"], 1.0)


if __name__ == "__main__":
    unittest.main()
