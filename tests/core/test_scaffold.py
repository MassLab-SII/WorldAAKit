"""``worldaakit new`` writes adapters that compile, register and plan against their counterparts."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from worldaakit.adapter import BenchmarkAdapter, ModelAdapter
from worldaakit.cli import main
from worldaakit.contracts import Artifact
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner
from worldaakit.scaffold import PROTOCOLS, class_name, module_name, render, scaffold
from worldaakit._engine.planner import Planner

CALLS = list(PROTOCOLS)


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class ScaffoldTest(unittest.TestCase):
    def test_names(self):
        self.assertEqual(module_name("my-video.model"), "my_video_model")
        self.assertEqual(class_name("my-video.model"), "MyVideoModel")
        self.assertIn("CHAT", CALLS)
        self.assertIn("ROBOT_LIBERO_OSC_POSE", CALLS)
        self.assertNotIn("VIDEO_COMPARE", CALLS)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            render("model", "x")
        with self.assertRaisesRegex(ValueError, "unknown protocol"):
            render("model", "x", protocol="VIDEO")
        with self.assertRaisesRegex(ValueError, "adapter id"):
            render("model", "My Model", protocol="TEXT_TO_VIDEO")

    def test_decimal_versions_in_python_names_preserve_the_model_id(self):
        for identifier, module, cls in (
            ("qwen3.8-27b", "qwen3p8_27b", "Qwen3p8_27B"),
            ("qwen3.8-27b-instruct", "qwen3p8_27b_instruct", "Qwen3p8_27B_Instruct"),
            ("seedance2.5", "seedance2p5", "Seedance2p5"),
            ("wan2.2", "wan2p2", "Wan2p2"),
            ("pi05", "pi05", "Pi05"),
        ):
            with self.subTest(identifier=identifier):
                self.assertEqual(module_name(identifier), module)
                self.assertEqual(class_name(identifier), cls)
                source = render("model", identifier, protocol="CHAT")
                self.assertIn(f"class {cls}(ModelAdapter):", source)
                self.assertIn(f'id = "{identifier}"', source)

    def test_every_protocol_pair_compiles_registers_and_plans(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, protocol in enumerate(CALLS):
                with self.subTest(protocol=protocol):
                    judge = protocol != "CHAT"
                    model_path = scaffold("model", f"new-model-{index}", protocol=protocol, output=root)
                    bench_path = scaffold("benchmark", f"new-bench-{index}", protocol=protocol, judge=judge, output=root)
                    for path in (model_path, bench_path):
                        subprocess.run([sys.executable, "-m", "py_compile", str(path)], check=True)
                    model = load(model_path, f"scaffold_model_{index}")
                    bench = load(bench_path, f"scaffold_bench_{index}")
                    model_cls = getattr(model, class_name(f"new-model-{index}"))
                    bench_cls = getattr(bench, class_name(f"new-bench-{index}"))
                    self.assertTrue(issubclass(model_cls, ModelAdapter))
                    self.assertTrue(issubclass(bench_cls, BenchmarkAdapter))
                    registry = Registry()
                    registry.register_model(model_cls, source="generated")
                    registry.register_benchmark(bench_cls, source="generated")
                    decision = Planner().plan(model_cls.spec(), bench_cls.spec())
                    self.assertEqual(decision.binding.endpoint, "default", decision.reasons)
                    self.assertEqual(getattr(bench_cls, "scorers", {}).keys(), {"judge"} if judge else set())
                    instance = bench_cls({"data": directory})
                    self.assertEqual(instance.path("data"), root)
                    if protocol == "CHAT":
                        self.assertEqual(list(bench_cls.spec().outputs), ["message"])
                        self.assertEqual(list(bench_cls.spec().targets), ["answer"])
            with self.assertRaisesRegex(FileExistsError, "exists"):
                scaffold("model", "new-model-0", protocol="TEXT_TO_VIDEO", output=root)

    def test_a_policy_pair_compiles_and_binds_by_port_semantics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            policy = load(scaffold("model", "my-policy", harness=True, output=root), "scaffold_policy")
            harness = load(scaffold("benchmark", "my-sim", harness=True, output=root), "scaffold_harness")
            decision = Planner().plan(policy.MyPolicy.spec(), harness.MySim.spec())
            self.assertEqual(decision.binding.endpoint, "default", decision.reasons)
            self.assertEqual(decision.binding.outputs, {"actions": "actions"})
            self.assertEqual(policy.MyPolicy.spec().endpoints["default"].kind, "call")
            benchmark = harness.MySim({"data": directory})
            self.assertEqual([case.id for case in benchmark.cases(None)], ["task-0"])
            self.assertEqual(benchmark.options["lanes"], [{"gpu": "0", "model": {"gpus": "0"}}])

    def test_judged_benchmarks_own_independent_backends(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "generated_package"
            with patch("worldaakit.scaffold.__file__", str(root / "scaffold.py")):
                entry = scaffold("benchmark", "first-bench", protocol="TEXT_TO_VIDEO", judge=True)
            self.assertEqual(entry, root.resolve() / "benchmarks/first_bench.py")
            other = entry.parent / "custom.py"
            self.assertEqual(main(["new", "benchmark", "second-bench", "--judge", "--output", str(other)]), 0)
            first = entry.parent / "_backends/first_bench/judge.py"
            second = entry.parent / "_backends/second_bench/judge.py"
            self.assertEqual(first.read_text(), second.read_text())
            first.write_text(first.read_text().replace('reply == "YES"', 'reply == "NO"'))
            with patch.dict(sys.modules), patch.object(sys, "path", [directory, *sys.path]):
                a = importlib.import_module("generated_package.benchmarks.first_bench")
                b = importlib.import_module("generated_package.benchmarks.custom")
                self.assertIsNot(a.FirstBench.scorers["judge"][0][0], b.SecondBench.scorers["judge"][0][0])
                case = SimpleNamespace(id="one", targets={"rubric": Artifact.value("core.text", "a ball")})
                session = Mock()
                session.invoke.return_value.outputs = {"text": Artifact.value("core.text", "yes")}
                answer = Artifact.file("core.video", root / "ball.mp4")
                self.assertEqual(a.judge.evaluate(session, case, answer), ("YES", False))
                self.assertEqual(b.judge.evaluate(session, case, answer), ("YES", True))
                self.assertIs(session.invoke.call_args.args[0]["video"], answer)
                image = Artifact.file("core.image", root / "ball.png")
                session.invoke.return_value.outputs["text"] = Artifact.value("core.text", "uncertain")
                with self.assertRaisesRegex(ValueError, "expected YES or NO"):
                    b.judge.evaluate(session, case, image)
                self.assertEqual(session.invoke.call_args.args[0]["images"], [image])

    def test_judge_scaffold_never_overwrites_either_file(self):
        for existing in ("bench.py", "_backends/bench/judge.py"):
            with self.subTest(existing=existing), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / existing
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("keep")
                with self.assertRaises(FileExistsError):
                    scaffold("benchmark", "bench", protocol="TEXT_TO_VIDEO", output=root, judge=True)
                self.assertEqual(path.read_text(), "keep")
                self.assertEqual(list(root.rglob("*.py")), [path])

    def test_judge_requires_call_protocol(self):
        with self.assertRaisesRegex(ValueError, "call benchmark"):
            render("benchmark", "service", protocol="SERVICE_OPENAI_CHAT_COMPLETIONS", judge=True)

    def test_failed_entry_write_removes_only_the_new_judge(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = Path.open

            def fail_entry(path, *args, **kwargs):
                if path == root / "bench.py":
                    raise PermissionError("entry is read-only")
                return original(path, *args, **kwargs)

            with patch.object(Path, "open", fail_entry), self.assertRaises(PermissionError):
                scaffold("benchmark", "bench", protocol="TEXT_TO_VIDEO", output=root, judge=True)
            self.assertEqual(list(root.rglob("*.py")), [])

    def test_interleaved_pair_runs_with_inline_content_media_and_a_private_judge_rubric(self):
        from worldaakit.benchmarks._shared.judge_formats import VISION_CHAT

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            from worldaakit.protocols.chat import user_message
            media = user_message([{"type": "image", "index": 0}, {"type": "text", "text": "Describe it."}])
            (root / "img.png").write_bytes(b"fixture")
            (root / "cases.json").write_text(json.dumps([
                {"id": "a", "messages": media, "images": ["img.png"], "rubric": "Must mention an image."}
            ]))
            path = scaffold("model", "tester", protocol="CHAT", output=root)
            code = path.read_text().replace("protocol = CHAT ", 'protocol = CHAT.flags("image") ')
            stub = 'raise NotImplementedError("TODO: generate the outputs from the inputs and parameters")'
            path.write_text(code.replace(stub, 'assert "rubric" not in request.inputs and len(images) == 1\n'
                                               '        message = {"role": "assistant", "content": "Describe it. An image."}'))
            plugin = load(path, "generated_fixture_model").Tester
            plugin.runtime = None
            benchmark = load(scaffold("benchmark", "dataset", protocol="CHAT", judge=True, output=root),
                             "generated_fixture_benchmark").Dataset

            class Judge(ModelAdapter):
                id = "fixture-judge"
                protocol = VISION_CHAT
                outputs = {"text": "core.text"}

                def predict(self, request):
                    assert set(request.inputs) == {"prompt"}
                    assert "Must mention an image." in request.inputs["prompt"].data
                    assert "Describe it. An image." in request.inputs["prompt"].data
                    return {"text": "YES"}

            registry = Registry()
            registry.register_model(plugin, source="fixture")
            benchmark.scorers = {"judge": ((Judge, "default", ("text",)),)}
            registry.register_benchmark(benchmark, source="fixture")
            result = EvaluationRunner(model="tester", benchmark="dataset", registry=registry,
                                      model_options={"checkpoint": str(root)},
                                      benchmark_options={"data": str(root), "judge": Judge.id},
                                      output_dir=root / "outputs").run()
            self.assertTrue(result["success"], result["stages"])
            self.assertEqual(result["metrics"], {"pass_rate": 1.0})

    def test_generated_benchmark_applies_limit_in_dataset_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"id": key, "prompt": key, "answer": key} for key in ("b", "a", "c")]
            (root / "cases.json").write_text(json.dumps(rows))
            path = scaffold("benchmark", "dataset", protocol="TEXT_TO_VIDEO", output=root)
            dataset = load(path, "generated_limit").Dataset
            for options, expected in (({}, ["b", "a", "c"]), ({"limit": "2"}, ["b", "a"])):
                benchmark = dataset({"data": directory, **options})
                self.assertEqual([case.id for case in benchmark.cases(None)], expected)

    def test_chat_optional_tools_and_trajectory_payloads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for protocol, row in [
                ("CHAT", {"messages": [{"role": "user", "content": "hi"}], "tools": []}),
                ("ACTION_TO_VIDEO", {"image": "first.png", "actions": {"space": "test.xy", "steps": [[1, 2]]}}),
                ("CAMERA_TO_VIDEO", {"image": "first.png", "camera": "poses.npz"}),
            ]:
                with self.subTest(protocol=protocol):
                    (root / "cases.json").write_text(json.dumps([{"id": "a", "answer": "fixture", **row}]))
                    path = scaffold("benchmark", "dataset", protocol=protocol, output=root / (protocol + ".py"))
                    plugin = load(path, "generated_" + protocol).Dataset({"data": directory})
                    case = next(iter(plugin.cases(None)))
                    self.assertEqual(set(case.inputs), set(row))
                    for name, value in row.items():
                        if name in ("image", "camera"):
                            self.assertEqual(case.inputs[name].uri, str(root / value))
                        else:
                            self.assertEqual(case.inputs[name].data, value)

    def test_cli_writes_into_the_package_and_refuses_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "custom.py"
            self.assertEqual(main(["new", "benchmark", "cli-bench", "--protocol", "CHAT", "--output", str(target)]), 0)
            self.assertIn("class CliBench(BenchmarkAdapter)", target.read_text())
            self.assertEqual(main(["new", "model", "cli-model", "--output", str(target)]), 2)  # exists
            self.assertEqual(main(["new", "model", "cli-model", "--output", directory]), 0)
            self.assertIn("protocol = TEXT_TO_VIDEO", (Path(directory) / "cli_model.py").read_text())
            # Use a temporary package directory so concurrent catalog queries cannot see the fixture.
            from worldaakit import models

            package = Path(directory).resolve() / "worldaakit"
            path = package / "models" / "scaffold_test_model.py"
            with patch("worldaakit.scaffold.__file__", str(package / "scaffold.py")), \
                    patch.object(models, "__path__", [*models.__path__, str(path.parent)]):
                try:
                    self.assertEqual(scaffold("model", "scaffold-test-model", protocol="IMAGE_EDIT"), path)
                    registry = Registry.discover(strict=True)
                    self.assertEqual(registry.source("model", "scaffold-test-model"),
                                     "module:worldaakit.models.scaffold_test_model")
                finally:
                    sys.modules.pop("worldaakit.models.scaffold_test_model", None)


if __name__ == "__main__":
    unittest.main()
