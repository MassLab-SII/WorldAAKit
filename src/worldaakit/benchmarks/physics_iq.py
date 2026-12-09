"""Physics-IQ: image-to-video continuations of real physical events, scored against the
recorded continuation by the official evaluator (bundled in ``_backends/physics_iq``)."""
from __future__ import annotations

import csv
from dataclasses import replace
import os
from pathlib import Path
import re

from worldaakit.adapter import BenchmarkAdapter
from worldaakit.contracts import ArtifactBundle, Case, EvaluationResult
from worldaakit.io import read_json, write_json
from worldaakit.options import Option
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO
from worldaakit.runtime import OFFLINE, Runtime, worker_check

from ._shared.official import file_artifact, stage_prediction
from ._backends.physics_iq import HERE
from ._backends.physics_iq.prompts import load_prompts
from ._backends.physics_iq._evaluator import UPSTREAM_REVISION

# The official scorer runs in the Physics-IQ environment (context.call); it imports cv2 and
# pandas, so it is named here rather than imported into the core process.
EVALUATOR = f"{__package__}._backends.physics_iq._evaluator.run_physics_iq:evaluate"


class PhysicsIQVerified(BenchmarkAdapter):
    """Physics-IQ Verified benchmark using the official evaluator."""

    id = "physics-iq-verified"
    name = "Physics-IQ Verified"
    protocol = IMAGE_TEXT_TO_VIDEO
    massworld_entry = "Physics-IQ（I2V）"
    tags = ("T2", "video-generation", "physics", "physical-reasoning")
    metadata = {
        # The public descriptions CSV contains two recordings per scenario:
        # 198 take-1 rows and 198 take-2 rows.  The official evaluator expects
        # 198 take-1 predictions, using take 2 as the ground-truth reference.
        "official_samples": 198,
        "description_rows": 396,
        "perspectives_per_scenario": 3,
        "prompt_settings": ("bpp", "op", "frozen_expanded"),
        "leaderboard": "verified",
        "verified_score_key": "final_score_view",
        "official_evaluator": f"physics-IQ run_physics_iq.evaluate@{UPSTREAM_REVISION}",
        "upstream_revision": UPSTREAM_REVISION,
    }
    options = {
        'data': Option(path=True, default='$WORLDAAKIT_DATA/physics-iq/physics-IQ-benchmark-verified'),
        'allow_partial': Option(),
        'expected_samples': Option(),
        'n_process': Option(),
        'prompt_setting': Option(),
        'prompt_file': Option(path=True),
        'prompt_sha256': Option(type=str),
        'use_asset_negative_prompt': Option(type=bool, default=True),
        'seed_start': Option(type=int),
        'run_name': Option(),
        'take': Option(),
    }
    runtime = Runtime(
        environment="worldaakit-physics-iq",
        checks=("import os, shutil, sys\nfrom pathlib import Path\n"
                "search_path = os.pathsep.join((str(Path(sys.executable).parent), os.environ.get('PATH', '')))\n"
                "missing = [name for name in ('ffmpeg', 'ffprobe') if shutil.which(name, path=search_path) is None]\n"
                "assert not missing, 'Physics-IQ runtime is missing binaries: ' + ', '.join(missing)",),
    )

    def runtime_for_run(self):
        prompt_assets = (str(self.path("prompt_file")),) if str(self.options.get("prompt_setting", "bpp")).lower() == "frozen_expanded" else ()
        return replace(self.runtime,
                       checks=(worker_check(EVALUATOR), *self.runtime.checks),
                       assets=(str(self._root() / "switch-frames"), str(self._root() / "split-videos" / "testing" / "30FPS"),
                               str(self._descriptions()), *prompt_assets))
    benchmark_folder = "physics-IQ-benchmark-verified"

    def _root(self) -> Path:
        return self.path("data")

    @staticmethod
    def _description_resource(name: str) -> Path:
        return HERE / name

    def _descriptions(self) -> Path:
        setting = str(self.options.get("prompt_setting", "bpp")).lower()
        if setting not in {"bpp", "op", "frozen_expanded"}:
            raise ValueError("Physics-IQ prompt_setting must be 'bpp', 'op' or 'frozen_expanded'")
        if setting == "op":
            return self._description_resource("descriptions_original.csv")
        return self._description_resource("descriptions_base.csv")

    def _rows(self) -> list[dict[str, str]]:
        path = self._descriptions()
        if not path.is_file():
            raise FileNotFoundError(f"Physics-IQ descriptions not found: {path}")
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        expected = int(self.options.get("expected_samples", self.metadata["description_rows"]))
        if len(rows) != expected:
            raise ValueError(f"expected {expected} Physics-IQ rows, found {len(rows)}")
        required = {"scenario", "description", "generated_video_name"}
        for index, row in enumerate(rows, start=1):
            missing = required - set(row)
            if missing:
                raise ValueError(f"description row {index} lacks {sorted(missing)}")
        return rows

    def _switch_frame(self, scenario: str) -> Path:
        identifier = scenario.split("_", 1)[0]
        matches = sorted(self._root().glob(f"switch-frames/{identifier}_switch-frames_anyFPS_*.jpg"))
        if len(matches) != 1:
            raise ValueError(
                f"expected one Physics-IQ switch frame for {scenario!r}, found {len(matches)}"
            )
        return matches[0].resolve()

    def cases(self, context):
        del context
        limit = self.options.get("limit")
        take = str(self.options.get("take", "1")).lower()
        if take != "1":
            raise ValueError(
                "Physics-IQ evaluation supports take='1' only; take 2 is the ground-truth reference"
            )
        rows = [row for row in self._rows() if "_take-1_" in str(row["scenario"])]
        prompts, digest = {}, None
        if str(self.options.get("prompt_setting", "bpp")).lower() == "frozen_expanded":
            if not self.options.get("prompt_file"):
                raise ValueError("frozen_expanded requires prompt_file and prompt_sha256")
            prompts, digest = load_prompts(self.path("prompt_file"), self.options.get("prompt_sha256"),
                                           [row["scenario"] for row in rows])
        elif self.options.get("prompt_file") or self.options.get("prompt_sha256"):
            raise ValueError("prompt_file and prompt_sha256 require prompt_setting='frozen_expanded'")
        if limit is not None:
            rows = rows[: int(limit)]
        for index, row in enumerate(rows):
            scenario = str(row["scenario"])
            prompt = prompts.get(scenario.removesuffix(".mp4").replace("_take-1_", "_"))
            negative = ({"negative_prompt": prompt.get("negative_prompt", "")}
                        if prompt is not None and self.options.get("use_asset_negative_prompt", True) else {})
            yield self.case(
                scenario.removesuffix(".mp4"),
                inputs={
                    "prompt": prompt["prompt"] if prompt is not None else row["description"],
                    "image": self._switch_frame(scenario),
                },
                parameters={
                    "frames": 81,
                    "fps": 16,
                    "seconds": 5,
                    "prompt_setting": str(self.options.get("prompt_setting", "bpp")),
                    **negative,
                    **({"seed": self.options["seed_start"] + index} if self.options.get("seed_start") is not None else {}),
                },
                metadata={"scenario": scenario, "record": row,
                          **({"prompt_asset_sha256": digest} if digest else {})},
            )

    def _metric_path(self, results: Path, run_name: str) -> Path:
        return results / self.benchmark_folder / "results" / f"{run_name}_metrics.json"

    def evaluate(
        self,
        cases: tuple[Case, ...],
        predictions: tuple[ArtifactBundle, ...],
        context,
    ) -> EvaluationResult:
        if len(cases) != len(predictions):
            raise ValueError("Physics-IQ requires one prediction for every case")
        run_name = str(self.options.get("run_name", "physics-iq-run"))
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_name):
            raise ValueError("run_name may contain only letters, digits, '.', '_' and '-'")
        official = context.run_dir / "official" / self.id
        if len(cases) != int(self.metadata["official_samples"]):
            if not bool(self.options.get("allow_partial", False)):
                raise ValueError(
                    "Physics-IQ official evaluator requires exactly "
                    f"{self.metadata['official_samples']} videos; got {len(cases)}"
                )
            summary = {
                "coverage": len(cases) / int(self.metadata["official_samples"]),
                "official_evaluator_skipped": 1.0,
            }
            summary_path = official / "summary.json"
            write_json(summary_path, summary)
            return EvaluationResult(
                metrics=summary,
                artifacts={"summary": file_artifact("core.json", summary_path)},
                metadata={"partial": True, "official_samples": self.metadata["official_samples"]},
            )
        generated = official / run_name
        for case, prediction in zip(cases, predictions, strict=True):
            record = case.metadata["record"]
            stage_prediction(prediction, "video", generated / record["generated_video_name"])

        results = official / "evaluator"
        n_process = int(self.options.get("n_process", 4))
        evaluator_environment = dict(OFFLINE)
        # The official evaluator invokes ffprobe/ffmpeg as subprocesses.  A
        # venv/conda runtime may select the correct Python executable without
        # exporting its bin directory to PATH, which makes those tools appear
        # missing even when they are installed in the evaluator environment.
        evaluator_path = Path(os.path.expandvars(str(self.options.get("environment", "")))).expanduser()
        if evaluator_path.is_dir():
            evaluator_bin = evaluator_path / "bin"
            if evaluator_bin.is_dir():
                evaluator_environment["PATH"] = os.pathsep.join(
                    (str(evaluator_bin), os.environ.get("PATH", ""))
                )
        context.call(
            EVALUATOR,
            {
                "generated": str(generated),
                "results": str(results),
                "descriptions": str(self._descriptions()),
                "data": str(self._root()),
                "benchmark_folder": self.benchmark_folder,
                "n_process": n_process,
            },
            runtime=self.runtime_id,
            name=f"{self.id}-official-evaluator",
            cwd=official,
            environment=evaluator_environment,
            timeout_seconds=self.options.get("timeout_seconds"),
        )
        metrics_path = self._metric_path(results, run_name)
        metrics = read_json(metrics_path)
        verified = float(metrics["final_score_view"]) * 100
        # The official Original leaderboard explicitly uses the rounded
        # Original score written as final_score_origround.  final_score_orig
        # is the unrounded internal variant and is not the README's reported
        # leaderboard field.
        # calculate_iq_score already returns percentage points (e.g. 43.84).
        original = float(metrics["final_score_origround"])
        if self.metadata["leaderboard"] == "original":
            summary = {
                "physics_iq_original": original,
                "physics_iq_verified_on_original": verified,
                "coverage": len(cases) / int(self.metadata["official_samples"]),
            }
        else:
            summary = {
                "physics_iq_verified": verified,
                "physics_iq_original": original,
                "coverage": len(cases) / int(self.metadata["official_samples"]),
            }
        summary.update(
            {
                "score_spatial": float(metrics["score_spatial"]),
                "score_spatiotemporal": float(metrics["score_spatiotemporal"]),
                "score_weighted_spatial": float(metrics["score_weighted_spatial"]),
                "score_mse": float(metrics["score_mse"]),
                "score_spatial_view": float(metrics["score_spatial_view"]),
                "score_spatiotemporal_view": float(metrics["score_spatiotemporal_view"]),
                "score_weighted_spatial_view": float(metrics["score_weighted_spatial_view"]),
                "score_mse_view": float(metrics["score_mse_view"]),
            }
        )
        summary_path = official / "summary.json"
        write_json(summary_path, summary)
        return EvaluationResult(
            metrics=summary,
            artifacts={
                "raw": file_artifact("core.json", metrics_path),
                "summary": file_artifact("core.json", summary_path),
            },
            metadata={
                "prompt_setting": str(self.options.get("prompt_setting", "bpp")),
                "prompt_asset_sha256": cases[0].metadata.get("prompt_asset_sha256"),
                "verified_score_key": "final_score_view",
                "official_samples": self.metadata["official_samples"],
                "protocol_complete": len(cases) == int(self.metadata["official_samples"]),
                "video_preprocessing": "first5seconds",
                "video_preprocessing_fps": "preserve",
            },
        )


class PhysicsIQOriginal(PhysicsIQVerified):
    """Original Physics-IQ leaderboard workflow using the official evaluator."""

    id = "physics-iq-original"
    name = "Physics-IQ Original"
    benchmark_folder = "physics-IQ-benchmark"
    options = {'data': Option(path=True, default='$WORLDAAKIT_DATA/physics-iq/physics-IQ-benchmark')}
    metadata = {
        **PhysicsIQVerified.metadata,
        "leaderboard": "original",
        "prompt_settings": ("op",),
    }

    def __init__(self, options=None):
        super().__init__(options)
        if str(self.options.get("prompt_setting", "op")).lower() != "op":
            raise ValueError("Original Physics-IQ uses prompt_setting='op'")
        self.options["prompt_setting"] = "op"

    def _descriptions(self):
        return self._description_resource("descriptions_original.csv")


__all__ = ['PhysicsIQOriginal', 'PhysicsIQVerified']
