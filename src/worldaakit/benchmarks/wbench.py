"""WBench's text-controlled I2V baseline, with one model call per interaction.

The benchmark builds official turn prompts, feeds back each segment's last
frame, and retains per-turn clips for scoring the exact turn boundaries.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import runpy

from ._shared.scoring import ScoredBenchmark
from ._shared.chat_judges import OpenAIChat
from ._shared.qwen3_judges import Qwen3VLNative
from ._backends.wbench.visual_judge import PAVRM
from worldaakit.contracts import ArtifactBundle, Case, EvaluationResult
from worldaakit.io import link_or_copy, read_json, write_json
from worldaakit.options import Option
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO
from worldaakit.runtime import OFFLINE, Runtime, gpu_ids

from ._shared.official import file_artifact, local_artifact, stage_prediction
from ._backends.wbench import judge, media

NAVIGATION_ACTIONS = frozenset(
    {
        "W",
        "A",
        "S",
        "D",
        "left",
        "right",
        "up",
        "down",
        "forward",
        "backward",
        "cam_left",
        "cam_right",
        "cam_up",
        "cam_down",
    }
)


SOURCE = {"id": "wbench-source", "url": "https://github.com/meituan-longcat/WBench.git",
          "revision": "8c8ab6743e97b851edfdcdebf43f8918bf302127"}

class WBench(ScoredBenchmark):
    id = "wbench"
    name = "WBench"
    protocol = IMAGE_TEXT_TO_VIDEO
    rollout_outputs = {"video": "core.video", "clips": "core.video[]"}
    targets = {"annotations": "core.json"}
    massworld_entry = "WBench"
    tags = ("T3", "video-generation", "interactive", "long-horizon", "camera-control")
    metadata = {
        "dataset": "meituan-longcat/WBench",
        "weights": "meituan-longcat/WBench-weights",
        "visual_plausibility_judge": "qwen3vl-a3b-visual-plausibility",
        "official_samples": {"full": 289, "navi": 158},
        "official_turns": 1058,
        "metric_count": 22,
        "aggregation": "dimension = mean of metric means; overall = mean of 5 dimensions",
        "score_scale": "official report.json is 0-1; metrics are reported in percent",
        "generation": "official text-controlled I2V baseline with last-frame feedback",
    }
    options = {
        "data": Option(path=True, default="$WORLDAAKIT_DATA/wbench"),
        "weights": Option(path=True, default="$WORLDAAKIT_MODELS/meituan-longcat/WBench-weights", scope="evaluate"),
        "split": Option(default="full"),
        "expected_samples": Option(int),
        "model_name": Option(default="worldaakit", scope="evaluate"),
        "metrics": Option(scope="evaluate"),
        "vlm_workers": Option(int, default=8, scope="evaluate"),
        "skip_visual_plausibility": Option(bool, default=False, scope="evaluate"),
        "parallel_vlm": Option(bool, default=False, scope="runtime"),
    }
    runtime = Runtime(
        environment="worldaakit-wbench",
        imports=("torch", "torchvision", "cv2", "numpy", "transformers", "PIL"),
        binaries=("ffmpeg",),
        sources=(SOURCE,),
        isolate=False,
    )
    scorers = {
        "vlm_judge": (
            (OpenAIChat, "chat", ('message',)),
            (Qwen3VLNative, "default", ('message',)),
        ),
        "visual_judge": (
            (PAVRM, "default", ('scores',)),
        ),
    }
    dimensions = {
        "quality": (
            "aesthetic_quality",
            "imaging_quality",
            "temporal_flickering",
            "dynamic_degree",
            "motion_smoothness",
            "hpsv3_quality",
        ),
        "setting": ("scene_adherence", "subject_adherence"),
        "interaction": (
            "navigation_trajectory",
            "event_edit_adherence",
            "subject_action_adherence",
            "perspective_switch_adherence",
        ),
        "consistency": (
            "background_consistency",
            "spatial_consistency",
            "gated_spatial_consistency",
            "perspective_consistency",
            "segment_continuity",
            "geometric_consistency",
            "photometric_consistency",
            "subject_consistency",
        ),
        "physical": ("visual_plausibility", "causal_fidelity"),
    }
    navi_interaction = ("navigation_trajectory",)

    vlm_metrics = frozenset({
        "scene_adherence", "subject_adherence", "causal_fidelity", "event_edit_adherence",
        "subject_action_adherence", "perspective_switch_adherence",
    })

    def __init__(self, options=None):
        super().__init__(options)
        selected = self._selected_metrics()
        self.scorers = {name: role for name, role in type(self).scorers.items() if (
            name == "vlm_judge" and selected.intersection(self.vlm_metrics)
            or name == "visual_judge" and "visual_plausibility" in selected)}
        if self.option("vlm_workers") < 1:
            raise ValueError("WBench vlm_workers must be positive")

    def _selected_metrics(self):
        all_metrics = {name for values in self.dimensions.values() for name in values}
        raw = self.options.get("metrics")
        selected = set()
        if raw:
            for item in str(raw).split(","):
                item = item.strip()
                if item == "all":
                    selected = all_metrics.copy()
                    break
                if item in self.dimensions:
                    selected.update(self.dimensions[item])
                elif item in all_metrics:
                    selected.add(item)
        # Upstream resolve_metrics treats an empty selection as all metrics.
        selected = selected or all_metrics.copy()
        if self.option("skip_visual_plausibility"):
            selected.discard("visual_plausibility")
        return selected

    def _gpu_metrics(self):
        return self._selected_metrics() - self.vlm_metrics - {"visual_plausibility"}

    def _repo(self) -> Path:
        return self.source_path(SOURCE["id"])

    def _data(self) -> Path:
        return self.path("data")

    def runtime_for_run(self):
        assets = ["{data}/cases", "{data}/images"]
        if self._gpu_metrics():
            assets.append("{weights}")
        return replace(self.runtime, assets=tuple(assets))

    def _cases_dir(self) -> Path:
        data = self._data()
        if not (data / "cases").is_dir() or not (data / "images").is_dir():
            raise FileNotFoundError(
                f"WBench data must be downloaded into {data} (expects cases/ and images/)"
            )
        return data / "cases"

    def _split(self) -> str:
        split = str(self.options.get("split", "full"))
        if split not in self.metadata["official_samples"]:
            raise ValueError("WBench split must be 'full' or 'navi'")
        return split

    def _model_name(self) -> str:
        name = str(self.options.get("model_name", "worldaakit"))
        if not name or Path(name).name != name:
            raise ValueError("WBench model_name must be a single path component")
        return name

    @staticmethod
    def _is_navigation(record: dict) -> bool:
        return any(
            turn.get("action") in NAVIGATION_ACTIONS or turn.get("type") == "navigation"
            for turn in record.get("interactions", ())
        )

    def _records(self) -> list[dict]:
        data = self._data()
        records = []
        for path in sorted(self._cases_dir().glob("case_*.json")):
            record = read_json(path)
            identifier = str(record.get("id", "")).strip()
            if not identifier:
                raise ValueError(f"WBench case lacks an id: {path}")
            if f"case_{identifier}.json" != path.name:
                raise ValueError(
                    f"WBench case id {identifier!r} does not match file name {path.name}"
                )
            if not record.get("interactions"):
                raise ValueError(f"WBench case has no interactions: {path}")
            image = data / str(record.get("settings", {}).get("initial_image", ""))
            if not image.is_file():
                raise FileNotFoundError(f"WBench first frame not found: {image}")
            records.append(record)
        expected = int(
            self.options.get("expected_samples", self.metadata["official_samples"]["full"])
        )
        if len(records) != expected:
            raise ValueError(f"expected {expected} WBench cases, found {len(records)}")
        if self._split() == "navi":
            records = [record for record in records if self._is_navigation(record)]
        identifiers = [record["id"] for record in records]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("WBench case ids must be unique")
        limit = self.options.get("limit")
        return records[: int(limit)] if limit is not None else records

    @staticmethod
    def _generation_record(record: dict) -> dict:
        # Official generation prompts and controls only. Masks and evaluation
        # annotations stay in targets and the scorer's private data directory.
        result = {key: record[key] for key in (
            "id", "environment_prompt", "character_prompt", "perspective_prompt", "interactions"
        ) if key in record}
        result["settings"] = {key: value for key, value in record.get("settings", {}).items()
                              if key in {"scene", "perspective", "subject", "style_new", "initial_image"}}
        return result

    def cases(self, context):
        del context
        data = self._data()
        for record in self._records():
            yield self.case(
                str(record["id"]),
                inputs={
                    "image": data / str(record["settings"]["initial_image"]),
                },
                targets={"annotations": record},
                metadata={
                    "generation": self._generation_record(record),
                    "turns": len(record["interactions"]),
                    "navigation": self._is_navigation(record),
                },
            )

    def turns(self, case, context):
        # Prompt construction is pure Python; video I/O runs in the declared Runtime.
        native = runpy.run_path(str(self._repo() / "src/models/base.py"))["BaseVideoModel"]
        record = case.metadata["generation"]
        directory = Path(context.work_dir) / "wbench" / f"case_{case.id}"
        image = case.inputs["image"]
        clips = []
        for index, interaction in enumerate(record["interactions"]):
            prompt = native._build_turn_prompt(None, record, interaction)
            answer = yield {"image": image, "prompt": prompt}
            clip = stage_prediction(answer, "video", directory / f"turn_{index}.mp4")
            clips.append(file_artifact("core.video", clip))
            last_frame = context.call(
                media.extract_last_frame, {"repo": str(self._repo()), "video": str(clip)},
                runtime=self.runtime_id, name=f"wbench-{case.id}-turn-{index}-last-frame",
                timeout_seconds=self.options.get("timeout_seconds"),
            )
            if last_frame is None:
                raise ValueError(f"WBench case {case.id}: cannot read last frame of turn {index}")
            image = file_artifact("core.image", Path(last_frame))
        combined = directory / "combined.mp4"
        concatenated = context.call(
            media.concat_segments,
            {"repo": str(self._repo()), "clips": [clip.uri for clip in clips], "output": str(combined)},
            runtime=self.runtime_id, name=f"wbench-{case.id}-concat",
            timeout_seconds=self.options.get("timeout_seconds"),
        )
        if not concatenated:
            raise ValueError(f"WBench case {case.id}: cannot concatenate turn videos")
        return {"video": file_artifact("core.video", combined), "clips": tuple(clips)}

    def _environment(self) -> dict[str, str]:
        weights = self.path("weights")
        return {**OFFLINE, "WBENCH_WEIGHTS_DIR": str(weights)}

    def _stage(
        self,
        cases: tuple[Case, ...],
        predictions: tuple[ArtifactBundle, ...],
        model_dir: Path,
    ) -> None:
        for case, prediction in zip(cases, predictions, strict=True):
            stage_prediction(
                prediction,
                "video",
                model_dir / "videos" / f"case_{case.id}_combined.mp4",
            )
            clips = prediction.outputs.get("clips")
            if clips is None:
                continue
            if not isinstance(clips, tuple):
                clips = (clips,)
            turns = int(case.metadata["turns"])
            if len(clips) != turns:
                raise ValueError(
                    f"case {case.id} returned {len(clips)} clips for {turns} turns"
                )
            for index, clip in enumerate(clips):
                bundle = ArtifactBundle(case_id=case.id, outputs={"clip": clip})
                link_or_copy(
                    local_artifact(bundle, "clip"),
                    model_dir / "clips" / f"case_{case.id}" / f"turn_{index}.mp4",
                )

    def _phase(self, context, phase: str, work_dir: Path, *, extra=(), environment=None) -> None:
        arguments = [
            str(work_dir.parent / "source" / "main.py"),
            "--model",
            self._model_name(),
            "--phase",
            phase,
            "--work_dir",
            str(work_dir),
            *extra,
        ]
        allocation = self.options.get("gpus")
        if allocation is None:
            allocation = str(self.options.get("gpu", "0"))
        arguments += ["--gpus", ",".join(gpu_ids(allocation))]
        if self.options.get("metrics"):
            arguments += ["--metrics", str(self.options["metrics"])]
        context.command(
            arguments,
            runtime=self.runtime_id,
            name=f"wbench-official-{phase}",
            cwd=work_dir.parent / "source",
            environment={**self._environment(), **(environment or {})},
            python=True,
            timeout_seconds=self.options.get("timeout_seconds"),
        )

    def _visual_plausibility(self, context, official: Path) -> None:
        model_dir = official / "work_dirs" / self._model_name()
        videos = sorted((model_dir / "videos").glob("case_*_combined.mp4"))
        answers = self.judges["visual_judge"].invoke_many([{"video": video} for video in videos])
        for video, answer in zip(videos, answers, strict=True):
            case_id = video.stem.removeprefix("case_").removesuffix("_combined")
            scores = answer.outputs["scores"].data
            write_json(model_dir / "evaluation" / "visual_plausibility" / f"case_{case_id}.json", {
                "case_id": case_id, "video_path": str(video), "score": scores["score"],
                "details": {"raw_score": scores["raw_score"]},
                "params": {"method": "pavrm_qwen3vl_a3b", "scale": "raw/5"},
                "error": None,
            })

    def _summarize(self, report: dict, cases: int) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for section in ("full", "navi"):
            scores = report.get(section) or {}
            if not scores:
                continue
            for name, value in sorted(scores.items()):
                metrics[f"{section}.{name}"] = 100 * float(value["mean"])
            dimensions = {}
            for dimension, names in self.dimensions.items():
                if dimension == "interaction" and section == "navi":
                    names = self.navi_interaction
                if any(name not in scores for name in names):
                    continue
                dimensions[dimension] = (
                    100
                    * sum(float(scores[name]["mean"]) for name in names)
                    / len(names)
                )
            for dimension, value in sorted(dimensions.items()):
                metrics[f"{section}.dimension.{dimension}"] = value
            if len(dimensions) == len(self.dimensions):
                metrics[f"{section}.overall"] = sum(dimensions.values()) / len(
                    dimensions
                )
        if not metrics:
            raise RuntimeError("official WBench report contains no metrics")
        official_total = int(self.metadata["official_samples"][self._split()])
        metrics["coverage"] = cases / official_total
        return metrics

    def evaluate(
        self,
        cases: tuple[Case, ...],
        predictions: tuple[ArtifactBundle, ...],
        context,
    ) -> EvaluationResult:
        official = context.run_dir / "official" / self.id
        work_dir = official / "work_dirs"
        model_dir = work_dir / self._model_name()
        source = self.source_view(SOURCE["id"], official / "source", exclude=("data",))
        data = source / "data"
        # Keep the original metric annotations private and score only selected cases.
        for case in cases:
            write_json(data / "cases" / f"case_{case.id}.json", case.targets["annotations"].data)
        for name in ("images", "masks"):
            if (self._data() / name).exists():
                destination = data / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.unlink(missing_ok=True)
                destination.symlink_to((self._data() / name).resolve(), target_is_directory=True)
        self._stage(cases, predictions, model_dir)
        # The VLM metrics only read the staged videos and case annotations, so the
        # remote judge can run alongside the local GPU phases.
        with ThreadPoolExecutor(max_workers=1) as pool:
            vlm = None
            if bool(self.options.get("parallel_vlm", False)):
                vlm = pool.submit(judge.evaluate, self, context, official, cases)
            if self._gpu_metrics():
                self._phase(context, "precompute", work_dir)
                self._phase(context, "gpu", work_dir)
            skip_vp = "visual_judge" not in self.scorers
            if not skip_vp:
                self._visual_plausibility(context, official)
            if vlm is None:
                judge.evaluate(self, context, official, cases)
            else:
                vlm.result()
        self._phase(context, "report", work_dir)
        report_path = model_dir / "evaluation" / "report.json"
        report = read_json(report_path)
        metrics = self._summarize(report, len(cases))
        summary_path = official / "summary.json"
        write_json(summary_path, metrics)
        return EvaluationResult(
            metrics=metrics,
            artifacts={
                "report": file_artifact("core.json", report_path),
                "summary": file_artifact("core.json", summary_path),
            },
            metadata={
                "split": self._split(),
                "score_scale": self.metadata["score_scale"],
                "aggregation": self.metadata["aggregation"],
                "scored_cases": report.get("n_cases"),
                "navigation_cases": report.get("n_navi"),
                "visual_plausibility": not skip_vp,
                "metric_coverage": {
                    section: {
                        name: value["n"]
                        for name, value in sorted((report.get(section) or {}).items())
                    }
                    for section in ("full", "navi")
                },
                "protocol_complete": not skip_vp
                and not self.options.get("metrics")
                and len(cases)
                == int(self.metadata["official_samples"][self._split()]),
            },
        )


__all__ = ["WBench"]
