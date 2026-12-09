"""RBench (ReVidgen b03df27): 650 official image and prompt inputs in nine groups (five tasks,
four embodiments), and its official scoring.

All profiles share the cases and the export of generated videos into the official layout
(``official/rbench`` in the run directory). ``rbench-i2v`` stops there. The scoring profiles run
the pinned upstream scripts in their own environments: ``rbench-qwen-local`` the Qwen3-VL judge
(five task scores, three embodiment metrics), ``rbench-motion-local`` the motion amplitude and
smoothness of the embodiments, and ``rbench-qwen-combined`` the VLM scores together with an
earlier motion run, through the official penalized aggregation. Upstream scores a group only
with all its videos, so a group missing any video is left unscored. Score tables from earlier
evaluations (``results_sources``) stand for this run only when they were judged on the same
videos, prompts, scripts and judge settings; an interrupted judging run resumes table by table.
"""
from __future__ import annotations

from dataclasses import replace
import re
from pathlib import Path

from worldaakit.adapter import BenchmarkAdapter
from worldaakit.contracts import EvaluationResult
from worldaakit.harness.episodes import digest
from worldaakit.io import read_json, write_json
from worldaakit.options import Option
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO
from worldaakit.runtime import OFFLINE, Runtime

from ._backends.rbench import aggregate as _aggregate, judge as _judge, motion as _motion, scores as _scores
from ._backends.rbench.official import EMBODIMENTS, GROUP_COUNTS, NAME, SOURCE, TASKS, prompts, sha256, video
from ._shared.official import file_artifact, stage_prediction

JUDGE = "Qwen3-VL-235B-A22B-Instruct"
JUDGE_REVISION = "710c13861be6c466e66de3f484069440b8f31389"
EXPORT = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
INPUTS = ("{data}/imgs", "{data}/prompts")


class RBenchI2V(BenchmarkAdapter):
    """The official inputs, and the generated videos exported in the official layout."""

    id = "rbench-i2v"
    name = "RBench I2V generation"
    protocol = IMAGE_TEXT_TO_VIDEO
    massworld_entry = "RBench"
    tags = ("T3", "video-generation", "robotics")
    metadata = {"official_samples": 650, "upstream": SOURCE["url"]}
    options = {
        'data': Option(path=True, default='$WORLDAAKIT_DATA/rbench', description="the RBench release: prompts/ and imgs/"),
        'groups': Option(description="official groups to include; default all nine"),
        'prompt_setting': Option(default="detailed", description="detailed (official default) or original prompts"),
        'export_name': Option(default="GeneratedVideo", scope="evaluate",
                              description="the model folder name of the official layout"),
    }
    runtime = Runtime(assets=INPUTS)
    allowed_groups = tuple(GROUP_COUNTS)

    def groups(self):
        raw = self.options.get("groups", list(self.allowed_groups))
        groups = [item.strip() for item in raw.split(",")] if isinstance(raw, str) else list(raw)
        if not groups or len(set(groups)) != len(groups) or set(groups) - set(self.allowed_groups):
            raise ValueError(f"{self.id}: groups must be distinct groups among {list(self.allowed_groups)}")
        return groups

    def export_name(self):
        name = self.option("export_name")
        if not isinstance(name, str) or not re.fullmatch(EXPORT, name):
            raise ValueError(f"{self.id}: invalid export_name {name!r}")
        return name

    def cases(self, context):
        root = self.path("data")
        setting = self.option("prompt_setting")
        if setting not in ("detailed", "original"):
            raise ValueError(f"{self.id}: prompt_setting must be detailed or original")
        raw_limit = self.option("limit")
        if raw_limit is not None and (isinstance(raw_limit, bool) or not str(raw_limit).isdigit()
                                      or int(raw_limit) < 1):
            raise ValueError(f"{self.id}: limit must be a positive integer")
        limit = int(raw_limit) if raw_limit is not None else None
        seen = set()
        selected = 0
        for group in self.groups():
            source = root / "prompts" / f"{group}_prompts.json"
            rows = read_json(source)
            if not isinstance(rows, list) or len(rows) != GROUP_COUNTS[group]:
                raise ValueError(f"expected {GROUP_COUNTS[group]} official inputs in {source}")
            for row in rows:
                name = row["name"]
                if not isinstance(name, str) or not re.fullmatch(NAME, name) or name in seen:
                    raise ValueError(f"invalid or duplicate RBench video name: {name!r}")
                seen.add(name)
                image = (root / "imgs" / row["image_path"]).resolve()
                if not image.is_relative_to((root / "imgs").resolve()) or not image.is_file():
                    raise ValueError(f"{name}: image missing or outside imgs/: {image}")
                prompt = (row.get("prompt detailed") if setting == "detailed" else None) or row.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(f"{name}: missing prompt")
                yield self.case(name, inputs={"prompt": prompt.strip(), "image": image},
                                metadata={"group": group, "prompt_setting": setting})
                selected += 1
                if limit is not None and selected >= limit:
                    return

    def export(self, cases, predictions, context):
        """Each prediction's video at its official path; the official directory and its manifest."""
        export, official = self.export_name(), Path(context.run_dir) / "official" / "rbench"
        by_case = {prediction.case_id: prediction for prediction in predictions}
        manifest = []
        for case in cases:
            prediction = by_case[case.id]
            path = stage_prediction(prediction, "video", video(official, export, case.metadata["group"], case.id))
            manifest.append({"case_id": case.id, "group": case.metadata["group"], "video": str(path),
                             "prompt": case.inputs["prompt"].data, "image": case.inputs["image"].uri,
                             "prompt_setting": case.metadata["prompt_setting"],
                             "model_provenance": dict(prediction.provenance)})
        write_json(official / "manifest.json", manifest)
        return official, manifest

    def evaluate(self, cases, predictions, context):
        official, manifest = self.export(cases, predictions, context)
        summary = {"generated_videos": len(manifest), "coverage": len(manifest) / 650}
        write_json(official / "summary.json", summary)
        return EvaluationResult(
            metrics=summary,
            artifacts={"manifest": file_artifact("core.json", official / "manifest.json")},
            metadata={"official_samples": 650, "export_name": self.export_name(), "scored": False,
                      "input_set_complete": len(manifest) == 650})


class _Scored(RBenchI2V):
    """A scoring profile: groups are scored only when complete, in the profile's environment."""

    tags = (*RBenchI2V.tags, "official-scoring")

    @classmethod
    def scoring_exclusions(cls, cases, unavailable):
        missing = {case.metadata["group"] for case in cases if case.id in unavailable}
        return {case.id: f"upstream scores {case.metadata['group']} only with all its videos"
                for case in cases if case.metadata["group"] in missing and case.id not in unavailable}

    def scored_groups(self, cases):
        counts = {group: sum(case.metadata["group"] == group for case in cases) for group in self.groups()}
        partial = [group for group, count in counts.items() if 0 < count < GROUP_COUNTS[group]]
        if partial:
            raise ValueError(f"{self.id}: official scoring needs every video of {partial}; remove limit")
        groups = [group for group, count in counts.items() if count]
        if not groups:
            raise ValueError(f"{self.id}: no complete group to score")
        return groups

    def environment(self):
        gpus = self.options.get("gpus")
        return {**OFFLINE, **({"CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)) if isinstance(gpus, (list, tuple))
                               else str(gpus)} if gpus is not None else {})}

    def repo(self):
        return Path(self.source_path(SOURCE["id"]))


class RBenchQwen(_Scored):
    """The official Qwen3-VL scores: each task's normalized mean and each embodiment's three
    metrics. ``results_sources`` adopts tables judged elsewhere: one directory holding every
    selected group, or a mapping from group to directory (shards judged apart)."""

    id = "rbench-qwen-local"
    name = "RBench official Qwen3-VL scores"
    options = {
        'judge_model': Option(path=True, default=f'$WORLDAAKIT_MODELS/Qwen/{JUDGE}', scope="evaluate"),
        'judge_revision': Option(default=JUDGE_REVISION, scope="evaluate",
                                 description="Hub revision of judge_model; adopted tables must share it"),
        'max_new_tokens': Option(default=1024, scope="evaluate"),
        'max_memory_gib': Option(scope="runtime", description="judge memory per GPU (device_map auto otherwise)"),
        'results_sources': Option(scope="runtime", description="earlier evaluations whose score tables to adopt"),
    }
    runtime = Runtime(environment="worldaakit-rbench-vlm", sources=(SOURCE,),
                      imports=("torch", "transformers", "torchvision", "cv2", "numpy", "openai", "tqdm"),
                      assets=(*INPUTS, "{judge_model}/config.json"))

    def runtime_for_run(self):
        runtime = super().runtime_for_run()
        if set(self.sources(self.groups())) == set(self.groups()):  # every table judged elsewhere
            runtime = replace(runtime, assets=tuple(a for a in runtime.assets if not a.startswith("{judge_model}")))
        return runtime

    def judge_settings(self):
        tokens = self.option("max_new_tokens")
        if type(tokens) is not int or tokens < 1:
            raise ValueError(f"{self.id}: max_new_tokens must be a positive integer")
        return {"judge_revision": str(self.option("judge_revision")), "max_new_tokens": tokens, "seed": _judge.SEED}

    def sources(self, groups):
        value = self.options.get("results_sources")
        if value is None:
            return {}
        mapping = value if isinstance(value, dict) else {group: value for group in groups}
        if set(mapping) - set(groups):
            raise ValueError(f"{self.id}: results_sources names groups this run does not score")
        return {group: Path(path).expanduser().resolve() for group, path in mapping.items()}

    def vlm(self, official, groups, context):
        """Adopt or judge the tables of ``groups``; returns each group's table records."""
        data, repo, export, judge = self.path("data"), self.repo(), self.export_name(), self.judge_settings()
        sources, records, jobs, identities = self.sources(groups), {}, [], []
        for group in groups:
            videos = {row["name"]: sha256(video(official, export, group, row["name"])) for row in prompts(data, group)}
            expected = _scores.identity(data, repo, group, videos, judge)
            identities.append(expected)
            if group in sources:
                records[group] = _scores.adopt(sources[group], expected, official, export=export)
                continue
            # Judged tables outlive the run, so a rerun resumes them; --no-cache judges anew.
            out = (context.state_dir(f"rbench/judge/{digest(expected)[:32]}") if getattr(context, "reuse_results", True)
                   else official / "judging" / group)
            out.mkdir(parents=True, exist_ok=True)
            jobs.append({"identity": expected, "out": str(out)})
        if jobs:
            context.call(_judge.judge, {
                "repo": str(repo), "data": str(data), "videos": str(official), "export": export,
                "scratch": str(official / "judging"), "jobs": jobs, "judge_model": str(self.path("judge_model")),
                "max_new_tokens": judge["max_new_tokens"], "max_memory_gib": self.options.get("max_memory_gib"),
            }, runtime=self.runtime_id, name="rbench-judge", cwd=official, environment=self.environment(),
                timeout_seconds=self.options.get("timeout_seconds"))
            for job in jobs:
                records[job["identity"]["group"]] = _scores.adopt(
                    job["out"], job["identity"], official, export=export, source_export=_judge.STATE_EXPORT)
        # The run's own tables are a source later runs may adopt.
        write_json(official / "judge_evidence.json", _scores.merged(identities, {"judge": JUDGE, "tables": records}))
        return records

    def evaluate(self, cases, predictions, context):
        groups = self.scored_groups(cases)
        official, _ = self.export(cases, predictions, context)
        self.vlm(official, groups, context)
        metrics = _scores.summary(official, self.export_name(), groups)
        write_json(official / "qwen_summary.json", {"metrics": metrics, "groups": groups})
        return EvaluationResult(
            metrics=metrics,
            artifacts={name: file_artifact("core.json", official / f"{name}.json")
                       for name in ("manifest", "judge_evidence", "qwen_summary")},
            metadata={"judge": JUDGE, "judge_revision": self.judge_settings()["judge_revision"], "groups": groups,
                      "vlm_complete": set(groups) == set(GROUP_COUNTS), "protocol_complete": False,
                      "missing_stage": "motion metrics and the official embodiment aggregation"})


class RBenchMotion(_Scored):
    """The official motion amplitude and smoothness of the four embodiments."""

    id = "rbench-motion-local"
    name = "RBench official motion metrics"
    options = {
        'checkpoints': Option(path=True, default='$WORLDAAKIT_MODELS/rbench/checkpoints', scope="evaluate",
                              description="GroundingDino, SAM, Cotracker, BERT and q-future/one-align weights"),
    }
    runtime = Runtime(environment="worldaakit-rbench-motion", sources=(SOURCE,), imports=("torch", "cv2", "numpy"),
                      assets=(*INPUTS, "{checkpoints}/GroundingDino/groundingdino_swinb_cogcoor.pth",
                              "{checkpoints}/SAM/sam2.1_hiera_large.pt", "{checkpoints}/Cotracker/scaled_offline.pth",
                              "{checkpoints}/BERT/google-bert/bert-base-uncased", "{checkpoints}/q-future/one-align"))
    allowed_groups = EMBODIMENTS

    def evaluate(self, cases, predictions, context):
        groups = self.scored_groups(cases)
        official, _ = self.export(cases, predictions, context)
        summary = context.call(_motion.score, {
            "repo": str(self.repo()), "data": str(self.path("data")), "videos": str(official),
            "export": self.export_name(), "work": str(official), "checkpoints": str(self.path("checkpoints")),
            "groups": groups,
        }, runtime=self.runtime_id, name="rbench-motion", cwd=official, environment=self.environment(),
            timeout_seconds=self.options.get("timeout_seconds"))
        return EvaluationResult(
            metrics=summary["metrics"],
            artifacts={name: file_artifact("core.json", official / f"{name}.json")
                       for name in ("manifest", "motion_evidence", "motion_summary")},
            metadata={"groups": groups, "protocol_complete": False,
                      "missing_stage": "VLM scores and the official embodiment aggregation"})


class RBenchCombined(RBenchQwen):
    """The VLM scores and an earlier motion run (``motion_results``: the ``official/rbench``
    directory of an ``rbench-motion-local`` run, or a mapping from embodiment to one) through the
    official penalized aggregation: each embodiment's score, and the mean of the nine categories."""

    id = "rbench-qwen-combined"
    name = "RBench official scores with penalized embodiment aggregation"
    options = {'motion_results': Option(scope="runtime", description="earlier motion runs' official/rbench directories")}
    runtime = Runtime(environment="worldaakit-rbench-vlm", sources=(SOURCE,),
                      imports=(*RBenchQwen.runtime.imports, "pandas"), assets=RBenchQwen.runtime.assets)

    def motion_sources(self):
        value = self.options.get("motion_results") or {}
        mapping = value if isinstance(value, dict) else {group: value for group in EMBODIMENTS}
        if set(mapping) != set(EMBODIMENTS):
            raise ValueError(f"{self.id}: motion_results must cover {list(EMBODIMENTS)}")
        return {group: str(Path(path).expanduser().resolve()) for group, path in mapping.items()}

    def evaluate(self, cases, predictions, context):
        if set(self.scored_groups(cases)) != set(GROUP_COUNTS):
            raise ValueError(f"{self.id}: the aggregation needs all nine groups complete")
        scored = super().evaluate(cases, predictions, context)
        official = Path(context.run_dir) / "official" / "rbench"
        result = context.call(_aggregate.aggregate, {
            "work": str(official), "export": self.export_name(), "data": str(self.path("data")),
            "repo": str(self.repo()), "motion": self.motion_sources(),
        }, runtime=self.runtime_id, name="rbench-aggregate", cwd=official, environment=self.environment())
        embodiments = result["embodiment_scores"]
        nine = (sum(scored.metrics[f"{task}_qwen_score"] for task in TASKS) + sum(embodiments.values())) / 9
        metrics = {**scored.metrics, **{f"{group}_official_qwen_score": value for group, value in embodiments.items()},
                   "leaderboard_nine_category_avg": nine}
        write_json(official / "full_summary.json", {"metrics": metrics, "replicates": 1})
        return EvaluationResult(
            metrics=metrics,
            artifacts={**scored.artifacts,
                       **{name: file_artifact("core.json", official / f"{name}.json")
                          for name in ("aggregation_evidence", "full_summary")}},
            metadata={**scored.metadata, "motion_complete": True, "replicates": 1, "protocol_complete": False,
                      "missing_stage": "the paper's average over three generations per input"})


__all__ = ["RBenchCombined", "RBenchI2V", "RBenchMotion", "RBenchQwen"]
