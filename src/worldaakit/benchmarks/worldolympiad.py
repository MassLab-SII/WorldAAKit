"""WorldOlympiad long-horizon world model triathlon.

Each case is a chunked prompt schedule: the model returns one long clip plus
the chunk timestamps that map every prompt chunk onto the generated video.
``chunks`` contains an ordered list of ``chunk_index``, ``prompt``, ``action``,
``start_sec`` and ``end_sec``. Input times are seconds on the source timeline;
both are null when the source does not specify an interval. The model preserves
the prompt order and maps the schedule to its native generation configuration.
``timestamps`` contains one entry per input chunk, with the same ``chunk_index``
and ``generated_start_sec`` / ``generated_end_sec`` in seconds on the exported
video timeline (start inclusive, end exclusive). These are actual output times,
not latent-frame indices or copied source intervals. The model owns its memory
and frame conversion; the reference video remains a private scoring target.
Scoring runs the official physical, interaction and 3D tracks through the
official batch scheduler. Qwen calls use the declared judge role; SAM3 and DA3
tools accept service URLs or explicit GPU and port lists.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlparse

from ._shared.scoring import ScoredBenchmark
from ._shared.qwen3_judges import Qwen3VLNative
from ._shared.chat_judges import OpenAIChat
from worldaakit.protocols.generation import GENERATION_WORLDOLYMPIAD_CHUNKED_ROLLOUT
from worldaakit.contracts import Artifact, ArtifactBundle, Case, EvaluationResult
from worldaakit.io import link_or_copy, read_json, read_jsonl, write_json, write_jsonl
from worldaakit.options import Option
from worldaakit.runtime import OFFLINE, Runtime

from ._backends.worldolympiad.judge import serve
from ._shared.official import file_artifact, local_artifact, stage_prediction

SOURCE = {"id": "worldolympiad-source", "url": "https://github.com/alibaba-damo-academy/WorldOlympiad.git",
          "revision": "bb2e240918d15d822250a33b3504672be545d10d"}

class WorldOlympiad(ScoredBenchmark):
    id = "worldolympiad"
    name = "WorldOlympiad"
    protocol = GENERATION_WORLDOLYMPIAD_CHUNKED_ROLLOUT
    targets = {"reference": "core.video"}
    massworld_entry = "WorldOlympiad"
    tags = ("T3", "video-generation", "physics", "long-horizon", "3d-consistency")
    metadata = {
        "dataset": "ziplab/WorldOlympiad",
        "judge": "Qwen/Qwen3-VL-8B-Instruct",
        "segmentation": "facebook/sam3",
        "reconstruction": "depth-anything/DA3NESTED-GIANT-LARGE-1.1",
        "official_domain_samples": {"general": 200, "gaming": 400, "embodied": 400},
        "official_samples": 1000,
        "physics_questions": 14,
        "tracks": ("physical", "interaction", "three_d"),
        "aggregation": "combined_score = mean of the available normalized track scores",
    }
    options = {
        "data": Option(path=True, default="$WORLDAAKIT_DATA/worldolympiad/extracted"),
        "sam3": Option(path=True, default="$WORLDAAKIT_MODELS/facebook/sam3", scope="evaluate"),
        "da3": Option(path=True, default="$WORLDAAKIT_MODELS/depth-anything/DA3NESTED-GIANT-LARGE-1.1", scope="evaluate"),
        "clip": Option(path=True, scope="evaluate"),
        "domains": Option(),
        "expected_samples": Option(int),
        "expected_domain_samples": Option(),
        "run_clip_interaction": Option(bool, default=False, scope="evaluate"),
        "skip_physical": Option(bool, default=False, scope="evaluate"),
        "skip_interaction": Option(bool, default=False, scope="evaluate"),
        "skip_3d": Option(bool, default=False, scope="evaluate"),
        "physical_max_frames": Option(int, default=64, scope="evaluate"),
        "three_d_max_frames": Option(int, default=32, scope="evaluate"),
        "sam3_gpus": Option(scope="runtime"),
        "reward_3d_gpus": Option(scope="runtime"),
        "sam3_ports": Option(scope="runtime"),
        "reward_3d_ports": Option(scope="runtime"),
        "sam3_server_urls": Option(scope="runtime"),
        "reward_3d_server_urls": Option(scope="runtime"),
        "gpu_slots": Option(default=0, scope="runtime"),
        "service_timeout_seconds": Option(float, default=1800.0, scope="runtime"),
    }
    runtime = Runtime(
        environment="worldaakit-worldolympiad", sources=(SOURCE,), isolate=False,
        imports=("torch", "transformers", "cv2", "numpy", "requests"),
        binaries=("ffmpeg",),
    )
    scorers = {
        "judge": (
            (Qwen3VLNative, "default", ('message', 'usage')),
            (OpenAIChat, "chat", ('message', 'usage')),
        ),
    }
    output_prefix = "worldaakit"
    official_domains = ("general", "gaming", "embodied")
    service_scripts = {
        "sam3": ("start_sam3_servers.py", (8090,)),
        "reward_3d": ("start_reward_3d_servers.py", (8092,)),
    }

    def __init__(self, options=None):
        super().__init__(options)
        if all(self.option(name) for name in ("skip_physical", "skip_interaction", "skip_3d")):
            raise ValueError("WorldOlympiad needs at least one of physical, interaction or 3D")

    def _active_services(self):
        services = []
        # The native 3D track also uses SAM3 for dynamic-object masks.
        if not self.option("skip_physical") or not self.option("skip_3d"):
            services.append("sam3")
        if not self.option("skip_3d"):
            services.append("reward_3d")
        return tuple(services)

    def _root(self) -> Path:
        return self.path("data")

    def _repo(self) -> Path:
        return self.source_path(SOURCE["id"])

    def runtime_for_run(self):
        names = {"sam3": "sam3", "reward_3d": "da3"}
        assets = ("{data}", *("{" + names[name] + "}" for name in self._active_services()
                              if not self._service_urls(name)))
        return replace(self.runtime, assets=assets)

    def _domains(self) -> tuple[str, ...]:
        value = self.options.get("domains", self.official_domains)
        if isinstance(value, str):
            value = [item.strip() for item in value.split(",") if item.strip()]
        selected = tuple(str(item) for item in value)
        unknown = sorted(set(selected) - set(self.official_domains))
        if not selected or unknown:
            raise ValueError(
                "WorldOlympiad domains must be a non-empty subset of "
                f"{list(self.official_domains)}; got {list(selected)}"
            )
        return tuple(item for item in self.official_domains if item in selected)

    @staticmethod
    def _reference(prompts: Path, case_id: str) -> Path:
        dataset = prompts.parent.parent
        for candidate in (
            dataset / "test" / f"{case_id}.mp4",
            prompts.parent / f"compressed_{case_id}.mp4",
        ):
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(f"no WorldOlympiad reference video for {prompts}")

    def _expected_domain_samples(self) -> dict[str, int]:
        counts = dict(self.metadata["official_domain_samples"])
        override = self.options.get("expected_domain_samples") or {}
        unknown = sorted(set(override) - set(counts))
        if unknown:
            raise ValueError(f"unknown WorldOlympiad domains: {unknown}")
        counts.update({key: int(value) for key, value in override.items()})
        return counts

    def _records(self) -> list[tuple[str, str, Path, Path]]:
        root = self._root()
        counts = self._expected_domain_samples()
        records: list[tuple[str, str, Path, Path]] = []
        for domain in self._domains():
            directory = root / domain
            if not directory.is_dir():
                raise FileNotFoundError(f"WorldOlympiad domain not found: {directory}")
            found: dict[str, Path] = {}
            for prompts in sorted(directory.glob("**/test_caption/captions_*.json")):
                found.setdefault(prompts.stem.removeprefix("captions_"), prompts)
            if len(found) != counts[domain]:
                raise ValueError(
                    f"{domain}: expected {counts[domain]} WorldOlympiad cases, "
                    f"found {len(found)}"
                )
            for case_id, prompts in sorted(found.items()):
                records.append(
                    (domain, case_id, prompts.resolve(), self._reference(prompts, case_id))
                )
        default = sum(counts[domain] for domain in self._domains())
        expected = int(self.options.get("expected_samples", default))
        if len(records) != expected:
            raise ValueError(
                f"expected {expected} WorldOlympiad cases, found {len(records)}"
            )
        limit = self.options.get("limit")
        return records[: int(limit)] if limit is not None else records

    @staticmethod
    def _chunks(prompts: Path) -> list[dict]:
        value = read_json(prompts)
        if isinstance(value, dict):
            value = value.get("chunks", value.get("prompts", [value]))
        if not isinstance(value, list) or not value:
            raise ValueError(f"WorldOlympiad prompt schedule is empty: {prompts}")
        chunks = []
        for index, item in enumerate(value):
            item = item if isinstance(item, dict) else {"caption": str(item)}
            text = item.get("caption") or item.get("prompt") or item.get("text") or item.get("description") or ""
            interval = item.get("interval") or item.get("source_interval")
            start = end = None
            if interval:
                # Upstream intervals accept seconds, MM:SS or HH:MM:SS,
                # separated by a comma or a dash, optionally in brackets.
                cleaned = str(interval).strip().strip("[]()")
                left, right = cleaned.split("," if "," in cleaned else "-", 1)
                def seconds(text):
                    parts = text.strip().split(":")
                    return sum(float(part) * 60 ** position for position, part in enumerate(reversed(parts)))
                start, end = seconds(left), seconds(right)
                if end <= start:
                    raise ValueError(f"WorldOlympiad chunk {index}: invalid source interval {interval!r}")
            chunks.append({
                "chunk_index": int(item.get("chunk_index", item.get("index", index))),
                "prompt": str(text), "action": item.get("action") or item.get("actions"),
                "start_sec": start, "end_sec": end,
            })
        return chunks

    def cases(self, context):
        del context
        for domain, case_id, prompts, reference in self._records():
            chunks = self._chunks(prompts)
            yield self.case(
                f"{domain}-{case_id}",
                inputs={"chunks": {"chunks": chunks}},
                targets={"reference": reference},
                metadata={
                    "domain": domain,
                    "case_id": case_id,
                    "prompts": str(prompts),
                    "chunk_count": len(chunks),
                },
            )

    def _service_urls(self, name: str) -> tuple[str, ...]:
        value = self.options.get(f"{name}_server_urls")
        if not value:
            return ()
        if isinstance(value, str):
            value = [item.strip() for item in value.split(",") if item.strip()]
        return tuple(str(item) for item in value)

    def _service_ports(self, name: str) -> tuple[int, ...]:
        value = self.options.get(f"{name}_ports", self.service_scripts[name][1])
        if isinstance(value, str):
            value = [item.strip() for item in value.split(",") if item.strip()]
        if isinstance(value, int):
            value = [value]
        return tuple(int(item) for item in value)

    def _service_gpus(self, name: str) -> str:
        value = self.options.get(f"{name}_gpus")
        if value is None:
            raise ValueError(
                f"WorldOlympiad needs options.{name}_server_urls or options.{name}_gpus"
            )
        if isinstance(value, (list, tuple)):
            return ",".join(str(item) for item in value)
        return str(value)

    def _validate_services(self):
        ports_seen = set()
        for name in self._active_services():
            if self._service_urls(name):
                continue
            ports = self._service_ports(name)
            gpus = [item.strip() for item in self._service_gpus(name).split(",") if item.strip()]
            if not ports or len(gpus) != len(ports) or len(gpus) != len(set(gpus)):
                raise ValueError(f"WorldOlympiad {name}: supply one port per distinct GPU")
            if any(port < 1 or port > 65535 for port in ports) or len(set(ports)) != len(ports):
                raise ValueError(f"WorldOlympiad {name}: ports must be distinct values in 1..65535")
            if ports_seen.intersection(ports):
                raise ValueError("WorldOlympiad services must use distinct ports")
            ports_seen.update(ports)

    def _start_service(
        self,
        context,
        name: str,
        stack: ExitStack,
        resolved: dict[str, tuple[str, ...]],
    ) -> tuple[str, ...]:
        urls = self._service_urls(name)
        if urls:
            for url in urls:
                if urlparse(url).scheme not in {"http", "https"}:
                    raise ValueError(f"invalid {name} service URL: {url}")
            return urls
        script, _ = self.service_scripts[name]
        ports = self._service_ports(name)
        model = {
            "sam3": self.path("sam3"),
            "reward_3d": self.path("da3"),
        }[name]
        arguments = [
            str(self._repo() / "batch_test" / script),
            "--worldeval-root",
            str(self._repo()),
            "--gpus",
            self._service_gpus(name),
            "--ports",
            ",".join(str(port) for port in ports),
            "--model",
            str(model),
        ]
        arguments += ["--qwen-server-urls", ",".join(resolved["qwen"])]
        if name == "reward_3d":
            arguments.append("--no-lpips")
        process = context.start_process(
            arguments,
            runtime=self.runtime_id,
            name=f"worldolympiad-{name}-service",
            cwd=self._repo(),
            environment=self._environment(),
            python=True,
        )
        stack.enter_context(process)
        for port in ports:
            process.wait_for_port(
                "127.0.0.1",
                port,
                timeout_seconds=float(self.options.get("service_timeout_seconds", 1800)),
            )
        return tuple(f"http://127.0.0.1:{port}" for port in ports)

    def _environment(self) -> dict[str, str]:
        environment = dict(OFFLINE)
        clip = self.path("clip", required=False)
        if clip is not None:
            environment["CLIP_DOWNLOAD_ROOT"] = str(clip)
        return environment

    def _stage(
        self,
        cases: tuple[Case, ...],
        predictions: tuple[ArtifactBundle, ...],
        official: Path,
    ) -> list[dict]:
        manifest = []
        for case, prediction in zip(cases, predictions, strict=True):
            case_id = str(case.metadata["case_id"])
            directory = official / "cases" / str(case.metadata["domain"]) / case_id
            directory.mkdir(parents=True, exist_ok=True)
            link_or_copy(Path(str(case.metadata["prompts"])), directory / "prompt.json")
            reference = directory / f"ref_{case_id}.mp4"
            link_or_copy(
                Path(str(case.targets["reference"].uri)).resolve(),
                reference,
            )
            video = stage_prediction(
                prediction, "video", directory / f"{self.output_prefix}_gen_{case_id}.mp4"
            )
            value = prediction.outputs["timestamps"]
            timeline = value.data if value.data is not None else read_json(local_artifact(prediction, "timestamps"))
            self.outputs["timestamps"].validate(Artifact.value("core.json", timeline), name="timestamps")
            expected = [chunk["chunk_index"] for chunk in case.inputs["chunks"].data["chunks"]]
            if sorted(chunk["chunk_index"] for chunk in timeline["chunks"]) != sorted(expected):
                raise ValueError(f"WorldOlympiad case {case.id}: timestamps must cover every prompt chunk once")
            if any(chunk["generated_end_sec"] <= chunk["generated_start_sec"] for chunk in timeline["chunks"]):
                raise ValueError(f"WorldOlympiad case {case.id}: each generated interval must have positive duration")
            timestamps = directory / f"{self.output_prefix}_gen_{case_id}_chunk_timestamps.json"
            write_json(timestamps, timeline)
            manifest.append(
                {
                    "id": case.id,
                    "video": str(video),
                    "gt_video": str(reference),
                    "prompt_json": str(directory / "prompt.json"),
                    "chunk_json": str(timestamps),
                    "output": str(
                        directory / f"{self.output_prefix}_judge_{case_id}.json"
                    ),
                    "pipeline": self.output_prefix,
                    "pipeline_output_prefix": self.output_prefix,
                }
            )
        return manifest

    def _score(
        self,
        context,
        official: Path,
        manifest_path: Path,
        resolved: dict[str, tuple[str, ...]],
    ) -> Path:
        summary = official / "logs" / "summary.jsonl"
        # The native client requires a model string; the role determines the actual model.
        judge = "role:judge"
        arguments = [
            str(self._repo() / "batch_test" / "batch_scheduler.py"),
            "--worldeval-root",
            str(self._repo()),
            "--project-root",
            str(self._repo()),
            "--manifest",
            str(manifest_path),
            "--gpu-slots",
            str(self.options.get("gpu_slots", 0)),
            "--qwen-server-urls",
            ",".join(resolved["qwen"]),
            "--sam3-server-urls",
            ",".join(resolved["sam3"]),
            "--reward-3d-server-urls",
            ",".join(resolved["reward_3d"]),
            "--log-dir",
            str(official / "logs"),
            "--summary",
            str(summary),
            "--vlm-model",
            judge,
            "--interaction-vlm-model",
            judge,
            "--three-d-scoring-model",
            judge,
            "--three-d-model-name",
            str(self.path("da3")),
            "--sam3-model",
            str(self.path("sam3")),
            "--physical-max-frames",
            str(int(self.options.get("physical_max_frames", 64))),
            "--three-d-max-frames",
            str(int(self.options.get("three_d_max_frames", 32))),
        ]
        if self.options.get("workers") is not None:
            arguments += ["--workers", str(int(self.options["workers"]))]
        clip = self.path("clip", required=False)
        if clip is not None:
            arguments += ["--clip-download-root", str(clip)]
        if bool(self.options.get("run_clip_interaction", False)):
            arguments.append("--run-clip-interaction")
        for flag in ("skip_physical", "skip_interaction", "skip_3d"):
            if bool(self.options.get(flag, False)):
                arguments.append("--" + flag.replace("_", "-"))
        context.command(
            arguments,
            runtime=self.runtime_id,
            name="worldolympiad-official-scheduler",
            cwd=self._repo(),
            environment=self._environment(),
            python=True,
            timeout_seconds=self.options.get("timeout_seconds"),
        )
        return summary

    def _aggregate(self, context, official: Path, summary: Path) -> tuple[dict, Path, Path]:
        aggregate_path = official / "score_summary.json"
        cases_path = official / "score_cases.csv"
        context.command(
            [
                str(self._repo() / "batch_test" / "summarize_scores.py"),
                str(summary),
                "--output-json",
                str(aggregate_path),
                "--output-csv",
                str(cases_path),
                "--include-non-ok",
            ],
            runtime=self.runtime_id,
            name="worldolympiad-official-summary",
            cwd=self._repo(),
            environment=self._environment(),
            python=True,
            timeout_seconds=self.options.get("timeout_seconds"),
        )
        return read_json(aggregate_path), aggregate_path, cases_path

    def _summarize(
        self,
        aggregate: dict,
        manifest: list[dict],
        cases: tuple[Case, ...],
    ) -> tuple[dict[str, float], dict]:
        scores = aggregate.get("scores") or {}
        metrics: dict[str, float] = {}
        for name, key in (
            ("combined", "combined_score"),
            ("three_d", "three_d"),
            ("interaction", "interaction"),
            ("clip_interaction", "clip_interaction"),
        ):
            entry = scores.get(name) or {}
            if int(entry.get("count", 0)):
                metrics[key] = float(entry["mean"])
        if "combined_score" not in metrics:
            raise RuntimeError("official WorldOlympiad summary has no combined score")

        # summarize_scores.py aggregates physics question counts but not the
        # per-case physical score, so read the official judge files directly.
        domains = {case.id: str(case.metadata["domain"]) for case in cases}
        tracks: dict[str, list[float]] = {}
        per_domain: dict[str, dict[str, list[float]]] = {}
        for item in manifest:
            output = Path(str(item["output"]))
            if not output.is_file():
                continue
            judged = read_json(output)
            values = {
                "physical": (judged.get("physical") or {}).get("score"),
                "interaction": (judged.get("interaction") or {}).get("score"),
                "three_d": (judged.get("three_d") or {}).get(
                    "final_score_normalized"
                ),
                "combined_score": judged.get("combined_score"),
            }
            domain = domains[str(item["id"])]
            for key, value in values.items():
                if value is None:
                    continue
                tracks.setdefault(key, []).append(float(value))
                per_domain.setdefault(domain, {}).setdefault(key, []).append(
                    float(value)
                )
        if "physical" in tracks:
            metrics["physical"] = mean(tracks["physical"])
        for domain in sorted(per_domain):
            for key, values in sorted(per_domain[domain].items()):
                metrics[f"{key}.{domain}"] = mean(values)
        questions = (aggregate.get("physical_questions") or {}).get("overall") or {}
        decided = int(questions.get("correct", 0)) + int(questions.get("incorrect", 0))
        if decided:
            metrics["physical.question_accuracy"] = (
                int(questions["correct"]) / decided
            )
        metrics["coverage"] = len(cases) / int(self.metadata["official_samples"])
        return metrics, {
            "scored_cases": {key: len(values) for key, values in sorted(tracks.items())},
            "status_counts": aggregate.get("status_counts", {}),
            "physical_questions": questions,
        }

    def evaluate(
        self,
        cases: tuple[Case, ...],
        predictions: tuple[ArtifactBundle, ...],
        context,
    ) -> EvaluationResult:
        self._validate_services()
        official = context.run_dir / "official" / self.id
        manifest = self._stage(cases, predictions, official)
        manifest_path = official / "manifest.jsonl"
        write_jsonl(manifest_path, manifest)
        resolved: dict[str, tuple[str, ...]] = {"sam3": (), "reward_3d": ()}
        with ExitStack() as stack:
            resolved["qwen"] = (stack.enter_context(serve(self.judges["judge"])),)
            for name in self._active_services():
                resolved[name] = self._start_service(context, name, stack, resolved)
            summary = self._score(context, official, manifest_path, resolved)
        reported = {str(row.get("id")) for row in read_jsonl(summary)}
        unscored = sorted({str(item["id"]) for item in manifest} - reported)
        if unscored:
            raise RuntimeError(
                f"official scheduler skipped {len(unscored)} cases; "
                f"first: {unscored[0]}"
            )
        aggregate, aggregate_path, cases_path = self._aggregate(
            context, official, summary
        )
        metrics, coverage = self._summarize(aggregate, manifest, cases)
        summary_path = official / "summary.json"
        write_json(summary_path, metrics)
        return EvaluationResult(
            metrics=metrics,
            artifacts={
                "raw": file_artifact("core.json", aggregate_path),
                "cases": file_artifact("core.csv", cases_path),
                "summary": file_artifact("core.json", summary_path),
            },
            metadata={
                "domains": list(self._domains()),
                "tracks": [
                    name
                    for name in self.metadata["tracks"]
                    if not bool(
                        self.options.get(
                            "skip_3d" if name == "three_d" else f"skip_{name}", False
                        )
                    )
                ],
                "aggregation": self.metadata["aggregation"],
                **coverage,
                "protocol_complete": len(cases)
                == int(self.metadata["official_samples"])
                and not any(self.option(name) for name in ("skip_physical", "skip_interaction", "skip_3d")),
            },
        )


def mean(values):
    values = [float(value) for value in values]
    if not values:
        raise RuntimeError("cannot average an empty metric list")
    return sum(values) / len(values)


__all__ = ["WorldOlympiad"]
