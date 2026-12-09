"""PhyGround: physical plausibility of image-to-video generations, scored by a video judge with
the official prompts, sub-questions and parsing."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import json
import math
from pathlib import Path
import re

from ._shared.scoring import ScoredBenchmark
from ._backends.phyground.judge import PhyJudge9B
from ._shared.chat_judges import OpenAIChat
from worldaakit.contracts import ArtifactBundle, Case, EvaluationResult
from worldaakit.io import read_json, write_json
from worldaakit.options import Option
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO
from worldaakit.runtime import Runtime

from ._shared.official import file_artifact, local_artifact
from ._backends.phyground import PROMPTS
from ._backends.phyground._vendor import PROMPT_CONFIG, REVISION
from ._backends.phyground._vendor.eval_types import LawScore, PhysicalSummary
from ._backends.phyground._vendor.physics_criteria import CRITERIA
from ._backends.phyground._vendor.prompts import PromptConfig
from ._backends.phyground._vendor.vlm_common import parse_single_general_score

JUDGE_ATTEMPTS = 3  # the official evaluator re-asks an unparseable response up to three times


class PhyGround(ScoredBenchmark):
    """PhyGround: the ``judge`` role scores each video's general metrics and physical laws with the
    official prompts, sub-questions and parsing; an unparseable response is re-asked with a new
    seed, as the official evaluator retries. The official judge is PhyJudge-9B (``phyjudge-9b``,
    the default)."""

    options = {
        'data': Option(path=True, default='$WORLDAAKIT_DATA/phyground'),
        'expected_samples': Option(),
        'max_tokens': Option(int, default=1024, scope='evaluate'),
        'prompt_config': Option(str, default=PROMPT_CONFIG, scope='evaluate'),
    }
    scorers = {
        "judge": (
            (PhyJudge9B, "default", ('text',)),
            (OpenAIChat, "default", ('text',)),
        ),
    }
    runtime = Runtime()
    id = "phyground"
    name = "PhyGround"
    protocol = IMAGE_TEXT_TO_VIDEO
    massworld_entry = "PhyGround"
    tags = ("T2", "video-generation", "physics")
    metadata = {
        "official_samples": 250,
        "leaderboard_note": "automatic PhyJudge scores are not human leaderboard scores",
    }
    general_keys = ("SA", "PTV", "persistence")
    physics_domains = {
        "solid_body": (
            "gravity",
            "inertia",
            "momentum",
            "impenetrability",
            "collision",
            "material",
        ),
        "fluid": (
            "buoyancy",
            "displacement",
            "flow_dynamics",
            "boundary_interaction",
            "fluid_continuity",
        ),
        "optical": ("reflection", "shadow"),
    }
    excluded_prompt_laws = {("66RC-JlGagg_37_0to136", "inertia")}

    def runtime_for_run(self):
        prompt_config = self.options.get("prompt_config", PROMPT_CONFIG)
        if (not isinstance(prompt_config, str) or Path(prompt_config).name != prompt_config
                or not prompt_config.endswith(".yaml")):
            raise ValueError("PhyGround prompt_config must be a YAML filename")
        return replace(self.runtime, assets=(str(PROMPTS / prompt_config), "{data}/prompts/phyground.json"))

    def _root(self) -> Path:
        return self.path("data")

    def _rows(self) -> tuple[list[dict], Path]:
        prompts = self._root() / "prompts" / "phyground.json"
        images = self._root() / "first_images"
        if not prompts.is_file() or not images.is_dir():
            raise FileNotFoundError(
                "PhyGround data requires prompts/phyground.json and first_images/"
            )
        rows = read_json(prompts)
        expected = int(self.options.get("expected_samples", 250))
        if not isinstance(rows, list) or len(rows) != expected:
            raise ValueError(
                f"expected {expected} PhyGround samples, found {len(rows)}"
            )
        stems = [row.get("id_stem") for row in rows]
        if any(not stem for stem in stems) or len(set(stems)) != len(stems):
            raise ValueError("PhyGround id_stem values must be present and unique")
        limit = self.options.get("limit")
        return (rows[: int(limit)] if limit is not None else rows), images

    @staticmethod
    def _first_image(images: Path, stem: str) -> Path:
        matches = [path for path in images.glob(f"{stem}.*") if path.is_file()]
        if len(matches) != 1:
            raise ValueError(
                f"expected one PhyGround first image for {stem!r}, found {len(matches)}"
            )
        return matches[0].resolve()

    def cases(self, context):
        del context
        rows, images = self._rows()
        for row in rows:
            stem = str(row["id_stem"])
            yield self.case(
                stem,
                inputs={
                    "prompt": row["prompt"],
                    "image": self._first_image(images, stem),
                },
                parameters={
                    "seed": 42,
                    "frames": 81,
                    "fps": 16,
                    "steps": 50,
                    "guidance": 5.5,
                    "shift": 5.0,
                    "solver": "unipc",
                    "negative_prompt": "",
                },
                metadata={"record": row},
            )

    @staticmethod
    def _mean(values) -> float:
        if not values:
            raise RuntimeError("PhyGround metric list is empty")
        if any(not math.isfinite(float(value)) for value in values):
            raise RuntimeError("PhyGround returned non-finite scores")
        return sum(map(float, values)) / len(values)

    @staticmethod
    def _recover_general_score(row: dict, metric: str) -> float | None:
        raw = row.get("raw_response_general")
        if not isinstance(raw, str):
            return None
        try:
            responses = json.loads(raw)
        except json.JSONDecodeError:
            return None
        response = responses.get(metric) if isinstance(responses, dict) else None
        if not isinstance(response, str):
            return None
        match = re.fullmatch(
            rf"\s*{re.escape(metric)}\s*[.:=]?\s*([1-5])\s*",
            response,
            flags=re.IGNORECASE,
        )
        return float(match.group(1)) if match else None

    @staticmethod
    def _valid_score(value) -> bool:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and 1 <= value <= 5
        )

    def _summarize(self, raw: dict, expected: int) -> dict[str, float]:
        rows = raw.get("results", [])
        if len(rows) != expected:
            raise RuntimeError(
                f"official PhyGround evaluator returned {len(rows)}/{expected} rows"
            )
        metric_values = defaultdict(list)
        domain_values = defaultdict(list)
        physics_values = []
        eligible_pairs = 0
        law_to_domain = {
            law: domain for domain, laws in self.physics_domains.items() for law in laws
        }
        missing = []
        for row in rows:
            stem = str(row.get("video", "<unknown>"))
            for name in self.general_keys:
                value = row.get(name)
                if value is None:
                    value = self._recover_general_score(row, name)
                if not self._valid_score(value):
                    missing.append(f"{stem}/{name}")
                else:
                    metric_values[name].append(float(value))
            laws = (row.get("physical") or {}).get("laws") or {}
            requested = raw.get("expected_laws", {}).get(stem, row.get("physical_laws"))
            if requested is not None:
                absent = set(requested) - set(laws)
                missing.extend(
                    f"{stem}/{law}"
                    for law in sorted(absent)
                    if (stem, law) not in self.excluded_prompt_laws
                )
                if set(laws) - set(requested):
                    raise RuntimeError(f"PhyGround {stem} returned unrequested laws")
            for law, value in laws.items():
                if law not in law_to_domain:
                    raise RuntimeError(f"unknown PhyGround physical law: {law}")
                if (stem, law) in self.excluded_prompt_laws:
                    continue
                eligible_pairs += 1
                score = value.get("score") if isinstance(value, dict) else None
                status = value.get("status") if isinstance(value, dict) else None
                # Upstream excludes not_observed, while failed parses must not
                # silently reduce the denominator. Status-less legacy rows are
                # accepted only when they contain a valid numeric score.
                if status == "not_observed" and score is None:
                    continue
                if status not in {None, "scored"} or not self._valid_score(score):
                    missing.append(f"{stem}/{law}")
                    continue
                domain_values[law_to_domain[law]].append(float(score))
                physics_values.append(float(score))
        if missing:
            raise RuntimeError(
                f"PhyJudge returned {len(missing)} missing scores; first: {missing[0]}"
            )
        general = self._mean(
            [self._mean(metric_values[name]) for name in self.general_keys]
        )
        physics = self._mean(physics_values)
        # A subset or legitimate not_observed results can leave a domain
        # empty. Upstream omits those scores; physics_coverage makes the
        # scored fraction visible without fabricating domain values.
        return {
            "sa": self._mean(metric_values["SA"]),
            "ptv": self._mean(metric_values["PTV"]),
            "persistence": self._mean(metric_values["persistence"]),
            "general": general,
            **{
                domain: self._mean(values)
                for domain, values in domain_values.items()
                if values
            },
            "physics": physics,
            "physics_coverage": len(physics_values) / eligible_pairs,
            "overall": 0.5 * general + 0.5 * physics,
            "coverage": expected / int(self.metadata["official_samples"]),
        }

    def finalize_result(self, result: EvaluationResult) -> EvaluationResult:
        raw = result.artifacts.get("raw")
        if raw is None or raw.uri is None:
            return result
        scores = read_json(Path(raw.uri))
        expected = (
            round(result.metrics["coverage"] * int(self.metadata["official_samples"]))
            if "coverage" in result.metrics
            else len(scores.get("results", []))
        )
        metrics = self._summarize(scores, expected)
        return replace(
            result,
            metrics=metrics,
            metadata={
                **result.metadata,
                "aggregation": {
                    "general": "mean(SA, PTV, persistence)",
                    "physics": "mean of scored video-law pairs, excluding protocol exclusions",
                    "overall": "0.5 * general + 0.5 * physics",
                    "scale": "1-5",
                    "missing_score_policy": "exclude not_observed; reject failed or invalid scores",
                    "physics_coverage": metrics["physics_coverage"],
                },
            },
        )

    def evaluate(
        self,
        cases: tuple[Case, ...],
        predictions: tuple[ArtifactBundle, ...],
        context,
    ) -> EvaluationResult:
        max_tokens = int(self.options.get("max_tokens", 1024))
        prompt_config = self.options.get("prompt_config", PROMPT_CONFIG)
        if max_tokens < 1:
            raise ValueError("PhyGround requires positive max_tokens")
        cfg = PromptConfig.load(prompt_config)
        official = context.run_dir / "official" / self.id
        # The dataset is a list; the official evaluator keys videos by stem and keeps the laws.
        entries = {}
        pairs = list(zip(cases, predictions, strict=True))
        if not pairs:
            raise ValueError("PhyGround evaluation requires at least one case")
        known_laws = {law for group in self.physics_domains.values() for law in group}
        for case, prediction in pairs:
            if case.id in entries or Path(case.id).name != case.id:
                raise ValueError(f"invalid or duplicate PhyGround case id: {case.id}")
            if prediction.case_id != case.id:
                raise ValueError(f"PhyGround prediction does not match case {case.id}")
            row = dict(case.metadata.get("record", {}))
            prompt = row.get("prompt")
            laws = row.get("physical_laws")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"PhyGround case {case.id} has no prompt")
            if not isinstance(laws, list) or any(
                not isinstance(law, str) or law not in known_laws for law in laws
            ):
                raise ValueError(f"PhyGround case {case.id} has invalid physical_laws")
            local_artifact(prediction, "video")
            entries[case.id] = {"prompt": prompt, "physical_laws": laws, "video": case.id}

        # One judge request per (video, general metric) and per (video, physical law).
        items = []  # (case index, "general" | "law", key, prompt)
        for index, (case, _) in enumerate(pairs):
            text = entries[case.id]["prompt"]
            for metric in cfg.general_keys:
                items.append((index, "general", metric, cfg.build_eval_prompt(text, metric)))
            for law in entries[case.id]["physical_laws"]:
                items.append((index, "law", law, cfg.build_physical_prompt(text, law, CRITERIA[law])))
        judge = self.judges["judge"]
        answers: dict[int, tuple] = {}  # item index -> (score, raw text, rationale, usage)
        pending = list(range(len(items)))
        for attempt in range(JUDGE_ATTEMPTS):
            if not pending:
                break
            replies = judge.invoke_many(
                [{"system": cfg.system_prompt, "prompt": items[i][3],
                  "video": pairs[items[i][0]][1].outputs["video"]} for i in pending],
                parameters=[{"max_tokens": max_tokens, **({"seed": attempt} if attempt else {})} for _ in pending])
            retry = []
            for i, reply in zip(pending, replies, strict=True):
                raw = reply.outputs["text"].data
                score, rationale = parse_single_general_score(raw, items[i][2])
                answers[i] = (score, raw, rationale, dict(reply.usage))
                if score is None:
                    retry.append(i)
            pending = retry
        results = []
        for index, (case, _) in enumerate(pairs):
            mine = [(i, kind, key) for i, (owner, kind, key, _) in enumerate(items) if owner == index]
            general = {key: answers[i][0] for i, kind, key in mine if kind == "general"}
            if all(value is None for value in general.values()):
                raise RuntimeError(f"PhyJudge gave no parseable general score for {case.id}")
            law_scores = {}
            for i, kind, law in mine:
                if kind != "law":
                    continue
                score = answers[i][0]
                law_scores[law] = (LawScore.failed(law) if score is None
                                   else LawScore.not_observed(law) if score == "na"
                                   else LawScore.scored(law, int(score)))
            physical = PhysicalSummary.from_law_scores(law_scores, len(entries[case.id]["physical_laws"]))
            values = [value for value in general.values() if isinstance(value, (int, float))]
            usage = {"general": {}, "physical": {}}
            for i, kind, key in mine:
                if answers[i][3]:
                    usage["general" if kind == "general" else "physical"][key] = answers[i][3]
            results.append({
                **general, "general_avg": sum(values) / len(values) if values else None,
                "physical": physical.to_dict(),
                "raw_response_general": json.dumps({key: answers[i][1] for i, kind, key in mine if kind == "general"}),
                "raw_response_physical": json.dumps({key: answers[i][1] for i, kind, key in mine if kind == "law"}),
                "rationale_general": json.dumps({key: answers[i][2] for i, kind, key in mine if kind == "general"}),
                "rationale_physical": json.dumps({key: answers[i][2] for i, kind, key in mine if kind == "law"}),
                "usage": usage,
                "video": case.id, "prompt": entries[case.id]["prompt"],
                "physical_laws": entries[case.id]["physical_laws"],
            })
        raw = {
            "results": results,
            "expected_laws": {stem: entry["physical_laws"] for stem, entry in entries.items()},
            "inference_config": {
                "max_tokens": max_tokens,
                "prompt_config": prompt_config,
                "prompt_revision": REVISION,
                "attempts": JUDGE_ATTEMPTS,
            },
        }
        scores = official / "scores"
        raw_path = scores / "raw.json"
        write_json(raw_path, raw)
        metrics = self._summarize(raw, len(cases))
        summary_path = scores / "summary.json"
        write_json(summary_path, metrics)
        return self.finalize_result(
            EvaluationResult(
                metrics=metrics,
                artifacts={
                    "summary": file_artifact("core.json", summary_path),
                    "raw": file_artifact("core.json", raw_path),
                },
                metadata={
                    "evaluation_type": "PhyJudge automatic score",
                    "protocol_complete": len(cases)
                    == int(self.metadata["official_samples"]),
                    "leaderboard_note": self.metadata["leaderboard_note"],
                },
            )
        )


__all__ = ["PhyGround"]
