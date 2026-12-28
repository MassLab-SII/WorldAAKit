"""Common case loading and scoring for benchmarks with separate question and answer manifests."""

import json
from dataclasses import replace

from worldaakit import BenchmarkAdapter, EvaluationResult, Option, Runtime
from worldaakit.protocols import CHAT
from worldaakit.protocols.chat import user_message

from .prompts import CHOICE, SHORT_ANSWER, legacy_content, media_reference
from .sampling import result_selection, select_rows, summary, validate_options


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


class SampledBenchmark(BenchmarkAdapter):
    protocol = CHAT.flags("image", "interleaved")
    outputs = {"message": CHAT.outputs["message"]}
    targets = {"answer": "core.json"}
    available_selections = ("full",)
    options = {
        "sample_ratio": Option(
            (int, float),
            default=1.0,
            description="Fraction of current split/preset units, in (0, 1]",
        ),
        "sample_seed": Option(int, default=2024, description="Reproducible sampling seed"),
        "selection": Option(
            str, default="full", description="Full split or a benchmark-specific subset"
        ),
        "test_subset": Option(bool, default=False),
    }

    def __init__(self, options=None):
        super().__init__(options)
        validate_options(self.options, self.available_selections)

    @classmethod
    def test_options(cls, options, *, sample_limit=8):
        selected = super().test_options(options, sample_limit=sample_limit)
        selected["test_subset"] = True
        validate_options(selected, cls.available_selections)
        return selected


class ManifestBenchmark(SampledBenchmark):
    runtime = Runtime()
    options = {"split": Option(str), "prompt_style": Option(str, default="legacy-v1")}
    sampling_unit = "question"
    unit_key = None
    test_group = None
    benchmark_prompt = None
    scoring_file = None

    @classmethod
    def spec_for_options(cls, options):
        spec = cls.spec()
        if options.get("prompt_style") == "benchmark-v2" and cls.benchmark_prompt:
            return replace(spec, flags=spec.flags - {"interleaved", "frame_labels"})
        return spec

    def __init__(self, options=None):
        super().__init__(options)
        styles = ("legacy-v1", "benchmark-v2") if self.benchmark_prompt else ("legacy-v1",)
        if self.option("prompt_style") not in styles:
            raise ValueError(f"{self.id}: prompt_style must be one of {styles}")

    def select_preset(self, questions):
        return questions

    def test_questions(self, questions, limit):
        if self.test_group is None:
            return questions[:limit]
        first = {}
        for question in questions:
            first.setdefault(question["metadata"][self.test_group], question)
        chosen = list(first.values())
        seen = {question["id"] for question in chosen}
        ordered = chosen + [question for question in questions if question["id"] not in seen]
        return ordered if limit is None else ordered[: max(limit, len(chosen))]

    def select_questions(self, questions):
        candidates = self.select_preset(questions)
        if self.options.get("test_subset"):
            selected = self.test_questions(candidates, self.options.get("limit"))
            return selected, summary(
                questions, candidates, selected, self.options, self.unit_key, self.sampling_unit
            )
        return select_rows(questions, candidates, self.options, self.unit_key, self.sampling_unit)

    def instruction(self, question, protocol):
        return CHOICE if question["options"] else SHORT_ANSWER

    def content(self, question, protocol):
        if self.option("prompt_style") == "benchmark-v2":
            media = [
                media_reference(item, frame_labels=False)
                for item in question["media"]
                if item["type"] in {"image", "video"}
            ]
            return [*media, {"type": "text", "text": self.benchmark_prompt(question)}]
        return legacy_content(question, self.instruction(question, protocol))

    def _manifest(self):
        root = self.path("data")
        config_path = root / "configs/benchmark.json"
        config = json.loads(config_path.read_text())
        split = self.options.get("split") or config["default_split"]
        manifest = config["splits"][split]
        files = {
            "config": config_path,
            "questions": root / manifest["questions"],
            "answers": root / manifest["answers"],
        }
        if self.scoring_file:
            files["source"] = root / self.scoring_file
        return config["output_protocol"], split, manifest, files

    def case_files(self):
        _, _, _, files = self._manifest()
        return files

    def cases(self, context):
        root = self.path("data")
        protocol, split, manifest, files = self._manifest()
        questions = [
            row
            for row in read_rows(files["questions"])
            if all(row["metadata"].get(k) == v for k, v in manifest.get("filter", {}).items())
        ]
        if len(questions) != manifest["count"] or len({q["id"] for q in questions}) != len(
            questions
        ):
            raise ValueError("Invalid manifest membership")
        answers = {str(row["id"]): row for row in read_rows(files["answers"])}
        questions, selection = self.select_questions(questions)
        records = self.scoring_records(files["source"]) if self.scoring_file else {}
        yield from self.question_cases(questions, answers, records, selection, root, split, protocol)

    def question_cases(self, questions, answers, records, selection, root, split, protocol):
        for row in questions:
            question = {**row, "media": [dict(item) for item in row["media"]]}
            images, videos = [], []
            for item in question["media"]:
                collection = videos if item["type"] == "video" else images
                item["index"] = len(collection)
                path = root / item["path"]
                if not path.is_file():
                    raise FileNotFoundError(path)
                collection.append(path)
            case_id = str(question["id"])
            yield self.case(
                case_id,
                inputs={
                    "messages": user_message(self.content(question, protocol)),
                    **({"images": images} if images else {}),
                    **({"videos": videos} if videos else {}),
                },
                targets={"answer": {**answers[case_id], "record": records.get(case_id, {})}},
                metadata={
                    "question": {key: value for key, value in question.items() if key != "media"},
                    "split": split,
                    "selection": selection,
                },
                parameters={"temperature": 0, "seed": 20261001, "max_tokens": 512},
            )

    def prediction_value(self, text, question):
        return text

    def evaluate(self, cases, predictions, context):
        by_id = {p.case_id: p for p in predictions}
        if len(by_id) != len(predictions) or set(by_id) != {c.id for c in cases}:
            raise ValueError("Prediction coverage mismatch")
        questions, answers, records = [], {}, []
        for case in cases:
            question = case.metadata["question"]
            questions.append(question)
            answers[case.id] = case.targets["answer"].data
            text = by_id[case.id].outputs["message"].data["content"]
            records.append({"id": case.id, "prediction": self.prediction_value(text, question)})
        result = self.score(questions, answers, records, self.options)
        selection = result_selection(cases)
        return EvaluationResult(
            metrics=dict(numeric_metrics(result)),
            metadata={
                "protocol_options": dict(self.options),
                "scoring": result,
                "partial_dataset": selection.get("partial_dataset", False),
                "selection": selection,
            },
            samples=tuple(records),
        )


def numeric_metrics(result, prefix=""):
    for key, value in result.items():
        name = prefix + key
        if isinstance(value, dict):
            yield from numeric_metrics(value, name + ".")
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            yield name, value
