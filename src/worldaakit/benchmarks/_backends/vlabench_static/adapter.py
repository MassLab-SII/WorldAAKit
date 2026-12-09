from pathlib import Path
import json
import re
from collections import defaultdict
from worldaakit import EvaluationResult
from ..._shared.sampling import select_rows, summary, result_selection

from .data import DIMS
from worldaakit.protocols.chat import user_message


def static_cases(self, root):
    data = root / "dataset/vlm_evaluation_v1.0"
    prompt = (Path(__file__).parent / "prompt.txt").read_text()
    episodes = [
        p.parent.parent
        for d in DIMS
        for p in sorted((data / d).glob("*/example*/input/instruction.txt"))
    ]
    if len(episodes) != 4500:
        raise ValueError("Expected 4500 static episodes")
    full_rows = [{"id": e.relative_to(data).as_posix(), "path": e} for e in episodes]
    if self.options.get("test_subset"):
        episodes = [
            next(p for p in episodes if p.relative_to(data).parts[0] == d) for d in DIMS
        ]
        selected_rows = [r for r in full_rows if r["path"] in episodes]
        selection_info = summary(
            full_rows, full_rows, selected_rows, self.options, unit="episode"
        )
    else:
        selected_rows, selection_info = select_rows(
            full_rows, full_rows, self.options, unit="episode"
        )
        episodes = [r["path"] for r in selected_rows]
    independent = set(
        json.loads((Path(__file__).parent / "independent.json").read_text())
    )
    for p in episodes:
        id = p.relative_to(data).as_posix()
        dimension, task, _ = p.relative_to(data).parts
        content = [
            {"type": "text", "text": prompt},
            {"type": "text", "text": "Input picture:"},
            {"type": "image", "index": 0},
            {"type": "text", "text": "Input picture with numbered tags:"},
            {"type": "image", "index": 1},
            {
                "type": "text",
                "text": "Language instruction: "
                + (p / "input/instruction.txt").read_text(),
            },
            {"type": "text", "text": "Please give the output skill sequence."},
        ]
        yield self.case(
            id,
            inputs={
                "messages": user_message(content),
                "images": [p / "input/input.png", p / "input/input_mask.png"],
            },
            targets={
                "answer": {
                    "sequence": json.loads(
                        (p / "output/operation_sequence.json").read_text()
                    )["skill_sequence"],
                    "dependency": "Seq-independent"
                    if task in independent
                    else "Sequential",
                }
            },
            metadata={
                "dimension": dimension,
                "task": task,
                "selection": selection_info,
            },
            parameters={"temperature": 0, "seed": 20261001, "max_tokens": 1024},
        )


def parse(text):
    decoder = json.JSONDecoder()
    for candidate in re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, re.I) + [text]:
        for m in re.finditer(r"[\[{]", candidate):
            try:
                v, _ = decoder.raw_decode(candidate[m.start() :])
            except ValueError:
                continue
            seq = v.get("skill_sequence") if isinstance(v, dict) else v
            if isinstance(seq, list) and all(
                isinstance(x, dict)
                and isinstance(x.get("name"), str)
                and isinstance(x.get("params"), dict)
                for x in seq
            ):
                return seq
    return None


def evaluate(self, cases, predictions, context):
    from .official import get_final_score
    from .correction import corrected_score

    by = {p.case_id: p for p in predictions}
    if len(by) != len(predictions) or set(by) != {c.id for c in cases}:
        raise ValueError("Prediction coverage mismatch")
    protocol = self.options.get(
        "scoring_protocol", "vlabench-four-metrics-string-entity-ids-v2"
    )
    if protocol not in ("upstream-v1", "vlabench-four-metrics-string-entity-ids-v2"):
        raise ValueError("Unknown static scoring protocol")
    keys = (
        "skill_match_score",
        "entity_match_score",
        "skill_with_entity_match_score",
        "exact_match_score",
        "total_score",
    )
    samples = []
    groups = defaultdict(list)
    for c in cases:
        seq = parse(by[c.id].outputs["message"].data["content"])
        a = c.targets["answer"].data
        scores = {k: 0.0 for k in keys}
        if seq is not None:
            try:
                scores = (
                    corrected_score(
                        get_final_score, a["sequence"], seq, a["dependency"]
                    )
                    if protocol != "upstream-v1"
                    else get_final_score(a["sequence"], seq, dependency=a["dependency"])
                )
            except (KeyError, TypeError, ValueError, IndexError):
                pass
        samples.append({"case_id": c.id, "scores": scores, "parsed": seq is not None})
        groups[c.metadata["dimension"]].append(scores)
    metrics = {k: sum(s["scores"][k] for s in samples) / len(samples) for k in keys}
    for d, values in groups.items():
        for k in keys:
            metrics[d + "." + k] = sum(s[k] for s in values) / len(values)
    if all(d in groups for d in DIMS):
        for k in keys:
            metrics["dimension_macro." + k] = sum(
                metrics[d + "." + k] for d in DIMS
            ) / len(DIMS)
    return EvaluationResult(
        metrics=metrics,
        samples=tuple(samples),
        metadata={
            "track": "static-vlm-planning",
            "partial_dataset": result_selection(cases).get(
                "partial_dataset", len(cases) < 4500
            ),
            "selection": result_selection(cases),
            "scoring_protocol": protocol,
        },
    )
