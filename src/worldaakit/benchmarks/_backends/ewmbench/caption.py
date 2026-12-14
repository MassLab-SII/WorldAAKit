"""Official caption prompts and JSON parsing, with direct framework Role calls."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path

from worldaakit.io import write_json
from .qwen_judge import EWMCaptionJudge

SCORERS = {
    "caption_judge": (
        (EWMCaptionJudge, "frames", ('text',)),
    ),
}


def _functions(source):
    tree = ast.parse(Path(source).read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"prepare_prompt", "caption_reference"}]
    for node in functions:
        if node.name == "caption_reference":
            node.body = [statement for statement in node.body if not (
                isinstance(statement, ast.Assign)
                and isinstance(statement.targets[0], ast.Name)
                and statement.targets[0].id in {"model", "processor"})]
    return ast.Module(body=functions, type_ignores=[])


def adapt(source, destination):
    """The native metric consumes captions already produced through the Role."""
    del source
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    destination.write_text(
        "from pathlib import Path\n\n"
        "def caption_reference(model_name, model_path, video_folder_root, save_path, **kwargs):\n"
        "    path = Path(save_path) / f'{model_name}_caption_responses.json'\n"
        "    if not path.is_file():\n"
        "        raise FileNotFoundError(f'captions must be prepared before scoring: {path}')\n",
        encoding="utf-8",
    )


def finalize(payload):
    """Run the upstream parser and sample-ID construction in the benchmark Runtime."""
    import json_repair

    namespace = {
        "os": os, "json": json, "json_repair": json_repair,
        "model": None, "processor": None, "tqdm": lambda items: items,
        "load_dimension_info": lambda *args, **kwargs: payload["folders"],
        "inference": lambda model, processor, folder, prompt: payload["responses"][folder],
    }
    exec(compile(_functions(payload["source"]), payload["source"], "exec"), namespace)
    namespace["caption_reference"](payload["model_name"], None, None, payload["save_path"])
    return str(Path(payload["save_path"]) / f'{payload["model_name"]}_caption_responses.json')


def evaluate(benchmark, context, official, cases):
    source = benchmark._repo() / "EWMBench/caption.py"
    namespace = {}
    functions = _functions(source)
    functions.body = [node for node in functions.body if node.name == "prepare_prompt"]
    exec(compile(functions, str(source), "exec"), namespace)
    generated = [
        official / f"{benchmark.dataset_name}_dataset" / str(case.metadata["task"])
        / str(case.metadata["episode"]) / str(case.metadata["trial"]) / "video"
        for case in cases
    ]
    references = sorted({
        official / "gt_dataset" / str(case.metadata["task"]) / str(case.metadata["episode"]) / "video"
        for case in cases
    })
    judge = benchmark.judges["caption_judge"]
    for model_name, folders in ((benchmark.dataset_name, generated), ("gt", references)):
        batch = [{
            "frames": sorted(path for path in folder.iterdir()
                             if path.suffix.lower() in {".png", ".jpg", ".jpeg"}),
            "prompt": namespace["prepare_prompt"](str(folder)),
            "system": "You are a helpful assistant in analyzing videos.",
        } for folder in folders]
        answers = judge.invoke_many(batch, parameters={
            "max_tokens": 2048, "total_pixels": 20480 * 28 * 28, "min_pixels": 16 * 28 * 28,
        })
        replies = {str(folder): answer.outputs["text"].data
                   for folder, answer in zip(folders, answers, strict=True)}
        write_json(official / "output" / f"{model_name}_caption_raw.json", replies)
        context.call(finalize, {
            "source": str(source), "model_name": model_name,
            "folders": [str(folder) for folder in folders],
            "responses": replies, "save_path": str(official / "output"),
        }, runtime=benchmark.runtime_id, name=f"ewmbench-{model_name}-caption-json")
