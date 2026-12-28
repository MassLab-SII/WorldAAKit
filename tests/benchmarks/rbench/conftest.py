import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from worldaakit.benchmarks._backends.rbench import official
from worldaakit.benchmarks.rbench import RBenchI2V
from worldaakit.context import state_dir

TASK_SCRIPT = '''
import csv, json, os
AutoProcessor = AutoModelForImageTextToText = None
class Video_preprocess:
    def convert_video_to_grid(self, video_path, num_image=6):
        out = os.path.join(os.path.dirname(video_path), f"image_grid_{num_image}frame")
        os.makedirs(out, exist_ok=True)
        for v in sorted(os.listdir(video_path)):
            open(os.path.join(out, v.split(".")[0] + ".jpg"), "w").write("grid")
        return out
def run_qwen_local():
    AutoProcessor.from_pretrained(args.qwen_model_path); AutoModelForImageTextToText.from_pretrained(args.qwen_model_path)
    prompts = json.load(open(args.read_prompt_file))
    os.makedirs(args.output_path, exist_ok=True)
    with open(os.path.join(args.output_path, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "score", "prompt", "details"]); w.writeheader()
        for grid in sorted(os.listdir(args.image_grid_path)):
            row = prompts[int(grid[:4]) - 1]
            w.writerow({"name": row["name"], "score": 3, "prompt": row["prompt"], "details": "{}"})
'''
EMBODIMENT_SCRIPT = '''
import csv, json, os
AutoProcessor = AutoModelForImageTextToText = None
STABILITY = {stability}
class Video_preprocess:
    def convert_video_to_grid(self, video_path, num_image=6):
        out = os.path.join(os.path.dirname(video_path), "image_grid_2frame" if STABILITY else f"image_grid_{{num_image}}frame")
        os.makedirs(out, exist_ok=True)
        for v in sorted(os.listdir(video_path)):
            open(os.path.join(out, v.split(".")[0] + (".jpeg" if STABILITY else ".jpg")), "w").write("grid")
        return out
def main():
    AutoModelForImageTextToText.from_pretrained(args.qwen_model_path)
    prompts = json.load(open(args.read_prompt_file))
    os.makedirs(args.output_path, exist_ok=True)
    with open(os.path.join(args.output_path, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "score", "option", "prompt"]); w.writeheader()
        for grid in sorted(os.listdir(args.image_grid_path)):
            row = prompts[int(grid[:4]) - 1]
            w.writerow({{"name": grid if STABILITY else row["name"], "score": 9 if STABILITY else 4,
                        "option": "A, B" if STABILITY else "", "prompt": row["prompt"]}})
'''
MOTION_SCRIPTS = {
    "4_create_meta_info.py": '''
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("-v"); p.add_argument("-i"); p.add_argument("-o"); a = p.parse_args()
rows = [{"index": r["name"], "filepath": os.path.join(a.v, r["name"] + ".mp4")} for r in json.load(open(a.i))
        if os.path.exists(os.path.join(a.v, r["name"] + ".mp4"))]
os.makedirs(os.path.dirname(a.o), exist_ok=True); json.dump(rows, open(a.o, "w"))
''',
    "5_motion_amplitude.py": '''
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--meta_info_path"); a, _ = p.parse_known_args()
assert os.path.isdir("pkgs") and os.path.isdir("checkpoints")
rows = json.load(open(a.meta_info_path)); [r.update(perceptible_amplitude_robotic_manipulator=0.5) for r in rows]
json.dump(rows, open(a.meta_info_path, "w"))
''',
    "6_motion_smoothness.py": '''
import argparse, json
p = argparse.ArgumentParser(); p.add_argument("--meta_info_path"); a, _ = p.parse_known_args()
rows = json.load(open(a.meta_info_path)); [r.update(motion_smoothness_score=0.9) for r in rows]
json.dump(rows, open(a.meta_info_path, "w"))
''',
    "7_motion_total_score.py": "print('total')\n",
}
SUMMARIZE = '''
import argparse, csv, json, os
p = argparse.ArgumentParser()
for name in ("--i2v_model_name", "--robot_type", "--qwen_eval_name"): p.add_argument(name)
a = p.parse_args()
root = os.path.join("results/4_embodiments", a.i2v_model_name, a.robot_type)
names = sorted(r["index"] for r in json.load(open(os.path.join(root, "motion/results.json"))))
for metric in ("1_robot_subject_stability", "2_physical_plausibility", "3_task_adherence_consistency"):
    staged = {r["name"] for r in csv.DictReader(open(os.path.join(root, "VQA", a.qwen_eval_name, metric, "results.csv")))}
    assert {os.path.splitext(n)[0] for n in staged} == set(names), metric
cols = ["name", "PSS", "TAC", "RSS", "MS", "MA", "Task_Completion", "Visual_Quality"]
with open(os.path.join(root, "score_summary_penalized_qwen.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(cols)
    for n in names + ["MEAN"]:
        w.writerow([n, 0.75, 0.75, 0.5, 0.9, 0.5, 0.75, 0.25])
'''


def release(root):
    """A fake RBench release: the official counts per group, one shared image."""
    (root / "imgs").mkdir(parents=True)
    (root / "imgs/frame.png").write_bytes(b"frame")
    (root / "prompts").mkdir()
    for group, count in official.GROUP_COUNTS.items():
        rows = [{"name": f"{group}_{i:03d}".replace("-", "_"), "image_path": "frame.png", "prompt": f"short {i}",
                 "prompt detailed": f"detailed {group} {i}", "robotic manipulator": "arm",
                 "manipulated object": "cube", "view": "front"} for i in range(count)]
        (root / "prompts" / f"{group}_prompts.json").write_text(json.dumps(rows))
    return root


def upstream(root):
    """Stand-ins of the pinned ReVidgen scripts at their upstream paths."""
    (root / "eval/5_tasks").mkdir(parents=True, exist_ok=True)
    for task in official.TASKS:
        (root / "eval/5_tasks" / f"{task}.py").write_text(TASK_SCRIPT)
    embodiments = root / "eval/4_embodiments"
    embodiments.mkdir(parents=True)
    for metric in official.EMBODIMENT_METRICS:
        (embodiments / f"{metric}.py").write_text(EMBODIMENT_SCRIPT.format(stability=metric == official.STABILITY))
    for name, text in MOTION_SCRIPTS.items():
        (embodiments / name).write_text(text)
    (embodiments / "8_summarize_robot_results.py").write_text(SUMMARIZE)
    (root / "pkgs").mkdir()
    return root


@pytest.fixture
def bench(tmp_path):
    data, repo = release(tmp_path / "rbench"), upstream(tmp_path / "revidgen")
    calls = []

    def call(target, payload, **kwargs):
        calls.append((target.__name__, kwargs["runtime"]))
        return target(payload)

    def context(name):
        run = tmp_path / name
        run.mkdir()
        return SimpleNamespace(run_dir=run, reuse_results=True, call=call,
                               state_dir=lambda key: state_dir(tmp_path / ".state", key))

    torch = ModuleType("torch")
    torch.__version__ = "2.x"
    torch.manual_seed = lambda seed: None
    torch.cuda = SimpleNamespace(device_count=lambda: 1)
    model = SimpleNamespace(eval=lambda: None, generation_config=SimpleNamespace(to_dict=lambda: {"do_sample": False}),
                            hf_device_map={"": 0})
    transformers = ModuleType("transformers")
    transformers.__version__ = "4.x"
    transformers.AutoProcessor = SimpleNamespace(from_pretrained=lambda *a, **k: "processor")
    transformers.AutoModelForImageTextToText = SimpleNamespace(from_pretrained=lambda *a, **k: model)
    with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
            patch.object(RBenchI2V, "source_path", lambda self, name: repo):
        yield SimpleNamespace(data=data, repo=repo, root=tmp_path, context=context, calls=calls)
