import json

from worldaakit.options import Option
from worldaakit.protocols import CHAT
from ._shared.manifest import ManifestBenchmark
from ._shared.prompts import CHOICE


class PhysBench(ManifestBenchmark):
    protocol = CHAT.flags("image", "multi_image", "video", "interleaved", "frame_labels")
    outputs = {"message": CHAT.outputs["message"]}
    massworld_entry = "PhysBench"
    tags = ("T1",)
    id = "physbench"
    name = "PhysBench"
    test_group = "mode"
    scoring_file = "data/source/answers.json"
    options = {"data": Option(path=True, default="$WORLDAAKIT_DATA/physbench")}

    def scoring_records(self, path):
        rows = json.loads(path.read_text())
        return {str(row["idx"]): row for row in rows}

    def instruction(self, question, protocol):
        return CHOICE

    @staticmethod
    def score(questions, answers, predictions, options):
        from ._backends.physbench.scoring import score

        return score(questions, answers, predictions, options)
