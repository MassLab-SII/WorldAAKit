from worldaakit.protocols import CHAT
from worldaakit.options import Option
from ._shared.manifest import ManifestBenchmark
from ._shared.prompts import CHOICE
from ._backends.mmsi_bench.mmsi_utils import SCORE_PROTOCOLS


class MmsiBench(ManifestBenchmark):
    protocol = CHAT.flags("image", "multi_image", "interleaved")
    outputs = {"message": CHAT.outputs["message"]}
    massworld_entry = "MMSI-Bench"
    tags = ("T1",)
    id = "mmsi-bench"
    name = "mmsi-bench"
    options = {
        "data": Option(path=True, default="$WORLDAAKIT_DATA/mmsi-bench"),
        "mmsi_score_protocol": Option(str, default="author_regex_v2", choices=SCORE_PROTOCOLS, scope="evaluate"),
    }

    def instruction(self, question, protocol):
        return CHOICE

    def benchmark_prompt(self, question):
        return (
            question["question"]
            + "\nAnswer with the option's letter from the given choices directly. Enclose the option's letter within ``."
        )

    @staticmethod
    def score(questions, answers, predictions, options):
        from ._backends.mmsi_bench.scoring import score

        return score(questions, answers, predictions, options)
