from worldaakit.protocols import CHAT
from worldaakit.options import Option
from ._shared.manifest import ManifestBenchmark
from ._shared.prompts import option_text
from ._backends.vsi_bench.vsi_scoring import SCORE_PROTOCOLS


class VsiBench(ManifestBenchmark):
    protocol = CHAT.flags("video", "interleaved", "frame_labels")
    outputs = {"message": CHAT.outputs["message"]}
    massworld_entry = "VSI-Bench"
    tags = ("T1",)
    id = "vsi-bench"
    name = "vsi-bench"
    test_group = "question_type"
    options = {
        "data": Option(path=True, default="$WORLDAAKIT_DATA/vsi-bench"),
        "vsi_score_protocol": Option(
            str, default="nvidia_source_10pt_le", choices=tuple(SCORE_PROTOCOLS), scope="evaluate"
        ),
    }

    def benchmark_prompt(self, question):
        text = "These are frames of a video.\n" + question["question"]
        if question["options"]:
            return (
                text
                + "\n"
                + option_text(question["options"])
                + "\nAnswer with the option's letter from the given choices directly."
            )
        return text + "\nAnswer briefly and directly in one float number."

    @staticmethod
    def score(questions, answers, predictions, options):
        from ._backends.vsi_bench.scoring import score

        return score(questions, answers, predictions, options)
