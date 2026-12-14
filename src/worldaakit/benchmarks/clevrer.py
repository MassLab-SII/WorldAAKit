from worldaakit.protocols import CHAT
from worldaakit.options import Option
from ._shared.manifest import ManifestBenchmark


class Clevrer(ManifestBenchmark):
    protocol = CHAT.flags("video", "interleaved", "frame_labels")
    outputs = {"message": CHAT.outputs["message"]}
    massworld_entry = "CLEVRER"
    tags = ("T1",)
    id = "clevrer"
    name = "clevrer"
    sampling_unit = "scene"
    test_group = "question_type"
    options = {"data": Option(path=True, default="$WORLDAAKIT_DATA/clevrer")}

    @staticmethod
    def unit_key(question):
        return question["metadata"]["scene_index"]

    def instruction(self, question, protocol):
        if protocol == "choice_map_or_short_answer" and question["options"]:
            return (
                "For every choice, determine correct or wrong. Return only a JSON object "
                'mapping each choice ID (string) to "correct" or "wrong".'
            )
        return super().instruction(question, protocol)

    @staticmethod
    def score(questions, answers, predictions, options):
        from ._backends.clevrer.scoring import score

        return score(questions, answers, predictions, options)

    available_selections = ("full", "canary")

    def select_preset(self, questions):
        if self.option("selection") == "full":
            return questions
        from ._backends.clevrer.sampling import preset

        return preset(questions)
