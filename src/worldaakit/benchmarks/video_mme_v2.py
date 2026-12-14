from dataclasses import replace

from worldaakit.protocols import CHAT
from worldaakit.options import Option
from ._shared.manifest import ManifestBenchmark


class VideoMmeV2(ManifestBenchmark):
    protocol = CHAT.flags("video", "interleaved", "frame_labels")
    outputs = {"message": CHAT.outputs["message"]}
    massworld_entry = "Video-MME-v2"
    tags = ("T1",)
    id = "video-mme-v2"
    name = "video-mme-v2"
    sampling_unit = "video"
    scoring_file = "data/source/test.parquet"
    runtime = replace(ManifestBenchmark.runtime, imports=("pandas",))
    options = {"data": Option(path=True, default="$WORLDAAKIT_DATA/video-mme-v2")}

    @staticmethod
    def unit_key(question):
        return question["metadata"]["video_id"]

    def test_questions(self, questions, limit):
        if limit is None:
            return questions
        selected_ids = set()
        for question in questions:
            selected_ids.add(self.unit_key(question))
            if len(selected_ids) >= max(1, limit // 4):
                break
        return [question for question in questions if self.unit_key(question) in selected_ids]

    def scoring_records(self, path):
        import pyarrow.parquet as pq

        rows = pq.read_table(path).to_pylist()
        return {str(row["question_id"]): row for row in rows}

    def case_requirements(self):
        return {**super().case_requirements(), "imports": ["pyarrow"]}

    @staticmethod
    def score(questions, answers, predictions, options):
        from ._backends.video_mme_v2.scoring import score

        return score(questions, answers, predictions, options)

    available_selections = ("full", "canary", "pilot")

    def select_preset(self, questions):
        if self.option("selection") == "full":
            return questions
        from ._backends.video_mme_v2.sampling import preset

        return preset(questions, self.option("selection"))
