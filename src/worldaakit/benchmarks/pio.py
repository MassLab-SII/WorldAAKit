from dataclasses import replace

from worldaakit.options import Option
from ._shared.manifest import ManifestBenchmark
from ._backends.pio.geometry import declared_bbox_answer


class Pio(ManifestBenchmark):
    massworld_entry = "PIO（S1/S2 视觉定位）"
    tags = ("T1",)
    id = "pio"
    name = "pio"
    test_group = "s1_or_s2"
    runtime = replace(ManifestBenchmark.runtime, imports=("numpy",))
    options = {
        "data": Option(path=True, default="$WORLDAAKIT_DATA/pio"),
        "bbox_output_space": Option(str, default="per_axis_1000"),
    }

    def __init__(self, options=None):
        super().__init__(options)
        spaces = ("per_axis_1000", "normalized", "pixels")
        space = self.option("bbox_output_space")
        if space not in spaces:
            raise ValueError(f"{self.id}: bbox_output_space must be one of {spaces}, got {space!r}")

    def instruction(self, question, protocol):
        if protocol != "normalized_bbox":
            return super().instruction(question, protocol)
        if self.option("bbox_output_space") == "per_axis_1000":
            return (
                "Locate exactly one target bounding box. Coordinates use the top-left origin "
                'with each axis normalized to 0-1000. Return only JSON: [{"bbox_2d": [x1,y1,x2,y2]}].'
            )
        return "Return only a JSON array [x1,y1,x2,y2] for the target bounding box in coordinates normalized to [0,1]."

    def prediction_value(self, text, question):
        metadata = question["metadata"]
        try:
            return declared_bbox_answer(
                text, self.option("bbox_output_space"), metadata["width"], metadata["height"]
            )
        except ValueError:
            return None

    @staticmethod
    def score(questions, answers, predictions, options):
        from ._backends.pio.scoring import score

        return score(questions, answers, predictions, options)
