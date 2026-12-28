from worldaakit.options import Option
from ._shared.manifest import ManifestBenchmark
from ._shared.choice_scoring import SCORE_PROTOCOLS


class EmbspatialBench(ManifestBenchmark):
    massworld_entry = "EmbSpatial-Bench"
    tags = ("T1",)
    id = "embspatial-bench"
    name = "embspatial-bench"
    options = {
        "data": Option(path=True, default="$WORLDAAKIT_DATA/embspatial-bench"),
        "choice_score_protocol": Option(
            str, default="explicit_final_choice_v2", choices=SCORE_PROTOCOLS, scope="evaluate"
        ),
    }

    @staticmethod
    def score(questions, answers, predictions, options):
        from ._backends.embspatial_bench.scoring import score

        return score(questions, answers, predictions, options)
