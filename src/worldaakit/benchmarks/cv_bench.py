from worldaakit.options import Option
from worldaakit.runtime import cache_root
from ._backends.cv_bench.data import attach_images, read_questions, release_files
from ._shared.manifest import ManifestBenchmark
from ._shared.choice_scoring import SCORE_PROTOCOLS
from ._shared.prompts import option_text


class CvBench(ManifestBenchmark):
    massworld_entry = "CV-Bench"
    tags = ("T1",)
    id = "cv-bench"
    name = "cv-bench"
    test_group = "source"
    options = {
        "data": Option(path=True, default="$WORLDAAKIT_DATA/cv-bench"),
        "choice_score_protocol": Option(
            str, default="explicit_final_choice_v2", choices=SCORE_PROTOCOLS, scope="evaluate"
        ),
    }

    def _raw_files(self):
        root = self.path("data")
        if (root / "configs/benchmark.json").is_file():
            return {}
        return release_files(root, self.option("split") or "test")

    def case_requirements(self):
        files = self._raw_files()
        if files:
            return {"paths": list(map(str, files.values())), "imports": ["pyarrow", "PIL"]}
        return super().case_requirements()

    def case_files(self):
        return self._raw_files() or super().case_files()

    def cases(self, context):
        files = self._raw_files()
        if not files:
            yield from super().cases(context)
            return
        questions, answers = read_questions(files)
        questions, selection = self.select_questions(questions)
        work = context.state_dir("cv-bench") if context else cache_root(self.options) / "cv-bench"
        attach_images(questions, files, work)
        yield from self.question_cases(
            questions, answers, {}, selection, work, self.option("split") or "test", "short_answer"
        )

    def benchmark_prompt(self, question):
        text = question["question"]
        if question["options"]:
            text += "\n" + option_text(question["options"])
        return text + "\nAnswer with the option letter directly."

    @staticmethod
    def score(questions, answers, predictions, options):
        from ._backends.cv_bench.scoring import score

        return score(questions, answers, predictions, options)
