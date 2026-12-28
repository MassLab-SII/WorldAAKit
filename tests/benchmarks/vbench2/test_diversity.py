from __future__ import annotations

import ast
import unittest
from unittest.mock import patch

from repo_paths import PACKAGE


class DiversityTest(unittest.TestCase):
    def test_diversity_gram_precomputation_preserves_official_loss(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional torch is unavailable")

        path = PACKAGE / "benchmarks/_backends/vbench2/_vendor/diversity.py"
        functions = [
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.FunctionDef)
            and n.name in {"gram_matrix", "content_loss", "style_loss", "evaluate"}
        ]
        ns = {"torch": torch}
        exec(
            compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), ns
        )
        generator = torch.Generator().manual_seed(42)
        style = [
            [torch.rand((3, c, 4, 4), generator=generator) for c in (2, 3, 4, 5, 6)]
            for _ in range(3)
        ]
        content = [torch.rand((3, 7, 2, 2), generator=generator) for _ in range(3)]
        grams = [[ns["gram_matrix"](layer) for layer in video] for video in style]
        expected_style = (
            sum(
                torch.mean(
                    torch.abs(
                        ns["gram_matrix"](style[i][k]) - ns["gram_matrix"](style[j][k])
                    )
                )
                for i in range(3)
                for j in range(i + 1, 3)
                for k in range(5)
            )
            / 15
        )
        expected_content = (
            sum(
                torch.mean(torch.abs(content[i] - content[j]))
                for i in range(3)
                for j in range(i + 1, 3)
            )
            / 3
        )
        torch.testing.assert_close(
            ns["evaluate"](grams, content)[2],
            (expected_content + 1000 * expected_style) / 2 / 17.712,
        )

    def diversity_functions(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional torch is unavailable")
        path = PACKAGE / "benchmarks/_backends/vbench2/_vendor/diversity.py"
        names = {"align_temporal_features", "content_loss", "style_loss", "evaluate", "Diversity"}
        functions = [node for node in ast.parse(path.read_text()).body
                     if isinstance(node, ast.FunctionDef) and node.name in names]
        namespace = {"torch": torch, "tqdm": lambda values: values}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
        return torch, namespace

    def test_diversity_aligns_121_and_241_frames_over_the_full_video(self):
        torch, functions = self.diversity_functions()
        counts = [121, 241, 181]
        generator = torch.Generator().manual_seed(42)
        content = [torch.rand((n, 2, 2, 2), generator=generator) for n in counts]
        style = [[torch.rand((n, 2, 2), generator=generator) for _ in range(5)] for n in counts]
        with self.assertRaises(RuntimeError):
            functions["evaluate"](style, content)
        aligned_style, aligned_content, record = functions["align_temporal_features"](style, content)
        self.assertEqual(record, {
            "method": "uniform_to_shortest", "target_frames": 121,
            "original_frame_counts": counts,
        })
        expected_content, expected_style = [], []
        for i, n in enumerate(counts):
            indices = torch.linspace(0, n - 1, 121).round().long()
            expected_content.append(content[i][indices])
            expected_style.append([layer[indices] for layer in style[i]])
            torch.testing.assert_close(aligned_content[i], expected_content[i])
            torch.testing.assert_close(aligned_content[i][-1], content[i][-1])
            for actual, expected in zip(aligned_style[i], expected_style[i]):
                torch.testing.assert_close(actual, expected)
        # The original pairwise metric sees the same explicitly sampled tensors.
        for actual, expected in zip(
            functions["evaluate"](aligned_style, aligned_content),
            functions["evaluate"](expected_style, expected_content),
        ):
            torch.testing.assert_close(actual, expected)
        self.assertEqual([item.shape[0] for item in content], counts)

    def test_diversity_equal_lengths_keep_all_features_and_zero_frames_fail(self):
        torch, functions = self.diversity_functions()
        content = [torch.ones(3, 2, 2, 2), torch.zeros(3, 2, 2, 2)]
        style = [[torch.ones(3, 2, 2) * i for _ in range(5)] for i in range(2)]
        aligned_style, aligned_content, record = functions["align_temporal_features"](style, content)
        self.assertIs(aligned_style, style)
        self.assertIs(aligned_content, content)
        self.assertIsNone(record)
        with self.assertRaisesRegex(ValueError, "decoded frame"):
            functions["align_temporal_features"](style, [torch.empty(0, 2, 2, 2), content[0]])

    def test_diversity_variable_length_group_emits_alignment_provenance(self):
        torch, functions = self.diversity_functions()
        paths = [f"video-{i}.mp4" for i in range(20)]
        counts = [121 if i % 2 else 241 for i in range(20)]
        frames = {
            path: list((torch.arange(n, dtype=torch.float32) / n).reshape(n, 1, 1, 1).split(1))
            for path, n in zip(paths, counts)
        }
        functions["get_frames"] = lambda path: frames[path]

        def model(batch):
            return [batch * (i + 1) for i in range(6)]

        with patch.object(torch.cuda, "empty_cache"):
            score, rows = functions["Diversity"]([{"video_list": paths}], model, "cpu")
        self.assertEqual(len(rows), 1)
        self.assertTrue(torch.isfinite(score))
        self.assertGreaterEqual(rows[0]["video_results"], 0)
        self.assertLessEqual(rows[0]["video_results"], 1)
        self.assertEqual(rows[0]["temporal_alignment"], {
            "method": "uniform_to_shortest", "target_frames": 121,
            "original_frame_counts": counts, "video_paths": paths,
        })
