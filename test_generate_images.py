"""Offline tests: no model, network or GPU needed."""

import contextlib
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest import mock

import generate_images as gen


class BuildJobsTest(unittest.TestCase):
    def test_full_plan_matches_the_notebook_ranges(self):
        jobs = gen.build_jobs(gen.CLASS_NAMES)
        for name in gen.CLASS_NAMES:
            count = sum(job.class_name == name for job in jobs)
            self.assertTrue(140 <= count <= 180, (name, count))
        for job in jobs:
            for side in (job.width, job.height):
                self.assertTrue(512 <= side <= 1024 and side % 8 == 0, side)
        self.assertEqual(len({job.file for job in jobs}), len(jobs))

    def test_seed_controls_the_plan(self):
        self.assertEqual(gen.build_jobs(["SUV"], 5, 1), gen.build_jobs(["SUV"], 5, 1))
        self.assertNotEqual(gen.build_jobs(["SUV"], 5, 1), gen.build_jobs(["SUV"], 5, 2))

    def test_class_plan_does_not_depend_on_other_classes(self):
        jobs = gen.build_jobs(["Bulldozer", "SUV"], 5)
        self.assertEqual(jobs[5:], gen.build_jobs(["SUV"], 5))

    def test_prompt_uses_readable_class_name(self):
        for job in gen.build_jobs(["Military_Tank"], 10):
            self.assertTrue(job.prompt.startswith("Military Tank "))


class CommandLineTest(unittest.TestCase):
    def test_plan_prints_json_lines(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            gen.main(["--plan", "--classes", "SUV", "--images-per-class", "3"])
        self.assertEqual(len([json.loads(line) for line in out.getvalue().splitlines()]), 3)

    def test_existing_dataset_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "Test").mkdir()
            with self.assertRaises(SystemExit):
                gen.main(["--output", folder])

    def test_dataset_created_while_the_model_loads_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            metadata = Path(folder) / "metadata.jsonl"

            def other_run_starts(*args):
                metadata.write_text("other run", encoding="utf-8")

            with mock.patch.object(gen, "load_pipeline", side_effect=other_run_starts):
                with mock.patch.object(gen, "generate") as generate:
                    with self.assertRaises(SystemExit):
                        gen.main(["--output", folder])
            generate.assert_not_called()
            self.assertEqual(metadata.read_text(encoding="utf-8"), "other run")

    def test_only_one_concurrent_run_claims_the_output(self):
        runs = 8
        barrier = Barrier(runs)

        def claim(folder):
            barrier.wait()
            try:
                gen.claim_output(Path(folder)).close()
                return True
            except SystemExit:
                return False

        with tempfile.TemporaryDirectory() as folder:
            with ThreadPoolExecutor(runs) as pool:
                results = list(pool.map(claim, [folder] * runs))
        self.assertEqual(results.count(True), 1)

    def test_duplicate_classes_are_rejected(self):
        error = io.StringIO()
        with contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
            gen.parse_args(["--classes", "SUV", "Bulldozer", "SUV"])
        self.assertIn("duplicates", error.getvalue())

    def test_invalid_arguments_are_rejected(self):
        for argv in (["--split", "../x"], ["--images-per-class", "0"], ["--classes", "Boat"]):
            with self.subTest(argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    gen.parse_args(argv)


if __name__ == "__main__":
    unittest.main()
