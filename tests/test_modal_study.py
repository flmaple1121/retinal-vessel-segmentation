"""Test the two-stage coordinator without using credentials or scheduling GPUs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import modal_experiments as runner
from vessels.study import job_id, jobs


class OrchestrationTests(TestCase):
    def test_batch_override_is_benchmark_only(self):
        with (
            patch.object(runner, "coordinate") as coordinator,
            patch.object(runner, "benchmark_run") as benchmark,
        ):
            for args in (
                {"full": True, "benchmark_batch": 8},
                {"benchmark": True, "benchmark_batch": 0},
            ):
                with self.assertRaises(ValueError):
                    runner.main(**args)
            coordinator.remote.assert_not_called()
            benchmark.remote.assert_not_called()

    def test_completed_and_partial_runs(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(runner, "ROOT", Path(tmp)),
            patch.object(runner, "DATA", Path(tmp)),
            patch.object(runner, "volume"),
            patch.object(runner, "worker") as worker,
        ):
            (Path(tmp) / "reference.json").write_text("{}")
            calls = []

            def mapped(todo, order_outputs):
                self.assertFalse(order_outputs)
                calls.append(len(todo))
                for job, smoke, match, first_seed_only in reversed(todo):
                    if first_seed_only:
                        self.assertEqual(job[2], 42)
                    out = runner.run_root(smoke) / job_id(job)
                    if first_seed_only and match is not None:
                        out /= "seed42-evaluation"
                    out.mkdir(parents=True, exist_ok=True)
                    if match is None:
                        record = {
                            "job": job_id(job),
                            "grid": [0.5],
                            "threshold": 0.5,
                            "precision": [0.8],
                            "dice_curve": [0.7],
                        }
                        stage = "training"
                    else:
                        self.assertEqual(match["target"], 0.8)
                        record = {"job": job_id(job), **match}
                        stage = "evaluation"
                    (out / f"{stage}.json").write_text(json.dumps(record))
                    yield record

            worker.starmap.side_effect = mapped
            runner.coordinate.local(False, True)
            self.assertEqual(calls, [8, 8])
            runner.coordinate.local(False, True)
            self.assertEqual(calls, [8, 8])
            calls.clear()
            runner.coordinate.local(False)
            self.assertEqual(calls, [16, 24])
            runner.coordinate.local(False)
            self.assertEqual(calls, [16, 24])
            (
                runner.run_root(False) / job_id(jobs(False)[0]) / "evaluation.json"
            ).unlink()
            runner.coordinate.local(False)
            self.assertEqual(calls, [16, 24, 1])
            self.assertNotEqual(runner.run_root(False), runner.run_root(True))
