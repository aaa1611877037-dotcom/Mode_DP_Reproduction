from pathlib import Path
import tempfile
import unittest

from run_retrain_multiseed import verify_compatible


class RetrainCompatibilityTest(unittest.TestCase):
    def test_requires_matching_protocol_and_complete_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "best.pth"
            checkpoint.touch()
            config = {"retrain_seed": 72, "parent_sha256": "parent", "source_checkpoint_sha256": "source",
                      "selected_knee": "candidate", "epochs": 200, "learning_rate": 0.0001,
                      "optimizer": "SGD", "batchnorm": "update", "data": "train/val",
                      "best_policy": "val", "scope": "pilot"}
            reference = {"status": "complete", "completed_epochs": 200, "config": config,
                         "best_final_checkpoint": str(checkpoint)}
            candidate = {**reference, "config": {**config, "retrain_seed": 82}}
            verify_compatible(reference, candidate, 82)
            with self.assertRaisesRegex(ValueError, "learning_rate"):
                verify_compatible(reference, {**candidate, "config": {**candidate["config"], "learning_rate": 0.01}}, 82)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                verify_compatible(reference, {**candidate, "status": "running"}, 82)


if __name__ == "__main__":
    unittest.main()
