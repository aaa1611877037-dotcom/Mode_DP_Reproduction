import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from validate_group_knee_independent import main


class IndependentKneeTest(unittest.TestCase):
    def test_rejects_search_seed_reuse_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            search = root / "search"
            search.mkdir()
            (search / "config.json").write_text(json.dumps({"evaluation_seeds_resolved": [42, 52, 62]}), encoding="utf-8")
            (search / "summary.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
            output = root / "output"
            with patch.object(sys, "argv", ["verify", "--search-dir", str(search), "--output-dir", str(output), "--seeds", "42", "72"]):
                with self.assertRaisesRegex(ValueError, "disjoint"):
                    main()
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
