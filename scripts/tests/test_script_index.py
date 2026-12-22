import re
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]


class ScriptIndexTest(unittest.TestCase):
    def test_readme_lists_the_scripts_that_exist(self):
        listed = re.findall(r"^\| \[([^\]]+)\]", (SCRIPTS / "README.md").read_text(), re.M)
        present = [path.name for path in SCRIPTS.iterdir() if path.suffix in {".py", ".sh", ".el"}]
        self.assertEqual(sorted(listed), sorted(present))


if __name__ == "__main__":
    unittest.main()
