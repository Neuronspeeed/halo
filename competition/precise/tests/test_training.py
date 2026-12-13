"""Black-box checks for the portable Precise training generator."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from hashlib import sha256
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "training"
FROZEN = "eecc3c09f4c34656bc1e07199d15c55505813aaa3526ffbc0984e651c52de481"


class TrainingTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.scripts = self.root / "scripts"
        self.scripts.mkdir()
        for source in SOURCE.glob("*.py"):
            shutil.copyfile(source, self.scripts / source.name)
        self.data = self.root / "train.jsonl"

    def run_generator(self, *args):
        # No site packages, bytecode, original checkout or inherited Python search path.
        return subprocess.run(
            [sys.executable, "-B", "-E", "-S", "scripts/generate.py", *args],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_isolated_rebuild_and_check(self):
        result = self.run_generator("--out", self.data)
        self.assertEqual(result.returncode, 0, result.stderr)
        raw = self.data.read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), FROZEN)
        self.assertEqual(len(raw.splitlines()), 1728)
        checked = self.run_generator("--check", self.data)
        self.assertEqual(checked.returncode, 0, checked.stderr)

    def test_module_rebuild_matches_frozen_stream(self):
        result = subprocess.run(
            [sys.executable, "-B", "-E", "-S", "-m", "scripts.generate", "--out", self.data],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sha256(self.data.read_bytes()).hexdigest(), FROZEN)

    def test_each_schedule_has_three_answers_and_one_abstention(self):
        result = self.run_generator("--out", self.data)
        self.assertEqual(result.returncode, 0, result.stderr)
        schedules = {}
        for line in self.data.read_bytes().splitlines():
            user, assistant = json.loads(line)["messages"][-2:]
            self.assertEqual((user["role"], assistant["role"]), ("user", "assistant"))
            text, request = user["content"].rsplit("\n", 1)
            questions = schedules.setdefault(text, {})
            self.assertNotIn(request, questions)
            reply = json.loads(assistant["content"])
            decision = questions[request] = reply.pop("decision")
            self.assertEqual(set(reply), {"answer", "revision", "section"})
            if decision == "answer":
                for value in reply.values():
                    self.assertIsInstance(value, str)
                    self.assertIn(value, text)
            else:
                self.assertTrue(all(v is None for v in reply.values()))
        self.assertEqual(len(schedules), 432)
        for questions in schedules.values():
            self.assertEqual(Counter(questions.values()), {"answer": 3, "abstain": 1})

    def test_existing_file_survives_write_and_failed_check(self):
        self.data.write_bytes(b"partial")
        for action in ("--out", "--check"):
            with self.subTest(action=action):
                result = self.run_generator(action, self.data)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.data.read_bytes(), b"partial")

    def test_check_does_not_create_missing_input(self):
        result = self.run_generator("--check", self.data)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.data.exists())

    def test_generator_drift_fails_before_output(self):
        # Substitute a broken builder in the isolated copy.
        (self.scripts / "schedules.py").write_text("def training_bytes(): return b'drift'\n")
        result = self.run_generator("--out", self.data)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("frozen training stream", result.stderr)
        self.assertFalse(self.data.exists())


if __name__ == "__main__":
    unittest.main()
