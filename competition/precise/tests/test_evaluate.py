"""Check both public model selections without downloading weights."""

import io
import unittest
from unittest.mock import patch

from competition.precise.evaluate import command, main
from judge import __main__ as judge
from judge.artifacts import BASE


class PublicCommandTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {
            "finetune": {"checkpoint": "owner/model", "eval_data": "owner/panel"},
            "extra": {"adapter_revision": "a" * 40, "eval_revision": "b" * 40},
        }

    def test_judge_accepts_both_arms(self):
        for arm in ("base", BASE, "precise", "owner/model"):
            with self.subTest(arm=arm):
                argv = command(self.manifest, arm)
                self.assertEqual(argv[1:4], ["-B", "-m", "judge"])
                with patch("sys.argv", argv[3:]), patch.object(judge, "run") as run:
                    judge.main()
                run.assert_called_once()
                args = run.call_args.args[0]
                judge.validate_options(args)
                self.assertEqual((args.suite, args.data_id, args.data_revision), ("fresh", "owner/panel", "b" * 40))
                if arm in ("base", BASE):
                    self.assertEqual((args.model, args.adapter_revision), ("base", None))
                else:
                    self.assertEqual((args.model, args.adapter_revision), ("owner/model", "a" * 40))

    def test_missing_or_mutable_pins_fail(self):
        for key in ("eval_revision", "adapter_revision"):
            for value in ("", "main", "abc123", 123, None):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    command({**self.manifest, "extra": {**self.manifest["extra"], key: value}}, "precise")

    def test_base_needs_no_adapter(self):
        self.manifest["finetune"].pop("checkpoint")
        self.manifest["extra"].pop("adapter_revision")
        self.assertEqual(command(self.manifest, BASE)[-2:], ["--model", "base"])

    def test_invalid_manifest_stops_before_judge(self):
        for text in ("", "extra: [", "finetune: []", "finetune: {eval_data: a/b}\nextra: {eval_revision: 123}"):
            with (
                self.subTest(text=text),
                patch("sys.argv", ["evaluate", "--model", "precise"]),
                patch("pathlib.Path.read_text", return_value=text),
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
                patch("subprocess.run") as run,
                self.assertRaises(SystemExit) as exc,
            ):
                main()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("error:", stderr.getvalue())
            run.assert_not_called()

    def test_unrelated_model_fails(self):
        with self.assertRaises(ValueError):
            command(self.manifest, "owner/other")
