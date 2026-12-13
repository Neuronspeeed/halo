"""Offline unit and end-to-end CLI tests. No network, model weights, torch or keys needed."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import __main__ as cli
from . import adapter, artifacts, gemma, scoring

ANSWER = {"decision": "answer", "answer": "Pale blue", "revision": "R4", "section": "S2"}
ABSENT = {"decision": "abstain", "answer": None, "revision": None, "section": None}


def fixture():
    return [
        {
            "id": str(i),
            "family_id": "doc",
            "case_type": str(i),
            "prompt_user": f"Card {i}",
            "gold": ANSWER if i != 3 else ABSENT,
        }
        for i in range(4)
    ]


class Matrix(list):
    @property
    def shape(self):
        return len(self), len(self[0])

    def tolist(self):
        return list(self)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            rows, cols = index
            return Matrix([row[cols] for row in self[rows]])
        return super().__getitem__(index)


class Batch(dict):
    def to(self, device):
        return self


class Tokenizer:
    all_special_ids = [0, 1, 50, 100, 101, 106]
    all_special_tokens = ["<pad>"]

    def apply_chat_template(self, messages, **options):
        if (
            messages[0] != {"role": "system", "content": gemma.TEMPORAL_THINKING_SYSTEM_PROMPT}
            or messages[1]["role"] != "user"
            or not options["enable_thinking"]
        ):
            raise AssertionError("prompt mismatch")
        return messages[1]["content"]

    def __call__(self, prompts, **options):
        if prompts != [f"Card {i}" for i in range(4)] or options["add_special_tokens"] or options["truncation"]:
            raise AssertionError("gold leakage or changed prompt")
        return Batch(
            input_ids=Matrix([[2, i + 120] for i in range(4)]),
            attention_mask=Matrix([[1, 1] for _ in prompts]),
        )

    def convert_tokens_to_ids(self, tokens):
        return [100, 101]

    def decode(self, ids, skip_special_tokens):
        return "".join(
            {
                310: "thought\nprivate",
                311: json.dumps(ANSWER),
                312: json.dumps(ABSENT),
                313: "prose",
            }[i]
            for i in ids
        )


class Model:
    config = SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=8192))
    device = 0

    def __init__(self, tuned):
        self.tuned = tuned
        self.calls = 0

    def generate(self, input_ids, attention_mask, generation_config):
        self.calls += 1
        if vars(generation_config) != gemma.DECODING:
            raise AssertionError("generation config")
        last = 312 if self.tuned or self.calls == 2 else 311
        return Matrix(
            [
                row + [100, 310, 101, answer, 106, 0]
                for row, answer in zip(input_ids, [311, 311, 311, last], strict=True)
            ]
        )


class JudgeTests(unittest.TestCase):
    def test_adapter_guards_survive_optimization(self):
        self.assertEqual(len(adapter.PROJECTIONS), 258)
        cfg = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=42))
        modules = {"model." + n: SimpleNamespace(layer_scalar=1) for n in adapter.LAYERS}
        modules.update({"model." + n: object() for n in adapter.PROJECTIONS})
        base = SimpleNamespace(config=cfg, named_modules=modules.items)
        adapter.validate_base(base)
        del modules["model.language_model.layers.0"]
        with self.assertRaisesRegex(ValueError, "layer_scalar"):
            adapter.validate_base(base)
        with patch.dict(sys.modules, torch=SimpleNamespace()):
            invalid = SimpleNamespace(active_adapter="default", named_modules=lambda: [])
            with self.assertRaisesRegex(ValueError, "258"):
                adapter.checked_modules(invalid)

    def test_strict_joint(self):
        rows = fixture()
        ans = json.dumps(ANSWER)
        visible = [
            ans,
            json.dumps(dict(ANSWER, answer="PALE   blue")),
            "```json\n" + ans + "\n```",
            json.dumps(ABSENT),
        ]
        metrics = scoring.score(rows, visible)
        self.assertEqual(metrics["complete_family"]["k"], 1)
        self.assertEqual(metrics["literal_joint"]["k"], 3)
        for malformed in (
            "prose " + ans,
            ans + " suffix",
            ans + ans,
            "[]",
            '{"decision":"answer",' + ans[1:],
            json.dumps(dict(ANSWER, reason=None)),
        ):
            metrics = scoring.score(rows, [malformed] + visible[1:])
            self.assertEqual(metrics["valid_schema"]["k"], 3)
            self.assertEqual(metrics["joint_exact_match"]["k"], 3)
            self.assertEqual(metrics["complete_family"]["k"], 0)
        wrong = json.dumps(dict(ANSWER, section="S9"))
        metrics = scoring.score(rows, [wrong] + visible[1:])
        self.assertEqual(metrics["exact_citation"]["k"], 2)
        self.assertEqual(metrics["answer_correctness"]["k"], 3)
        self.assertEqual(metrics["complete_family"]["k"], 0)
        with self.assertRaises(TypeError):
            scoring.score(rows, [ANSWER] + visible[1:])
        with self.assertRaises(ValueError):
            scoring.score(rows, visible[:-1])

    def test_interleaved_families_require_every_answer(self):
        rows = [
            dict(
                row,
                id=f"{group}-{row['id']}",
                family_id=group,
                prompt_user=group + row["prompt_user"],
            )
            for row in fixture()
            for group in ("first", "second")
        ]
        answers = [json.dumps(row["gold"]) for row in rows]
        answers[-1] = "{}"  # Invalid abstention must fail its whole family.
        result = scoring.score(rows, answers)
        self.assertEqual(result["complete_family"], {"k": 1, "n": 2, "rate": 0.5})
        self.assertEqual(result["abstention_accuracy"]["k"], 1)
        self.assertEqual(result["joint_exact_match"]["k"], 7)
        answers[0] = json.dumps(ABSENT)
        result = scoring.score(rows, answers)
        self.assertEqual(result["complete_family"]["k"], 0)
        self.assertEqual(result["false_abstention_rate"]["k"], 1)

    def test_input_rejection(self):
        with self.assertRaises(ValueError):
            scoring.validate(fixture()[:-1])
        rows = fixture()
        rows[1]["id"] = rows[0]["id"]
        with self.assertRaises(ValueError):
            scoring.validate(rows)
        with self.assertRaises(ValueError):
            scoring.suite_spec("fresh", "a" * 64)
        with self.assertRaises(ValueError):
            scoring.suite_spec("../path", "a" * 64)
        with self.assertRaises(ValueError):
            scoring.suite_spec("new")
        with self.assertRaises(ValueError):
            scoring.require_open("confirmation")
        with self.assertRaises(ValueError):
            scoring.require_open("private/open.jsonl")
        with self.assertRaises(ValueError):
            cli.external(cli.ROOT / "results")
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "open.jsonl"
            data.write_text("{}")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                scoring.read_suite(data, "fresh")
            with self.assertRaisesRegex(ValueError, "Hash mismatch"):
                artifacts.fingerprint(data, (2, "c" * 64))

    def test_preset_and_argument_guards(self):
        self.assertEqual(set(gemma.TOKEN_LOCKS), set(scoring.SUITES))
        for suite, spec in scoring.SUITES.items():
            with self.assertRaisesRegex(ValueError, "frozen suite name"):
                scoring.suite_spec("alias", spec[0])
            self.assertEqual(scoring.suite_spec(suite, spec[0]), spec)
        schema = {
            "data": None,
            "data_id": "author/suite",
            "data_revision": "a" * 40,
            "data_sha256": None,
            "check_data": False,
            "model": "base",
            "base_dir": None,
            "suite": "fresh",
            "adapter_revision": None,
            "out_dir": None,
        }
        cli.validate_options(SimpleNamespace(**schema))
        for change in (
            {"adapter_revision": "a" * 40},
            {"data_revision": "main"},
            {"check_data": True},
            {"base_dir": "model"},
            {"model": "author/adapter"},
            {"data": Path("open.jsonl")},
        ):
            with (
                patch.object(artifacts, "fetch", side_effect=AssertionError("network")),
                self.assertRaises(ValueError),
            ):
                cli.run(SimpleNamespace(**(schema | change)))

    def test_channel(self):
        for ids in ([100, 310, 311], [311, 101], [311, 0], [100, 310, 101, 100, 310, 101, 311]):
            self.assertEqual(gemma.extract_thought_channel(ids, Tokenizer(), strict_retention=True)[0], "")
        raw, _ = gemma.extract_thought_channel([100, 310, 101, 313, 311, 1], Tokenizer(), strict_retention=True)
        self.assertTrue(raw.startswith("prose"))

    def test_suite_protocols(self):
        class Loader:
            @classmethod
            def from_pretrained(cls, path, **kwargs):
                self.assertTrue(kwargs["local_files_only"])
                self.assertIs(kwargs["trust_remote_code"], False)
                return SimpleNamespace(pad_token_id=0, bos_token_id=2, eval=lambda: None)

        classes = SimpleNamespace(
            AutoConfig=Loader,
            AutoModelForImageTextToText=Loader,
            AutoTokenizer=Loader,
            __version__="5.26.0",
        )
        fake_torch = SimpleNamespace(manual_seed=lambda seed: None, bfloat16="bfloat16")
        attention = {"audio_config": None, "text_config": "sdpa", "vision_config": "sdpa"}
        for suite, merge in [("fresh", True), ("concise", False), ("hard", False)]:
            with (
                patch.dict(sys.modules, torch=fake_torch, transformers=classes),
                patch.object(gemma, "build_gemma4_attn_map", return_value=attention),
                patch.object(gemma.adapter, "validate_base"),
                patch.object(gemma.adapter, "attach") as attach,
            ):
                gemma.load("base", "adapter", suite=suite)
                self.assertEqual(attach.call_args.kwargs, {"merge": merge})
        with self.assertRaisesRegex(ValueError, "token hash"):
            gemma.prepare(Tokenizer(), [r["prompt_user"] for r in fixture()], "fresh", 8192)

    def test_public_download_contract(self):
        with (
            patch.dict(sys.modules, huggingface_hub=SimpleNamespace()),
            patch.object(
                sys.modules["huggingface_hub"],
                "hf_hub_download",
                create=True,
                return_value="fresh.jsonl",
            ) as fetch,
        ):
            with self.assertRaises(ValueError):
                artifacts.fetch("owner/data", "main", "fresh.jsonl", "dataset")
            fetch.assert_not_called()
            artifacts.fetch("owner/data", "1" * 40, "fresh.jsonl", "dataset")
            fetch.assert_called_once_with(
                "owner/data",
                revision="1" * 40,
                filename="fresh.jsonl",
                repo_type="dataset",
                token=False,
            )

    def test_model_locks_and_revisions(self):
        self.assertEqual(set(artifacts.ADAPTERS), {"precise"})
        rev = "f" * 40
        options = SimpleNamespace(data=None, model="owner/adapter", base_dir=None, adapter_revision=rev)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, tuned = root / "base", root / "tuned"
            base.mkdir()
            tuned.mkdir()

            def fake_fetch(repo, revision, filename, kind):
                self.assertEqual(kind, "model")
                if repo == options.model:
                    self.assertEqual(revision, rev)
                    self.assertIn(filename, artifacts.ADAPTER_REQUIRED)
                    return tuned / filename
                self.assertEqual((repo, revision), (artifacts.BASE, artifacts.REVISION))
                self.assertIn(filename, artifacts.BASE_REQUIRED)
                return base / filename

            for expected, locked in artifacts.ADAPTERS.items():
                with (
                    patch.object(artifacts, "fetch", side_effect=fake_fetch),
                    patch.object(
                        artifacts,
                        "fingerprint",
                        side_effect=[artifacts.CONFIG, locked] + ["a" * 64] * len(artifacts.BASE_REQUIRED),
                    ),
                ):
                    _, _, identity = artifacts.resolve(options)
                    self.assertEqual(identity["arm"], expected)
                    self.assertEqual(identity["adapter_revision"], rev)
            for pair in [(artifacts.CONFIG, "b" * 64), ("b" * 64, artifacts.ADAPTERS["precise"])]:
                with (
                    patch.object(artifacts, "fetch", side_effect=fake_fetch),
                    patch.object(artifacts, "fingerprint", side_effect=pair),
                    self.assertRaisesRegex(ValueError, "Adapter differs"),
                ):
                    artifacts.resolve(options)
            (tuned / "extra.bin").touch()
            with (
                patch.object(artifacts, "fetch", side_effect=fake_fetch),
                self.assertRaisesRegex(ValueError, "Unexpected model files"),
            ):
                artifacts.resolve(options)

    def test_local_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            data = temp / "cards.jsonl"
            data.write_text("".join(json.dumps(row) + "\n" for row in fixture()))
            base, tuned = temp / "base", temp / "adapter"
            base.mkdir()
            tuned.mkdir()
            files = {}
            for name in artifacts.BASE_REQUIRED + artifacts.ADAPTER_REQUIRED:
                raw = name.encode()
                ((base if name in artifacts.BASE_REQUIRED else tuned) / name).write_bytes(raw)
                files[name] = (len(raw), sha256(raw).hexdigest())
            config, weights = [files[name][1] for name in artifacts.ADAPTER_REQUIRED]
            for arm in ("base", "precise"):
                report = temp / ("output-" + arm)
                model, calls = Model(arm != "base"), []
                torch = SimpleNamespace(
                    manual_seed=calls.append,
                    equal=lambda a, b: a == b,
                    inference_mode=nullcontext,
                    cuda=SimpleNamespace(manual_seed_all=lambda seed: None, get_device_name=lambda n: "fake"),
                )
                argv = [
                    "judge",
                    "--model",
                    "base" if arm == "base" else str(tuned),
                    "--data",
                    str(data),
                    "--data-sha256",
                    sha256(data.read_bytes()).hexdigest(),
                    "--base-dir",
                    str(base),
                    "--suite",
                    "cards",
                    "--out-dir",
                    str(report),
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch.dict(os.environ),
                    patch.dict(
                        sys.modules,
                        torch=torch,
                        transformers=SimpleNamespace(GenerationConfig=SimpleNamespace),
                    ),
                    patch.object(artifacts, "fetch", side_effect=AssertionError("network")),
                    patch.object(artifacts, "CONFIG", config),
                    patch.dict(artifacts.ADAPTERS, precise=weights),
                    patch.dict(artifacts.BASE_FILES, files),
                    patch.object(cli, "version", return_value="fake"),
                    patch.object(gemma, "load", return_value=(model, Tokenizer())) as load,
                    redirect_stdout(io.StringIO()),
                ):
                    cli.main()
                    self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                    load.assert_called_once_with(
                        base.resolve(), None if arm == "base" else tuned.resolve(), suite="cards"
                    )
                    with self.assertRaises(FileExistsError):
                        cli.main()
                self.assertEqual(calls, [42, 43, 44])
                self.assertEqual(model.calls, 3)
                serialized = (report / "report.json").read_text()
                for key in ("Pale blue", "Card 1", "private"):
                    self.assertNotIn(key, serialized)
                saved = json.loads(serialized)
                self.assertEqual(saved["model"]["arm"], arm)
                self.assertGreaterEqual(saved["elapsed_seconds"], sum(r["elapsed_seconds"] for r in saved["runs"]))
                self.assertEqual(saved["mean"]["complete_family"], 1 / 3 if arm == "base" else 1)
                self.assertEqual(saved["mean"]["joint_exact_match"], 10 / 12 if arm == "base" else 1)


if __name__ == "__main__":
    unittest.main()
