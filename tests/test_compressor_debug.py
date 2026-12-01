"""CPU-only coverage of debug persistence, routing and resume; no model downloads."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from compressor_debug import CompressorDebugWriter, recover_debug_tail


def load_module(name, filename, dependencies):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {**dependencies, name: module}):
        spec.loader.exec_module(module)
    return module


def unexpected_reader(*args, **kwargs):
    raise AssertionError("Reader must not be loaded")


TORCH_STUB = types.SimpleNamespace(
    Tensor=object, __version__="test", version=types.SimpleNamespace(cuda=None),
    cuda=types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
)
TRANSFORMERS_STUB = types.SimpleNamespace(
    AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=unexpected_reader),
    AutoTokenizer=types.SimpleNamespace(from_pretrained=unexpected_reader),
    BitsAndBytesConfig=object,
)
DEPENDENCIES = {"torch": TORCH_STUB, "transformers": TRANSFORMERS_STUB,
                "peft": types.SimpleNamespace(PeftModel=object)}
COMPRESSOR = load_module(
    "compressors.baselines.exit.compressor", "compressors/baselines/exit/compressor.py", DEPENDENCIES,
)
RAG = load_module("exit_rag", "exit_rag.py", DEPENDENCIES)
RUNNER = load_module("reproduce", "reproduce.py", {**DEPENDENCIES, "exit_rag": RAG})


class Probabilities:
    def __init__(self, scores):
        self.scores = scores

    def __getitem__(self, key):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.scores


class FakeCompressor(COMPRESSOR.EXITCompressor):
    forwards = 0

    def __init__(self, **kwargs):
        self.compute_dtype = kwargs.get("compute_dtype", "float32")
        self.threshold = kwargs.get("threshold", 0.5)
        self.batch_size = kwargs.get("batch_size", 2)
        self.sentence_splitter = lambda text: text.split(".")
        self.device = types.SimpleNamespace(type="cpu")
        self.tokenizer = types.SimpleNamespace(encode=lambda text, **kw: text.split())
        self.model = types.SimpleNamespace(config=types.SimpleNamespace(), parameters=lambda: iter([
            types.SimpleNamespace(dtype="float32")]))
        self.base_model = self.model

    def _forward_batch(self, queries, contexts, sentences, collect_debug=False):
        type(self).forwards += 1
        scores = [0.9 if "keep" in sentence else 0.1 for sentence in sentences]
        diagnostics = [{"prompt": f"{q}|{c}|{s}", "batch_position": i}
                       for i, (q, c, s) in enumerate(zip(queries, contexts, sentences))]
        return [], Probabilities(scores), diagnostics if collect_debug else []


class DebugTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.debug = self.directory / "debug.jsonl"
        FakeCompressor.forwards = 0

    def callback(self, attempt="attempt", repeat=0):
        return CompressorDebugWriter(self.debug).callback(
            query_index=0, query_id="q", attempt_id=attempt, repeat_index=repeat, top_k=5,
        )

    def make_rag(self, use_reader=False, backend="transformers"):
        import compressors
        with patch.dict(compressors.__dict__, {"EXITCompressor": FakeCompressor}):
            if use_reader:
                with patch.object(RAG.AutoModelForCausalLM, "from_pretrained", return_value=types.SimpleNamespace(eval=lambda: None, parameters=lambda: iter([types.SimpleNamespace(device="cpu")]))), patch.object(RAG.AutoTokenizer, "from_pretrained", return_value=types.SimpleNamespace(pad_token_id=0)):
                    return RAG.ExitRAG(use_reader=True, batch_size=2, device="cpu")
            return RAG.ExitRAG(use_reader=False, reader_backend=backend, batch_size=2)

    def documents(self):
        return [RAG.Document("empty", "", source_document_id="empty"),
                RAG.Document("second", "keep one.drop two.keep three.", source_document_id="doc2")]

    def read_rows(self):
        return [json.loads(line) for line in self.debug.read_text(encoding="utf-8").splitlines()]

    def test_debug_matches_normal_and_keeps_document_indices(self):
        rag = self.make_rag()
        normal = rag.run_compression("question", self.documents())
        calls = FakeCompressor.forwards
        debug = rag.run_compression("question", self.documents(), compression_debug_callback=self.callback())
        self.assertEqual(FakeCompressor.forwards, calls * 2)
        for key in ("compressed_context", "relevance_scores", "sentence_selections"):
            self.assertEqual(normal[key], debug[key])
        rows = self.read_rows()
        self.assertEqual([r["sentence_index"] for r in rows[:-1]], [0, 1, 2])
        self.assertEqual([r["batch_index"] for r in rows[:-1]], [0, 0, 1])
        self.assertTrue(all(r["document_index"] == 1 and r["source_document_id"] == "doc2" for r in rows[:-1]))
        self.assertEqual(rows[-1]["sentence_count"], 3)
        self.assertIsNone(debug["answer"])

    def test_empty_query_and_threshold_override(self):
        rag = self.make_rag()
        rag.run_compression("q", [], compression_debug_callback=self.callback())
        self.assertEqual(self.read_rows()[0]["sentence_count"], 0)
        result = rag.run_compression("q", self.documents(), compression_threshold=0.95,
                                     compression_debug_callback=self.callback("second"))
        self.assertFalse(any(result["sentence_selections"]))
        self.assertTrue(all(r["threshold"] == 0.95 for r in self.read_rows() if r["event"] == "sentence"))

    def test_disabled_reader_and_gemini_needs_no_configuration(self):
        rag = self.make_rag(backend="gemini")
        self.assertIsNone(rag.reader)
        self.assertIsNone(rag.reader_tokenizer)
        self.assertIsNone(rag.gemini_reader)
        with self.assertRaisesRegex(RuntimeError, "Reader is disabled"):
            rag.run_rag("q", self.documents())
        with self.assertRaisesRegex(RuntimeError, "Reader is disabled"):
            rag.generate_answer("q", "context")

    def test_debug_committed_before_reader_failure(self):
        rag = self.make_rag(use_reader=True)
        def fail(*args):
            self.assertEqual(self.read_rows()[-1]["event"], "compression_complete")
            raise RuntimeError("reader failed")
        rag.generate_answer = fail
        with self.assertRaisesRegex(RuntimeError, "reader failed"):
            rag.run_rag("q", self.documents(), compression_debug_callback=self.callback())

    def test_full_pipeline_without_debug_still_reads(self):
        rag = self.make_rag(use_reader=True)
        rag.reader_tokenizer.encode = lambda text, **kwargs: text.split()
        calls = []
        def answer(query, text):
            calls.append((query, text))
            return "answer", 0.25
        rag.generate_answer = answer
        result = rag.run_rag("q", self.documents())
        self.assertEqual(calls, [("q", "keep one keep three")])
        self.assertEqual(result["answer"], "answer")
        self.assertEqual(result["reading_time"], 0.25)
        self.assertIsNone(rag.last_compression_result.diagnostics)

    def test_metadata_refuses_another_run(self):
        writer = CompressorDebugWriter(self.debug)
        writer.write_metadata({"run_fingerprint": {"run": "a"}})
        writer.write_metadata({"run_fingerprint": {"run": "a"}})
        with self.assertRaisesRegex(ValueError, "another run"):
            writer.write_metadata({"run_fingerprint": {"run": "b"}})

    def test_recovery_and_corrupt_middle(self):
        callback = self.callback()
        callback({"event": "compression_complete", "sentence_count": 0})
        good = self.debug.read_bytes()
        with self.debug.open("ab") as stream:
            stream.write(b'{"unfinished":')
        recover_debug_tail(self.debug)
        self.assertEqual(self.debug.read_bytes(), good)
        self.debug.write_bytes(b'{bad}\n' + good)
        with self.assertRaisesRegex(ValueError, "Invalid debug JSONL"):
            recover_debug_tail(self.debug)

    def argv(self, *extra):
        return ["reproduce.py", "--input", str(self.directory / "input.jsonl"),
                "--output", str(self.directory / "out.jsonl"), "--dataset", "hotpotqa", *extra]

    def test_invalid_flags(self):
        for extra in [("--compressor-only", "--no-compressor"),
                      ("--debug-compressor", "--no-compressor"),
                      ("--debug-compressor-output", str(self.debug)),
                      ("--debug-compressor", "--debug-compressor-output", str(self.directory / "input.jsonl"))]:
            with self.subTest(extra=extra), patch.object(sys, "argv", self.argv(*extra)), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    RUNNER.parse_args()

    def test_runner_repeats_warmup_summary_and_resume(self):
        example = {"id": "q", "question": "question", "answers": ["a"],
                   "ctxs": [{"id": str(i), "title": str(i), "text": "keep one.drop two."} for i in range(5)]}
        (self.directory / "input.jsonl").write_text(json.dumps(example) + "\n", encoding="utf-8")
        arguments = self.argv("--compressor-only", "--debug-compressor", "--reader-backend", "gemini",
                              "--batch-size", "2", "--warmup-runs", "1", "--latency-repeats", "2")
        import compressors
        with patch.dict(compressors.__dict__, {"EXITCompressor": FakeCompressor}), patch.object(sys, "argv", arguments), patch.object(RUNNER, "score_answer", side_effect=AssertionError("No QA scoring")), contextlib.redirect_stdout(io.StringIO()):
            RUNNER.main()
            output = self.directory / "out.jsonl"
            summary = json.loads(output.with_suffix(".summary.json").read_text())
            self.assertIsNone(summary["metrics_percent"])
            self.assertIsNone(summary["models"]["reader"])
            self.assertIsNone(summary["latency_seconds"]["reading"])
            self.assertEqual(summary["sentences"], {"total": 10, "selected": 5})
            self.assertEqual(summary["tokens"]["scope"], "context tokens; compressor tokenizer")
            debug_path = self.directory / "out.compressor-debug.jsonl"
            rows = [json.loads(line) for line in debug_path.read_text().splitlines()]
            self.assertEqual(len(rows), 22)  # two attempts; no warmup diagnostics
            self.assertEqual({r["repeat_index"] for r in rows}, {0, 1})
            before = debug_path.read_bytes()
            RUNNER.main()
            self.assertEqual(debug_path.read_bytes(), before)
            # Changing mode is rejected before model initialization.
            with patch.object(sys, "argv", self.argv("--compressor-only")), patch.object(RUNNER, "ExitRAG", side_effect=AssertionError("Loaded before preflight")):
                with self.assertRaisesRegex(ValueError, "different run"):
                    RUNNER.main()

    def test_failed_attempt_and_retry_are_distinct(self):
        for attempt in ("failed-reader", "retry"):
            callback = self.callback(attempt)
            callback({"event": "compression_complete", "sentence_count": 0})
        self.assertEqual([r["attempt_id"] for r in self.read_rows()], ["failed-reader", "retry"])


# Actual tensor math is exercised when torch is installed, without loading weights.

class PrecisionTests(unittest.TestCase):
    def build(self, dtype="auto", quantized=False):
        from unittest.mock import Mock
        cuda = types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)
        torch = types.SimpleNamespace(Tensor=object, float16="fp16", float32="fp32",
                                      bfloat16="bf16", cuda=cuda, autocast=Mock())
        tokenizer = types.SimpleNamespace(pad_token_id=0, model_max_length=512,
                                          encode=lambda *a, **kw: [1])
        model = types.SimpleNamespace(config=types.SimpleNamespace(max_position_embeddings=512),
                                      parameters=lambda: iter([types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"))]),
                                      eval=lambda: None)
        loader = Mock(return_value=model)
        transformers = types.SimpleNamespace(
            AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=loader),
            AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer),
            BitsAndBytesConfig=lambda **kw: kw)
        module = load_module("compressors.baselines.exit.precision_compressor", "compressors/baselines/exit/compressor.py",
                             {**DEPENDENCIES, "torch": torch, "transformers": transformers})
        compressor = module.EXITCompressor(checkpoint=None, load_in_4bit=quantized,
                                            compute_dtype=dtype, sentence_splitter=lambda x: [x])
        return compressor, loader.call_args.kwargs, torch

    def test_reader_dtype(self):
        from unittest.mock import Mock
        for requested, device, expected in [("float32", None, "fp32"), ("float16", None, "fp16"),
                                             ("bfloat16", None, "bf16"), ("auto", None, "fp16"),
                                             ("auto", "cpu", None)]:
            with self.subTest(dtype=requested, device=device):
                torch = types.SimpleNamespace(float16="fp16", float32="fp32", bfloat16="bf16")
                model = types.SimpleNamespace(eval=lambda: None,
                    parameters=lambda: iter([types.SimpleNamespace(device="cpu")]))
                loader = Mock(return_value=model)
                tokenizer = types.SimpleNamespace(pad_token_id=0)
                transformers = types.SimpleNamespace(
                    AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=loader),
                    AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer))
                module = load_module("reader_precision_rag", "exit_rag.py",
                                     {**DEPENDENCIES, "torch": torch, "transformers": transformers})
                module.ExitRAG(use_compressor=False, reader_dtype=requested, device=device)
                self.assertEqual(loader.call_args.kwargs.get("torch_dtype"), expected)

    def test_fp32_weights_without_quantization(self):
        compressor, kwargs, torch = self.build("float32")
        self.assertEqual(kwargs["torch_dtype"], "fp32")
        self.assertNotIn("quantization_config", kwargs)
        compressor._autocast_context()
        torch.autocast.assert_called_once_with(device_type="cuda", enabled=False)

    def test_quantized_compute_dtype_and_default(self):
        for requested, expected in [("float32", "fp32"), ("auto", "fp16"), ("bfloat16", "bf16")]:
            with self.subTest(requested=requested):
                compressor, kwargs, torch = self.build(requested, True)
                self.assertEqual(kwargs["quantization_config"]["bnb_4bit_compute_dtype"], expected)
                self.assertEqual(compressor.compute_dtype, expected)

    def test_invalid_dtype(self):
        with self.assertRaisesRegex(ValueError, "compute_dtype"):
            self.build("invalid")


try:
    import torch as REAL_TORCH
except ImportError:
    REAL_TORCH = None


@unittest.skipIf(REAL_TORCH is None, "PyTorch is not installed")
class TensorDiagnosticsTests(unittest.TestCase):
    def test_forward_logits_probabilities_and_top_tokens(self):
        module = load_module("compressors.baselines.exit.compressor", "compressors/baselines/exit/compressor.py",
                             {**DEPENDENCIES, "torch": REAL_TORCH})
        torch = REAL_TORCH
        compressor = module.EXITCompressor.__new__(module.EXITCompressor)
        compressor.device = torch.device("cpu")
        compressor.max_input_tokens = None
        compressor._warned_about_label_mass = True
        compressor.yes_token_id, compressor.no_token_id = 0, 1
        logits = torch.tensor([[[2., 1., 5., 0., -1., -2.]], [[-1., 3., 0., 1., 2., -2.]]])
        class Tokenizer:
            def __call__(self, prompts, **kwargs):
                return {"input_ids": torch.tensor([[0, 1], [2, 3]]),
                        "attention_mask": torch.tensor([[0, 1], [1, 1]])}
            def decode(self, tokens):
                return str(tokens[0])
        compressor.tokenizer = Tokenizer()
        class Model:
            calls = 0
            def __call__(self, **kwargs):
                self.calls += 1
                return types.SimpleNamespace(logits=logits)
        compressor.model = Model()
        _, probabilities, diagnostics = compressor._forward_batch(["q", "q"], ["c", "c"], ["a", "b"], True)
        self.assertEqual(compressor.model.calls, 1)
        self.assertEqual(diagnostics[0]["prompt_tokens"], 1)
        self.assertEqual(diagnostics[1]["prompt_tokens"], 2)
        self.assertEqual(diagnostics[0]["top_tokens"][0]["token_id"], 2)
        for i, row in enumerate(diagnostics):
            self.assertAlmostEqual(row["p_yes_normalized"], torch.softmax(logits[i, 0, :2], dim=0)[0].item())
            full = torch.softmax(logits[i, 0], dim=0)
            self.assertAlmostEqual(row["p_yes_full_vocab"], full[0].item(), places=6)
            self.assertAlmostEqual(row["label_mass"], full[:2].sum().item(), places=6)
        _, ordinary = compressor._predict_batch(["q", "q"], ["c", "c"], ["a", "b"])
        self.assertTrue(torch.equal(probabilities, ordinary))


if __name__ == "__main__":
    unittest.main()
