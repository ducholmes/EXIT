"""Offline stage scheduling, exact context handoff, resume and legacy migration."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import staged_reproduce as staged
from test_compressor_debug import RUNNER, RAG, TORCH_STUB


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'reproduce', RUNNER)
    monkeypatch.setitem(sys.modules, 'exit_rag', RAG)
    monkeypatch.setitem(sys.modules, 'torch', TORCH_STUB)
    source = tmp_path / 'input.jsonl'
    source.write_text('\n'.join(json.dumps({'id': str(i), 'question': f'q{i}', 'answers': ['answer'],
                                          'ctxs': [{'title': '', 'text': 'context', 'score': 1.}] * 5})
                               for i in range(4)))
    args = staged.parse_args(['--input', str(source), '--output', str(tmp_path / 'output.jsonl')])
    examples = staged.load_input(args)
    root = staged.stage_root(args)
    for folder in ['compression', 'reader']:
        (root / folder).mkdir(parents=True)
    return args, examples, root


class FakeRAG:
    configurations = []
    compressed = []
    read = []
    fail_at = None

    def __init__(self, **kwargs):
        self.configurations.append(kwargs)
        self.reader = SimpleNamespace(hf_device_map={'a': 0, 'b': 1})
        self.last_reader_usage = {}

    def run_compression(self, query, docs, threshold):
        if query == self.fail_at:
            raise RuntimeError('simulated interruption')
        self.compressed.append(query)
        context = '' if query == 'q0' else '  exact context\n\n'
        return {'compressed_context': context, 'sentence_selections': [], 'relevance_scores': [],
                'sentences': [], 'sentence_document_indices': [], 'sentence_indices': [],
                'original_tokens': 10, 'compressed_tokens': len(context), 'compression_time': 2.}

    def generate_answer(self, query, context):
        self.read.append((query, context))
        return 'answer', 3.


@pytest.fixture(autouse=True)
def reset_fake():
    FakeRAG.configurations, FakeRAG.compressed, FakeRAG.read = [], [], []
    FakeRAG.fail_at = None


def compress(args, examples, slot):
    args.worker, args.worker_slot = 'compress', slot
    staged.worker(args, examples, FakeRAG)


def read(args, examples):
    args.worker = 'read'
    staged.worker(args, examples, FakeRAG)


def test_stage_handoff_and_resume(setup):
    args, examples, root = setup
    compress(args, examples, 0)
    assert FakeRAG.compressed == ['q0', 'q2']
    with pytest.raises(ValueError, match='Compression incomplete'):
        read(args, examples)
    compress(args, examples, 1)
    assert FakeRAG.compressed == ['q0', 'q2', 'q1', 'q3']
    assert all(c['use_reader'] is False and c['device'] == 'cuda:0' for c in FakeRAG.configurations)
    read(args, examples)
    assert FakeRAG.read == [('q0', ''), ('q1', '  exact context\n\n'),
                            ('q2', '  exact context\n\n'), ('q3', '  exact context\n\n')]
    assert FakeRAG.configurations[-1]['use_compressor'] is False
    assert FakeRAG.configurations[-1]['reader_dtype'] == 'float16'
    assert FakeRAG.configurations[-1]['reader_require_gpu'] is True
    count = len(FakeRAG.configurations)
    compress(args, examples, 0)
    read(args, examples)
    assert len(FakeRAG.configurations) == count  # no model load when nothing remains
    staged.finalize(args, examples, staged.time.perf_counter())
    records = [json.loads(line) for line in args.output.read_text().splitlines()]
    assert [r['index'] for r in records] == [0, 1, 2, 3]
    assert records[0]['total_latency']['mean'] == 5.
    summary = json.loads(args.output.with_suffix('.summary.json').read_text())
    assert summary['metrics_percent'] == {'exact_match': 100., 'f1': 100.}


def test_interruption_and_corruption(setup):
    args, examples, root = setup
    FakeRAG.fail_at = 'q2'
    with pytest.raises(RuntimeError, match='interruption'):
        compress(args, examples, 0)
    assert staged.checkpoint(root / 'compression', 0).is_file()
    FakeRAG.fail_at = None
    compress(args, examples, 0)
    assert FakeRAG.compressed == ['q0', 'q2']
    staged.checkpoint(root / 'compression', 0).write_text('{broken')
    with pytest.raises(json.JSONDecodeError):
        compress(args, examples, 1)
    assert not args.output.exists()


def test_fingerprint_and_legacy_confirmation(setup, monkeypatch):
    args, examples, root = setup
    for slot in [0, 1]:
        compress(args, examples, slot)
    read(args, examples)
    records = staged.read_records(root / 'reader', examples, 'read')
    legacy = root.parent / 'legacy.jsonl'
    legacy.write_text(json.dumps(records[0]) + '\n')
    identity = staged.fingerprint(args)
    old = {k: v for k, v in identity.items() if k not in ['schema_version']}
    old.update(compressor_enabled=True, reader_backend='transformers')
    legacy.with_suffix('.jsonl.progress.json').write_text(json.dumps(old))
    args.resume_from = legacy
    with pytest.raises(ValueError, match='confirm-legacy'):
        staged.import_legacy(args, examples, identity, root)
    args.confirm_legacy_compression_settings = True
    new = root.parent / 'restored'
    staged.import_legacy(args, examples, identity, new)
    assert staged.checkpoint(new / 'reader', 0).exists()
    args.reader_dtype = 'float32'
    assert staged.fingerprint(args) != identity
    with pytest.raises(ValueError, match='reader_dtype'):
        staged.import_legacy(args, examples, identity, new)


def test_launch_assignments_and_barrier(setup, monkeypatch):
    args, _, _ = setup
    captured = []
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '3,7')
    monkeypatch.setattr(staged, 'run_processes', lambda commands: captured.extend(commands))
    staged.launch_stage(args, 'compress')
    assert [env['CUDA_VISIBLE_DEVICES'] for _, env in captured] == ['3', '7']
    assert [cmd[-1] for cmd, _ in captured] == ['0', '1']
    captured.clear()
    staged.launch_stage(args, 'read')
    assert captured[0][1]['CUDA_VISIBLE_DEVICES'] == '3,7'


def test_worker_failure_stops_siblings(monkeypatch):
    processes = []
    class Process:
        def __init__(self, command, env):
            self.code = 1 if command == 'fail' else None
            self.terminated = False
            processes.append(self)
        def poll(self): return self.code
        def terminate(self): self.terminated, self.code = True, -15
        def wait(self, timeout=None): return self.code
    monkeypatch.setattr(staged.subprocess, 'Popen', Process)
    with pytest.raises(RuntimeError, match='failed'):
        staged.run_processes([('fail', {}), ('running', {})])
    assert processes[1].terminated


def test_changed_manifest_rejected(setup, monkeypatch):
    args, examples, root = setup
    staged.write_json(root / 'manifest.json', staged.fingerprint(args))
    monkeypatch.setattr(staged, 'launch_stage', lambda *a: pytest.fail('must reject before workers'))
    with pytest.raises(ValueError, match='configuration changed'):
        staged.main(args.worker_args + ['--threshold', '.7'])


def test_coordinator_order_and_full_resume(setup, monkeypatch):
    args, examples, root = setup
    stages = []
    def launch(configuration, stage):
        stages.append(stage)
        if stage == 'compress':
            assert not FakeRAG.read
            for slot in [0, 1]:
                compress(configuration, examples, slot)
        else:
            assert len(staged.read_records(root / 'compression', examples, 'compress')) == 4
            read(configuration, examples)
    monkeypatch.setattr(staged, 'launch_stage', launch)
    # setup creates empty stage directories; initialize the valid manifest.
    staged.write_json(root / 'manifest.json', staged.fingerprint(args))
    staged.main(args.worker_args)
    assert stages == ['compress', 'read']
    assert args.output.exists()
    stages.clear()
    staged.main(args.worker_args)
    assert stages == []


@pytest.mark.parametrize('placement', ['cpu', 'disk'])
def test_reader_rejects_offload(monkeypatch, placement):
    from unittest.mock import Mock
    monkeypatch.setattr(RAG.torch, 'float16', 'fp16', raising=False)
    model = SimpleNamespace(hf_device_map={'a': 0, 'b': placement},
                            parameters=lambda: iter([SimpleNamespace(device=SimpleNamespace(type='cuda'))]))
    loader = Mock(return_value=model)
    monkeypatch.setattr(RAG.AutoModelForCausalLM, 'from_pretrained', loader)
    with pytest.raises(RuntimeError, match='offload detected'):
        RAG.ExitRAG(use_compressor=False, reader_max_memory={0: 123, 1: 456}, reader_require_gpu=True)
    assert loader.call_args.kwargs['max_memory'] == {0: 123, 1: 456}


def test_parallel_readers_partition_and_reuse_checkpoints(setup):
    args, examples, root = setup
    original_fingerprint = staged.fingerprint(args)
    for slot in [0, 1]:
        compress(args, examples, slot)
    args.reader_mode = 'parallel'
    assert staged.fingerprint(args) == original_fingerprint  # placement does not invalidate contexts/results
    args.worker_slot = 0
    read(args, examples)
    assert FakeRAG.read == [('q0', ''), ('q2', '  exact context\n\n')]
    args.worker_slot = 1
    read(args, examples)
    assert FakeRAG.read[2:] == [('q1', '  exact context\n\n'), ('q3', '  exact context\n\n')]
    assert all(c['reader_require_gpu'] is False for c in FakeRAG.configurations if 'reader_dtype' in c)
    assert len(staged.read_records(root / 'reader', examples, 'read')) == 4
    count = len(FakeRAG.configurations)
    args.reader_mode = 'sharded'
    read(args, examples)
    assert len(FakeRAG.configurations) == count


def test_parallel_reader_launch_visibility(setup, monkeypatch):
    args, examples, root = setup
    args.reader_mode = 'parallel'
    captured = []
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '3,7')
    monkeypatch.setitem(sys.modules, 'psutil', SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(available=8 * 1024**3)))
    monkeypatch.setattr(staged, 'run_processes', lambda commands: captured.extend(commands))
    staged.launch_stage(args, 'read')
    assert [env['CUDA_VISIBLE_DEVICES'] for _, env in captured] == ['3', '7']
    assert [cmd[-1] for cmd, _ in captured] == ['0', '1']
    execution = json.loads((root / 'reader-execution.json').read_text())
    assert execution['cpu_offload_allowed'] is True
    assert execution['cpu_bytes_per_worker'] > 0


def test_parallel_cpu_budget_forwarded(setup, monkeypatch):
    from test_compressor_debug import RAG
    args, examples, root = setup
    for slot in [0, 1]:
        compress(args, examples, slot)
    args.reader_mode, args.worker, args.worker_slot = 'parallel', 'read', 0
    staged.write_json(root / 'reader-execution.json', {'cpu_bytes_per_worker': 123456})
    monkeypatch.setattr(RAG, 'ExitRAG', FakeRAG)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 1, mem_get_info=lambda i: (1000000, 2000000))))
    staged.worker(args, examples)
    settings = FakeRAG.configurations[-1]
    assert settings['reader_max_memory'] == {0: 850000, 'cpu': 123456}
    assert settings['reader_require_gpu'] is False
    assert settings['reader_dtype'] == 'float16'
