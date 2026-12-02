"""Independent FP16 reader workers: partition, placement budgets, merge, resume."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import parallel_reader as parallel
from test_compressor_debug import RUNNER


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'reproduce', RUNNER)
    source = tmp_path / 'input.jsonl'
    source.write_text('\n'.join(json.dumps({'id': str(i), 'question': f'q{i}', 'answers': ['yes'],
                                          'ctxs': [{'title': '', 'text': 'body'}] * 5}) for i in range(5)))
    args = parallel.parse_args(['--input', str(source), '--output', str(tmp_path / 'result.jsonl')])
    examples, partitions = parallel.prepare(args)
    return args, examples, partitions


def test_partition_commands_and_saved_budgets(setup, monkeypatch):
    args, examples, partitions = setup
    assert partitions == [[0, 2, 4], [1, 3]]
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '4,7')
    commands = parallel.commands(args, partitions, {0: (12., 7.), 1: (12., 7.)})
    assert [env['CUDA_VISIBLE_DEVICES'] for _, env in commands] == ['4', '7']
    for command, _ in commands:
        assert '--no-compressor' in command
        assert command[command.index('--reader-dtype') + 1] == 'float16'
        assert '--device' not in command
        assert '--no-4bit' not in command  # no compressor and no reader quantization config
    progress = parallel.root_for(args) / 'result-0.jsonl.progress.json'
    progress.write_text(json.dumps({'reader_memory_gib': [11., 6.]}))
    commands = parallel.commands(args, partitions, {0: (9., 4.), 1: (9., 4.)})
    command = commands[0][0]
    assert command[command.index('--reader-gpu-memory-gib') + 1] == '11.0'
    assert command[command.index('--reader-cpu-memory-gib') + 1] == '6.0'


def write_results(args, examples, partitions):
    for slot, indices in enumerate(partitions):
        records = [{'index': local, 'id': examples[global_index]['id'],
                    'query': examples[global_index]['question'], 'answers': ['yes'],
                    'prediction': 'yes', 'reading_latency': {'mean': 2., 'std': 0.},
                    'compressed_context': 'body', 'compression_latency': {'mean': 0., 'std': 0.}}
                   for local, global_index in enumerate(indices)]
        (parallel.root_for(args) / f'result-{slot}.jsonl').write_text(
            ''.join(json.dumps(record) + '\n' for record in records))


def test_merge_order_metrics_and_missing_result(setup):
    args, examples, partitions = setup
    write_results(args, examples, partitions)
    parallel.merge(args, examples, partitions, 10.)
    records = [json.loads(line) for line in args.output.read_text().splitlines()]
    assert [r['index'] for r in records] == [0, 1, 2, 3, 4]
    assert [r['id'] for r in records] == ['0', '1', '2', '3', '4']
    summary = json.loads(args.output.with_suffix('.summary.json').read_text())
    assert summary['metrics_percent'] == {'exact_match': 100., 'f1': 100.}
    assert summary['reader_dtype'] == 'float16' and not summary['reader_quantized']
    args.output.unlink()
    path = parallel.root_for(args) / 'result-1.jsonl'
    path.write_text(path.read_text().splitlines()[0] + '\n')
    with pytest.raises(ValueError, match='incomplete'):
        parallel.merge(args, examples, partitions, 10.)
    assert not args.output.exists()


def test_configuration_rejected_and_inputs_preserved(setup):
    args, examples, partitions = setup
    path = parallel.root_for(args) / 'input-0.jsonl'
    before = path.read_bytes()
    parallel.prepare(args)
    assert path.read_bytes() == before
    args.max_new_tokens = 101
    with pytest.raises(ValueError, match='configuration changed'):
        parallel.prepare(args)


def test_memory_budget_passed_to_model(tmp_path, monkeypatch):
    from test_compressor_debug import RAG
    from types import SimpleNamespace
    from unittest.mock import Mock
    monkeypatch.setattr(RAG.torch, 'float16', 'fp16', raising=False)
    model = SimpleNamespace(hf_device_map={'a': 0, 'b': 'cpu'}, eval=lambda: None,
                            parameters=lambda: iter([SimpleNamespace(device=SimpleNamespace(type='cuda'))]))
    loader = Mock(return_value=model)
    monkeypatch.setattr(RAG.AutoModelForCausalLM, 'from_pretrained', loader)
    monkeypatch.setattr(RAG.AutoTokenizer, 'from_pretrained', lambda *a, **kw: SimpleNamespace(pad_token_id=0))
    RAG.ExitRAG(use_compressor=False, reader_dtype='float16', reader_max_memory={0: 123, 'cpu': 456})
    assert loader.call_args.kwargs['torch_dtype'] == 'fp16'
    assert loader.call_args.kwargs['max_memory'] == {0: 123, 'cpu': 456}
    assert 'quantization_config' not in loader.call_args.kwargs
