"""GPU orchestration tested without CUDA; real CUDA check is optional."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import faiss
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval import gpu
from retrieval.sharded import ShardedRetriever, export_sharded
from test_sharded_retrieval import fixture


def fake_cuda(monkeypatch):
    class Resources:
        def setTempMemory(self, amount):
            pass
    class Index:
        def __init__(self, index, device):
            self.index, self.device = index, device
        def getDevice(self):
            return self.device
        def __getattr__(self, key):
            return getattr(self.index, key)
    class Options:
        useFloat16 = True
    monkeypatch.setattr(faiss, 'StandardGpuResources', Resources, raising=False)
    monkeypatch.setattr(faiss, 'get_num_gpus', lambda: 2, raising=False)
    monkeypatch.setattr(faiss, 'GpuClonerOptions', Options, raising=False)
    def clone(resources, device, cpu, options):
        assert options.useFloat16 is False
        return Index(cpu, device)
    monkeypatch.setattr(faiss, 'index_cpu_to_gpu', clone, raising=False)


def threaded_context(monkeypatch):
    # Emulate the process boundary while retaining monkeypatched FAISS adapters.
    class Process:
        def __init__(self, target, args):
            self.target, self.args, self.exitcode = target, args, None
        def start(self):
            def run():
                try:
                    self.target(*self.args)
                    self.exitcode = 0
                except BaseException:
                    self.exitcode = 1
            self.thread = threading.Thread(target=run)
            self.thread.start()
        def join(self, timeout=None):
            self.thread.join(timeout)
        def is_alive(self):
            return self.thread.is_alive()
        def terminate(self):
            self.args[-1].set()
    def context(method):
        assert method == 'spawn'
        return SimpleNamespace(Event=threading.Event, Process=Process)
    monkeypatch.setattr(gpu.mp, 'get_context', context)


def test_preflight(monkeypatch):
    monkeypatch.delattr(faiss, 'StandardGpuResources', raising=False)
    with pytest.raises(RuntimeError, match='FAISS GPU'):
        gpu.preflight('cuda', (0, 1))
    gpu.preflight('cpu', ())
    fake_cuda(monkeypatch)
    with pytest.raises(RuntimeError, match='unavailable'):
        gpu.preflight('cuda', (2,))
    with pytest.raises(ValueError):
        gpu.preflight('cuda', (0, 0))


def test_assignment():
    jobs = gpu.assignments([(f'i{i}', f'm{i}') for i in range(6)], (0, 1))
    assert [[x[0] for x in rows] for _, rows in jobs] == [[0, 2, 4], [1, 3, 5]]
    with pytest.raises(RuntimeError, match='IndexPQ'):
        gpu.check_index_types({'shards': [{'index': 'index_00.faiss', 'type': 'IndexPQ'}]})


def test_parallel_export_resume_and_failure(tmp_path, monkeypatch):
    fake_cuda(monkeypatch)
    threaded_context(monkeypatch)
    artifact, shards, vectors, encoder = fixture(tmp_path)
    r = ShardedRetriever(artifact, shards, tmp_path / 'report.json', encoder=encoder)
    assert r.faiss_device == 'cuda' and r.faiss_gpus == (0, 1)
    source, output = tmp_path / 'q.jsonl', tmp_path / 'out.jsonl'
    source.write_text(json.dumps({'question': 'q', 'answers': ['a']}))
    calls = []
    original = gpu.load_index
    def load(path, device, number, resources):
        calls.append((Path(path).name, number))
        return original(path, device, number, resources)
    monkeypatch.setattr(gpu, 'load_index', load)
    assert export_sharded(r, source, output, 3)
    assert sorted(calls) == [('index_00.faiss', 0), ('index_01.faiss', 1)]
    index = faiss.IndexFlatIP(768)
    index.add(vectors)
    _, expected = index.search(vectors[:1], 3)
    row = json.loads(output.read_text())
    assert [p['id'] for p in row['ctxs']] == [str(i) for i in expected[0]]
    assert export_sharded(r, source, output, 3)
    assert len(calls) == 2
    r.faiss_device = 'cpu'
    with pytest.raises(ValueError, match='Resume'):
        export_sharded(r, source, output, 3)
    # New output can reuse encoder cache, while incompatible search cannot resume.
    assert export_sharded(r, source, tmp_path / 'cpu.jsonl', 3)
    assert encoder.calls == 1
    r.faiss_device = 'cuda'
    def fail(*args):
        raise RuntimeError('simulated GPU OOM')
    monkeypatch.setattr(gpu, 'load_index', fail)
    with pytest.raises(RuntimeError, match='simulated GPU OOM'):
        export_sharded(r, source, tmp_path / 'failed.jsonl', 3)
    assert not (tmp_path / 'failed.jsonl').exists()
    r.close()


def test_clone_error_is_explicit(tmp_path, monkeypatch):
    fake_cuda(monkeypatch)
    index = faiss.IndexFlatIP(768)
    path = tmp_path / 'index.faiss'
    faiss.write_index(index, str(path))
    def fail(*args):
        raise RuntimeError('unsupported index')
    monkeypatch.setattr(faiss, 'index_cpu_to_gpu', fail)
    with pytest.raises(RuntimeError, match='no CPU fallback'):
        gpu.load_index(path, 'cuda', 0, faiss.StandardGpuResources())


def test_deadline_stops_workers(tmp_path, monkeypatch):
    fake_cuda(monkeypatch)
    threaded_context(monkeypatch)
    finished = []
    def slow(jobs, device, number, folder, batches, k, stop):
        stop.wait(5)
        finished.append(number)
    monkeypatch.setattr(gpu, 'search_worker', slow)
    retriever = SimpleNamespace(faiss_device='cuda', faiss_gpus=(0, 1), single=False,
                                pairs=[('i0', 'm0'), ('i1', 'm1')])
    assert not gpu.run_workers(retriever, tmp_path, 1, 20, deadline=lambda: True)
    assert sorted(finished) == [0, 1]


def test_cli_gpu_defaults(tmp_path, monkeypatch):
    from retrieval import run, sharded
    seen = {}
    class Retriever:
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)
            seen['encoder_device'] = args[3]
        def retrieve(self, *args):
            return []
        def close(self):
            pass
    monkeypatch.setattr(sharded, 'ShardedRetriever', Retriever)
    monkeypatch.setattr(sys, 'argv', ['retrieval.run', 'query', '--artifact', str(tmp_path),
                                    '--query', 'q', '--retrieval-only', '--output', str(tmp_path / 'hits.json')])
    run.main()
    assert seen == {'faiss_device': 'cuda', 'faiss_gpus': (0, 1), 'single': True,
                    'encoder_device': 'cuda:0'}


@pytest.mark.skipif(not hasattr(faiss, 'StandardGpuResources') or faiss.get_num_gpus() < 1,
                    reason='FAISS CUDA environment unavailable')
def test_real_gpu_flat():
    vectors = np.random.default_rng(7).normal(size=(50, 768)).astype('float32')
    cpu = faiss.IndexFlatIP(768)
    cpu.add(vectors)
    resources = faiss.StandardGpuResources()
    index = faiss.index_cpu_to_gpu(resources, 0, cpu)
    a, ai = cpu.search(vectors[:5], 20)
    b, bi = index.search(vectors[:5], 20)
    np.testing.assert_array_equal(ai, bi)
    np.testing.assert_allclose(a, b, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize('devices', [(0,), (0, 1)])
def test_real_sharded_gpu(tmp_path, devices):
    if not hasattr(faiss, 'StandardGpuResources') or faiss.get_num_gpus() < len(devices):
        pytest.skip('Requested FAISS CUDA devices unavailable')
    artifact, shards, vectors, encoder = fixture(tmp_path)
    r = ShardedRetriever(artifact, shards, tmp_path / 'report.json', encoder=encoder,
                         faiss_gpus=devices)
    try:
        actual = r.retrieve('q', 5)
        index = faiss.IndexFlatIP(768)
        index.add(vectors)
        scores, ids = index.search(vectors[:1], 5)
        assert [p.doc_id for p in actual] == [str(i) for i in ids[0]]
        np.testing.assert_allclose([p.score for p in actual], scores[0], atol=1e-3, rtol=1e-4)
    finally:
        r.close()
