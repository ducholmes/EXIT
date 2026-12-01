"""Offline audit, resumable encoding, Flat index and public publication tests."""
import csv
import json
import re
import shutil
import sys
from pathlib import Path

import faiss
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval import trec_covid as tc
from retrieval.kaggle_store import DatasetStore
from retrieval.runtime import ContrieverRetriever
from retrieval.storage import write_json

faiss.omp_set_num_threads(1)


class Tokenizer:
    """Whitespace tokenizer with real Python character offsets, no downloads."""
    truncation_side = 'right'

    def num_special_tokens_to_add(self, pair=False):
        assert pair is False
        return 2

    def __call__(self, texts, add_special_tokens=True, truncation=False, padding=False, **kwargs):
        assert truncation is False and padding is False
        single = isinstance(texts, str)
        texts = [texts] if single else texts
        ids, offsets = [], []
        for text in texts:
            matches = list(re.finditer(r'\S+', text))
            ids.append(list(range(len(matches) + (2 if add_special_tokens else 0))))
            offsets.append([(m.start(), m.end()) for m in matches])
        return {'length': [len(row) for row in ids],
                'input_ids': ids[0] if single else ids,
                'offset_mapping': offsets[0] if single else offsets}


def identity():
    return {'dataset': tc.DATASET, 'dataset_config': 'corpus', 'split': 'corpus',
            'dataset_revision': 'dataset-sha', 'model': tc.MODEL,
            'model_revision': 'model-sha', 'encoding': dict(tc.ENCODING)}


def docs():
    return [{'_id': 'a', 'title': 'Alpha', 'text': 'first body'},
            {'_id': 'empty', 'title': '', 'text': '  '},
            {'_id': 'b', 'title': '', 'text': 'second body'},
            {'_id': 'c', 'title': 'Only title', 'text': None},
            {'_id': 'd', 'title': 'Unicode', 'text': 'Tiếng Việt 🦠'}]


def configuration(tmp_path, corpus=None):
    path = tmp_path / 'config.json'
    write_json(path, {'owner': 'testowner', 'dataset_prefix': 'exit-trec-test',
                      'root': str(tmp_path / 'work'), 'audit': str(tmp_path / 'audit'),
                      'shard_size': 2, 'batch_size': 2, 'threads': 1, 'device': 'cpu'})
    config = tc.load_config(path)
    tc.audit_corpus(docs() if corpus is None else corpus, Tokenizer(), config['audit'], identity(), batch_size=2)
    return config


class Backend:
    def __init__(self, root):
        self.root, self.datasets = root, {}
        self.access_calls, self.upload_calls = 0, 0
        self.fail_kind = None

    def check_access(self, owner):
        self.access_calls += 1

    def info(self, ref):
        versions = self.datasets.get(ref, [])
        if not versions:
            return None
        return {'private': False, 'version': len(versions), 'status': 'ready',
                'versions': [{'number': i + 1, 'notes': item['snapshot_id']} for i, item in enumerate(versions)]}

    def upload(self, ref, folder, exists, snapshot_id):
        if self.fail_kind and ref.endswith('-' + self.fail_kind):
            raise RuntimeError('simulated upload failure')
        self.upload_calls += 1
        versions = self.datasets.setdefault(ref, [])
        assert bool(versions) == exists
        target = self.root / ref.replace('/', '-') / str(len(versions) + 1)
        shutil.copytree(folder, target)
        versions.append({'snapshot_id': snapshot_id, 'folder': target})

    def fetch(self, ref, version, name, folder):
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.datasets[ref][version - 1]['folder'] / name, folder / name)
        return folder / name


class Encoder:
    device = 'cpu'
    tokenizer = Tokenizer()

    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.extend(texts)
        vectors = np.zeros((len(texts), 768), dtype='float32')
        for i, text in enumerate(texts):
            vectors[i, len(text) % 768] = 1
        return vectors


def store_for(config, tmp_path, backend=None):
    summary = tc.validate_audit(config)
    prepared = tc.store_config(config, tc.preparation_identity(summary, config))
    return DatasetStore(prepared, backend or Backend(tmp_path / 'remote'))


def test_audit_boundaries_unicode_and_inspection(tmp_path):
    corpus = [{'_id': str(n), 'title': '', 'text': ' '.join(['x'] * (n - 2))} for n in (511, 512, 513)]
    corpus += [{'_id': 'unicode', 'title': 'Việt 🦠', 'text': ' '.join(['thuốc'] * 510)},
               {'_id': 'title', 'title': ' '.join(['t'] * 511), 'text': 'body'},
               {'_id': 'empty', 'title': '', 'text': None}]
    summary = tc.audit_corpus(corpus, Tokenizer(), tmp_path, identity(), batch_size=2)
    assert summary['documents'] == 6 and summary['valid_documents'] == 5
    assert summary['truncated_documents'] == 3 and summary['empty_inputs'] == 1
    with (tmp_path / 'token-lengths.csv').open(encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    assert [int(row['tokens_dropped']) for row in rows[:3]] == [0, 0, 1]
    for doc_id, expected in [('511', 0), ('512', 0), ('513', 1), ('unicode', 2), ('title', 2)]:
        result = tc.inspect_document(corpus, Tokenizer(), doc_id=doc_id)
        original = tc.encoder_text(tc.document(next(row for row in corpus if row['_id'] == doc_id)))
        assert result['kept_text'] + result['dropped_text'] == original
        assert result['tokens_dropped'] == expected
        assert bool(result['dropped_text']) == bool(expected)
    assert 'thuốc' in tc.inspect_document(corpus, Tokenizer(), doc_id='unicode')['dropped_text']
    with pytest.raises(ValueError, match='exactly one'):
        tc.inspect_document(corpus, Tokenizer())
    with pytest.raises(ValueError, match='Unknown'):
        tc.inspect_document(corpus, Tokenizer(), doc_id='absent')


def test_audit_rejects_duplicates_and_empty_corpus(tmp_path):
    with pytest.raises(ValueError, match='Duplicate'):
        tc.audit_corpus([docs()[0], docs()[0]], Tokenizer(), tmp_path / 'dup', identity())
    assert not (tmp_path / 'dup/summary.json').exists()
    with pytest.raises(ValueError, match='no usable'):
        tc.audit_corpus([docs()[1]], Tokenizer(), tmp_path / 'empty', identity())


def test_config_status_audit_validation(tmp_path):
    config = configuration(tmp_path)
    result = tc.status(config)
    assert result['audit_present'] and not Path(config['root']).exists()
    tc.validate_audit(config)
    with pytest.raises(ValueError, match='model_revision'):
        tc.validate_audit({**config, 'model_revision': 'different'})
    with pytest.raises(ValueError, match='max_length'):
        tc.validate_audit({**config, 'max_length': 256})
    with (Path(config['audit']) / 'token-lengths.csv').open('a') as file:
        file.write('corrupt')
    with pytest.raises(ValueError, match='checksum'):
        tc.validate_audit(config)
    write_json(tmp_path / 'bad.json', {'api_key': 'never-public'})
    with pytest.raises(ValueError, match='Secrets'):
        tc.load_config(tmp_path / 'bad.json')


def test_resume_flat_and_runtime_roundtrip(tmp_path):
    config = configuration(tmp_path)
    encoder, store = Encoder(), store_for(config, tmp_path)
    deadlines = iter([False, True])
    state = tc.resume(config, store, docs(), lambda: encoder, deadline=lambda: next(deadlines, False))
    assert state['vectors'] == 2 and len(state['shards']) == 1
    assert encoder.calls == ['Alpha first body', 'second body']
    state = tc.resume(config, store, encoder_factory=lambda: encoder)
    assert state['stage'] == 'complete' and state['passages'] == 4
    assert encoder.calls == ['Alpha first body', 'second body', 'Only title ', 'Unicode Tiếng Việt 🦠']
    root = Path(config['root'])
    manifest = tc.verify_artifact(root)
    assert manifest['model_revision'] == 'model-sha' and manifest['index'] == 'IndexFlatIP'
    retriever = ContrieverRetriever(root / 'artifact', encoder=encoder, faiss_device="cpu")
    try:
        query = 'Alpha first body'
        hits = retriever.retrieve(query, 3)
        vectors = np.concatenate([tc.read_shard(root, entry)[1] for entry in state['shards']])
        expected = vectors @ encoder.encode([query])[0]
        np.testing.assert_allclose([hit.score for hit in hits], sorted(expected, reverse=True)[:3])
        assert hits[0].doc_id == 'a'
    finally:
        retriever.close()
    before = len(encoder.calls)
    tc.resume(config, store, encoder_factory=lambda: pytest.fail('Completed run must not load a model'))
    assert len(encoder.calls) == before
    assert len(store.backend.datasets['testowner/exit-trec-test-artifact']) == 1
    metadata = tc.read_json(store.backend.datasets['testowner/exit-trec-test-artifact'][0]['folder'] / 'dataset-metadata.json')
    assert 'TREC-COVID' in metadata['description'] and 'dpr/wikipedia' not in metadata['description']


def test_restore_checkpoint_and_reject_changes(tmp_path):
    config = configuration(tmp_path)
    store, encoder = store_for(config, tmp_path), Encoder()
    deadlines = iter([False, True])
    state = tc.resume(config, store, docs(), lambda: encoder, deadline=lambda: next(deadlines, False))
    source = store.backend.datasets['testowner/exit-trec-test-checkpoint'][-1]['folder']
    restored = {**config, 'root': str(tmp_path / 'restored'), 'checkpoint_input': str(source)}
    other = store_for(restored, tmp_path, store.backend)
    new_encoder = Encoder()
    complete = tc.resume(restored, other, encoder_factory=lambda: new_encoder)
    assert complete['stage'] == 'complete' and new_encoder.calls == ['Only title ', 'Unicode Tiếng Việt 🦠']
    with pytest.raises(ValueError, match='changed'):
        tc.resume({**restored, 'shard_size': 3}, store_for({**restored, 'shard_size': 3}, tmp_path, store.backend))
    entry = state['shards'][0]
    vector_file = next(name for name in entry['files'] if name.endswith('.npy'))
    (Path(config['root']) / 'embeddings' / vector_file).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        tc.resume(config, store, encoder_factory=lambda: encoder)


@pytest.mark.parametrize('kind', ['checkpoint', 'artifact'])
def test_upload_failure_keeps_local_progress(tmp_path, kind):
    config = configuration(tmp_path)
    store = store_for(config, tmp_path)
    store.backend.fail_kind = kind
    encoder = Encoder()
    with pytest.raises(RuntimeError, match='not confirmed'):
        tc.resume(config, store, docs(), lambda: encoder)
    root = Path(config['root'])
    assert (root / 'state.json').exists()
    assert list((root / 'uploads').glob(kind + '-*'))
    state = tc.read_json(root / 'state.json')
    if kind == 'artifact':
        assert state['stage'] == 'complete'
    store.backend.fail_kind = None
    before = len(encoder.calls)
    tc.resume(config, store, encoder_factory=lambda: encoder)
    if kind == 'artifact':
        assert len(encoder.calls) == before
    assert tc.read_json(root / 'state.json')['stage'] == 'complete'


def test_source_hash_and_pilot_limit(tmp_path):
    config = configuration(tmp_path)
    root = Path(config['root'])
    root.mkdir()
    changed = docs()
    changed[0] = {**changed[0], 'text': 'changed'}
    with pytest.raises(ValueError, match='differ from audit'):
        tc.prepare_sqlite(changed, tc.validate_audit(config), config)
    assert not (root / 'corpus.sqlite').exists()
    pilot = {**config, 'limit': 1}
    state = tc.resume(pilot, store_for(pilot, tmp_path), docs(), Encoder)
    assert state['vectors'] == state['passages'] == 1
    tc.verify_artifact(root)


def test_cuda_oom_halves_batches_and_propagates_other_errors(monkeypatch):
    from types import SimpleNamespace
    emptied = []
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: emptied.append(True))))
    class SmallGPU(Encoder):
        device = 'cuda:0'
        def encode(self, texts):
            if len(texts) > 1:
                raise RuntimeError('CUDA out of memory')
            return super().encode(texts)
    gpu = SmallGPU()
    vectors, size = tc.encode_batches(gpu, ['a', 'b', 'c'], 4)
    assert vectors.shape == (3, 768) and size == 1 and len(emptied) == 2
    class BrokenGPU(SmallGPU):
        def encode(self, texts):
            raise RuntimeError('CUDA out of memory')
    with pytest.raises(RuntimeError, match='out of memory'):
        tc.encode_batches(BrokenGPU(), ['a'], 1)
    class Invalid(Encoder):
        def encode(self, texts):
            return np.full((len(texts), 768), np.nan)
    with pytest.raises(ValueError, match='Invalid encoder'):
        tc.encode_batches(Invalid(), ['a'], 1)


def test_shared_query_encoder_masks_padding_without_normalizing(monkeypatch):
    """Exercise production pooling with padding sentinels, without loading torch."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    from retrieval.runtime import QueryEncoder

    class Tensor(np.ndarray):
        def unsqueeze(self, axis):
            return np.expand_dims(self, axis)
        def bool(self):
            return self.astype(bool)
        def masked_fill(self, mask, value):
            return np.where(mask, value, self).view(Tensor)
        def float(self):
            return self.astype('float32')
        def cpu(self):
            return self
        def numpy(self):
            return np.asarray(self)

    class Tokens(dict):
        def to(self, device):
            return self

    received = []
    def tokenize(texts, **kwargs):
        received.append((texts, kwargs))
        return Tokens(attention_mask=np.array([[1, 1, 0], [1, 0, 0]]).view(Tensor))
    hidden = np.array([[[1., 3.], [3., 5.], [999., 999.]],
                       [[4., 6.], [999., 999.], [999., 999.]]]).view(Tensor)
    encoder = QueryEncoder.__new__(QueryEncoder)
    encoder.device, encoder.tokenizer = 'cpu', tokenize
    encoder.model = lambda **tokens: SimpleNamespace(last_hidden_state=hidden)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(inference_mode=nullcontext))
    result = encoder.encode(['title first', 'title second'])
    np.testing.assert_array_equal(result, [[2., 4.], [4., 6.]])
    assert result.dtype == np.float32
    assert received[0][1]['truncation'] is True and received[0][1]['max_length'] == 512


def test_periodic_checkpoint_and_interrupted_shard_retry(tmp_path):
    config = configuration(tmp_path)
    config['shard_size'] = 1
    store = store_for(config, tmp_path)
    class Clock:
        value = 0
        def __call__(self):
            return self.value
    clock = Clock()
    class SlowEncoder(Encoder):
        def encode(self, texts):
            clock.value += 1800
            return super().encode(texts)
    encoder = SlowEncoder()
    deadlines = iter([False, True])
    tc.resume(config, store, docs(), lambda: encoder, clock=clock, deadline=lambda: next(deadlines, False))
    root = Path(config['root'])
    # Interrupted write of the next shard has no state commit and must be retried.
    (root / 'embeddings/shard-000001.npy').write_bytes(b'incomplete')
    tc.resume(config, store, encoder_factory=lambda: encoder, clock=clock)
    versions = store.backend.datasets['testowner/exit-trec-test-checkpoint']
    progresses = [tc.read_json(item['folder'] / 'snapshot.json')['progress']['vectors'] for item in versions]
    assert set([0, 1, 2, 3, 4]) <= set(progresses)
    assert len(encoder.calls) == 4
    tc.verify_artifact(root)


def test_interrupted_restore_can_resume(tmp_path, monkeypatch):
    config = configuration(tmp_path)
    store = store_for(config, tmp_path)
    deadlines = iter([False, True])
    tc.resume(config, store, docs(), Encoder, deadline=lambda: next(deadlines, False))
    source = store.backend.datasets['testowner/exit-trec-test-checkpoint'][-1]['folder']
    restored = {**config, 'root': str(tmp_path / 'restored'), 'checkpoint_input': str(source)}
    prepared = tc.preparation_identity(tc.validate_audit(config), config)
    original = shutil.copyfile
    def interrupted(src, dst, **kwargs):
        if Path(src).name.endswith('.npy'):
            raise OSError('interrupted copy')
        return original(src, dst, **kwargs)
    monkeypatch.setattr(tc.shutil, 'copyfile', interrupted)
    with pytest.raises(OSError, match='interrupted'):
        tc.restore_input(restored, prepared)
    assert not (Path(restored['root']) / 'state.json').exists()
    monkeypatch.setattr(tc.shutil, 'copyfile', original)
    tc.restore_input(restored, prepared)
    tc.validate_state(Path(restored['root']), tc.read_json(Path(restored['root']) / 'state.json'), prepared)


def test_notebook_python_cells_are_valid():
    import ast
    root = Path(__file__).resolve().parents[1]
    for name in ('audit', 'prepare'):
        notebook = json.loads((root / f'notebooks/kaggle_trec_covid_{name}.ipynb').read_text(encoding='utf-8'))
        assert len({cell['id'] for cell in notebook['cells']}) == len(notebook['cells'])
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                assert cell['outputs'] == [] and cell['execution_count'] is None
                source = ''.join(cell['source'])
                ast.parse('\n'.join(line for line in source.splitlines() if not line.startswith('%')))
