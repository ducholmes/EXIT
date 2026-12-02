"""Small real FAISS fixtures; no models or downloads."""
import json
import pickle
import sqlite3
import sys
from pathlib import Path

import faiss
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval.sharded import ShardedRetriever, discover, export_sharded


def fixture(tmp_path):
    artifact, shards = tmp_path / 'old', tmp_path / 'new'
    artifact.mkdir()
    shards.mkdir()
    db = sqlite3.connect(artifact / 'corpus.sqlite')
    db.execute('CREATE TABLE passages(doc_id TEXT PRIMARY KEY,title TEXT,text TEXT)')
    db.executemany('INSERT INTO passages VALUES(?,?,?)', [(str(i), f't{i}', f'body{i}') for i in range(8)])
    db.commit()
    db.close()
    (artifact / 'manifest.json').write_text(json.dumps({'complete': True, 'dimension': 768,
                                                      'model': 'fake', 'model_revision': None}))
    vectors = np.random.default_rng(42).normal(size=(8, 768)).astype('float32')
    for shard in range(2):
        index = faiss.IndexFlatIP(768)
        index.add(vectors[shard * 4:shard * 4 + 4])
        faiss.write_index(index, str(shards / f'index_{shard:02d}.faiss'))
        (shards / f'index_meta_{shard:02d}.faiss').write_bytes(pickle.dumps([str(i) for i in range(shard * 4, shard * 4 + 4)]))
    class Encoder:
        calls = 0
        def encode(self, questions):
            self.calls += 1
            return np.repeat(vectors[:1], len(questions), axis=0)
    return artifact, shards, vectors, Encoder()


def test_global_results_and_resume(tmp_path, monkeypatch):
    artifact, shards, vectors, encoder = fixture(tmp_path)
    r = ShardedRetriever(artifact, shards, tmp_path / 'report.json', encoder=encoder, faiss_device="cpu")
    source, output = tmp_path / 'questions.jsonl', tmp_path / 'result.jsonl'
    source.write_text('\n'.join(json.dumps({'id': str(i), 'question': 'q', 'answers': ['a']}) for i in range(3)))
    assert not export_sharded(r, source, output, 3, 2, deadline=lambda: True)
    assert not output.exists()
    r.encoder = encoder
    original = faiss.read_index
    loads = []
    def read(path):
        loads.append(path)
        return original(path)
    monkeypatch.setattr(faiss, 'read_index', read)
    checks = iter([False, False, False, False, True])  # encoded batches, then first search batch
    assert not export_sharded(r, source, output, 3, 2, deadline=lambda: next(checks, True))
    assert not output.exists()
    assert export_sharded(r, source, output, 3, 2)
    assert encoder.calls == 2  # one call per question batch, even across resumes
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    index = faiss.IndexFlatIP(768)
    index.add(vectors)
    scores, ids = index.search(vectors[:1], 3)
    assert [row['id'] for row in rows] == ['0', '1', '2']
    assert [p['id'] for p in rows[0]['ctxs']] == [str(i) for i in ids[0]]
    np.testing.assert_allclose([p['score'] for p in rows[0]['ctxs']], scores[0], rtol=1e-5)
    assert len(loads) == 3  # interrupted first shard, then one load per remaining shard
    with pytest.raises(ValueError, match='Resume'):
        export_sharded(r, source, output, 2, 2)
    r.close()


@pytest.mark.parametrize('problem', ['missing_pair', 'duplicate', 'missing_id', 'dimension', 'metric', 'count', 'coverage'])
def test_preflight_rejects(tmp_path, problem):
    artifact, shards, vectors, encoder = fixture(tmp_path)
    mapping = shards / 'index_meta_01.faiss'
    if problem == 'missing_pair':
        mapping.unlink()
    elif problem in ('duplicate', 'missing_id', 'count'):
        ids = {'duplicate': ['0', '5', '6', '7'], 'missing_id': ['99', '5', '6', '7'], 'count': ['4']}[problem]
        mapping.write_bytes(pickle.dumps(ids))
    elif problem == 'coverage':
        db = sqlite3.connect(artifact / 'corpus.sqlite')
        db.execute("INSERT INTO passages VALUES('extra','t','b')")
        db.commit()
        db.close()
    else:
        index = faiss.IndexFlatIP(4) if problem == 'dimension' else faiss.IndexFlatL2(768)
        index.add(np.zeros((4, index.d), dtype='float32'))
        faiss.write_index(index, str(shards / 'index_01.faiss'))
    with pytest.raises(ValueError):
        ShardedRetriever(artifact, shards, tmp_path / 'report.json', encoder=encoder, faiss_device="cpu")
    assert encoder.calls == 0


def test_ties_and_changed_fingerprint(tmp_path):
    artifact, shards, vectors, encoder = fixture(tmp_path)
    r = ShardedRetriever(artifact, shards, tmp_path / 'report.json', encoder=encoder, faiss_device="cpu")
    hits = r.passages([[1., 1, 0, '4'], [1., 0, 1, '1'], [1., 0, 0, '0']], 2)
    assert [p.doc_id for p in hits] == ['0', '1']
    first = r.fingerprint
    r.close()
    mapping = shards / 'index_meta_00.faiss'
    mapping.write_bytes(pickle.dumps(['1', '0', '2', '3']))
    r = ShardedRetriever(artifact, shards, tmp_path / 'report.json', encoder=encoder, faiss_device="cpu")
    assert r.fingerprint != first
    r.close()


def test_query_and_validation_cache(tmp_path, monkeypatch):
    artifact, shards, vectors, encoder = fixture(tmp_path)
    report = tmp_path / 'report.json'
    r = ShardedRetriever(artifact, shards, report, encoder=encoder, faiss_device="cpu")
    first = r.fingerprint
    hits = r.retrieve('question', 7)
    index = faiss.IndexFlatIP(768)
    index.add(vectors)
    _, ids = index.search(vectors[:1], 7)
    assert [p.doc_id for p in hits] == [str(i) for i in ids[0]]
    assert r.retrieve_batch([]) == []
    with pytest.raises(ValueError):
        r.retrieve(' ')
    r.close()
    original = faiss.read_index
    def no_read(path):
        raise AssertionError('matching validation report must avoid reloading indexes')
    monkeypatch.setattr(faiss, 'read_index', no_read)
    r = ShardedRetriever(artifact, shards, report, encoder=encoder, faiss_device="cpu")
    assert r.fingerprint == first
    r.close()
    monkeypatch.setattr(faiss, 'read_index', original)
    db = sqlite3.connect(artifact / 'corpus.sqlite')
    db.execute("UPDATE passages SET text='changed' WHERE doc_id='0'")
    db.commit()
    db.close()
    r = ShardedRetriever(artifact, shards, report, encoder=encoder, faiss_device="cpu")
    assert r.fingerprint != first
    r.close()


def test_2wiki_notebook_compiles():
    notebook = json.loads((Path(__file__).resolve().parents[1] / 'notebooks/kaggle_2wiki_full_pipeline.ipynb').read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            assert cell['outputs'] == [] and cell['execution_count'] is None
            source = ''.join(cell['source'])
            if any(line.lstrip().startswith(('!', '%')) for line in source.splitlines()):
                continue  # Native IPython shell/magic cells are not Python syntax.
            compile(source, '<2wiki-cell>', 'exec')
