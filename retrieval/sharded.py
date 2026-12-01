"""Sequential FAISS shards with a disk-backed preflight and resumable export.

Mapping files follow Indexer.serialize's trusted pickle format.
"""
import gc
import hashlib
import json
import pickle
import re
import sqlite3
import tempfile
from pathlib import Path

from .runtime import QueryEncoder, RetrievedPassage
from .storage import Corpus, digest, write_json


def discover(folder):
    folder = Path(folder)
    indexes, mappings = {}, {}
    for path in folder.glob('index*.faiss'):
        match = re.fullmatch(r'index_(meta_)?(\d+)\.faiss', path.name)
        if match:
            target = mappings if match[1] else indexes
            number = int(match[2])
            if number in target:
                raise ValueError(f'Ambiguous shard {number}')
            target[number] = path
    if not indexes or set(indexes) != set(mappings):
        raise ValueError('Missing index/mapping pairs')
    if sorted(indexes) != list(range(len(indexes))):
        raise ValueError('Shard numbers must be contiguous from 00')
    return [(indexes[i], mappings[i]) for i in sorted(indexes)]


def load_mapping(path):
    with path.open('rb') as stream:
        ids = pickle.load(stream)
    if not isinstance(ids, (list, tuple)):
        # Older Contriever artifacts may use a one-dimensional numpy array.
        if getattr(ids, 'ndim', None) != 1:
            raise ValueError(f'Expected an ID sequence: {path}')
    return ids


def identity(artifact, pairs):
    import faiss
    artifact = Path(artifact)
    manifest = json.loads((artifact / 'manifest.json').read_text())
    if not manifest.get('complete') or manifest.get('dimension') != 768:
        raise ValueError('Incomplete or incompatible corpus artifact')
    return {
        'version': 1,
        'faiss_version': faiss.__version__,
        'manifest': digest(artifact / 'manifest.json'),
        'corpus': digest(artifact / 'corpus.sqlite'),
        'encoder': {'model': manifest['model'], 'revision': manifest.get('model_revision'),
                    'pooling': 'attention_mask_mean', 'max_length': 512},
        'shards': [{'index': p.name, 'index_sha256': digest(p),
                    'mapping': m.name, 'mapping_sha256': digest(m)} for p, m in pairs],
    }


def validate(artifact, pairs, report_path, expected):
    """Check every mapping ID before encoding/search. Cache only by content hashes."""
    import faiss
    report_path = Path(report_path)
    if report_path.exists():
        cached = json.loads(report_path.read_text())
        if cached.get('identity') == expected and cached.get('complete'):
            print('Mapping validation: verified report reused', flush=True)
            return cached
    report_path.parent.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(Path(artifact) / 'corpus.sqlite')
    try:
        with tempfile.TemporaryDirectory(dir=report_path.parent) as temp:
            seen = sqlite3.connect(str(Path(temp) / 'seen.sqlite'))
            try:
                seen.execute('CREATE TABLE ids(id TEXT PRIMARY KEY)')
                reports, total = [], 0
                for path, meta in pairs:
                    print(f'Validating {path.name}', flush=True)
                    index = faiss.read_index(str(path))
                    try:
                        ids = load_mapping(meta)
                        if index.d != 768 or not index.is_trained:
                            raise ValueError(f'Invalid dimension/training: {path.name}')
                        if index.metric_type != faiss.METRIC_INNER_PRODUCT:
                            raise ValueError(f'Expected inner product: {path.name}')
                        if index.ntotal != len(ids) or not len(ids):
                            raise ValueError(f'Vector/mapping count mismatch or empty shard: {path.name}')
                        if isinstance(index, faiss.IndexIDMap):
                            raise ValueError('IndexIDMap labels are not positional mapping offsets')
                        for start in range(0, len(ids), 500):
                            chunk = [str(x) for x in ids[start:start + 500]]
                            if any(x is None or not str(x).strip() for x in ids[start:start + 500]):
                                raise ValueError(f'Empty mapping ID: {meta.name}')
                            try:
                                seen.executemany('INSERT INTO ids VALUES(?)', ((x,) for x in chunk))
                            except sqlite3.IntegrityError as exc:
                                raise ValueError(f'Duplicate passage ID: {meta.name}') from exc
                            corpus.get_many(chunk)
                            if start % 100000 == 0:
                                print(f'{meta.name}: checked {min(start + 500, len(ids)):,}/{len(ids):,} IDs', flush=True)
                        seen.commit()
                        reports.append({'index': path.name, 'vectors': index.ntotal,
                                        'dimension': index.d, 'type': type(index).__name__,
                                        'metric': index.metric_type,
                                        'nprobe': getattr(index, 'nprobe', None)})
                        total += index.ntotal
                    finally:
                        del index
                        if 'ids' in locals():
                            del ids
                        gc.collect()
                count = corpus.connection.execute('SELECT COUNT(*) FROM passages').fetchone()[0]
                if total != count:
                    raise ValueError(f'Corpus coverage mismatch: {total} unique IDs / {count} passages')
            finally:
                seen.close()
        report = {'complete': True, 'identity': expected, 'shards': reports,
                  'vectors': total, 'passages': count,
                  'note': 'Checks structure and IDs, not embedding/content provenance. '
                          'Approximate index search settings are unchanged.'}
        write_json(report_path, report)
        return report
    finally:
        corpus.close()


class ShardedRetriever:
    def __init__(self, artifact, index_dir, report_path, device="cuda:0", encoder=None,
                 faiss_device="cuda", faiss_gpus=(0, 1), single=False):
        self.artifact = Path(artifact)
        self.pairs = [(self.artifact / "index.faiss", self.artifact / "index_meta.faiss")] if single else discover(index_dir)
        from .gpu import preflight
        self.faiss_device, self.faiss_gpus = faiss_device, tuple(faiss_gpus)
        preflight(faiss_device, self.faiss_gpus[:1] if single else self.faiss_gpus)
        self.single = single
        self.identity = identity(artifact, self.pairs)
        self.validation = validate(artifact, self.pairs, report_path, self.identity)
        if faiss_device == 'cuda':
            from .gpu import check_index_types
            check_index_types(self.validation)
        self.fingerprint = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest()
        self.device, self.encoder = device, encoder
        self.corpus = Corpus(self.artifact / 'corpus.sqlite')

    def get_encoder(self):
        if self.encoder is None:
            info = self.identity['encoder']
            self.encoder = QueryEncoder(info['model'], info['revision'], self.device)
        return self.encoder

    def release_encoder(self):
        self.encoder = None
        gc.collect()
        import sys
        if 'torch' in sys.modules:
            torch = sys.modules['torch']
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def search(index, ids, vectors, k, shard):
        import numpy as np
        vectors = np.ascontiguousarray(vectors, dtype='float32')
        if vectors.ndim != 2 or vectors.shape[1] != index.d or not np.isfinite(vectors).all():
            raise ValueError('Invalid query vectors')
        scores, positions = index.search(vectors, min(k, index.ntotal))
        return [[[float(score), shard, int(pos), str(ids[pos])]
                 for score, pos in zip(row_scores, row_positions) if pos >= 0]
                for row_scores, row_positions in zip(scores, positions)]

    def passages(self, candidates, k):
        ranked = sorted(candidates, key=lambda x: (-x[0], x[1], x[2]))[:k]
        rows = self.corpus.get_many([x[3] for x in ranked])
        return [RetrievedPassage(*row, hit[0]) for row, hit in zip(rows, ranked)]

    def retrieve(self, query, top_k=20):
        return self.retrieve_batch([query], top_k)[0]

    def retrieve_batch(self, queries, top_k=20):
        import faiss
        if top_k <= 0 or any(not isinstance(q, str) or not q.strip() for q in queries):
            raise ValueError('Invalid query or top_k')
        if not queries:
            return []
        vectors = self.get_encoder().encode(queries)
        self.release_encoder()
        from .gpu import run_workers
        import numpy as np
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            np.save(folder / 'queries-000000000.npy', vectors, allow_pickle=False)
            run_workers(self, folder, 1, top_k)
            candidates = [[] for _ in queries]
            for shard in range(len(self.pairs)):
                hits = json.loads((folder / f'hits-{shard:03d}-000000000.json').read_text())
                for result, row in zip(candidates, hits):
                    result.extend(row)
        return [self.passages(row, top_k) for row in candidates]

    def close(self):
        self.corpus.close()
        self.release_encoder()


def export_sharded(retriever, source, output, top_k=20, batch_size=16, deadline=lambda: False):
    import faiss
    import numpy as np
    source, output = Path(source), Path(output)
    if top_k <= 0 or batch_size <= 0:
        raise ValueError('top_k and batch_size must be positive')
    root = output.with_name(output.name + '.shards')
    root.mkdir(parents=True, exist_ok=True)
    # Encoder cache is independent of index, backend and GPU allocation.
    cache_key = {'input': digest(source), 'encoder': retriever.identity['encoder'], 'batch_size': batch_size}
    cache_hash = hashlib.sha256(json.dumps(cache_key, sort_keys=True).encode()).hexdigest()
    cache = output.parent / '.query-embeddings' / cache_hash
    cache.mkdir(parents=True, exist_ok=True)
    folder = root / 'search'
    folder.mkdir(parents=True, exist_ok=True)
    config = {'version': 1, 'input': digest(source), 'artifact': retriever.fingerprint,
              'top_k': top_k, 'batch_size': batch_size,
              'search': {'device': retriever.faiss_device, 'gpus': list(retriever.faiss_gpus), 'float16': False}}
    config_path = root / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Resume input/configuration changed; select a new output')
    write_json(config_path, config)
    with source.open(encoding='utf-8') as stream:
        records = json.load(stream) if source.suffix == '.json' else [json.loads(line) for line in stream if line.strip()]
    if not isinstance(records, list) or not records:
        raise ValueError('Expected nonempty question records')
    for record in records:
        if not isinstance(record.get('answers'), list) or not isinstance(record.get('question'), str) or not record['question'].strip():
            raise ValueError('Each record needs a nonempty question and answers list')
    batches = [records[i:i + batch_size] for i in range(0, len(records), batch_size)]
    for number, batch in enumerate(batches):
        target = folder / f'queries-{number:09d}.npy'
        if not target.exists():
            import shutil
            cached = cache / target.name
            if cached.exists():
                shutil.copyfile(cached, target.with_suffix('.tmp'))
                target.with_suffix('.tmp').replace(target)
        if not target.exists():
            print(f'Encoding batch {number + 1}/{len(batches)}', flush=True)
            vectors = np.asarray(retriever.get_encoder().encode([r['question'] for r in batch]), dtype='float32')
            if vectors.shape != (len(batch), 768) or not np.isfinite(vectors).all():
                raise ValueError('Invalid encoded question vectors')
            temporary = target.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                np.save(stream, vectors, allow_pickle=False)
            temporary.replace(target)
            import shutil
            shutil.copyfile(target, cached.with_suffix('.tmp'))
            cached.with_suffix('.tmp').replace(cached)
        if deadline():
            retriever.release_encoder()
            return False
    retriever.release_encoder()
    from .gpu import run_workers
    if not run_workers(retriever, folder, len(batches), top_k, deadline):
        return False
    print('Merging global Top-k and fetching SQLite passages', flush=True)
    temporary = output.with_name(output.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        for number, batch in enumerate(batches):
            candidates = [[] for _ in batch]
            for shard in range(len(retriever.pairs)):
                hits = json.loads((folder / f'hits-{shard:03d}-{number:09d}.json').read_text())
                for result, row in zip(candidates, hits):
                    result.extend(row)
            for record, hits in zip(batch, candidates):
                passages = retriever.passages(hits, top_k)
                ctxs = [{'id': p.doc_id, 'title': p.title, 'text': p.text, 'score': p.score} for p in passages]
                stream.write(json.dumps({**record, 'ctxs': ctxs}, ensure_ascii=False) + '\n')
            if deadline():
                return False
    temporary.replace(output)
    return True
