"""Audit and prepare TREC-COVID independently of the Wikipedia workflow.

python -m retrieval.trec_covid --help
Imports do not download data, load torch, authenticate, or create directories.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import sqlite3
import time
from pathlib import Path

from .storage import digest, write_json
from .progress import activity

DATASET = 'BeIR/trec-covid'
MODEL = 'facebook/contriever-msmarco'
ENCODING = {'join': 'title + space + text if title else text',
            'max_length': 512, 'add_special_tokens': True,
            'truncation_side': 'right', 'pooling': 'masked_mean',
            'normalize': False, 'dtype': 'float32', 'dimension': 768}
DEFAULTS = {'owner': 'YOUR_USERNAME', 'dataset_prefix': 'exit-trec-covid-retrieval',
            'public': True, 'root': '/kaggle/working/trec-covid-retrieval',
            'audit': '/kaggle/working/trec-covid-audit', 'checkpoint_input': None,
            'dataset': DATASET, 'dataset_revision': None, 'model': MODEL,
            'model_revision': None, 'max_length': 512, 'batch_size': 32,
            'shard_size': 4096, 'device': 'cuda:0', 'threads': 4, 'limit': None,
            'checkpoint_minutes': 30, 'time_budget_minutes': 600,
            'upload_timeout_minutes': 90, 'api_check_timeout_minutes': 10,
            'license': 'CC-BY-SA-4.0'}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_config(path):
    raw = read_json(path)
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError('Unknown config keys (credentials belong in Secrets): ' + ', '.join(sorted(unknown)))
    config = {**DEFAULTS, **raw}
    if config['dataset'] != DATASET or config['model'] != MODEL or config['max_length'] != 512:
        raise ValueError('This workflow requires BeIR/trec-covid, Contriever-MSMARCO and 512 tokens')
    if config['public'] is not True:
        raise ValueError('This uploader creates public Datasets only')
    for key in ('batch_size', 'shard_size', 'threads'):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('checkpoint_minutes', 'time_budget_minutes', 'upload_timeout_minutes', 'api_check_timeout_minutes'):
        if not isinstance(config[key], (int, float)) or config[key] <= 0:
            raise ValueError(f'{key} must be positive')
    if config['limit'] is not None and (type(config['limit']) is not int or config['limit'] <= 0):
        raise ValueError('limit must be null or a positive integer')
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{4,38}', config['dataset_prefix']):
        raise ValueError('dataset_prefix must contain 5-39 lowercase letters, numbers or hyphens')
    return config


def document(row):
    identifier = row.get('_id')
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError('Document _id must be a nonempty string')
    title = '' if row.get('title') is None else row['title']
    text = '' if row.get('text') is None else row['text']
    if not isinstance(title, str) or not isinstance(text, str):
        raise ValueError(f'Title/text must be strings: {identifier}')
    return {'_id': identifier, 'title': title, 'text': text}


def encoder_text(row):
    """Shared by audit, inspection, corpus filtering and embedding creation."""
    return row['title'] + ' ' + row['text'] if row['title'] else row['text']


def update_content_hash(hasher, row):
    hasher.update(json.dumps(row, sort_keys=True, ensure_ascii=False).encode('utf-8') + b'\n')


def load_source(dataset_revision=None, model_revision=None):
    """Only tokenizer + corpus; never model weights or torch."""
    from datasets import load_dataset
    from huggingface_hub import dataset_info, model_info
    from transformers import AutoTokenizer
    dataset_revision = dataset_info(DATASET, revision=dataset_revision).sha
    model_revision = model_info(MODEL, revision=model_revision).sha
    with activity('Loading pinned TREC-COVID corpus and tokenizer'):
        corpus = load_dataset(DATASET, 'corpus', split='corpus', revision=dataset_revision)
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=model_revision, use_fast=True)
    tokenizer.truncation_side = 'right'
    identity = {'dataset': DATASET, 'dataset_config': 'corpus', 'split': 'corpus',
                'dataset_revision': dataset_revision, 'model': MODEL,
                'model_revision': model_revision, 'encoding': dict(ENCODING)}
    return corpus, tokenizer, identity


def audit_corpus(corpus, tokenizer, output, identity, batch_size=256):
    """Write CSVs incrementally. summary.json is the final completion marker."""
    import numpy as np
    if batch_size <= 0 or identity['encoding'] != ENCODING:
        raise ValueError('Invalid audit configuration')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'summary.json').exists():
        raise ValueError('Audit already exists; use a fresh output directory')
    fields = ['row_index', 'doc_id', 'n_tokens', 'tokens_dropped', 'empty_input']
    lengths, longest, seen, content_hash = [], [], set(), hashlib.sha256()
    empty, dropped, truncated = 0, 0, 0
    paths = [output / 'token-lengths.csv', output / 'truncated-documents.csv']
    with activity('Auditing all document token lengths'), \
            paths[0].with_suffix('.csv.tmp').open('w', encoding='utf-8', newline='') as all_file, \
            paths[1].with_suffix('.csv.tmp').open('w', encoding='utf-8', newline='') as long_file:
        writers = [csv.DictWriter(file, fieldnames=fields) for file in (all_file, long_file)]
        for writer in writers:
            writer.writeheader()
        for start in range(0, len(corpus), batch_size):
            docs = [document(corpus[i]) for i in range(start, min(start + batch_size, len(corpus)))]
            texts = [encoder_text(row) for row in docs]
            encoded = tokenizer(texts, add_special_tokens=True, truncation=False, padding=False,
                                return_length=True, return_attention_mask=False, return_token_type_ids=False)
            for offset, (row, text, count) in enumerate(zip(docs, texts, encoded['length'])):
                if row['_id'] in seen:
                    raise ValueError(f'Duplicate document ID: {row["_id"]}')
                seen.add(row['_id'])
                update_content_hash(content_hash, row)
                blank = not text.strip()
                lost = max(0, count - 512) if not blank else 0
                entry = dict(zip(fields, [start + offset, row['_id'], int(count), int(lost), blank]))
                writers[0].writerow(entry)
                if blank:
                    empty += 1
                    continue
                lengths.append(count)
                dropped += lost
                if lost:
                    truncated += 1
                    writers[1].writerow(entry)
                longest = sorted(longest + [entry], key=lambda x: (-x['n_tokens'], x['row_index']))[:20]
            print(f'AUDIT: {start + len(docs):,}/{len(corpus):,} documents', flush=True)
    if not lengths:
        raise ValueError('Corpus has no usable documents')
    for path in paths:
        os.replace(path.with_suffix('.csv.tmp'), path)
    quantiles = dict(zip(['p50', 'p90', 'p95', 'p99', 'max'],
                        [float(x) for x in np.percentile(lengths, [50, 90, 95, 99, 100])]))
    summary = {'format': 1, 'identity': identity, 'source_sha256': content_hash.hexdigest(),
               'documents': len(corpus), 'empty_inputs': empty, 'valid_documents': len(lengths),
               'truncated_documents': truncated, 'truncated_fraction': truncated / len(lengths),
               'tokens_dropped': int(dropped), 'token_percentiles': quantiles, 'longest': longest,
               'special_tokens': tokenizer.num_special_tokens_to_add(pair=False),
               'files': {p.name: digest(p) for p in paths}}
    write_json(output / 'revisions.json', identity)
    summary['files']['revisions.json'] = digest(output / 'revisions.json')
    write_json(output / 'summary.json', summary)
    return summary


def inspect_document(corpus, tokenizer, row_index=None, doc_id=None):
    if (row_index is None) == (doc_id is None):
        raise ValueError('Choose exactly one row_index or doc_id')
    if doc_id is not None:
        row_index = next((i for i in range(len(corpus)) if corpus[i]['_id'] == doc_id), None)
        if row_index is None:
            raise ValueError(f'Unknown document ID: {doc_id}')
    row = document(corpus[row_index])
    text = encoder_text(row)
    if tokenizer.truncation_side != 'right':
        raise ValueError('Inspection requires right truncation')
    encoded = tokenizer(text, add_special_tokens=False, truncation=False, padding=False,
                        return_offsets_mapping=True)
    budget = 512 - tokenizer.num_special_tokens_to_add(pair=False)
    offsets = encoded['offset_mapping']
    cut = offsets[budget][0] if len(offsets) > budget else len(text)
    return {'row_index': row_index, 'doc_id': row['_id'], 'title': row['title'],
            'n_tokens': len(encoded['input_ids']) + tokenizer.num_special_tokens_to_add(pair=False),
            'tokens_dropped': max(0, len(offsets) - budget),
            'kept_text': text[:cut], 'dropped_text': text[cut:]}


def validate_audit(config):
    folder = Path(config['audit'])
    summary = read_json(folder / 'summary.json')
    identity = summary['identity']
    if summary.get('format') != 1 or identity['encoding'] != ENCODING:
        raise ValueError('Audit encoding configuration differs; audit again')
    for key in ('dataset', 'model', 'dataset_revision', 'model_revision'):
        if config.get(key) is not None and config[key] != identity[key]:
            raise ValueError(f'Audit {key} differs; audit again')
    if identity.get('dataset_config') != 'corpus' or identity.get('split') != 'corpus':
        raise ValueError('Audit must cover the full corpus split')
    if config['max_length'] != ENCODING['max_length']:
        raise ValueError('Audit max_length differs')
    for name in ('token-lengths.csv', 'truncated-documents.csv', 'revisions.json'):
        if digest(folder / name) != summary['files'][name]:
            raise ValueError(f'Audit checksum mismatch: {name}')
    return summary


def preparation_identity(summary, config):
    return {'audit_identity': summary['identity'], 'source_sha256': summary['source_sha256'],
            'audit_sha256': fingerprint(summary), 'limit': config['limit'],
            'shard_size': config['shard_size'], 'index': 'IndexFlatIP'}


def store_config(config, identity=None):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', config['owner']) or config['owner'] == 'YOUR_USERNAME':
        raise ValueError('Set owner to your actual Kaggle username')
    return {**config, 'config_id': fingerprint(identity or {'workflow': 'trec-covid-api-check'}),
            'dataset_description': (
                'TREC-COVID retrieval artifacts for EXIT. Source: '
                'https://huggingface.co/datasets/BeIR/trec-covid (BEIR; CC BY-SA 4.0). '
                'Original document IDs, titles and texts are preserved. Embeddings are newly generated '
                'with https://huggingface.co/facebook/contriever-msmarco, not Wikipedia embeddings. '
                'See the included manifest for pinned revisions, truncation and preprocessing. '
                'This is an implementation profile, not a claim of exact EXIT paper reproduction.')}


def status(config):
    """Local-only, read-only; no imports of models/Kaggle and no mkdir."""
    root = Path(config['root'])
    state = read_json(root / 'state.json') if (root / 'state.json').exists() else {}
    return {'root': str(root), 'audit_present': (Path(config['audit']) / 'summary.json').exists(),
            'state': state, 'artifact_complete': state.get('stage') == 'complete' and (root / 'artifact/manifest.json').exists(),
            'receipts': read_json(root / 'receipts.json') if (root / 'receipts.json').exists() else {}}


def publish(config, state, kind, store):
    """Allowlisted flat upload filenames; state is already committed locally."""
    from .kaggle_store import make_snapshot
    root = Path(config['root'])
    files = {'state.json': (root / 'state.json', 'state.json'),
             'corpus.sqlite': (root / 'corpus.sqlite', 'corpus.sqlite'),
             'audit-summary.json': (root / 'audit-summary.json', 'audit-summary.json')}
    for entry in state['shards']:
        for name in entry['files']:
            files[name] = (root / 'embeddings' / name, 'embeddings/' + name)
    if kind == 'artifact':
        for name in ('corpus.sqlite', 'index.faiss', 'index_meta.faiss', 'manifest.json'):
            files['artifact-' + name] = (root / 'artifact' / name, 'artifact/' + name)
    folder = make_snapshot(store.config, kind, files,
                           {'stage': state['stage'], 'vectors': state['vectors']})
    receipt = store.publish(folder)  # Failed upload retains immutable staging.
    receipts_path = root / 'receipts.json'
    receipts = read_json(receipts_path) if receipts_path.exists() else {}
    receipts[kind] = receipt
    write_json(receipts_path, receipts)
    shutil.rmtree(folder)
    return receipt


def restore_input(config, identity):
    from .kaggle_store import restore_snapshot
    source = Path(config['checkpoint_input'])
    manifest = read_json(source / 'snapshot.json')
    if manifest.get('kind') not in ('checkpoint', 'artifact'):
        raise ValueError('Attach a TREC-COVID checkpoint or artifact snapshot')
    # A restored state.json is the commit marker too. If copying is interrupted,
    # rerunning can verify/copy the other files before making that marker visible.
    manifest['files'] = dict(sorted(manifest['files'].items(), key=lambda item: item[0] == 'state.json'))
    restore_snapshot(store_config(config, identity), manifest,
                     lambda name, target: shutil.copyfile(source / name, target))


def prepare_sqlite(corpus, summary, config):
    """Validate the complete source before selecting a pilot subset."""
    root = Path(config['root'])
    temporary = root / 'corpus.sqlite.tmp'
    connection = sqlite3.connect(temporary)
    source_hash = hashlib.sha256()
    count, empty = 0, 0
    seen = set()
    try:
        connection.execute('DROP TABLE IF EXISTS passages')
        connection.execute('CREATE TABLE passages(doc_id TEXT PRIMARY KEY,title TEXT NOT NULL,'
                           'text TEXT NOT NULL,source_order INTEGER UNIQUE NOT NULL)')
        with activity('Validating corpus and writing SQLite'), connection:
            for i in range(len(corpus)):
                row = document(corpus[i])
                if row['_id'] in seen:
                    raise ValueError(f'Duplicate document ID: {row["_id"]}')
                seen.add(row['_id'])
                update_content_hash(source_hash, row)
                if not encoder_text(row).strip():
                    empty += 1
                    continue
                if config['limit'] is not None and count >= config['limit']:
                    continue
                connection.execute('INSERT INTO passages VALUES(?,?,?,?)',
                                   (row['_id'], row['title'], row['text'], i))
                count += 1
            if (source_hash.hexdigest() != summary['source_sha256'] or len(corpus) != summary['documents']
                    or empty != summary['empty_inputs']):
                raise ValueError('Corpus contents differ from audit; audit again')
            if count == 0:
                raise ValueError('No usable documents selected')
    finally:
        connection.close()
    os.replace(temporary, root / 'corpus.sqlite')
    return count


def encode_batches(encoder, texts, batch_size):
    """Only CUDA OOM is recoverable; failed batches never advance the cursor."""
    import numpy as np
    parts, offset, current = [], 0, batch_size
    while offset < len(texts):
        try:
            vectors = encoder.encode(texts[offset:offset + current])
        except RuntimeError as exc:
            is_oom = 'out of memory' in str(exc).lower() and str(getattr(encoder, 'device', '')).startswith('cuda')
            if not is_oom or current == 1:
                raise
            current = max(1, current // 2)
            import torch
            torch.cuda.empty_cache()
            print(f'CUDA OOM: retrying with batch_size={current}', flush=True)
            continue
        vectors = np.asarray(vectors, dtype='float32')
        expected = min(current, len(texts) - offset)
        if vectors.shape != (expected, 768) or not np.isfinite(vectors).all():
            raise ValueError('Invalid encoder output: expected finite (batch, 768) vectors')
        parts.append(vectors)
        offset += expected
    return np.concatenate(parts), current


def write_shard(root, number, ids, vectors):
    import numpy as np
    folder = root / 'embeddings'
    folder.mkdir(exist_ok=True)
    stem = f'shard-{number:06d}'
    vector_path, ids_path = folder / (stem + '.npy'), folder / (stem + '.ids.json')
    with vector_path.with_suffix('.npy.tmp').open('wb') as file:
        np.save(file, vectors, allow_pickle=False)
    os.replace(vector_path.with_suffix('.npy.tmp'), vector_path)
    write_json(ids_path, ids)
    return {'count': len(ids), 'files': {p.name: digest(p) for p in (vector_path, ids_path)}}


def read_shard(root, entry):
    import numpy as np
    folder = root / 'embeddings'
    names = list(entry['files'])
    if len(names) != 2 or any(Path(name).name != name for name in names):
        raise ValueError('Invalid embedding shard paths')
    for name, expected in entry['files'].items():
        if digest(folder / name) != expected:
            raise ValueError(f'Shard checksum mismatch: {name}')
    vector_name = next(name for name in names if name.endswith('.npy'))
    ids_name = next(name for name in names if name.endswith('.ids.json'))
    vectors = np.load(folder / vector_name, allow_pickle=False)
    ids = read_json(folder / ids_name)
    if (vectors.dtype != np.float32 or vectors.shape != (entry['count'], 768)
            or len(ids) != entry['count'] or len(set(ids)) != len(ids) or not np.isfinite(vectors).all()):
        raise ValueError('Invalid persisted embedding shard')
    return ids, vectors


def validate_state(root, state, identity):
    if state['identity'] != identity:
        raise ValueError('Preparation source/configuration changed; choose a fresh root')
    if digest(root / 'corpus.sqlite') != state['corpus_sha256']:
        raise ValueError('Corpus checksum mismatch')
    if fingerprint(read_json(root / 'audit-summary.json')) != identity['audit_sha256']:
        raise ValueError('Checkpoint audit summary differs')
    db = sqlite3.connect((root / 'corpus.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
    try:
        rows = db.execute('SELECT doc_id FROM passages ORDER BY source_order').fetchall()
    finally:
        db.close()
    if len(rows) != state['passages']:
        raise ValueError('Corpus count mismatch')
    offset = 0
    for entry in state['shards']:
        ids, _ = read_shard(root, entry)
        if ids != [row[0] for row in rows[offset:offset + len(ids)]]:
            raise ValueError('Shard IDs differ from corpus order')
        offset += len(ids)
    if offset != state['vectors'] or offset > state['passages']:
        raise ValueError('Checkpoint vector count mismatch')


def build_artifact(root, state, summary):
    import faiss
    from utils.src.index import Indexer
    output = root / 'artifact'
    output.mkdir(exist_ok=True)
    index = Indexer(768)
    for entry in state['shards']:
        ids, vectors = read_shard(root, entry)
        index.index_data(ids, vectors)
    if index.index.ntotal != state['passages']:
        raise ValueError('Cannot finalize an incomplete index')
    with activity('Writing Flat FAISS artifact'):
        index.serialize(str(output))
        shutil.copyfile(root / 'corpus.sqlite', output / 'corpus.sqlite')
    versions = {}
    for name in ('numpy', 'faiss-cpu', 'transformers', 'torch', 'datasets'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    manifest = {'complete': True, 'dimension': 768, 'vectors': state['vectors'],
                'passages': state['passages'], 'model': MODEL,
                'model_revision': summary['identity']['model_revision'],
                'identity': state['identity'], 'index': 'IndexFlatIP',
                'metric': 'inner_product', 'versions': versions, 'audit': summary,
                'corpus_sha256': state['corpus_sha256'], 'shards': state['shards'],
                'embedding_directory': '../embeddings',
                'sources': {'corpus': 'https://huggingface.co/datasets/BeIR/trec-covid'},
                'files': {name: digest(output / name) for name in
                          ('corpus.sqlite', 'index.faiss', 'index_meta.faiss')}}
    if index.index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError('Unexpected FAISS metric')
    write_json(output / 'manifest.json', manifest)


def verify_artifact(root):
    """Check source-to-vector order as well as the existing runtime artifact."""
    from .prepare import verify
    import faiss
    from utils.src.index import Indexer
    root = Path(root)
    state, manifest = read_json(root / 'state.json'), read_json(root / 'artifact/manifest.json')
    validate_state(root, state, manifest['identity'])
    if (state['stage'] not in ('indexed', 'complete') or state['vectors'] != state['passages']
            or manifest['shards'] != state['shards'] or manifest['vectors'] != state['vectors']):
        raise ValueError('Artifact/checkpoint mismatch')
    verify(root / 'artifact')
    index = Indexer(768)
    index.deserialize_from(str(root / 'artifact'))
    if not isinstance(index.index, faiss.IndexFlatIP):
        raise ValueError('Expected IndexFlatIP')
    offset = 0
    for entry in state['shards']:
        ids, vectors = read_shard(root, entry)
        if ids != index.index_id_to_db_id[offset:offset + len(ids)]:
            raise ValueError('FAISS ID mapping differs from embeddings')
        import numpy as np
        np.testing.assert_array_equal(index.index.reconstruct_n(offset, len(ids)), vectors)
        offset += len(ids)
    return manifest


def resume(config, store=None, corpus=None, encoder_factory=None, clock=time.monotonic,
           deadline=None):
    """Model/source injection supports offline end-to-end regression tests."""
    from .kaggle_store import DatasetStore
    summary = validate_audit(config)
    identity = preparation_identity(summary, config)
    root = Path(config['root'])
    root.mkdir(parents=True, exist_ok=True)
    started = clock()
    deadline = deadline or (lambda: clock() - started >= config['time_budget_minutes'] * 60)
    if config.get('checkpoint_input') and not (root / 'state.json').exists():
        restore_input(config, identity)
    store = store or DatasetStore(store_config(config, identity))
    if store.config['config_id'] != fingerprint(identity):
        raise ValueError('Uploader configuration differs from preparation')
    state_path = root / 'state.json'
    state = None
    if state_path.exists():
        state = read_json(state_path)
        validate_state(root, state, identity)
    # Reject incompatible local state before performing any remote writes.
    # Every valid invocation still proves read/write before heavy work.
    store.check_api()
    if state is None:
        if corpus is None:
            corpus, _, _ = load_source(summary['identity']['dataset_revision'], summary['identity']['model_revision'])
        count = prepare_sqlite(corpus, summary, config)
        state = {'format': 1, 'identity': identity, 'stage': 'corpus', 'passages': count,
                 'corpus_sha256': digest(root / 'corpus.sqlite'), 'vectors': 0, 'shards': []}
        write_json(root / 'audit-summary.json', summary)
        write_json(state_path, state)
    if state['stage'] in ('indexed', 'complete'):
        verify_artifact(root)
        state['stage'] = 'complete'
        write_json(state_path, state)
        publish(config, state, 'artifact', store)
        return state
    # Saves restored/local progress too, including recovery from a failed upload.
    publish(config, state, 'checkpoint', store)
    last_upload = clock()
    if deadline():
        return state
    if state['vectors'] < state['passages']:
        if encoder_factory is None:
            from .runtime import QueryEncoder
            encoder_factory = lambda: QueryEncoder(MODEL, summary['identity']['model_revision'], config['device'])
        encoder = encoder_factory()
        # Runtime and audit must use the same tokenizer, special tokens and side.
        if hasattr(encoder, 'tokenizer'):
            encoder.tokenizer.truncation_side = 'right'
            if encoder.tokenizer.num_special_tokens_to_add(pair=False) != summary['special_tokens']:
                raise ValueError('Encoder tokenizer differs from audit')
        batch_size = config['batch_size']
        db = sqlite3.connect((root / 'corpus.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
        try:
            cursor = db.execute('SELECT doc_id,title,text FROM passages ORDER BY source_order LIMIT -1 OFFSET ?',
                                (state['vectors'],))
            while True:
                rows = cursor.fetchmany(config['shard_size'])
                if not rows:
                    break
                with activity(f'Encoding shard {len(state["shards"])}'):
                    vectors, batch_size = encode_batches(encoder,
                        [encoder_text({'title': row[1], 'text': row[2]}) for row in rows], batch_size)
                entry = write_shard(root, len(state['shards']), [row[0] for row in rows], vectors)
                state['shards'].append(entry)
                state.update(vectors=state['vectors'] + len(rows), stage='encoding')
                write_json(state_path, state)  # Commit marker comes last.
                print(f'ENCODE: {state["vectors"]:,}/{state["passages"]:,} vectors', flush=True)
                stop = deadline()
                if stop or clock() - last_upload >= config['checkpoint_minutes'] * 60:
                    publish(config, state, 'checkpoint', store)
                    last_upload = clock()
                if stop:
                    return state
        finally:
            db.close()
        del encoder
    state['stage'] = 'encoded'
    write_json(state_path, state)
    publish(config, state, 'checkpoint', store)
    if deadline():
        return state
    import faiss
    faiss.omp_set_num_threads(config['threads'])
    build_artifact(root, state, summary)
    state['stage'] = 'indexed'
    write_json(state_path, state)
    verify_artifact(root)
    state['stage'] = 'complete'
    write_json(state_path, state)
    publish(config, state, 'artifact', store)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['audit', 'inspect', 'check-api', 'status', 'resume', 'verify'])
    parser.add_argument('--config', type=Path, default=Path('configs/trec_covid_kaggle.json'))
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--doc-id')
    choice.add_argument('--row-index', type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == 'audit':
        corpus, tokenizer, identity = load_source(config['dataset_revision'], config['model_revision'])
        result = audit_corpus(corpus, tokenizer, config['audit'], identity)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == 'inspect':
        summary = validate_audit(config)
        corpus, tokenizer, _ = load_source(summary['identity']['dataset_revision'], summary['identity']['model_revision'])
        print(json.dumps(inspect_document(corpus, tokenizer, args.row_index, args.doc_id), ensure_ascii=False, indent=2))
    elif args.command == 'status':
        print(json.dumps(status(config), indent=2))
    elif args.command == 'check-api':
        from .kaggle_store import DatasetStore
        summary = validate_audit(config)
        identity = preparation_identity(summary, config)
        Path(config['root']).mkdir(parents=True, exist_ok=True)
        DatasetStore(store_config(config, identity)).check_api()
    elif args.command == 'resume':
        resume(config)
    else:
        verify_artifact(Path(config['root']))


if __name__ == '__main__':
    main()
