"""Two-stage resumable EXIT: parallel compression, then configurable readers.

The coordinator never loads models. Every model lives in a subprocess; process
exit is the memory barrier between stages. Checkpoints are atomic per question.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from retrieval.storage import write_json


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dataset', choices=['2wiki', 'hotpotqa', 'nq', 'triviaqa'], default='2wiki')
    p.add_argument('--split', default='dev')
    p.add_argument('--top-k', type=int, choices=[5, 20], default=5)
    p.add_argument('--gpus', default='0,1')
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--compression-base-model', default='google/gemma-2b-it')
    p.add_argument('--compression-model', default='doubleyyh/exit-gemma-2b')
    p.add_argument('--reader-model', default='meta-llama/Llama-3.1-8B-Instruct')
    p.add_argument('--compression-base-revision')
    p.add_argument('--compression-revision')
    p.add_argument('--reader-revision')
    p.add_argument('--compression-compute-dtype', choices=['float32', 'float16', 'bfloat16'], default='float32')
    p.add_argument('--reader-dtype', choices=['float32', 'float16', 'bfloat16'], default='float16')
    p.add_argument('--reader-mode', choices=['sharded', 'parallel'], default='sharded',
                   help='sharded: one GPU-only reader across GPUs; parallel: one reader per GPU with CPU offload')
    p.add_argument('--reader-gpu-memory-fraction', type=float, default=.85)
    quant = p.add_mutually_exclusive_group()
    quant.add_argument('--load-in-4bit', action='store_true')
    quant.add_argument('--no-4bit', action='store_false', dest='load_in_4bit')
    p.set_defaults(load_in_4bit=False)
    p.add_argument('--max-new-tokens', type=int, default=100)
    p.add_argument('--latency-repeats', type=int, default=1)
    p.add_argument('--limit', type=int)
    p.add_argument('--cache-dir', default='./cache')
    p.add_argument('--resume-from', type=Path, help='Legacy result JSONL; companion .progress.json required')
    p.add_argument('--confirm-legacy-compression-settings', action='store_true')
    # Internal worker entry, keeping Python/CUDA initialization out of coordinator.
    p.add_argument('--worker', choices=['compress', 'read'], help=argparse.SUPPRESS)
    p.add_argument('--worker-slot', type=int, default=0, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    args.worker_args = list(sys.argv[1:] if argv is None else argv)
    try:
        args.gpu_ids = tuple(int(x) for x in args.gpus.split(','))
    except ValueError:
        p.error('--gpus must contain comma-separated GPU IDs')
    if not args.gpu_ids or len(set(args.gpu_ids)) != len(args.gpu_ids) or min(args.gpu_ids) < 0:
        p.error('--gpus must contain unique nonnegative IDs')
    if min(args.batch_size, args.max_new_tokens, args.latency_repeats) < 1 or (args.limit is not None and args.limit < 1):
        p.error('Batch size, token limit, repeats and optional question limit must be positive')
    if not 0 <= args.threshold <= 1:
        p.error('threshold must be between 0 and 1')
    if not 0 < args.reader_gpu_memory_fraction < 1:
        p.error('reader GPU memory fraction must be between 0 and 1')
    return args


def fingerprint(args):
    h = hashlib.sha256()
    with args.input.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    keys = ('dataset', 'split', 'top_k', 'batch_size', 'threshold', 'compression_base_model',
            'compression_model', 'reader_model', 'compression_base_revision', 'compression_revision',
            'reader_revision', 'compression_compute_dtype', 'reader_dtype', 'load_in_4bit',
            'max_new_tokens', 'latency_repeats', 'limit')
    return {'schema_version': 1, 'input_sha256': h.hexdigest(), **{key: getattr(args, key) for key in keys}}


def stage_root(args):
    return args.output.with_name(args.output.name + '.stages')


def checkpoint(folder, index):
    return Path(folder) / f'{index:09d}.json'


def read_records(folder, examples, kind):
    """Reject foreign, duplicate or damaged records rather than recompute silently."""
    from reproduce import get_answers
    records = {}
    for path in Path(folder).glob('*.json'):
        record = json.loads(path.read_text(encoding='utf-8'))
        index = record['index']
        if not isinstance(index, int) or not 0 <= index < len(examples) or index in records:
            raise ValueError(f'Invalid/duplicate index in {path}')
        example = examples[index]
        if record['id'] != example.get('id', example.get('_id', index)):
            raise ValueError(f'Checkpoint ID mismatch: {path}')
        if not isinstance(record.get('compressed_context'), str):
            raise ValueError(f'Missing compressed context: {path}')
        if record.get('query') != example.get('question', example.get('query', '')).strip():
            raise ValueError(f'Checkpoint question mismatch: {path}')
        if record.get('answers') != list(get_answers(example)):
            raise ValueError(f'Checkpoint answers mismatch: {path}')
        for key in ('sentence_selections', 'relevance_scores', 'sentences',
                    'sentence_document_indices', 'sentence_indices'):
            if not isinstance(record.get(key), list):
                raise ValueError(f'Missing {key}: {path}')
        for key in (['compression_latency'] if kind == 'compress' else
                    ['compression_latency', 'reading_latency', 'total_latency']):
            for statistic in ('mean', 'std'):
                value = record.get(key, {}).get(statistic)
                if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                    raise ValueError(f'Invalid {key}: {path}')
        if kind == 'read' and not isinstance(record.get('prediction'), str):
            raise ValueError(f'Missing prediction: {path}')
        records[index] = record
    return records


def load_input(args):
    from reproduce import load_examples, get_query, get_answers, get_documents
    examples = load_examples(args.input)
    if args.limit is not None:
        examples = examples[:args.limit]
    if not examples:
        raise ValueError('Input contains no examples')
    for example in examples:
        get_query(example)
        get_answers(example)
        get_documents(example, args.top_k)
    return examples


def import_legacy(args, examples, identity, root):
    from reproduce import get_query, get_answers
    if args.resume_from is None:
        return
    progress = args.resume_from.with_suffix(args.resume_from.suffix + '.progress.json')
    previous = json.loads(progress.read_text(encoding='utf-8'))
    required = {'input_sha256': identity['input_sha256'], 'dataset': args.dataset, 'split': args.split,
                'top_k': args.top_k, 'compressor_enabled': True, 'reader_backend': 'transformers',
                'reader_model': args.reader_model, 'reader_dtype': args.reader_dtype,
                'threshold': args.threshold, 'batch_size': args.batch_size,
                'compression_base_model': args.compression_base_model, 'compression_model': args.compression_model,
                'max_new_tokens': args.max_new_tokens, 'latency_repeats': args.latency_repeats, 'limit': args.limit}
    for key, value in required.items():
        if key not in previous or previous[key] != value:
            raise ValueError(f'Legacy checkpoint configuration mismatch: {key}')
    settings = previous.get('compression_settings')
    expected = {'compute_dtype': args.compression_compute_dtype, 'load_in_4bit': args.load_in_4bit,
                'base_revision': args.compression_base_revision, 'adapter_revision': args.compression_revision}
    if not settings or any(key not in settings for key in expected):
        if not args.confirm_legacy_compression_settings:
            raise ValueError('Legacy manifest lacks full compression settings. Verify them and pass '
                             '--confirm-legacy-compression-settings to import.')
    if settings:
        for key, value in expected.items():
            if key in settings and settings[key] != value:
                raise ValueError(f'Legacy compression mismatch: {key}')
    if args.reader_revision is not None and previous.get('reader_revision') != args.reader_revision:
        raise ValueError('Legacy reader revision cannot be verified')
    seen = set()
    pending = []
    with args.resume_from.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            index = record['index']
            if not isinstance(index, int) or index in seen or not 0 <= index < len(examples):
                raise ValueError('Invalid legacy question index')
            seen.add(index)
            example = examples[index]
            if (record['id'] != example.get('id', example.get('_id', index)) or
                    record['query'] != get_query(example) or list(record['answers']) != list(get_answers(example))):
                raise ValueError(f'Legacy input identity mismatch at index {index}')
            if not isinstance(record.get('compressed_context'), str) or not isinstance(record.get('prediction'), str):
                raise ValueError('Legacy record is incomplete')
            pending.append(record)
    # All legacy metadata and records must validate before importing anything.
    for record in pending:
        for stage in ('compression', 'reader'):
            target = checkpoint(root / stage, record['index'])
            if not target.exists():
                write_json(target, record)
    print(f'Imported {len(pending)} completed legacy questions', flush=True)


def worker(args, examples, rag_factory=None):
    from reproduce import get_query, get_answers, get_documents, score_answer, latency_summary
    from exit_rag import ExitRAG
    import torch
    factory = rag_factory or ExitRAG
    root = stage_root(args)
    compressed = read_records(root / 'compression', examples, 'compress')
    complete = read_records(root / 'reader', examples, 'read')
    if args.worker == 'compress':
        pending = [i for i in range(len(examples)) if i % len(args.gpu_ids) == args.worker_slot and i not in compressed]
    else:
        if len(compressed) != len(examples):
            raise ValueError('Compression incomplete; reader must not start')
        pending = [i for i in range(len(examples)) if i not in complete and (
            args.reader_mode != 'parallel' or i % len(args.gpu_ids) == args.worker_slot)]
    if not pending:
        print(f'{args.worker} worker {args.worker_slot}: all assigned questions already complete', flush=True)
        return
    assigned = (sum(i % len(args.gpu_ids) == args.worker_slot for i in range(len(examples)))
                if args.worker == 'compress' or args.reader_mode == 'parallel' else len(examples))
    resumed = assigned - len(pending)
    print(f'{args.worker} worker {args.worker_slot}: resumed {resumed}/{assigned}; '
          f'remaining {len(pending)}', flush=True)
    if rag_factory is None and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for staged inference; no CPU fallback')
    shared = {'cache_dir': args.cache_dir, 'max_new_tokens': args.max_new_tokens}
    if args.worker == 'compress':
        rag = factory(compression_base_model=args.compression_base_model, compression_model=args.compression_model,
                      compression_base_revision=args.compression_base_revision, compression_revision=args.compression_revision,
                      compression_compute_dtype=args.compression_compute_dtype,
                      load_compressor_in_4bit=args.load_in_4bit, device='cuda:0',
                      batch_size=args.batch_size, threshold=args.threshold, use_reader=False, **shared)
    else:
        parallel = args.reader_mode == 'parallel'
        visible_count = 1 if parallel else len(args.gpu_ids)
        if rag_factory is None and torch.cuda.device_count() != visible_count:
            raise RuntimeError('Reader cannot see every requested GPU')
        budget = {i: int(torch.cuda.mem_get_info(i)[0] * args.reader_gpu_memory_fraction)
                  for i in range(visible_count)} if rag_factory is None else {}
        if parallel and rag_factory is None:
            execution = json.loads((root / 'reader-execution.json').read_text(encoding='utf-8'))
            budget['cpu'] = execution['cpu_bytes_per_worker']
        rag = factory(use_compressor=False, reader_model=args.reader_model, reader_revision=args.reader_revision,
                      reader_dtype=args.reader_dtype, reader_max_memory=budget, reader_require_gpu=not parallel,
                      device=None, **shared)
        print('Reader placement:', getattr(rag.reader, 'hf_device_map', {}), flush=True)
    from retrieval.progress import activity
    for completed_now, index in enumerate(pending, 1):
        example = examples[index]
        query = get_query(example)
        answers = get_answers(example)
        if args.worker == 'compress':
            with activity(f'compress worker {args.worker_slot}: question index {index}'):
                runs = [rag.run_compression(query, get_documents(example, args.top_k), args.threshold)
                        for _ in range(args.latency_repeats)]
            result = runs[0]
            keys = ('compressed_context', 'sentence_selections', 'relevance_scores', 'sentences',
                    'sentence_document_indices', 'sentence_indices', 'original_tokens', 'compressed_tokens')
            record = {'index': index, 'id': example.get('id', example.get('_id', index)),
                      'query': query, 'answers': list(answers), **{key: result[key] for key in keys},
                      'compression_latency': latency_summary([r['compression_time'] for r in runs]),
                      'compression_runs': [r['compression_time'] for r in runs]}
            stage = 'compression'
        else:
            record = dict(compressed[index])
            with activity(f'reader worker {args.worker_slot}: question index {index}'):
                runs = [rag.generate_answer(query, record['compressed_context']) for _ in range(args.latency_repeats)]
            answer = runs[0][0]
            em, f1 = score_answer(answer, answers)
            reading = [run[1] for run in runs]
            record.update(prediction=answer, exact_match=em, f1=f1, reading_latency=latency_summary(reading),
                          total_latency=latency_summary([c + r for c, r in zip(
                              record.get('compression_runs', [record['compression_latency']['mean']] * len(reading)), reading)]),
                          reading_runs=reading,
                          reader_usage=dict(rag.last_reader_usage))
            stage = 'reader'
        write_json(checkpoint(root / stage, index), record)
        print(f'{args.worker} worker {args.worker_slot}: saved {resumed + completed_now}/{assigned} '
              f'({100 * (resumed + completed_now) / assigned:.1f}%); global question index={index}', flush=True)


def run_processes(commands):
    """Wait for every compressor to exit; stop siblings on error/interrupt."""
    processes = []
    try:
        for command, env in commands:
            processes.append(subprocess.Popen(command, env=env))
        while True:
            codes = [p.poll() for p in processes]
            if any(code is not None and code != 0 for code in codes):
                raise RuntimeError(f'Staged worker failed ({codes}); completed checkpoints are retained')
            if all(code == 0 for code in codes):
                return
            time.sleep(.2)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def launch_stage(args, stage):
    commands = []
    base = [sys.executable, '-m', 'staged_reproduce', *args.worker_args,
            '--reader-mode', args.reader_mode,
            '--reader-gpu-memory-fraction', str(args.reader_gpu_memory_fraction)]
    independent = stage == 'compress' or args.reader_mode == 'parallel'
    if stage == 'read':
        cpu_bytes = None
        if args.reader_mode == 'parallel':
            import psutil
            cpu_bytes = int(psutil.virtual_memory().available * .60 / len(args.gpu_ids))
        write_json(stage_root(args) / 'reader-execution.json', {
            'mode': args.reader_mode, 'gpus': list(args.gpu_ids),
            'gpu_memory_fraction': args.reader_gpu_memory_fraction,
            'cpu_offload_allowed': args.reader_mode == 'parallel',
            'cpu_bytes_per_worker': cpu_bytes})
    slots = range(len(args.gpu_ids)) if independent else [0]
    for slot in slots:
        env = os.environ.copy()
        # IDs refer to the parent's visible-device ordering.
        visible = env.get('CUDA_VISIBLE_DEVICES')
        available = visible.split(',') if visible is not None else None
        selected = [args.gpu_ids[slot]] if independent else args.gpu_ids
        try:
            env['CUDA_VISIBLE_DEVICES'] = ','.join(available[i] if available is not None else str(i) for i in selected)
        except IndexError as exc:
            raise ValueError('Requested GPU is outside CUDA_VISIBLE_DEVICES') from exc
        commands.append((base + ['--worker', stage, '--worker-slot', str(slot)], env))
    run_processes(commands)


def finalize(args, examples, started, stage_wall=None):
    from reproduce import latency_summary
    root = stage_root(args)
    compressed = read_records(root / 'compression', examples, 'compress')
    records = read_records(root / 'reader', examples, 'read')
    if len(compressed) != len(examples) or len(records) != len(examples):
        raise ValueError('Incomplete staged checkpoints; no final output published')
    ordered = [records[i] for i in range(len(examples))]
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        for record in ordered:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(args.output)
    metrics = {}
    for name, key in [('exact_match', 'exact_match'), ('f1', 'f1')]:
        values = [r[key] for r in ordered if r[key] is not None]
        metrics[name] = 100 * sum(values) / len(values) if values else None
    elapsed = time.perf_counter() - started
    timing_path = root / 'invocations.json'
    times = json.loads(timing_path.read_text()) if timing_path.exists() else []
    times.append(elapsed)
    write_json(timing_path, times)
    write_json(args.output.with_suffix('.summary.json'), {
        'dataset': args.dataset, 'split': args.split, 'top_k': args.top_k,
        'examples': len(ordered), 'metrics_percent': metrics,
        'latency': {key: latency_summary([r[key]['mean'] for r in ordered])
                    for key in ['compression_latency', 'reading_latency', 'total_latency']},
        'staged': True, 'current_invocation_wall_seconds': elapsed,
        'requested_reader_mode': args.reader_mode,
        'reader_execution': (json.loads((root / 'reader-execution.json').read_text(encoding='utf-8'))
                             if (root / 'reader-execution.json').exists() else None),
        'current_invocation_stage_wall_seconds': stage_wall or {},
        'recorded_successful_invocation_wall_seconds': sum(times),
        'latency_note': 'Summary latency std is across per-question means. Per-question service times '
                        'exclude stage waiting. Their sum is not parallel wall time. '
                        'Wall timing covers this invocation including loading; aborted invocations are not included.',
        'configuration': fingerprint(args)})


def main(argv=None):
    args = parse_args(argv)
    examples = load_input(args)
    if args.worker:
        worker(args, examples)
        return
    started = time.perf_counter()
    root = stage_root(args)
    identity = fingerprint(args)
    manifest = root / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != identity:
            raise ValueError('Checkpoint configuration changed; choose a new output')
    elif args.output.exists() or (root.exists() and any(root.iterdir())):
        raise ValueError('Output/checkpoints exist without a staged manifest; use a new output')
    else:
        root.mkdir(parents=True, exist_ok=True)
        write_json(manifest, identity)
    for stage in ('compression', 'reader'):
        (root / stage).mkdir(exist_ok=True)
    import_legacy(args, examples, identity, root)
    for stage, kind in [('compression', 'compress'), ('reader', 'read')]:
        read_records(root / stage, examples, kind)
    stage_wall = {}
    phase_started = time.perf_counter()
    if len(read_records(root / 'compression', examples, 'compress')) != len(examples):
        launch_stage(args, 'compress')
    stage_wall['compression'] = time.perf_counter() - phase_started
    if len(read_records(root / 'compression', examples, 'compress')) != len(examples):
        raise ValueError('Compression incomplete; refusing to load reader')
    phase_started = time.perf_counter()
    if len(read_records(root / 'reader', examples, 'read')) != len(examples):
        launch_stage(args, 'read')
    stage_wall['reader'] = time.perf_counter() - phase_started
    finalize(args, examples, started, stage_wall)


if __name__ == '__main__':
    main()
