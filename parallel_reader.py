"""No-compressor FP16 baseline: independent reader per GPU, CPU offload allowed."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from retrieval.storage import write_json
from staged_reproduce import run_processes


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--dataset', choices=['2wiki', 'hotpotqa', 'nq', 'triviaqa'], default='2wiki')
    parser.add_argument('--split', default='dev')
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--reader-model', default='meta-llama/Llama-3.1-8B-Instruct')
    parser.add_argument('--reader-revision')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--max-new-tokens', type=int, default=100)
    parser.add_argument('--latency-repeats', type=int, default=1)
    parser.add_argument('--cache-dir', default='./cache')
    parser.add_argument('--gpu-memory-fraction', type=float, default=.85)
    args = parser.parse_args(argv)
    try:
        args.gpu_ids = tuple(int(x) for x in args.gpus.split(','))
    except ValueError:
        parser.error('--gpus must contain comma-separated integers')
    if not args.gpu_ids or len(set(args.gpu_ids)) != len(args.gpu_ids) or min(args.gpu_ids) < 0:
        parser.error('GPU IDs must be unique and nonnegative')
    if not 0 < args.gpu_memory_fraction < 1:
        parser.error('--gpu-memory-fraction must be between 0 and 1')
    if min(args.top_k, args.max_new_tokens, args.latency_repeats) < 1 or (args.limit is not None and args.limit < 1):
        parser.error('Top-K, token limit, repeats and optional limit must be positive')
    return args


def root_for(args):
    return args.output.with_name(args.output.name + '.workers')


def prepare(args):
    from reproduce import load_examples, get_query, get_answers, get_documents, file_sha256
    examples = load_examples(args.input)
    if args.limit is not None:
        examples = examples[:args.limit]
    if not examples:
        raise ValueError('No input questions')
    for example in examples:
        get_query(example)
        get_answers(example)
        get_documents(example, args.top_k)
    semantic = ['dataset', 'split', 'top_k', 'reader_model', 'reader_revision', 'limit',
                'max_new_tokens', 'latency_repeats', 'gpu_memory_fraction']
    identity = {'version': 1, 'input_sha256': file_sha256(args.input), 'gpus': list(args.gpu_ids),
                'compressor_enabled': False, 'reader_dtype': 'float16', 'reader_quantized': False,
                **{key: getattr(args, key) for key in semantic}}
    root = root_for(args)
    manifest = root / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != identity:
            raise ValueError('Parallel reader configuration changed; choose a new output')
    elif args.output.exists() or (root.exists() and any(root.iterdir())):
        raise ValueError('Existing output/checkpoints without manifest; choose a new output')
    else:
        root.mkdir(parents=True, exist_ok=True)
        write_json(manifest, identity)
    partitions = []
    for slot in range(len(args.gpu_ids)):
        indices = list(range(slot, len(examples), len(args.gpu_ids)))
        source = root / f'input-{slot}.jsonl'
        text = ''.join(json.dumps(examples[i], ensure_ascii=False) + '\n' for i in indices)
        if source.exists():
            if source.read_text(encoding='utf-8') != text:
                raise ValueError(f'Partition input changed: {source}')
        else:
            temporary = source.with_suffix('.tmp')
            temporary.write_text(text, encoding='utf-8')
            temporary.replace(source)
        partitions.append(indices)
    return examples, partitions


def gpu_budgets(args, partitions):
    import torch
    import psutil
    if not torch.cuda.is_available() or max(args.gpu_ids) >= torch.cuda.device_count():
        raise RuntimeError('Every requested GPU must be visible to PyTorch')
    active = sum(bool(partition) for partition in partitions)
    # Combined weight-placement CPU budget is 60% of currently available host RAM.
    cpu = psutil.virtual_memory().available * .60 / active / 1024**3
    return {gpu: (torch.cuda.mem_get_info(gpu)[0] * args.gpu_memory_fraction / 1024**3, cpu)
            for gpu, partition in zip(args.gpu_ids, partitions) if partition}


def commands(args, partitions, budgets):
    result = []
    root = root_for(args)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    available = visible.split(',') if visible is not None else None
    for slot, (gpu, indices) in enumerate(zip(args.gpu_ids, partitions)):
        if not indices:
            continue
        env = os.environ.copy()
        try:
            env['CUDA_VISIBLE_DEVICES'] = available[gpu] if available is not None else str(gpu)
        except IndexError as exc:
            raise ValueError('GPU ID outside CUDA_VISIBLE_DEVICES') from exc
        gpu_gib, cpu_gib = budgets[gpu]
        output = root / f'result-{slot}.jsonl'
        progress = output.with_suffix('.jsonl.progress.json')
        if progress.exists():
            # Retain placement budgets on resume so temporary free-memory changes
            # do not invalidate reproduce.py's per-worker configuration.
            old = json.loads(progress.read_text(encoding='utf-8'))
            gpu_gib, cpu_gib = old['reader_memory_gib']
        cmd = [sys.executable, str(Path(__file__).with_name('reproduce.py')),
               '--input', str(root / f'input-{slot}.jsonl'), '--output', str(output),
               '--dataset', args.dataset, '--split', args.split, '--top-k', str(args.top_k),
               '--reader-backend', 'transformers', '--reader-model', args.reader_model,
               '--reader-dtype', 'float16', '--no-compressor',
               '--reader-gpu-memory-gib', str(gpu_gib), '--reader-cpu-memory-gib', str(cpu_gib),
               '--max-new-tokens', str(args.max_new_tokens), '--latency-repeats', str(args.latency_repeats),
               '--cache-dir', args.cache_dir]
        if args.reader_revision:
            cmd += ['--reader-revision', args.reader_revision]
        print(f'Reader worker {slot}: GPU {gpu}, {len(indices)} questions; FP16, no quantization, '
              f'weight budget GPU {gpu_gib:.2f} GiB / CPU {cpu_gib:.2f} GiB', flush=True)
        result.append((cmd, env))
    return result


def merge(args, examples, partitions, elapsed):
    from reproduce import score_answer, latency_summary, get_query, get_answers
    records = {}
    for slot, indices in enumerate(partitions):
        if not indices:
            continue
        source = root_for(args) / f'result-{slot}.jsonl'
        with source.open(encoding='utf-8') as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                local = record['index']
                if not isinstance(local, int) or not 0 <= local < len(indices):
                    raise ValueError('Invalid worker question index')
                index = indices[local]
                if index in records:
                    raise ValueError('Duplicate worker result')
                example = examples[index]
                if (record['id'] != example.get('id', example.get('_id', local)) or
                        record['query'] != get_query(example) or list(record['answers']) != list(get_answers(example))):
                    raise ValueError(f'Worker result mismatch at global index {index}')
                if not isinstance(record.get('prediction'), str):
                    raise ValueError('Incomplete worker prediction')
                record['index'] = index
                record['id'] = example.get('id', example.get('_id', index))
                record['exact_match'], record['f1'] = score_answer(record['prediction'], get_answers(example))
                records[index] = record
    if len(records) != len(examples):
        raise ValueError('Workers incomplete; retain .workers directory and rerun to resume')
    temporary = args.output.with_suffix('.jsonl.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        for index in range(len(examples)):
            stream.write(json.dumps(records[index], ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(args.output)
    metrics = {}
    for key in ('exact_match', 'f1'):
        values = [r[key] for r in records.values() if r[key] is not None]
        metrics[key] = 100 * sum(values) / len(values) if values else None
    write_json(args.output.with_suffix('.summary.json'), {
        'dataset': args.dataset, 'split': args.split, 'top_k': args.top_k, 'examples': len(examples),
        'metrics_percent': metrics, 'reader_dtype': 'float16', 'reader_quantized': False,
        'compressor_enabled': False, 'parallel_reader': True, 'cpu_offload_allowed': True,
        'current_invocation_wall_seconds': elapsed,
        'reading_latency': latency_summary([r['reading_latency']['mean'] for r in records.values()]),
        'latency_note': 'Service latency statistics are across per-question means, not parallel wall time. '
                        'CPU offload and duplicate model loading may reduce throughput.'})


def main(argv=None):
    args = parse_args(argv)
    started = time.perf_counter()
    examples, partitions = prepare(args)
    budgets = gpu_budgets(args, partitions)
    run_processes(commands(args, partitions, budgets))
    merge(args, examples, partitions, time.perf_counter() - started)


if __name__ == '__main__':
    main()
