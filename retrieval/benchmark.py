"""Time CPU versus GPU search on the same first shard and query vectors."""
import gc
import json
import time


def benchmark(args, gpus):
    import faiss
    import numpy as np
    from .gpu import preflight, run_workers, check_index_types
    from .sharded import ShardedRetriever
    from .storage import write_json
    if args.benchmark_limit < 1 or args.search_batch_size < 1:
        raise ValueError('Benchmark limit and search batch size must be positive')
    preflight('cuda', gpus)
    retriever = ShardedRetriever(args.artifact, args.index_dir, args.validation_report,
                                 args.retriever_device, faiss_device='cpu')
    try:
        check_index_types(retriever.validation)
        with args.input.open(encoding='utf-8') as stream:
            rows = json.load(stream) if args.input.suffix == '.json' else [json.loads(line) for line in stream if line.strip()]
        rows = rows[:args.benchmark_limit]
        if not rows:
            raise ValueError('No benchmark questions')
        start = time.perf_counter()
        vectors = np.concatenate([retriever.get_encoder().encode([r['question'] for r in rows[i:i + args.batch_size]])
                                  for i in range(0, len(rows), args.batch_size)])
        encode = time.perf_counter() - start
        retriever.release_encoder()
        path = retriever.pairs[0][0]
        start = time.perf_counter()
        cpu = faiss.read_index(str(path))
        load = time.perf_counter() - start
        def search(index):
            start = time.perf_counter()
            results = [index.search(vectors[i:i + args.search_batch_size], min(args.top_k, index.ntotal))
                       for i in range(0, len(vectors), args.search_batch_size)]
            return time.perf_counter() - start, np.concatenate([x[0] for x in results]), np.concatenate([x[1] for x in results])
        cpu_time, cpu_scores, cpu_ids = search(cpu)
        resources = faiss.StandardGpuResources()
        resources.setTempMemory(256 * 1024 * 1024)
        options = faiss.GpuClonerOptions()
        options.useFloat16 = False
        start = time.perf_counter()
        gpu = faiss.index_cpu_to_gpu(resources, gpus[0], cpu, options)
        transfer = time.perf_counter() - start
        if not hasattr(gpu, 'getDevice'):
            raise RuntimeError('Benchmark index was not converted to GPU')
        del cpu
        gc.collect()
        gpu_time, gpu_scores, gpu_ids = search(gpu)
        intersections = [len(set(a[a >= 0]) & set(b[b >= 0])) / max(1, len(set(a[a >= 0])))
                         for a, b in zip(cpu_ids, gpu_ids)]
        common_errors = [abs(float(sa) - float(sb))
                         for ai, ass, bi, bs in zip(cpu_ids, cpu_scores, gpu_ids, gpu_scores)
                         for identifier, sa in zip(ai, ass) if identifier >= 0
                         for sb in [dict(zip(bi, bs)).get(identifier)] if sb is not None]
        report = {'questions': len(rows), 'shard': path.name, 'type': type(gpu).__name__,
                  'gpu': gpus[0], 'float16': False, 'search_batch_size': args.search_batch_size,
                  'seconds': {'encode': encode, 'load': load, 'transfer': transfer,
                              'cpu_search': cpu_time, 'gpu_search': gpu_time,
                              'cpu_total': encode + load + cpu_time,
                              'gpu_total': encode + load + transfer + gpu_time},
                  'same_ranked_ids': bool(np.array_equal(cpu_ids, gpu_ids)),
                  'mean_topk_overlap': float(np.mean(intersections)),
                  'max_common_id_score_error': max(common_errors, default=None)}
        del gpu, resources
        gc.collect()
        # Exercise two concurrent workers on the first two shards, reusing queries.
        import tempfile
        from pathlib import Path
        original_pairs = retriever.pairs
        retriever.pairs = original_pairs[:len(gpus)]
        retriever.faiss_device, retriever.faiss_gpus = 'cuda', tuple(gpus)
        try:
            with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
                folder = Path(temp)
                count = 0
                for start in range(0, len(vectors), args.search_batch_size):
                    np.save(folder / f'queries-{count:09d}.npy', vectors[start:start + args.search_batch_size])
                    count += 1
                start = time.perf_counter()
                run_workers(retriever, folder, count, args.top_k)
                report['pilot'] = {'shards': len(retriever.pairs), 'gpus': list(gpus),
                                   'seconds': time.perf_counter() - start,
                                   'memory': json.loads((folder / 'worker-memory.json').read_text())}
        finally:
            retriever.pairs = original_pairs
        write_json(args.output, report)
        print(json.dumps(report, indent=2))
    finally:
        retriever.close()
