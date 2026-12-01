"""FAISS device adapters and spawn-based, bounded-memory search workers."""
import gc
import json
import multiprocessing as mp
import time
from pathlib import Path


def preflight(device, gpus):
    import faiss
    if device == 'cpu':
        return
    if device != 'cuda' or not gpus or len(set(gpus)) != len(gpus):
        raise ValueError('Select cuda/cpu and unique GPU IDs')
    if not hasattr(faiss, 'StandardGpuResources'):
        raise RuntimeError('FAISS GPU is required; install the CUDA environment or explicitly select CPU')
    count = faiss.get_num_gpus()
    if any(i < 0 or i >= count for i in gpus):
        raise RuntimeError(f'GPU IDs {gpus} unavailable; FAISS sees {count} GPUs')


def check_index_types(report):
    # This backend requires native GPU indexes (no partially CPU wrappers).
    supported = {'IndexFlat', 'IndexFlatIP', 'IndexIVFFlat', 'IndexIVFPQ',
                 'IndexIVFScalarQuantizer'}
    for shard in report['shards']:
        if shard['type'] not in supported:
            raise RuntimeError(f"{shard['index']}: GPU backend does not support {shard['type']}; "
                               'explicitly select CPU or provide a supported index')


def load_index(path, device, gpu, resources):
    import faiss
    cpu = faiss.read_index(str(path))
    if device == 'cpu':
        return cpu
    options = faiss.GpuClonerOptions()
    options.useFloat16 = False
    try:
        result = faiss.index_cpu_to_gpu(resources, gpu, cpu, options)
        # Some unsupported wrappers can remain CPU objects after cloning.
        if not hasattr(result, 'getDevice'):
            raise RuntimeError('Index did not become a native GPU index')
        return result
    except Exception as exc:
        raise RuntimeError(f'Cannot transfer {path} to GPU {gpu} in float32: {exc}. '
                           'Check index support/VRAM; no CPU fallback was performed.') from exc
    finally:
        del cpu
        gc.collect()


def assignments(pairs, gpus):
    return [(gpu, [(i, p, m) for i, (p, m) in enumerate(pairs) if i % len(gpus) == slot])
            for slot, gpu in enumerate(gpus)]


def search_worker(jobs, device, gpu, folder, batches, k, stop):
    import faiss
    import numpy as np
    from .sharded import ShardedRetriever, load_mapping
    from .storage import write_json
    folder = Path(folder)
    resources = faiss.StandardGpuResources() if device == 'cuda' else None
    if resources is not None:
        resources.setTempMemory(256 * 1024 * 1024)
    for shard, path, meta in jobs:
        targets = [folder / f'hits-{shard:03d}-{b:09d}.json' for b in range(batches)]
        if stop.is_set():
            return
        if all(p.exists() for p in targets):
            continue
        print(f'{device}:{gpu}: loading shard {shard}', flush=True)
        index = load_index(path, device, gpu, resources)
        try:
            ids = load_mapping(Path(meta))
            for number, target in enumerate(targets):
                if stop.is_set():
                    return
                if not target.exists():
                    vectors = np.load(folder / f'queries-{number:09d}.npy', allow_pickle=False)
                    write_json(target, ShardedRetriever.search(index, ids, vectors, k, shard))
                    print(f'{device}:{gpu}: shard {shard}, batch {number + 1}/{batches}', flush=True)
        finally:
            del index
            if 'ids' in locals():
                del ids
            gc.collect()


def _entry(*args):
    folder, gpu = Path(args[3]), args[2]
    try:
        search_worker(*args)
    except BaseException:
        import traceback
        from .storage import write_json
        write_json(folder / f'worker-error-{gpu}.json', {'error': traceback.format_exc()})
        raise


def run_workers(retriever, folder, batches, k, deadline=lambda: False):
    device = retriever.faiss_device
    if device == 'cpu':
        class Stop:
            def is_set(self):
                return deadline()
        search_worker([(i, p, m) for i, (p, m) in enumerate(retriever.pairs)],
                      'cpu', 0, folder, batches, k, Stop())
        return not deadline()
    gpus = retriever.faiss_gpus[:1] if retriever.single else retriever.faiss_gpus
    preflight(device, gpus)
    context = mp.get_context('spawn')
    stop = context.Event()
    processes = []
    peak_ram = 0
    gpu_memory = {}
    sampled_at = 0
    try:
        for gpu, jobs in assignments(retriever.pairs, gpus):
            if not jobs:
                continue
            error_file = Path(folder) / f'worker-error-{gpu}.json'
            error_file.unlink(missing_ok=True)
            process = context.Process(target=_entry, args=(jobs, device, gpu, str(folder), batches, k, stop))
            process.start()
            processes.append((gpu, process))
        while True:
            if time.monotonic() - sampled_at >= 1:
                sampled_at = time.monotonic()
                try:
                    import psutil
                    peak_ram = max(peak_ram, sum(psutil.Process(p.pid).memory_info().rss
                                                 for _, p in processes if p.is_alive()))
                except Exception:
                    # Telemetry is best effort; processes may exit during sampling.
                    pass
                try:
                    import subprocess
                    result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used',
                                             '--format=csv,noheader,nounits'], capture_output=True,
                                            text=True, timeout=2, check=True)
                    for line in result.stdout.splitlines():
                        number, used = (int(x.strip()) for x in line.split(','))
                        gpu_memory[str(number)] = max(gpu_memory.get(str(number), 0), used)
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
            for gpu, process in processes:
                if process.exitcode not in (None, 0):
                    path = Path(folder) / f'worker-error-{gpu}.json'
                    detail = json.loads(path.read_text())['error'] if path.exists() else f'exit code {process.exitcode}'
                    raise RuntimeError(f'GPU worker {gpu} failed: {detail}')
            if all(p.exitcode == 0 for _, p in processes):
                return True
            if deadline():
                return False
            time.sleep(0.1)
    finally:
        stop.set()
        for _, process in processes:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join()
        from .storage import write_json
        write_json(Path(folder) / 'worker-memory.json', {
            'sampled_peak_worker_rss_bytes': peak_ram or None,
            'sampled_peak_device_used_mib': gpu_memory,
            'note': 'Sampled once per second; GPU usage includes other processes. '
                    'Device indices follow nvidia-smi, not CUDA_VISIBLE_DEVICES remapping.'})
