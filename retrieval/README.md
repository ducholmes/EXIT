# Wikipedia retrieval on Kaggle

For a small real-data validation before the full corpus, use
[kaggle_retrieval_smoke_test.ipynb](../notebooks/kaggle_retrieval_smoke_test.ipynb).
It selects 10,000 ID-matched passages/vectors from existing sources, checks SQLite,
sampling and index resume, compares PQ with Flat, and optionally tests real public
Dataset upload/restore and EXIT/reader. Set `RUN_KAGGLE` and `RUN_EXIT` explicitly;
disabled sections are reported as SKIP. It uses separate scratch and Dataset names.

Run from the repository root. Install `requirements-retrieval.txt`; Kaggle supplies PyTorch. EXIT additionally needs the main requirements and spaCy setup. No data downloads happen at import time.

Starter notebooks: [preparation](../notebooks/kaggle_retrieval_prepare.ipynb) and [inference](../notebooks/kaggle_retrieval_inference.ipynb). Adjust the checkout and attached Dataset paths before running. The preparation notebook now uses a config-driven status/restore/resume workflow with direct public Dataset uploads.

## Automatic Kaggle Dataset workflow (recommended)

Edit `configs/retrieval_kaggle.json`: set `owner` to your Kaggle username and choose `dataset_prefix`. All five Datasets (including the API probe and embedding source) are **public**. The default license metadata is `other`; the published description identifies the DPR/Contriever sources and Wikipedia terms. Set a more specific compatible license if appropriate for your redistribution.

Authenticate in a Kaggle notebook using Secrets (never put credentials in the config):

```python
import os
from kaggle_secrets import UserSecretsClient
secrets = UserSecretsClient()
os.environ['KAGGLE_API_TOKEN'] = secrets.get_secret('KAGGLE_API_TOKEN')
# Alternatively, for a legacy key:
# os.environ['KAGGLE_USERNAME'] = secrets.get_secret('KAGGLE_USERNAME')
# os.environ['KAGGLE_KEY'] = secrets.get_secret('KAGGLE_KEY')
```

The workflow defaults to scratch paths `/tmp/retrieval-state`, `/tmp/retrieval-downloads` and `/tmp/retrieval-sources`. Existing legacy corpus/sample/trained/index state under `retrieval-state` is detected. Final artifacts for the automatic workflow are stored in `/tmp/retrieval-state/artifact`. Existing complete artifacts outside that root remain usable by the manual inference commands below.

```bash
python -m retrieval.prepare check-api --config configs/retrieval_kaggle.json
python -m retrieval.prepare status --config configs/retrieval_kaggle.json
python -m retrieval.prepare resume --config configs/retrieval_kaggle.json
```

`status` is read-only and does not authenticate or upload; its API-check result is historical, not a new live verification. It reports local stage completion, passage/shard/vector progress, the next step, error type, and the last confirmed remote Dataset versions. `--json` gives machine-readable output. A currently running process also writes lightweight `pipeline.json` progress that status can read from another cell/process.

`check-api` first verifies authenticated Dataset listing, then creates/versions `<prefix>-api-check`, uploads a tiny random JSON probe and reads it back from the confirmed version. It prints API OK only when the payload matches. It never uploads corpus/index data. Default probe timeout is 10 minutes (`api_check_timeout_minutes`); it does not delete its public Dataset. Its last result is stored locally in `api-check.json` and shown by status.

Every new `resume` process automatically performs this read/write check before download or processing, even if you ran the separate notebook check cell. A successful check is reused within the same process only. Failure stops before heavy work. A small successful probe cannot guarantee quota or throughput for large uploads. Notebook check/resume cells use `subprocess.run(..., check=True)` so failures raise visible cell errors.

`resume` runs only unfinished steps in dependency order. It downloads missing sources, extracts files, imports SQLite, publishes the immutable embedding source once, samples/trains PQ, builds/verifies the index and publishes the artifact. The official `passages_*` and `wiki_*` shard prefixes are auto-detected. Set `tsv`/`shards` explicitly for attached sources or unusual layouts. Raw inputs are excluded from periodic checkpoints. Once the embedding Dataset exists, a missing local source stops with Add Input instructions instead of downloading the Facebook archive again. Incomplete downloads remain local-only unless separately preserved.

### Reuse the embedding Dataset

The first full preparation run publishes `<owner>/<dataset_prefix>-embeddings` immediately after extraction. It contains original shard files, `embeddings-manifest.json` and `snapshot.json`. Original IDs, filenames and vectors are not changed. Source identity is independent of PQ/sample settings. The corpus must match the total vector count; publishing a partial set of shards is rejected when the completed corpus or prior sample/checkpoint establishes the expected source.

For already downloaded/extracted data in the current session:

```bash
python -u -m retrieval.prepare publish-embeddings --config /kaggle/working/retrieval-session.json
```

This validates one shard at a time (shape, counts, finite values, dtype and SHA-256), then stages immutable copies in scratch before direct upload. Ensure free scratch can hold a second copy of the shards. Matching source already on Kaggle is reused without a new version; different content requires a different `embeddings_dataset`. Hash/shape validation is cached against local file sizes and mtimes. Changed files invalidate that cache.

Next session: use **Add Input** to attach the embedding Dataset and set the mount path in your notebook config before writing the JSON:

```python
config['embeddings_input'] = '/kaggle/input/exit-wikipedia-retrieval-embeddings'
# Optional: use a different existing source Dataset, independent of output prefix:
# config['embeddings_dataset'] = 'owner/another-embedding-dataset'
```

The directory must contain `embeddings-manifest.json` plus its shard files. Mount paths can vary; use the path shown in Kaggle's Input browser. Then restore/status/resume as usual. Input hashes and pinned snapshot identity are checked before sampling/indexing; shards are read directly from Input and not copied into the writable state folder. Source manifest/hash validation happens once per run, although the existing index builder may also hash inputs when checking its own checkpoint identity.

Checkpoint versions now include the exact embedding Dataset/version/source ID. Restore preserves this reference but does not download the raw vectors. Old checkpoints without the reference still compare existing sample/index shard names and SHA-256 values. Neither periodic checkpoints nor the inference artifact includes the raw embedding shards. Inference needs only the artifact Dataset.

Every **120 minutes**, during useful data processing, the workflow pauses at a safe batch boundary, saves local state and uploads it. It also saves after SQLite import, sampling, PQ training and index construction, and on the default 600-minute processing budget. Download/extraction completion does not upload checkpoints; neither do empty payloads. Verify/status/timestamp changes alone do not create a Dataset version. The final verified artifact is uploaded separately. It no longer serializes the full FAISS index after every shard. Progress commits in SQLite remain frequent and inexpensive. Training, pickle loading, hashing and a single file extraction are not interruptible mid-operation, so a checkpoint can be delayed until those operations finish. Interrupted PQ training restarts from the saved sample.

Five public Datasets are used:

| Dataset suffix | Files |
|---|---|
| `-api-check` | Tiny JSON probe and manifest for checking Dataset read/write access |
| `-embeddings` | Immutable original embedding shards and source manifest, published once |
| `-corpus` | Consistent SQLite backup with import progress |
| `-checkpoint` | Pipeline progress, sample/RNG, trained PQ, latest index generation and exact corpus Dataset/version reference |
| `-artifact` | `corpus.sqlite`, `index.faiss`, `index_meta.faiss`, `manifest.json` plus the upload snapshot manifest |

Completed corpus is not uploaded again for each index checkpoint. No credentials, raw archives, raw embedding shards, temporary files, or arbitrary repo files are uploaded. Snapshots are copied to immutable staging directories under the scratch root. Plan enough scratch space for the corpus/artifact plus their snapshot copies.

Upload uses the official Kaggle client, preserves binary/tabular files, creates or versions the configured Datasets, waits for ready status, and verifies the exact snapshot manifest is downloadable. Only then does it record success in `remote.json`. It retries network failures, HTTP 429 and 5xx up to 3 times; authentication/permission failures stop immediately. It checks for an accepted snapshot after ambiguous network failures to avoid duplicate versions. Upload timeout defaults to 90 minutes. Failed snapshots are retained locally and the pipeline stops. No Dataset or old version is automatically deleted. The configured size guard defaults to 200 GB per Dataset; server quota/permission errors still apply.

Save immediately outside the periodic schedule:

```bash
python -m retrieval.prepare checkpoint --config configs/retrieval_kaggle.json
```

Run this only after the active preparation command has stopped. It uploads the latest durable files; it cannot serialize another process's live in-memory FAISS index. Use one writer for a given root/Dataset prefix.

### Continue in a new session

Load Secrets again, then:

```bash
python -m retrieval.prepare restore --config configs/retrieval_kaggle.json
python -m retrieval.prepare status --config configs/retrieval_kaggle.json
python -m retrieval.prepare resume --config configs/retrieval_kaggle.json
```

Restore obtains the latest ready checkpoint, downloads its pinned corpus version, checks hashes and restores files into writable scratch. If the checkpoint references a completed artifact, it restores that pinned artifact too. It does not start heavy computation automatically. Conflicting local files are rejected; use a fresh scratch root instead of overwriting data.

You can instead attach Datasets with Add Input and configure `checkpoint_input` and `corpus_input` to their unpacked directories. The corpus snapshot must match the exact reference in the checkpoint; otherwise restore stops. Legacy `retrieval.package` archives still use the manual restore command below.

After completion, attach `<owner>/<prefix>-artifact` as Input and use its four artifact files directly for inference. No pack/download-to-PC step is required. Full-corpus upload time and quota need validation on your account; a local checkpoint is not durable across sessions until its Dataset upload is confirmed.

## Manual preparation commands (still supported)

```bash
python -m retrieval.prepare preflight --work /tmp/retrieval-state
python -m retrieval.prepare download --source corpus --work /tmp/retrieval-downloads
python -m retrieval.prepare download --source embeddings --work /tmp/retrieval-downloads
python -m retrieval.prepare extract --archive /tmp/retrieval-downloads/psgs_w100.tsv.gz --output /tmp/retrieval-sources
python -m retrieval.prepare extract --archive /tmp/retrieval-downloads/wikipedia_embeddings.tar --output /tmp/retrieval-sources
python -m retrieval.prepare prepare-corpus --tsv /tmp/retrieval-sources/psgs_w100.tsv --corpus /tmp/retrieval-state/corpus.sqlite
```

Locate the actual extracted embedding shard names, typically `wikipedia_embeddings/passages_*`, before running:

```bash
python -m retrieval.prepare sample-pq --shards '/tmp/retrieval-sources/wikipedia_embeddings/passages_*' --work /tmp/retrieval-state/work
python -m retrieval.prepare train-pq --work /tmp/retrieval-state/work
python -m retrieval.prepare build-index --shards '/tmp/retrieval-sources/wikipedia_embeddings/passages_*' --corpus /tmp/retrieval-state/corpus.sqlite --work /tmp/retrieval-state/work --output /tmp/retrieval-artifact
python -m retrieval.prepare verify --output /tmp/retrieval-artifact
```

Use only the [official Contriever archive](https://github.com/facebookresearch/contriever#question-answering-retrieval): shards contain Python pickle. Corpus is DPR Wikipedia December 2018, already split into passages. No re-encoding or rechunking is required.

Defaults: PQ96, 8 bits, inner product, 100,000 training vectors, seed 42, 50,000 vectors/add batch, 4 FAISS CPU threads. GPU is used for query encoding, not this FAISS implementation. Repeat custom dimension/PQ/sample settings across corresponding commands. The initial index build resolves the encoder revision online and records it for inference.

## Legacy manual checkpoint packages

Re-run the same command with the same sources/configuration. Changes are rejected rather than silently mixing artifacts.

| Step | Durable progress |
|---|---|
| Download | `.part` plus HTTP validator; resume only if server supports it |
| Extract | Complete files retained; an interrupted file is extracted again |
| SQLite | Rows and TSV byte position committed together every 10,000 passages |
| Sample PQ | Reservoir, RNG state and shard/row position; legacy shard-boundary checkpoints also supported |
| Train PQ | Completed trained index; interrupted training restarts from saved sample |
| Build index | Index, mapping, next shard/row; last two complete generations retained |
| Export questions | Atomic batch results with input/config/artifact fingerprints |

The default `--time-budget-minutes 600` stops import/build/export at safe boundaries. Standalone build checkpoints occur every `--checkpoint-minutes 120` and on stop/completion, checked between batches. Hashing, extraction, sampling one shard, PQ training and checkpoint writes can exceed these boundaries; reserve time to save outputs. A pickle shard must fit RAM when decoded even though the final PQ index is small. Inspect shard sizes and benchmark first.

Scratch files do not survive automatically. Save the state folder before ending your Kaggle session; do not include raw downloads in it. Source TSV/shards must also be preserved separately or downloaded again when resuming.

```bash
python -m retrieval.package pack --source /tmp/retrieval-state --output /kaggle/working/checkpoint-package
python -m retrieval.package restore --source /kaggle/input/checkpoint-part-0/package.json --parts /kaggle/input --output /tmp/retrieval-state
```

Parts default to 8 GiB. Splitting does not increase Kaggle's total output allowance. If total output is too large, `--select-part 0` writes only that part; repeat for subsequent parts from the **same immutable source snapshot**, saving separate sessions. All source bytes are streamed for each selected part to compute the same manifest. If the source cannot be preserved across those sessions, use persistent external storage or a larger preparation machine. This legacy pack command does not publish Datasets; use the automatic workflow above for direct upload.

Restore verifies hashes and searches parts recursively. Use a dedicated parts directory if multiple packages with the same filenames are attached. Copy restored state to a writable path; `/kaggle/input` is read-only.

The final artifact contains `corpus.sqlite`, `index.faiss`, `index_meta.faiss`, `manifest.json`. Package it similarly, or attach these unpacked files as a Kaggle Dataset. Inference can then read them directly from Input, without keeping raw embeddings or rebuilding PQ. Hashes are local fingerprints, not publisher-provided authenticity checks.

### Retrieval from separate FAISS shards

Keep the old artifact's `corpus.sqlite` and `manifest.json`, and pass a separate
`--index-dir` containing contiguous pairs `index_00.faiss` / `index_meta_00.faiss`,
`index_01.faiss` / `index_meta_01.faiss`, etc. Use the mapping supplied with each
new shard. Mapping files are Python pickles: only load trusted artifacts.

```bash
python -m retrieval.run validate --artifact /path/old-artifact --index-dir /path/new-shards --validation-report outputs/shard-validation.json
python -m retrieval.run export --artifact /path/old-artifact --index-dir /path/new-shards --validation-report outputs/shard-validation.json --input questions.jsonl --output outputs/retrieved.jsonl --top-k 20 --batch-size 16
```

Preflight checks every mapping ID against SQLite, rejects duplicates across all
shards, and requires complete corpus coverage. It checks dimensions, trained
state, positional mappings and inner-product metric. It does not prove embedding
provenance: the new shards must use the same embeddings/encoder and corpus as
the old artifact. Old index hashes and vector counts are not used for new shards.
SHA-256 hashes of the actual shard, mapping, corpus and manifest files identify
the validation report and resume state. Every invocation reads these files to
hash them; a matching report avoids repeating the full mapping audit.

Export encodes questions once in batches, releases the encoder, then searches
two GPU workers across all question batches. GPU 0 handles shards 00/02/04;
GPU 1 handles 01/03/05. Each worker holds one shard at a time. Each shard contributes Top-K;
the global Top-K is selected by descending score, then shard/position for ties.
IVF/PQ search settings remain as serialized; approximate search is not guaranteed
to equal a separately built monolithic index. Candidate IDs are resolved through
the shared SQLite corpus only after merging.

Host RAM must accommodate two shards during concurrent loading plus mappings and
search buffers. Each GPU must fit one shard in float32 plus temporary resources.
No full index copy is made in working storage. Disk-backed validation state and
`<output>.shards/` search checkpoints use the writable output location. Encoder
vectors are cached separately in `.query-embeddings/` beside the output, keyed by
input, encoder and encoding batch size, and reused by a new output/backend.
Keep both folders to resume; changing inputs or configuration is rejected.
The final JSONL is replaced atomically only when complete. A time budget is
checked between batches (hashing/validation and a single load/search can exceed
it); rerun the identical command after `Checkpoint saved`. Query mode also accepts
`--index-dir` and uses the same GPU workers for each call. Without `--index-dir`,
a single index uses the first selected GPU. CPU search requires explicit selection.

### GPU environment, preflight and benchmark

Retrieval defaults to `--faiss-device cuda --faiss-gpus 0,1` and encoder
`--retriever-device cuda:0`. Missing GPU APIs/devices, unsupported index conversion
or OOM are errors; there is no automatic CPU fallback or float16 conversion.
`validate` remains CPU-only and does not load an encoder. Use one GPU with
`--faiss-gpus 0`. To run entirely on CPU, explicitly pass
`--faiss-device cpu --retriever-device cpu`.

Use `requirements-retrieval-gpu.txt` on Linux x86_64 with Kaggle's CUDA-enabled
PyTorch. This pins the community `faiss-gpu-cu12` wheel (including Python 3.13
support), rather than the official Conda distribution. Do not install
`requirements-retrieval.txt` into the same environment: it installs faiss-cpu.

```bash
python -m pip uninstall -y faiss-cpu faiss-gpu faiss-gpu-cu11 faiss-cuda
python -m pip install -r requirements-retrieval-gpu.txt
python -c "import torch, faiss; from retrieval.gpu import preflight; preflight('cuda', (0, 1)); print(torch.version.cuda, faiss.__version__)"
python -m retrieval.run benchmark --artifact /path/old-artifact --index-dir /path/new-shards --input questions.jsonl --output outputs/gpu-benchmark.json
```

The notebook installs with `RETRIEVAL_PYTHON = sys.executable`, so pip and
retrieval use the same interpreter. PyTorch is supplied by the Kaggle runtime;
the GPU preflight verifies actual compatibility. Package details:
https://pypi.org/project/faiss-gpu-cu12/

Benchmark searches shard 00 on CPU and GPU with the same up-to-1,000 encoded
questions and search batch size 256. It reports load/transfer/search/total times,
ranked-ID agreement, overlap and common-ID score errors. It then pilots the first
two shards concurrently (one per GPU) using those same query vectors. Review the
report before full export; approximate indexes, floating-point differences and
ties can change ranking. No fixed speedup is assumed.

GPU workers use spawn and separate FAISS resources; paths/configuration, rather
than index objects, cross the process boundary. Checkpoints are atomic per batch.
Failures stop sibling workers; deadlines are checked between batches and the
coordinator stops workers without publishing an incomplete final JSONL. Logs
identify GPU/shard/batch. `worker-memory.json` in the search checkpoint folder
records sampled combined worker RSS and GPU memory (once per second, including
other GPU processes). Sampling may miss brief peaks; unavailable telemetry is
reported as null/empty. Benchmark includes this memory report in its JSON.

Changing search backend or GPU selection rejects old search checkpoints. Use a
new output filename; the sibling `.query-embeddings/` cache is reusable. Legacy
CPU checkpoints from before this change require a fresh output as well.

## Query and export

```bash
python -m retrieval.run query --artifact /kaggle/input/exit-retrieval --query 'Who invented the telephone?' --retrieval-only --output /kaggle/working/hits.json
python -m retrieval.run query --artifact /kaggle/input/exit-retrieval --query 'Who invented the telephone?' --retriever-device cuda:0 --exit-device cuda:1 --reader-backend gemini --output /kaggle/working/answer.json
python -m retrieval.run export --artifact /kaggle/input/exit-retrieval --input /kaggle/input/questions/dev.jsonl --output /kaggle/working/retrieved.jsonl --batch-size 16 --top-k 20
```

Gemini uses `configs/gemini_api.json`; supply credentials with Kaggle Secrets as described by the existing reader. Local readers use `--reader-backend transformers`; their VRAM requirements need separate validation. No automatic multi-GPU model distribution is added. Contriever defaults to CUDA 0; EXIT uses CUDA 1 when available. Existing EXIT timing fields are unchanged; `pipeline_total_time` includes retrieval and inference but excludes model initialization.

Export accepts JSON/JSONL with `question` and an `answers` list. It preserves other fields and adds `ctxs` with `id/title/text/score`, compatible with `reproduce.py`. Preserve `.shards/` and `.query-embeddings/` for the GPU/sharded path; the explicitly selected legacy single-index CPU path uses `.batches/`. Changing input, artifact, top-k or batch size requires a fresh output.

```python
from retrieval.runtime import ContrieverRetriever
retriever = ContrieverRetriever('/kaggle/input/exit-retrieval', device='cuda:0')
hits = retriever.retrieve('Who invented the telephone?', top_k=20)
# Each hit: doc_id, title, text, score
retriever.close()
```

## Validation

Run `python -m pytest tests/test_retrieval_new.py tests/test_retrieval_workflow.py`. Tests use synthetic vectors and a fake encoder without downloading models. Begin with 10,000 matching passages/vectors, then benchmark one official shard for peak RAM, wall time, disk use and query latency. PQ codes alone are around 1.9 GiB for 21M passages; ID mapping, training/sample/shard buffers and SQLite add overhead. IndexPQ scans compressed codes; full-corpus latency and answer-hit@5/@20 must be measured. Synthetic tests do not establish paper-equivalent accuracy.

### Diagnosing API errors

HTTP 401/403 are reported with the Dataset/operation when available and are not retried blindly. Check that the Secret is enabled, the token permits Dataset read/write, and config `owner` is the correct account. An explicit personal `KAGGLE_API_TOKEN` takes priority over the default notebook token. A 403 while probing a new slug is not assumed to mean absence: the uploader checks the authenticated Dataset listing before creating it. Never print your token to debug.

A failed download-only upload from older code is not retried at resume startup. After the API check passes, only meaningful changed SQLite/sample/PQ/index state is saved. Existing `.part` files and legacy checkpoints are preserved.

### Progress logs

For live notebook output use `python -u -m retrieval.prepare resume --config ...`. The notebook uses the same interpreter with `-u` and `subprocess.run(..., check=True)`. `RESUME` and API-check messages appear before heavy processing. `START`/`DONE` mark hashing, extraction, shard loading, checkpoint writing and PQ training; `WORKING` heartbeats show elapsed time every 30 seconds for blocking operations. `PROGRESS` shows real batch counters about every 30 seconds, while `DATASET STATUS` shows remote processing status. Heartbeats report a running operation, not proof of forward progress or an invented percentage. Do not launch a second resume writer against the same root while the first is running.
