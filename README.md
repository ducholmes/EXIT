# EXIT: Context-Aware Extractive Compression for RAG

For Contriever-MSMARCO retrieval with precomputed Wikipedia embeddings, resumable
FAISS PQ preparation, SQLite storage, and Kaggle workflows, see
[the retrieval guide](retrieval/README.md).

For COVID-QA experiments over TREC-COVID, start with the CPU-only
[corpus audit notebook](notebooks/kaggle_trec_covid_audit.ipynb), then use the
[TREC-COVID preparation guide](retrieval/TREC_COVID.md) to generate embeddings,
build a Flat FAISS index, and publish resumable public Kaggle Datasets.

[![arXiv](https://img.shields.io/badge/arXiv-2412.12559-b31b1b.svg)](https://arxiv.org/abs/2412.12559)

Official implementation of **EXIT: Context-Aware Extractive Compression for
Enhancing Retrieval-Augmented Generation**.

EXIT splits each retrieved document into sentences, scores every sentence with
its complete containing document as context, and keeps sentences whose
normalized `Yes` probability passes a threshold. Selected sentences are
reassembled in their original document and sentence order.

```text
retrieved document -> sentence candidates -> batched Yes/No scoring -> ordered context
                                          P(Yes)
score = ----------------------------------------------------------------
        P(Yes) + P(No) over the two exact next-token classifier labels
```

## Installation

For normal development:

```bash
conda create -n exit python=3.10
conda activate exit
pip install -r requirements.txt
```

For a Linux/CUDA paper run, `requirements-paper.txt` provides an auditable
reference stack:

```bash
pip install -r requirements-paper.txt
```

The paper explicitly reports vLLM 0.5.5 but does not publish the other package
versions. The remaining pins in that file are a compatible repository profile,
not a claim about the authors' original environment.

The released Llama readers are gated Hugging Face models, so accept their
licenses and authenticate before running the example.

## Quickstart

`ExitRAG` accepts already retrieved documents. It does not load a retriever.

```python
from exit_rag import Document, ExitRAG

rag = ExitRAG(
    compression_base_model="google/gemma-2b-it",
    compression_model="doubleyyh/exit-gemma-2b",
    reader_model="meta-llama/Llama-3.1-8B-Instruct",
    batch_size=8,
)

query = "How do solid-state drives improve computer performance?"
documents = [
    Document(
        title="Computer Storage Technologies",
        text=(
            "Solid-state drives use flash memory without moving parts. "
            "They provide faster data access and reduce boot and loading times. "
            "I bought my computer last week."
        ),
    )
]

result = rag.run_rag(query, documents)
print(result["compressed_context"])
print(result["answer"])
print(result["compression_time"], result["reading_time"], result["total_time"])
```

The compressor batches sentence prompts, but each prompt contains only the
candidate's source document. It never concatenates all Top-k documents into
`Full context`. A document that exceeds the Gemma context window raises an
error rather than silently truncating the candidate sentence or classifier
instruction.

To run the same reader without loading or using the compressor, set
`use_compressor=False`. The original retrieved documents are passed to the
reader as context:

```python
rag = ExitRAG(
    reader_model="meta-llama/Llama-3.1-8B-Instruct",
    use_compressor=False,
)
result = rag.run_rag(query, documents)
print(result["compressed_context"])  # Contains the original, uncompressed context
print(result["compression_time"])    # 0.0
```

The no-compressor path still applies the reader's context length limit, so
long retrieved contexts can raise an overflow error. For benchmark runs, add
`--no-compressor` to the `reproduce.py` command; compression latency is zero
and the summary marks the compressor as disabled.

## Reproducing the paper setup

The immutable reference settings and all items not reported by the paper are in
[`configs/paper_v3.json`](configs/paper_v3.json). The primary evaluation setup
is:

| Component | Paper setting |
|---|---|
| Retriever | Contriever-MSMARCO |
| Corpus | December 2018 Wikipedia dump |
| Retrieval depths | Top-5 and Top-20 |
| Compressor | Gemma-2B-it + EXIT adapter, 4-bit/float16 |

EXIT precision is configurable through `--compression-compute-dtype`
(`auto`, `float16`, `float32`, `bfloat16`). `auto` preserves FP16 on GPU and
FP32 on CPU. To run unquantized EXIT with FP32 weights and compute, use
`--no-4bit --compression-compute-dtype float32`; CUDA FP16 autocast is disabled
in this mode. This does not change the reader dtype. Use a new output filename
when changing precision because resume fingerprints include this setting.

The Transformers reader has a separate `--reader-dtype` option with the same
choices. Use `--reader-dtype float32` for unquantized FP32 reader weights;
`auto` preserves the existing FP16 GPU default. This option does not affect
Gemini or the compressor. Choose a new output when changing reader precision.

### Two-stage EXIT on two T4 GPUs

For the **no-compressor baseline** with an independent unquantized FP16 reader
on each GPU, use:

```bash
python -m parallel_reader --input /path/retrieved-top20.jsonl --output outputs/baseline-parallel.jsonl --top-k 5 --gpus 0,1 --limit 100
```

Remove `--limit` and choose a new output for full dev. Llama-8B FP16 does not fit
fully within one T4's usable VRAM, so this mode deliberately allows **CPU
offload**. It does not quantize the reader. Two worker processes each see a
single GPU and different question subsets. The default weight-placement budget
is 85% of currently free GPU memory and, combined across active workers, 60% of
available host RAM. Budgets are not total process-memory caps: activations,
loading overhead and other packages can still cause OOM. CPU/GPU transfers can
make this slower than one model split across both GPUs; compare pilot wall time.

Restore the complete `<output>.workers/` directory from Kaggle Input into Working
to resume with the same command. It contains a semantic manifest, partition
inputs, per-worker JSONL results and `.progress.json` files. Stored memory budgets
are reused on resume. Final results are merged by original question index; no
final JSONL/summary is published until every question has a valid result. GPU
selection and semantic settings must remain unchanged. Old single-process
baseline results are not automatically migrated. `parallel_reader` requires
PyTorch CUDA and psutil; the GPU requirements already include psutil.

The underlying `reproduce.py` also accepts paired
`--reader-gpu-memory-gib` / `--reader-cpu-memory-gib` budgets for explicit
Transformers auto placement with CPU offload. Leave `--device` unset for these.

#### EXIT compression stage followed by reader

To use independent readers on the compressed contexts, pass
`--reader-mode parallel` to `staged_reproduce`. Stage 1 remains parallel EXIT;
stage 2 launches one reader per GPU on disjoint question indices. Reader dtype
is preserved (FP16 by default), no reader quantization is introduced, and CPU
offload is allowed with the same 85% GPU / combined 60% available RAM weight
placement policy as the baseline. `--reader-gpu-memory-fraction` adjusts the GPU
budget. Each worker logs its assigned/resumed count, current question and saves.

The notebook explicitly chooses parallel readers. The CLI default remains
`--reader-mode sharded` for compatibility: one reader across GPUs, GPU-only.
Switching only reader mode or placement budgets does not invalidate existing
compression/answer checkpoints, and completed questions are not regenerated.
Current reader execution settings are saved separately in
`<output>.stages/reader-execution.json` and reported in the summary; reused answers
may come from the previous placement. Model/dtype/input changes still reject
resume. CPU offload can reduce throughput; compare a pilot before full dev.

Use the staged runner when keeping EXIT FP32 and the reader FP16 together causes
VRAM pressure or leaves compression running on only one GPU:

```bash
python -m staged_reproduce --input /path/retrieved-top20.jsonl --output outputs/top5-staged.jsonl --dataset 2wiki --split dev --top-k 5 --gpus 0,1 --no-4bit --compression-compute-dtype float32 --reader-dtype float16 --batch-size 1 --latency-repeats 1
```

Each GPU runs one EXIT copy, assigned questions by original index modulo worker
count. Compression is persisted before two compressor processes exit. Only then
does a new process load the reader across the selected GPUs, using at most 85%
of measured free VRAM per GPU for model placement. CPU/disk offload is rejected;
there is no automatic precision reduction. The remaining VRAM is a reserve, not
a guarantee against OOM for long prompts/generation. Model splitting across
GPUs is sequential layer execution and does not imply a twofold reader speedup.

Atomic per-question JSON checkpoints and `manifest.json` live in
`<output>.stages/`. Keep/restore that entire directory from Kaggle Input into
Working to resume with the same command; no special resume flag is needed for
staged checkpoints. The final JSONL is assembled in original question order and
its summary is written only when every answer exists. Incomplete questions are
retried, and completed compression is reused without reloading EXIT if no work
remains. Changes to input hash or semantic settings reject resume. GPU allocation
may change since the assignment is derived from global question indices.

Old `reproduce.py` results can be migrated into a **new** staged output:

```bash
python -m staged_reproduce --input /path/retrieved-top20.jsonl --output outputs/top5-staged.jsonl --top-k 5 --resume-from /kaggle/input/checkpoint/old.jsonl --confirm-legacy-compression-settings
```

The companion `old.jsonl.progress.json` is required and remains read-only. Input
hash, question index/ID/query/answers and stored run settings must match. Old
manifests often omitted compressor dtype/quantization/revisions: the confirmation
flag attests that these were checked against the original command (default here:
EXIT FP32 without quantization). It cannot override a known conflicting field.
Do not infer precision from the old output filename. For example, the name may
contain `reader-fp32` even though its manifest records `reader_dtype: float16`.

Start with `--limit 100` and a separate pilot output. Per-question compression,
reading and summed service times remain separate from invocation wall time,
which includes model loading and parallel scheduling. Summary latency standard
deviation is across per-question means. Saved wall totals cover successful
invocations only; they do not include killed sessions. No GPU timing claims are
made until the notebook pilot has run on the actual Kaggle environment.
| Threshold | 0.5 |
| Readers | Llama-3.1-8B-Instruct and Llama-3.1-70B-Instruct |
| Splits | NQ dev, TriviaQA test, HotpotQA dev, 2WikiMultiHopQA dev |
| Metrics | EM, F1, token count, compression/read/total latency |

The repository runner starts from pre-retrieved CompAct-style JSON or JSONL:

```json
{
  "question": "Who wrote the novel?",
  "answers": ["Example Author"],
  "ctxs": [
    {"title": "Document title", "text": "Document text", "score": 12.3}
  ]
}
```

Validate an artifact without loading models:

```bash
python reproduce.py \
  --input data/hotpotqa-dev.jsonl \
  --output results/hotpotqa-top5.jsonl \
  --dataset hotpotqa \
  --top-k 5 \
  --validate-only
```

Run compression and QA:

```bash
python reproduce.py \
  --input data/hotpotqa-dev.jsonl \
  --output results/hotpotqa-top5.jsonl \
  --dataset hotpotqa \
  --top-k 5 \
  --latency-repeats 5
```

Raw predictions and sentence decisions are written to the requested JSONL. A
neighboring `*.summary.json` records metrics, token retention, per-stage
latency, input SHA-256, Git SHA, requested/resolved model revisions, and the
runtime environment.

### Inspect compressor logits without a reader

```bash
python reproduce.py \
  --input data/hotpotqa-dev.jsonl \
  --output results/hotpotqa-top5-compressor-debug.jsonl \
  --dataset hotpotqa --top-k 5 --batch-size 1 --limit 5 \
  --compressor-only --debug-compressor
```

`--compressor-only` loads only EXIT: it does not load a reader model/tokenizer,
call a reader API, or score answers. Prediction, EM/F1 and reading latency are
`null`; token counts use the compressor tokenizer. It also works without debug.
`--debug-compressor` alone keeps the full compression-and-reader pipeline.

The default diagnostic file is `<output-stem>.compressor-debug.jsonl`. Override
it with `--debug-compressor-output PATH`. Each `sentence` event contains query,
document and sentence indices (all zero-based), the source document ID when
available, the exact prompt, token lengths, batch position, Yes/No logits and
token IDs, normalized and full-vocabulary probabilities, label mass, threshold,
selection and the top five next-token candidates. Source IDs come from `ctxs.id`
or `ctxs.docid`; missing IDs are `null`. Model/runtime metadata lives in the
adjacent `*.compressor-debug.jsonl.metadata.json` file.

The logger commits a `compression_complete` event before the reader runs, so
diagnostics survive reader failures. Each attempt/repeat has its own
`attempt_id`; successful main-output records reference these through
`compression_debug_attempt_ids`. Warmups are not logged. Rerun the same command
to resume; choose new output paths when changing modes or inference settings.
Interrupted attempts remain available for inspection. Only an unterminated
final debug line is discarded on resume; corruption in complete lines is an error.

In `notebooks/kaggle_hotpotqa_full_pipeline.ipynb`, enable `COMPRESSOR_ONLY` and
`DEBUG_COMPRESSOR`, and set `RUN_LIMIT = 5` for a small diagnostic run. The
baseline reader cells are skipped in compressor-only mode. The inspection cell
filters logs by query/document/sentence and displays prompts and top tokens.
Debug collection adds overhead; do not use its latency to benchmark inference.

### HotpotQA distractor validation with a Gemma API reader

The provided Hugging Face contexts can be used directly for a paired
compressor-on/off comparison (they are not the paper's independently retrieved
Top-k results). Export the validation split as JSONL with ten contexts per
question. Rows that do not contain exactly ten contexts are skipped and
recorded in the adjacent manifest so both evaluation conditions can use the
same filtered input:

```bash
python prepare_reproduce_data.py \
  --output data/hotpotqa-distractor-validation.jsonl
```

Copy `configs/gemini_api.example.json` to `configs/gemini_api.json`, set the
AI Studio project ID, choose `gemma-4-26b-a4b-it` or `gemma-4-31b-it`, and fill
in that model's RPM, input TPM, and RPD values from AI Studio. The runner uses
80% of each configured limit, counts input tokens before each generation call, stores usage state, and
pauses when its safe daily budget is reached. Set `GEMINI_API_KEY` in the
environment. Keep using the same quota state file for both runs so usage is
shared between them. Optional `timeout_seconds` and `max_attempts` fields in
the Gemini config control the per-request timeout and total attempts; defaults
are 300 seconds and 3 attempts.

Run the two conditions on the identical input with `--top-k 10`:

```bash
python reproduce.py \
  --input data/hotpotqa-distractor-validation.jsonl \
  --output results/hotpotqa-gemma-exit.jsonl \
  --dataset hotpotqa --split validation --top-k 10 \
  --reader-backend gemini --gemini-config configs/gemini_api.json

python reproduce.py \
  --input data/hotpotqa-distractor-validation.jsonl \
  --output results/hotpotqa-gemma-no-exit.jsonl \
  --dataset hotpotqa --split validation --top-k 10 \
  --reader-backend gemini --gemini-config configs/gemini_api.json \
  --no-compressor
```

Each completed example is appended immediately. If the daily safe cap is
reached, rerun the same command after the Pacific-time reset to resume. A 429
from Google pauses the run without automatic retries; check the AI Studio
project usage before resuming. Quota state covers only this runner, so use a
dedicated project or account for other API traffic from that project. The API
key is read from the environment and is never written to the output.

The runner supports Transformers and the Gemini API. API/network latency is
not directly comparable with local Transformers or the paper's vLLM 0.5.5
latency. Retrieval latency is excluded because the paper's reported end-to-end
table measures compression plus reader generation.

### Important reproduction limits

The paper does not report exact dataset/index/model revisions, the retrieval
index construction parameters, random seed, spaCy pipeline/version, LoRA target
modules, quantization subtype, maximum sequence length, or reader stopping
configuration. Pin these values and retain the generated manifests for any
strict comparison. The v3 paper also contains a few result-table differences,
so report confidence intervals and raw artifacts rather than only one headline
number.

## Training the compressor

The training pipeline uses HotpotQA supporting-fact annotations:

- positive: supporting-fact sentence;
- hard negative: another sentence in the same supporting document;
- random negative: a sentence paired with a different query;
- target ratio: `positive : hard negative : random negative = 2 : 1 : 1`.

Training retains HotpotQA's supplied sentence arrays so supporting-fact indices
stay aligned; inference uses spaCy's rule-based sentencizer. This is recorded in
the dataset manifest because the paper does not publish the exact alignment
procedure used between those two representations.

See [`train/README.md`](train/README.md) for deterministic data preparation,
paper hyperparameters, checkpointing, and classifier evaluation commands.

## Tests

```bash
pytest -q
```

The regression suite fixes the paper-critical behavior: document-local context,
batched sentence scoring, exact Yes/No normalization, no silent overflow,
original-order reassembly, and the valid empty-compression case.

## Citation

```bibtex
@article{hwang2024exit,
  title={EXIT: Context-Aware Extractive Compression for Enhancing Retrieval-Augmented Generation},
  author={Hwang, Taeho and Cho, Sukmin and Jeong, Soyeong and Song, Hoyun and Han, SeungYoon and Park, Jong C.},
  journal={arXiv preprint arXiv:2412.12559},
  year={2024}
}
```
