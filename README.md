# codecite

Ask questions about a large codebase and get answers that cite `file:line`, plus an evaluation that shows how often that actually works and where it breaks.

The demo corpus is [wgpu](https://github.com/gfx-rs/wgpu) at `v30.0.0` (~360k lines of Rust across 788 files) plus two years of merged pull-request descriptions. The test set is built from real bug reports that were fixed **after** that snapshot, so the answers can't leak into the index.

Written in Rust as a single binary: tree-sitter chunking, tantivy BM25, local ONNX embeddings and reranking (fastembed), and a small axum web UI. Answer generation can use a local model (Ollama), a hosted API (Anthropic, Gemini, any OpenAI-compatible server), or a CLI you are already signed in to.

![codecite answering a question about wgpu, with citations linked to the source excerpts](docs/screenshot.png)

## Results at a glance

On 101 questions (86 real bug reports filed against wgpu, 15 hand-written "where is X?" lookups):

- **Retrieval** finds a file the real fix touched in the top 5 for **70%** of questions and in the top 10 for **75%** (hybrid search). Keyword search alone gets 56% / 66%.
- **Answers** (50-question subset, graded by an LLM judge and spot-checked by hand): Claude Sonnet is fully correct on **50%** and partly correct on 40%; GPT-6.2 is fully correct on 36% and partly correct on 56%.
- **Retrieval is the ceiling.** When a gold file was among the excerpts, Sonnet was fully correct on 23 of 34 questions. When none was, it was fully correct on 2 of 16, and said so instead of guessing on 13 of those 16.
- **No invented citations.** 0 of 100 answers cited an excerpt they were not given. Only 1 Sonnet answer and 2 GPT answers were confidently wrong.

## How it works

```
source tree ──tree-sitter──▶ chunks (fn / method / struct / enum / trait, doc comments attached)
merged PRs ──gh api──────▶ chunks (title, description, files changed)
                               │
                 ┌─────────────┴─────────────┐
            BM25 (tantivy)            dense vectors (bge-small, local ONNX)
   identifiers split: createRenderPipeline → create render pipeline
                 └──────── reciprocal-rank fusion ────────┘
                               │
        tests/examples pushed down · optional cross-encoder rerank
                               │
   top 8 excerpts (≤ 2 per file), numbered ──▶ LLM ──▶ answer with [n] citations
                                               │
                          citations checked: [n] must be an excerpt it was given
```

- **Code-aware chunks.** Each chunk is one item a person would cite: a function, a method (named with its `impl` header, e.g. `wgpu_core::device::resource::impl Device::create_buffer`), a struct or enum. Leading doc comments and attributes stay attached. Items over 120 lines are split into overlapping windows, so nothing is silently truncated.
- **Identifier-aware BM25.** `createRenderPipeline`, `create_render_pipeline` and "create render pipeline" share terms; the whole identifier is kept too, so exact-name queries still rank first. Symbol and path fields are boosted.
- **Hybrid retrieval.** BM25 and dense results are merged with reciprocal-rank fusion (scores from the two retrievers are not comparable, ranks are). A cross-encoder can rerank the top 40; it helps short questions and hurts long bug reports, so it is off by default (see the evaluation).
- **Grounded answers.** The model only sees numbered excerpts and must cite them. Citations to excerpts it was never given are flagged in the CLI and the UI, and answers that cite nothing get a warning.
- **Diverse context.** The model gets the top 8 excerpts with at most 2 per file, so one long file can't fill the whole context.
- **Permalinks.** Every source links to the exact lines on GitHub at the indexed commit. The UI also takes `?q=...&ask=1` links.

## Usage

```powershell
cargo build --release                      # CPU
cargo build --release --features directml  # Windows: embeddings and reranking on the GPU

# 1. Source snapshot and PR history (PR fetching uses the GitHub CLI's login).
git clone --depth 1 --branch v30.0.0 https://github.com/gfx-rs/wgpu data/wgpu-v30.0.0
./target/release/codecite fetch-prs --repo gfx-rs/wgpu --from 2024-07-01 --to 2026-08-01 --out data/prs-index.jsonl

# 2. Index. BM25 takes seconds; embedding 16k chunks takes ~2 minutes on an RTX 4080 with DirectML.
./target/release/codecite index --src data/wgpu-v30.0.0 --repo gfx-rs/wgpu --prs data/prs-index.jsonl --prs-before 2026-07-01T21:07:34Z
./target/release/codecite embed --model bge-small

# 3. Search, ask, or open the UI.
./target/release/codecite search "where are bind group layouts deduplicated"
./target/release/codecite ask "how does queue.write_buffer reach the GPU?" --backend ollama:qwen2.5-coder:14b
./target/release/codecite serve --backend ollama:qwen2.5-coder:14b --backend gemini:gemini-2.5-flash
```

API keys are read from environment variables only. They are never written to the index, the results or any log, and the web UI never sees them. Set them in your own shell, for example in PowerShell:

```powershell
$env:GEMINI_API_KEY = "<your key>"
```

Backends: `ollama:<model>`, `openai:<model>` (`OPENAI_BASE_URL`, `OPENAI_API_KEY`), `gemini:<model>` (`GEMINI_API_KEY`), `anthropic:<model>` (`ANTHROPIC_API_KEY`), or `cli:<command>` for any CLI that reads a prompt on stdin, e.g. `cli:claude -p`. The web UI binds to `127.0.0.1` and only offers the backends given on the command line.

## Evaluation

### How the test set is built

The index is a snapshot: wgpu at tag `v30.0.0` (2026-07-01), plus the 2,094 PRs merged before it. The questions come from after it:

- **86 bug reports.** I took every PR merged between the snapshot and 2026-12-08 that closes an issue and changes one to four non-test source files that already existed at the snapshot. The question is the issue as its reporter wrote it (title and the first 1,200 characters of the body): stack traces, driver names, half-guesses and all. The gold answer is the set of source files the fixing PR changed. The fix is newer than the index, so neither the PR nor the fixed code can leak in. Two candidates were dropped by hand: issue-6826, a tracking issue that its PR only partly addressed, and issue-8872, where naga already supported the feature and the PR only changed how it is reported. The full candidate pool is in [eval/candidates.jsonl](eval/candidates.jsonl).
- **15 lookups.** Hand-written "where is X done?" questions, phrased the way a newcomer would ask them, with gold files checked by reading the code ([eval/lookup.jsonl](eval/lookup.jsonl)).

Retrieval is scored at file level: chunks are collapsed into a ranked list of distinct files. Hit@k means a gold file is in the top k files. Recall@10 is the share of gold files in the top 10, and MRR is the mean reciprocal rank of the first gold file.

### Retrieval (101 questions, default settings)

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| BM25 | 25% | 56% | 66% | 59% | 0.39 |
| Dense (bge-small) | 34% | 67% | **78%** | 67% | 0.49 |
| **Hybrid (RRF)** | **35%** | **70%** | 75% | 66% | **0.51** |
| Hybrid + rerank | 28% | 66% | **79%** | **69%** | 0.44 |

Split by question type (Hit@5 / MRR):

| Mode | Bug reports (86) | Lookups (15) |
|---|---|---|
| BM25 | 53% / 0.38 | 73% / 0.44 |
| Dense | 64% / 0.48 | 87% / 0.58 |
| Hybrid | 66% / 0.50 | 93% / 0.54 |
| Hybrid + rerank | 63% / 0.41 | 87% / 0.62 |

### What helped and what didn't

Each row changes one thing from the baseline; all rows use hybrid retrieval.

| Change (all 101 questions) | Hit@1 | Hit@5 | MRR | Verdict |
|---|---|---|---|---|
| Baseline: bge-small, PRs indexed | 31% | 68% | 0.47 | |
| Push tests/examples/benches 15 places down | 35% | 70% | 0.51 | kept (default) |
| Code-trained embeddings (jina-v2-base-code, 768-d) instead of bge-small (384-d) | 33% | 64% | 0.45 | not worth 2x the size and 2.6x the indexing time |
| Leave PR descriptions out of the index | 31% | 69% | 0.47 | no measurable difference; kept so answers can cite past PRs |
| Credit the files a retrieved PR changed | 28% | 63% | 0.43 | worse; likely because old PRs pull in files unrelated to the new bug |
| Cross-encoder rerank of the top 40 (jina-reranker-v1-turbo) | 27% | 63% | 0.43 | hurts on bug reports, helps on short lookups (see the split above) |
| Bigger reranker (bge-reranker-base) | 19% | 57% | 0.35 | worse still |

With 101 questions, one question is one percentage point, so differences under about 5 points are noise. The reranker result is the clearest negative: both rerankers truncate to 512 tokens, and a bug report with a stack trace uses most of that on the query, so the reranker has little left to compare against. The test demotion is a prior, not a free win: it is right when people ask where something is implemented, which is what this tool is for, and it would be wrong for "which test covers X?".

### Answers (50 questions: the 15 lookups and 35 evenly spaced bug reports)

Each model gets the top 8 hybrid excerpts (at most 2 per file) and must cite them. Claude Opus grades each answer against the fixing PR: 2 = right place and right mechanism, 1 = right area but vague or incomplete, 0 = wrong. I read 8 of the grades against the PRs myself and agreed with all 8; the judge is strict about hedged answers that find the right function but don't commit to a cause.

| | Claude Sonnet | GPT-6.2 (Codex) |
|---|---|---|
| Gold file among the excerpts (retrieval ceiling) | 68% | 68% |
| Cited a gold file | 68% | 64% |
| Cited an excerpt it was never given | 0% | 0% |
| Judge: correct / partial / wrong | **50%** / 40% / 10% | 36% / 56% / 8% |
| Said it couldn't answer from the excerpts | 38% | 26% |
| Mean model latency | 13.2 s | 13.5 s |

The judge is from the same family as one of the models it grades, so treat the gap between them with some suspicion. Both models ran through their CLIs with tools disabled and from an empty directory, so they could only use the excerpts.

### Where it fails

The 25 questions where hybrid search missed every gold file in the top 10, sorted by hand (per-question results in [eval/results/bge-small-demote-tests/retrieval.jsonl](eval/results/bge-small-demote-tests/retrieval.jsonl)):

| Why it missed | Count | Example |
|---|---|---|
| The crash is far from the bug | 8 | "naga panicked at `back/hlsl/storage.rs`" was fixed in the WGSL front end, which should have rejected the shader. Retrieval finds the code in the stack trace, which is where it crashed, not where the mistake is. |
| Right subsystem, wrong file | 6 | "User-defined locations should be rejected in compute shaders" found wgpu-core's validation; the fix went into naga's validator, which checks the same thing one layer down. |
| Nothing in the report names code | 4 | "wgpu crashes on Motorola G54 with PowerVR BXM-8-256", "First frame does not render due to being somehow occluded". |
| Tests or repository boilerplate crowd out the code | 4 | For issue-4963 the top three files were `AGENTS.md` and two `.github/` templates, which read like bug reports themselves. |
| Change spans crates or build files | 2 | "`write_only` unit tests fail to build with `--no-default-features`" was fixed in four crates' `lib.rs`. |
| Lookup worded differently from the code | 1 | "Which code checks that a shader's inputs match the pipeline?" ranks the public API docs above `validation.rs`. |

On the answer side, the failures follow retrieval. Sonnet's one confidently wrong answer was issue-10046 (the first row): it explained the panic from the backend code it was given. Asked in the UI, "Where are bind group layouts deduplicated?" retrieves the dedup tests and the API docs but not `wgpu-core/src/pool.rs`, which never uses the word; the answer says the excerpts don't show the mechanism rather than inventing one.

### What I would try next

1. Drop `.github/` and agent instruction files from the index (fixes the boilerplate group for free).
2. Rewrite bug reports into a short search query with the LLM before retrieval, and stop handing whole stack traces to the reranker.
3. Follow the call graph one hop from the retrieved functions, so "panicked in the backend" can reach the front end that produced the input.
4. A local model run. The Ollama backend is implemented but not part of these results yet.

Everything above is reproducible: `eval-retrieval` and `eval-answers` write the per-question results to [eval/results](eval/results).

## License

MIT
