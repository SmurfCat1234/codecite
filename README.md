# codecite

Ask questions about a large codebase and get answers that cite `file:line`, plus an evaluation that shows how often that actually works and where it breaks.

The demo corpus is [wgpu](https://github.com/gfx-rs/wgpu) at `v30.0.0` (~360k lines of Rust across 788 files) plus two years of merged pull-request descriptions. The test set is built from real bug reports that were fixed **after** that snapshot, so the answers can't leak into the index.

Written in Rust as a single binary: tree-sitter chunking, tantivy BM25, local ONNX embeddings and reranking (fastembed), and a small axum web UI. Answer generation can use a local model (Ollama), a hosted API (Anthropic, Gemini, any OpenAI-compatible server), or a CLI you are already signed in to.

<!-- RESULTS -->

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
                 cross-encoder rerank (jina-reranker-v1-turbo)
                               │
          top 8 excerpts, numbered ──▶ LLM ──▶ answer with [n] citations
                                               │
                          citations checked: [n] must be an excerpt it was given
```

- **Code-aware chunks.** Each chunk is one item a person would cite: a function, a method (named with its `impl` header, e.g. `wgpu_core::device::resource::impl Device::create_buffer`), a struct or enum. Leading doc comments and attributes stay attached. Items over 120 lines are split into overlapping windows, so nothing is silently truncated.
- **Identifier-aware BM25.** `createRenderPipeline`, `create_render_pipeline` and "create render pipeline" share terms; the whole identifier is kept too, so exact-name queries still rank first. Symbol and path fields are boosted.
- **Hybrid retrieval.** BM25 and dense results are merged with reciprocal-rank fusion (scores from the two retrievers are not comparable, ranks are), then a cross-encoder reranks the top 40.
- **Grounded answers.** The model only sees numbered excerpts and must cite them. Citations to excerpts it was never given are flagged in the CLI and the UI, and answers that cite nothing get a warning.
- **Permalinks.** Every source links to the exact lines on GitHub at the indexed commit.

## Usage

```powershell
cargo build --release

# 1. Source snapshot and PR history (PR fetching uses the GitHub CLI's login).
git clone --depth 1 --branch v30.0.0 https://github.com/gfx-rs/wgpu data/wgpu-v30.0.0
./target/release/codecite fetch-prs --repo gfx-rs/wgpu --from 2024-07-01 --to 2026-08-01 --out data/prs-index.jsonl

# 2. Index (BM25 takes seconds; embeddings a few minutes on CPU).
./target/release/codecite index --src data/wgpu-v30.0.0 --repo gfx-rs/wgpu --prs data/prs-index.jsonl --prs-before 2026-07-01T21:07:34Z
./target/release/codecite embed --model bge-small

# 3. Search, ask, or open the UI.
./target/release/codecite search "where are bind group layouts deduplicated"
./target/release/codecite ask "how does queue.write_buffer reach the GPU?" --backend ollama:qwen2.5-coder:14b
./target/release/codecite serve --backend ollama:qwen2.5-coder:14b --backend gemini:gemini-2.5-flash
```

Backends: `ollama:<model>`, `openai:<model>` (`OPENAI_BASE_URL`, `OPENAI_API_KEY`), `gemini:<model>` (`GEMINI_API_KEY`), `anthropic:<model>` (`ANTHROPIC_API_KEY`), or `cli:<command>` for any CLI that reads a prompt on stdin, e.g. `cli:claude -p`. The web UI binds to `127.0.0.1` and only offers the backends given on the command line.

## Evaluation

<!-- EVAL -->

## License

MIT
