//! Retrieval: BM25, dense, reciprocal-rank fusion and cross-encoder rerank.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use fastembed::{RerankInitOptions, RerankerModel, TextEmbedding, TextRerank};
use serde::{Deserialize, Serialize};
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::{Index as Tantivy, IndexReader, TantivyDocument};

use crate::chunk::Chunk;
use crate::index::{self, EmbedModel, Meta};

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Keyword search only.
    Bm25,
    /// Embedding similarity only.
    Dense,
    /// BM25 + dense fused with reciprocal-rank fusion.
    Hybrid,
    /// Hybrid, then a cross-encoder reranks the top candidates.
    Rerank,
}

impl Mode {
    pub fn all() -> [Mode; 4] {
        [Mode::Bm25, Mode::Dense, Mode::Hybrid, Mode::Rerank]
    }
    pub fn name(self) -> &'static str {
        match self {
            Mode::Bm25 => "bm25",
            Mode::Dense => "dense",
            Mode::Hybrid => "hybrid",
            Mode::Rerank => "hybrid+rerank",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, Serialize)]
pub enum Reranker {
    /// jinaai/jina-reranker-v1-turbo-en (small, fast).
    JinaTurbo,
    /// BAAI/bge-reranker-base.
    BgeBase,
}

#[derive(Debug, Clone, Serialize)]
pub struct Hit {
    pub id: usize,
    pub score: f32,
}

pub struct Options {
    pub embed: EmbedModel,
    pub reranker: Reranker,
    /// Candidates handed to the reranker.
    pub rerank_depth: usize,
    /// Whether PR descriptions may be returned.
    pub include_prs: bool,
    /// Push tests, examples and benches down the ranking (see [`demote`]).
    pub demote_tests: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            embed: EmbedModel::BgeSmall,
            reranker: Reranker::JinaTurbo,
            rerank_depth: 40,
            include_prs: true,
            demote_tests: false,
        }
    }
}

pub struct Searcher {
    pub chunks: Vec<Chunk>,
    pub meta: Meta,
    pub opts: Options,
    reader: IndexReader,
    parser: QueryParser,
    id_field: tantivy::schema::Field,
    vectors: Option<(Vec<f32>, usize)>,
    embedder: Option<TextEmbedding>,
    reranker: Option<TextRerank>,
    cache: std::path::PathBuf,
    index_dir: std::path::PathBuf,
}

const RRF_K: f32 = 60.0;
const CANDIDATES: usize = 100;

impl Searcher {
    /// Opens an index. Dense vectors and models load lazily on first use,
    /// so BM25-only runs never touch the model cache.
    pub fn open(dir: &Path, cache: &Path, opts: Options) -> Result<Self> {
        let chunks = index::load_chunks(dir)?;
        let meta = index::load_meta(dir)?;
        let tantivy = Tantivy::open_in_dir(dir.join("bm25")).context("opening bm25 index")?;
        let (_, fields) = index::bm25_schema();
        let mut parser =
            QueryParser::for_index(&tantivy, vec![fields.path, fields.symbol, fields.body]);
        parser.set_field_boost(fields.symbol, 2.0);
        parser.set_field_boost(fields.path, 1.5);
        let reader = tantivy.reader()?;
        Ok(Self {
            chunks,
            meta,
            opts,
            reader,
            parser,
            id_field: fields.id,
            vectors: None,
            embedder: None,
            reranker: None,
            cache: cache.to_path_buf(),
            index_dir: dir.to_path_buf(),
        })
    }

    fn allowed(&self, id: usize) -> bool {
        self.opts.include_prs || self.chunks[id].source != "pr"
    }

    pub fn bm25(&self, query: &str, n: usize) -> Result<Vec<Hit>> {
        let (q, _errors) = self.parser.parse_query_lenient(&index::code_terms(query));
        let searcher = self.reader.searcher();
        let top = searcher.search(&q, &TopDocs::with_limit(n * 2).order_by_score())?;
        let mut hits = Vec::new();
        for (score, addr) in top {
            let doc: TantivyDocument = searcher.doc(addr)?;
            if let Some(id) = index::doc_id(&doc, self.id_field) {
                let id = id as usize;
                if self.allowed(id) {
                    hits.push(Hit { id, score });
                }
            }
        }
        hits.truncate(n);
        Ok(hits)
    }

    fn ensure_dense(&mut self) -> Result<()> {
        if self.vectors.is_none() {
            self.vectors = Some(index::load_vectors(
                &self.index_dir,
                self.opts.embed,
                self.chunks.len(),
            )?);
        }
        if self.embedder.is_none() {
            self.embedder = Some(self.opts.embed.load(&self.cache)?);
        }
        Ok(())
    }

    pub fn dense(&mut self, query: &str, n: usize) -> Result<Vec<Hit>> {
        self.ensure_dense()?;
        let prefixed = format!("{}{}", self.opts.embed.query_prefix(), query);
        let qv = self
            .embedder
            .as_mut()
            .unwrap()
            .embed(vec![prefixed], None)?;
        let qv = index::normalised(qv.into_iter().next().context("empty embedding")?);
        let (data, dims) = self.vectors.as_ref().unwrap();
        let mut scored: Vec<Hit> = data
            .chunks_exact(*dims)
            .enumerate()
            .filter(|(id, _)| self.allowed(*id))
            .map(|(id, v)| Hit {
                id,
                score: dot(v, &qv),
            })
            .collect();
        let n = n.min(scored.len());
        scored.select_nth_unstable_by(n.saturating_sub(1), |a, b| b.score.total_cmp(&a.score));
        scored.truncate(n);
        scored.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(scored)
    }

    pub fn search(&mut self, query: &str, mode: Mode, k: usize) -> Result<Vec<Hit>> {
        let mut hits = match mode {
            Mode::Bm25 => self.bm25(query, CANDIDATES)?,
            Mode::Dense => self.dense(query, CANDIDATES)?,
            Mode::Hybrid | Mode::Rerank => {
                let a = self.bm25(query, CANDIDATES)?;
                let b = self.dense(query, CANDIDATES)?;
                rrf(&[a, b])
            }
        };
        if self.opts.demote_tests {
            hits = demote(&self.chunks, hits);
        }
        if mode == Mode::Rerank {
            hits = self.rerank(query, hits)?;
        }
        hits.truncate(k);
        Ok(hits)
    }

    fn rerank(&mut self, query: &str, hits: Vec<Hit>) -> Result<Vec<Hit>> {
        if self.reranker.is_none() {
            let model = match self.opts.reranker {
                Reranker::JinaTurbo => RerankerModel::JINARerankerV1TurboEn,
                Reranker::BgeBase => RerankerModel::BGERerankerBase,
            };
            self.reranker = Some(
                TextRerank::try_new(
                    RerankInitOptions::new(model)
                        .with_cache_dir(self.cache.clone())
                        .with_max_length(512)
                        .with_execution_providers(index::execution_providers())
                        .with_show_download_progress(true),
                )
                .context("loading reranker")?,
            );
        }
        let depth = self.opts.rerank_depth.min(hits.len());
        let (head, tail) = hits.split_at(depth);
        let docs: Vec<String> = head
            .iter()
            .map(|h| crate::prs::truncate(&self.chunks[h.id].embed_text(), 3000).to_string())
            .collect();
        let doc_refs: Vec<&str> = docs.iter().map(String::as_str).collect();
        let results = self
            .reranker
            .as_mut()
            .unwrap()
            .rerank(query, doc_refs, false, Some(16))?;
        let mut out: Vec<Hit> = results
            .into_iter()
            .map(|r| Hit {
                id: head[r.index].id,
                score: r.score,
            })
            .collect();
        out.sort_by(|a, b| b.score.total_cmp(&a.score));
        out.extend(tail.iter().cloned());
        Ok(out)
    }
}

/// Test, example and benchmark code shares vocabulary with the code under
/// test and tends to crowd out the implementation a question is about. This
/// moves such chunks down by a fixed number of places, without touching scores
/// (so it composes with any retriever's score scale).
pub fn demote(chunks: &[Chunk], hits: Vec<Hit>) -> Vec<Hit> {
    const PLACES: usize = 15;
    let mut keyed: Vec<(usize, Hit)> = hits
        .into_iter()
        .enumerate()
        .map(|(i, h)| {
            let p = &chunks[h.id].path;
            let aux = p.starts_with("tests/")
                || p.contains("/tests/")
                || p.starts_with("examples/")
                || p.starts_with("benches/");
            (i + if aux { PLACES } else { 0 }, h)
        })
        .collect();
    keyed.sort_by_key(|(k, _)| *k);
    keyed.into_iter().map(|(_, h)| h).collect()
}

/// Keeps at most `max` chunks per file, so the excerpts handed to a model
/// cover several places instead of one file's neighbouring functions.
pub fn diversify(chunks: &[Chunk], hits: &[Hit], max: usize) -> Vec<Hit> {
    let mut count: HashMap<&str, usize> = HashMap::new();
    hits.iter()
        .filter(|h| {
            let n = count.entry(chunks[h.id].path.as_str()).or_default();
            *n += 1;
            *n <= max
        })
        .cloned()
        .collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Reciprocal-rank fusion: robust to the two retrievers' incomparable scores.
pub fn rrf(lists: &[Vec<Hit>]) -> Vec<Hit> {
    let mut score: HashMap<usize, f32> = HashMap::new();
    for list in lists {
        for (rank, h) in list.iter().enumerate() {
            *score.entry(h.id).or_default() += 1.0 / (RRF_K + rank as f32 + 1.0);
        }
    }
    let mut out: Vec<Hit> = score
        .into_iter()
        .map(|(id, score)| Hit { id, score })
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
    out
}

/// Collapses chunk hits into a ranked list of distinct file paths.
///
/// A code or doc hit stands for its own file. A PR hit stands for nothing
/// unless `pr_files` is set, in which case the non-test source files that PR
/// changed are credited at its rank: a past fix for a similar bug is a good
/// pointer to where the next one lives.
pub fn rank_files(chunks: &[Chunk], hits: &[Hit], pr_files: bool) -> Vec<String> {
    let mut seen = Vec::<String>::new();
    let mut add = |p: &str| {
        if !seen.iter().any(|s| s == p) {
            seen.push(p.to_string());
        }
    };
    for h in hits {
        let c = &chunks[h.id];
        if c.source != "pr" {
            add(&c.path);
        } else if pr_files {
            for f in pr_changed_files(&c.text) {
                if f.ends_with(".rs") && !f.contains("tests/") && !f.starts_with("examples/") {
                    add(f);
                }
            }
        }
    }
    seen
}

/// The "Files changed" list that [`crate::prs::to_chunk`] appends.
fn pr_changed_files(text: &str) -> impl Iterator<Item = &str> {
    text.split_once("\n\nFiles changed:\n")
        .map(|(_, list)| list)
        .unwrap_or("")
        .lines()
        .filter_map(|l| l.strip_prefix("- "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_prefers_agreement() {
        let a = vec![Hit { id: 1, score: 9.0 }, Hit { id: 2, score: 8.0 }];
        let b = vec![Hit { id: 2, score: 0.9 }, Hit { id: 3, score: 0.8 }];
        let fused = rrf(&[a, b]);
        assert_eq!(fused[0].id, 2);
    }
}
