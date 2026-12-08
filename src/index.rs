//! On-disk index: chunk metadata, a BM25 (tantivy) index and dense vectors.
//!
//! Layout of an index directory:
//! - `meta.json`        corpus name, commit, chunk count
//! - `chunks.jsonl`     one [`Chunk`] per line; line number = chunk id
//! - `bm25/`            tantivy index over code-aware terms
//! - `vectors-<model>.bin` row-major, L2-normalised f32 vectors

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
use serde::{Deserialize, Serialize};
use tantivy::schema::{
    FAST, Field, INDEXED, IndexRecordOption, STORED, Schema, TextFieldIndexing, TextOptions,
};
use tantivy::{Index as Tantivy, TantivyDocument, doc};

use crate::chunk::Chunk;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Meta {
    pub corpus: String,
    /// Commit the code chunks were taken from, used for permalinks.
    pub commit: String,
    /// `owner/name` on GitHub, used for permalinks.
    pub repo: String,
    pub chunks: usize,
}

/// Dense embedding models this tool knows how to prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
pub enum EmbedModel {
    /// BAAI/bge-small-en-v1.5 (384-d, fast on CPU).
    BgeSmall,
    /// BAAI/bge-base-en-v1.5 (768-d).
    BgeBase,
    /// jinaai/jina-embeddings-v2-base-code (768-d, trained on code).
    JinaCode,
}

impl EmbedModel {
    pub fn slug(self) -> &'static str {
        match self {
            Self::BgeSmall => "bge-small",
            Self::BgeBase => "bge-base",
            Self::JinaCode => "jina-code",
        }
    }

    fn fastembed(self) -> EmbeddingModel {
        match self {
            Self::BgeSmall => EmbeddingModel::BGESmallENV15,
            Self::BgeBase => EmbeddingModel::BGEBaseENV15,
            Self::JinaCode => EmbeddingModel::JinaEmbeddingsV2BaseCode,
        }
    }

    /// Asymmetric retrieval prompt for queries, per model card.
    pub fn query_prefix(self) -> &'static str {
        match self {
            Self::BgeSmall | Self::BgeBase => {
                "Represent this sentence for searching relevant passages: "
            }
            Self::JinaCode => "",
        }
    }

    pub fn load(self, cache: &Path) -> Result<TextEmbedding> {
        TextEmbedding::try_new(
            TextInitOptions::new(self.fastembed())
                .with_cache_dir(cache.to_path_buf())
                .with_max_length(512)
                .with_execution_providers(execution_providers())
                .with_show_download_progress(true),
        )
        .with_context(|| format!("loading embedding model {}", self.slug()))
    }
}

/// GPU execution provider when built with `--features directml`; ONNX
/// Runtime falls back to the CPU for anything the GPU provider can't run.
pub fn execution_providers() -> Vec<fastembed::ExecutionProviderDispatch> {
    #[cfg(feature = "directml")]
    {
        vec![ort::ep::DirectML::default().build()]
    }
    #[cfg(not(feature = "directml"))]
    {
        Vec::new()
    }
}

pub struct Bm25Fields {
    pub id: Field,
    pub path: Field,
    pub symbol: Field,
    pub body: Field,
}

pub fn bm25_schema() -> (Schema, Bm25Fields) {
    let mut b = Schema::builder();
    let text = TextOptions::default().set_indexing_options(
        TextFieldIndexing::default()
            .set_tokenizer("en_stem")
            .set_index_option(IndexRecordOption::WithFreqsAndPositions),
    );
    let id = b.add_u64_field("id", INDEXED | STORED | FAST);
    let path = b.add_text_field("path", text.clone());
    let symbol = b.add_text_field("symbol", text.clone());
    let body = b.add_text_field("body", text);
    (
        b.build(),
        Bm25Fields {
            id,
            path,
            symbol,
            body,
        },
    )
}

/// Expands identifiers so `createRenderPipeline`, `create_render_pipeline`
/// and "create render pipeline" all share terms. The whole identifier is
/// kept as well, so exact-name queries still rank highest.
pub fn code_terms(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    for word in text.split(|c: char| !(c.is_alphanumeric() || c == '_')) {
        if word.is_empty() {
            continue;
        }
        let parts = split_identifier(word);
        if parts.len() > 1 {
            out.push_str(&word.replace('_', "").to_lowercase());
            out.push(' ');
        }
        for p in parts {
            out.push_str(&p);
            out.push(' ');
        }
    }
    out
}

fn split_identifier(word: &str) -> Vec<String> {
    let mut parts = Vec::new();
    for piece in word.split('_').filter(|p| !p.is_empty()) {
        let chars: Vec<char> = piece.chars().collect();
        let mut cur = String::new();
        for (i, &c) in chars.iter().enumerate() {
            let prev = i.checked_sub(1).map(|j| chars[j]);
            let next = chars.get(i + 1).copied();
            let boundary = c.is_uppercase()
                && prev.is_some_and(|p| {
                    p.is_lowercase()
                        || p.is_ascii_digit()
                        || (p.is_uppercase() && next.is_some_and(char::is_lowercase))
                });
            if boundary && !cur.is_empty() {
                parts.push(std::mem::take(&mut cur).to_lowercase());
            }
            cur.push(c);
        }
        if !cur.is_empty() {
            parts.push(cur.to_lowercase());
        }
    }
    parts
}

pub fn build(dir: &Path, meta: &Meta, chunks: &[Chunk]) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut f = std::io::BufWriter::new(std::fs::File::create(dir.join("chunks.jsonl"))?);
    for c in chunks {
        serde_json::to_writer(&mut f, c)?;
        writeln!(f)?;
    }
    f.flush()?;
    std::fs::write(dir.join("meta.json"), serde_json::to_string_pretty(meta)?)?;

    let t = Instant::now();
    let bm25_dir = dir.join("bm25");
    if bm25_dir.exists() {
        std::fs::remove_dir_all(&bm25_dir)?;
    }
    std::fs::create_dir_all(&bm25_dir)?;
    let (schema, fields) = bm25_schema();
    let index = Tantivy::create_in_dir(&bm25_dir, schema)?;
    let mut writer = index.writer(256 * 1024 * 1024)?;
    for (i, c) in chunks.iter().enumerate() {
        writer.add_document(doc!(
            fields.id => i as u64,
            fields.path => code_terms(&c.path),
            fields.symbol => code_terms(&c.symbol),
            fields.body => code_terms(&c.text),
        ))?;
    }
    writer.commit()?;
    eprintln!("bm25: {} chunks in {:.1?}", chunks.len(), t.elapsed());
    Ok(())
}

pub fn embed_all(dir: &Path, cache: &Path, model: EmbedModel, chunks: &[Chunk]) -> Result<()> {
    let t = Instant::now();
    let mut embedder = model.load(cache)?;
    let texts: Vec<String> = chunks.iter().map(Chunk::embed_text).collect();
    let mut f = std::io::BufWriter::new(std::fs::File::create(vectors_path(dir, model))?);
    let batch = 256;
    for (n, part) in texts.chunks(batch).enumerate() {
        let vecs = embedder.embed(part, Some(32))?;
        for v in vecs {
            for x in normalised(v) {
                f.write_all(&x.to_le_bytes())?;
            }
        }
        let done = ((n + 1) * batch).min(texts.len());
        eprint!("\rembedding ({}): {done}/{}   ", model.slug(), texts.len());
    }
    f.flush()?;
    eprintln!("\nembedding: done in {:.1?}", t.elapsed());
    Ok(())
}

pub fn vectors_path(dir: &Path, model: EmbedModel) -> PathBuf {
    dir.join(format!("vectors-{}.bin", model.slug()))
}

pub fn normalised(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
    v
}

pub fn load_chunks(dir: &Path) -> Result<Vec<Chunk>> {
    let f = std::fs::File::open(dir.join("chunks.jsonl"))
        .with_context(|| format!("no index at {} (run `codecite index` first)", dir.display()))?;
    std::io::BufReader::new(f)
        .lines()
        .map(|l| Ok(serde_json::from_str(&l?)?))
        .collect()
}

pub fn load_meta(dir: &Path) -> Result<Meta> {
    Ok(serde_json::from_str(&std::fs::read_to_string(
        dir.join("meta.json"),
    )?)?)
}

/// Loads vectors as one flat buffer; returns (data, dims).
pub fn load_vectors(dir: &Path, model: EmbedModel, rows: usize) -> Result<(Vec<f32>, usize)> {
    let path = vectors_path(dir, model);
    let bytes = std::fs::read(&path).with_context(|| {
        format!(
            "no vectors at {} (run `codecite embed --model {}`)",
            path.display(),
            model.slug()
        )
    })?;
    let floats: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    if rows == 0 || !floats.len().is_multiple_of(rows) {
        bail!(
            "{} does not match the chunk count; re-run embed",
            path.display()
        );
    }
    let dims = floats.len() / rows;
    Ok((floats, dims))
}

#[allow(dead_code)]
pub fn doc_id(doc: &TantivyDocument, f: Field) -> Option<u64> {
    use tantivy::schema::Value;
    doc.get_first(f).and_then(|v| v.as_u64())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifiers_split() {
        assert_eq!(
            split_identifier("createRenderPipeline"),
            ["create", "render", "pipeline"]
        );
        assert_eq!(split_identifier("HTTPServer"), ["http", "server"]);
        assert_eq!(
            split_identifier("bind_group_layout"),
            ["bind", "group", "layout"]
        );
        assert_eq!(split_identifier("Vec3"), ["vec3"]);
        assert!(code_terms("fn create_buffer(").contains("createbuffer create buffer"));
    }
}
