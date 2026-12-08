//! Grounded answering: retrieved excerpts go in numbered, the model must cite
//! them as `[n]`, and every citation is checked against what was provided.

use anyhow::Result;
use serde::Serialize;

use crate::chunk::Chunk;
use crate::index::Meta;
use crate::llm::Backend;
use crate::search::Hit;

/// Excerpts handed to the model, and a character budget for them.
pub const CONTEXT_CHUNKS: usize = 8;
const CONTEXT_CHARS: usize = 24_000;
const PER_CHUNK_CHARS: usize = 4_000;

#[derive(Debug, Clone, Serialize)]
pub struct Source {
    pub n: usize,
    pub chunk: usize,
    pub location: String,
    pub symbol: String,
    pub url: String,
    pub cited: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Answer {
    pub text: String,
    pub sources: Vec<Source>,
    /// `[n]` markers that point at no provided excerpt (hallucinated refs).
    pub invalid_citations: Vec<usize>,
    pub backend: String,
    pub seconds: f32,
}

/// Chunks retrieved for a question, diversified to at most two per file.
pub fn context_hits(
    s: &mut crate::search::Searcher,
    question: &str,
    mode: crate::search::Mode,
) -> Result<Vec<Hit>> {
    let hits = s.search(question, mode, 40)?;
    let mut hits = crate::search::diversify(&s.chunks, &hits, 2);
    hits.truncate(CONTEXT_CHUNKS);
    Ok(hits)
}

pub fn permalink(meta: &Meta, c: &Chunk) -> String {
    if c.source == "pr" {
        let n = c.path.trim_start_matches("PR #");
        format!("https://github.com/{}/pull/{n}", meta.repo)
    } else {
        format!(
            "https://github.com/{}/blob/{}/{}#L{}-L{}",
            meta.repo, meta.commit, c.path, c.start, c.end
        )
    }
}

const SYSTEM: &str = "You are a code-search assistant for the {corpus} repository. \
Answer the question using ONLY the numbered excerpts provided. \
Cite the excerpts that support each statement with their number in square brackets, e.g. [2] or [1][4]. \
Name concrete functions, types and files. \
If the excerpts do not contain the answer, say so plainly and say what you would look at next; \
do not guess and do not cite an excerpt that does not support the claim. \
Keep it short: a direct answer in 2-6 sentences, then at most 4 bullet points of key locations.";

pub fn build_prompt(
    meta: &Meta,
    chunks: &[Chunk],
    hits: &[Hit],
    question: &str,
) -> (String, String, usize) {
    let system = SYSTEM.replace("{corpus}", &meta.corpus);
    let mut user = format!("Question: {question}\n\nExcerpts:\n");
    let mut used = 0;
    let mut count = 0;
    for (i, h) in hits.iter().take(CONTEXT_CHUNKS).enumerate() {
        let c = &chunks[h.id];
        let body = crate::prs::truncate(&c.text, PER_CHUNK_CHARS);
        if used + body.len() > CONTEXT_CHARS && i > 0 {
            break;
        }
        used += body.len();
        count += 1;
        let lang = if c.path.ends_with(".rs") { "rust" } else { "" };
        user.push_str(&format!(
            "\n[{}] {} ({})\n```{lang}\n{body}\n```\n",
            i + 1,
            c.location(),
            c.symbol
        ));
    }
    user.push_str("\nAnswer with citations:");
    (system, user, count)
}

/// All numbers inside `[...]` groups, e.g. "[1][3]" or "[2, 5]".
pub fn citations(text: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'['
            && let Some(len) = text[i + 1..].find(']')
        {
            let inner = &text[i + 1..i + 1 + len];
            let nums: Vec<_> = inner.split([',', ' ']).filter(|s| !s.is_empty()).collect();
            if !nums.is_empty() && nums.iter().all(|s| s.chars().all(|c| c.is_ascii_digit())) {
                out.extend(nums.iter().filter_map(|s| s.parse::<usize>().ok()));
            }
            i += len + 1;
        }
        i += 1;
    }
    out
}

pub fn answer(
    backend: &Backend,
    meta: &Meta,
    chunks: &[Chunk],
    hits: &[Hit],
    question: &str,
) -> Result<Answer> {
    let (system, user, provided) = build_prompt(meta, chunks, hits, question);
    let t = std::time::Instant::now();
    let text = backend.complete(&system, &user)?;
    let seconds = t.elapsed().as_secs_f32();
    let cited = citations(&text);
    let mut invalid: Vec<usize> = cited
        .iter()
        .copied()
        .filter(|n| *n == 0 || *n > provided)
        .collect();
    invalid.sort_unstable();
    invalid.dedup();
    let sources = hits
        .iter()
        .take(provided)
        .enumerate()
        .map(|(i, h)| {
            let c = &chunks[h.id];
            Source {
                n: i + 1,
                chunk: h.id,
                location: c.location(),
                symbol: c.symbol.clone(),
                url: permalink(meta, c),
                cited: cited.contains(&(i + 1)),
            }
        })
        .collect();
    Ok(Answer {
        text,
        sources,
        invalid_citations: invalid,
        backend: backend.label(),
        seconds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_citations() {
        assert_eq!(
            citations("a [1][3] b [2, 5] c [x] d [10]"),
            vec![1, 3, 2, 5, 10]
        );
        assert_eq!(citations("arr[i] and [] and [ ]"), Vec::<usize>::new());
    }
}
