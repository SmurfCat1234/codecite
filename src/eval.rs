//! Evaluation: building the question set, retrieval metrics per mode, and
//! answer grading (citation checks plus an LLM judge).
//!
//! Questions come from two places:
//! - `issue`: real bug reports that were fixed by a PR merged *after* the
//!   indexed snapshot. The question is the issue text as the reporter wrote
//!   it; the gold answer is the set of non-test source files the fix changed.
//!   Because the fix is newer than the index, the PR itself cannot leak in.
//! - `lookup`: hand-written "where is X done?" questions with gold files
//!   checked by reading the code.

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::llm::Backend;
use crate::prs::{self, PullRequest};
use crate::search::{self, Mode, Searcher};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Question {
    pub id: String,
    /// "issue" or "lookup".
    pub kind: String,
    pub question: String,
    pub gold_files: Vec<String>,
    /// What a correct answer says (the fixing PR, or a hand-written note).
    pub reference: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pr: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub issue: Option<u64>,
}

pub fn load(path: &Path) -> Result<Vec<Question>> {
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    std::io::BufReader::new(f)
        .lines()
        .filter(|l| l.as_ref().map(|l| !l.trim().is_empty()).unwrap_or(true))
        .map(|l| Ok(serde_json::from_str(&l?)?))
        .collect()
}

fn is_gold_candidate(path: &str) -> bool {
    path.ends_with(".rs")
        && !path.starts_with("tests/")
        && !path.contains("/tests/")
        && !path.starts_with("benches/")
        && !path.starts_with("examples/")
        && !path.starts_with("xtask/")
        && !path.starts_with("naga-test/")
        && !path.starts_with("cts_runner/")
        && !path.starts_with("player/")
}

/// Turns PRs merged after `after` (RFC 3339) that close an issue into
/// candidate questions. Keeps focused fixes (1-4 source files that exist in
/// the snapshot) so the gold set is meaningful.
pub fn candidates(prs: &[PullRequest], src_root: &Path, after: &str) -> Vec<Question> {
    let mut out = Vec::new();
    for pr in prs {
        if pr.merged_at.as_str() <= after {
            continue;
        }
        // Any linked issue works: the fix (and so the answer) postdates the index.
        let Some(issue) = pr.issues.first() else {
            continue;
        };
        let gold: Vec<String> = pr
            .files
            .iter()
            .filter(|f| is_gold_candidate(f) && src_root.join(f).is_file())
            .cloned()
            .collect();
        if gold.is_empty() || gold.len() > 4 {
            continue;
        }
        let body = prs::clean_markdown(&issue.body);
        let question = format!(
            "{}\n\n{}",
            issue.title.trim(),
            prs::truncate(&body, 1200).trim()
        );
        let pr_body = prs::clean_markdown(&pr.body);
        out.push(Question {
            id: format!("issue-{}", issue.number),
            kind: "issue".into(),
            question,
            gold_files: gold,
            reference: format!(
                "Fixed by PR #{}: {}\n{}",
                pr.number,
                pr.title,
                prs::truncate(&pr_body, 800)
            ),
            pr: Some(pr.number),
            issue: Some(issue.number),
        });
    }
    out
}

pub fn save(path: &Path, qs: &[Question]) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    for q in qs {
        serde_json::to_writer(&mut f, q)?;
        writeln!(f)?;
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize)]
pub struct RetrievalRow {
    pub id: String,
    pub kind: String,
    pub mode: String,
    /// 1-based rank of the first gold file among retrieved files, if any.
    pub first_gold_rank: Option<usize>,
    pub recall_at_10: f32,
    pub top_files: Vec<String>,
    pub gold_files: Vec<String>,
}

#[derive(Debug, Default, Clone, Copy)]
struct Agg {
    n: usize,
    hit1: usize,
    hit5: usize,
    hit10: usize,
    recall10: f32,
    mrr: f32,
}

impl Agg {
    fn add(&mut self, r: &RetrievalRow) {
        self.n += 1;
        if let Some(rank) = r.first_gold_rank {
            self.hit1 += (rank <= 1) as usize;
            self.hit5 += (rank <= 5) as usize;
            self.hit10 += (rank <= 10) as usize;
            if rank <= 20 {
                self.mrr += 1.0 / rank as f32;
            }
        }
        self.recall10 += r.recall_at_10;
    }
    fn pct(&self, x: usize) -> String {
        format!("{:.0}%", 100.0 * x as f32 / self.n.max(1) as f32)
    }
    fn row(&self, label: &str) -> String {
        let n = self.n.max(1) as f32;
        format!(
            "| {label} | {} | {} | {} | {:.0}% | {:.2} |",
            self.pct(self.hit1),
            self.pct(self.hit5),
            self.pct(self.hit10),
            100.0 * self.recall10 / n,
            self.mrr / n
        )
    }
}

pub fn retrieval(
    s: &mut Searcher,
    qs: &[Question],
    modes: &[Mode],
    pr_files: bool,
    out_dir: &Path,
) -> Result<String> {
    std::fs::create_dir_all(out_dir)?;
    let mut rows = Vec::new();
    for &mode in modes {
        let t = std::time::Instant::now();
        for (i, q) in qs.iter().enumerate() {
            eprint!("\r{:>14}: {}/{}   ", mode.name(), i + 1, qs.len());
            let hits = s.search(&q.question, mode, 60)?;
            let files = search::rank_files(&s.chunks, &hits, pr_files);
            let first = files
                .iter()
                .position(|f| q.gold_files.contains(f))
                .map(|p| p + 1);
            let top10: Vec<&String> = files.iter().take(10).collect();
            let found = q.gold_files.iter().filter(|g| top10.contains(g)).count();
            rows.push(RetrievalRow {
                id: q.id.clone(),
                kind: q.kind.clone(),
                mode: mode.name().into(),
                first_gold_rank: first,
                recall_at_10: found as f32 / q.gold_files.len().max(1) as f32,
                top_files: files.into_iter().take(10).collect(),
                gold_files: q.gold_files.clone(),
            });
        }
        eprintln!(" ({:.1?})", t.elapsed());
    }

    let mut f = std::io::BufWriter::new(std::fs::File::create(out_dir.join("retrieval.jsonl"))?);
    for r in &rows {
        serde_json::to_writer(&mut f, r)?;
        writeln!(f)?;
    }

    let header = "| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |\n|---|---|---|---|---|---|";
    let mut md = format!(
        "File-level retrieval over {} questions (Hit@k: a gold file is among the top k distinct files).\n\n",
        qs.len()
    );
    for (title, filter) in [
        ("All questions", None),
        ("Bug reports (issue)", Some("issue")),
        ("Lookups", Some("lookup")),
    ] {
        let mut aggs: Vec<(String, Agg)> = Vec::new();
        for &mode in modes {
            let mut a = Agg::default();
            for r in rows.iter().filter(|r| r.mode == mode.name()) {
                if filter.is_none_or(|k| r.kind == k) {
                    a.add(r);
                }
            }
            aggs.push((mode.name().into(), a));
        }
        if aggs.iter().all(|(_, a)| a.n == 0) {
            continue;
        }
        md.push_str(&format!("**{title}** (n={})\n\n{header}\n", aggs[0].1.n));
        for (name, a) in &aggs {
            md.push_str(&a.row(name));
            md.push('\n');
        }
        md.push('\n');
    }
    std::fs::write(out_dir.join("retrieval.md"), &md)?;
    Ok(md)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Grade {
    pub score: u8,
    #[serde(default)]
    pub abstained: bool,
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct AnswerRow {
    pub id: String,
    pub kind: String,
    pub backend: String,
    pub answer: String,
    /// A gold file was among the excerpts the model saw (retrieval ceiling).
    pub gold_in_context: bool,
    /// The model cited at least one excerpt from a gold file.
    pub cited_gold: bool,
    pub citations: usize,
    pub invalid_citations: usize,
    pub seconds: f32,
    pub grade: Option<Grade>,
}

const JUDGE: &str = "You grade answers produced by a code-search assistant for a large Rust codebase. \
You get the user's question, a reference describing what actually resolved it (for bug reports: the fixing pull request), \
and the assistant's answer. Grade whether the answer would send a developer to the right place for the right reason.\n\
score 2: identifies the right code location(s) AND the mechanism is consistent with the reference.\n\
score 1: right area or file, but the mechanism is vague, partly wrong, or the key location is missing.\n\
score 0: wrong place, wrong explanation, or no useful answer.\n\
Set abstained=true if the answer says it cannot answer from the excerpts.\n\
The reference may describe a fix written later; do not penalise the answer for not proposing that exact patch.\n\
Reply with JSON only: {\"score\": 0|1|2, \"abstained\": true|false, \"reason\": \"one sentence\"}";

fn parse_grade(text: &str) -> Option<Grade> {
    let a = text.find('{')?;
    let b = text.rfind('}')?;
    serde_json::from_str(&text[a..=b]).ok()
}

pub fn answers(
    s: &mut Searcher,
    qs: &[Question],
    mode: Mode,
    backend: &Backend,
    judge: Option<&Backend>,
    out_dir: &Path,
) -> Result<String> {
    std::fs::create_dir_all(out_dir)?;
    let slug: String = backend
        .label()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let mut rows = Vec::new();
    for (i, q) in qs.iter().enumerate() {
        eprint!("\ranswering {}/{}   ", i + 1, qs.len());
        let hits = crate::answer::context_hits(s, &q.question, mode)?;
        let ans = match crate::answer::answer(backend, &s.meta, &s.chunks, &hits, &q.question) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("\n{}: {e:#}", q.id);
                continue;
            }
        };
        let path_of = |loc: &str| loc.split(':').next().unwrap_or("").to_string();
        let gold_in_context = ans
            .sources
            .iter()
            .any(|src| q.gold_files.contains(&path_of(&src.location)));
        let cited_gold = ans
            .sources
            .iter()
            .any(|src| src.cited && q.gold_files.contains(&path_of(&src.location)));
        let grade = match judge {
            Some(j) => {
                let user = format!(
                    "Question:\n{}\n\nReference:\n{}\nGold files: {}\n\nAssistant's answer:\n{}",
                    q.question,
                    q.reference,
                    q.gold_files.join(", "),
                    ans.text
                );
                match j.complete(JUDGE, &user) {
                    Ok(t) => parse_grade(&t),
                    Err(e) => {
                        eprintln!("\njudge failed on {}: {e:#}", q.id);
                        None
                    }
                }
            }
            None => None,
        };
        rows.push(AnswerRow {
            id: q.id.clone(),
            kind: q.kind.clone(),
            backend: ans.backend.clone(),
            answer: ans.text.clone(),
            gold_in_context,
            cited_gold,
            citations: ans.sources.iter().filter(|s| s.cited).count(),
            invalid_citations: ans.invalid_citations.len(),
            seconds: ans.seconds,
            grade,
        });
    }
    eprintln!();

    let mut f = std::io::BufWriter::new(std::fs::File::create(
        out_dir.join(format!("answers-{slug}.jsonl")),
    )?);
    for r in &rows {
        serde_json::to_writer(&mut f, r)?;
        writeln!(f)?;
    }

    let n = rows.len().max(1) as f32;
    let pct = |x: usize| format!("{:.0}%", 100.0 * x as f32 / n);
    let graded: Vec<&Grade> = rows.iter().filter_map(|r| r.grade.as_ref()).collect();
    let mut by_score: HashMap<u8, usize> = HashMap::new();
    for g in &graded {
        *by_score.entry(g.score).or_default() += 1;
    }
    let mut md = format!(
        "Answers from `{}` with `{}` retrieval, {} questions.\n\n| Metric | Value |\n|---|---|\n",
        backend.label(),
        mode.name(),
        rows.len()
    );
    md.push_str(&format!(
        "| Gold file in context (retrieval ceiling) | {} |\n",
        pct(rows.iter().filter(|r| r.gold_in_context).count())
    ));
    md.push_str(&format!(
        "| Cited a gold file | {} |\n",
        pct(rows.iter().filter(|r| r.cited_gold).count())
    ));
    md.push_str(&format!(
        "| Answers with an invalid citation | {} |\n",
        pct(rows.iter().filter(|r| r.invalid_citations > 0).count())
    ));
    md.push_str(&format!(
        "| Mean latency | {:.1}s |\n",
        rows.iter().map(|r| r.seconds).sum::<f32>() / n
    ));
    if !graded.is_empty() {
        let g = graded.len() as f32;
        md.push_str(&format!(
            "| Judge: correct (2) | {:.0}% |\n| Judge: partial (1) | {:.0}% |\n| Judge: wrong (0) | {:.0}% |\n| Abstained | {:.0}% |\n",
            100.0 * *by_score.get(&2).unwrap_or(&0) as f32 / g,
            100.0 * *by_score.get(&1).unwrap_or(&0) as f32 / g,
            100.0 * *by_score.get(&0).unwrap_or(&0) as f32 / g,
            100.0 * graded.iter().filter(|g| g.abstained).count() as f32 / g,
        ));
    }
    std::fs::write(out_dir.join(format!("answers-{slug}.md")), &md)?;
    Ok(md)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gold_filter() {
        assert!(is_gold_candidate("wgpu-core/src/device/resource.rs"));
        assert!(!is_gold_candidate("naga/tests/naga/main.rs"));
        assert!(!is_gold_candidate("tests/tests/wgpu-gpu/x.rs"));
        assert!(!is_gold_candidate("CHANGELOG.md"));
    }

    #[test]
    fn grade_from_chatty_output() {
        let g = parse_grade(
            "Sure!\n```json\n{\"score\": 2, \"abstained\": false, \"reason\": \"ok\"}\n```",
        )
        .unwrap();
        assert_eq!(g.score, 2);
    }
}
