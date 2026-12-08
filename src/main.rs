//! codecite: ask questions about a large codebase, get answers that cite
//! file:line, and measure how often that actually works.

mod answer;
mod chunk;
mod eval;
mod index;
mod llm;
mod prs;
mod search;
mod server;

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::Result;
use clap::{Parser, Subcommand};

use crate::index::EmbedModel;
use crate::search::{Mode, Options, Reranker, Searcher};

#[derive(Parser)]
#[command(
    version,
    about = "Code search and question answering with file:line citations"
)]
struct Cli {
    /// Index directory.
    #[arg(long, global = true, default_value = "data/index")]
    index: PathBuf,
    /// Where embedding and reranker models are downloaded.
    #[arg(long, global = true, default_value = ".cache/models")]
    cache: PathBuf,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args, Clone)]
struct SearchArgs {
    /// Hybrid is the default: it scored best overall in eval/results.
    #[arg(long, value_enum, default_value_t = Mode::Hybrid)]
    mode: Mode,
    #[arg(long, value_enum, default_value_t = EmbedModel::BgeSmall)]
    embed: EmbedModel,
    #[arg(long, value_enum, default_value_t = Reranker::JinaTurbo)]
    reranker: Reranker,
    /// Exclude pull-request descriptions from results.
    #[arg(long)]
    no_prs: bool,
    /// Don't push tests/examples/benches down the ranking.
    #[arg(long)]
    keep_tests: bool,
}

impl SearchArgs {
    fn open(&self, cli: &Cli) -> Result<Searcher> {
        Searcher::open(
            &cli.index,
            &cli.cache,
            Options {
                embed: self.embed,
                reranker: self.reranker,
                include_prs: !self.no_prs,
                demote_tests: !self.keep_tests,
                ..Options::default()
            },
        )
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Download merged PRs (with linked issues and changed files) via `gh`.
    FetchPrs {
        #[arg(long)]
        repo: String,
        /// First day, YYYY-MM-DD (inclusive).
        #[arg(long)]
        from: String,
        /// First day of the month after the range, YYYY-MM-DD.
        #[arg(long)]
        to: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Chunk a source tree (plus optional PRs) and build the BM25 index.
    Index {
        /// Checked-out source tree.
        #[arg(long)]
        src: PathBuf,
        /// GitHub `owner/name`, for permalinks.
        #[arg(long)]
        repo: String,
        /// PRs to index alongside the code (from `fetch-prs`).
        #[arg(long)]
        prs: Option<PathBuf>,
        /// Only index PRs merged on or before this RFC 3339 time.
        #[arg(long)]
        prs_before: Option<String>,
    },
    /// Compute dense vectors for an existing index.
    Embed {
        #[arg(long, value_enum, default_value_t = EmbedModel::BgeSmall)]
        model: EmbedModel,
    },
    /// Retrieve the most relevant chunks.
    Search {
        query: String,
        #[command(flatten)]
        args: SearchArgs,
        #[arg(short, default_value_t = 10)]
        k: usize,
    },
    /// Answer a question with citations.
    Ask {
        question: String,
        #[command(flatten)]
        args: SearchArgs,
        /// ollama:<model>, openai:<model>, gemini:<model>, anthropic:<model>, cli:<command>
        #[arg(long, short, default_value = "ollama:qwen2.5-coder:14b")]
        backend: String,
    },
    /// Build candidate eval questions from PRs merged after the snapshot.
    EvalCandidates {
        #[arg(long)]
        prs: PathBuf,
        #[arg(long)]
        src: PathBuf,
        /// Snapshot time (RFC 3339): only fixes merged after it are used.
        #[arg(long)]
        after: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Retrieval metrics for every mode.
    EvalRetrieval {
        #[arg(long, default_value = "eval/questions.jsonl")]
        questions: PathBuf,
        #[arg(long, default_value = "eval/results")]
        out: PathBuf,
        #[arg(long, value_enum, default_value_t = EmbedModel::BgeSmall)]
        embed: EmbedModel,
        #[arg(long, value_enum, default_value_t = Reranker::JinaTurbo)]
        reranker: Reranker,
        #[arg(long)]
        no_prs: bool,
        #[arg(long)]
        demote_tests: bool,
        /// Credit the files a retrieved PR changed (see `search::rank_files`).
        #[arg(long)]
        pr_files: bool,
        /// Modes to evaluate (default: all).
        #[arg(long, value_enum, value_delimiter = ',')]
        modes: Vec<Mode>,
    },
    /// Answer every eval question and grade the answers.
    EvalAnswers {
        #[arg(long, default_value = "eval/questions.jsonl")]
        questions: PathBuf,
        #[arg(long, default_value = "eval/results")]
        out: PathBuf,
        #[command(flatten)]
        args: SearchArgs,
        #[arg(long, short)]
        backend: String,
        /// Backend that grades the answers (omit to skip grading).
        #[arg(long)]
        judge: Option<String>,
        /// Only the first N questions.
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Web UI.
    Serve {
        #[arg(long, default_value_t = 7878)]
        port: u16,
        #[command(flatten)]
        args: SearchArgs,
        /// Backends offered in the UI (repeatable); the first is the default.
        #[arg(long, short)]
        backend: Vec<String>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match &cli.cmd {
        Cmd::FetchPrs {
            repo,
            from,
            to,
            out,
        } => {
            let prs = prs::fetch(repo, from, to)?;
            prs::save(out, &prs)?;
            eprintln!("saved {} PRs to {}", prs.len(), out.display());
        }
        Cmd::Index {
            src,
            repo,
            prs: pr_file,
            prs_before,
        } => {
            let commit = git_head(src).unwrap_or_else(|_| "HEAD".into());
            let mut chunks = chunk::chunk_tree(src)?;
            let code = chunks.len();
            if let Some(p) = pr_file {
                let mut n = 0;
                for pr in prs::load(p)? {
                    if prs_before
                        .as_ref()
                        .is_some_and(|t| pr.merged_at.as_str() > t.as_str())
                    {
                        continue;
                    }
                    chunks.push(prs::to_chunk(&pr));
                    n += 1;
                }
                eprintln!("prs: {n}");
            }
            eprintln!("code/doc chunks: {code}");
            let corpus = src
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let meta = index::Meta {
                corpus,
                commit,
                repo: repo.clone(),
                chunks: chunks.len(),
            };
            index::build(&cli.index, &meta, &chunks)?;
        }
        Cmd::Embed { model } => {
            let chunks = index::load_chunks(&cli.index)?;
            index::embed_all(&cli.index, &cli.cache, *model, &chunks)?;
        }
        Cmd::Search { query, args, k } => {
            let mut s = args.open(&cli)?;
            let t = std::time::Instant::now();
            let hits = s.search(query, args.mode, *k)?;
            eprintln!("{} results in {:.0?}\n", hits.len(), t.elapsed());
            for (i, h) in hits.iter().enumerate() {
                let c = &s.chunks[h.id];
                println!(
                    "{:>2}. {:<60} {:>7.3}  {}",
                    i + 1,
                    c.location(),
                    h.score,
                    c.symbol
                );
            }
        }
        Cmd::Ask {
            question,
            args,
            backend,
        } => {
            let backend = llm::Backend::parse(backend)?;
            let mut s = args.open(&cli)?;
            let hits = answer::context_hits(&mut s, question, args.mode)?;
            let a = answer::answer(&backend, &s.meta, &s.chunks, &hits, question)?;
            println!("{}\n", a.text);
            for src in &a.sources {
                let mark = if src.cited { "*" } else { " " };
                println!("{mark}[{}] {}  {}", src.n, src.location, src.symbol);
            }
            if !a.invalid_citations.is_empty() {
                println!(
                    "\nwarning: cited excerpts that were never provided: {:?}",
                    a.invalid_citations
                );
            }
            eprintln!("\n{} in {:.1}s", a.backend, a.seconds);
        }
        Cmd::EvalCandidates {
            prs: p,
            src,
            after,
            out,
        } => {
            let qs = eval::candidates(&prs::load(p)?, src, after);
            eval::save(out, &qs)?;
            eprintln!("{} candidate questions -> {}", qs.len(), out.display());
        }
        Cmd::EvalRetrieval {
            questions,
            out,
            embed,
            reranker,
            no_prs,
            modes,
            pr_files,
            demote_tests,
        } => {
            let qs = eval::load(questions)?;
            let mut s = Searcher::open(
                &cli.index,
                &cli.cache,
                Options {
                    embed: *embed,
                    reranker: *reranker,
                    include_prs: !no_prs,
                    demote_tests: *demote_tests,
                    ..Options::default()
                },
            )?;
            let modes = if modes.is_empty() {
                Mode::all().to_vec()
            } else {
                modes.clone()
            };
            let md = eval::retrieval(&mut s, &qs, &modes, *pr_files, out)?;
            println!("{md}");
        }
        Cmd::EvalAnswers {
            questions,
            out,
            args,
            backend,
            judge,
            limit,
        } => {
            let mut qs = eval::load(questions)?;
            if let Some(n) = limit {
                qs.truncate(*n);
            }
            let backend = llm::Backend::parse(backend)?;
            let judge = judge.as_deref().map(llm::Backend::parse).transpose()?;
            let mut s = args.open(&cli)?;
            let md = eval::answers(&mut s, &qs, args.mode, &backend, judge.as_ref(), out)?;
            println!("{md}");
        }
        Cmd::Serve {
            port,
            args,
            backend,
        } => {
            let s = args.open(&cli)?;
            let backends = if backend.is_empty() {
                vec!["ollama:qwen2.5-coder:14b".to_string()]
            } else {
                backend.clone()
            };
            server::run(s, args.mode, backends, *port)?;
        }
    }
    Ok(())
}

fn git_head(dir: &Path) -> Result<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["rev-parse", "HEAD"])
        .output()?;
    let s = String::from_utf8(out.stdout)?.trim().to_string();
    if s.is_empty() {
        anyhow::bail!("not a git checkout");
    }
    Ok(s)
}
