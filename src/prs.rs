//! Fetches merged pull requests (with their linked issues and changed files)
//! through the GitHub CLI, so no token handling lives in this program.

use std::io::{BufRead, Write};
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Issue {
    pub number: u64,
    pub title: String,
    pub body: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PullRequest {
    pub number: u64,
    pub title: String,
    pub body: String,
    pub merged_at: String,
    pub url: String,
    pub files: Vec<String>,
    pub issues: Vec<Issue>,
}

const QUERY: &str = r#"
query($q: String!, $cursor: String) {
  search(query: $q, type: ISSUE, first: 50, after: $cursor) {
    pageInfo { hasNextPage endCursor }
    nodes {
      ... on PullRequest {
        number title body mergedAt url
        files(first: 100) { nodes { path } }
        closingIssuesReferences(first: 3) {
          nodes { number title body createdAt }
        }
      }
    }
  }
}"#;

/// Fetches PRs merged in `[from, to)` (YYYY-MM-DD). GitHub search caps
/// results at 1000, so the range is walked one month at a time.
pub fn fetch(repo: &str, from: &str, to: &str) -> Result<Vec<PullRequest>> {
    let mut out = Vec::new();
    for (a, b) in month_ranges(from, to)? {
        let q = format!("repo:{repo} is:pr is:merged merged:{a}..{b}");
        let mut cursor: Option<String> = None;
        loop {
            let mut cmd = Command::new("gh");
            cmd.args(["api", "graphql", "-f"])
                .arg(format!("query={QUERY}"))
                .args(["-f", &format!("q={q}")]);
            if let Some(c) = &cursor {
                cmd.args(["-f", &format!("cursor={c}")]);
            }
            let output = cmd
                .output()
                .context("running `gh` (is GitHub CLI installed?)")?;
            if !output.status.success() {
                bail!("gh failed: {}", String::from_utf8_lossy(&output.stderr));
            }
            let v: Value = serde_json::from_slice(&output.stdout)?;
            let search = &v["data"]["search"];
            for n in search["nodes"].as_array().into_iter().flatten() {
                if let Some(pr) = parse_pr(n) {
                    out.push(pr);
                }
            }
            if search["pageInfo"]["hasNextPage"].as_bool() == Some(true) {
                cursor = search["pageInfo"]["endCursor"].as_str().map(String::from);
            } else {
                break;
            }
        }
        eprintln!("  {a}..{b}: {} PRs so far", out.len());
    }
    out.sort_by_key(|p| p.number);
    out.dedup_by_key(|p| p.number);
    Ok(out)
}

fn s(v: &Value) -> String {
    v.as_str().unwrap_or_default().to_string()
}

fn parse_pr(n: &Value) -> Option<PullRequest> {
    Some(PullRequest {
        number: n["number"].as_u64()?,
        title: s(&n["title"]),
        body: s(&n["body"]),
        merged_at: s(&n["mergedAt"]),
        url: s(&n["url"]),
        files: n["files"]["nodes"]
            .as_array()?
            .iter()
            .map(|f| s(&f["path"]))
            .collect(),
        issues: n["closingIssuesReferences"]["nodes"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|i| Issue {
                number: i["number"].as_u64().unwrap_or(0),
                title: s(&i["title"]),
                body: s(&i["body"]),
                created_at: s(&i["createdAt"]),
            })
            .collect(),
    })
}

/// Splits `[from, to)` into consecutive month-long inclusive ranges.
fn month_ranges(from: &str, to: &str) -> Result<Vec<(String, String)>> {
    let parse = |d: &str| -> Result<(i32, u32)> {
        let mut it = d.split('-');
        let y = it.next().context("year")?.parse()?;
        let m = it.next().context("month")?.parse()?;
        Ok((y, m))
    };
    let (mut y, mut m) = parse(from)?;
    let (ty, tm) = parse(to)?;
    let mut out = Vec::new();
    while (y, m) < (ty, tm) {
        let (ny, nm) = if m == 12 { (y + 1, 1) } else { (y, m + 1) };
        let last = days_in_month(y, m);
        out.push((
            format!("{y:04}-{m:02}-01"),
            format!("{y:04}-{m:02}-{last:02}"),
        ));
        (y, m) = (ny, nm);
    }
    Ok(out)
}

fn days_in_month(y: i32, m: u32) -> u32 {
    match m {
        4 | 6 | 9 | 11 => 30,
        2 if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 => 29,
        2 => 28,
        _ => 31,
    }
}

pub fn save(path: &Path, prs: &[PullRequest]) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    for pr in prs {
        serde_json::to_writer(&mut f, pr)?;
        writeln!(f)?;
    }
    Ok(())
}

pub fn load(path: &Path) -> Result<Vec<PullRequest>> {
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    std::io::BufReader::new(f)
        .lines()
        .map(|l| Ok(serde_json::from_str(&l?)?))
        .collect()
}

/// Strips HTML comments (issue/PR templates) and collapses blank runs.
pub fn clean_markdown(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find("<!--") {
        out.push_str(&rest[..i]);
        match rest[i..].find("-->") {
            Some(j) => rest = &rest[i + j + 3..],
            None => {
                rest = "";
                break;
            }
        }
    }
    out.push_str(rest);
    let mut lines: Vec<&str> = Vec::new();
    for line in out.lines().map(str::trim_end) {
        if line.is_empty() && lines.last().is_some_and(|l| l.is_empty()) {
            continue;
        }
        lines.push(line);
    }
    lines.join("\n").trim().to_string()
}

/// Truncates on a char boundary.
pub fn truncate(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// A PR as an indexable chunk: its description and the files it touched.
pub fn to_chunk(pr: &PullRequest) -> crate::chunk::Chunk {
    let body = clean_markdown(&pr.body);
    let mut text = format!(
        "PR #{}: {}\n\n{}",
        pr.number,
        pr.title,
        truncate(&body, 2500)
    );
    if !pr.files.is_empty() {
        text.push_str("\n\nFiles changed:\n");
        for f in pr.files.iter().take(30) {
            text.push_str("- ");
            text.push_str(f);
            text.push('\n');
        }
    }
    crate::chunk::Chunk {
        source: "pr".into(),
        path: format!("PR #{}", pr.number),
        start: 0,
        end: 0,
        kind: "pr".into(),
        symbol: pr.title.clone(),
        text,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn months() {
        let r = month_ranges("2024-11-01", "2025-02-01").unwrap();
        assert_eq!(
            r,
            vec![
                ("2024-11-01".into(), "2024-11-30".into()),
                ("2024-12-01".into(), "2024-12-31".into()),
                ("2025-01-01".into(), "2025-01-31".into()),
            ]
        );
    }

    #[test]
    fn strips_templates() {
        assert_eq!(clean_markdown("a<!-- x\ny -->b\n\n\n\nc"), "ab\n\nc");
    }
}
