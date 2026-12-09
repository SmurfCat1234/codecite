//! Chat-completion backends behind one `complete(system, user)` call.
//!
//! A backend is chosen with a spec string:
//! - `ollama:<model>`           local Ollama (`OLLAMA_HOST`, default localhost:11434)
//! - `openai:<model>`           any OpenAI-compatible server (`OPENAI_BASE_URL`, `OPENAI_API_KEY`)
//! - `gemini:<model>`           Google Gemini (`GEMINI_API_KEY`)
//! - `anthropic:<model>`        Anthropic Messages API (`ANTHROPIC_API_KEY`)
//! - `cli:<command line>`       any CLI that reads a prompt on stdin and prints
//!   the answer, e.g. `cli:claude -p`, `cli:codex exec -`, `cli:gemini -p`.
//!   Uses whatever login that CLI has.

use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

#[derive(Clone)]
pub enum Backend {
    OpenAiCompatible {
        label: String,
        base: String,
        key: Option<String>,
        model: String,
    },
    Anthropic {
        key: String,
        model: String,
    },
    Cli {
        command: String,
    },
}

/// Written by hand so an API key can never reach a log through `{:?}`.
impl std::fmt::Debug for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let redacted = |k: &Option<String>| k.as_ref().map(|_| "***");
        match self {
            Backend::OpenAiCompatible {
                label,
                base,
                key,
                model,
            } => f
                .debug_struct("OpenAiCompatible")
                .field("label", label)
                .field("base", base)
                .field("key", &redacted(key))
                .field("model", model)
                .finish(),
            Backend::Anthropic { model, .. } => f
                .debug_struct("Anthropic")
                .field("key", &"***")
                .field("model", model)
                .finish(),
            Backend::Cli { command } => f.debug_struct("Cli").field("command", command).finish(),
        }
    }
}

impl Backend {
    pub fn parse(spec: &str) -> Result<Self> {
        let (kind, rest) = spec.split_once(':').unwrap_or((spec, ""));
        let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let need = |k: &str| env(k).with_context(|| format!("{kind} backend needs ${k}"));
        let model = |default: &str| {
            if rest.is_empty() {
                default.to_string()
            } else {
                rest.to_string()
            }
        };
        Ok(match kind {
            "ollama" => Backend::OpenAiCompatible {
                label: spec.into(),
                base: format!(
                    "{}/v1",
                    env("OLLAMA_HOST")
                        .map(|h| if h.starts_with("http") { h } else { format!("http://{h}") })
                        .unwrap_or_else(|| "http://localhost:11434".into())
                        .trim_end_matches('/')
                ),
                key: None,
                model: model("qwen2.5-coder:14b"),
            },
            "openai" => Backend::OpenAiCompatible {
                label: spec.into(),
                base: env("OPENAI_BASE_URL").unwrap_or_else(|| "https://api.openai.com/v1".into()),
                key: env("OPENAI_API_KEY"),
                model: model("gpt-5-mini"),
            },
            "gemini" => Backend::OpenAiCompatible {
                label: spec.into(),
                base: "https://generativelanguage.googleapis.com/v1beta/openai".into(),
                key: Some(env("GEMINI_API_KEY").or_else(|| env("GOOGLE_API_KEY")).context(
                    "gemini backend needs $GEMINI_API_KEY (free key at aistudio.google.com)",
                )?),
                model: model("gemini-2.5-flash"),
            },
            "anthropic" => Backend::Anthropic {
                key: need("ANTHROPIC_API_KEY")?,
                model: model("claude-sonnet-5-5"),
            },
            "cli" if !rest.trim().is_empty() => Backend::Cli { command: rest.trim().into() },
            _ => bail!(
                "unknown backend `{spec}`; use ollama:<model>, openai:<model>, gemini:<model>, \
                 anthropic:<model> or cli:<command>"
            ),
        })
    }

    pub fn label(&self) -> String {
        match self {
            Backend::OpenAiCompatible { label, .. } => label.clone(),
            Backend::Anthropic { model, .. } => format!("anthropic:{model}"),
            Backend::Cli { command } => cli_label(command),
        }
    }

    pub fn complete(&self, system: &str, user: &str) -> Result<String> {
        match self {
            Backend::OpenAiCompatible {
                base, key, model, ..
            } => {
                let body = json!({
                    "model": model,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                });
                let mut req = client()?
                    .post(format!("{base}/chat/completions"))
                    .json(&body);
                if let Some(k) = key {
                    req = req.bearer_auth(k);
                }
                let v = send(req)?;
                text_at(&v, &["choices", "0", "message", "content"])
            }
            Backend::Anthropic { key, model } => {
                let body = json!({
                    "model": model,
                    "max_tokens": 2048,
                    "system": system,
                    "messages": [{"role": "user", "content": user}],
                });
                let req = client()?
                    .post("https://api.anthropic.com/v1/messages")
                    .header("x-api-key", key)
                    .header("anthropic-version", "2023-06-01")
                    .json(&body);
                let v = send(req)?;
                let parts: Vec<&str> = v["content"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|b| b["text"].as_str())
                    .collect();
                if parts.is_empty() {
                    bail!("no text in response: {v}");
                }
                Ok(parts.join(""))
            }
            Backend::Cli { command } => run_cli(command, &format!("{system}\n\n{user}")),
        }
    }
}

/// `C:\...\claude.exe -p --model sonnet ...` -> `cli:claude sonnet`.
fn cli_label(command: &str) -> String {
    let mut words = command.split_whitespace();
    let exe = words.next().unwrap_or("");
    let name = exe
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(exe)
        .trim_end_matches(".exe")
        .trim_end_matches(".cmd");
    let words: Vec<&str> = words.collect();
    let model = words
        .windows(2)
        .find(|w| w[0] == "--model" || w[0] == "-m")
        .map(|w| format!(" {}", w[1]))
        .unwrap_or_default();
    format!("cli:{name}{model}")
}

fn client() -> Result<reqwest::blocking::Client> {
    Ok(reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()?)
}

fn send(req: reqwest::blocking::RequestBuilder) -> Result<Value> {
    let resp = req
        .send()
        .context("request failed (is the server running?)")?;
    let status = resp.status();
    let text = resp.text()?;
    if !status.is_success() {
        bail!("HTTP {status}: {}", crate::prs::truncate(&text, 600));
    }
    Ok(serde_json::from_str(&text)?)
}

fn text_at(v: &Value, path: &[&str]) -> Result<String> {
    let mut cur = v;
    for p in path {
        cur = match p.parse::<usize>() {
            Ok(i) => &cur[i],
            Err(_) => &cur[*p],
        };
    }
    cur.as_str().map(String::from).with_context(|| {
        format!(
            "unexpected response: {}",
            crate::prs::truncate(&v.to_string(), 600)
        )
    })
}

fn run_cli(command: &str, prompt: &str) -> Result<String> {
    // Go through the shell so `.cmd` shims (npm-installed CLIs) resolve.
    let mut cmd = if cfg!(windows) {
        let mut c = Command::new("cmd");
        c.args(["/C", command]);
        c
    } else {
        let mut c = Command::new("sh");
        c.args(["-c", command]);
        c
    };
    // Run from an empty directory so agentic CLIs can't read the indexed
    // source themselves: the answer must come from the excerpts.
    let dir = std::env::temp_dir().join("codecite-cli");
    std::fs::create_dir_all(&dir)?;
    let mut child = cmd
        .current_dir(&dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("starting `{command}`"))?;
    child.stdin.take().unwrap().write_all(prompt.as_bytes())?;
    let out = child.wait_with_output()?;
    if !out.status.success() {
        bail!(
            "`{command}` exited with {}: {}",
            out.status,
            crate::prs::truncate(&String::from_utf8_lossy(&out.stderr), 600)
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_specs() {
        assert!(matches!(
            Backend::parse("ollama:qwen3:8b").unwrap(),
            Backend::OpenAiCompatible { ref model, .. } if model == "qwen3:8b"
        ));
        assert!(matches!(
            Backend::parse("cli:claude -p").unwrap(),
            Backend::Cli { .. }
        ));
        assert!(Backend::parse("nope").is_err());
    }

    #[test]
    fn debug_never_shows_keys() {
        let secret = "sk-test-0123456789abcdef";
        let backends = [
            Backend::OpenAiCompatible {
                label: "openai:x".into(),
                base: "https://example.invalid/v1".into(),
                key: Some(secret.into()),
                model: "x".into(),
            },
            Backend::Anthropic {
                key: secret.into(),
                model: "y".into(),
            },
        ];
        for b in backends {
            let shown = format!("{b:?} {b:#?} {}", b.label());
            assert!(!shown.contains(secret), "key leaked: {shown}");
        }
    }
}
