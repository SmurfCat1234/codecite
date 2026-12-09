//! Local web UI. Binds to 127.0.0.1 only; the browser can only pick from the
//! backends given on the command line (a `cli:` backend runs a program, so it
//! must never be settable from a request).

use std::sync::{Arc, Mutex};

use anyhow::Result;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::answer::{self, Answer};
use crate::search::{Hit, Mode, Searcher};

const PAGE: &str = include_str!("../web/index.html");

struct App {
    searcher: Mutex<Searcher>,
    default_mode: Mode,
    backends: Vec<String>,
}

#[derive(Deserialize)]
struct Query {
    q: String,
    #[serde(default)]
    mode: Option<Mode>,
    #[serde(default)]
    k: Option<usize>,
    #[serde(default)]
    backend: Option<String>,
}

#[derive(Serialize)]
struct HitView {
    n: usize,
    path: String,
    start: u32,
    end: u32,
    location: String,
    symbol: String,
    source: String,
    kind: String,
    url: String,
    score: f32,
    text: String,
}

fn views(s: &Searcher, hits: &[Hit]) -> Vec<HitView> {
    hits.iter()
        .enumerate()
        .map(|(i, h)| {
            let c = &s.chunks[h.id];
            HitView {
                n: i + 1,
                path: c.path.clone(),
                start: c.start,
                end: c.end,
                location: c.location(),
                symbol: c.symbol.clone(),
                source: c.source.clone(),
                kind: c.kind.clone(),
                url: answer::permalink(&s.meta, c),
                score: h.score,
                text: crate::prs::truncate(&c.text, 6000).to_string(),
            }
        })
        .collect()
}

struct ApiError(anyhow::Error);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": format!("{:#}", self.0)})),
        )
            .into_response()
    }
}

impl<E: Into<anyhow::Error>> From<E> for ApiError {
    fn from(e: E) -> Self {
        ApiError(e.into())
    }
}

async fn info(State(app): State<Arc<App>>) -> Json<serde_json::Value> {
    let s = app.searcher.lock().unwrap();
    Json(json!({
        "corpus": s.meta.corpus,
        "repo": s.meta.repo,
        "commit": s.meta.commit,
        "chunks": s.chunks.len(),
        "backends": app.backends.iter().map(|spec| json!({
            "spec": spec,
            "label": crate::llm::Backend::parse(spec).map(|b| b.label()).unwrap_or_else(|_| spec.clone()),
        })).collect::<Vec<_>>(),
        "mode": app.default_mode,
    }))
}

async fn search(
    State(app): State<Arc<App>>,
    Json(q): Json<Query>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let out = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
        let mut s = app.searcher.lock().unwrap();
        let t = std::time::Instant::now();
        let mode = q.mode.unwrap_or(app.default_mode);
        let hits = s.search(&q.q, mode, q.k.unwrap_or(20).min(50))?;
        Ok(json!({"hits": views(&s, &hits), "ms": t.elapsed().as_millis()}))
    })
    .await??;
    Ok(Json(out))
}

async fn ask(
    State(app): State<Arc<App>>,
    Json(q): Json<Query>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let spec = match q.backend {
        Some(b) if app.backends.contains(&b) => b,
        Some(b) => {
            return Err(anyhow::anyhow!("backend `{b}` is not enabled on this server").into());
        }
        None => app.backends[0].clone(),
    };
    let backend = crate::llm::Backend::parse(&spec)?;
    let out = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
        // Retrieve under the lock, then release it while the model thinks.
        let (meta, chunks, hits, views_) = {
            let mut s = app.searcher.lock().unwrap();
            let mode = q.mode.unwrap_or(app.default_mode);
            let hits = answer::context_hits(&mut s, &q.q, mode)?;
            let picked: Vec<_> = hits.iter().map(|h| s.chunks[h.id].clone()).collect();
            let local: Vec<Hit> = (0..picked.len())
                .map(|i| Hit {
                    id: i,
                    score: hits[i].score,
                })
                .collect();
            (s.meta.clone(), picked, local, views(&s, &hits))
        };
        let a: Answer = answer::answer(&backend, &meta, &chunks, &hits, &q.q)?;
        Ok(json!({"answer": a, "hits": views_}))
    })
    .await??;
    Ok(Json(out))
}

/// Rejects requests whose `Host` is not this machine. Binding to 127.0.0.1
/// stops other machines; this also stops DNS-rebinding pages in the user's
/// own browser from driving the API (and spending their model quota).
async fn local_host_only(req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let host = req
        .headers()
        .get(axum::http::header::HOST)
        .and_then(|h| h.to_str().ok())
        .unwrap_or("");
    if is_local_host(host) {
        next.run(req).await
    } else {
        (
            StatusCode::FORBIDDEN,
            "codecite only answers requests addressed to localhost",
        )
            .into_response()
    }
}

fn is_local_host(host: &str) -> bool {
    let name = match host.rsplit_once(':') {
        Some((name, port)) if port.chars().all(|c| c.is_ascii_digit()) => name,
        _ => host,
    };
    matches!(name, "127.0.0.1" | "localhost" | "[::1]")
}

pub fn run(searcher: Searcher, default_mode: Mode, backends: Vec<String>, port: u16) -> Result<()> {
    let app = Arc::new(App {
        searcher: Mutex::new(searcher),
        default_mode,
        backends,
    });
    let router = Router::new()
        .route("/", get(|| async { Html(PAGE) }))
        .route("/api/info", get(info))
        .route("/api/search", post(search))
        .route("/api/ask", post(ask))
        .with_state(app)
        .layer(axum::middleware::from_fn(local_host_only));
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
        let listener = tokio::net::TcpListener::bind(addr).await?;
        eprintln!("codecite UI on http://{addr}");
        axum::serve(listener, router).await?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::is_local_host;

    #[test]
    fn host_check() {
        for ok in [
            "127.0.0.1:7878",
            "localhost:7878",
            "localhost",
            "[::1]:7878",
        ] {
            assert!(is_local_host(ok), "{ok}");
        }
        for bad in [
            "evil.example:7878",
            "127.0.0.1.evil.example",
            "",
            "localhost.evil:80",
        ] {
            assert!(!is_local_host(bad), "{bad}");
        }
    }
}
