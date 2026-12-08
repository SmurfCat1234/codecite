//! Splits a source tree into retrievable chunks.
//!
//! Rust files are parsed with tree-sitter and split along item boundaries
//! (functions, methods, structs, enums, traits, macros), so every chunk is a
//! unit a human would cite. Leading doc comments and attributes stay attached
//! to their item. Markdown is split by heading. Oversized items are split
//! into overlapping line windows so nothing is silently truncated.

use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tree_sitter::{Node, Parser};
use walkdir::WalkDir;

/// Items longer than this are split into windows.
const MAX_LINES: usize = 120;
const WINDOW: usize = 80;
const OVERLAP: usize = 15;
/// Impl and trait blocks longer than this are split into one chunk per item.
const SPLIT_IMPL_LINES: usize = 40;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    /// "code", "doc" or "pr".
    pub source: String,
    /// Repository-relative path with forward slashes, or "PR #123".
    pub path: String,
    /// 1-based inclusive line range (0 for PRs).
    pub start: u32,
    pub end: u32,
    /// tree-sitter node kind, "section" for markdown, "pr" for PRs.
    pub kind: String,
    /// Qualified symbol, e.g. `impl Device::create_buffer`.
    pub symbol: String,
    pub text: String,
}

impl Chunk {
    pub fn location(&self) -> String {
        if self.source == "pr" {
            self.path.clone()
        } else {
            format!("{}:{}-{}", self.path, self.start, self.end)
        }
    }

    /// The text given to the embedding model: location and symbol first so
    /// the vector carries the "where" as well as the "what".
    pub fn embed_text(&self) -> String {
        format!("{} {}\n{}", self.path, self.symbol, self.text)
    }
}

/// Paths that are generated snapshots or fixtures, not code a person reads.
fn skipped(rel: &str) -> bool {
    const SKIP: &[&str] = &[
        "target/",
        ".git/",
        "naga/tests/in/",
        "naga/tests/out/",
        "cts_runner/",
        "CHANGELOG.md",
    ];
    SKIP.iter()
        .any(|s| rel.starts_with(s) || rel.contains(&format!("/{s}")))
}

pub fn chunk_tree(root: &Path) -> Result<Vec<Chunk>> {
    let mut parser = Parser::new();
    parser
        .set_language(&tree_sitter_rust::LANGUAGE.into())
        .context("loading tree-sitter-rust")?;

    let mut out = Vec::new();
    let mut files: Vec<_> = WalkDir::new(root)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .collect();
    files.sort();

    for path in files {
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        if skipped(&rel) {
            continue;
        }
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if ext != "rs" && ext != "md" {
            continue;
        }
        let Ok(src) = std::fs::read_to_string(&path) else {
            continue;
        };
        match ext {
            "rs" => chunk_rust(&mut parser, &rel, &src, &mut out),
            _ => chunk_markdown(&rel, &src, &mut out),
        }
    }
    Ok(out)
}

fn chunk_rust(parser: &mut Parser, rel: &str, src: &str, out: &mut Vec<Chunk>) {
    let Some(tree) = parser.parse(src, None) else {
        return;
    };
    let lines: Vec<&str> = src.lines().collect();
    let module = module_name(rel);
    let mut ctx = RustCtx {
        rel,
        src,
        lines: &lines,
        out,
    };
    ctx.walk(tree.root_node(), &module);
}

/// `wgpu-core/src/device/resource.rs` -> `wgpu_core::device::resource`.
fn module_name(rel: &str) -> String {
    let mut parts: Vec<String> = rel
        .trim_end_matches(".rs")
        .split('/')
        .filter(|p| *p != "src")
        .map(|p| p.replace('-', "_"))
        .collect();
    if matches!(
        parts.last().map(String::as_str),
        Some("mod" | "lib" | "main")
    ) {
        parts.pop();
    }
    parts.join("::")
}

struct RustCtx<'a> {
    rel: &'a str,
    src: &'a str,
    lines: &'a [&'a str],
    out: &'a mut Vec<Chunk>,
}

impl RustCtx<'_> {
    fn text(&self, n: Node) -> &str {
        n.utf8_text(self.src.as_bytes()).unwrap_or("")
    }

    fn name(&self, n: Node) -> String {
        n.child_by_field_name("name")
            .map(|c| self.text(c).to_string())
            .unwrap_or_default()
    }

    /// Walks the children of a module, impl or trait body.
    fn walk(&mut self, parent: Node, scope: &str) {
        let mut cursor = parent.walk();
        let children: Vec<Node> = parent.named_children(&mut cursor).collect();
        // Start row of the run of comments/attributes directly above an item.
        let mut lead: Option<usize> = None;
        for child in children {
            let kind = child.kind();
            let start = child.start_position().row;
            match kind {
                "line_comment" | "block_comment" | "attribute_item" | "inner_attribute_item" => {
                    lead.get_or_insert(start);
                    continue;
                }
                _ => {}
            }
            let first = lead.take().unwrap_or(start);
            match kind {
                "function_item" | "function_signature_item" => {
                    let sym = join(scope, &self.name(child));
                    self.emit(child, first, kind, &sym);
                }
                "impl_item" | "trait_item" => {
                    let header = self.impl_header(child);
                    let sym = join(scope, &header);
                    let rows = child.end_position().row - first + 1;
                    match child.child_by_field_name("body") {
                        Some(body) if rows > SPLIT_IMPL_LINES => {
                            // One chunk per method / associated item; each
                            // carries the impl header in its symbol.
                            self.walk(body, &sym);
                        }
                        _ => self.emit(child, first, kind, &sym),
                    }
                }
                "mod_item" => {
                    let sym = join(scope, &self.name(child));
                    if let Some(body) = child.child_by_field_name("body") {
                        self.walk(body, &sym)
                    }
                }
                "struct_item" | "enum_item" | "union_item" | "type_item" | "const_item"
                | "static_item" | "macro_definition" | "associated_type" => {
                    let sym = join(scope, &self.name(child));
                    self.emit(child, first, kind, &sym);
                }
                "macro_invocation" | "expression_statement" => {
                    // Top-level macro calls (e.g. big generated tables).
                    let rows = child.end_position().row - first + 1;
                    if rows >= 5 {
                        let mac = child
                            .child_by_field_name("macro")
                            .map(|m| format!("{}!", self.text(m)))
                            .unwrap_or_else(|| "macro".into());
                        self.emit(child, first, "macro_invocation", &join(scope, &mac));
                    }
                }
                _ => {}
            }
        }
    }

    /// `impl<T> Foo for Bar<T>` without the body.
    fn impl_header(&self, n: Node) -> String {
        let full = self.text(n);
        let head = full.split('{').next().unwrap_or(full);
        let head = head.split_whitespace().collect::<Vec<_>>().join(" ");
        if n.kind() == "trait_item" {
            head.trim_start_matches("pub ").to_string()
        } else {
            head
        }
    }

    fn emit(&mut self, n: Node, first_row: usize, kind: &str, symbol: &str) {
        self.emit_rows(first_row, n.end_position().row, kind, symbol);
    }

    fn emit_rows(&mut self, first_row: usize, last_row: usize, kind: &str, symbol: &str) {
        push_windows(
            self.out, "code", self.rel, self.lines, first_row, last_row, kind, symbol,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn push_windows(
    out: &mut Vec<Chunk>,
    source: &str,
    rel: &str,
    lines: &[&str],
    first_row: usize,
    last_row: usize,
    kind: &str,
    symbol: &str,
) {
    let last_row = last_row.min(lines.len().saturating_sub(1));
    if last_row < first_row {
        return;
    }
    let mut push = |a: usize, b: usize| {
        let text = lines[a..=b].join("\n");
        if text.trim().is_empty() {
            return;
        }
        out.push(Chunk {
            source: source.into(),
            path: rel.into(),
            start: a as u32 + 1,
            end: b as u32 + 1,
            kind: kind.into(),
            symbol: symbol.into(),
            text,
        });
    };
    if last_row - first_row < MAX_LINES {
        push(first_row, last_row);
        return;
    }
    let mut a = first_row;
    loop {
        let b = (a + WINDOW - 1).min(last_row);
        push(a, b);
        if b == last_row {
            break;
        }
        a = b + 1 - OVERLAP;
    }
}

fn join(scope: &str, name: &str) -> String {
    if scope.is_empty() {
        name.to_string()
    } else if name.is_empty() {
        scope.to_string()
    } else {
        format!("{scope}::{name}")
    }
}

fn chunk_markdown(rel: &str, src: &str, out: &mut Vec<Chunk>) {
    let lines: Vec<&str> = src.lines().collect();
    let mut start = 0;
    let mut title = rel.to_string();
    let mut in_fence = false;
    for (i, line) in lines.iter().enumerate() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
        }
        if !in_fence && line.starts_with('#') && i > start {
            push_windows(out, "doc", rel, &lines, start, i - 1, "section", &title);
            start = i;
        }
        if !in_fence && line.starts_with('#') {
            title = line.trim_start_matches('#').trim().to_string();
        }
    }
    if !lines.is_empty() {
        push_windows(
            out,
            "doc",
            rel,
            &lines,
            start,
            lines.len() - 1,
            "section",
            &title,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn module_names() {
        assert_eq!(
            module_name("wgpu-core/src/device/mod.rs"),
            "wgpu_core::device"
        );
        assert_eq!(module_name("wgpu/src/lib.rs"), "wgpu");
    }

    #[test]
    fn methods_keep_doc_comments_and_scope() {
        let mut body = String::new();
        for i in 0..130 {
            body.push_str(&format!("        let x{i} = {i};\n"));
        }
        let src = format!(
            "struct Foo;\n\nimpl Foo {{\n    /// Doc line.\n    #[inline]\n    fn small(&self) {{}}\n\n    fn big(&self) {{\n{body}    }}\n}}\n"
        );
        let mut parser = Parser::new();
        parser
            .set_language(&tree_sitter_rust::LANGUAGE.into())
            .unwrap();
        let mut out = Vec::new();
        chunk_rust(&mut parser, "a/src/lib.rs", &src, &mut out);
        let small = out.iter().find(|c| c.symbol.ends_with("small")).unwrap();
        assert_eq!(small.symbol, "a::impl Foo::small");
        assert_eq!(small.start, 4, "doc comment is attached");
        assert!(small.text.contains("/// Doc line."));
        let big: Vec<_> = out.iter().filter(|c| c.symbol.ends_with("big")).collect();
        assert!(big.len() >= 2, "oversized fn is windowed");
        assert_eq!(big[0].start, 8);
    }
}
