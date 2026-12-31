use std::collections::BTreeMap;

use kverify_core::report::SourceLocation;
use winnow::error::ContextError;
use winnow::stream::{LocatingSlice, Location, Stream};
use winnow::token::{any, literal, take_until, take_while};
use winnow::{ModalResult, Parser};

const LINE_COMMENT_HEAD: [u8; 2] = [b'/', b'/'];
const BLOCK_COMMENT_HEAD: [u8; 2] = [b'/', b'*'];
const BLOCK_COMMENT_TAIL: [u8; 2] = [b'*', b'/'];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PtxSpan {
    pub start_byte: usize,
    pub end_byte: usize,
    pub line: usize,
    pub col: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PtxSourceLoc {
    pub file_id: u32,
    pub line: u32,
    pub col: u32,
    pub inlined_at: Option<(u32, u32, u32)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PtxOperand {
    Vector(Vec<PtxOperand>),
    Address(String),
    StringLit(String),
    Expr(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PtxSurfaceStmt {
    BlockOpen,
    BlockClose,
    Label(String),
    Directive {
        canonical: String,
    },
    Instruction {
        guard: Option<(String, bool)>,
        opcode: String,
        operands: Vec<PtxOperand>,
        canonical: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtxLocatedStmt {
    pub span: PtxSpan,
    pub source_loc: Option<PtxSourceLoc>,
    pub resolved_source: Option<SourceLocation>,
    pub resolved_inlined_at: Vec<SourceLocation>,
    pub stmt: PtxSurfaceStmt,
}

impl PtxLocatedStmt {
    pub fn into_canonical(self) -> String {
        match self.stmt {
            PtxSurfaceStmt::BlockOpen => "{".to_string(),
            PtxSurfaceStmt::BlockClose => "}".to_string(),
            PtxSurfaceStmt::Label(lbl) => format!("{lbl}:"),
            PtxSurfaceStmt::Directive { canonical } => canonical,
            PtxSurfaceStmt::Instruction { canonical, .. } => canonical,
        }
    }
}

struct LineIndex {
    line_starts: Vec<usize>,
}

impl LineIndex {
    fn new(bytes: &[u8]) -> Self {
        let mut line_starts = vec![0usize];
        for (idx, &b) in bytes.iter().enumerate() {
            if b == b'\n' {
                line_starts.push(idx + 1);
            }
        }
        Self { line_starts }
    }

    fn span(&self, start_byte: usize, end_byte: usize) -> PtxSpan {
        let line_idx = self
            .line_starts
            .partition_point(|&s| s <= start_byte)
            .saturating_sub(1);
        let line_start = self.line_starts[line_idx];
        PtxSpan {
            start_byte,
            end_byte,
            line: line_idx + 1,
            col: start_byte.saturating_sub(line_start) + 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawPtxToken<'a> {
    Newline,
    LBrace,
    RBrace,
    LParen,
    RParen,
    Semi,
    StrLit(&'a str),
    Word(&'a str),
    Slash,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SpannedPtxToken<'a> {
    tok: RawPtxToken<'a>,
    start_byte: usize,
    end_byte: usize,
}

fn is_word_byte(b: u8) -> bool {
    !matches!(
        b,
        b' ' | b'\t' | b'\r' | b'\n' | b'{' | b'}' | b'(' | b')' | b';' | b'"' | b'/'
    )
}

fn parse_hspace<'a>(input: &mut LocatingSlice<&'a [u8]>) -> ModalResult<&'a [u8]> {
    take_while(1.., (b' ', b'\t', b'\r')).parse_next(input)
}

fn parse_line_comment<'a>(input: &mut LocatingSlice<&'a [u8]>) -> ModalResult<()> {
    (
        literal(LINE_COMMENT_HEAD.as_slice()),
        take_while(0.., |b: u8| b != b'\n'),
    )
        .void()
        .parse_next(input)
}

fn parse_block_comment_tail<'a>(input: &mut LocatingSlice<&'a [u8]>) -> ModalResult<()> {
    (
        take_until(0.., BLOCK_COMMENT_TAIL.as_slice()),
        literal(BLOCK_COMMENT_TAIL.as_slice()),
    )
        .void()
        .parse_next(input)
}

fn parse_quoted_string_tail<'a>(input: &mut LocatingSlice<&'a [u8]>) -> ModalResult<()> {
    loop {
        let _ = take_while(0.., |b: u8| b != b'"' && b != b'\\' && b != b'\n').parse_next(input)?;
        let ch = any.parse_next(input)?;
        if ch == b'"' {
            return Ok(());
        }
        if ch == b'\\' {
            let _ = any.parse_next(input)?;
            continue;
        }
        return Err(winnow::error::ErrMode::Backtrack(ContextError::new()));
    }
}

fn tokenize_ptx<'a>(text: &'a str, lines: &LineIndex) -> Result<Vec<SpannedPtxToken<'a>>, String> {
    let mut input = LocatingSlice::new(text.as_bytes());
    let mut out = Vec::new();

    while !input.is_empty() {
        if parse_hspace.parse_next(&mut input).is_ok() {
            continue;
        }
        if parse_line_comment.parse_next(&mut input).is_ok() {
            continue;
        }
        let start = input.current_token_start();
        if literal::<_, _, ContextError>(BLOCK_COMMENT_HEAD.as_slice())
            .parse_next(&mut input)
            .is_ok()
        {
            if parse_block_comment_tail.parse_next(&mut input).is_err() {
                let sp = lines.span(start, input.current_token_start());
                return Err(format!(
                    "Unclosed block comment in PTX at line {}, col {}",
                    sp.line, sp.col
                ));
            }
            continue;
        }
        if literal::<_, _, ContextError>(b"\"".as_slice())
            .parse_next(&mut input)
            .is_ok()
        {
            if parse_quoted_string_tail.parse_next(&mut input).is_err() {
                let sp = lines.span(start, input.current_token_start());
                return Err(format!(
                    "Unclosed or invalid string literal in PTX at line {}, col {}",
                    sp.line, sp.col
                ));
            }
            let end = input.current_token_start();
            out.push(SpannedPtxToken {
                tok: RawPtxToken::StrLit(&text[start..end]),
                start_byte: start,
                end_byte: end,
            });
            continue;
        }

        let b = any::<_, ContextError>
            .parse_next(&mut input)
            .map_err(|_| "Unexpected end of PTX stream".to_string())?;
        let one_end = input.current_token_start();
        let simple_tok = match b {
            b'\n' => Some(RawPtxToken::Newline),
            b'{' => Some(RawPtxToken::LBrace),
            b'}' => Some(RawPtxToken::RBrace),
            b'(' => Some(RawPtxToken::LParen),
            b')' => Some(RawPtxToken::RParen),
            b';' => Some(RawPtxToken::Semi),
            b'/' => Some(RawPtxToken::Slash),
            _ => None,
        };
        if let Some(tok) = simple_tok {
            out.push(SpannedPtxToken {
                tok,
                start_byte: start,
                end_byte: one_end,
            });
            continue;
        }

        let _ = take_while::<_, _, ContextError>(0.., is_word_byte).parse_next(&mut input);
        let end = input.current_token_start();
        out.push(SpannedPtxToken {
            tok: RawPtxToken::Word(&text[start..end]),
            start_byte: start,
            end_byte: end,
        });
    }

    Ok(out)
}

fn push_spaced(buf: &mut String, piece: &str) {
    if !buf.is_empty()
        && !buf.ends_with('(')
        && !buf.ends_with('{')
        && !buf.ends_with('[')
        && piece != ")"
        && piece != "}"
        && piece != ";"
        && !piece.starts_with(',')
    {
        buf.push(' ');
    }
    buf.push_str(piece);
}

fn is_newline_terminated_directive(cur: &str) -> bool {
    let t = cur.trim_start();
    t.starts_with(".version")
        || t.starts_with(".target")
        || t.starts_with(".address_size")
        || t.starts_with(".file")
        || t.starts_with(".loc")
        || t.starts_with(".pragma")
        || t.starts_with(".section")
        || t.starts_with(".maxnreg")
        || t.starts_with(".reqntid")
        || t.starts_with(".maxntid")
        || t.starts_with(".minnctapersm")
        || t.starts_with(".reqnctapercluster")
        || t.starts_with(".explicitcluster")
        || t.starts_with(".maxclusterrank")
        || t.starts_with(".noreturn")
        || t.starts_with(".abi_preserve")
}

fn parse_file_directive(canonical: &str) -> Option<(u32, String)> {
    let rest = canonical.trim_start().strip_prefix(".file")?;
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let trimmed = rest.trim_start();
    let id_end = trimmed.find(char::is_whitespace)?;
    let file_id = trimmed[..id_end]
        .trim_end_matches(',')
        .parse::<u32>()
        .ok()?;
    let mut scan = trimmed[id_end..].trim_start();
    let mut quoted_parts: Vec<String> = Vec::new();
    while scan.starts_with('"') {
        let bytes = scan.as_bytes();
        let mut idx = 1usize;
        let mut val = String::new();
        let mut closed = false;
        while idx < bytes.len() {
            if bytes[idx] == b'\\' && idx + 1 < bytes.len() {
                val.push(bytes[idx + 1] as char);
                idx += 2;
                continue;
            }
            if bytes[idx] == b'"' {
                idx += 1;
                closed = true;
                break;
            }
            val.push(bytes[idx] as char);
            idx += 1;
        }
        if !closed {
            break;
        }
        quoted_parts.push(val);
        scan = scan[idx..].trim_start();
    }
    match quoted_parts.as_slice() {
        [single] => Some((file_id, single.clone())),
        [dir, name, ..] => {
            if dir.is_empty() || name.starts_with('/') {
                Some((file_id, name.clone()))
            } else {
                Some((file_id, format!("{}/{}", dir.trim_end_matches('/'), name)))
            }
        }
        [] => None,
    }
}

fn parse_loc_directive(canonical: &str) -> Option<PtxSourceLoc> {
    let rest = canonical.trim_start().strip_prefix(".loc")?;
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let tokens: Vec<&str> = rest
        .split_whitespace()
        .map(|t| t.trim_end_matches(','))
        .collect();
    if tokens.len() < 3 {
        return None;
    }
    let file_id = tokens[0].parse::<u32>().ok()?;
    let line = tokens[1].parse::<u32>().ok()?;
    let col = tokens[2].parse::<u32>().ok()?;
    let mut inlined_at = None;
    let mut idx = 3usize;
    while idx < tokens.len() {
        if tokens[idx] == "inlined_at" && idx + 3 < tokens.len() {
            if let (Ok(ifid), Ok(iln), Ok(icol)) = (
                tokens[idx + 1].parse::<u32>(),
                tokens[idx + 2].parse::<u32>(),
                tokens[idx + 3].parse::<u32>(),
            ) {
                inlined_at = Some((ifid, iln, icol));
            }
            break;
        }
        idx += 1;
    }
    Some(PtxSourceLoc {
        file_id,
        line,
        col,
        inlined_at,
    })
}

fn format_ptx_source_loc(triple: (u32, u32, u32), files: &BTreeMap<u32, String>) -> SourceLocation {
    let file = match files.get(&triple.0) {
        Some(path) => path.clone(),
        None => format!("ptx_file_{}", triple.0),
    };
    SourceLocation {
        file,
        line: triple.1,
        col: if triple.2 == 0 { None } else { Some(triple.2) },
        origin: "ptx_loc".to_string(),
    }
}

fn parse_one_operand_slice<'a>(input: &mut &'a [u8], src: &'a str) -> ModalResult<String> {
    let _ = take_while(0.., (b' ', b'\t', b'\r', b'\n')).parse_next(input)?;
    let start_rem = input.len();
    let mut bracket_depth = 0i32;
    let mut brace_depth = 0i32;
    let mut in_quotes = false;

    while !input.is_empty() {
        let peek = input[0];
        if in_quotes {
            let _ = any.parse_next(input)?;
            if peek == b'\\' && !input.is_empty() {
                let _ = any.parse_next(input)?;
            } else if peek == b'"' {
                in_quotes = false;
            }
            continue;
        }
        if peek == b',' && bracket_depth == 0 && brace_depth == 0 {
            break;
        }
        let _ = any.parse_next(input)?;
        match peek {
            b'"' => in_quotes = true,
            b'[' => bracket_depth += 1,
            b']' => bracket_depth -= 1,
            b'{' => brace_depth += 1,
            b'}' => brace_depth -= 1,
            _ => {}
        }
    }

    let consumed = start_rem - input.len();
    let end_idx = src.len() - input.len();
    let start_idx = end_idx - consumed;
    Ok(src[start_idx..end_idx].trim().to_string())
}

pub fn split_ptx_operand_list(rest: &str) -> Vec<String> {
    let body = rest.trim_end_matches(';').trim();
    if body.is_empty() {
        return Vec::new();
    }
    let mut slice = body.as_bytes();
    let mut parts = Vec::new();
    while !slice.is_empty() {
        match parse_one_operand_slice(&mut slice, body) {
            Ok(piece) => {
                if !piece.is_empty() {
                    parts.push(piece);
                }
            }
            Err(_) => break,
        }
        if slice.first() == Some(&b',') {
            slice = &slice[1..];
        }
    }
    parts
}

fn classify_operand(raw: &str) -> PtxOperand {
    let t = raw.trim();
    if t.starts_with('{') && t.ends_with('}') && t.len() >= 2 {
        let inner = &t[1..t.len() - 1];
        let elems = split_ptx_operand_list(inner)
            .into_iter()
            .map(|s| classify_operand(&s))
            .collect();
        PtxOperand::Vector(elems)
    } else if t.starts_with('[') && t.ends_with(']') {
        PtxOperand::Address(t.to_string())
    } else if t.starts_with('"') && t.ends_with('"') {
        PtxOperand::StringLit(t.to_string())
    } else {
        PtxOperand::Expr(t.to_string())
    }
}

fn classify_semi_statement(canonical: String) -> PtxSurfaceStmt {
    let body = canonical.trim_end_matches(';').trim();
    if body.starts_with('.') {
        return PtxSurfaceStmt::Directive { canonical };
    }
    let mut rest = body;
    let mut guard = None;
    if let Some(after_at) = rest.strip_prefix('@') {
        let sp_pos = after_at.find(char::is_whitespace);
        if let Some(idx) = sp_pos {
            let g_tok = after_at[..idx].trim();
            let (pred_reg, negated) = match g_tok.strip_prefix('!') {
                Some(r) => (r.to_string(), true),
                None => (g_tok.to_string(), false),
            };
            guard = Some((pred_reg, negated));
            rest = after_at[idx..].trim_start();
        }
    }
    let (opcode, op_tail) = match rest.find(char::is_whitespace) {
        Some(idx) => (rest[..idx].to_string(), rest[idx..].trim()),
        None => (rest.to_string(), ""),
    };
    let operands = split_ptx_operand_list(op_tail)
        .into_iter()
        .map(|s| classify_operand(&s))
        .collect();
    PtxSurfaceStmt::Instruction {
        guard,
        opcode,
        operands,
        canonical,
    }
}

struct RawGroupedItem {
    start_byte: usize,
    end_byte: usize,
    terminated_by_semi: bool,
    canonical: String,
}

fn parse_next_ptx_grouped_item<'i, 'a>(
    input: &mut &'i [SpannedPtxToken<'a>],
    lines: &LineIndex,
) -> Result<Option<RawGroupedItem>, String> {
    let mut cur = String::new();
    let mut start_byte = 0usize;
    let mut end_byte = 0usize;
    let mut has_start = false;
    let mut paren_depth = 0i32;
    let mut vec_brace_depth = 0i32;
    let mut is_sig_header = false;

    while !input.is_empty() {
        let checkpoint = input.checkpoint();
        let sp_tok = any::<_, ContextError>
            .parse_next(input)
            .map_err(|_| "Unexpected token stream termination".to_string())?;
        match sp_tok.tok {
            RawPtxToken::Newline => {
                if cur.is_empty() {
                    continue;
                }
                if paren_depth == 0
                    && vec_brace_depth == 0
                    && (is_newline_terminated_directive(&cur) || is_sig_header)
                {
                    return Ok(Some(RawGroupedItem {
                        start_byte,
                        end_byte,
                        terminated_by_semi: false,
                        canonical: cur,
                    }));
                }
            }
            RawPtxToken::LBrace => {
                if cur.is_empty() {
                    return Ok(Some(RawGroupedItem {
                        start_byte: sp_tok.start_byte,
                        end_byte: sp_tok.end_byte,
                        terminated_by_semi: false,
                        canonical: "{".to_string(),
                    }));
                }
                if paren_depth == 0 && (is_sig_header || is_newline_terminated_directive(&cur)) {
                    input.reset(&checkpoint);
                    return Ok(Some(RawGroupedItem {
                        start_byte,
                        end_byte,
                        terminated_by_semi: false,
                        canonical: cur,
                    }));
                }
                if !has_start {
                    start_byte = sp_tok.start_byte;
                    has_start = true;
                }
                end_byte = sp_tok.end_byte;
                vec_brace_depth += 1;
                push_spaced(&mut cur, "{");
            }
            RawPtxToken::RBrace => {
                if cur.is_empty() {
                    return Ok(Some(RawGroupedItem {
                        start_byte: sp_tok.start_byte,
                        end_byte: sp_tok.end_byte,
                        terminated_by_semi: false,
                        canonical: "}".to_string(),
                    }));
                }
                if vec_brace_depth > 0 {
                    vec_brace_depth -= 1;
                    end_byte = sp_tok.end_byte;
                    push_spaced(&mut cur, "}");
                } else {
                    if paren_depth != 0 {
                        let sp = lines.span(start_byte, sp_tok.end_byte);
                        return Err(format!(
                            "Unclosed '(' before '}}' in PTX statement at line {}, col {}",
                            sp.line, sp.col
                        ));
                    }
                    input.reset(&checkpoint);
                    return Ok(Some(RawGroupedItem {
                        start_byte,
                        end_byte,
                        terminated_by_semi: false,
                        canonical: cur,
                    }));
                }
            }
            RawPtxToken::LParen => {
                if !has_start {
                    start_byte = sp_tok.start_byte;
                    has_start = true;
                }
                end_byte = sp_tok.end_byte;
                if cur.contains(".entry") || cur.contains(".func") {
                    is_sig_header = true;
                }
                paren_depth += 1;
                push_spaced(&mut cur, "(");
            }
            RawPtxToken::RParen => {
                if paren_depth == 0 {
                    let sp = lines.span(sp_tok.start_byte, sp_tok.end_byte);
                    return Err(format!(
                        "Unmatched ')' in PTX statement at line {}, col {}",
                        sp.line, sp.col
                    ));
                }
                if !has_start {
                    start_byte = sp_tok.start_byte;
                    has_start = true;
                }
                end_byte = sp_tok.end_byte;
                paren_depth -= 1;
                push_spaced(&mut cur, ")");
            }
            RawPtxToken::Semi => {
                if cur.is_empty() {
                    continue;
                }
                end_byte = sp_tok.end_byte;
                cur.push(';');
                if paren_depth == 0 && vec_brace_depth == 0 {
                    return Ok(Some(RawGroupedItem {
                        start_byte,
                        end_byte,
                        terminated_by_semi: true,
                        canonical: cur,
                    }));
                }
            }
            RawPtxToken::StrLit(s) => {
                if !has_start {
                    start_byte = sp_tok.start_byte;
                    has_start = true;
                }
                end_byte = sp_tok.end_byte;
                push_spaced(&mut cur, s);
            }
            RawPtxToken::Slash => {
                if !has_start {
                    start_byte = sp_tok.start_byte;
                    has_start = true;
                }
                end_byte = sp_tok.end_byte;
                push_spaced(&mut cur, "/");
            }
            RawPtxToken::Word(w) => {
                if cur.is_empty() && w.ends_with(':') && !w.ends_with("::") {
                    return Ok(Some(RawGroupedItem {
                        start_byte: sp_tok.start_byte,
                        end_byte: sp_tok.end_byte,
                        terminated_by_semi: false,
                        canonical: w.to_string(),
                    }));
                }
                if !has_start {
                    start_byte = sp_tok.start_byte;
                    has_start = true;
                }
                end_byte = sp_tok.end_byte;
                push_spaced(&mut cur, w);
            }
        }
    }

    if paren_depth != 0 || vec_brace_depth != 0 {
        let sp = lines.span(start_byte, end_byte);
        return Err(format!(
            "Unclosed delimiter in PTX statement starting at line {}, col {}",
            sp.line, sp.col
        ));
    }

    if cur.is_empty() {
        Ok(None)
    } else {
        Ok(Some(RawGroupedItem {
            start_byte,
            end_byte,
            terminated_by_semi: false,
            canonical: cur,
        }))
    }
}

pub fn parse_ptx_module_surface(text: &str) -> Result<Vec<PtxLocatedStmt>, String> {
    let lines = LineIndex::new(text.as_bytes());
    let tokens = tokenize_ptx(text, &lines)?;
    let mut slice: &[SpannedPtxToken<'_>] = &tokens;
    let mut raw_items = Vec::new();
    let mut file_table: BTreeMap<u32, String> = BTreeMap::new();
    let mut inline_parents: BTreeMap<(u32, u32, u32), Option<(u32, u32, u32)>> = BTreeMap::new();

    while !slice.is_empty() {
        let Some(item) = parse_next_ptx_grouped_item(&mut slice, &lines)? else {
            break;
        };
        let trimmed = item.canonical.trim().to_string();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((fid, fpath)) = parse_file_directive(&trimmed) {
            file_table.insert(fid, fpath);
        }
        if let Some(loc) = parse_loc_directive(&trimmed) {
            if let Some(parent) = loc.inlined_at {
                let child = (loc.file_id, loc.line, loc.col);
                if child != parent {
                    match inline_parents.get(&child).copied() {
                        None => {
                            inline_parents.insert(child, Some(parent));
                        }
                        Some(Some(prev)) if prev != parent => {
                            inline_parents.insert(child, None);
                        }
                        _ => {}
                    }
                }
            }
        }
        raw_items.push((
            item.start_byte,
            item.end_byte,
            item.terminated_by_semi,
            trimmed,
        ));
    }

    let mut out = Vec::with_capacity(raw_items.len());
    let mut active_loc: Option<PtxSourceLoc> = None;

    for (start_byte, end_byte, terminated_by_semi, trimmed) in raw_items {
        if let Some(loc) = parse_loc_directive(&trimmed) {
            active_loc = Some(loc);
        }
        let span = lines.span(start_byte, end_byte);
        let (resolved_source, resolved_inlined_at) = match active_loc {
            None => (None, Vec::new()),
            Some(loc) => {
                let primary = format_ptx_source_loc((loc.file_id, loc.line, loc.col), &file_table);
                let mut chain = Vec::new();
                let mut visited = Vec::new();
                visited.push((loc.file_id, loc.line, loc.col));
                let mut cur_parent = loc.inlined_at;
                while let Some(p) = cur_parent {
                    if visited.contains(&p) || chain.len() >= 8 {
                        break;
                    }
                    visited.push(p);
                    chain.push(format_ptx_source_loc(p, &file_table));
                    cur_parent = inline_parents.get(&p).copied().flatten();
                }
                (Some(primary), chain)
            }
        };
        let stmt = if trimmed == "{" {
            PtxSurfaceStmt::BlockOpen
        } else if trimmed == "}" {
            PtxSurfaceStmt::BlockClose
        } else if !terminated_by_semi
            && trimmed.ends_with(':')
            && !trimmed.contains(char::is_whitespace)
        {
            PtxSurfaceStmt::Label(trimmed[..trimmed.len() - 1].to_string())
        } else if terminated_by_semi {
            classify_semi_statement(trimmed)
        } else {
            PtxSurfaceStmt::Directive { canonical: trimmed }
        };
        out.push(PtxLocatedStmt {
            span,
            source_loc: active_loc,
            resolved_source,
            resolved_inlined_at,
            stmt,
        });
    }

    Ok(out)
}

pub fn lex_and_group_ptx_statements(text: &str) -> Result<Vec<String>, String> {
    let stmts = parse_ptx_module_surface(text)?;
    Ok(stmts
        .into_iter()
        .map(PtxLocatedStmt::into_canonical)
        .collect())
}
