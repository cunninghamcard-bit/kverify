use logos::Logos;
use winnow::stream::Stream;
use winnow::token::any;
use winnow::{ModalResult, Parser};

#[derive(Logos, Debug, Clone, PartialEq, Eq)]
#[logos(skip r"[ \t\r]+")]
#[logos(skip r"\x2f\x2f[^\n]*")]
#[logos(skip r"\x2f\*([^*]|\*+[^*\x2f])*\*+\x2f")]
enum PtxToken<'a> {
    #[token("\n")]
    Newline,
    #[token("{")]
    LBrace,
    #[token("}")]
    RBrace,
    #[token("(")]
    LParen,
    #[token(")")]
    RParen,
    #[token(";")]
    Semi,
    #[regex(r#""([^"\\]|\\.)*""#)]
    StrLit(&'a str),
    #[regex(r#"[^ \t\r\n\{\}\(\);"\x2f]+"#)]
    Word(&'a str),
    #[token("\x2f")]
    Slash,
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

fn parse_next_ptx_item<'i, 'a>(input: &mut &'i [PtxToken<'a>]) -> ModalResult<Option<String>> {
    let mut cur = String::new();
    let mut paren_depth = 0i32;
    let mut vec_brace_depth = 0i32;
    let mut is_sig_header = false;

    while !input.is_empty() {
        let checkpoint = input.checkpoint();
        let tok = any.parse_next(input)?;
        match tok {
            PtxToken::Newline => {
                if cur.is_empty() {
                    continue;
                }
                if paren_depth == 0 && vec_brace_depth == 0 {
                    if is_newline_terminated_directive(&cur) || is_sig_header {
                        return Ok(Some(cur));
                    }
                }
            }
            PtxToken::LBrace => {
                if cur.is_empty() {
                    return Ok(Some("{".to_string()));
                }
                if paren_depth == 0 && (is_sig_header || is_newline_terminated_directive(&cur)) {
                    input.reset(&checkpoint);
                    return Ok(Some(cur));
                }
                vec_brace_depth += 1;
                push_spaced(&mut cur, "{");
            }
            PtxToken::RBrace => {
                if cur.is_empty() {
                    return Ok(Some("}".to_string()));
                }
                if vec_brace_depth > 0 {
                    vec_brace_depth -= 1;
                    push_spaced(&mut cur, "}");
                } else {
                    input.reset(&checkpoint);
                    return Ok(Some(cur));
                }
            }
            PtxToken::LParen => {
                if cur.contains(".entry") || cur.contains(".func") {
                    is_sig_header = true;
                }
                paren_depth += 1;
                push_spaced(&mut cur, "(");
            }
            PtxToken::RParen => {
                paren_depth = (paren_depth - 1).max(0);
                push_spaced(&mut cur, ")");
            }
            PtxToken::Semi => {
                if cur.is_empty() {
                    continue;
                }
                cur.push(';');
                if paren_depth == 0 && vec_brace_depth == 0 {
                    return Ok(Some(cur));
                }
            }
            PtxToken::StrLit(s) => {
                push_spaced(&mut cur, s);
            }
            PtxToken::Slash => {
                push_spaced(&mut cur, "\x2f");
            }
            PtxToken::Word(w) => {
                if cur.is_empty() && w.ends_with(':') {
                    return Ok(Some((*w).to_string()));
                }
                push_spaced(&mut cur, w);
            }
        }
    }

    if cur.is_empty() {
        Ok(None)
    } else {
        Ok(Some(cur))
    }
}

pub fn lex_and_group_ptx_statements(text: &str) -> Vec<String> {
    let mut tokens: Vec<PtxToken<'_>> = Vec::new();
    let mut lex = PtxToken::lexer(text);
    while let Some(res) = lex.next() {
        if let Ok(tok) = res {
            tokens.push(tok);
        } else {
            let slice = lex.slice().trim();
            if !slice.is_empty() {
                tokens.push(PtxToken::Word(slice));
            }
        }
    }

    let mut slice: &[PtxToken<'_>] = &tokens;
    let mut out = Vec::new();
    while !slice.is_empty() {
        match parse_next_ptx_item.parse_next(&mut slice) {
            Ok(Some(stmt)) => {
                let trimmed = stmt.trim();
                if !trimmed.is_empty() {
                    out.push(trimmed.to_string());
                }
            }
            Ok(None) | Err(_) => break,
        }
    }
    out
}
