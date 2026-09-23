use crate::{ast::Span, diag::Diagnostic};
use logos::Logos;

#[derive(logos::Logos, Debug, Clone, PartialEq)]
#[logos(skip r"[ \t\r\n]+")]
#[logos(skip r"//[^\n]*")]
pub enum Token {
    // keywords (literal tokens beat the Ident regex on equal length)
    #[token("let")]
    Let,
    #[token("print")]
    Print,
    #[token("for")]
    For,
    #[token("in")]
    In,
    #[token("if")]
    If,
    #[token("else")]
    Else,
    #[token("decide")]
    Decide,
    #[token("is")]
    Is,
    #[token("unsure")]
    Unsure,
    #[token("skip")]
    Skip,
    #[token("and")]
    And,
    #[token("or")]
    Or,
    #[token("not")]
    Not,
    #[token("true")]
    True,
    #[token("false")]
    False,
    // punctuation
    #[token("(")]
    LParen,
    #[token(")")]
    RParen,
    #[token("{")]
    LBrace,
    #[token("}")]
    RBrace,
    #[token("->")]
    Arrow,
    #[token("..")]
    DotDot,
    #[token("==")]
    EqEq,
    #[token("!=")]
    Ne,
    #[token("<=")]
    Le,
    #[token(">=")]
    Ge,
    #[token("<")]
    Lt,
    #[token(">")]
    Gt,
    #[token("=")]
    Assign,
    #[token("+")]
    Plus,
    #[token("-")]
    Minus,
    #[token("*")]
    Star,
    #[token("/")]
    Slash,
    #[token("%")]
    Percent,
    // literals
    #[regex(r"[0-9]+\.[0-9]+", |l| l.slice().parse::<f64>().ok())]
    Float(f64),
    #[regex(r"[0-9]+", |l| l.slice().parse::<i64>().ok())]
    Int(i64),
    #[regex(r#""([^"\\]|\\.)*""#, |l| unescape(l.slice()))]
    Str(String),
    #[regex(r"[A-Za-z_][A-Za-z0-9_]*", |l| l.slice().to_string())]
    Ident(String),
}

fn unescape(raw: &str) -> Option<String> {
    let mut result = String::new();
    let mut chars = raw[1..raw.len() - 1].chars();
    while let Some(c) = chars.next() {
        result.push(if c == '\\' {
            match chars.next()? {
                'n' => '\n',
                '"' => '"',
                '\\' => '\\',
                _ => return None,
            }
        } else {
            c
        });
    }
    Some(result)
}

pub fn lex(src: &str) -> Result<Vec<(Token, Span)>, Diagnostic> {
    Token::lexer(src)
        .spanned()
        .map(|(token, span)| {
            token.map(|token| (token, span.clone())).map_err(|_| {
                Diagnostic::error(
                    "L001",
                    "unrecognized character or invalid literal",
                    Some(span),
                )
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tokens(src: &str) -> Vec<Token> {
        lex(src).unwrap().into_iter().map(|(t, _)| t).collect()
    }
    #[test]
    fn range_and_float() {
        assert_eq!(
            tokens("1..21"),
            vec![Token::Int(1), Token::DotDot, Token::Int(21)]
        );
        assert_eq!(tokens("0.95"), vec![Token::Float(0.95)]);
    }
    #[test]
    fn keywords_and_comments() {
        assert_eq!(
            tokens("decide decider"),
            vec![Token::Decide, Token::Ident("decider".into())]
        );
        assert_eq!(tokens("x // comment"), vec![Token::Ident("x".into())]);
    }
    #[test]
    fn invalid_input() {
        let d = lex("@").unwrap_err();
        assert_eq!(d.code, "L001");
        assert_eq!(d.span, Some(0..1));
        for src in ["9223372036854775808", r#""\t""#, "\"unterminated", "é"] {
            assert_eq!(lex(src).unwrap_err().code, "L001");
        }
    }
    #[test]
    fn strings() {
        assert_eq!(tokens(r#""a\n\"\\é""#), vec![Token::Str("a\n\"\\é".into())]);
    }
}
