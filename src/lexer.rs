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
    #[token("fn")]
    Fn,
    #[token("return")]
    Return,
    #[token("struct")]
    Struct,
    #[token("enum")]
    Enum,
    #[token("import")]
    Import,
    #[token("while")]
    While,
    #[token("break")]
    Break,
    #[token("continue")]
    Continue,
    #[token("match")]
    Match,
    #[token("judge")]
    Judge,
    #[token("policy")]
    Policy,
    #[token("~")]
    Tilde,
    #[token("[")]
    LBracket,
    #[token("]")]
    RBracket,
    #[token(":")]
    Colon,
    #[token(",")]
    Comma,
    #[token(".")]
    Dot,
    #[token("|")]
    Pipe,
    #[token("?")]
    Question,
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
    /// A duration in nanoseconds: `100ms`, `2s`, `1.5m`, with units ns, us, ms, s, m, h.
    #[regex(r"[0-9]+(\.[0-9]+)?(ns|us|ms|s|m|h)", |l| duration(l.slice()))]
    Duration(i64),
    #[regex(r"[0-9]+\.[0-9]+", |l| l.slice().parse::<f64>().ok())]
    Float(f64),
    #[regex(r"[0-9]+", |l| l.slice().parse::<i64>().ok())]
    Int(i64),
    #[regex(r#""([^"\\]|\\.)*""#, |l| unescape(l.slice()))]
    Str(String),
    #[regex(r"[A-Za-z_][A-Za-z0-9_]*", |l| l.slice().to_string())]
    Ident(String),
}

fn duration(text: &str) -> Option<i64> {
    let split = text.find(|c: char| c.is_ascii_alphabetic())?;
    let (number, unit) = text.split_at(split);
    let scale: i64 = match unit {
        "ns" => 1,
        "us" => 1_000,
        "ms" => 1_000_000,
        "s" => 1_000_000_000,
        "m" => 60_000_000_000,
        _ => 3_600_000_000_000,
    };
    match number.parse::<i64>() {
        Ok(whole) => whole.checked_mul(scale),
        // Fractions round to the nearest nanosecond.
        Err(_) => {
            let value = number.parse::<f64>().ok()? * scale as f64;
            (value < i64::MAX as f64).then(|| value.round() as i64)
        }
    }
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
        assert_eq!(
            tokens("judge policy ~judged policies"),
            vec![
                Token::Judge,
                Token::Policy,
                Token::Tilde,
                Token::Ident("judged".into()),
                Token::Ident("policies".into())
            ]
        );
    }
    #[test]
    fn durations() {
        assert_eq!(
            tokens("100ms 2s 1m 1.5s 250us 3h 7ns"),
            [
                100_000_000,
                2_000_000_000,
                60_000_000_000,
                1_500_000_000,
                250_000,
                10_800_000_000_000,
                7
            ]
            .map(Token::Duration)
            .to_vec()
        );
        assert_eq!(
            tokens("0..m"),
            vec![Token::Int(0), Token::DotDot, Token::Ident("m".into())]
        );
        assert_eq!(
            tokens("5 ms"),
            vec![Token::Int(5), Token::Ident("ms".into())]
        );
        assert_eq!(lex("9999999999h").unwrap_err().code, "L001");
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
