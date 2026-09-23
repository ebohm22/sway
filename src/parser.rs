use crate::{
    ast::*,
    diag::Diagnostic,
    lexer::{lex, Token},
};

pub fn parse(src: &str) -> Result<Program, Diagnostic> {
    let mut parser = Parser {
        tokens: lex(src)?,
        cursor: 0,
        source_len: src.len(),
    };
    let mut program = Vec::new();
    while !parser.at_end() {
        program.push(parser.parse_stmt()?);
    }
    Ok(program)
}

struct Parser {
    tokens: Vec<(Token, Span)>,
    cursor: usize,
    source_len: usize,
}
impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.cursor).map(|(t, _)| t)
    }
    fn advance(&mut self) -> Option<(Token, Span)> {
        let token = self.tokens.get(self.cursor)?.clone();
        self.cursor += 1;
        Some(token)
    }
    fn at_end(&self) -> bool {
        self.cursor == self.tokens.len()
    }
    fn position(&self) -> usize {
        self.tokens
            .get(self.cursor)
            .map_or(self.source_len, |(_, s)| s.start)
    }
    fn end(&self) -> usize {
        self.tokens
            .get(self.cursor.saturating_sub(1))
            .map_or(0, |(_, s)| s.end)
    }
    fn error(&self, expected: &str) -> Diagnostic {
        match self.tokens.get(self.cursor) {
            Some((t, span)) => Diagnostic::error(
                "P001",
                format!("expected {expected}, found {t:?}"),
                Some(span.clone()),
            ),
            None => Diagnostic::error(
                "P002",
                format!("expected {expected}, found end of file"),
                Some(self.source_len..self.source_len),
            ),
        }
    }
    fn expect(&mut self, token: Token, expected: &str) -> Result<Span, Diagnostic> {
        if self.peek() == Some(&token) {
            self.advance()
                .map(|(_, span)| span)
                .ok_or_else(|| self.error(expected))
        } else {
            Err(self.error(expected))
        }
    }
    fn ident(&mut self) -> Result<Spanned<String>, Diagnostic> {
        if !matches!(self.peek(), Some(Token::Ident(_))) {
            return Err(self.error("identifier"));
        }
        match self.advance() {
            Some((Token::Ident(node), span)) => Ok(Spanned { node, span }),
            _ => Err(self.error("identifier")),
        }
    }
    fn parse_stmt(&mut self) -> Result<Spanned<Stmt>, Diagnostic> {
        let start = self.position();
        let node = match self.peek() {
            Some(Token::Let) => self.parse_let()?,
            Some(Token::For) => self.parse_for()?,
            Some(Token::If) => self.parse_if()?,
            Some(Token::Decide) => self.parse_decide()?,
            Some(Token::Print) => {
                self.advance();
                self.expect(Token::LParen, "'('")?;
                let value = self.parse_expr(0)?;
                self.expect(Token::RParen, "')'")?;
                Stmt::Print(value)
            }
            Some(Token::Skip) => {
                self.advance();
                Stmt::Skip
            }
            Some(Token::Ident(_))
                if matches!(self.tokens.get(self.cursor + 1), Some((Token::Assign, _))) =>
            {
                let name = self.ident()?;
                self.advance();
                Stmt::Assign {
                    name,
                    value: self.parse_expr(0)?,
                }
            }
            _ => return Err(self.error("statement")),
        };
        Ok(Spanned {
            node,
            span: start..self.end(),
        })
    }
    fn parse_let(&mut self) -> Result<Stmt, Diagnostic> {
        self.advance();
        let name = self.ident()?;
        self.expect(Token::Assign, "'='")?;
        Ok(Stmt::Let {
            name,
            value: self.parse_expr(0)?,
        })
    }
    fn parse_for(&mut self) -> Result<Stmt, Diagnostic> {
        self.advance();
        let var = self.ident()?;
        self.expect(Token::In, "'in'")?;
        let start = self.parse_expr(0)?;
        self.expect(Token::DotDot, "'..'")?;
        let end = self.parse_expr(0)?;
        Ok(Stmt::For {
            var,
            start,
            end,
            body: self.parse_block()?,
        })
    }
    fn parse_if(&mut self) -> Result<Stmt, Diagnostic> {
        self.advance();
        let cond = self.parse_expr(0)?;
        let then_body = self.parse_block()?;
        let else_body = if self.peek() == Some(&Token::Else) {
            self.advance();
            Some(if self.peek() == Some(&Token::If) {
                vec![self.parse_stmt()?]
            } else {
                self.parse_block()?
            })
        } else {
            None
        };
        Ok(Stmt::If {
            cond,
            then_body,
            else_body,
        })
    }
    fn parse_decide(&mut self) -> Result<Stmt, Diagnostic> {
        self.advance();
        let subject = self.parse_expr(0)?;
        self.expect(Token::Is, "'is'")?;
        let predicate = self.ident()?;
        self.expect(Token::LBrace, "'{'")?;
        let mut arms = Vec::new();
        while !matches!(self.peek(), Some(Token::Unsure | Token::RBrace) | None) {
            arms.push(self.parse_arm()?);
        }
        let unsure = if self.peek() == Some(&Token::Unsure) {
            self.advance();
            self.expect(Token::Arrow, "'->'")?;
            Some(self.parse_body()?)
        } else {
            None
        };
        self.expect(Token::RBrace, "'}' to close decide")?;
        Ok(Stmt::Decide {
            subject,
            predicate,
            arms,
            unsure,
        })
    }
    fn parse_arm(&mut self) -> Result<Arm, Diagnostic> {
        let answer = self.ident()?;
        self.expect(Token::LParen, "'('")?;
        self.expect(Token::Ge, "'>='")?;
        let threshold = match self.peek() {
            None => return Err(self.error("arm threshold")),
            Some(Token::Float(_)) => match self.advance() {
                Some((Token::Float(node), span)) => Spanned { node, span },
                _ => return Err(self.error("arm threshold")),
            },
            _ => {
                return Err(Diagnostic::error(
                    "P003",
                    "arm threshold must be a number like 0.95",
                    self.tokens.get(self.cursor).map(|(_, s)| s.clone()),
                ))
            }
        };
        self.expect(Token::RParen, "')'")?;
        self.expect(Token::Arrow, "'->'")?;
        Ok(Arm {
            answer,
            threshold,
            body: self.parse_body()?,
        })
    }
    fn parse_body(&mut self) -> Result<Program, Diagnostic> {
        if self.peek() == Some(&Token::LBrace) {
            self.parse_block()
        } else {
            Ok(vec![self.parse_stmt()?])
        }
    }
    fn parse_block(&mut self) -> Result<Program, Diagnostic> {
        self.expect(Token::LBrace, "'{'")?;
        let mut body = Vec::new();
        while !matches!(self.peek(), Some(Token::RBrace) | None) {
            body.push(self.parse_stmt()?);
        }
        self.expect(Token::RBrace, "'}' to close block")?;
        Ok(body)
    }
    fn parse_expr(&mut self, min_bp: u8) -> Result<Spanned<Expr>, Diagnostic> {
        let (token, span) = self.advance().ok_or_else(|| self.error("expression"))?;
        let start = span.start;
        let node = match token {
            Token::Int(n) => Expr::Int(n),
            Token::Float(n) => Expr::Float(n),
            Token::Str(s) => Expr::Str(s),
            Token::True => Expr::Bool(true),
            Token::False => Expr::Bool(false),
            Token::Ident(s) => Expr::Var(s),
            Token::Minus | Token::Not => Expr::Unary {
                op: if token == Token::Minus {
                    UnOp::Neg
                } else {
                    UnOp::Not
                },
                expr: Box::new(self.parse_expr(13)?),
            },
            Token::LParen => {
                let expr = self.parse_expr(0)?;
                self.expect(Token::RParen, "')'")?;
                expr.node
            }
            _ => {
                return Err(Diagnostic::error(
                    "P001",
                    format!("expected expression, found {token:?}"),
                    Some(span),
                ))
            }
        };
        let mut lhs = Spanned {
            node,
            span: start..self.end(),
        };
        while let Some((op, left, right)) = self.peek().and_then(infix) {
            if left < min_bp {
                break;
            }
            self.advance();
            let rhs = self.parse_expr(right)?;
            let end = rhs.span.end;
            lhs = Spanned {
                node: Expr::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span: start..end,
            };
        }
        Ok(lhs)
    }
}
fn infix(t: &Token) -> Option<(BinOp, u8, u8)> {
    let (op, bp) = match t {
        Token::Or => (BinOp::Or, 1),
        Token::And => (BinOp::And, 3),
        Token::EqEq => (BinOp::Eq, 5),
        Token::Ne => (BinOp::Ne, 5),
        Token::Lt => (BinOp::Lt, 7),
        Token::Le => (BinOp::Le, 7),
        Token::Gt => (BinOp::Gt, 7),
        Token::Ge => (BinOp::Ge, 7),
        Token::Plus => (BinOp::Add, 9),
        Token::Minus => (BinOp::Sub, 9),
        Token::Star => (BinOp::Mul, 11),
        Token::Slash => (BinOp::Div, 11),
        Token::Percent => (BinOp::Rem, 11),
        _ => return None,
    };
    Some((op, bp, bp + 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn precedence() {
        let p = parse("print(1 + 2 * 3) print(not a and b)").unwrap();
        let Stmt::Print(Spanned {
            node:
                Expr::Binary {
                    op: BinOp::Add,
                    rhs,
                    ..
                },
            ..
        }) = &p[0].node
        else {
            panic!("add")
        };
        assert!(matches!(rhs.node, Expr::Binary { op: BinOp::Mul, .. }));
        let Stmt::Print(Spanned {
            node:
                Expr::Binary {
                    op: BinOp::And,
                    lhs,
                    ..
                },
            ..
        }) = &p[1].node
        else {
            panic!("and")
        };
        assert!(matches!(lhs.node, Expr::Unary { op: UnOp::Not, .. }));
    }
    #[test]
    fn else_if() {
        let p = parse("if a { } else if b { } else { }").unwrap();
        let Stmt::If {
            else_body: Some(body),
            ..
        } = &p[0].node
        else {
            panic!("if")
        };
        assert!(matches!(
            body[0].node,
            Stmt::If {
                else_body: Some(_),
                ..
            }
        ));
        assert_eq!(p[0].span, 0..31);
    }
    #[test]
    fn decide() {
        let p = parse("decide n is prime { yes (>= 0.95) -> print(n) no (>= 0.95) -> skip unsure -> { let divisible = false for d in 2..n { if n % d == 0 { divisible = true } } if n > 1 and not divisible { print(n) } } }").unwrap();
        let Stmt::Decide { arms, unsure, .. } = &p[0].node else {
            panic!("decide")
        };
        assert_eq!(arms.len(), 2);
        assert!(unsure.is_some());
        assert_eq!(arms[0].body.len(), 1);
    }
    #[test]
    fn errors() {
        assert_eq!(
            parse("decide n is prime { yes (>= 1) -> skip }")
                .unwrap_err()
                .code,
            "P003"
        );
        assert_eq!(parse("for i in 0..3 {").unwrap_err().code, "P002");
        assert_eq!(
            parse("decide 1 is p { unsure -> skip yes (>= 0.9) -> skip }")
                .unwrap_err()
                .code,
            "P001"
        );
        assert_eq!(parse("foo").unwrap_err().code, "P001");
    }
}
