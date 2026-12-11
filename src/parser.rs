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

/// Parse as much as possible, synchronizing at statement boundaries after failures.
pub fn parse_recovering(src: &str) -> (Program, Vec<Diagnostic>) {
    parse_at(src, 0)
}
pub(crate) fn parse_at(src: &str, offset: usize) -> (Program, Vec<Diagnostic>) {
    let tokens = match lex(src) {
        Ok(tokens) => tokens,
        Err(mut d) => {
            if let Some(span) = &mut d.span {
                span.start += offset;
                span.end += offset;
            }
            return (vec![], vec![d]);
        }
    };
    let mut parser = Parser {
        tokens: tokens
            .into_iter()
            .map(|(token, span)| (token, span.start + offset..span.end + offset))
            .collect(),
        cursor: 0,
        source_len: src.len() + offset,
    };
    let mut program = Vec::new();
    let mut diagnostics = Vec::new();
    while !parser.at_end() {
        let before = parser.cursor;
        match parser.parse_stmt() {
            Ok(stmt) => program.push(stmt),
            Err(d) => {
                diagnostics.push(d);
                if parser.cursor == before {
                    parser.advance();
                }
                while !parser.at_end()
                    && !matches!(
                        parser.peek(),
                        Some(
                            Token::Let
                                | Token::Print
                                | Token::For
                                | Token::If
                                | Token::Decide
                                | Token::Fn
                                | Token::Struct
                                | Token::Enum
                                | Token::Import
                                | Token::While
                                | Token::Return
                                | Token::Judge
                                | Token::Policy
                        )
                    )
                {
                    parser.advance();
                }
            }
        }
    }
    (program, diagnostics)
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
            Some(Token::Fn) => self.parse_function()?,
            Some(Token::Struct) => self.parse_struct()?,
            Some(Token::Enum) => self.parse_enum()?,
            Some(Token::Import) => self.parse_import()?,
            Some(Token::Judge) => self.parse_judge()?,
            Some(Token::Policy) => self.parse_policy()?,
            Some(Token::While) => {
                self.advance();
                let cond = self.parse_expr(0)?;
                Stmt::While {
                    cond,
                    body: self.parse_block()?,
                }
            }
            Some(Token::Break) => {
                self.advance();
                Stmt::Break
            }
            Some(Token::Continue) => {
                self.advance();
                Stmt::Continue
            }
            Some(Token::Return) => {
                self.advance();
                let value = if matches!(self.peek(), Some(Token::RBrace) | None) {
                    None
                } else {
                    Some(self.parse_expr(0)?)
                };
                Stmt::Return(value)
            }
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
            Some(Token::Ident(_)) if self.at_behavior("robot") => self.parse_robot()?,
            Some(Token::Ident(_)) if self.at_behavior("every") => self.parse_every()?,
            Some(Token::Ident(_)) if self.at_behavior("on") => self.parse_on()?,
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
            Some(Token::Ident(_) | Token::Match) => {
                let expr = self.parse_expr(0)?;
                if !matches!(
                    expr.node,
                    Expr::Call { .. } | Expr::Try(_) | Expr::Match { .. }
                ) {
                    return Err(Diagnostic::error(
                        "P001",
                        "expected assignment or call statement",
                        Some(expr.span),
                    ));
                }
                Stmt::Expression(expr)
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
        let ty = if self.consume(Token::Colon) {
            Some(self.parse_type()?)
        } else {
            None
        };
        self.expect(Token::Assign, "'='")?;
        let value = self.parse_expr(0)?;
        Ok(match ty {
            Some(ty) => Stmt::TypedLet { name, ty, value },
            None => Stmt::Let { name, value },
        })
    }
    fn parse_for(&mut self) -> Result<Stmt, Diagnostic> {
        self.advance();
        let var = self.ident()?;
        self.expect(Token::In, "'in'")?;
        let start = self.parse_expr(0)?;
        if !self.consume(Token::DotDot) {
            return Ok(Stmt::Each {
                var,
                iterable: start,
                body: self.parse_block()?,
            });
        }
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
        if self.peek() != Some(&Token::Is) {
            return Ok(Stmt::Decision(
                self.parse_decision(subject, Self::parse_body)?,
            ));
        }
        self.advance();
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
    /// Whether the next token is the contextual keyword `word`.
    fn at_word(&self, word: &str) -> bool {
        matches!(self.peek(), Some(Token::Ident(w)) if w == word)
    }
    fn threshold(&mut self) -> Result<Spanned<Threshold>, Diagnostic> {
        match self.advance() {
            Some((Token::Float(v), span)) => Ok(Spanned {
                node: Threshold::Value(v),
                span,
            }),
            Some((Token::Ident(name), span)) => Ok(Spanned {
                node: Threshold::Policy(name),
                span,
            }),
            None => Err(self.error("arm threshold")),
            Some((_, span)) => Err(Diagnostic::error(
                "P003",
                "arm threshold must be a number like 0.95 or a policy name",
                Some(span),
            )),
        }
    }
    /// A judged decision: `[within d] { label (>= t[, hold >= h]) [stable n ticks [by key]]
    /// -> body ... unsure -> body [late -> body] }`.
    fn parse_decision<B>(
        &mut self,
        subject: Spanned<Expr>,
        body: impl Fn(&mut Self) -> Result<B, Diagnostic>,
    ) -> Result<Decision<B>, Diagnostic> {
        let within = if self.at_word("within") {
            self.advance();
            Some(Box::new(self.parse_expr(0)?))
        } else {
            None
        };
        self.expect(Token::LBrace, "'{'")?;
        let (mut choices, mut unsure, mut late) = (Vec::new(), None, None);
        loop {
            match self.peek() {
                Some(Token::RBrace) | None => break,
                Some(Token::Unsure) if unsure.is_none() => {
                    self.advance();
                    self.expect(Token::Arrow, "'->'")?;
                    unsure = Some(Box::new(body(self)?));
                }
                // `late` is an arm only without a threshold: `late (>= t)` is an answer.
                Some(Token::Ident(w))
                    if w == "late"
                        && late.is_none()
                        && matches!(self.tokens.get(self.cursor + 1), Some((Token::Arrow, _))) =>
                {
                    self.advance();
                    self.advance();
                    late = Some(Box::new(body(self)?));
                }
                _ if unsure.is_some() || late.is_some() => {
                    return Err(self.error("'}' after the unsure and late arms"))
                }
                _ => choices.push(self.parse_choice(&body)?),
            }
            self.consume(Token::Comma);
        }
        self.expect(Token::RBrace, "'}' to close decide")?;
        Ok(Decision {
            subject: Box::new(subject),
            within,
            choices,
            unsure,
            late,
        })
    }
    fn parse_choice<B>(
        &mut self,
        body: &impl Fn(&mut Self) -> Result<B, Diagnostic>,
    ) -> Result<Choice<B>, Diagnostic> {
        // `any` is contextual: only `any <name> (` introduces a binding arm.
        let any = self.at_word("any")
            && matches!(self.tokens.get(self.cursor + 1), Some((Token::Ident(_), _)));
        if any {
            self.advance();
        }
        let label = self.ident()?;
        let answer = Spanned {
            node: if any {
                Answer::Any(label.node)
            } else {
                Answer::Label(label.node)
            },
            span: label.span,
        };
        self.expect(Token::LParen, "'('")?;
        self.expect(Token::Ge, "'>='")?;
        let threshold = self.threshold()?;
        let hold = if self.consume(Token::Comma) {
            if !self.at_word("hold") {
                return Err(self.error("'hold'"));
            }
            self.advance();
            self.expect(Token::Ge, "'>='")?;
            Some(self.threshold()?)
        } else {
            None
        };
        self.expect(Token::RParen, "')'")?;
        let stable = if self.at_word("stable") {
            self.advance();
            let ticks = match self.advance() {
                Some((Token::Int(n), span)) => Spanned { node: n, span },
                _ => {
                    self.cursor -= 1;
                    return Err(self.error("a number of ticks"));
                }
            };
            if !(self.at_word("ticks") || self.at_word("tick")) {
                return Err(self.error("'ticks'"));
            }
            self.advance();
            let by = if self.at_word("by") {
                self.advance();
                Some(Box::new(self.parse_expr(0)?))
            } else {
                None
            };
            Some(Stable { ticks, by })
        } else {
            None
        };
        self.expect(Token::Arrow, "'->'")?;
        Ok(Choice {
            answer,
            threshold,
            hold,
            stable,
            body: body(self)?,
        })
    }
    fn parse_robot(&mut self) -> Result<Stmt, Diagnostic> {
        self.advance();
        let name = self.ident()?;
        Ok(Stmt::Robot {
            name,
            body: self.parse_block()?,
        })
    }
    fn parse_every(&mut self) -> Result<Stmt, Diagnostic> {
        self.advance();
        let period = self.parse_expr(0)?;
        Ok(Stmt::Every {
            period,
            body: self.parse_block()?,
        })
    }
    fn parse_on(&mut self) -> Result<Stmt, Diagnostic> {
        self.advance();
        let stream = self.parse_expr(0)?;
        if !self.at_word("as") {
            return Err(self.error("'as' and a name for each message"));
        }
        self.advance();
        let binding = self.ident()?;
        let delivery = if self.at_word("latest") {
            self.advance();
            Delivery::Latest
        } else if self.at_word("drop") {
            self.advance();
            Delivery::Drop
        } else if self.at_word("queue") {
            self.advance();
            self.expect(Token::LParen, "'('")?;
            let size = match self.advance() {
                Some((Token::Int(n), _)) if n > 0 => n as usize,
                Some((_, span)) => {
                    return Err(Diagnostic::error(
                        "P001",
                        "a queue holds a positive number of messages",
                        Some(span),
                    ))
                }
                None => return Err(self.error("a queue size")),
            };
            self.expect(Token::RParen, "')'")?;
            Delivery::Queue(size)
        } else {
            Delivery::Latest
        };
        Ok(Stmt::On {
            stream,
            binding,
            delivery,
            body: self.parse_block()?,
        })
    }
    /// `every`, `on` and `robot` begin statements only where they cannot be a variable.
    fn at_behavior(&self, word: &str) -> bool {
        self.at_word(word)
            && !matches!(
                self.tokens.get(self.cursor + 1),
                Some((
                    Token::Assign | Token::LParen | Token::Dot | Token::LBracket | Token::Question,
                    _
                )) | None
            )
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
    fn consume(&mut self, token: Token) -> bool {
        if self.peek() == Some(&token) {
            self.advance();
            true
        } else {
            false
        }
    }
    fn arguments(&mut self, close: Token) -> Result<Vec<Spanned<Expr>>, Diagnostic> {
        let mut args = Vec::new();
        while self.peek() != Some(&close) && !self.at_end() {
            args.push(self.parse_expr(0)?);
            if !self.consume(Token::Comma) {
                break;
            }
        }
        self.expect(close, "closing delimiter")?;
        Ok(args)
    }
    fn parse_type(&mut self) -> Result<Type, Diagnostic> {
        let ty = self.parse_base_type()?;
        Ok(if self.consume(Token::Question) {
            Type::Optional(Box::new(ty))
        } else {
            ty
        })
    }
    /// A type without a trailing `?`, so that `~Category?` reads as an optional judgment.
    fn parse_base_type(&mut self) -> Result<Type, Diagnostic> {
        if self.consume(Token::Tilde) {
            return Ok(Type::Judged(Box::new(self.parse_base_type()?)));
        }
        if self.consume(Token::LParen) {
            let mut labels = vec![self.ident()?.node];
            while self.consume(Token::Pipe) {
                labels.push(self.ident()?.node);
            }
            self.expect(Token::RParen, "')' to close the answer union")?;
            return Ok(Type::Union(labels));
        }
        if self.consume(Token::Fn) {
            self.expect(Token::LParen, "'('")?;
            let mut params = Vec::new();
            while !matches!(self.peek(), Some(Token::RParen) | None) {
                params.push(self.parse_type()?);
                if !self.consume(Token::Comma) {
                    break;
                }
            }
            self.expect(Token::RParen, "')'")?;
            self.expect(Token::Arrow, "'->'")?;
            return Ok(Type::Function(params, Box::new(self.parse_type()?)));
        }
        let name = self.ident()?;
        Ok(match name.node.as_str() {
            "Int" => Type::Int,
            "Float" => Type::Float,
            "Duration" => Type::Duration,
            "Bool" => Type::Bool,
            "Str" => Type::Str,
            "Unit" => Type::Unit,
            "Json" => Type::Json,
            "List" | "Map" | "Result" | "Stream" => {
                self.expect(Token::Lt, "'<'")?;
                let first = self.parse_type()?;
                let ty = if name.node == "List" {
                    Type::List(Box::new(first))
                } else if name.node == "Stream" {
                    Type::Stream(Box::new(first))
                } else {
                    self.expect(Token::Comma, "','")?;
                    let second = self.parse_type()?;
                    if name.node == "Map" {
                        Type::Map(Box::new(first), Box::new(second))
                    } else {
                        Type::Result(Box::new(first), Box::new(second))
                    }
                };
                self.expect(Token::Gt, "'>'")?;
                ty
            }
            _ => Type::Named(name.node),
        })
    }
    fn parameters(&mut self, close: Token) -> Result<Vec<Parameter>, Diagnostic> {
        let mut params = Vec::new();
        while self.peek() != Some(&close) && !self.at_end() {
            let name = self.ident()?;
            self.expect(Token::Colon, "':'")?;
            params.push(Parameter {
                name,
                ty: self.parse_type()?,
            });
            if !self.consume(Token::Comma) {
                break;
            }
        }
        self.expect(close, "closing delimiter")?;
        Ok(params)
    }
    fn parse_function(&mut self) -> Result<Stmt, Diagnostic> {
        self.advance();
        let name = self.ident()?;
        self.expect(Token::LParen, "'('")?;
        let params = self.parameters(Token::RParen)?;
        let result = if self.consume(Token::Arrow) {
            self.parse_type()?
        } else {
            Type::Unit
        };
        Ok(Stmt::Function {
            name,
            params,
            result,
            body: self.parse_block()?,
        })
    }
    fn parse_judge(&mut self) -> Result<Stmt, Diagnostic> {
        self.advance();
        let name = self.ident()?;
        self.expect(Token::LParen, "'('")?;
        let params = self.parameters(Token::RParen)?;
        self.expect(Token::Arrow, "'->' and an answer type like ~(yes | no)")?;
        let start = self.position();
        let answer = self.parse_type()?;
        Ok(Stmt::Judge {
            name,
            params,
            answer: Spanned {
                node: answer,
                span: start..self.end(),
            },
        })
    }
    fn parse_policy(&mut self) -> Result<Stmt, Diagnostic> {
        self.advance();
        let name = self.ident()?;
        self.expect(Token::Assign, "'='")?;
        let value = match self.advance() {
            Some((Token::Float(node), span)) => Spanned { node, span },
            None => return Err(self.error("policy threshold")),
            Some((_, span)) => {
                return Err(Diagnostic::error(
                    "P003",
                    "policy threshold must be a number like 0.9",
                    Some(span),
                ))
            }
        };
        Ok(Stmt::Policy { name, value })
    }
    fn parse_struct(&mut self) -> Result<Stmt, Diagnostic> {
        self.advance();
        let name = self.ident()?;
        self.expect(Token::LBrace, "'{'")?;
        Ok(Stmt::Struct {
            name,
            fields: self.parameters(Token::RBrace)?,
        })
    }
    fn parse_enum(&mut self) -> Result<Stmt, Diagnostic> {
        self.advance();
        let name = self.ident()?;
        self.expect(Token::LBrace, "'{'")?;
        let mut variants = Vec::new();
        while !matches!(self.peek(), Some(Token::RBrace) | None) {
            let name = self.ident()?;
            let mut payload = Vec::new();
            if self.consume(Token::LParen) {
                while !matches!(self.peek(), Some(Token::RParen) | None) {
                    payload.push(self.parse_type()?);
                    if !self.consume(Token::Comma) {
                        break;
                    }
                }
                self.expect(Token::RParen, "')'")?;
            }
            variants.push(Variant { name, payload });
            if !self.consume(Token::Comma) {
                break;
            }
        }
        self.expect(Token::RBrace, "'}'")?;
        Ok(Stmt::Enum { name, variants })
    }
    fn parse_import(&mut self) -> Result<Stmt, Diagnostic> {
        self.advance();
        let mut module = self.ident()?;
        self.expect(Token::Dot, "'.'")?;
        while matches!(self.peek(), Some(Token::Ident(_))) {
            let part = self.ident()?;
            module.node.push('.');
            module.node.push_str(&part.node);
            module.span.end = part.span.end;
            self.expect(Token::Dot, "'.'")?;
        }
        self.expect(Token::LBrace, "'{'")?;
        let mut names = Vec::new();
        while !matches!(self.peek(), Some(Token::RBrace) | None) {
            names.push(self.ident()?);
            if !self.consume(Token::Comma) {
                break;
            }
        }
        self.expect(Token::RBrace, "'}'")?;
        Ok(Stmt::Import { module, names })
    }
    fn parse_match(&mut self) -> Result<Expr, Diagnostic> {
        let value = Box::new(self.parse_expr(0)?);
        self.expect(Token::LBrace, "'{'")?;
        let mut arms = Vec::new();
        while !matches!(self.peek(), Some(Token::RBrace) | None) {
            let start = self.position();
            let pattern = if self.consume(Token::True) {
                Pattern::Bool(true)
            } else if self.consume(Token::False) {
                Pattern::Bool(false)
            } else {
                let mut name = self.ident()?.node;
                while self.consume(Token::Dot) {
                    name.push('.');
                    name.push_str(&self.ident()?.node);
                }
                if name == "_" {
                    Pattern::Wildcard
                } else {
                    let mut bindings = Vec::new();
                    if self.consume(Token::LParen) {
                        while !matches!(self.peek(), Some(Token::RParen) | None) {
                            bindings.push(self.ident()?);
                            if !self.consume(Token::Comma) {
                                break;
                            }
                        }
                        self.expect(Token::RParen, "')'")?;
                    }
                    Pattern::Variant { name, bindings }
                }
            };
            let pattern = Spanned {
                node: pattern,
                span: start..self.end(),
            };
            self.expect(Token::Arrow, "'->'")?;
            arms.push(MatchArm {
                pattern,
                value: self.parse_expr(0)?,
            });
            self.consume(Token::Comma);
        }
        self.expect(Token::RBrace, "'}'")?;
        Ok(Expr::Match { value, arms })
    }
    /// `<T, ...>` directly followed by `(`, as in `replay<Reading>(path)`; otherwise the
    /// cursor is left where it was, and `<` is a comparison.
    fn parse_type_arguments(&mut self) -> Option<Vec<Type>> {
        if self.peek() != Some(&Token::Lt) {
            return None;
        }
        let start = self.cursor;
        self.advance();
        let mut types = vec![];
        while let Ok(t) = self.parse_type() {
            types.push(t);
            if !self.consume(Token::Comma) {
                break;
            }
        }
        if !types.is_empty() && self.consume(Token::Gt) && self.peek() == Some(&Token::LParen) {
            return Some(types);
        }
        self.cursor = start;
        None
    }
    /// `.top()` and `.p(label)` are the judged-value operations; other members are fields.
    fn parse_member(
        &mut self,
        object: Spanned<Expr>,
        field: Spanned<String>,
    ) -> Result<Expr, Diagnostic> {
        let object = Box::new(object);
        let call = self.peek() == Some(&Token::LParen);
        if call
            && field.node == "top"
            && matches!(self.tokens.get(self.cursor + 1), Some((Token::RParen, _)))
        {
            self.advance();
            self.advance();
            return Ok(Expr::Top(object));
        }
        if call && field.node == "p" {
            self.advance();
            if !matches!(self.peek(), Some(Token::Ident(_))) {
                return Err(self.error("answer label"));
            }
            let mut answer = self.ident()?;
            while self.consume(Token::Dot) {
                let part = self.ident()?;
                answer.node.push('.');
                answer.node.push_str(&part.node);
                answer.span.end = part.span.end;
            }
            self.expect(Token::RParen, "')'")?;
            return Ok(Expr::Probability {
                value: object,
                answer,
            });
        }
        Ok(Expr::Member { object, field })
    }
    fn parse_expr(&mut self, min_bp: u8) -> Result<Spanned<Expr>, Diagnostic> {
        let (token, span) = self.advance().ok_or_else(|| self.error("expression"))?;
        let start = span.start;
        let node = match token {
            Token::Int(n) => Expr::Int(n),
            Token::Float(n) => Expr::Float(n),
            Token::Duration(n) => Expr::Duration(n),
            Token::Str(s) => Expr::Str(s),
            Token::True => Expr::Bool(true),
            Token::False => Expr::Bool(false),
            Token::Ident(s) => match self.parse_type_arguments() {
                Some(types) => Expr::Generic {
                    callee: Box::new(Spanned {
                        node: Expr::Var(s),
                        span,
                    }),
                    types,
                },
                None => Expr::Var(s),
            },
            Token::LBracket => Expr::List(self.arguments(Token::RBracket)?),
            Token::LBrace => {
                let mut fields = Vec::new();
                while !matches!(self.peek(), Some(Token::RBrace) | None) {
                    let field = self.ident()?;
                    self.expect(Token::Colon, "':'")?;
                    fields.push((field, self.parse_expr(0)?));
                    if !self.consume(Token::Comma) {
                        break;
                    }
                }
                self.expect(Token::RBrace, "'}'")?;
                Expr::Record(fields)
            }
            Token::Pipe => {
                let mut params = Vec::new();
                while !matches!(self.peek(), Some(Token::Pipe) | None) {
                    params.push(self.ident()?);
                    if !self.consume(Token::Comma) {
                        break;
                    }
                }
                self.expect(Token::Pipe, "'|'")?;
                Expr::Closure {
                    params,
                    body: Box::new(self.parse_expr(0)?),
                }
            }
            Token::Match => self.parse_match()?,
            Token::Decide => {
                let subject = self.parse_expr(0)?;
                Expr::Decision(self.parse_decision(subject, |p| p.parse_expr(0))?)
            }
            Token::Minus | Token::Not => Expr::Unary {
                op: if token == Token::Minus {
                    UnOp::Neg
                } else {
                    UnOp::Not
                },
                expr: Box::new(self.parse_expr(13)?),
            },
            Token::LParen => {
                if self.consume(Token::RParen) {
                    Expr::Unit
                } else {
                    let expr = self.parse_expr(0)?;
                    self.expect(Token::RParen, "')'")?;
                    expr.node
                }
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
        loop {
            if min_bp <= 15 {
                let node = match self.peek() {
                    Some(Token::LParen) => {
                        self.advance();
                        Some(Expr::Call {
                            callee: Box::new(lhs.clone()),
                            args: self.arguments(Token::RParen)?,
                        })
                    }
                    Some(Token::Dot) => {
                        self.advance();
                        let field = self.ident()?;
                        Some(self.parse_member(lhs.clone(), field)?)
                    }
                    Some(Token::LBracket) => {
                        self.advance();
                        let index = self.parse_expr(0)?;
                        self.expect(Token::RBracket, "']'")?;
                        Some(Expr::Index {
                            object: Box::new(lhs.clone()),
                            index: Box::new(index),
                        })
                    }
                    Some(Token::Question) => {
                        self.advance();
                        Some(Expr::Try(Box::new(lhs.clone())))
                    }
                    _ => None,
                };
                if let Some(node) = node {
                    lhs = Spanned {
                        node,
                        span: start..self.end(),
                    };
                    continue;
                }
            }
            let Some((op, left, right)) = self.peek().and_then(infix) else {
                break;
            };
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
        let program = parse(include_str!("../examples/primes.sway")).unwrap();
        let Stmt::For { body: p, .. } = &program[0].node else {
            panic!("for")
        };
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
    #[test]
    fn judge_and_policy_declarations() {
        let p = parse(
            "judge g(o: Obj) -> ~(yes | no) judge c(o: Obj) -> ~Category? policy strict = 0.9",
        )
        .unwrap();
        let Stmt::Judge { answer, params, .. } = &p[0].node else {
            panic!("judge")
        };
        assert_eq!(params.len(), 1);
        assert_eq!(
            answer.node,
            Type::Judged(Box::new(Type::Union(vec!["yes".into(), "no".into()])))
        );
        assert_eq!(answer.span, 19..30);
        // `~` binds tighter than `?`: an optional judgment.
        let Stmt::Judge { answer, .. } = &p[1].node else {
            panic!("judge")
        };
        assert_eq!(
            answer.node,
            Type::Optional(Box::new(Type::Judged(Box::new(Type::Named(
                "Category".into()
            )))))
        );
        assert!(matches!(&p[2].node, Stmt::Policy { value, .. } if value.node == 0.9));
        for (src, code) in [
            ("policy p = 1", "P003"),
            ("policy p = -0.5", "P003"),
            ("policy p =", "P002"),
            ("judge q(x: Int)", "P002"),
            ("judge q(x: Int) ~(a | b)", "P001"),
            ("let t: (a | ) = 1", "P001"),
        ] {
            assert_eq!(parse(src).unwrap_err().code, code, "{src}");
        }
    }
    #[test]
    fn judged_decisions() {
        let src = "decide g(o) { yes (>= strict) -> go() any c (>= 0.9) -> put(c) unsure -> {} }";
        let p = parse(src).unwrap();
        let Stmt::Decision(d) = &p[0].node else {
            panic!("decision")
        };
        assert!(matches!(d.subject.node, Expr::Call { .. }));
        assert_eq!(d.choices.len(), 2);
        assert_eq!(d.choices[0].answer.node, Answer::Label("yes".into()));
        assert_eq!(
            d.choices[0].threshold.node,
            Threshold::Policy("strict".into())
        );
        assert_eq!(d.choices[1].answer.node, Answer::Any("c".into()));
        // An `any` arm's span is its binding's.
        assert_eq!(d.choices[1].answer.span, 42..43);
        assert!(d.unsure.is_some());
        // In expression position, arms are expressions and may be separated by commas.
        let p = parse("let bin = decide c(o) { any k (>= 0.9) -> bins[k], unsure -> bins.review }")
            .unwrap();
        let Stmt::Let { value, .. } = &p[0].node else {
            panic!("let")
        };
        let Expr::Decision(d) = &value.node else {
            panic!("decision expression")
        };
        assert!(matches!(d.choices[0].body.node, Expr::Index { .. }));
        assert!(matches!(
            d.unsure.as_deref(),
            Some(Spanned {
                node: Expr::Member { .. },
                ..
            })
        ));
        // `any` is only a keyword before a binding name.
        let p = parse("decide g(o) { any (>= 0.9) -> skip unsure -> skip }").unwrap();
        let Stmt::Decision(d) = &p[0].node else {
            panic!("decision")
        };
        assert_eq!(d.choices[0].answer.node, Answer::Label("any".into()));
        for (src, code) in [
            ("decide g(o) { yes (>= 1) -> skip }", "P003"),
            ("decide g(o) { yes (>= \"x\") -> skip }", "P003"),
            (
                "decide g(o) { unsure -> skip yes (>= 0.9) -> skip }",
                "P001",
            ),
            ("decide g(o) { yes (>= 0.9) -> skip", "P002"),
        ] {
            assert_eq!(parse(src).unwrap_err().code, code, "{src}");
        }
    }
    #[test]
    fn judged_value_operations() {
        let p = parse(
            "print(g.top()) print(g.p(yes)) print(g.p(Category.cup)) print(r.top) print(r.f())",
        )
        .unwrap();
        let exprs: Vec<_> = p
            .iter()
            .map(|s| match &s.node {
                Stmt::Print(e) => e.node.clone(),
                _ => panic!("print"),
            })
            .collect();
        assert!(matches!(exprs[0], Expr::Top(_)));
        assert!(matches!(&exprs[1], Expr::Probability { answer, .. } if answer.node == "yes"));
        assert!(
            matches!(&exprs[2], Expr::Probability { answer, .. } if answer.node == "Category.cup" && answer.span == (41..53))
        );
        assert!(matches!(exprs[3], Expr::Member { .. }));
        assert!(matches!(exprs[4], Expr::Call { .. }));
        assert_eq!(parse("print(g.p(1))").unwrap_err().code, "P001");
    }
}
