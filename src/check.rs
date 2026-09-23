use crate::{
    ast::*,
    diag::{Diagnostic, Severity},
};
use std::collections::HashSet;

pub fn check(program: &Program) -> Vec<Diagnostic> {
    let mut checker = Checker {
        scopes: vec![HashSet::new()],
        diagnostics: Vec::new(),
    };
    checker.statements(program);
    checker.diagnostics
}

/// All expressions in v0 are exact; reserved as the entry point for future tier checking.
pub fn expr_tier(_expr: &Expr) -> Tier {
    Tier::Exact
}

struct Checker {
    scopes: Vec<HashSet<String>>,
    diagnostics: Vec<Diagnostic>,
}
impl Checker {
    fn report(&mut self, code: &'static str, message: String, span: Span, help: String) {
        self.diagnostics.push(Diagnostic {
            code,
            message,
            span: Some(span),
            severity: if code == "W001" {
                Severity::Warning
            } else {
                Severity::Error
            },
            help: Some(help),
        });
    }
    fn variable(&mut self, name: &str, span: &Span) {
        if !self.scopes.iter().rev().any(|scope| scope.contains(name)) {
            self.report(
                "E004",
                format!("variable '{name}' is not declared"),
                span.clone(),
                "declare it with 'let'".into(),
            );
        }
    }
    fn expr(&mut self, expr: &Spanned<Expr>) {
        match &expr.node {
            Expr::Var(name) => self.variable(name, &expr.span),
            Expr::Unary { expr, .. } => self.expr(expr),
            Expr::Binary { lhs, rhs, .. } => {
                self.expr(lhs);
                self.expr(rhs);
            }
            _ => {}
        }
    }
    fn declare(&mut self, name: &str) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name.to_owned());
        }
    }
    fn block(&mut self, body: &Program, binding: Option<&str>) {
        self.scopes.push(HashSet::new());
        if let Some(name) = binding {
            self.declare(name);
        }
        self.statements(body);
        self.scopes.pop();
    }
    fn statements(&mut self, program: &Program) {
        for stmt in program {
            match &stmt.node {
                Stmt::Let { name, value } => {
                    self.expr(value);
                    self.declare(&name.node);
                }
                Stmt::Assign { name, value } => {
                    self.variable(&name.node, &name.span);
                    self.expr(value);
                }
                Stmt::Print(expr) => self.expr(expr),
                Stmt::For {
                    var,
                    start,
                    end,
                    body,
                } => {
                    self.expr(start);
                    self.expr(end);
                    self.block(body, Some(&var.node));
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.expr(cond);
                    self.block(then_body, None);
                    if let Some(body) = else_body {
                        self.block(body, None);
                    }
                }
                Stmt::Decide {
                    subject,
                    predicate,
                    arms,
                    unsure,
                } => {
                    self.expr(subject);
                    if unsure.is_none() {
                        self.report(
                            "E001",
                            "decide requires an unsure arm".into(),
                            stmt.span.start..predicate.span.end,
                            "add an 'unsure -> ...' arm".into(),
                        );
                    }
                    if matches!(
                        predicate.node.as_str(),
                        "prime" | "even" | "odd" | "positive" | "negative" | "zero"
                    ) {
                        self.report(
                            "W001",
                            format!("predicate '{}' can be computed exactly", predicate.node),
                            predicate.span.clone(),
                            format!(
                                "'{}' is computable; consider an exact 'if' instead",
                                predicate.node
                            ),
                        );
                    }
                    let mut answers = HashSet::new();
                    for arm in arms {
                        if !(arm.threshold.node > 0.0 && arm.threshold.node <= 1.0) {
                            self.report(
                                "E002",
                                "arm threshold must be in (0.0, 1.0]".into(),
                                arm.threshold.span.clone(),
                                "thresholds are probabilities between 0 and 1".into(),
                            );
                        }
                        if !answers.insert(&arm.answer.node) {
                            self.report(
                                "E003",
                                format!("duplicate answer '{}'", arm.answer.node),
                                arm.answer.span.clone(),
                                "each answer may appear once".into(),
                            );
                        }
                        self.block(&arm.body, None);
                    }
                    if let Some(body) = unsure {
                        self.block(body, None);
                    }
                }
                Stmt::Skip => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse;
    fn diagnostics(src: &str) -> Vec<Diagnostic> {
        check(&parse(src).unwrap())
    }
    #[test]
    fn missing_unsure() {
        let src = "decide 4 is p { yes (>= 0.9) -> skip }";
        let d = diagnostics(src);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].code, "E001");
        assert_eq!(d[0].span, Some(0..13));
    }
    #[test]
    fn bad_threshold() {
        for n in ["0.0", "1.5"] {
            let src = format!("decide 4 is p {{ yes (>= {n}) -> skip unsure -> skip }}");
            let d = diagnostics(&src);
            assert_eq!(d.len(), 1);
            assert_eq!(d[0].code, "E002");
            let start = src.find(n).unwrap();
            assert_eq!(d[0].span, Some(start..start + n.len()));
        }
        assert!(diagnostics("decide 4 is p { yes (>= 1.0) -> skip unsure -> skip }").is_empty());
    }
    #[test]
    fn duplicate_answer() {
        let src = "decide 4 is p { yes (>= 0.9) -> skip yes (>= 0.8) -> skip unsure -> skip }";
        let d = diagnostics(src);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].code, "E003");
        let start = src.rfind("yes").unwrap();
        assert_eq!(d[0].span, Some(start..start + 3));
    }
    #[test]
    fn undefined_variables() {
        for (src, span) in [("print(x)", 6..7), ("x = 1", 0..1), ("let x = x", 8..9)] {
            let d = diagnostics(src);
            assert_eq!(d.len(), 1);
            assert_eq!(d[0].code, "E004");
            assert_eq!(d[0].span, Some(span));
        }
        let d = diagnostics("print(x) print(y)");
        assert_eq!(d.len(), 2);
        assert!(d.iter().all(|d| d.code == "E004"));
    }
    #[test]
    fn computable_predicates() {
        for predicate in ["prime", "even", "odd", "positive", "negative", "zero"] {
            let src = format!("decide 4 is {predicate} {{ unsure -> skip }}");
            let d = diagnostics(&src);
            assert_eq!(d.len(), 1);
            assert_eq!(d[0].code, "W001");
            assert_eq!(d[0].severity, Severity::Warning);
            assert_eq!(d[0].span, Some(12..12 + predicate.len()));
        }
    }
    #[test]
    fn scope_walk() {
        assert!(diagnostics(
            "let x = 1 if true { let x = x + 1 x = 3 } for i in x..3 { print(i) } print(x)"
        )
        .is_empty());
        assert_eq!(
            diagnostics("if true { let x = 1 } else { print(x) } print(x)").len(),
            2
        );
        assert_eq!(diagnostics("for i in 0..1 {} print(i)")[0].code, "E004");
        assert_eq!(
            diagnostics("decide 1 is p { a (>= 0.9) -> let x = 1 unsure -> print(x) } print(x)")
                .len(),
            2
        );
        assert_eq!(diagnostics("for i in i..1 {}")[0].code, "E004");
        assert_eq!(expr_tier(&Expr::Int(1)), Tier::Exact);
    }
    #[test]
    fn primes_has_only_one_warning() {
        let d = diagnostics(include_str!("../examples/primes.sway"));
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].code, "W001");
    }
}
