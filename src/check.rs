use crate::{
    ast::*,
    diag::{Diagnostic, Severity},
};
use std::collections::{HashMap, HashSet};

pub fn check(program: &Program) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    decisions(program, &mut diagnostics);
    policies(program, &mut diagnostics);
    let resolution = crate::resolve::resolve(program);
    diagnostics.extend(resolution.diagnostics.iter().cloned());
    diagnostics.extend(crate::types::check(program, &resolution));
    diagnostics
}

/// sway.toml sets policies and judges by name, and traces identify questions by judge
/// name, so each name may be declared in one module only. (Duplicates within one module are
/// the type checker's T009.)
fn policies(program: &Program, diagnostics: &mut Vec<Diagnostic>) {
    let mut modules: Vec<(&str, &Program)> = program
        .iter()
        .filter_map(|stmt| match &stmt.node {
            Stmt::Module { name, body } => Some((name.as_str(), body)),
            _ => None,
        })
        .collect();
    modules.push(("the entry file", program));
    let mut seen: HashMap<(&str, &str), &str> = HashMap::new();
    for (module, body) in modules {
        for stmt in body {
            let (kind, name) = match &stmt.node {
                Stmt::Policy { name, .. } => ("policy", name),
                Stmt::Judge { name, .. } => ("judge", name),
                _ => continue,
            };
            match seen.get(&(kind, name.node.as_str())) {
                Some(first) if *first != module => {
                    let mut d = Diagnostic::error(
                        "T009",
                        format!("{kind} '{}' is already declared in {first}", name.node),
                        Some(name.span.clone()),
                    );
                    d.help = Some(format!(
                        "{kind} names are project-wide so that sway.toml and traces can name them"
                    ));
                    diagnostics.push(d);
                }
                Some(_) => {}
                None => {
                    seen.insert((kind, &name.node), module);
                }
            }
        }
    }
}

pub fn expr_tier(_expr: &Expr) -> Tier {
    Tier::Exact
}
fn decisions(program: &Program, diagnostics: &mut Vec<Diagnostic>) {
    for stmt in program {
        match &stmt.node {
            Stmt::Decide {
                predicate,
                arms,
                unsure,
                ..
            } => {
                let mut report = |code, message: String, span, help: String| {
                    diagnostics.push(Diagnostic {
                        code,
                        message,
                        span: Some(span),
                        help: Some(help),
                        severity: if code == "W001" {
                            Severity::Warning
                        } else {
                            Severity::Error
                        },
                    })
                };
                if unsure.is_none() {
                    report(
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
                    report(
                        "W001",
                        format!("predicate '{}' can be computed exactly", predicate.node),
                        predicate.span.clone(),
                        format!(
                            "'{}' is computable; consider an exact 'if' instead",
                            predicate.node
                        ),
                    );
                }
                let mut names = HashSet::new();
                for arm in arms {
                    if !(arm.threshold.node > 0.0 && arm.threshold.node <= 1.0) {
                        report(
                            "E002",
                            "arm threshold must be in (0.0, 1.0]".into(),
                            arm.threshold.span.clone(),
                            "thresholds are probabilities between 0 and 1".into(),
                        );
                    }
                    if !names.insert(&arm.answer.node) {
                        report(
                            "E003",
                            format!("duplicate answer '{}'", arm.answer.node),
                            arm.answer.span.clone(),
                            "each answer may appear once".into(),
                        );
                    }
                }
                for arm in arms {
                    decisions(&arm.body, diagnostics);
                }
                if let Some(body) = unsure {
                    decisions(body, diagnostics);
                }
            }
            Stmt::For { body, .. }
            | Stmt::Each { body, .. }
            | Stmt::While { body, .. }
            | Stmt::Function { body, .. }
            | Stmt::Module { body, .. } => decisions(body, diagnostics),
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                decisions(then_body, diagnostics);
                if let Some(body) = else_body {
                    decisions(body, diagnostics);
                }
            }
            // Judged decisions are checked by the type checker; v0 ones may sit in their arms.
            Stmt::Decision(decision) => {
                for choice in &decision.choices {
                    decisions(&choice.body, diagnostics);
                }
                if let Some(body) = &decision.unsure {
                    decisions(body, diagnostics);
                }
            }
            _ => {}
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
