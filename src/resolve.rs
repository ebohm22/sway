//! Lexical name resolution. Runtime accesses use (environment depth, slot), never name searches.
use crate::{ast::*, diag::Diagnostic};
use std::collections::HashMap;

pub const PRELUDE: &[&str] = &["Ok", "Err", "Some", "None", "stop"];
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slot {
    pub depth: usize,
    pub index: usize,
}
#[derive(Debug, Clone, Default)]
pub struct Resolution {
    pub references: HashMap<usize, Slot>,
    pub declarations: HashMap<usize, Slot>,
    pub diagnostics: Vec<Diagnostic>,
}
struct Scope {
    names: HashMap<String, usize>,
    next: usize,
}
struct Resolver {
    scopes: Vec<Scope>,
    result: Resolution,
}
pub fn resolve(program: &Program) -> Resolution {
    let mut resolver = Resolver {
        scopes: vec![],
        result: Resolution::default(),
    };
    resolver.push();
    for name in PRELUDE {
        resolver.declare_name(name, None);
    }
    resolver.statements(program);
    resolver.result
}
impl Resolver {
    fn push(&mut self) {
        self.scopes.push(Scope {
            names: HashMap::new(),
            next: 0,
        });
    }
    fn declare_name(&mut self, name: &str, span: Option<&Span>) {
        let depth = self.scopes.len() - 1;
        let scope = &mut self.scopes[depth];
        let index = scope.next;
        scope.next += 1;
        scope.names.insert(name.into(), index);
        if let Some(span) = span {
            self.result
                .declarations
                .insert(span.start, Slot { depth, index });
        }
    }
    fn declare(&mut self, name: &Spanned<String>) {
        self.declare_name(&name.node, Some(&name.span));
    }
    /// Record the slot of `name` at `span`; returns false when no scope declares it.
    fn lookup(&mut self, name: &str, span: &Span) -> bool {
        let slot = self
            .scopes
            .iter()
            .enumerate()
            .rev()
            .find_map(|(depth, scope)| {
                scope.names.get(name).map(|index| Slot {
                    depth,
                    index: *index,
                })
            });
        if let Some(slot) = slot {
            self.result.references.insert(span.start, slot);
        }
        slot.is_some()
    }
    fn reference(&mut self, name: &str, span: &Span) {
        if !self.lookup(name, span) {
            let mut d = Diagnostic::error(
                "E004",
                format!("variable '{name}' is not declared"),
                Some(span.clone()),
            );
            d.help = Some("declare it with 'let'".into());
            self.result.diagnostics.push(d);
        }
    }
    fn decision<B>(&mut self, decision: &Decision<B>, mut body: impl FnMut(&mut Self, &B)) {
        self.expr(&decision.subject);
        if let Some(within) = &decision.within {
            self.expr(within);
        }
        for choice in &decision.choices {
            for threshold in std::iter::once(&choice.threshold).chain(&choice.hold) {
                if let Threshold::Policy(name) = &threshold.node {
                    if !self.lookup(name, &threshold.span) {
                        let mut d = Diagnostic::error(
                            "E004",
                            format!("policy '{name}' is not declared"),
                            Some(threshold.span.clone()),
                        );
                        d.help = Some(format!("declare it with 'policy {name} = 0.9'"));
                        self.result.diagnostics.push(d);
                    }
                }
            }
            // The stability key is evaluated with the decide, outside the arm.
            if let Some(Stable { by: Some(key), .. }) = &choice.stable {
                self.expr(key);
            }
            self.push();
            if let Answer::Any(binding) = &choice.answer.node {
                self.declare_name(binding, Some(&choice.answer.span));
            }
            body(self, &choice.body);
            self.scopes.pop();
        }
        for arm in [&decision.unsure, &decision.late].into_iter().flatten() {
            self.push();
            body(self, arm);
            self.scopes.pop();
        }
    }
    fn block(&mut self, body: &Program, params: &[Spanned<String>]) {
        self.push();
        for param in params {
            self.declare(param);
        }
        self.statements(body);
        self.scopes.pop();
    }
    fn statements(&mut self, program: &Program) {
        for stmt in program {
            match &stmt.node {
                Stmt::Function { name, .. }
                | Stmt::Struct { name, .. }
                | Stmt::Enum { name, .. }
                | Stmt::Judge { name, .. }
                | Stmt::Policy { name, .. } => self.declare(name),
                _ => {}
            }
        }
        for stmt in program {
            match &stmt.node {
                Stmt::Let { name, value } | Stmt::TypedLet { name, value, .. } => {
                    self.expr(value);
                    self.declare(name);
                }
                Stmt::Assign { name, value } => {
                    self.reference(&name.node, &name.span);
                    self.expr(value);
                }
                Stmt::Print(expr) | Stmt::Expression(expr) => self.expr(expr),
                Stmt::For {
                    var,
                    start,
                    end,
                    body,
                } => {
                    self.expr(start);
                    self.expr(end);
                    self.block(body, std::slice::from_ref(var));
                }
                Stmt::Each {
                    var,
                    iterable,
                    body,
                } => {
                    self.expr(iterable);
                    self.block(body, std::slice::from_ref(var));
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.expr(cond);
                    self.block(then_body, &[]);
                    if let Some(body) = else_body {
                        self.block(body, &[]);
                    }
                }
                Stmt::While { cond, body } => {
                    self.expr(cond);
                    self.block(body, &[]);
                }
                Stmt::Decide {
                    subject,
                    arms,
                    unsure,
                    ..
                } => {
                    self.expr(subject);
                    for arm in arms {
                        self.block(&arm.body, &[]);
                    }
                    if let Some(body) = unsure {
                        self.block(body, &[]);
                    }
                }
                Stmt::Decision(decision) => {
                    self.decision(decision, |r, body| r.statements(body));
                }
                Stmt::Robot { body, .. } => self.block(body, &[]),
                Stmt::Every { period, body } => {
                    self.expr(period);
                    self.block(body, &[]);
                }
                Stmt::On {
                    stream,
                    binding,
                    body,
                    ..
                } => {
                    self.expr(stream);
                    self.block(body, std::slice::from_ref(binding));
                }
                Stmt::Function { params, body, .. } => self.block(
                    body,
                    &params.iter().map(|p| p.name.clone()).collect::<Vec<_>>(),
                ),
                Stmt::Return(Some(expr)) => self.expr(expr),
                Stmt::Import { names, .. } => {
                    for name in names {
                        self.declare(name);
                    }
                }
                Stmt::Module { body, .. } => {
                    let outer = std::mem::take(&mut self.scopes);
                    self.push();
                    for name in PRELUDE {
                        self.declare_name(name, None);
                    }
                    self.statements(body);
                    self.scopes = outer;
                }
                _ => {}
            }
        }
        // The interpreter reads an enum answer type's variants through this slot. Types are
        // visible in the whole block (like imports in the checker), so look them up last;
        // an unknown name is left to the type checker (T002).
        for stmt in program {
            if let Stmt::Judge { answer, .. } = &stmt.node {
                if let Type::Judged(inner) = &answer.node {
                    if let Type::Named(name) = inner.as_ref() {
                        self.lookup(name, &answer.span);
                    }
                }
            }
        }
    }
    fn expr(&mut self, expr: &Spanned<Expr>) {
        match &expr.node {
            Expr::Var(name) => self.reference(name, &expr.span),
            Expr::Unary { expr, .. }
            | Expr::Try(expr)
            | Expr::Top(expr)
            | Expr::Probability { value: expr, .. }
            | Expr::Generic { callee: expr, .. } => self.expr(expr),
            Expr::Decision(decision) => self.decision(decision, |r, body| r.expr(body)),
            Expr::Binary { lhs, rhs, .. } => {
                self.expr(lhs);
                self.expr(rhs);
            }
            Expr::Call { callee, args } => {
                self.expr(callee);
                for arg in args {
                    self.expr(arg);
                }
            }
            Expr::Member { object, .. } => self.expr(object),
            Expr::Index { object, index } => {
                self.expr(object);
                self.expr(index);
            }
            Expr::List(items) => {
                for item in items {
                    self.expr(item);
                }
            }
            Expr::Record(fields) => {
                for (_, value) in fields {
                    self.expr(value);
                }
            }
            Expr::Closure { params, body } => {
                self.push();
                for param in params {
                    self.declare(param);
                }
                self.expr(body);
                self.scopes.pop();
            }
            Expr::Match { value, arms } => {
                self.expr(value);
                for arm in arms {
                    self.push();
                    if let Pattern::Variant { bindings, .. } = &arm.pattern.node {
                        for binding in bindings {
                            self.declare(binding);
                        }
                    }
                    self.expr(&arm.value);
                    self.scopes.pop();
                }
            }
            _ => {}
        }
    }
}
