//! Bidirectional type checking over the slot-resolved syntax tree.
//!
//! Tiers are carried by types: `~T` is a judged value. A judged value may be bound, passed
//! and returned as `~T`, but leaves the judged tier only through `decide`, `.top()` or
//! `.p(answer)`. Exact values are accepted where judged ones are expected (certainty is a
//! judgment with probability 1).
use crate::{
    ast::*,
    diag::{Diagnostic, Severity},
    resolve::{Resolution, Slot, PRELUDE},
};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Clone)]
enum Definition {
    Struct(Vec<(String, Type)>),
    Enum(Vec<(String, Vec<Type>)>),
}
struct Checker<'a> {
    resolution: &'a Resolution,
    scopes: Vec<Vec<Type>>,
    aliases: Vec<HashMap<String, String>>,
    definitions: HashMap<String, Definition>,
    modules: HashMap<String, HashMap<String, Type>>,
    diagnostics: Vec<Diagnostic>,
    returns: Vec<Type>,
    loops: usize,
    /// `~T` annotations whose `T` was declared later in the same block; checked once
    /// every declaration of the block is registered.
    pending_answers: Vec<(Type, Span)>,
    /// Checking the statements directly inside a robot, where behaviors may be declared.
    robot: bool,
}
pub fn check(program: &Program, resolution: &Resolution) -> Vec<Diagnostic> {
    let mut c = Checker {
        resolution,
        scopes: vec![PRELUDE.iter().map(|n| Type::Native((*n).into())).collect()],
        aliases: vec![HashMap::new()],
        definitions: HashMap::new(),
        modules: HashMap::new(),
        diagnostics: vec![],
        returns: vec![],
        loops: 0,
        pending_answers: vec![],
        robot: false,
    };
    c.statements(program);
    c.diagnostics
}
const RESOLVE_HELP: &str = "resolve it first with decide, or read it with .p(answer) or .top()";
/// Replace every `~T` by `T`, to tell a tier mismatch from a plain type mismatch.
fn strip(t: &Type) -> Type {
    match t {
        Type::Judged(t) => strip(t),
        Type::List(t) => Type::List(Box::new(strip(t))),
        Type::Optional(t) => Type::Optional(Box::new(strip(t))),
        Type::Map(k, v) => Type::Map(Box::new(strip(k)), Box::new(strip(v))),
        Type::Result(t, e) => Type::Result(Box::new(strip(t)), Box::new(strip(e))),
        Type::Record(fields) => Type::Record(
            fields
                .iter()
                .map(|(name, t)| (name.clone(), strip(t)))
                .collect(),
        ),
        Type::Function(params, result) => {
            Type::Function(params.iter().map(strip).collect(), Box::new(strip(result)))
        }
        t => t.clone(),
    }
}
impl Checker<'_> {
    fn error(&mut self, code: &'static str, message: impl Into<String>, span: &Span) {
        self.diagnostics
            .push(Diagnostic::error(code, message, Some(span.clone())));
    }
    fn error_with_help(
        &mut self,
        code: &'static str,
        message: impl Into<String>,
        span: &Span,
        help: impl Into<String>,
    ) {
        let mut d = Diagnostic::error(code, message, Some(span.clone()));
        d.help = Some(help.into());
        self.diagnostics.push(d);
    }
    fn warning(&mut self, code: &'static str, message: &str, span: &Span, help: &str) {
        self.diagnostics.push(Diagnostic {
            code,
            message: message.into(),
            span: Some(span.clone()),
            severity: Severity::Warning,
            help: Some(help.into()),
        });
    }
    /// The answer labels of an answer type: an enum without payloads, or a union.
    fn answers(&self, t: &Type) -> Option<Vec<String>> {
        match t {
            Type::Union(labels) => Some(labels.clone()),
            Type::Named(name) => match self.definitions.get(name) {
                Some(Definition::Enum(variants)) if variants.iter().all(|(_, p)| p.is_empty()) => {
                    Some(variants.iter().map(|(n, _)| n.clone()).collect())
                }
                _ => None,
            },
            _ => None,
        }
    }
    fn check_answer_type(&mut self, t: &Type, span: &Span) {
        if !matches!(t, Type::Unknown) && self.answers(t).is_none() {
            self.error_with_help(
                "E015",
                format!("'~{t}' is not a judged type: {t} is not an answer type"),
                span,
                "answers are an enum whose variants carry no payload, or a union like (yes | no)",
            );
        }
    }
    /// Whether a value of this type holds a judged value anywhere inside it.
    fn contains_judged(&self, t: &Type) -> bool {
        self.contains_judged_in(t, &mut HashSet::new())
    }
    fn contains_judged_in(&self, t: &Type, seen: &mut HashSet<String>) -> bool {
        match t {
            Type::Judged(_) => true,
            Type::List(t) | Type::Optional(t) | Type::Stream(t) => self.contains_judged_in(t, seen),
            Type::Map(a, b) | Type::Result(a, b) => {
                self.contains_judged_in(a, seen) || self.contains_judged_in(b, seen)
            }
            Type::Record(fields) => fields.values().any(|t| self.contains_judged_in(t, seen)),
            Type::Function(_, result) => self.contains_judged_in(result, seen),
            Type::Named(name) if seen.insert(name.clone()) => match self.definitions.get(name) {
                Some(Definition::Struct(fields)) => {
                    fields.iter().any(|(_, t)| self.contains_judged_in(t, seen))
                }
                Some(Definition::Enum(variants)) => variants
                    .iter()
                    .any(|(_, p)| p.iter().any(|t| self.contains_judged_in(t, seen))),
                None => false,
            },
            _ => false,
        }
    }
    /// Judge arguments become the JSON question schema: exact data only.
    fn question_data(&self, t: &Type, seen: &mut HashSet<String>) -> bool {
        match t {
            Type::Int
            | Type::Float
            | Type::Bool
            | Type::Str
            | Type::Unit
            | Type::Json
            | Type::Duration
            | Type::Union(_)
            | Type::Unknown => true,
            Type::List(t) | Type::Optional(t) => self.question_data(t, seen),
            Type::Map(a, b) | Type::Result(a, b) => {
                self.question_data(a, seen) && self.question_data(b, seen)
            }
            Type::Record(fields) => fields.values().all(|t| self.question_data(t, seen)),
            Type::Named(name) => {
                !seen.insert(name.clone())
                    || match self.definitions.get(name) {
                        Some(Definition::Struct(fields)) => {
                            fields.iter().all(|(_, t)| self.question_data(t, seen))
                        }
                        Some(Definition::Enum(variants)) => variants
                            .iter()
                            .all(|(_, p)| p.iter().all(|t| self.question_data(t, seen))),
                        None => true,
                    }
            }
            _ => false,
        }
    }
    /// A judged value in a position that needs the value itself (condition, operand, ...).
    fn exact(&mut self, t: &Type, span: &Span, context: &str) -> bool {
        if matches!(t, Type::Judged(_)) {
            self.error_with_help(
                "E010",
                format!("judged value {t} cannot be used {context}"),
                span,
                RESOLVE_HELP,
            );
            return false;
        }
        true
    }
    /// Like `exact`, but also rejects judged values nested in lists, records, etc.
    fn free_of_judgments(&mut self, t: &Type, span: &Span, context: &str) -> bool {
        if self.contains_judged(t) {
            self.error_with_help(
                "E010",
                format!("{t} holds a judged value and cannot be used {context}"),
                span,
                RESOLVE_HELP,
            );
            return false;
        }
        true
    }
    fn put(&mut self, slot: Slot, ty: Type) {
        if let Some(scope) = self.scopes.get_mut(slot.depth) {
            scope.resize(scope.len().max(slot.index + 1), Type::Unknown);
            scope[slot.index] = ty;
        }
    }
    fn declare(&mut self, name: &Spanned<String>, ty: Type) {
        if let Some(slot) = self.resolution.declarations.get(&name.span.start) {
            self.put(*slot, ty);
        }
    }
    fn read(&self, span: &Span) -> Type {
        self.resolution
            .references
            .get(&span.start)
            .and_then(|slot| self.scopes.get(slot.depth).and_then(|s| s.get(slot.index)))
            .cloned()
            .unwrap_or(Type::Unknown)
    }
    fn push(&mut self) {
        self.scopes.push(vec![]);
        self.aliases.push(HashMap::new());
    }
    fn pop(&mut self) {
        self.scopes.pop();
        self.aliases.pop();
    }
    fn annotation(&mut self, ty: &Type, span: &Span) -> Type {
        match ty {
            Type::Named(name) => match self.aliases.iter().rev().find_map(|a| a.get(name)).cloned()
            {
                Some(name) => Type::Named(name),
                None => {
                    self.error("T002", format!("unknown type '{name}'"), span);
                    Type::Unknown
                }
            },
            Type::Function(params, result) => Type::Function(
                params.iter().map(|p| self.annotation(p, span)).collect(),
                Box::new(self.annotation(result, span)),
            ),
            Type::List(t) => Type::List(Box::new(self.annotation(t, span))),
            Type::Optional(t) => Type::Optional(Box::new(self.annotation(t, span))),
            Type::Stream(t) => Type::Stream(Box::new(self.annotation(t, span))),
            Type::Map(k, v) => {
                let k = self.annotation(k, span);
                let v = self.annotation(v, span);
                if !matches!(k, Type::Int | Type::Str | Type::Bool | Type::Unknown) {
                    self.error("T001", "map keys must be Int, Str, or Bool", span);
                }
                Type::Map(Box::new(k), Box::new(v))
            }
            Type::Result(t, e) => Type::Result(
                Box::new(self.annotation(t, span)),
                Box::new(self.annotation(e, span)),
            ),
            Type::Judged(inner) => {
                let inner = self.annotation(inner, span);
                match &inner {
                    // An enum declared later in this block is checked once it is registered.
                    Type::Named(name) if !self.definitions.contains_key(name) => {
                        self.pending_answers.push((inner.clone(), span.clone()))
                    }
                    _ => self.check_answer_type(&inner, span),
                }
                Type::Judged(Box::new(inner))
            }
            Type::Union(labels) => {
                let mut seen = HashSet::new();
                if let Some(label) = labels.iter().find(|l| !seen.insert(*l)) {
                    self.error("E015", format!("duplicate answer '{label}' in {ty}"), span);
                }
                ty.clone()
            }
            _ => ty.clone(),
        }
    }
    fn compatible(&self, expected: &Type, actual: &Type) -> bool {
        if expected == actual
            || matches!(expected, Type::Unknown)
            || matches!(actual, Type::Unknown)
        {
            return true;
        }
        match (expected, actual) {
            (Type::Float, Type::Int | Type::Policy) => true,
            (Type::Judged(a), Type::Judged(b)) => self.compatible(a, b),
            // Subsumption: an exact answer is a judgment that is certain.
            (Type::Judged(a), b) => self.compatible(a, b),
            (Type::Union(a), Type::Union(b)) => {
                a.len() == b.len() && a.iter().all(|label| b.contains(label))
            }
            (Type::List(a), Type::List(b)) | (Type::Optional(a), Type::Optional(b)) => {
                self.compatible(a, b)
            }
            (Type::Map(a, b), Type::Map(c, d)) | (Type::Result(a, b), Type::Result(c, d)) => {
                self.compatible(a, c) && self.compatible(b, d)
            }
            (Type::Function(a, b), Type::Function(c, d)) => {
                a.len() == c.len()
                    && a.iter().zip(c).all(|(x, y)| self.compatible(x, y))
                    && self.compatible(b, d)
            }
            (Type::Named(name), Type::Record(fields)) => match self.definitions.get(name) {
                Some(Definition::Struct(required)) => {
                    required.len() == fields.len()
                        && required
                            .iter()
                            .all(|(k, v)| fields.get(k).is_some_and(|t| self.compatible(v, t)))
                }
                _ => false,
            },
            (Type::Record(a), Type::Record(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .all(|(k, v)| b.get(k).is_some_and(|t| self.compatible(v, t)))
            }
            _ => false,
        }
    }
    fn require(&mut self, expected: &Type, actual: &Type, span: &Span) {
        self.require_as(expected, actual, span, "E010");
    }
    /// Report a mismatch. It is a tier error (`tier_code`) when the value is itself judged
    /// and nothing judged is expected, or when it would fit if it were exact.
    fn require_as(&mut self, expected: &Type, actual: &Type, span: &Span, tier_code: &'static str) {
        if self.compatible(expected, actual) {
            return;
        }
        let tier = (matches!(actual, Type::Judged(_)) && !self.contains_judged(expected))
            || self.compatible(expected, &strip(actual));
        if !tier {
            self.error("T001", format!("expected {expected}, found {actual}"), span);
        } else if tier_code == "E011" {
            let help = match actual {
                Type::Judged(_) => format!("declare the judgment in the signature: -> {actual}"),
                _ => format!("declare the judgment in the signature: -> {actual}, or decide first"),
            };
            self.error_with_help(
                "E011",
                format!(
                    "function returns judged {actual} but its signature promises exact {expected}"
                ),
                span,
                help,
            );
        } else {
            self.error_with_help(
                tier_code,
                format!("judged value {actual} used where exact {expected} is required"),
                span,
                RESOLVE_HELP,
            );
        }
    }
    /// `every` and `on` belong directly in a robot, whose scheduler runs them.
    fn behavior(&mut self, word: &str, span: &Span) {
        if !self.robot {
            self.error_with_help(
                "E020",
                format!("'{word}' must be declared directly inside a robot block"),
                span,
                "put it in robot Name { ... }, whose scheduler runs it until stop(reason)",
            );
        }
    }
    /// A tick or message handler: like a function body without a result, so `return` ends
    /// this run of it and loops outside it are out of reach.
    fn behavior_body(&mut self, body: &Program, bindings: Vec<(Spanned<String>, Type)>) {
        self.returns.push(Type::Unit);
        let loops = std::mem::replace(&mut self.loops, 0);
        self.block(body, bindings);
        self.loops = loops;
        self.returns.pop();
    }
    fn block(&mut self, body: &Program, bindings: Vec<(Spanned<String>, Type)>) {
        let robot = std::mem::replace(&mut self.robot, false);
        self.push();
        for (name, ty) in bindings {
            self.declare(&name, ty);
        }
        self.statements(body);
        self.pop();
        self.robot = robot;
    }
    fn statements(&mut self, program: &Program) {
        for stmt in program {
            if let Stmt::Module { name, body } = &stmt.node {
                self.module(name, body);
            }
        }
        // Type names and imports are available to all signatures in the module/block.
        let mut declared = HashSet::new();
        for stmt in program {
            match &stmt.node {
                Stmt::Struct { name, .. } | Stmt::Enum { name, .. } => {
                    let canonical = format!("{}@{}", name.node, name.span.start);
                    if let Some(aliases) = self.aliases.last_mut() {
                        aliases.insert(name.node.clone(), canonical);
                    }
                }
                Stmt::Import { module, names } => {
                    for name in names {
                        let ty = if crate::stdlib::is_module(&module.node)
                            && !self.modules.contains_key(&module.node)
                        {
                            if crate::stdlib::has(&module.node, &name.node) {
                                Type::Native(format!("{}.{}", module.node, name.node))
                            } else {
                                self.error(
                                    "M003",
                                    format!(
                                        "module '{}' has no export '{}'",
                                        module.node, name.node
                                    ),
                                    &name.span,
                                );
                                Type::Unknown
                            }
                        } else {
                            match self
                                .modules
                                .get(&module.node)
                                .and_then(|m| m.get(&name.node))
                                .cloned()
                            {
                                Some(t) => t,
                                None => {
                                    self.error(
                                        "M003",
                                        format!(
                                            "module '{}' has no export '{}'",
                                            module.node, name.node
                                        ),
                                        &name.span,
                                    );
                                    Type::Unknown
                                }
                            }
                        };
                        let canonical = match &ty {
                            Type::EnumNamespace(n) => Some(n.clone()),
                            Type::Function(_, result)
                                if matches!(result.as_ref(), Type::Named(_)) =>
                            {
                                if let Type::Named(n) = result.as_ref() {
                                    Some(n.clone())
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        if let Some(canonical) = canonical {
                            if let Some(aliases) = self.aliases.last_mut() {
                                aliases.insert(name.node.clone(), canonical);
                            }
                        }
                        self.declare(name, ty);
                    }
                }
                _ => {}
            }
        }
        for stmt in program {
            match &stmt.node {
                Stmt::Struct { name, fields } => {
                    let canonical = self.annotation(&Type::Named(name.node.clone()), &name.span);
                    let fields: Vec<_> = fields
                        .iter()
                        .map(|p| (p.name.node.clone(), self.annotation(&p.ty, &p.name.span)))
                        .collect();
                    if let Type::Named(key) = &canonical {
                        self.definitions
                            .insert(key.clone(), Definition::Struct(fields.clone()));
                    }
                    self.declare(
                        name,
                        Type::Function(
                            fields.into_iter().map(|(_, t)| t).collect(),
                            Box::new(canonical),
                        ),
                    );
                }
                Stmt::Enum { name, variants } => {
                    let canonical = self.annotation(&Type::Named(name.node.clone()), &name.span);
                    let variants: Vec<_> = variants
                        .iter()
                        .map(|v| {
                            (
                                v.name.node.clone(),
                                v.payload
                                    .iter()
                                    .map(|t| self.annotation(t, &v.name.span))
                                    .collect(),
                            )
                        })
                        .collect();
                    if let Type::Named(key) = canonical {
                        self.definitions
                            .insert(key.clone(), Definition::Enum(variants));
                        self.declare(name, Type::EnumNamespace(key));
                    }
                }
                Stmt::Function {
                    name,
                    params,
                    result,
                    ..
                } => {
                    let params = params
                        .iter()
                        .map(|p| self.annotation(&p.ty, &p.name.span))
                        .collect();
                    let result = self.annotation(result, &name.span);
                    self.declare(name, Type::Function(params, Box::new(result)));
                }
                Stmt::Judge {
                    name,
                    params,
                    answer,
                } => {
                    let params = params
                        .iter()
                        .map(|p| self.annotation(&p.ty, &p.name.span))
                        .collect();
                    // A missing `~` is reported in the body pass; callers still see a judgment.
                    let answer = match self.annotation(&answer.node, &answer.span) {
                        judged @ Type::Judged(_) => judged,
                        other => Type::Judged(Box::new(other)),
                    };
                    self.declare(name, Type::Function(params, Box::new(answer)));
                }
                Stmt::Policy { name, .. } => self.declare(name, Type::Policy),
                _ => {}
            }
            if let Stmt::Function { name, .. }
            | Stmt::Struct { name, .. }
            | Stmt::Enum { name, .. }
            | Stmt::Judge { name, .. }
            | Stmt::Policy { name, .. } = &stmt.node
            {
                if !declared.insert(name.node.clone()) {
                    self.error("T009", "duplicate declaration", &name.span);
                }
            }
        }
        for (t, span) in std::mem::take(&mut self.pending_answers) {
            self.check_answer_type(&t, &span);
        }
        for stmt in program {
            match &stmt.node {
                Stmt::Let { name, value } => {
                    let t = self.expr(value, None);
                    self.declare(name, t);
                }
                Stmt::TypedLet { name, ty, value } => {
                    let ty = self.annotation(ty, &name.span);
                    let actual = self.expr(value, Some(&ty));
                    self.require(&ty, &actual, &value.span);
                    self.declare(name, ty);
                }
                Stmt::Assign { name, value } => {
                    let ty = self.read(&name.span);
                    let actual = self.expr(value, Some(&ty));
                    self.require(&ty, &actual, &value.span);
                }
                Stmt::Print(expr) => {
                    self.expr(expr, None);
                }
                Stmt::Expression(expr) => {
                    let t = self.expr(expr, None);
                    if matches!(t, Type::Result(_, _)) {
                        self.error(
                            "T008",
                            "Result must be handled with match or '?'",
                            &expr.span,
                        );
                    } else if self.contains_judged(&t) {
                        self.error_with_help(
                            "E018",
                            format!("judged value {t} is discarded"),
                            &expr.span,
                            "bind it with let, or resolve it with decide",
                        );
                    }
                }
                Stmt::For {
                    var,
                    start,
                    end,
                    body,
                } => {
                    let a = self.expr(start, Some(&Type::Int));
                    let b = self.expr(end, Some(&Type::Int));
                    self.require(&Type::Int, &a, &start.span);
                    self.require(&Type::Int, &b, &end.span);
                    self.loops += 1;
                    self.block(body, vec![(var.clone(), Type::Int)]);
                    self.loops -= 1;
                }
                Stmt::Each {
                    var,
                    iterable,
                    body,
                } => {
                    let t = self.expr(iterable, None);
                    let element = match t {
                        Type::List(t) => *t,
                        Type::Unknown => Type::Unknown,
                        t => {
                            if self.exact(&t, &iterable.span, "as a loop iterable") {
                                self.error("T001", "for-in requires a List", &iterable.span);
                            }
                            Type::Unknown
                        }
                    };
                    self.loops += 1;
                    self.block(body, vec![(var.clone(), element)]);
                    self.loops -= 1;
                }
                Stmt::While { cond, body } => {
                    let t = self.expr(cond, Some(&Type::Bool));
                    if self.exact(&t, &cond.span, "as a condition") {
                        self.require(&Type::Bool, &t, &cond.span);
                    }
                    self.loops += 1;
                    self.block(body, vec![]);
                    self.loops -= 1;
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let t = self.expr(cond, Some(&Type::Bool));
                    if self.exact(&t, &cond.span, "as a condition") {
                        self.require(&Type::Bool, &t, &cond.span);
                    }
                    self.block(then_body, vec![]);
                    if let Some(body) = else_body {
                        self.block(body, vec![]);
                    }
                }
                Stmt::Function {
                    name,
                    params,
                    result,
                    body,
                } => {
                    let result = self.annotation(result, &name.span);
                    self.returns.push(result.clone());
                    let old_loops = std::mem::replace(&mut self.loops, 0);
                    let mut names = HashSet::new();
                    let bindings = params
                        .iter()
                        .map(|p| {
                            if !names.insert(&p.name.node) {
                                self.error("T009", "duplicate parameter", &p.name.span);
                            }
                            (p.name.clone(), self.annotation(&p.ty, &p.name.span))
                        })
                        .collect();
                    self.block(body, bindings);
                    self.loops = old_loops;
                    self.returns.pop();
                    if result != Type::Unit && !always_returns(body) {
                        self.error(
                            "T004",
                            "function can reach its end without returning a value",
                            &name.span,
                        );
                    }
                }
                Stmt::Return(expr) => {
                    if let Some(expected) = self.returns.last().cloned() {
                        let actual = expr
                            .as_ref()
                            .map_or(Type::Unit, |e| self.expr(e, Some(&expected)));
                        self.require_as(
                            &expected,
                            &actual,
                            expr.as_ref().map_or(&stmt.span, |e| &e.span),
                            "E011",
                        );
                    } else {
                        self.error("T004", "return is only valid inside a function", &stmt.span);
                    }
                }
                Stmt::Break | Stmt::Continue if self.loops == 0 => self.error(
                    "T005",
                    "break/continue is only valid inside a loop",
                    &stmt.span,
                ),
                Stmt::Decide {
                    subject,
                    arms,
                    unsure,
                    ..
                } => {
                    // The v0 subject is rendered as text for the judge: it must be exact.
                    let t = self.expr(subject, None);
                    self.free_of_judgments(
                        &t,
                        &subject.span,
                        "as a decide subject; decide the judged value itself",
                    );
                    for arm in arms {
                        self.block(&arm.body, vec![]);
                    }
                    if let Some(body) = unsure {
                        self.block(body, vec![]);
                    }
                }
                Stmt::Decision(decision) => {
                    let answer = self.decision(stmt.span.start, decision);
                    for choice in &decision.choices {
                        self.block(&choice.body, binding(choice, &answer));
                    }
                    for body in [&decision.unsure, &decision.late].into_iter().flatten() {
                        self.block(body, vec![]);
                    }
                }
                Stmt::Robot { body, .. } => {
                    // Behaviors are declared directly in the robot's body.
                    let outer = std::mem::replace(&mut self.robot, true);
                    self.push();
                    self.statements(body);
                    self.pop();
                    self.robot = outer;
                }
                Stmt::Every { period, body } => {
                    self.behavior("every", &stmt.span);
                    let t = self.expr(period, Some(&Type::Duration));
                    if self.exact(&t, &period.span, "as a period") {
                        self.require(&Type::Duration, &t, &period.span);
                    }
                    self.behavior_body(body, vec![]);
                }
                Stmt::On {
                    stream,
                    binding,
                    body,
                    ..
                } => {
                    self.behavior("on", &stmt.span);
                    let message = match self.expr(stream, None) {
                        Type::Stream(message) => *message,
                        Type::Unknown => Type::Unknown,
                        other => {
                            self.error(
                                "T001",
                                format!("on needs a Stream, found {other}"),
                                &stream.span,
                            );
                            Type::Unknown
                        }
                    };
                    self.behavior_body(body, vec![(binding.clone(), message)]);
                }
                Stmt::Judge {
                    name,
                    params,
                    answer,
                } => {
                    if !matches!(answer.node, Type::Judged(_)) {
                        self.error_with_help(
                            "E015",
                            format!("judge '{}' must answer with a judged type", name.node),
                            &answer.span,
                            "write the answer type as ~T, where T is an enum or a union like (yes | no)",
                        );
                    }
                    let mut names = HashSet::new();
                    for p in params {
                        if !names.insert(&p.name.node) {
                            self.error("T009", "duplicate parameter", &p.name.span);
                        }
                        let t = self.annotation(&p.ty, &p.name.span);
                        if !self.question_data(&t, &mut HashSet::new()) || self.contains_judged(&t)
                        {
                            self.error_with_help(
                                "E016",
                                format!("judge parameter '{}' has type {t}, which is not exact data", p.name.node),
                                &p.name.span,
                                "a judge sees only its parameters, sent as JSON; pass exact values, not judgments or functions",
                            );
                        }
                    }
                }
                Stmt::Policy { name, value } => {
                    if self.scopes.len() > 1 {
                        self.error_with_help(
                            "E014",
                            format!(
                                "policy '{}' must be declared at module top level",
                                name.node
                            ),
                            &name.span,
                            "policies are project-wide thresholds that sway.toml can override",
                        );
                    }
                    if !(value.node > 0.0 && value.node <= 1.0) {
                        self.error_with_help(
                            "E002",
                            "policy threshold must be in (0.0, 1.0]",
                            &value.span,
                            "thresholds are probabilities between 0 and 1",
                        );
                    }
                }
                Stmt::Struct { fields, .. } => {
                    let mut names = HashSet::new();
                    for field in fields {
                        if !names.insert(&field.name.node) {
                            self.error("T009", "duplicate record field", &field.name.span);
                        }
                    }
                }
                Stmt::Enum { variants, .. } => {
                    let mut names = HashSet::new();
                    for variant in variants {
                        if !names.insert(&variant.name.node) {
                            self.error("T009", "duplicate enum variant", &variant.name.span);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    /// Checks a judged decision's subject, answers, thresholds and unsure arm, and returns
    /// the exact answer type that `any` arms bind.
    fn decision<B>(&mut self, start: usize, decision: &Decision<B>) -> Type {
        let subject = self.expr(&decision.subject, None);
        let (answer, labels) = match &subject {
            Type::Judged(t) => (t.as_ref().clone(), self.answers(t)),
            Type::Unknown => (Type::Unknown, None),
            t => {
                self.error_with_help(
                    "E012",
                    format!("decide needs a judged value, found exact {t}"),
                    &decision.subject.span,
                    "branch on exact values with if or match",
                );
                (Type::Unknown, None)
            }
        };
        let mut seen = HashSet::new();
        for choice in &decision.choices {
            if let Answer::Label(label) = &choice.answer.node {
                if let Some(labels) = &labels {
                    if !labels.contains(label) {
                        self.error_with_help(
                            "E013",
                            format!("'{label}' is not an answer of {answer}"),
                            &choice.answer.span,
                            format!("the answers are: {}", labels.join(", ")),
                        );
                    }
                }
                if !seen.insert(label) {
                    self.error_with_help(
                        "E003",
                        format!("duplicate answer '{label}'"),
                        &choice.answer.span,
                        "each answer may appear once",
                    );
                }
            }
            self.threshold(&choice.threshold);
            if let Some(hold) = &choice.hold {
                self.threshold(hold);
                if let (Threshold::Value(h), Threshold::Value(t)) =
                    (&hold.node, &choice.threshold.node)
                {
                    if h > t {
                        self.error_with_help(
                            "E023",
                            format!("the hold threshold {h} is above the arm's threshold {t}"),
                            &hold.span,
                            "hysteresis switches on at the threshold and off below the lower hold",
                        );
                    }
                }
            }
            if let Some(stable) = &choice.stable {
                if stable.ticks.node < 1 {
                    self.error("E022", "stable needs at least 1 tick", &stable.ticks.span);
                }
                if let Some(key) = &stable.by {
                    let t = self.expr(key, None);
                    if self.free_of_judgments(&t, &key.span, "as a stability key")
                        && !self.question_data(&t, &mut HashSet::new())
                    {
                        self.error("T001", format!("{t} cannot be a stability key"), &key.span);
                    }
                }
            }
        }
        if decision.unsure.is_none() {
            self.error_with_help(
                "E001",
                "decide requires an unsure arm",
                &(start..decision.subject.span.end),
                "add an 'unsure -> ...' arm",
            );
        }
        match (&decision.within, &decision.late) {
            (Some(within), late) => {
                let t = self.expr(within, Some(&Type::Duration));
                if self.exact(&t, &within.span, "as a deadline") {
                    self.require(&Type::Duration, &t, &within.span);
                }
                if late.is_none() {
                    self.error_with_help(
                        "E021",
                        "a decide with a deadline needs a late arm",
                        &within.span,
                        "add 'late -> ...' for when the judgment misses the deadline",
                    );
                }
            }
            (None, Some(_)) => self.error_with_help(
                "E021",
                "a late arm needs a deadline",
                &(start..decision.subject.span.end),
                "add 'within <duration>' after the judged value",
            ),
            (None, None) => {}
        }
        answer
    }
    /// A literal threshold must be a probability; a named one must be a policy.
    fn threshold(&mut self, threshold: &Spanned<Threshold>) {
        match &threshold.node {
            Threshold::Value(v) if !(*v > 0.0 && *v <= 1.0) => self.error_with_help(
                "E002",
                "arm threshold must be in (0.0, 1.0]",
                &threshold.span,
                "thresholds are probabilities between 0 and 1",
            ),
            Threshold::Policy(name) => {
                let t = self.read(&threshold.span);
                if !matches!(t, Type::Policy | Type::Unknown) {
                    self.error_with_help(
                        "E014",
                        format!("threshold '{name}' is {t}, not a policy"),
                        &threshold.span,
                        "thresholds are numbers like 0.9 or names declared with 'policy name = 0.9'",
                    );
                }
            }
            Threshold::Value(_) => {}
        }
    }
    fn module(&mut self, name: &str, body: &Program) {
        let outer_scopes = std::mem::replace(
            &mut self.scopes,
            vec![PRELUDE.iter().map(|n| Type::Native((*n).into())).collect()],
        );
        let outer_aliases = std::mem::replace(&mut self.aliases, vec![HashMap::new()]);
        self.statements(body);
        let mut exports = HashMap::new();
        for stmt in body {
            if let Some(n) = export_name(&stmt.node) {
                if let Some(slot) = self.resolution.declarations.get(&n.span.start) {
                    if let Some(t) = self.scopes.get(slot.depth).and_then(|s| s.get(slot.index)) {
                        exports.insert(n.node.clone(), t.clone());
                    }
                }
            }
        }
        self.modules.insert(name.to_owned(), exports);
        self.scopes = outer_scopes;
        self.aliases = outer_aliases;
    }
    fn expr(&mut self, e: &Spanned<Expr>, expected: Option<&Type>) -> Type {
        match &e.node {
            Expr::Int(_) => Type::Int,
            Expr::Float(_) => Type::Float,
            Expr::Duration(_) => Type::Duration,
            Expr::Generic { callee, types } => {
                let types: Vec<Type> = types.iter().map(|t| self.annotation(t, &e.span)).collect();
                match self.expr(callee, None) {
                    Type::Native(name) if name == "stream.replay" => match types.as_slice() {
                        [t] => Type::Generic(name, vec![t.clone()]),
                        _ => {
                            self.error(
                                "T003",
                                "replay takes one message type: replay<T>(path)",
                                &e.span,
                            );
                            Type::Unknown
                        }
                    },
                    Type::Unknown => Type::Unknown,
                    other => {
                        self.error("T003", format!("{other} takes no type arguments"), &e.span);
                        Type::Unknown
                    }
                }
            }
            Expr::Bool(_) => Type::Bool,
            Expr::Str(_) => Type::Str,
            Expr::Unit => Type::Unit,
            Expr::Var(name) if name == "None" && matches!(self.read(&e.span), Type::Native(_)) => {
                Type::Optional(Box::new(Type::Unknown))
            }
            Expr::Var(_) => self.read(&e.span),
            Expr::Unary { op, expr } => {
                let t = self.expr(expr, None);
                let exact = self.exact(&t, &expr.span, "as an operand");
                match op {
                    UnOp::Not => {
                        if exact {
                            self.require(&Type::Bool, &t, &expr.span);
                        }
                        Type::Bool
                    }
                    UnOp::Neg if !exact => Type::Unknown,
                    UnOp::Neg if t == Type::Duration => Type::Duration,
                    UnOp::Neg => {
                        if !numeric(&t) {
                            self.error("T001", "negation requires a number", &e.span);
                        }
                        if t == Type::Policy {
                            Type::Float
                        } else {
                            t
                        }
                    }
                }
            }
            Expr::Binary { op, lhs, rhs } => {
                let a = self.expr(lhs, None);
                let b = self.expr(rhs, None);
                // Equality would inspect judgments nested in lists or records, too.
                let (exact_a, exact_b) = if matches!(op, BinOp::Eq | BinOp::Ne) {
                    (
                        self.free_of_judgments(&a, &lhs.span, "in a comparison"),
                        self.free_of_judgments(&b, &rhs.span, "in a comparison"),
                    )
                } else {
                    (
                        self.exact(&a, &lhs.span, "as an operand"),
                        self.exact(&b, &rhs.span, "as an operand"),
                    )
                };
                if !(exact_a && exact_b) {
                    return match op {
                        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem => {
                            Type::Unknown
                        }
                        _ => Type::Bool,
                    };
                }
                match op {
                    BinOp::And | BinOp::Or => {
                        self.require(&Type::Bool, &a, &lhs.span);
                        self.require(&Type::Bool, &b, &rhs.span);
                        Type::Bool
                    }
                    BinOp::Eq | BinOp::Ne => {
                        if !self.compatible(&a, &b) && !self.compatible(&b, &a) {
                            self.error("T001", "equality operands have different types", &e.span);
                        }
                        Type::Bool
                    }
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        let durations = a == Type::Duration && b == Type::Duration;
                        if !durations && (!numeric(&a) || !numeric(&b)) {
                            self.error(
                                "T001",
                                "comparison requires numbers or two durations",
                                &e.span,
                            );
                        }
                        Type::Bool
                    }
                    BinOp::Add if a == Type::Str && b == Type::Str => Type::Str,
                    _ if a == Type::Duration || b == Type::Duration => {
                        match duration_arithmetic(op, &a, &b) {
                            Some(t) => t,
                            None => {
                                self.error(
                                    "T001",
                                    format!("{a} and {b} cannot be combined with this operator"),
                                    &e.span,
                                );
                                Type::Unknown
                            }
                        }
                    }
                    _ => {
                        if !numeric(&a) || !numeric(&b) {
                            self.error(
                                "T001",
                                "arithmetic requires numbers (or two strings for '+')",
                                &e.span,
                            );
                            Type::Unknown
                        } else if [&a, &b]
                            .iter()
                            .any(|t| matches!(t, Type::Float | Type::Policy))
                        {
                            Type::Float
                        } else {
                            Type::Int
                        }
                    }
                }
            }
            Expr::List(items) => {
                let mut element = match expected {
                    Some(Type::List(t)) => t.as_ref().clone(),
                    _ => Type::Unknown,
                };
                for item in items {
                    let actual = self.expr(item, Some(&element));
                    if element == Type::Unknown {
                        element = actual;
                    } else {
                        self.require(&element, &actual, &item.span);
                    }
                }
                Type::List(Box::new(element))
            }
            Expr::Record(fields) => {
                let required = match expected {
                    Some(Type::Named(name)) => match self.definitions.get(name) {
                        Some(Definition::Struct(f)) => f.iter().cloned().collect(),
                        _ => BTreeMap::new(),
                    },
                    Some(Type::Record(f)) => f.clone(),
                    _ => BTreeMap::new(),
                };
                let mut types = BTreeMap::new();
                for (name, value) in fields {
                    let ty = self.expr(value, required.get(&name.node));
                    if types.insert(name.node.clone(), ty).is_some() {
                        self.error("T009", "duplicate record field", &name.span);
                    }
                }
                Type::Record(types)
            }
            Expr::Member { object, field } => {
                let t = self.expr(object, None);
                if !self.exact(&t, &object.span, "for field access") {
                    return Type::Unknown;
                }
                match &t {
                    Type::EnumNamespace(name) => match self.definitions.get(name).cloned() {
                        Some(Definition::Enum(variants)) => {
                            match variants.iter().find(|(n, _)| n == &field.node) {
                                Some((_, payload)) => {
                                    if payload.is_empty() {
                                        Type::Named(name.clone())
                                    } else {
                                        Type::Function(
                                            payload.clone(),
                                            Box::new(Type::Named(name.clone())),
                                        )
                                    }
                                }
                                None => {
                                    self.error("T007", "unknown enum variant", &field.span);
                                    Type::Unknown
                                }
                            }
                        }
                        _ => Type::Unknown,
                    },
                    Type::Named(name) => match self.definitions.get(name).cloned() {
                        Some(Definition::Struct(fields)) => {
                            match fields.into_iter().find(|(n, _)| n == &field.node) {
                                Some((_, t)) => t,
                                None => {
                                    self.error("T007", "unknown record field", &field.span);
                                    Type::Unknown
                                }
                            }
                        }
                        _ => {
                            self.error("T007", "type has no fields", &field.span);
                            Type::Unknown
                        }
                    },
                    Type::Record(fields) => match fields.get(&field.node) {
                        Some(t) => t.clone(),
                        None => {
                            self.error("T007", "unknown record field", &field.span);
                            Type::Unknown
                        }
                    },
                    Type::Unknown => Type::Unknown,
                    _ => {
                        self.error(
                            "T007",
                            "type has no fields; use imported standard-library functions",
                            &field.span,
                        );
                        Type::Unknown
                    }
                }
            }
            Expr::Index { object, index } => {
                let t = self.expr(object, None);
                let key = self.expr(index, None);
                let exact_object = self.exact(&t, &object.span, "as an indexed value");
                if !(self.exact(&key, &index.span, "as an index") && exact_object) {
                    return Type::Unknown;
                }
                let fields = match &t {
                    Type::Record(fields) => Some(fields.clone()),
                    Type::Named(name) => match self.definitions.get(name) {
                        Some(Definition::Struct(fields)) => Some(fields.iter().cloned().collect()),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(fields) = fields {
                    return self.answer_field(&fields, &key, &index.span);
                }
                match t {
                    Type::List(t) => {
                        self.require(&Type::Int, &key, &index.span);
                        *t
                    }
                    Type::Map(k, v) => {
                        self.require(&k, &key, &index.span);
                        *v
                    }
                    Type::Str => {
                        self.require(&Type::Int, &key, &index.span);
                        Type::Str
                    }
                    Type::Unknown => Type::Unknown,
                    _ => {
                        self.error(
                            "T001",
                            "indexing requires a list, map, or string",
                            &object.span,
                        );
                        Type::Unknown
                    }
                }
            }
            Expr::Call { callee, args } => {
                let t = self.expr(callee, None);
                match t {
                    Type::Native(name) => self.native_call(&name, args, expected, &e.span),
                    Type::Generic(name, types) => {
                        self.arguments(&[Type::Str], args, &e.span);
                        match (name.as_str(), types.as_slice()) {
                            ("stream.replay", [message]) => Type::Stream(Box::new(message.clone())),
                            _ => Type::Unknown,
                        }
                    }
                    Type::Function(params, result) => {
                        self.arguments(&params, args, &e.span);
                        *result
                    }
                    Type::Unknown => {
                        for arg in args {
                            self.expr(arg, None);
                        }
                        Type::Unknown
                    }
                    _ => {
                        self.error("T003", "value is not callable", &callee.span);
                        Type::Unknown
                    }
                }
            }
            Expr::Closure { params, body } => {
                let (types, result) = match expected {
                    Some(Type::Function(p, r)) if p.len() == params.len() => {
                        (p.clone(), Some(r.as_ref().clone()))
                    }
                    _ => (vec![Type::Unknown; params.len()], None),
                };
                if types.contains(&Type::Unknown) {
                    self.error(
                        "T010",
                        "closure parameter types require a contextual function type",
                        &e.span,
                    );
                }
                self.push();
                for (p, t) in params.iter().zip(&types) {
                    self.declare(p, t.clone());
                }
                let actual = self.expr(body, result.as_ref());
                // Once the body is checked against a known result type, the closure has
                // that type; an unknown one (list.map) is inferred from the body instead.
                let result = match result {
                    Some(r) if r != Type::Unknown => {
                        self.require(&r, &actual, &body.span);
                        r
                    }
                    _ => actual,
                };
                self.pop();
                Type::Function(types, Box::new(result))
            }
            Expr::Try(value) => {
                let t = self.expr(value, None);
                match t {
                    Type::Result(ok, err) => {
                        if let Some(result) = self.returns.last().cloned() {
                            if let Type::Result(_, e) = result {
                                self.require(&e, &err, &value.span);
                            } else {
                                self.error(
                                    "T008",
                                    "'?' requires a Result-returning function",
                                    &e.span,
                                );
                            }
                        }
                        // At module scope an Err becomes an uncaught-error diagnostic.
                        *ok
                    }
                    Type::Unknown => Type::Unknown,
                    _ => {
                        self.error("T008", "'?' requires a Result", &value.span);
                        Type::Unknown
                    }
                }
            }
            Expr::Match { value, arms } => {
                let t = self.expr(value, None);
                if !self.exact(
                    &t,
                    &value.span,
                    "as a match subject; branch on it with decide",
                ) {
                    let mut result = expected.cloned().unwrap_or(Type::Unknown);
                    for arm in arms {
                        self.push();
                        if let Pattern::Variant { bindings, .. } = &arm.pattern.node {
                            for binding in bindings {
                                self.declare(binding, Type::Unknown);
                            }
                        }
                        let actual = self.expr(&arm.value, Some(&result));
                        if result == Type::Unknown {
                            result = actual;
                        }
                        self.pop();
                    }
                    return result;
                }
                let variants = self.variants(&t);
                let mut seen = HashSet::new();
                let mut wildcard = false;
                let mut result = expected.cloned().unwrap_or(Type::Unknown);
                for arm in arms {
                    self.push();
                    match &arm.pattern.node {
                        Pattern::Wildcard => {
                            if wildcard {
                                self.error(
                                    "T006",
                                    "unreachable duplicate wildcard",
                                    &arm.pattern.span,
                                );
                            }
                            wildcard = true;
                        }
                        Pattern::Bool(b) => {
                            self.require(&Type::Bool, &t, &value.span);
                            if !seen.insert(b.to_string()) {
                                self.error("T006", "duplicate match arm", &arm.pattern.span);
                            }
                        }
                        Pattern::Variant { name, bindings } => {
                            let short = name.rsplit('.').next().unwrap_or(name);
                            if let Some((qualifier, _)) = name.rsplit_once('.') {
                                let matches_type = self
                                    .aliases
                                    .iter()
                                    .rev()
                                    .find_map(|a| a.get(qualifier))
                                    .is_some_and(|canonical| t == Type::Named(canonical.clone()));
                                if !matches_type {
                                    self.error(
                                        "T006",
                                        "pattern belongs to a different enum",
                                        &arm.pattern.span,
                                    );
                                }
                            }
                            if !seen.insert(short.to_owned()) {
                                self.error("T006", "duplicate match arm", &arm.pattern.span);
                            }
                            match variants.iter().find(|(n, _)| n == short) {
                                Some((_, payload)) => {
                                    if payload.len() != bindings.len() {
                                        self.error(
                                            "T006",
                                            "pattern has wrong payload arity",
                                            &arm.pattern.span,
                                        );
                                    }
                                    for (binding, ty) in bindings.iter().zip(payload) {
                                        self.declare(binding, ty.clone());
                                    }
                                }
                                None => self.error(
                                    "T006",
                                    format!("'{name}' is not a variant of {t}"),
                                    &arm.pattern.span,
                                ),
                            }
                        }
                    }
                    let actual = self.expr(&arm.value, Some(&result));
                    if result == Type::Unknown {
                        result = actual;
                    } else {
                        self.require(&result, &actual, &arm.value.span);
                    }
                    self.pop();
                }
                if !wildcard
                    && (variants.is_empty()
                        || variants.iter().any(|(name, _)| !seen.contains(name)))
                {
                    self.error(
                        "T006",
                        "non-exhaustive match; cover every variant or add '_'",
                        &e.span,
                    );
                }
                result
            }
            Expr::Decision(decision) => {
                let answer = self.decision(e.span.start, decision);
                let mut result = expected.cloned().unwrap_or(Type::Unknown);
                let bodies = decision
                    .choices
                    .iter()
                    .map(|c| (&c.body, binding(c, &answer)))
                    .chain(decision.unsure.iter().map(|u| (u.as_ref(), vec![])))
                    .chain(decision.late.iter().map(|l| (l.as_ref(), vec![])));
                for (body, bindings) in bodies {
                    self.push();
                    for (name, t) in bindings {
                        self.declare(&name, t);
                    }
                    let actual = self.expr(body, Some(&result));
                    if result == Type::Unknown {
                        result = actual;
                    } else {
                        self.require(&result, &actual, &body.span);
                    }
                    self.pop();
                }
                result
            }
            Expr::Top(value) => match self.expr(value, None) {
                Type::Judged(answer) => {
                    self.warning(
                        "W010",
                        "'.top()' takes the most likely answer and discards its uncertainty",
                        &e.span,
                        "prefer decide, whose unsure arm handles low confidence",
                    );
                    *answer
                }
                Type::Unknown => Type::Unknown,
                t => {
                    self.error_with_help(
                        "E017",
                        format!("'.top()' needs a judged value, found exact {t}"),
                        &value.span,
                        "only judged values (~T) have answers to rank",
                    );
                    Type::Unknown
                }
            },
            Expr::Probability { value, answer } => {
                match self.expr(value, None) {
                    Type::Judged(answers) => {
                        let (qualifier, label) = match answer.node.rsplit_once('.') {
                            Some((q, l)) => (Some(q), l),
                            None => (None, answer.node.as_str()),
                        };
                        let qualified = qualifier.is_none_or(|q| {
                            self.aliases
                                .iter()
                                .rev()
                                .find_map(|a| a.get(q))
                                .is_some_and(|c| *answers == Type::Named(c.clone()))
                        });
                        if let Some(labels) = self.answers(&answers) {
                            if !qualified || !labels.iter().any(|l| l == label) {
                                self.error_with_help(
                                    "E013",
                                    format!("'{}' is not an answer of {answers}", answer.node),
                                    &answer.span,
                                    format!("the answers are: {}", labels.join(", ")),
                                );
                            }
                        }
                    }
                    Type::Unknown => {}
                    t => self.error_with_help(
                        "E017",
                        format!(
                            "'.p({})' needs a judged value, found exact {t}",
                            answer.node
                        ),
                        &value.span,
                        "only judged values (~T) carry probabilities",
                    ),
                }
                Type::Float
            }
        }
    }
    /// `record[answer]`: a record with one field per answer label, all of one type, can be
    /// indexed by a value of that answer type (e.g. bins[c] for c: Category).
    fn answer_field(&mut self, fields: &BTreeMap<String, Type>, key: &Type, span: &Span) -> Type {
        if matches!(key, Type::Unknown) {
            return Type::Unknown;
        }
        let Some(labels) = self.answers(key) else {
            self.error(
                "T001",
                format!("records are indexed by enum or answer values, found {key}"),
                span,
            );
            return Type::Unknown;
        };
        let mut result = Type::Unknown;
        for label in &labels {
            let Some(field) = fields.get(label) else {
                self.error(
                    "T007",
                    format!("record has no field '{label}' for every value of {key}"),
                    span,
                );
                return Type::Unknown;
            };
            if result == Type::Unknown {
                result = field.clone();
            } else if !self.compatible(&result, field) {
                self.error(
                    "T001",
                    format!("fields indexed by {key} have different types: {result} and {field}"),
                    span,
                );
                return Type::Unknown;
            }
        }
        result
    }
    fn arguments(&mut self, params: &[Type], args: &[Spanned<Expr>], span: &Span) {
        if params.len() != args.len() {
            self.error(
                "T003",
                format!("expected {} arguments, found {}", params.len(), args.len()),
                span,
            );
        }
        for (i, arg) in args.iter().enumerate() {
            let expected = params.get(i);
            let actual = self.expr(arg, expected);
            if let Some(t) = expected {
                self.require(t, &actual, &arg.span);
            }
        }
    }
    fn variants(&self, t: &Type) -> Vec<(String, Vec<Type>)> {
        match t {
            Type::Bool => vec![("true".into(), vec![]), ("false".into(), vec![])],
            Type::Optional(t) => vec![("Some".into(), vec![*t.clone()]), ("None".into(), vec![])],
            Type::Result(t, e) => vec![
                ("Ok".into(), vec![*t.clone()]),
                ("Err".into(), vec![*e.clone()]),
            ],
            Type::Named(n) => match self.definitions.get(n) {
                Some(Definition::Enum(v)) => v.clone(),
                _ => vec![],
            },
            _ => vec![],
        }
    }
    fn native_call(
        &mut self,
        name: &str,
        args: &[Spanned<Expr>],
        expected: Option<&Type>,
        span: &Span,
    ) -> Type {
        use Type::*;
        let unknown = Unknown;
        match name {
            "Ok" | "Err" | "Some" => {
                let inner = match (name, expected) {
                    ("Ok", Some(Result(t, _))) | ("Some", Some(Optional(t))) => t.as_ref(),
                    ("Err", Some(Result(_, e))) => e.as_ref(),
                    _ => &unknown,
                };
                if args.len() != 1 {
                    self.error("T003", "expected 1 argument", span);
                }
                let actual = args
                    .first()
                    .map(|a| self.expr(a, Some(inner)))
                    .unwrap_or(Unknown);
                self.require(inner, &actual, args.first().map_or(span, |a| &a.span));
                // After a reported mismatch, keep the expected type so it is not reported again.
                let actual = if *inner == Unknown {
                    actual
                } else {
                    inner.clone()
                };
                match name {
                    "Ok" => Result(Box::new(actual), Box::new(Unknown)),
                    "Err" => Result(Box::new(Unknown), Box::new(actual)),
                    _ => Optional(Box::new(actual)),
                }
            }
            "stop" => {
                self.arguments(&[Str], args, span);
                Unit
            }
            "time.now" => {
                self.arguments(&[], args, span);
                Duration
            }
            "time.seconds" | "time.millis" => {
                self.arguments(&[Duration], args, span);
                Float
            }
            "stream.replay" => {
                self.arguments(&[Str], args, span);
                match expected {
                    Some(Stream(message)) => Stream(message.clone()),
                    _ => {
                        self.error(
                            "T010",
                            "replay needs a message type: replay<T>(path) or a Stream<T> annotation",
                            span,
                        );
                        Unknown
                    }
                }
            }
            // Text conversion would let a judgment escape as an exact string.
            "str.from" | "json.stringify" => {
                if args.len() != 1 {
                    self.error(
                        "T003",
                        format!("expected 1 arguments, found {}", args.len()),
                        span,
                    );
                }
                for arg in args {
                    let t = self.expr(arg, None);
                    self.free_of_judgments(&t, &arg.span, "as text");
                }
                Str
            }
            "str.len" => {
                self.arguments(&[Str], args, span);
                Int
            }
            "str.trim" | "str.lower" | "str.upper" => {
                self.arguments(&[Str], args, span);
                Str
            }
            "str.contains" | "str.starts_with" => {
                self.arguments(&[Str, Str], args, span);
                Bool
            }
            "str.split" => {
                self.arguments(&[Str, Str], args, span);
                List(Box::new(Str))
            }
            "str.join" => {
                self.arguments(&[List(Box::new(Str)), Str], args, span);
                Str
            }
            "str.int" => {
                self.arguments(&[Str], args, span);
                Result(Box::new(Int), Box::new(Str))
            }
            "math.abs" => {
                self.arguments(&[Float], args, span);
                args.first().map(|a| self.expr(a, None)).unwrap_or(Unknown)
            }
            "math.min" | "math.max" => {
                self.arguments(&[Float, Float], args, span);
                let ts: Vec<_> = args.iter().map(|a| self.expr(a, None)).collect();
                if ts.contains(&Float) {
                    Float
                } else {
                    Int
                }
            }
            "math.sqrt" | "math.floor" | "math.ceil" => {
                self.arguments(&[Float], args, span);
                Float
            }
            "io.read" => {
                self.arguments(&[Str], args, span);
                Result(Box::new(Str), Box::new(Str))
            }
            "io.write" => {
                self.arguments(&[Str, Str], args, span);
                Result(Box::new(Unit), Box::new(Str))
            }
            "json.parse" => {
                self.arguments(&[Str], args, span);
                Result(Box::new(Json), Box::new(Str))
            }
            "json.get" => {
                self.arguments(&[Json, Str], args, span);
                Result(Box::new(Json), Box::new(Str))
            }
            "json.array" => {
                self.arguments(&[Json], args, span);
                Result(Box::new(List(Box::new(Json))), Box::new(Str))
            }
            "json.str" | "json.int" | "json.float" | "json.bool" => {
                self.arguments(&[Json], args, span);
                let t = match name {
                    "json.str" => Str,
                    "json.int" => Int,
                    "json.float" => Float,
                    _ => Bool,
                };
                Result(Box::new(t), Box::new(Str))
            }
            "list.len" | "list.is_empty" => {
                self.arguments(&[List(Box::new(Unknown))], args, span);
                if name == "list.len" {
                    Int
                } else {
                    Bool
                }
            }
            "list.push" | "list.get" | "list.map" | "list.filter" | "list.max_by" => {
                if args.len() != 2 {
                    self.error("T003", "expected 2 arguments", span);
                    return Unknown;
                }
                let t = self.expr(&args[0], None);
                let List(element) = t else {
                    self.error("T001", "expected List", &args[0].span);
                    return Unknown;
                };
                match name {
                    "list.push" => {
                        let actual = self.expr(&args[1], Some(&element));
                        self.require(&element, &actual, &args[1].span);
                        List(element)
                    }
                    "list.get" => {
                        let actual = self.expr(&args[1], Some(&Int));
                        self.require(&Int, &actual, &args[1].span);
                        Optional(element)
                    }
                    _ => {
                        let result = if name == "list.filter" { Bool } else { Unknown };
                        let signature = Function(vec![*element.clone()], Box::new(result));
                        let actual = self.expr(&args[1], Some(&signature));
                        self.require(&signature, &actual, &args[1].span);
                        if name == "list.filter" {
                            List(element)
                        } else if name == "list.max_by" {
                            if let Function(_, r) = actual {
                                if !numeric(&r) {
                                    self.error("T001", "max_by key must be numeric", &args[1].span);
                                }
                            }
                            Optional(element)
                        } else {
                            match actual {
                                Function(_, r) => List(r),
                                _ => Unknown,
                            }
                        }
                    }
                }
            }
            "map.new" => {
                self.arguments(&[], args, span);
                match expected {
                    Some(Map(k, v)) => Map(k.clone(), v.clone()),
                    _ => {
                        self.error("T010", "map.new requires a Map<K, V> annotation", span);
                        Map(Box::new(Unknown), Box::new(Unknown))
                    }
                }
            }
            "map.len" | "map.get" | "map.insert" | "map.contains" | "map.keys" => {
                let arity = match name {
                    "map.insert" => 3,
                    "map.len" | "map.keys" => 1,
                    _ => 2,
                };
                if args.len() != arity {
                    self.error("T003", format!("expected {arity} arguments"), span);
                    return Unknown;
                }
                let t = self.expr(&args[0], None);
                let Map(k, v) = t else {
                    self.error("T001", "expected Map", &args[0].span);
                    return Unknown;
                };
                if let Some(a) = args.get(1) {
                    let actual = self.expr(a, Some(&k));
                    self.require(&k, &actual, &a.span);
                }
                if let Some(a) = args.get(2) {
                    let actual = self.expr(a, Some(&v));
                    self.require(&v, &actual, &a.span);
                }
                match name {
                    "map.len" => Int,
                    "map.keys" => List(k),
                    "map.get" => Optional(v),
                    "map.contains" => Bool,
                    _ => Map(k, v),
                }
            }
            _ => {
                self.error("T003", format!("'{name}' is not callable"), span);
                Unknown
            }
        }
    }
}
fn numeric(t: &Type) -> bool {
    matches!(t, Type::Int | Type::Float | Type::Policy | Type::Unknown)
}
/// Durations add and subtract, scale by numbers, and divide into a ratio.
fn duration_arithmetic(op: &BinOp, a: &Type, b: &Type) -> Option<Type> {
    use Type::{Duration, Float, Unknown};
    let number = |t: &Type| matches!(t, Type::Int | Float | Type::Policy | Unknown);
    match (op, a, b) {
        (BinOp::Add | BinOp::Sub | BinOp::Rem, Duration | Unknown, Duration | Unknown) => {
            Some(Duration)
        }
        (BinOp::Mul, Duration, n) | (BinOp::Mul, n, Duration) if number(n) => Some(Duration),
        (BinOp::Div, Duration, Duration) => Some(Float),
        (BinOp::Div, Duration, n) if number(n) => Some(Duration),
        _ => None,
    }
}
/// An `any` arm binds the decided answer, an exact value of the answer type.
fn binding<B>(choice: &Choice<B>, answer: &Type) -> Vec<(Spanned<String>, Type)> {
    match &choice.answer.node {
        Answer::Any(name) => vec![(
            Spanned {
                node: name.clone(),
                span: choice.answer.span.clone(),
            },
            answer.clone(),
        )],
        Answer::Label(_) => vec![],
    }
}
fn always_returns(body: &Program) -> bool {
    body.iter().any(|s| match &s.node {
        Stmt::Return(_) => true,
        Stmt::If {
            then_body,
            else_body: Some(other),
            ..
        } => always_returns(then_body) && always_returns(other),
        Stmt::Decide {
            arms,
            unsure: Some(unsure),
            ..
        } => arms.iter().all(|a| always_returns(&a.body)) && always_returns(unsure),
        Stmt::Decision(Decision {
            choices,
            unsure: Some(unsure),
            ..
        }) => choices.iter().all(|c| always_returns(&c.body)) && always_returns(unsure),
        _ => false,
    })
}
pub fn export_name(stmt: &Stmt) -> Option<&Spanned<String>> {
    match stmt {
        Stmt::Let { name, .. }
        | Stmt::TypedLet { name, .. }
        | Stmt::Function { name, .. }
        | Stmt::Struct { name, .. }
        | Stmt::Enum { name, .. }
        | Stmt::Judge { name, .. }
        | Stmt::Policy { name, .. } => Some(name),
        _ => None,
    }
}
