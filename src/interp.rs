use crate::{ast::*, diag::Diagnostic, runtime::Judge};
use std::{collections::HashMap, fmt, io::Write};

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
}
impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(v) => write!(f, "{v}"),
            Self::Float(v) => write!(f, "{v}"),
            Self::Bool(v) => write!(f, "{v}"),
            Self::Str(v) => write!(f, "{v}"),
        }
    }
}
pub struct Interpreter<'a, J: Judge, W: Write> {
    judge: &'a J,
    out: W,
    trace: Option<Box<dyn Write + 'a>>,
    scopes: Vec<HashMap<String, Value>>,
    line_starts: Vec<usize>,
}
impl<'a, J: Judge, W: Write> Interpreter<'a, J, W> {
    pub fn new(judge: &'a J, out: W) -> Self {
        Self {
            judge,
            out,
            trace: None,
            scopes: vec![HashMap::new()],
            line_starts: vec![0],
        }
    }
    pub fn with_trace(mut self, trace: Box<dyn Write + 'a>) -> Self {
        self.trace = Some(trace);
        self
    }
    /// Supply the parsed source for accurate 1-based trace lines. Without source, lines default to 1.
    pub fn with_source(mut self, src: &str) -> Self {
        self.line_starts = std::iter::once(0)
            .chain(
                src.bytes()
                    .enumerate()
                    .filter_map(|(i, b)| (b == b'\n').then_some(i + 1)),
            )
            .collect();
        self
    }
    pub fn run(&mut self, program: &Program) -> Result<(), Diagnostic> {
        let result = self.statements(program);
        let flush = self
            .out
            .flush()
            .map_err(|e| Diagnostic::error("IO01", format!("cannot flush stdout: {e}"), None));
        result.and(flush)
    }
    fn statements(&mut self, program: &Program) -> Result<(), Diagnostic> {
        for stmt in program {
            self.statement(stmt)?;
        }
        Ok(())
    }
    fn block(&mut self, body: &Program, binding: Option<(&str, Value)>) -> Result<(), Diagnostic> {
        let mut scope = HashMap::new();
        if let Some((name, value)) = binding {
            scope.insert(name.to_owned(), value);
        }
        self.scopes.push(scope);
        let result = self.statements(body);
        self.scopes.pop();
        result
    }
    fn statement(&mut self, stmt: &Spanned<Stmt>) -> Result<(), Diagnostic> {
        match &stmt.node {
            Stmt::Let { name, value } => {
                let value = self.eval(value)?;
                if let Some(scope) = self.scopes.last_mut() {
                    scope.insert(name.node.clone(), value);
                }
            }
            Stmt::Assign { name, value } => {
                let value = self.eval(value)?;
                let binding = self
                    .scopes
                    .iter_mut()
                    .rev()
                    .find_map(|scope| scope.get_mut(&name.node))
                    .ok_or_else(|| undefined(&name.node, &name.span))?;
                *binding = value;
            }
            Stmt::Print(expr) => {
                let value = self.eval(expr)?;
                writeln!(self.out, "{value}").map_err(|e| {
                    Diagnostic::error(
                        "IO01",
                        format!("cannot write stdout: {e}"),
                        Some(stmt.span.clone()),
                    )
                })?;
            }
            Stmt::For {
                var,
                start,
                end,
                body,
            } => {
                let a = self.eval(start)?;
                let b = self.eval(end)?;
                let Value::Int(a) = a else {
                    return Err(mismatch(&start.span));
                };
                let Value::Int(b) = b else {
                    return Err(mismatch(&end.span));
                };
                for i in a..b {
                    self.block(body, Some((&var.node, Value::Int(i))))?;
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => match self.eval(cond)? {
                Value::Bool(true) => self.block(then_body, None)?,
                Value::Bool(false) => {
                    if let Some(body) = else_body {
                        self.block(body, None)?;
                    }
                }
                _ => return Err(mismatch(&cond.span)),
            },
            Stmt::Decide {
                subject,
                predicate,
                arms,
                unsure,
            } => {
                let subject = self.eval(subject)?.to_string();
                let answers: Vec<&str> = arms.iter().map(|arm| arm.answer.node.as_str()).collect();
                let distribution = self.judge.judge(&subject, &predicate.node, &answers);
                let selected = arms
                    .iter()
                    .find(|arm| distribution.p(&arm.answer.node) >= arm.threshold.node);
                let chosen = selected.map_or("unsure", |arm| arm.answer.node.as_str());
                if let Some(trace) = &mut self.trace {
                    let record = serde_json::json!({
                        "line": self.line_starts.partition_point(|start| *start <= stmt.span.start),
                        "subject": subject, "predicate": predicate.node, "answers": answers,
                        "distribution": distribution, "chosen": chosen,
                    });
                    let error = |e: String| {
                        Diagnostic::error(
                            "IO01",
                            format!("cannot write trace: {e}"),
                            Some(stmt.span.clone()),
                        )
                    };
                    serde_json::to_writer(&mut *trace, &record)
                        .map_err(|e| error(e.to_string()))?;
                    trace
                        .write_all(b"\n")
                        .and_then(|()| trace.flush())
                        .map_err(|e| error(e.to_string()))?;
                }
                if let Some(arm) = selected {
                    self.block(&arm.body, None)?;
                } else if let Some(body) = unsure {
                    self.block(body, None)?;
                }
            }
            Stmt::Skip => {}
        }
        Ok(())
    }
    fn eval(&self, expr: &Spanned<Expr>) -> Result<Value, Diagnostic> {
        match &expr.node {
            Expr::Int(v) => Ok(Value::Int(*v)),
            Expr::Float(v) => Ok(Value::Float(*v)),
            Expr::Bool(v) => Ok(Value::Bool(*v)),
            Expr::Str(v) => Ok(Value::Str(v.clone())),
            Expr::Var(name) => self
                .scopes
                .iter()
                .rev()
                .find_map(|scope| scope.get(name))
                .cloned()
                .ok_or_else(|| undefined(name, &expr.span)),
            Expr::Unary { op, expr: inner } => match (op, self.eval(inner)?) {
                (UnOp::Neg, Value::Int(v)) => v
                    .checked_neg()
                    .map(Value::Int)
                    .ok_or_else(|| overflow(&expr.span)),
                (UnOp::Neg, Value::Float(v)) => Ok(Value::Float(-v)),
                (UnOp::Not, Value::Bool(v)) => Ok(Value::Bool(!v)),
                _ => Err(mismatch(&expr.span)),
            },
            Expr::Binary { op, lhs, rhs } => {
                let a = self.eval(lhs)?;
                if matches!(op, BinOp::And | BinOp::Or) {
                    let Value::Bool(a) = a else {
                        return Err(mismatch(&expr.span));
                    };
                    if (*op == BinOp::And && !a) || (*op == BinOp::Or && a) {
                        return Ok(Value::Bool(a));
                    }
                    return match self.eval(rhs)? {
                        Value::Bool(b) => Ok(Value::Bool(b)),
                        _ => Err(mismatch(&expr.span)),
                    };
                }
                binary(op, a, self.eval(rhs)?, &expr.span)
            }
        }
    }
}
fn undefined(name: &str, span: &Span) -> Diagnostic {
    Diagnostic::error(
        "R003",
        format!("variable '{name}' is not declared"),
        Some(span.clone()),
    )
}
fn mismatch(span: &Span) -> Diagnostic {
    Diagnostic::error("R002", "type mismatch", Some(span.clone()))
}
fn overflow(span: &Span) -> Diagnostic {
    Diagnostic::error("R004", "integer overflow", Some(span.clone()))
}
fn zero(span: &Span) -> Diagnostic {
    Diagnostic::error("R001", "division or remainder by zero", Some(span.clone()))
}
fn binary(op: &BinOp, a: Value, b: Value, span: &Span) -> Result<Value, Diagnostic> {
    use BinOp::*;
    match (a, b) {
        (Value::Int(a), Value::Int(b)) => match op {
            Add | Sub | Mul | Div | Rem => {
                if matches!(op, Div | Rem) && b == 0 {
                    return Err(zero(span));
                }
                let v = match op {
                    Add => a.checked_add(b),
                    Sub => a.checked_sub(b),
                    Mul => a.checked_mul(b),
                    Div => a.checked_div(b),
                    Rem => a.checked_rem(b),
                    _ => None,
                };
                v.map(Value::Int).ok_or_else(|| overflow(span))
            }
            Eq => Ok(Value::Bool(a == b)),
            Ne => Ok(Value::Bool(a != b)),
            Lt => Ok(Value::Bool(a < b)),
            Le => Ok(Value::Bool(a <= b)),
            Gt => Ok(Value::Bool(a > b)),
            Ge => Ok(Value::Bool(a >= b)),
            _ => Err(mismatch(span)),
        },
        (Value::Int(a), Value::Float(b)) => float_binary(op, a as f64, b, span),
        (Value::Float(a), Value::Int(b)) => float_binary(op, a, b as f64, span),
        (Value::Float(a), Value::Float(b)) => float_binary(op, a, b, span),
        (Value::Str(a), Value::Str(b)) => match op {
            Add => Ok(Value::Str(a + &b)),
            Eq => Ok(Value::Bool(a == b)),
            Ne => Ok(Value::Bool(a != b)),
            _ => Err(mismatch(span)),
        },
        (Value::Bool(a), Value::Bool(b)) => match op {
            Eq => Ok(Value::Bool(a == b)),
            Ne => Ok(Value::Bool(a != b)),
            _ => Err(mismatch(span)),
        },
        _ => Err(mismatch(span)),
    }
}
fn float_binary(op: &BinOp, a: f64, b: f64, span: &Span) -> Result<Value, Diagnostic> {
    use BinOp::*;
    if matches!(op, Div | Rem) && b == 0.0 {
        return Err(zero(span));
    }
    Ok(match op {
        Add => Value::Float(a + b),
        Sub => Value::Float(a - b),
        Mul => Value::Float(a * b),
        Div => Value::Float(a / b),
        Rem => Value::Float(a % b),
        Eq => Value::Bool(a == b),
        Ne => Value::Bool(a != b),
        Lt => Value::Bool(a < b),
        Le => Value::Bool(a <= b),
        Gt => Value::Bool(a > b),
        Ge => Value::Bool(a >= b),
        _ => return Err(mismatch(span)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        parser::parse,
        runtime::{Distribution, UniformJudge},
    };
    fn output(src: &str) -> Result<String, Diagnostic> {
        let mut out = Vec::new();
        Interpreter::new(&UniformJudge, &mut out).run(&parse(src)?)?;
        Ok(String::from_utf8(out).unwrap())
    }
    #[test]
    fn arithmetic_and_control_flow() {
        let src = "print(1 + 2 * 3) print(7 % 3) print(10 / 4) print(10.0 / 4) print(2 + 0.5) print(\"sw\" + \"ay\") print(not (1 < 2)) print(3 >= 3 and 2 != 2) let total = 0 for i in 1..5 { total = total + i } print(total) if total > 5 { print(\"big\") } else { print(\"small\") } for i in 0..0 { print(\"never\") }";
        assert_eq!(
            output(src).unwrap(),
            "7\n1\n2\n2.5\n2.5\nsway\nfalse\nfalse\n10\nbig\n"
        );
    }
    #[test]
    fn runtime_errors() {
        for (src, code) in [
            ("print(1 / 0)", "R001"),
            ("print(1.0 % 0)", "R001"),
            ("x = 1", "R003"),
            ("print(x)", "R003"),
            ("print(1 + true)", "R002"),
            ("if 1 {}", "R002"),
            ("for i in 1..2.0 {}", "R002"),
            ("print(9223372036854775807 + 1)", "R004"),
            ("print((-9223372036854775807 - 1) / -1)", "R004"),
            ("print(-(-9223372036854775807 - 1))", "R004"),
            ("print(9223372036854775807 * 2)", "R004"),
            ("print((-9223372036854775807 - 1) - 1)", "R004"),
            ("print((-9223372036854775807 - 1) % -1)", "R004"),
        ] {
            let d = output(src).unwrap_err();
            assert_eq!(d.code, code, "{src}");
            assert!(d.span.is_some());
        }
    }
    #[test]
    fn scoping() {
        assert_eq!(
            output("let x = 1 if true { let x = 2 print(x) } print(x)").unwrap(),
            "2\n1\n"
        );
        assert_eq!(
            output("let x = 1 if true { x = 5 } print(x)").unwrap(),
            "5\n"
        );
        assert_eq!(
            output("let x = 1 if true { let x = x + 1 print(x) } print(x)").unwrap(),
            "2\n1\n"
        );
        assert_eq!(
            output("for i in 0..2 { let x = i print(x) } print(i)")
                .unwrap_err()
                .code,
            "R003"
        );
        let mut interpreter = Interpreter::new(&UniformJudge, Vec::new());
        assert!(interpreter
            .run(&parse("if true { let x = 1 print(1 / 0) }").unwrap())
            .is_err());
        assert_eq!(interpreter.scopes.len(), 1);
        assert_eq!(
            interpreter
                .run(&parse("print(x)").unwrap())
                .unwrap_err()
                .code,
            "R003"
        );
    }
    #[test]
    fn short_circuit_and_associativity() {
        assert_eq!(output("print(false and missing) print(true or 1 / 0 == 0) print(10 - 3 - 2) print(8 / 2 / 2)").unwrap(), "false\ntrue\n5\n2\n");
        assert_eq!(output("print(1 and true)").unwrap_err().code, "R002");
        assert_eq!(output("print(true and 1)").unwrap_err().code, "R002");
        assert_eq!(
            output("print(1 == 1.0) print(\"a\" != \"b\") print(true == false)").unwrap(),
            "true\ntrue\nfalse\n"
        );
    }
    struct FixedJudge(f64);
    impl Judge for FixedJudge {
        fn judge(&self, subject: &str, predicate: &str, answers: &[&str]) -> Distribution {
            assert_eq!(subject, "7");
            assert_eq!(predicate, "prime");
            assert_eq!(answers, &["yes", "no"]);
            Distribution(vec![("yes".into(), self.0), ("no".into(), 1.0 - self.0)])
        }
    }
    #[test]
    fn decisions_and_trace() {
        let src = "// first line\n\ndecide 7 is prime { yes (>= 0.95) -> print(\"yes\") no (>= 0.95) -> skip unsure -> print(\"unsure\") }";
        for (probability, expected) in [(0.97, "yes"), (0.6, "unsure")] {
            let judge = FixedJudge(probability);
            let mut out = Vec::new();
            let mut trace = Vec::new();
            Interpreter::new(&judge, &mut out)
                .with_source(src)
                .with_trace(Box::new(&mut trace))
                .run(&parse(src).unwrap())
                .unwrap();
            assert_eq!(String::from_utf8(out).unwrap(), format!("{expected}\n"));
            let record: serde_json::Value = serde_json::from_slice(&trace).unwrap();
            assert_eq!(record["line"], 3);
            assert_eq!(record["chosen"], expected);
            assert_eq!(record["subject"], "7");
        }
        assert_eq!(
            output(
                "decide 0 is p { a (>= 0.5) -> print(1) b (>= 0.5) -> print(2) unsure -> skip }"
            )
            .unwrap(),
            "1\n"
        );
        assert_eq!(
            output("decide 0 is p { a (>= 1.0) -> skip b (>= 1.0) -> skip }").unwrap(),
            ""
        );
    }
    struct BrokenWriter;
    impl Write for BrokenWriter {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("broken"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::other("broken"))
        }
    }
    #[test]
    fn sink_errors_are_diagnostics() {
        assert_eq!(
            Interpreter::new(&UniformJudge, BrokenWriter)
                .run(&parse("print(1)").unwrap())
                .unwrap_err()
                .code,
            "IO01"
        );
        assert_eq!(
            Interpreter::new(&UniformJudge, Vec::new())
                .with_trace(Box::new(BrokenWriter))
                .run(&parse("decide 0 is p { unsure -> skip }").unwrap())
                .unwrap_err()
                .code,
            "IO01"
        );
    }
}
