use crate::{
    ast::*,
    clock::{Clock, WallClock},
    diag::Diagnostic,
    replay::{Event, Events},
    resolve::{Resolution, Slot, PRELUDE},
    runtime::{millis, Arm, Distribution, Judge, JudgeSettings, Question, Schema, Verdict},
};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, HashMap},
    fmt,
    io::Write,
    rc::Rc,
    sync::Arc,
    time::Duration,
};

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Unit,
    List(Vec<Value>),
    Map(Vec<(Value, Value)>),
    Record(BTreeMap<String, Value>),
    Json(serde_json::Value),
    Variant {
        name: String,
        payload: Vec<Value>,
    },
    Function(Rc<Callable>),
    Native(String),
    Struct(Vec<String>),
    Enum(String, Vec<Variant>),
    Constructor(String, usize),
    Judge(Rc<JudgeFunction>),
    Judged(Rc<Judgment>),
    /// Nanoseconds.
    Duration(i64),
    Stream(Rc<Recording>),
}
/// A recorded message stream: JSON lines `{"t": seconds, "data": message}`, in time order.
#[derive(Debug, PartialEq)]
pub struct Recording {
    pub path: String,
    pub messages: Vec<(Duration, Value)>,
}
impl Recording {
    pub fn load(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let mut messages = vec![];
        let mut last = Duration::ZERO;
        for (i, line) in text
            .lines()
            .enumerate()
            .filter(|(_, l)| !l.trim().is_empty())
        {
            let record: serde_json::Value =
                serde_json::from_str(line).map_err(|e| format!("{path}:{}: {e}", i + 1))?;
            let t = record["t"]
                .as_f64()
                .filter(|t| t.is_finite() && *t >= 0.0)
                .ok_or_else(|| {
                    format!("{path}:{}: a message needs a time \"t\" in seconds", i + 1)
                })?;
            let t = Duration::from_secs_f64(t);
            if t < last {
                return Err(format!("{path}:{}: messages must be in time order", i + 1));
            }
            last = t;
            messages.push((t, from_json(&record["data"])));
        }
        Ok(Self {
            path: path.to_owned(),
            messages,
        })
    }
}
/// JSON as Sway values: objects are records, integers Int, other numbers Float, and
/// `{"variant": ..., "payload": [...]}` an enum value (the form `to_json` writes).
pub fn from_json(value: &serde_json::Value) -> Value {
    use serde_json::Value as J;
    match value {
        J::Null => Value::Unit,
        J::Bool(b) => Value::Bool(*b),
        J::Number(n) => match n.as_i64() {
            Some(i) => Value::Int(i),
            None => Value::Float(n.as_f64().unwrap_or(f64::NAN)),
        },
        J::String(s) => Value::Str(s.clone()),
        J::Array(items) => Value::List(items.iter().map(from_json).collect()),
        J::Object(fields) => match (fields.get("variant"), fields.get("payload")) {
            (Some(J::String(name)), Some(J::Array(payload))) if fields.len() == 2 => {
                Value::Variant {
                    name: name.clone(),
                    payload: payload.iter().map(from_json).collect(),
                }
            }
            _ => Value::Record(
                fields
                    .iter()
                    .map(|(k, v)| (k.clone(), from_json(v)))
                    .collect(),
            ),
        },
    }
}
/// A duration as its largest exact unit: `100ms`, `2s`, `1m`.
fn show_duration(ns: i64, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    for (unit, size) in [
        ("h", 3_600_000_000_000),
        ("m", 60_000_000_000),
        ("s", 1_000_000_000),
        ("ms", 1_000_000),
        ("us", 1_000),
    ] {
        if ns != 0 && ns % size == 0 {
            return write!(f, "{}{unit}", ns / size);
        }
    }
    write!(f, "{ns}ns")
}
/// A declared judge. Calling it builds a question; nothing is asked yet.
#[derive(Debug, PartialEq)]
pub struct JudgeFunction {
    schema: Arc<Schema>,
    params: Vec<String>,
    answers: Vec<Value>,
}
/// A judged value: a question whose distribution is asked on first use (a decide, `.p`,
/// `.top` or print), then kept, so every copy of the value reads the same answer.
#[derive(Debug, PartialEq)]
pub struct Judgment {
    pub question: Question,
    answers: Vec<Value>,
    distribution: RefCell<Option<Distribution>>,
    /// The trace sequence number of the record that asked it.
    seq: Cell<Option<u64>>,
}
/// The label a judge uses for an answer value: `Category.cup` is `cup`.
fn label(value: &Value) -> String {
    match value {
        Value::Variant { name, .. } => name.rsplit('.').next().unwrap_or(name).to_owned(),
        other => other.to_string(),
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct Callable {
    params: Vec<Spanned<String>>,
    body: FunctionBody,
    environment: Vec<usize>,
}
#[derive(Debug, Clone, PartialEq)]
enum FunctionBody {
    Statements(Program),
    Expression(Spanned<Expr>),
}
impl Value {
    pub fn ok(value: Value) -> Self {
        Self::Variant {
            name: "Ok".into(),
            payload: vec![value],
        }
    }
    pub fn err(message: impl Into<String>) -> Self {
        Self::Variant {
            name: "Err".into(),
            payload: vec![Self::Str(message.into())],
        }
    }
    pub fn some(value: Value) -> Self {
        Self::Variant {
            name: "Some".into(),
            payload: vec![value],
        }
    }
    pub fn none() -> Self {
        Self::Variant {
            name: "None".into(),
            payload: vec![],
        }
    }
}
impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(v) => write!(f, "{v}"),
            Self::Float(v) => write!(f, "{v}"),
            Self::Bool(v) => write!(f, "{v}"),
            Self::Str(v) => write!(f, "{v}"),
            Self::Unit => write!(f, "()"),
            Self::Json(v) => write!(f, "{v}"),
            Self::List(values) => {
                write!(f, "[")?;
                for (i, v) in values.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{v}")?;
                }
                write!(f, "]")
            }
            Self::Map(values) => {
                write!(f, "{{")?;
                for (i, (k, v)) in values.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{k}: {v}")?;
                }
                write!(f, "}}")
            }
            Self::Record(fields) => {
                write!(f, "{{")?;
                for (i, (k, v)) in fields.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{k}: {v}")?;
                }
                write!(f, "}}")
            }
            Self::Variant { name, payload } => {
                write!(f, "{name}")?;
                if !payload.is_empty() {
                    write!(f, "(")?;
                    for (i, v) in payload.iter().enumerate() {
                        if i > 0 {
                            write!(f, ", ")?;
                        }
                        write!(f, "{v}")?;
                    }
                    write!(f, ")")?;
                }
                Ok(())
            }
            Self::Duration(ns) => show_duration(*ns, f),
            Self::Stream(recording) => write!(f, "<stream {}>", recording.path),
            Self::Judged(judgment) => match &*judgment.distribution.borrow() {
                Some(distribution) => {
                    write!(f, "~{{")?;
                    for (i, (answer, p)) in distribution.0.iter().enumerate() {
                        if i > 0 {
                            write!(f, ", ")?;
                        }
                        write!(f, "{answer}: {p}")?;
                    }
                    write!(f, "}}")
                }
                None => write!(
                    f,
                    "~{}({})",
                    judgment.question.name(),
                    judgment.question.subject
                ),
            },
            _ => write!(f, "<function>"),
        }
    }
}
#[derive(Debug)]
pub(crate) enum Signal {
    Error(Diagnostic),
    Return(Value, Span),
    Break,
    Continue,
    /// `stop(reason)`: ends the innermost robot, or the program outside robots.
    Stop(String),
}
impl From<Diagnostic> for Signal {
    fn from(d: Diagnostic) -> Self {
        Self::Error(d)
    }
}
type Eval<T> = Result<T, Signal>;

/// A robot's `every` or `on`, registered while its body runs and scheduled after it.
struct Behavior {
    every: Option<Duration>,
    stream: Option<(Rc<Recording>, Delivery, Spanned<String>)>,
    body: Program,
    environment: Vec<usize>,
}
/// Per decide call site, arm and key: the latched hysteresis state and the streak of
/// consecutive evaluations the arm's answer held.
#[derive(Clone, Default)]
struct ArmState {
    on: bool,
    streak: i64,
    answer: Option<String>,
    used: u64,
}
/// Arm states kept at most; the least recently used half is dropped beyond this.
const ARM_STATES: usize = 4096;
enum Selected {
    Arm(usize, Option<Value>),
    Unsure,
    Late,
}

pub struct Interpreter<'a, J: Judge, W: Write> {
    judge: &'a J,
    out: W,
    trace: Option<Box<dyn Write + 'a>>,
    scopes: Vec<usize>,
    frames: Vec<Vec<Value>>,
    resolution: Resolution,
    modules: HashMap<String, HashMap<String, Value>>,
    line_starts: Vec<usize>,
    call_depth: usize,
    policies: HashMap<String, f64>,
    judge_settings: HashMap<String, JudgeSettings>,
    /// Declare modules, imports and judges without running statements (for calibration).
    declarations_only: bool,
    next_seq: u64,
    pub(crate) clock: Arc<dyn Clock>,
    /// Robots stop at this time.
    limit: Option<Duration>,
    /// When replaying: the recorded schedule and clock reads.
    pub(crate) events: Option<Rc<Events>>,
    /// Behaviors of the robots being declared, innermost last.
    robots: Vec<Vec<Behavior>>,
    arm_states: HashMap<(usize, usize, String), ArmState>,
    evaluations: u64,
    /// Frames from this index up may be captured by a closure; only frames above it can be
    /// released when a loop iteration or robot tick ends.
    pinned: usize,
}
impl<'a, J: Judge, W: Write> Interpreter<'a, J, W> {
    pub fn new(judge: &'a J, out: W) -> Self {
        Self {
            judge,
            out,
            trace: None,
            scopes: vec![0],
            frames: vec![prelude()],
            resolution: Resolution::default(),
            modules: HashMap::new(),
            line_starts: vec![0],
            call_depth: 0,
            policies: HashMap::new(),
            judge_settings: HashMap::new(),
            declarations_only: false,
            next_seq: 0,
            clock: Arc::new(WallClock::new()),
            limit: None,
            events: None,
            robots: vec![],
            arm_states: HashMap::new(),
            evaluations: 0,
            pinned: 0,
        }
    }
    /// The clock robots, deadlines and `time.now()` read.
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }
    /// Stop every robot at this time.
    pub fn with_limit(mut self, limit: Option<Duration>) -> Self {
        self.limit = limit;
        self
    }
    /// Replay: follow the recorded schedule and clock reads instead of the clock.
    pub fn with_events(mut self, events: Rc<Events>) -> Self {
        self.events = Some(events);
        self
    }
    pub fn with_trace(mut self, trace: Box<dyn Write + 'a>) -> Self {
        self.trace = Some(trace);
        self
    }
    /// Policy values from sway.toml; they replace the thresholds written in source.
    pub fn with_policies(mut self, policies: impl IntoIterator<Item = (String, f64)>) -> Self {
        self.policies = policies.into_iter().collect();
        self
    }
    /// Question text for judges, from sway.toml `[judges.<name>]`.
    pub fn with_judge_settings(
        mut self,
        settings: impl IntoIterator<Item = (String, JudgeSettings)>,
    ) -> Self {
        self.judge_settings = settings.into_iter().collect();
        self
    }
    /// Run only the declarations of every module, so the judge sees every question schema
    /// without the program running.
    pub fn declare_only(&mut self, program: &Program) -> Result<(), Diagnostic> {
        self.declarations_only = true;
        let result = self.run(program);
        self.declarations_only = false;
        result
    }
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
        self.resolution = crate::resolve::resolve(program);
        self.frames = vec![prelude()];
        self.scopes = vec![0];
        self.modules.clear();
        self.next_seq = 0;
        self.arm_states.clear();
        self.pinned = 0;
        let result = match self.statements(program) {
            // Outside any robot, stop ends the program.
            Ok(()) | Err(Signal::Stop(_)) => Ok(()),
            Err(Signal::Error(d)) => Err(d),
            Err(Signal::Return(v, span)) => Err(Diagnostic::error(
                "R006",
                format!("uncaught return or error: {v}"),
                Some(span),
            )),
            Err(Signal::Break | Signal::Continue) => {
                Err(Diagnostic::error("R005", "loop control outside loop", None))
            }
        };
        let flush = self
            .out
            .flush()
            .map_err(|e| Diagnostic::error("IO01", format!("cannot flush stdout: {e}"), None));
        result.and(flush)
    }
    fn push(&mut self) {
        let id = self.frames.len();
        self.frames.push(vec![]);
        self.scopes.push(id);
    }
    fn put(&mut self, slot: Slot, value: Value) {
        if let Some(id) = self.scopes.get(slot.depth) {
            let frame = &mut self.frames[*id];
            frame.resize(frame.len().max(slot.index + 1), Value::Unit);
            frame[slot.index] = value;
        }
    }
    fn declare(&mut self, name: &Spanned<String>, value: Value) {
        if let Some(slot) = self.resolution.declarations.get(&name.span.start) {
            self.put(*slot, value);
        }
    }
    fn read(&self, name: &str, span: &Span) -> Eval<Value> {
        self.resolution
            .references
            .get(&span.start)
            .and_then(|slot| {
                self.scopes
                    .get(slot.depth)
                    .and_then(|id| self.frames[*id].get(slot.index))
            })
            .cloned()
            .ok_or_else(|| undefined(name, span).into())
    }
    fn block(&mut self, body: &Program, binding: Option<(&Spanned<String>, Value)>) -> Eval<()> {
        let mark = self.frames.len();
        self.push();
        if let Some((name, value)) = binding {
            self.declare(name, value);
        }
        let result = self.statements(body);
        self.scopes.pop();
        self.release(mark, false);
        result
    }
    /// Release the frames from `mark` up, which the finished block or call pushed, unless a
    /// closure may have captured them. `thorough` also scans the frames below `mark` for
    /// such closures, so a robot tick that used callbacks internally still frees its frames.
    fn release(&mut self, mark: usize, thorough: bool) {
        if self.frames.len() <= mark {
            return;
        }
        let free = self.pinned <= mark
            || (thorough
                && !self.frames[..mark]
                    .iter()
                    .flatten()
                    .any(|v| captures(v, mark)));
        if free {
            self.frames.truncate(mark);
            self.pinned = self.pinned.min(mark);
        }
    }
    /// Closures capture the frames live now.
    fn pin(&mut self) {
        self.pinned = self.pinned.max(self.frames.len());
    }
    fn statements(&mut self, program: &Program) -> Eval<()> {
        for stmt in program {
            if let Stmt::Module { name, body } = &stmt.node {
                self.module(name, body)?;
            }
        }
        for stmt in program {
            if let Stmt::Import { module, names } = &stmt.node {
                for name in names {
                    let value = if let Some(value) = self
                        .modules
                        .get(&module.node)
                        .and_then(|m| m.get(&name.node))
                    {
                        value.clone()
                    } else if !self.modules.contains_key(&module.node)
                        && crate::stdlib::has(&module.node, &name.node)
                    {
                        Value::Native(format!("{}.{}", module.node, name.node))
                    } else {
                        return Err(Diagnostic::error(
                            "M003",
                            format!("missing import {}.{}", module.node, name.node),
                            Some(name.span.clone()),
                        )
                        .into());
                    };
                    self.declare(name, value);
                }
            }
        }
        for stmt in program {
            match &stmt.node {
                Stmt::Function {
                    name, params, body, ..
                } => {
                    self.pin();
                    self.declare(
                        name,
                        Value::Function(Rc::new(Callable {
                            params: params.iter().map(|p| p.name.clone()).collect(),
                            body: FunctionBody::Statements(body.clone()),
                            environment: self.scopes.clone(),
                        })),
                    )
                }
                Stmt::Struct { name, fields } => self.declare(
                    name,
                    Value::Struct(fields.iter().map(|p| p.name.node.clone()).collect()),
                ),
                Stmt::Enum { name, variants } => {
                    self.declare(name, Value::Enum(name.node.clone(), variants.clone()))
                }
                Stmt::Policy { name, value } => {
                    let threshold = self.policies.get(&name.node).copied();
                    self.declare(name, Value::Float(threshold.unwrap_or(value.node)))
                }
                _ => {}
            }
        }
        // Judges read their answer enum's variants, so they follow the enum declarations.
        for stmt in program {
            if let Stmt::Judge {
                name,
                params,
                answer,
            } = &stmt.node
            {
                let answers = self.answer_values(answer)?;
                let schema = Schema::new(
                    &name.node,
                    params
                        .iter()
                        .map(|p| (p.name.node.clone(), p.ty.to_string()))
                        .collect(),
                    answers.iter().map(label).collect(),
                    self.judge_settings.get(&name.node),
                )
                .map_err(|e| {
                    Diagnostic::error("C002", format!("sway.toml: {e}"), Some(name.span.clone()))
                })?;
                let schema = Arc::new(schema);
                self.judge.declare(&schema);
                let judge = JudgeFunction {
                    schema,
                    params: params.iter().map(|p| p.name.node.clone()).collect(),
                    answers,
                };
                self.declare(name, Value::Judge(Rc::new(judge)));
            }
        }
        if self.declarations_only {
            return Ok(());
        }
        for stmt in program {
            self.statement(stmt)?;
        }
        Ok(())
    }
    fn answer_values(&self, answer: &Spanned<Type>) -> Eval<Vec<Value>> {
        let inner = match &answer.node {
            Type::Judged(t) => t.as_ref(),
            t => t,
        };
        let variant = |name: String| Value::Variant {
            name,
            payload: vec![],
        };
        match inner {
            Type::Union(labels) => Ok(labels.iter().cloned().map(variant).collect()),
            Type::Named(name) => match self.read(name, &answer.span)? {
                Value::Enum(name, variants) => Ok(variants
                    .iter()
                    .map(|v| variant(format!("{name}.{}", v.name.node)))
                    .collect()),
                _ => Err(mismatch(&answer.span).into()),
            },
            _ => Err(mismatch(&answer.span).into()),
        }
    }
    /// The judgment's distribution. The first use consults the judge, passing the arms of
    /// the asking decide (if any) and its deadline, and returns the verdict so the caller
    /// traces it. A late verdict is not kept: a later use asks again.
    fn resolve(
        &mut self,
        judgment: &Judgment,
        arms: &[Arm],
        within: Option<Duration>,
        span: &Span,
    ) -> Eval<(Distribution, Option<Verdict>)> {
        if let Some(distribution) = judgment.distribution.borrow().as_ref() {
            return Ok((distribution.clone(), None));
        }
        let verdict = self
            .judge
            .consult(&judgment.question, arms, within)
            .map_err(|mut d| {
                d.span.get_or_insert_with(|| span.clone());
                d
            })?;
        if !verdict.late {
            *judgment.distribution.borrow_mut() = Some(verdict.distribution.clone());
        }
        Ok((verdict.distribution.clone(), Some(verdict)))
    }
    /// Read a judgment outside a decide (`.p`, `.top`, print): no arms, no chosen answer.
    fn read_judgment(&mut self, judgment: &Judgment, span: &Span) -> Eval<Distribution> {
        let (distribution, verdict) = self.resolve(judgment, &[], None, span)?;
        if let Some(verdict) = verdict {
            self.trace_judgment(judgment, &verdict, None, span)?;
        }
        Ok(distribution)
    }
    /// Ask every judgment inside a value, so that printing shows distributions.
    fn ask_all(&mut self, value: &Value, span: &Span) -> Eval<()> {
        match value {
            Value::Judged(judgment) => {
                self.read_judgment(judgment, span)?;
            }
            Value::List(items) | Value::Variant { payload: items, .. } => {
                for item in items {
                    self.ask_all(item, span)?;
                }
            }
            Value::Map(entries) => {
                for (k, v) in entries {
                    self.ask_all(k, span)?;
                    self.ask_all(v, span)?;
                }
            }
            Value::Record(fields) => {
                for v in fields.values() {
                    self.ask_all(v, span)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
    /// The distribution a read uses and the answers in declaration order. An exact value
    /// accepted where a judgment was expected is certain.
    fn distribution(&mut self, value: &Value, span: &Span) -> Eval<(Distribution, Vec<Value>)> {
        Ok(match value {
            Value::Judged(judgment) => (
                self.read_judgment(judgment, span)?,
                judgment.answers.clone(),
            ),
            exact => (Distribution(vec![(label(exact), 1.0)]), vec![exact.clone()]),
        })
    }
    fn threshold(&self, threshold: &Spanned<Threshold>) -> Eval<f64> {
        match &threshold.node {
            Threshold::Value(v) => Ok(*v),
            Threshold::Policy(name) => match self.read(name, &threshold.span)? {
                Value::Float(v) => Ok(v),
                _ => Err(mismatch(&threshold.span).into()),
            },
        }
    }
    /// Pick the first arm whose answer clears its threshold, honouring hysteresis and
    /// stability, and trace the decision. Late when the judgment misses the deadline.
    fn select<B>(&mut self, decision: &Decision<B>, span: &Span) -> Eval<Selected> {
        let subject = self.eval(&decision.subject)?;
        let within = match &decision.within {
            Some(expr) => match self.eval(expr)? {
                Value::Duration(ns) => Some(Duration::from_nanos(ns.max(0) as u64)),
                _ => return Err(mismatch(&expr.span).into()),
            },
            None => None,
        };
        let mut arms = Vec::with_capacity(decision.choices.len());
        let (mut holds, mut keys) = (vec![], vec![]);
        for choice in &decision.choices {
            let threshold = self.threshold(&choice.threshold)?;
            holds.push(match &choice.hold {
                Some(hold) => self.threshold(hold)?,
                None => threshold,
            });
            keys.push(match &choice.stable {
                Some(Stable { by: Some(key), .. }) => self.eval(key)?.to_string(),
                _ => String::new(),
            });
            let answer = match &choice.answer.node {
                Answer::Label(l) => Some(l.clone()),
                Answer::Any(_) => None,
            };
            arms.push(Arm { answer, threshold });
        }
        let (distribution, answers, verdict) = match &subject {
            Value::Judged(judgment) => {
                let (distribution, verdict) = self.resolve(judgment, &arms, within, span)?;
                (distribution, judgment.answers.clone(), verdict)
            }
            exact => (
                Distribution(vec![(label(exact), 1.0)]),
                vec![exact.clone()],
                None,
            ),
        };
        let late = verdict.as_ref().is_some_and(|v| v.late);
        self.evaluations += 1;
        let mut selected = if late {
            Selected::Late
        } else {
            Selected::Unsure
        };
        let mut chosen = if late { "late" } else { "unsure" }.to_owned();
        let mut decided = late;
        for (index, (arm, choice)) in arms.iter().zip(&decision.choices).enumerate() {
            let stateful = choice.hold.is_some() || choice.stable.is_some();
            let key = (span.start, index, keys[index].clone());
            let state = if stateful {
                self.arm_states.get(&key).cloned().unwrap_or_default()
            } else {
                ArmState::default()
            };
            // Hysteresis: a latched arm stays on down to its hold threshold.
            let bar = if state.on {
                holds[index]
            } else {
                arm.threshold
            };
            let hit = if late {
                None
            } else {
                match &arm.answer {
                    Some(l) => (distribution.p(l) >= bar).then(|| (l.clone(), None)),
                    None => {
                        let latched = state.answer.as_deref().filter(|_| state.on).and_then(|a| {
                            answers
                                .iter()
                                .find(|v| label(v) == a && distribution.p(a) >= holds[index])
                        });
                        latched
                            .or_else(|| {
                                answers
                                    .iter()
                                    .find(|a| distribution.p(&label(a)) >= arm.threshold)
                            })
                            .map(|a| (label(a), Some(a.clone())))
                    }
                }
            };
            let streak = match &hit {
                Some((answer, _)) if state.answer.as_deref() == Some(answer) => state.streak + 1,
                Some(_) => 1,
                None => 0,
            };
            if stateful {
                let used = self.evaluations;
                let answer = hit.as_ref().map(|(a, _)| a.clone());
                self.arm_states.insert(
                    key,
                    ArmState {
                        on: hit.is_some(),
                        streak,
                        answer,
                        used,
                    },
                );
            }
            let stable = choice
                .stable
                .as_ref()
                .is_none_or(|s| streak >= s.ticks.node);
            if let (Some((answer, binding)), false, true) = (hit, decided, stable) {
                chosen = answer;
                selected = Selected::Arm(index, binding);
                decided = true;
            }
        }
        if self.arm_states.len() > ARM_STATES {
            // Forget the least recently evaluated half (e.g. objects no longer tracked).
            let mut used: Vec<u64> = self.arm_states.values().map(|s| s.used).collect();
            used.sort_unstable();
            let cut = used[used.len() / 2];
            self.arm_states.retain(|_, s| s.used > cut);
        }
        match (&subject, verdict) {
            (Value::Judged(judgment), Some(verdict)) => {
                self.trace_judgment(judgment, &verdict, Some(&chosen), span)?;
            }
            (Value::Judged(judgment), None) => {
                let record = serde_json::json!({"kind":"decision","judgment":judgment.seq.get(),"predicate":judgment.question.name(),"chosen":chosen});
                self.record(record, span)?;
            }
            (exact, _) => {
                let record = serde_json::json!({"kind":"decision","judgment":null,"predicate":null,"subject":exact.to_string(),"answers":[label(exact)],"distribution":distribution,"chosen":chosen});
                self.record(record, span)?;
            }
        }
        self.trace_late(span)?;
        Ok(selected)
    }
    /// Trace a judgment that was just asked. When replaying, the decision must match the
    /// recorded one: a different choice from the same answer means the program changed.
    fn trace_judgment(
        &mut self,
        judgment: &Judgment,
        verdict: &Verdict,
        chosen: Option<&str>,
        span: &Span,
    ) -> Eval<()> {
        check_replay(judgment.question.name(), verdict, chosen, span)?;
        let seq = self.record(judgment_record(&judgment.question, verdict, chosen), span)?;
        judgment.seq.set(Some(seq));
        Ok(())
    }
    /// Number a trace record, add its source line, and write it when tracing.
    fn record(&mut self, record: serde_json::Value, span: &Span) -> Eval<u64> {
        let seq = self.next_seq;
        self.next_seq += 1;
        if self.trace.is_some() {
            let mut record = record;
            if let serde_json::Value::Object(fields) = &mut record {
                fields.insert("seq".into(), seq.into());
                let line = self.line_starts.partition_point(|s| *s <= span.start);
                fields.insert("line".into(), line.into());
            }
            self.write_trace(&record, span)?;
        }
        Ok(seq)
    }
    fn register(
        &mut self,
        every: Option<Duration>,
        stream: Option<(Rc<Recording>, Delivery, Spanned<String>)>,
        body: &Program,
    ) {
        self.pin();
        let behavior = Behavior {
            every,
            stream,
            body: body.clone(),
            environment: self.scopes.clone(),
        };
        if let Some(robot) = self.robots.last_mut() {
            robot.push(behavior);
        }
    }
    /// Run a robot's statements, which declare its behaviors, then schedule those until
    /// `stop(reason)`, the time limit, or (with only streams) the end of the streams.
    fn robot(&mut self, name: &Spanned<String>, body: &Program, span: &Span) -> Eval<()> {
        let mark = self.frames.len();
        self.robots.push(vec![]);
        self.push();
        let declared = self.statements(body);
        let behaviors = self.robots.pop().unwrap_or_default();
        let result = match declared {
            Ok(()) => self.schedule(&name.node, &behaviors, span),
            Err(Signal::Stop(reason)) => self.stopped(&name.node, &reason, span),
            Err(e) => Err(e),
        };
        self.scopes.pop();
        self.release(mark, false);
        result
    }
    /// Trace why a robot stopped; in replay, check the program stopped where it did before.
    fn stopped(&mut self, robot: &str, reason: &str, span: &Span) -> Eval<()> {
        if let Some(events) = &self.events {
            match events.next() {
                Some(Event::Stop {
                    robot: r,
                    reason: why,
                    ..
                }) if r == robot && why == reason => {}
                other => {
                    return Err(diverged(
                        format!(
                            "robot {robot} stopped ({reason}) where the trace recorded {}",
                            Event::describe(other.as_ref())
                        ),
                        span,
                    ))
                }
            }
        }
        let t = self.clock.now();
        self.record(
            serde_json::json!({"kind":"stop","robot":robot,"reason":reason,"t":seconds(t)}),
            span,
        )?;
        Ok(())
    }
    fn schedule(&mut self, robot: &str, behaviors: &[Behavior], span: &Span) -> Eval<()> {
        if behaviors.is_empty() {
            return Ok(());
        }
        let origin = self.clock.now();
        // Per behavior: the next tick number or the next message index.
        let mut next = vec![0usize; behaviors.len()];
        let mut resume = origin;
        let (mut ticks, mut overruns, mut skipped, mut messages, mut dropped) =
            (0u64, 0u64, 0u64, 0u64, 0u64);
        let outcome = loop {
            let (index, message) = if let Some(events) = self.events.clone() {
                // Replay: the recorded schedule decides what runs, and when.
                match events.next() {
                    Some(Event::Tick {
                        robot: r,
                        behavior,
                        tick,
                        t,
                    }) if r == robot
                        && behaviors.get(behavior).is_some_and(|b| b.every.is_some()) =>
                    {
                        self.clock.wait_until(t);
                        next[behavior] = tick;
                        (behavior, None)
                    }
                    Some(Event::Message {
                        robot: r,
                        behavior,
                        index,
                        t,
                    }) if r == robot
                        && behaviors.get(behavior).is_some_and(|b| b.stream.is_some()) =>
                    {
                        let (recording, _, binding) = behaviors[behavior].stream.as_ref().unwrap();
                        if index >= recording.messages.len() {
                            return Err(diverged(format!("the trace recorded message {index} for '{}' but its stream has {} messages", binding.node, recording.messages.len()), span));
                        }
                        self.clock.wait_until(t);
                        next[behavior] = index;
                        (behavior, Some(index))
                    }
                    // Stops the program did not ask for (time limit, end of streams).
                    Some(Event::Stop {
                        robot: r, reason, ..
                    }) if r == robot => break Ok((reason, false)),
                    None => break Ok(("end of recording".to_owned(), false)),
                    other => {
                        return Err(diverged(
                            format!(
                                "robot {robot} was scheduled differently: the trace recorded {}",
                                Event::describe(other.as_ref())
                            ),
                            span,
                        ))
                    }
                }
            } else {
                let mut best: Option<(Duration, usize)> = None;
                for (i, b) in behaviors.iter().enumerate() {
                    let due = match (&b.every, &b.stream) {
                        (Some(period), _) => Some(origin + *period * next[i] as u32),
                        (None, Some((recording, delivery, _))) => {
                            // Dropping: messages that arrived while the robot was busy are gone.
                            if *delivery == Delivery::Drop {
                                while recording
                                    .messages
                                    .get(next[i])
                                    .is_some_and(|(t, _)| origin + *t < resume)
                                {
                                    next[i] += 1;
                                    dropped += 1;
                                }
                            }
                            recording.messages.get(next[i]).map(|(t, _)| origin + *t)
                        }
                        (None, None) => None,
                    };
                    if let Some(due) = due {
                        if best.is_none_or(|(d, _)| due < d) {
                            best = Some((due, i));
                        }
                    }
                }
                let Some((due, i)) = best else {
                    break Ok(("streams ended".to_owned(), false));
                };
                if self.limit.is_some_and(|limit| due > origin + limit) {
                    break Ok(("time limit".to_owned(), false));
                }
                self.clock.wait_until(due);
                match &behaviors[i].stream {
                    None => (i, None),
                    Some((recording, delivery, _)) => {
                        let now = self.clock.now();
                        let last = (next[i]..recording.messages.len())
                            .take_while(|m| origin + recording.messages[*m].0 <= now)
                            .last()
                            .unwrap_or(next[i]);
                        let chosen = match delivery {
                            Delivery::Latest => last,
                            Delivery::Queue(size) => (last + 1).saturating_sub(*size).max(next[i]),
                            Delivery::Drop => next[i],
                        };
                        dropped += (chosen - next[i]) as u64;
                        (i, Some(chosen))
                    }
                }
            };
            let behavior = &behaviors[index];
            let t = self.clock.now();
            let value = match message {
                Some(m) => {
                    messages += 1;
                    next[index] = m + 1;
                    self.record(serde_json::json!({"kind":"message","robot":robot,"behavior":index,"index":m,"t":seconds(t)}), span)?;
                    behavior
                        .stream
                        .as_ref()
                        .map(|(recording, ..)| recording.messages[m].1.clone())
                }
                None => {
                    ticks += 1;
                    self.record(serde_json::json!({"kind":"tick","robot":robot,"behavior":index,"tick":next[index],"t":seconds(t)}), span)?;
                    None
                }
            };
            let ran = self.run_behavior(behavior, value);
            self.trace_late(span)?;
            let after = self.clock.now();
            resume = after;
            if let (Some(period), None) = (behavior.every, message) {
                // An overrun skips the ticks whose time has passed instead of queueing them.
                let elapsed = after.saturating_sub(origin).as_nanos();
                let period_ns = period.as_nanos().max(1);
                let due = usize::try_from(elapsed.div_ceil(period_ns)).unwrap_or(usize::MAX);
                let following = (next[index] + 1).max(due);
                let missed = following - next[index] - 1;
                if missed > 0 && self.events.is_none() {
                    overruns += 1;
                    skipped += missed as u64;
                    self.record(serde_json::json!({"kind":"overrun","robot":robot,"behavior":index,"tick":next[index],"skipped":missed,"t":seconds(after)}), span)?;
                }
                next[index] = following;
            }
            match ran {
                Ok(()) => {}
                Err(Signal::Stop(reason)) => break Ok((reason, true)),
                Err(e) => break Err(e),
            }
        };
        let t = self.clock.now();
        self.record(serde_json::json!({"kind":"robot","robot":robot,"ticks":ticks,"overruns":overruns,"skipped":skipped,"messages":messages,"dropped":dropped,"t":seconds(t)}), span)?;
        let (reason, requested) = outcome?;
        if requested || self.events.is_none() {
            self.stopped(robot, &reason, span)?;
        }
        Ok(())
    }
    /// One tick or one message: the body runs in the robot's scope; `return` ends it early.
    fn run_behavior(&mut self, behavior: &Behavior, message: Option<Value>) -> Eval<()> {
        let outer = std::mem::replace(&mut self.scopes, behavior.environment.clone());
        let mark = self.frames.len();
        self.push();
        if let (Some(value), Some((_, _, binding))) = (message, &behavior.stream) {
            self.declare(binding, value);
        }
        let result = self.statements(&behavior.body);
        self.scopes = outer;
        self.release(mark, true);
        match result {
            Err(Signal::Return(..)) => Ok(()),
            other => other,
        }
    }
    /// `time.now()`: the clock, or in replay the time the trace recorded.
    pub(crate) fn now(&mut self, span: &Span) -> Eval<Duration> {
        let t = match &self.events {
            Some(events) => match events.next() {
                Some(Event::Now { t }) => t,
                other => {
                    return Err(diverged(
                        format!(
                            "time.now() was called where the trace recorded {}",
                            Event::describe(other.as_ref())
                        ),
                        span,
                    ))
                }
            },
            None => self.clock.now(),
        };
        self.record(serde_json::json!({"kind":"now","t":seconds(t)}), span)?;
        Ok(t)
    }
    /// Log answers that arrived after their decide's deadline.
    fn trace_late(&mut self, span: &Span) -> Eval<()> {
        for late in self.judge.late_answers() {
            let record = serde_json::json!({"kind":"late","predicate":late.question,"subject":late.subject,"backend":late.backend,"latency_ms":millis(late.latency),"distribution":late.distribution});
            self.record(record, span)?;
        }
        Ok(())
    }
    fn write_trace(&mut self, record: &serde_json::Value, span: &Span) -> Eval<()> {
        let Some(trace) = &mut self.trace else {
            return Ok(());
        };
        let error = |e: String| {
            Diagnostic::error(
                "IO01",
                format!("cannot write trace: {e}"),
                Some(span.clone()),
            )
        };
        serde_json::to_writer(&mut *trace, record).map_err(|e| error(e.to_string()))?;
        trace
            .write_all(b"\n")
            .and_then(|()| trace.flush())
            .map_err(|e| error(e.to_string()))?;
        Ok(())
    }
    fn module(&mut self, name: &str, body: &Program) -> Eval<()> {
        let id = self.frames.len();
        self.frames.push(prelude());
        let outer = std::mem::replace(&mut self.scopes, vec![id]);
        let result = self.statements(body);
        if result.is_ok() {
            let mut exports = HashMap::new();
            for stmt in body {
                if let Some(n) = crate::types::export_name(&stmt.node) {
                    if let Some(slot) = self.resolution.declarations.get(&n.span.start) {
                        if let Some(value) = self.frames[id].get(slot.index) {
                            exports.insert(n.node.clone(), value.clone());
                        }
                    }
                }
            }
            self.modules.insert(name.to_owned(), exports);
        }
        self.scopes = outer;
        result
    }
    fn statement(&mut self, stmt: &Spanned<Stmt>) -> Eval<()> {
        match &stmt.node {
            Stmt::Let { name, value } | Stmt::TypedLet { name, value, .. } => {
                let v = self.eval(value)?;
                self.declare(name, v);
            }
            Stmt::Assign { name, value } => {
                let v = self.eval(value)?;
                let slot = self
                    .resolution
                    .references
                    .get(&name.span.start)
                    .copied()
                    .ok_or_else(|| undefined(&name.node, &name.span))?;
                self.put(slot, v);
            }
            Stmt::Print(expr) => {
                let value = self.eval(expr)?;
                self.ask_all(&value, &stmt.span)?;
                writeln!(self.out, "{value}").map_err(|e| {
                    Diagnostic::error(
                        "IO01",
                        format!("cannot write stdout: {e}"),
                        Some(stmt.span.clone()),
                    )
                })?;
            }
            Stmt::Expression(expr) => {
                let v = self.eval(expr)?;
                if let Value::Variant { name, .. } = &v {
                    if name == "Err" {
                        return Err(Diagnostic::error(
                            "R006",
                            format!("unhandled error: {v}"),
                            Some(expr.span.clone()),
                        )
                        .into());
                    }
                }
            }
            Stmt::Return(expr) => {
                let v = match expr {
                    Some(e) => self.eval(e)?,
                    None => Value::Unit,
                };
                return Err(Signal::Return(v, stmt.span.clone()));
            }
            Stmt::Break => return Err(Signal::Break),
            Stmt::Continue => return Err(Signal::Continue),
            Stmt::For {
                var,
                start,
                end,
                body,
            } => {
                let a = self.eval(start)?;
                let b = self.eval(end)?;
                let Value::Int(a) = a else {
                    return Err(mismatch(&start.span).into());
                };
                let Value::Int(b) = b else {
                    return Err(mismatch(&end.span).into());
                };
                for i in a..b {
                    match self.block(body, Some((var, Value::Int(i)))) {
                        Err(Signal::Break) => break,
                        Err(Signal::Continue) => continue,
                        r => r?,
                    }
                }
            }
            Stmt::Each {
                var,
                iterable,
                body,
            } => {
                let value = self.eval(iterable)?;
                let Value::List(items) = value else {
                    return Err(mismatch(&iterable.span).into());
                };
                for item in items {
                    match self.block(body, Some((var, item))) {
                        Err(Signal::Break) => break,
                        Err(Signal::Continue) => continue,
                        r => r?,
                    }
                }
            }
            Stmt::While { cond, body } => loop {
                match self.eval(cond)? {
                    Value::Bool(false) => break,
                    Value::Bool(true) => {}
                    _ => return Err(mismatch(&cond.span).into()),
                }
                match self.block(body, None) {
                    Err(Signal::Break) => break,
                    Err(Signal::Continue) => continue,
                    r => r?,
                }
            },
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
                _ => return Err(mismatch(&cond.span).into()),
            },
            Stmt::Decide {
                subject,
                predicate,
                arms,
                unsure,
            } => {
                let value = self.eval(subject)?;
                let answers: Vec<String> = arms.iter().map(|a| a.answer.node.clone()).collect();
                let argument = crate::stdlib::to_json(&value)
                    .unwrap_or_else(|_| serde_json::Value::String(value.to_string()));
                let question = Question::new(
                    Arc::new(Schema::inline(&predicate.node, answers)),
                    [("subject".to_owned(), argument)].into_iter().collect(),
                    value.to_string(),
                );
                let requested: Vec<Arm> = arms
                    .iter()
                    .map(|a| Arm {
                        answer: Some(a.answer.node.clone()),
                        threshold: a.threshold.node,
                    })
                    .collect();
                let verdict =
                    self.judge
                        .consult(&question, &requested, None)
                        .map_err(|mut d| {
                            d.span.get_or_insert_with(|| stmt.span.clone());
                            d
                        })?;
                let distribution = &verdict.distribution;
                let selected = arms
                    .iter()
                    .find(|a| distribution.p(&a.answer.node) >= a.threshold.node);
                let chosen = selected.map_or("unsure", |a| a.answer.node.as_str());
                check_replay(&predicate.node, &verdict, Some(chosen), &stmt.span)?;
                self.record(
                    judgment_record(&question, &verdict, Some(chosen)),
                    &stmt.span,
                )?;
                if let Some(arm) = selected {
                    self.block(&arm.body, None)?;
                } else if let Some(body) = unsure {
                    self.block(body, None)?;
                }
            }
            Stmt::Robot { name, body } => self.robot(name, body, &stmt.span)?,
            Stmt::Every { period, body } => {
                let every = match self.eval(period)? {
                    Value::Duration(ns) if ns > 0 => Duration::from_nanos(ns as u64),
                    other => {
                        return Err(Diagnostic::error(
                            "R008",
                            format!("every needs a positive duration, not {other}"),
                            Some(period.span.clone()),
                        )
                        .into())
                    }
                };
                self.register(Some(every), None, body);
            }
            Stmt::On {
                stream,
                binding,
                delivery,
                body,
            } => {
                let Value::Stream(recording) = self.eval(stream)? else {
                    return Err(mismatch(&stream.span).into());
                };
                self.register(None, Some((recording, *delivery, binding.clone())), body);
            }
            Stmt::Decision(decision) => match self.select(decision, &stmt.span)? {
                Selected::Arm(index, binding) => {
                    let choice = &decision.choices[index];
                    let name = binding_name(choice);
                    self.block(&choice.body, name.as_ref().zip(binding))?;
                }
                // Without a late arm (only in unchecked programs), late is unsure.
                selected => {
                    let late = matches!(selected, Selected::Late)
                        .then_some(&decision.late)
                        .and_then(Option::as_ref);
                    if let Some(body) = late.or(decision.unsure.as_ref()) {
                        self.block(body, None)?;
                    }
                }
            },
            Stmt::Skip
            | Stmt::Function { .. }
            | Stmt::Struct { .. }
            | Stmt::Enum { .. }
            | Stmt::Judge { .. }
            | Stmt::Policy { .. }
            | Stmt::Import { .. }
            | Stmt::Module { .. } => {}
        }
        Ok(())
    }
    pub(crate) fn call(&mut self, callee: Value, args: Vec<Value>, span: &Span) -> Eval<Value> {
        match callee {
            Value::Native(name) => crate::stdlib::call(self, &name, args, span),
            Value::Struct(fields) => {
                if fields.len() != args.len() {
                    return Err(mismatch(span).into());
                }
                Ok(Value::Record(fields.into_iter().zip(args).collect()))
            }
            Value::Constructor(name, count) => {
                if count != args.len() {
                    return Err(mismatch(span).into());
                }
                Ok(Value::Variant {
                    name,
                    payload: args,
                })
            }
            Value::Judge(judge) => {
                if judge.params.len() != args.len() {
                    return Err(Diagnostic::error(
                        "R005",
                        "wrong argument count",
                        Some(span.clone()),
                    )
                    .into());
                }
                let mut arguments = serde_json::Map::new();
                for (param, arg) in judge.params.iter().zip(&args) {
                    let json = crate::stdlib::to_json(arg)
                        .map_err(|e| Diagnostic::error("R005", e, Some(span.clone())))?;
                    arguments.insert(param.clone(), json);
                }
                let subject: Vec<String> = args.iter().map(ToString::to_string).collect();
                Ok(Value::Judged(Rc::new(Judgment {
                    question: Question::new(judge.schema.clone(), arguments, subject.join(", ")),
                    answers: judge.answers.clone(),
                    distribution: RefCell::new(None),
                    seq: Cell::new(None),
                })))
            }
            Value::Function(function) => {
                if function.params.len() != args.len() {
                    return Err(Diagnostic::error(
                        "R005",
                        "wrong argument count",
                        Some(span.clone()),
                    )
                    .into());
                }
                if self.call_depth >= 256 {
                    return Err(Diagnostic::error(
                        "R005",
                        "maximum call depth (256) exceeded",
                        Some(span.clone()),
                    )
                    .into());
                }
                self.call_depth += 1;
                let outer = std::mem::replace(&mut self.scopes, function.environment.clone());
                let mark = self.frames.len();
                self.push();
                for (param, value) in function.params.iter().zip(args) {
                    self.declare(param, value);
                }
                let result = match &function.body {
                    FunctionBody::Statements(body) => match self.statements(body) {
                        Ok(()) => Ok(Value::Unit),
                        Err(Signal::Return(v, _)) => Ok(v),
                        Err(e) => Err(e),
                    },
                    FunctionBody::Expression(expr) => self.eval(expr),
                };
                self.scopes = outer;
                self.call_depth -= 1;
                self.release(mark, false);
                result
            }
            _ => Err(mismatch(span).into()),
        }
    }
    fn eval(&mut self, expr: &Spanned<Expr>) -> Eval<Value> {
        stacker::maybe_grow(256 * 1024, 2 * 1024 * 1024, || self.eval_inner(expr))
    }
    fn eval_inner(&mut self, expr: &Spanned<Expr>) -> Eval<Value> {
        match &expr.node {
            Expr::Int(v) => Ok(Value::Int(*v)),
            Expr::Float(v) => Ok(Value::Float(*v)),
            Expr::Duration(ns) => Ok(Value::Duration(*ns)),
            // Types matter to the checker only.
            Expr::Generic { callee, .. } => self.eval(callee),
            Expr::Bool(v) => Ok(Value::Bool(*v)),
            Expr::Str(v) => Ok(Value::Str(v.clone())),
            Expr::Unit => Ok(Value::Unit),
            Expr::Var(name) => self.read(name, &expr.span),
            Expr::Unary { op, expr: inner } => match (op, self.eval(inner)?) {
                (UnOp::Neg, Value::Int(v)) => v
                    .checked_neg()
                    .map(Value::Int)
                    .ok_or_else(|| overflow(&expr.span).into()),
                (UnOp::Neg, Value::Float(v)) => Ok(Value::Float(-v)),
                (UnOp::Neg, Value::Duration(v)) => v
                    .checked_neg()
                    .map(Value::Duration)
                    .ok_or_else(|| overflow(&expr.span).into()),
                (UnOp::Not, Value::Bool(v)) => Ok(Value::Bool(!v)),
                _ => Err(mismatch(&expr.span).into()),
            },
            Expr::Binary { op, lhs, rhs } => {
                let a = self.eval(lhs)?;
                if matches!(op, BinOp::And | BinOp::Or) {
                    let Value::Bool(a) = a else {
                        return Err(mismatch(&expr.span).into());
                    };
                    if (*op == BinOp::And && !a) || (*op == BinOp::Or && a) {
                        return Ok(Value::Bool(a));
                    }
                    return match self.eval(rhs)? {
                        Value::Bool(b) => Ok(Value::Bool(b)),
                        _ => Err(mismatch(&expr.span).into()),
                    };
                }
                let b = self.eval(rhs)?;
                binary(op, a, b, &expr.span).map_err(Into::into)
            }
            Expr::List(items) => items
                .iter()
                .map(|item| self.eval(item))
                .collect::<Eval<Vec<_>>>()
                .map(Value::List),
            Expr::Record(fields) => fields
                .iter()
                .map(|(name, value)| Ok((name.node.clone(), self.eval(value)?)))
                .collect::<Eval<BTreeMap<_, _>>>()
                .map(Value::Record),
            Expr::Call { callee, args } => {
                let callee = self.eval(callee)?;
                let args = args
                    .iter()
                    .map(|a| self.eval(a))
                    .collect::<Eval<Vec<_>>>()?;
                self.call(callee, args, &expr.span)
            }
            Expr::Member { object, field } => match self.eval(object)? {
                Value::Record(fields) => fields.get(&field.node).cloned().ok_or_else(|| {
                    Diagnostic::error(
                        "R005",
                        format!("missing field '{}'", field.node),
                        Some(field.span.clone()),
                    )
                    .into()
                }),
                Value::Enum(name, variants) => {
                    match variants.iter().find(|v| v.name.node == field.node) {
                        Some(v) => {
                            let name = format!("{name}.{}", field.node);
                            if v.payload.is_empty() {
                                Ok(Value::Variant {
                                    name,
                                    payload: vec![],
                                })
                            } else {
                                Ok(Value::Constructor(name, v.payload.len()))
                            }
                        }
                        None => Err(mismatch(&field.span).into()),
                    }
                }
                _ => Err(mismatch(&field.span).into()),
            },
            Expr::Index { object, index } => {
                let value = self.eval(object)?;
                let index = self.eval(index)?;
                let result = match (value, index) {
                    (Value::List(values), Value::Int(i)) => {
                        usize::try_from(i).ok().and_then(|i| values.get(i).cloned())
                    }
                    (Value::Str(s), Value::Int(i)) => usize::try_from(i)
                        .ok()
                        .and_then(|i| s.chars().nth(i))
                        .map(|c| Value::Str(c.to_string())),
                    (Value::Map(values), key) => {
                        values.into_iter().find(|(k, _)| k == &key).map(|(_, v)| v)
                    }
                    // bins[c]: the record field named by an answer value's label.
                    (Value::Record(mut fields), answer @ Value::Variant { .. }) => {
                        fields.remove(&label(&answer))
                    }
                    _ => return Err(mismatch(&expr.span).into()),
                };
                result.ok_or_else(|| {
                    Diagnostic::error(
                        "R005",
                        "index out of bounds or missing map key",
                        Some(expr.span.clone()),
                    )
                    .into()
                })
            }
            Expr::Closure { params, body } => {
                self.pin();
                Ok(Value::Function(Rc::new(Callable {
                    params: params.clone(),
                    body: FunctionBody::Expression(*body.clone()),
                    environment: self.scopes.clone(),
                })))
            }
            Expr::Try(value) => match self.eval(value)? {
                Value::Variant { name, mut payload } if name == "Ok" => {
                    payload.pop().ok_or_else(|| mismatch(&expr.span).into())
                }
                v @ Value::Variant { .. } => Err(Signal::Return(v, expr.span.clone())),
                _ => Err(mismatch(&expr.span).into()),
            },
            Expr::Match { value, arms } => {
                let value = self.eval(value)?;
                for arm in arms {
                    let bindings = match (&arm.pattern.node, &value) {
                        (Pattern::Wildcard, _) => Some(vec![]),
                        (Pattern::Bool(a), Value::Bool(b)) if a == b => Some(vec![]),
                        (
                            Pattern::Variant { name, bindings },
                            Value::Variant {
                                name: actual,
                                payload,
                            },
                        ) if name.rsplit('.').next() == actual.rsplit('.').next()
                            && bindings.len() == payload.len() =>
                        {
                            Some(bindings.iter().zip(payload.iter()).collect::<Vec<_>>())
                        }
                        _ => None,
                    };
                    if let Some(bindings) = bindings {
                        self.push();
                        for (name, v) in bindings {
                            self.declare(name, v.clone());
                        }
                        let result = self.eval(&arm.value);
                        self.scopes.pop();
                        return result;
                    }
                }
                Err(
                    Diagnostic::error("R005", "non-exhaustive match", Some(expr.span.clone()))
                        .into(),
                )
            }
            Expr::Decision(decision) => {
                let (body, binding) = match self.select(decision, &expr.span)? {
                    Selected::Arm(index, binding) => {
                        let choice = &decision.choices[index];
                        (&choice.body, binding_name(choice).zip(binding))
                    }
                    selected => match matches!(selected, Selected::Late)
                        .then_some(&decision.late)
                        .and_then(Option::as_ref)
                        .or(decision.unsure.as_ref())
                    {
                        Some(arm) => (arm.as_ref(), None),
                        None => {
                            return Err(Diagnostic::error(
                                "R005",
                                "no decide arm was selected and there is no unsure arm",
                                Some(expr.span.clone()),
                            )
                            .into())
                        }
                    },
                };
                self.push();
                if let Some((name, value)) = binding {
                    self.declare(&name, value);
                }
                let result = self.eval(body);
                self.scopes.pop();
                result
            }
            Expr::Top(value) => {
                let value = self.eval(value)?;
                let (distribution, answers) = self.distribution(&value, &expr.span)?;
                // The most likely answer; ties go to the first in declaration order.
                let mut top: Option<(f64, &Value)> = None;
                for answer in &answers {
                    let p = distribution.p(&label(answer));
                    if top.is_none_or(|(best, _)| p > best) {
                        top = Some((p, answer));
                    }
                }
                top.map(|(_, answer)| answer.clone()).ok_or_else(|| {
                    Diagnostic::error(
                        "R005",
                        "judged value has no answers",
                        Some(expr.span.clone()),
                    )
                    .into()
                })
            }
            Expr::Probability { value, answer } => {
                let value = self.eval(value)?;
                let (distribution, _) = self.distribution(&value, &expr.span)?;
                let answer = answer.node.rsplit('.').next().unwrap_or(&answer.node);
                Ok(Value::Float(distribution.p(answer)))
            }
        }
    }
}
/// Whether a closure inside `value` captured a frame at or above `mark`.
fn captures(value: &Value, mark: usize) -> bool {
    match value {
        Value::Function(f) => f.environment.iter().any(|id| *id >= mark),
        Value::List(items) | Value::Variant { payload: items, .. } => {
            items.iter().any(|v| captures(v, mark))
        }
        Value::Map(entries) => entries
            .iter()
            .any(|(k, v)| captures(k, mark) || captures(v, mark)),
        Value::Record(fields) => fields.values().any(|v| captures(v, mark)),
        _ => false,
    }
}
fn seconds(t: Duration) -> f64 {
    t.as_secs_f64()
}
/// The trace record of a judgment: the question, how it was answered, and the decision.
fn judgment_record(
    question: &Question,
    verdict: &Verdict,
    chosen: Option<&str>,
) -> serde_json::Value {
    serde_json::json!({
        "kind": "judgment",
        "predicate": question.name(),
        "subject": question.subject,
        "arguments": question.arguments,
        "answers": question.answers(),
        "schema": question.schema.fingerprint,
        "inputs": question.inputs,
        "backend": verdict.backend,
        "model": verdict.model,
        "latency_ms": millis(verdict.latency),
        "cached": verdict.cached,
        "attempts": verdict.attempts,
        "within_ms": verdict.within.map(millis),
        "late": verdict.late,
        "distribution": verdict.distribution,
        "chosen": chosen,
    })
}
fn diverged(message: String, span: &Span) -> Signal {
    let mut d = Diagnostic::error(
        "R007",
        format!("replay diverged: {message}"),
        Some(span.clone()),
    );
    d.help = Some("the program changed since the trace was recorded".into());
    d.into()
}
/// A replayed judgment must lead to the decision the trace recorded.
fn check_replay(name: &str, verdict: &Verdict, chosen: Option<&str>, span: &Span) -> Eval<()> {
    match &verdict.recorded {
        Some(recorded) if recorded.as_deref() != chosen => {
            let show = |c: Option<&str>| c.map_or("no decision".to_owned(), |c| format!("'{c}'"));
            let mut d = Diagnostic::error(
                "R007",
                format!(
                    "replay diverged: '{name}' led to {} but the trace recorded {}",
                    show(chosen),
                    show(recorded.as_deref())
                ),
                Some(span.clone()),
            );
            d.help =
                Some("the program or its policies changed since the trace was recorded".into());
            Err(d.into())
        }
        _ => Ok(()),
    }
}
/// The declaration of an `any` arm's binding, which the resolver placed at the arm's answer.
fn binding_name<B>(choice: &Choice<B>) -> Option<Spanned<String>> {
    match &choice.answer.node {
        Answer::Any(name) => Some(Spanned {
            node: name.clone(),
            span: choice.answer.span.clone(),
        }),
        Answer::Label(_) => None,
    }
}
fn prelude() -> Vec<Value> {
    PRELUDE
        .iter()
        .map(|n| {
            if *n == "None" {
                Value::none()
            } else {
                Value::Native((*n).into())
            }
        })
        .collect()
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
    if matches!(op, Eq | Ne)
        && std::mem::discriminant(&a) == std::mem::discriminant(&b)
        && matches!(
            a,
            Value::Unit
                | Value::List(_)
                | Value::Map(_)
                | Value::Record(_)
                | Value::Variant { .. }
                | Value::Json(_)
        )
    {
        return Ok(Value::Bool(if *op == Eq { a == b } else { a != b }));
    }
    match (a, b) {
        (Value::Duration(a), Value::Duration(b)) => match op {
            Add => a
                .checked_add(b)
                .map(Value::Duration)
                .ok_or_else(|| overflow(span)),
            Sub => a
                .checked_sub(b)
                .map(Value::Duration)
                .ok_or_else(|| overflow(span)),
            Rem if b == 0 => Err(zero(span)),
            Rem => Ok(Value::Duration(a % b)),
            Div if b == 0 => Err(zero(span)),
            Div => Ok(Value::Float(a as f64 / b as f64)),
            Eq => Ok(Value::Bool(a == b)),
            Ne => Ok(Value::Bool(a != b)),
            Lt => Ok(Value::Bool(a < b)),
            Le => Ok(Value::Bool(a <= b)),
            Gt => Ok(Value::Bool(a > b)),
            Ge => Ok(Value::Bool(a >= b)),
            _ => Err(mismatch(span)),
        },
        // Durations scale by numbers, rounded to the nanosecond.
        (Value::Duration(d), n @ (Value::Int(_) | Value::Float(_)))
        | (n @ (Value::Int(_) | Value::Float(_)), Value::Duration(d))
            if matches!(op, Mul)
                || (matches!(op, Div) && matches!(n, Value::Int(_) | Value::Float(_))) =>
        {
            let factor = match n {
                Value::Int(i) => i as f64,
                Value::Float(f) => f,
                _ => 0.0,
            };
            let scaled = match op {
                Mul => d as f64 * factor,
                _ if factor == 0.0 => return Err(zero(span)),
                _ => d as f64 / factor,
            };
            if scaled.is_finite() && scaled.abs() < i64::MAX as f64 {
                Ok(Value::Duration(scaled.round() as i64))
            } else {
                Err(overflow(span))
            }
        }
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
    fn finished_ticks_and_iterations_give_their_frames_back() {
        // 20,000 loop iterations with calls, then 20,000 robot ticks that each make closures
        // they do not keep: afterwards only the program's own frames remain.
        let src = "import list.{map}\nfn twice(n: Int) -> Int { let m = n * 2 return m }\nlet total = 0\nfor i in 0..20000 { let x = twice(i) total = total + x }\nrobot R {\n  let n = 0\n  every 1ms {\n    n = n + 1\n    let ys = map([1, 2, 3], |x| x + n)\n    if n == 20000 { stop(\"done\") }\n  }\n}\nprint(total)\n";
        let mut out = Vec::new();
        let mut interpreter = Interpreter::new(&UniformJudge, &mut out)
            .with_clock(Arc::new(crate::clock::VirtualClock::default()));
        interpreter.run(&parse(src).unwrap()).unwrap();
        assert!(
            interpreter.frames.len() < 8,
            "{} frames",
            interpreter.frames.len()
        );
        drop(interpreter);
        assert_eq!(String::from_utf8(out).unwrap(), "399980000\n");
    }
    #[test]
    fn arithmetic_and_control_flow() {
        let src = include_str!("../examples/arith.sway");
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
