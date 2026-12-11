pub type Span = std::ops::Range<usize>; // byte offsets into the source

#[derive(Debug, Clone, PartialEq)]
pub struct Spanned<T> {
    pub node: T,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Copy, Eq, PartialOrd, Ord)]
pub enum Tier {
    Exact,
    Judged,
    Generated,
} // also derive Copy, Eq, PartialOrd, Ord

#[derive(Debug, Clone, PartialEq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}
#[derive(Debug, Clone, PartialEq)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Int(i64),
    Float(f64),
    /// Nanoseconds, from a literal like `100ms`.
    Duration(i64),
    Str(String),
    Bool(bool),
    Var(String),
    Unit,
    List(Vec<Spanned<Expr>>),
    Record(Vec<(Spanned<String>, Spanned<Expr>)>),
    Call {
        callee: Box<Spanned<Expr>>,
        args: Vec<Spanned<Expr>>,
    },
    Member {
        object: Box<Spanned<Expr>>,
        field: Spanned<String>,
    },
    Index {
        object: Box<Spanned<Expr>>,
        index: Box<Spanned<Expr>>,
    },
    Closure {
        params: Vec<Spanned<String>>,
        body: Box<Spanned<Expr>>,
    },
    Match {
        value: Box<Spanned<Expr>>,
        arms: Vec<MatchArm>,
    },
    /// `decide <judged value> { ... }` used as an expression; arm bodies are expressions.
    Decision(Decision<Spanned<Expr>>),
    /// `value.top()`: the most likely answer of a judged value.
    Top(Box<Spanned<Expr>>),
    /// `value.p(answer)`: the probability a judged value assigns to one answer label.
    Probability {
        value: Box<Spanned<Expr>>,
        answer: Spanned<String>,
    },
    /// `f<T>`: a standard-library function applied to types, as in `replay<Reading>(path)`.
    Generic {
        callee: Box<Spanned<Expr>>,
        types: Vec<Type>,
    },
    Try(Box<Spanned<Expr>>),
    Unary {
        op: UnOp,
        expr: Box<Spanned<Expr>>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Spanned<Expr>>,
        rhs: Box<Spanned<Expr>>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Arm {
    pub answer: Spanned<String>,
    pub threshold: Spanned<f64>,
    pub body: Vec<Spanned<Stmt>>,
}

/// An arm threshold in a judged decision: a literal probability or a named policy.
#[derive(Debug, Clone, PartialEq)]
pub enum Threshold {
    Value(f64),
    Policy(String),
}
/// What a judged decision arm matches: one answer label, or `any c`, which binds the answer.
#[derive(Debug, Clone, PartialEq)]
pub enum Answer {
    Label(String),
    Any(String),
}
#[derive(Debug, Clone, PartialEq)]
pub struct Choice<B> {
    /// For `Answer::Any` the span is the binding's, which is where it is declared.
    pub answer: Spanned<Answer>,
    pub threshold: Spanned<Threshold>,
    /// `hold >= 0.7`: once the arm is selected it stays selected down to this threshold.
    pub hold: Option<Spanned<Threshold>>,
    /// `stable 3 ticks`: the arm fires once its answer cleared the threshold this many
    /// evaluations in a row.
    pub stable: Option<Stable>,
    pub body: B,
}
#[derive(Debug, Clone, PartialEq)]
pub struct Stable {
    pub ticks: Spanned<i64>,
    /// `by obj.id`: count separately for each value of the key.
    pub by: Option<Box<Spanned<Expr>>>,
}
/// A decision over a judged value; `B` is a statement block or an expression.
#[derive(Debug, Clone, PartialEq)]
pub struct Decision<B> {
    pub subject: Box<Spanned<Expr>>,
    /// `within 30ms`: how long the decide may wait for its judgment.
    pub within: Option<Box<Spanned<Expr>>>,
    pub choices: Vec<Choice<B>>,
    pub unsure: Option<Box<B>>,
    /// Taken when the judgment misses the `within` deadline.
    pub late: Option<Box<B>>,
}
/// How an `on` handler receives messages that arrive faster than it runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delivery {
    /// Keep only the newest message (the default).
    Latest,
    /// Keep up to n messages, dropping the oldest.
    Queue(usize),
    /// Drop messages that arrive while the robot is busy.
    Drop,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Let {
        name: Spanned<String>,
        value: Spanned<Expr>,
    },
    Assign {
        name: Spanned<String>,
        value: Spanned<Expr>,
    },
    Print(Spanned<Expr>),
    For {
        var: Spanned<String>,
        start: Spanned<Expr>,
        end: Spanned<Expr>,
        body: Vec<Spanned<Stmt>>,
    },
    If {
        cond: Spanned<Expr>,
        then_body: Vec<Spanned<Stmt>>,
        else_body: Option<Vec<Spanned<Stmt>>>,
    },
    Decide {
        subject: Spanned<Expr>,
        predicate: Spanned<String>,
        arms: Vec<Arm>,
        unsure: Option<Vec<Spanned<Stmt>>>,
    },
    Decision(Decision<Program>),
    /// `judge name(params) -> ~Answer`: a typed question answered by a judge backend.
    Judge {
        name: Spanned<String>,
        params: Vec<Parameter>,
        answer: Spanned<Type>,
    },
    /// `policy name = 0.9`: a named threshold, overridable in sway.toml.
    Policy {
        name: Spanned<String>,
        value: Spanned<f64>,
    },
    /// `robot Name { ... }`: its `every` and `on` behaviors run after its statements,
    /// until `stop(reason)`.
    Robot {
        name: Spanned<String>,
        body: Program,
    },
    /// `every 100ms { ... }`, directly inside a robot.
    Every {
        period: Spanned<Expr>,
        body: Program,
    },
    /// `on stream as message [latest | queue(n) | drop] { ... }`, directly inside a robot.
    On {
        stream: Spanned<Expr>,
        binding: Spanned<String>,
        delivery: Delivery,
        body: Program,
    },
    TypedLet {
        name: Spanned<String>,
        ty: Type,
        value: Spanned<Expr>,
    },
    Function {
        name: Spanned<String>,
        params: Vec<Parameter>,
        result: Type,
        body: Program,
    },
    Struct {
        name: Spanned<String>,
        fields: Vec<Parameter>,
    },
    Enum {
        name: Spanned<String>,
        variants: Vec<Variant>,
    },
    Import {
        module: Spanned<String>,
        names: Vec<Spanned<String>>,
    },
    While {
        cond: Spanned<Expr>,
        body: Program,
    },
    Each {
        var: Spanned<String>,
        iterable: Spanned<Expr>,
        body: Program,
    },
    Return(Option<Spanned<Expr>>),
    Break,
    Continue,
    Expression(Spanned<Expr>),
    Module {
        name: String,
        body: Program,
    },
    Skip,
}

pub type Program = Vec<Spanned<Stmt>>;

impl Tier {
    pub fn join(self, o: Tier) -> Tier {
        self.max(o)
    }
}

#[cfg(test)]
mod tests {
    use super::Tier;
    #[test]
    fn join_uses_higher_tier() {
        assert_eq!(Tier::Exact.join(Tier::Judged), Tier::Judged);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
    Int,
    Float,
    Bool,
    Str,
    Unit,
    Json,
    List(Box<Type>),
    Map(Box<Type>, Box<Type>),
    Optional(Box<Type>),
    Result(Box<Type>, Box<Type>),
    Record(std::collections::BTreeMap<String, Type>),
    Named(String),
    Function(Vec<Type>, Box<Type>),
    /// Internal inference placeholder, never accepted as a source annotation.
    Unknown,
    Native(String),
    EnumNamespace(String),
    /// `~T`: a judged value, a distribution over the answers of `T`.
    Judged(Box<Type>),
    /// `(yes | no)`: an inline set of answer labels.
    Union(Vec<String>),
    /// The type of a `policy` name; usable wherever a Float is.
    Policy,
    Duration,
    /// Messages arriving over time, handled by `on`.
    Stream(Box<Type>),
    /// Internal: a standard-library function applied to types (`replay<Reading>`).
    Generic(String, Vec<Type>),
}

impl std::fmt::Display for Type {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let list = |f: &mut std::fmt::Formatter<'_>, types: &[Type]| {
            types.iter().enumerate().try_for_each(|(i, t)| {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{t}")
            })
        };
        match self {
            Type::Int => write!(f, "Int"),
            Type::Float => write!(f, "Float"),
            Type::Bool => write!(f, "Bool"),
            Type::Str => write!(f, "Str"),
            Type::Unit => write!(f, "Unit"),
            Type::Json => write!(f, "Json"),
            Type::List(t) => write!(f, "List<{t}>"),
            Type::Map(k, v) => write!(f, "Map<{k}, {v}>"),
            Type::Optional(t) => write!(f, "{t}?"),
            Type::Result(t, e) => write!(f, "Result<{t}, {e}>"),
            Type::Record(fields) => {
                write!(f, "{{")?;
                for (i, (name, t)) in fields.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{name}: {t}")?;
                }
                write!(f, "}}")
            }
            // Checked names carry a unique `@offset` suffix; show only the source name.
            Type::Named(name) => write!(f, "{}", name.split('@').next().unwrap_or(name)),
            Type::Function(params, result) => {
                write!(f, "fn(")?;
                list(f, params)?;
                write!(f, ") -> {result}")
            }
            Type::Unknown => write!(f, "_"),
            Type::Native(name) => write!(f, "{name}"),
            Type::EnumNamespace(name) => {
                write!(f, "enum {}", name.split('@').next().unwrap_or(name))
            }
            Type::Judged(t) => write!(f, "~{t}"),
            Type::Union(labels) => write!(f, "({})", labels.join(" | ")),
            Type::Policy => write!(f, "Policy"),
            Type::Duration => write!(f, "Duration"),
            Type::Stream(t) => write!(f, "Stream<{t}>"),
            Type::Generic(name, types) => {
                write!(f, "{name}<")?;
                list(f, types)?;
                write!(f, ">")
            }
        }
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct Parameter {
    pub name: Spanned<String>,
    pub ty: Type,
}
#[derive(Debug, Clone, PartialEq)]
pub struct Variant {
    pub name: Spanned<String>,
    pub payload: Vec<Type>,
}
#[derive(Debug, Clone, PartialEq)]
pub enum Pattern {
    Wildcard,
    Variant {
        name: String,
        bindings: Vec<Spanned<String>>,
    },
    Bool(bool),
}
#[derive(Debug, Clone, PartialEq)]
pub struct MatchArm {
    pub pattern: Spanned<Pattern>,
    pub value: Spanned<Expr>,
}
