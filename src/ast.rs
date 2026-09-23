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
    Str(String),
    Bool(bool),
    Var(String),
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
