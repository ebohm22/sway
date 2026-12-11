//! Judgments as the interpreter sees them: questions, distributions and the `Judge` trait.
use crate::diag::Diagnostic;
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Distribution(pub Vec<(String, f64)>);
impl Distribution {
    pub fn p(&self, answer: &str) -> f64 {
        self.0
            .iter()
            .find(|(name, _)| name == answer)
            .map_or(0.0, |(_, p)| *p)
    }
    pub fn uniform(answers: &[&str]) -> Self {
        Self(
            answers
                .iter()
                .map(|a| ((*a).to_owned(), 1.0 / answers.len() as f64))
                .collect(),
        )
    }
    /// The same distribution over exactly `answers`, in their order; others become 0.
    pub fn aligned(&self, answers: &[String]) -> Self {
        Self(answers.iter().map(|a| (a.clone(), self.p(a))).collect())
    }
}

/// 64-bit FNV-1a in hex: a stable fingerprint (Rust's own hashers may change between
/// releases, and traces must compare across builds).
pub fn fingerprint(bytes: &[u8]) -> String {
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    format!("{hash:016x}")
}

/// How a question is put to backends that distinguish question types (Jev).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Form {
    Choice,
    Noul,
}

/// A judge's question text from sway.toml `[judges.<name>]`.
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JudgeSettings {
    pub instructions: Option<String>,
    /// Descriptions of answers, by label.
    #[serde(default)]
    pub answers: BTreeMap<String, String>,
    pub form: Option<Form>,
}

/// What a judge declaration asks, independent of the arguments of a call. Its fingerprint
/// identifies the question in traces, so replay notices when a question changes.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Schema {
    pub name: String,
    /// Parameter names with their types as written.
    pub params: Vec<(String, String)>,
    pub answers: Vec<String>,
    pub instructions: Option<String>,
    pub descriptions: BTreeMap<String, String>,
    pub form: Form,
    #[serde(skip)]
    pub fingerprint: String,
}
impl Schema {
    pub fn new(
        name: &str,
        params: Vec<(String, String)>,
        answers: Vec<String>,
        settings: Option<&JudgeSettings>,
    ) -> Result<Self, String> {
        let settings = settings.cloned().unwrap_or_default();
        if let Some(label) = settings.answers.keys().find(|l| !answers.contains(l)) {
            return Err(format!("judge '{name}' has no answer '{label}'"));
        }
        let yes_no =
            answers.len() == 2 && ["yes", "no"].iter().all(|a| answers.iter().any(|x| x == a));
        let form = match settings.form {
            Some(Form::Noul) if !yes_no => {
                return Err(format!(
                    "judge '{name}' can use form = \"noul\" only with answers (yes | no)"
                ))
            }
            Some(form) => form,
            None if yes_no => Form::Noul,
            None => Form::Choice,
        };
        let mut schema = Self {
            name: name.to_owned(),
            params,
            answers,
            instructions: settings.instructions,
            descriptions: settings.answers,
            form,
            fingerprint: String::new(),
        };
        let canonical = serde_json::to_string(&schema).unwrap_or_default();
        schema.fingerprint = fingerprint(canonical.as_bytes());
        Ok(schema)
    }
    /// The question of a v0 `decide x is p`: the arms name the answers.
    pub fn inline(predicate: &str, answers: Vec<String>) -> Self {
        let params = vec![("subject".to_owned(), "_".to_owned())];
        Self::new(predicate, params, answers, None).unwrap_or_else(|_| unreachable!())
    }
    pub fn yes_no(&self) -> bool {
        self.answers.len() == 2
            && ["yes", "no"]
                .iter()
                .all(|a| self.answers.iter().any(|x| x == a))
    }
    /// The question text: sway.toml's instructions, or one derived from the names.
    pub fn instructions(&self) -> String {
        if let Some(text) = &self.instructions {
            return text.clone();
        }
        let subject = self
            .params
            .iter()
            .map(|(name, _)| format!("`{name}`"))
            .collect::<Vec<_>>()
            .join(" and ");
        let name = self.name.replace('_', " ");
        if self.yes_no() {
            format!("Is {subject} {name}?")
        } else {
            format!("What is the {name} of {subject}?")
        }
    }
}

/// One question as asked: the schema and the arguments of this call.
#[derive(Debug, Clone, PartialEq)]
pub struct Question {
    pub schema: Arc<Schema>,
    /// The judge's parameters as JSON: all that a backend sees of the program.
    pub arguments: serde_json::Map<String, serde_json::Value>,
    /// The arguments rendered with Value's Display format and joined by ", ": the key
    /// v0 judge scripts use, so `judge prime(n: Int)` reads the same entries as
    /// `decide n is prime`.
    pub subject: String,
    /// Fingerprint of the arguments.
    pub inputs: String,
}
impl Question {
    pub fn new(
        schema: Arc<Schema>,
        arguments: serde_json::Map<String, serde_json::Value>,
        subject: String,
    ) -> Self {
        let json = serde_json::to_string(&arguments).unwrap_or_default();
        Self {
            inputs: fingerprint(json.as_bytes()),
            schema,
            arguments,
            subject,
        }
    }
    pub fn name(&self) -> &str {
        &self.schema.name
    }
    pub fn answers(&self) -> &[String] {
        &self.schema.answers
    }
}

/// A decide arm as the router sees it: an answer label (None for `any`) and its threshold.
#[derive(Debug, Clone, PartialEq)]
pub struct Arm {
    pub answer: Option<String>,
    pub threshold: f64,
}
/// Whether the distribution selects some arm. A plain read (no arms) takes any answer.
pub fn decisive(distribution: &Distribution, arms: &[Arm]) -> bool {
    arms.is_empty()
        || arms.iter().any(|arm| match &arm.answer {
            Some(answer) => distribution.p(answer) >= arm.threshold,
            None => distribution.0.iter().any(|(_, p)| *p >= arm.threshold),
        })
}

/// How one backend fared on one question.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Attempt {
    pub backend: String,
    pub latency_ms: f64,
    /// `decisive`, `undecided`, `skipped`, or `error: <message>`; `cached` is prefixed
    /// when a speculative answer from an earlier request was used.
    pub result: String,
}
/// The answer to one question, and how it was obtained.
#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    pub distribution: Distribution,
    pub backend: String,
    pub model: Option<String>,
    pub latency: Duration,
    pub cached: bool,
    pub attempts: Vec<Attempt>,
    /// No answer arrived within the decide's deadline; the decide takes its late arm.
    pub late: bool,
    /// The deadline the answer had, if any.
    pub within: Option<Duration>,
    /// When replaying: the decision the trace recorded for this judgment.
    pub recorded: Option<Option<String>>,
}
/// An answer that arrived after its decide's deadline: traced, never used.
#[derive(Debug, Clone, PartialEq)]
pub struct LateAnswer {
    pub question: String,
    pub subject: String,
    pub backend: String,
    pub latency: Duration,
    pub distribution: Distribution,
}
pub fn millis(duration: Duration) -> f64 {
    (duration.as_secs_f64() * 1e6).round() / 1e3
}

pub trait Judge {
    /// `subject` is the evaluated subject rendered with Value's Display formatting.
    fn judge(&self, subject: &str, predicate: &str, answers: &[&str]) -> Distribution;
    /// Answer a question. Backends that use structured arguments override this.
    fn ask(&self, question: &Question) -> Distribution {
        let answers: Vec<&str> = question.answers().iter().map(String::as_str).collect();
        self.judge(&question.subject, question.name(), &answers)
    }
    /// The name traces record as the answering backend.
    fn name(&self) -> &str {
        "judge"
    }
    /// Called once per judge declaration, before its questions are asked.
    fn declare(&self, _schema: &Arc<Schema>) {}
    /// Answer a question for a decide with these arms, or for a plain read (no arms),
    /// within the decide's deadline if it has one.
    fn consult(
        &self,
        question: &Question,
        _arms: &[Arm],
        _within: Option<Duration>,
    ) -> Result<Verdict, Diagnostic> {
        let start = Instant::now();
        let distribution = self.ask(question).aligned(question.answers());
        Ok(Verdict {
            distribution,
            backend: self.name().to_owned(),
            model: None,
            latency: start.elapsed(),
            cached: false,
            attempts: vec![],
            late: false,
            within: _within,
            recorded: None,
        })
    }
    /// Answers that arrived after their deadline since the last call.
    fn late_answers(&self) -> Vec<LateAnswer> {
        vec![]
    }
}

/// One distribution, or a sequence given in turn to repeated asks (and then repeated).
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(untagged)]
enum Entry {
    One(HashMap<String, f64>),
    Sequence(Vec<HashMap<String, f64>>),
}
type Script = HashMap<String, HashMap<String, Entry>>;
#[derive(Debug)]
pub struct ScriptedJudge {
    script: Script,
    /// Asks so far per (predicate, subject), for sequences.
    asked: Mutex<HashMap<(String, String), usize>>,
}
impl ScriptedJudge {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, Diagnostic> {
        let path = path.as_ref();
        let error = |message: String| {
            Diagnostic::error("J001", format!("{}: {message}", path.display()), None)
        };
        let source = std::fs::read_to_string(path).map_err(|e| error(e.to_string()))?;
        let script = serde_json::from_str(&source).map_err(|e| error(e.to_string()))?;
        Ok(Self {
            script,
            asked: Mutex::default(),
        })
    }
}
impl Judge for ScriptedJudge {
    fn judge(&self, subject: &str, predicate: &str, answers: &[&str]) -> Distribution {
        let entry = self
            .script
            .get(predicate)
            .and_then(|entries| entries.get(subject))
            .and_then(|entry| match entry {
                Entry::One(entry) => Some(entry),
                Entry::Sequence(entries) => {
                    let mut asked = self.asked.lock().unwrap_or_else(|e| e.into_inner());
                    let count = asked.entry((predicate.into(), subject.into())).or_default();
                    let entry = entries.get(*count % entries.len().max(1));
                    *count += 1;
                    entry
                }
            });
        match entry {
            Some(entry) => Distribution(
                answers
                    .iter()
                    .map(|answer| {
                        (
                            (*answer).to_owned(),
                            entry.get(*answer).copied().unwrap_or(0.0),
                        )
                    })
                    .collect(),
            ),
            None => Distribution::uniform(answers),
        }
    }
    fn name(&self) -> &str {
        "scripted"
    }
}
#[derive(Debug, Clone, Copy)]
pub struct UniformJudge;
impl Judge for UniformJudge {
    fn judge(&self, _subject: &str, _predicate: &str, answers: &[&str]) -> Distribution {
        Distribution::uniform(answers)
    }
    fn name(&self) -> &str {
        "uniform"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn script_lookup() {
        let judge = ScriptedJudge {
            script: serde_json::from_str(
                r#"{"prime":{"7":{"yes":0.97,"no":0.03},"9":[{"yes":1},{"no":1}]}}"#,
            )
            .unwrap(),
            asked: Mutex::default(),
        };
        let turns: Vec<f64> = (0..3)
            .map(|_| judge.judge("9", "prime", &["yes"]).p("yes"))
            .collect();
        assert_eq!(turns, [1.0, 0.0, 1.0]);
        assert_eq!(
            judge.judge("7", "prime", &["no", "yes"]).0,
            vec![("no".into(), 0.03), ("yes".into(), 0.97)]
        );
        assert_eq!(
            judge.judge("8", "prime", &["yes", "no"]),
            Distribution::uniform(&["yes", "no"])
        );
        assert_eq!(
            judge.judge("7", "other", &["yes", "no"]),
            Distribution::uniform(&["yes", "no"])
        );
        assert_eq!(judge.judge("7", "prime", &["maybe"]).p("maybe"), 0.0);
        assert_eq!(Distribution::uniform(&[]), Distribution(vec![]));
        assert_eq!(Distribution::uniform(&["yes"]).p("missing"), 0.0);
    }
    #[test]
    fn file_errors_and_unvalidated_numbers() {
        let path = std::env::temp_dir().join(format!("sway-judge-{}.json", std::process::id()));
        for input in ["{", r#"{"p":{"s":{"yes":"wrong"}}}"#] {
            std::fs::write(&path, input).unwrap();
            let d = ScriptedJudge::from_file(&path).unwrap_err();
            assert_eq!(d.code, "J001");
            assert!(d.message.contains(&path.display().to_string()));
        }
        std::fs::write(&path, r#"{"p":{"s":{"yes":1.5,"no":-0.5}}}"#).unwrap();
        assert_eq!(
            ScriptedJudge::from_file(&path)
                .unwrap()
                .judge("s", "p", &["yes"])
                .p("yes"),
            1.5
        );
        std::fs::remove_file(&path).unwrap();
        assert_eq!(ScriptedJudge::from_file(&path).unwrap_err().code, "J001");
    }
}
