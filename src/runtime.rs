use crate::diag::Diagnostic;
use std::{collections::HashMap, path::Path};

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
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
}
pub trait Judge {
    /// `subject` is the evaluated subject rendered with Value's Display formatting.
    fn judge(&self, subject: &str, predicate: &str, answers: &[&str]) -> Distribution;
}

type Script = HashMap<String, HashMap<String, HashMap<String, f64>>>;
#[derive(Debug, Clone)]
pub struct ScriptedJudge {
    script: Script,
}
impl ScriptedJudge {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, Diagnostic> {
        let path = path.as_ref();
        let error = |message: String| {
            Diagnostic::error("J001", format!("{}: {message}", path.display()), None)
        };
        let source = std::fs::read_to_string(path).map_err(|e| error(e.to_string()))?;
        let script = serde_json::from_str(&source).map_err(|e| error(e.to_string()))?;
        Ok(Self { script })
    }
}
impl Judge for ScriptedJudge {
    fn judge(&self, subject: &str, predicate: &str, answers: &[&str]) -> Distribution {
        match self
            .script
            .get(predicate)
            .and_then(|entries| entries.get(subject))
        {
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
}
#[derive(Debug, Clone, Copy)]
pub struct UniformJudge;
impl Judge for UniformJudge {
    fn judge(&self, _subject: &str, _predicate: &str, answers: &[&str]) -> Distribution {
        Distribution::uniform(answers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn script_lookup() {
        let judge = ScriptedJudge {
            script: serde_json::from_str(r#"{"prime":{"7":{"yes":0.97,"no":0.03}}}"#).unwrap(),
        };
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
