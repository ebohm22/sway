//! Local ONNX classifiers: the offline judge that answers first on the robot.
//!
//! Each configured judge has a model file and a list of argument paths (`obj.width`) whose
//! numbers form the model's input row. The model's output is one score per answer label.
use super::{Backend, Failure, Reply};
use crate::{
    onnx::{Model, Tensor},
    runtime::{fingerprint, Distribution, Question, Schema},
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalConfig {
    /// The combined model fingerprint to require (`onnx-...`), like a network pin.
    pub version: Option<String>,
    #[serde(default)]
    pub judges: BTreeMap<String, LocalJudge>,
}
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalJudge {
    /// The ONNX file, relative to the project directory.
    pub model: PathBuf,
    /// Argument paths whose numbers (or booleans, or arrays of numbers) form the input row.
    pub inputs: Vec<String>,
    /// The graph output holding the scores; the first output by default.
    pub output: Option<String>,
    /// `probabilities` (default) or `logits`.
    #[serde(default)]
    pub scores: Scores,
    /// Temperature scaling from calibration: probabilities become softmax(log p / T).
    pub temperature: Option<f64>,
    /// The answer label of each output score; the judge's answers in order by default.
    /// A single score with one label is the probability of that label, the other answer of
    /// a two-answer judge taking the rest (a sigmoid classifier).
    pub labels: Option<Vec<String>>,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Scores {
    #[default]
    Probabilities,
    Logits,
}

struct Loaded {
    model: Model,
    config: LocalJudge,
    output: String,
    /// Feed a [features] row instead of [1, features].
    flat: bool,
    /// The declared number of features, when the model states it.
    width: Option<usize>,
}
pub struct Local {
    judges: HashMap<String, Loaded>,
    version: String,
}
impl Local {
    /// Load every model; paths are relative to `root`.
    pub fn new(config: &LocalConfig, root: &Path) -> Result<Self, String> {
        let mut judges = HashMap::new();
        let mut prints = vec![];
        for (name, judge) in &config.judges {
            let path = root.join(&judge.model);
            let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            prints.push(format!("{name}={}", fingerprint(&bytes)));
            let model = Model::load(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
            let output = match &judge.output {
                Some(o) if model.outputs().contains(o) => o.clone(),
                Some(o) => return Err(format!("{}: no output named {o}", path.display())),
                None => model.outputs()[0].clone(),
            };
            let dims = match model.inputs() {
                [input] => input.dims.clone().unwrap_or_default(),
                inputs => {
                    return Err(format!(
                        "{}: local judges need a model with one input, not {}",
                        path.display(),
                        inputs.len()
                    ))
                }
            };
            judges.insert(
                name.clone(),
                Loaded {
                    model,
                    config: judge.clone(),
                    output,
                    flat: dims.len() == 1,
                    width: dims.last().copied().flatten(),
                },
            );
        }
        let version = format!("onnx-{}", fingerprint(prints.join(",").as_bytes()));
        if let Some(pinned) = &config.version {
            if *pinned != version {
                return Err(format!(
                    "model files changed: sway.toml pins {pinned} but the models are {version}"
                ));
            }
        }
        Ok(Self { judges, version })
    }
    pub fn version(&self) -> &str {
        &self.version
    }
    fn features(
        judge: &LocalJudge,
        arguments: &serde_json::Map<String, Value>,
    ) -> Result<Vec<f32>, String> {
        let mut row = vec![];
        for path in &judge.inputs {
            let mut value = arguments
                .get(path.split('.').next().unwrap_or_default())
                .ok_or_else(|| format!("no argument for input {path}"))?;
            for part in path.split('.').skip(1) {
                value = match value {
                    Value::Array(items) => part.parse::<usize>().ok().and_then(|i| items.get(i)),
                    other => other.get(part),
                }
                .ok_or_else(|| format!("no value at input {path}"))?;
            }
            push_numbers(value, &mut row).map_err(|e| format!("input {path}: {e}"))?;
        }
        Ok(row)
    }
    fn distribution(&self, loaded: &Loaded, question: &Question) -> Result<Distribution, String> {
        let row = Self::features(&loaded.config, &question.arguments)?;
        let shape = if loaded.flat {
            vec![row.len()]
        } else {
            vec![1, row.len()]
        };
        let output = loaded.model.run(Tensor::new(shape, row)?, &loaded.output)?;
        let answers = question.answers();
        let labels = loaded
            .config
            .labels
            .clone()
            .unwrap_or_else(|| answers.to_vec());
        if let Some(label) = labels.iter().find(|l| !answers.contains(l)) {
            return Err(format!(
                "label '{label}' is not an answer of {}",
                question.name()
            ));
        }
        let scores: Vec<f64> = output.data.iter().map(|v| f64::from(*v)).collect();
        let temperature = loaded.config.temperature.unwrap_or(1.0);
        let probabilities: Vec<(String, f64)> = match (scores.as_slice(), labels.as_slice()) {
            // One score for one label of a two-answer judge: a sigmoid classifier.
            ([score], [label]) if answers.len() == 2 => {
                let logit = match loaded.config.scores {
                    Scores::Logits => *score,
                    Scores::Probabilities => (score.clamp(1e-12, 1.0 - 1e-12)
                        / (1.0 - score.clamp(1e-12, 1.0 - 1e-12)))
                    .ln(),
                };
                let p = 1.0 / (1.0 + (-logit / temperature).exp());
                let other = answers
                    .iter()
                    .find(|a| *a != label)
                    .cloned()
                    .unwrap_or_default();
                vec![(label.clone(), p), (other, 1.0 - p)]
            }
            _ if scores.len() != labels.len() => {
                return Err(format!(
                    "the model gives {} scores for {} labels",
                    scores.len(),
                    labels.len()
                ))
            }
            _ => {
                let logits: Vec<f64> = match loaded.config.scores {
                    Scores::Logits => scores,
                    Scores::Probabilities if temperature == 1.0 => {
                        return Ok(
                            Distribution(labels.into_iter().zip(scores).collect()).aligned(answers)
                        )
                    }
                    Scores::Probabilities => scores.iter().map(|p| p.max(1e-12).ln()).collect(),
                };
                let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = logits
                    .iter()
                    .map(|z| ((z - max) / temperature).exp())
                    .collect();
                let sum: f64 = exps.iter().sum();
                labels
                    .into_iter()
                    .zip(exps.into_iter().map(|e| e / sum))
                    .collect()
            }
        };
        Ok(Distribution(probabilities).aligned(answers))
    }
}
fn push_numbers(value: &Value, row: &mut Vec<f32>) -> Result<(), String> {
    match value {
        Value::Number(n) => row.push(n.as_f64().ok_or("not a number")? as f32),
        Value::Bool(b) => row.push(f32::from(u8::from(*b))),
        Value::Array(items) => {
            for item in items {
                push_numbers(item, row)?;
            }
        }
        other => return Err(format!("{other} is not a number")),
    }
    Ok(())
}
impl Backend for Local {
    fn kind(&self) -> &'static str {
        "local"
    }
    fn blocks(&self) -> bool {
        true
    }
    /// A dry run of every model on zeros checks that its operators are supported.
    fn start(&self) -> Result<Vec<String>, String> {
        for (name, loaded) in &self.judges {
            let Some(width) = loaded.width else { continue };
            let shape = if loaded.flat {
                vec![width]
            } else {
                vec![1, width]
            };
            loaded
                .model
                .run(Tensor::new(shape, vec![0.0; width])?, &loaded.output)
                .map_err(|e| format!("model for {name}: {e}"))?;
        }
        Ok(vec![])
    }
    fn answer(&self, question: &Question, _: &[Arc<Schema>]) -> Result<Reply, Failure> {
        let Some(loaded) = self.judges.get(question.name()) else {
            return Err(Failure::Unsupported);
        };
        Ok(Reply {
            distribution: self.distribution(loaded, question)?,
            model: Some(self.version.clone()),
            extra: vec![],
            delay: Duration::ZERO,
        })
    }
}
