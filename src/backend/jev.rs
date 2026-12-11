//! TypeSafe's Jev, a System One decision model (https://docs.typesafe.ai/api).
//!
//! A judge's arguments are the request's `state`; each question is a Noul (yes/no) or a
//! Choice over the answer labels. Jev evaluates every question of a request against the
//! state in parallel, so questions over the same arguments go out together.
use super::{
    http::{Http, NetworkConfig},
    Backend, Failure, Reply,
};
use crate::runtime::{Distribution, Form, Question, Schema};
use serde_json::{json, Map, Value};
use std::{sync::Arc, time::Duration};

pub const DEFAULT_MODEL: &str = "jev-1.13.0";
const DEFAULT_BASE: &str = "https://api.typesafe.ai";

pub struct Jev {
    http: Http,
    model: String,
    version: String,
    strict: bool,
    fan_out: bool,
}
impl Jev {
    pub fn new(config: &NetworkConfig) -> Result<Self, String> {
        let key = config.api_key("TYPESAFE_API_KEY")?;
        let (model, version) = config.pin(DEFAULT_MODEL);
        let base = config.base_url("TYPESAFE_BASE_URL", DEFAULT_BASE);
        let timeout = Duration::from_millis(config.timeout_ms.unwrap_or(2_000));
        Ok(Self {
            http: Http::new(base, &key, timeout, config.retries),
            model,
            version,
            strict: !config.allow_version_change,
            fan_out: config.fan_out.unwrap_or(true),
        })
    }
    /// The request form of a question.
    pub fn question(schema: &Schema) -> Value {
        let instructions = schema.instructions();
        match schema.form {
            Form::Noul => {
                let mut question = json!({"type": "noul", "instructions": instructions});
                let mut criteria = Map::new();
                for (label, key) in [("yes", "true"), ("no", "false")] {
                    if let Some(text) = schema.descriptions.get(label) {
                        criteria.insert(key.into(), text.clone().into());
                    }
                }
                if !criteria.is_empty() {
                    question["criteria"] = criteria.into();
                }
                question
            }
            Form::Choice => {
                let criteria: Map<String, Value> = schema
                    .answers
                    .iter()
                    .map(|a| {
                        let text = schema.descriptions.get(a).cloned();
                        (a.clone(), text.map_or(Value::Null, Value::String))
                    })
                    .collect();
                json!({"type": "choice", "instructions": instructions, "criteria": criteria})
            }
        }
    }
    /// The distribution in an answer: a Noul's `noul` is P(yes).
    pub fn distribution(answer: &Value, schema: &Schema) -> Result<Distribution, String> {
        match answer["type"].as_str() {
            Some("noul") if schema.yes_no() => {
                let yes = answer["noul"]
                    .as_f64()
                    .ok_or("a noul answer has no number")?;
                let pairs = [("yes".to_owned(), yes), ("no".to_owned(), 1.0 - yes)];
                Ok(Distribution(pairs.into_iter().collect()).aligned(&schema.answers))
            }
            Some("choice") => {
                let probabilities = answer["probabilities"]
                    .as_object()
                    .ok_or("a choice answer has no probabilities")?;
                Ok(Distribution(
                    schema
                        .answers
                        .iter()
                        .map(|a| {
                            (
                                a.clone(),
                                probabilities.get(a).and_then(Value::as_f64).unwrap_or(0.0),
                            )
                        })
                        .collect(),
                ))
            }
            _ => Err(format!("unexpected answer for '{}': {answer}", schema.name)),
        }
    }
    /// The smallest request: one Noul about a short state.
    fn check(&self) -> Result<Value, String> {
        let probe = json!({
            "model": self.model,
            "state": "Sway startup check.",
            "questions": {"ready": {"type": "noul", "instructions": "Is this a startup check?"}},
        });
        self.http.post("/v1/systemone", &probe)
    }
    /// The model version a response reports, checked against the pin.
    fn model_version(&self, response: &Value) -> Result<String, String> {
        let reported = response["model"]
            .as_str()
            .ok_or("the response does not report its model")?;
        if self.strict && reported != self.version {
            return Err(format!(
                "model version changed: sway.toml pins {} but {reported} answered; re-check thresholds, then set version = \"{reported}\", or set allow_version_change = true",
                self.version
            ));
        }
        Ok(reported.to_owned())
    }
}
impl Backend for Jev {
    fn kind(&self) -> &'static str {
        "jev"
    }
    fn network(&self) -> bool {
        true
    }
    fn fans_out(&self) -> bool {
        self.fan_out
    }
    /// One small request: it opens the connection and checks the pinned version.
    fn start(&self) -> Result<Vec<String>, String> {
        let response = self.check()?;
        self.model_version(&response)?;
        Ok(vec![])
    }
    fn probe(&self) -> Result<(), String> {
        self.check().map(|_| ())
    }
    fn answer(&self, question: &Question, siblings: &[Arc<Schema>]) -> Result<Reply, Failure> {
        let mut questions = Map::new();
        questions.insert(question.name().to_owned(), Self::question(&question.schema));
        for sibling in siblings {
            questions.insert(sibling.name.clone(), Self::question(sibling));
        }
        let body = json!({
            "model": self.model,
            "state": question.arguments,
            "questions": questions,
        });
        let response = self.http.post("/v1/systemone", &body)?;
        let model = self.model_version(&response)?;
        let answers = &response["answers"];
        let distribution = Self::distribution(&answers[question.name()], &question.schema)?;
        let extra = siblings
            .iter()
            .filter_map(|s| {
                let d = Self::distribution(&answers[s.name.as_str()], s).ok()?;
                Some((s.clone(), d))
            })
            .collect();
        Ok(Reply {
            distribution,
            model: Some(model),
            extra,
            delay: Duration::ZERO,
        })
    }
}
