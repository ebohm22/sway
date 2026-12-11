//! OpenAI Chat Completions, tuned for latency.
//!
//! Each option gets a letter, the model answers with one token, and the distribution comes
//! from that token's `top_logprobs`: a single output token per question, and probabilities
//! the model assigns rather than numbers it writes. Logprobs require
//! `reasoning_effort: "none"`, which OpenAI recommends for latency-critical classification.
use super::{
    http::{Http, NetworkConfig},
    Backend, Failure, Reply,
};
use crate::runtime::{Distribution, Question, Schema};
use serde_json::{json, Value};
use std::{sync::Arc, time::Duration};

pub const DEFAULT_MODEL: &str = "gpt-6-luna";
const DEFAULT_BASE: &str = "https://api.openai.com";
/// One letter per option; `top_logprobs` returns at most 20 alternatives.
const LETTERS: &[u8] = b"ABCDEFGHIJKLMNOPQRST";
/// Below this share of probability on option letters the model did not answer the question.
const MIN_MASS: f64 = 0.5;

pub struct OpenAi {
    http: Http,
    model: String,
    version: String,
    strict: bool,
    service_tier: Option<String>,
}
impl OpenAi {
    pub fn new(config: &NetworkConfig) -> Result<Self, String> {
        let key = config.api_key("OPENAI_API_KEY")?;
        let (model, version) = config.pin(DEFAULT_MODEL);
        let base = config.base_url("OPENAI_BASE_URL", DEFAULT_BASE);
        let timeout = Duration::from_millis(config.timeout_ms.unwrap_or(5_000));
        let tier = config.service_tier.clone().unwrap_or_else(|| "fast".into());
        Ok(Self {
            http: Http::new(base, &key, timeout, config.retries),
            model,
            version,
            strict: !config.allow_version_change,
            service_tier: (tier != "auto").then_some(tier),
        })
    }
    /// The developer message: fixed per question, so it comes first (cache-friendly).
    pub fn prompt(schema: &Schema) -> String {
        let mut prompt = format!(
            "You are a decision function inside a robot program. Answer one multiple-choice question about the JSON state in the user message, using only that state.\n\nQuestion: {}\n\nOptions:\n",
            schema.instructions()
        );
        for (letter, answer) in LETTERS.iter().zip(&schema.answers) {
            prompt.push(*letter as char);
            prompt.push_str(". ");
            prompt.push_str(answer);
            if let Some(text) = schema.descriptions.get(answer) {
                prompt.push_str(": ");
                prompt.push_str(text);
            }
            prompt.push('\n');
        }
        prompt.push_str("\nReply with the letter of the best option and nothing else.");
        prompt
    }
    pub fn request(&self, question: &Question) -> Value {
        let state = Value::Object(question.arguments.clone()).to_string();
        let mut body = json!({
            "model": self.model,
            "messages": [
                {"role": "developer", "content": Self::prompt(&question.schema)},
                {"role": "user", "content": state},
            ],
            "max_completion_tokens": 1,
            "logprobs": true,
            "top_logprobs": 20,
            "reasoning_effort": "none",
        });
        if let Some(tier) = &self.service_tier {
            body["service_tier"] = tier.clone().into();
        }
        body
    }
    /// The distribution over options from the first token's alternatives.
    pub fn distribution(response: &Value, schema: &Schema) -> Result<Distribution, String> {
        let alternatives = response["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            .as_array()
            .ok_or("the response has no top_logprobs")?;
        let mut mass = vec![0.0; schema.answers.len()];
        for alternative in alternatives {
            let (Some(token), Some(logprob)) = (
                alternative["token"].as_str(),
                alternative["logprob"].as_f64(),
            ) else {
                continue;
            };
            let letter = token.trim().trim_end_matches(['.', ')', ':']);
            if let [byte] = letter.as_bytes() {
                if let Some(index) = LETTERS.iter().position(|l| l == byte) {
                    if let Some(m) = mass.get_mut(index) {
                        *m += logprob.exp();
                    }
                }
            }
        }
        let total: f64 = mass.iter().sum();
        if total < MIN_MASS {
            return Err(format!(
                "the model did not answer with an option letter (probability {total:.3})"
            ));
        }
        Ok(Distribution(
            schema
                .answers
                .iter()
                .cloned()
                .zip(mass.into_iter().map(|m| m / total))
                .collect(),
        ))
    }
    /// The smallest request: one output token.
    fn check(&self) -> Result<Value, String> {
        let mut probe = json!({
            "model": self.model,
            "messages": [{"role": "user", "content": "Reply with the letter A."}],
            "max_completion_tokens": 1,
            "reasoning_effort": "none",
        });
        if let Some(tier) = &self.service_tier {
            probe["service_tier"] = tier.clone().into();
        }
        self.http.post("/v1/chat/completions", &probe)
    }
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
impl Backend for OpenAi {
    fn kind(&self) -> &'static str {
        "openai"
    }
    fn network(&self) -> bool {
        true
    }
    /// A one-token request: it opens the connection, checks the pinned version, and warns
    /// when the requested service tier is not the one that served it.
    fn start(&self) -> Result<Vec<String>, String> {
        let response = self.check()?;
        self.model_version(&response)?;
        let mut warnings = vec![];
        if let (Some(asked), Some(served)) = (&self.service_tier, response["service_tier"].as_str())
        {
            let fast = |t: &str| t == "fast" || t == "priority";
            if asked != served && !(fast(asked) && fast(served)) {
                warnings.push(format!(
                    "service tier '{asked}' was requested but '{served}' served the startup check"
                ));
            }
        }
        Ok(warnings)
    }
    fn probe(&self) -> Result<(), String> {
        self.check().map(|_| ())
    }
    fn answer(&self, question: &Question, _: &[Arc<Schema>]) -> Result<Reply, Failure> {
        if question.answers().len() > LETTERS.len() {
            return Err(Failure::Error(format!(
                "at most {} answers are supported",
                LETTERS.len()
            )));
        }
        let response = self
            .http
            .post("/v1/chat/completions", &self.request(question))?;
        let model = self.model_version(&response)?;
        Ok(Reply {
            distribution: Self::distribution(&response, &question.schema)?,
            model: Some(model),
            extra: vec![],
            delay: Duration::ZERO,
        })
    }
}
