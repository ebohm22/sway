//! A small JSON-over-HTTPS client shared by the network backends.
use serde_json::Value;
use std::time::Duration;

/// Settings every network backend reads from sway.toml.
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NetworkConfig {
    /// The model ID sent with each request.
    pub model: Option<String>,
    /// The model version the service must report; defaults to `model`.
    pub version: Option<String>,
    /// Accept answers from a model version other than the pinned one.
    #[serde(default)]
    pub allow_version_change: bool,
    pub base_url: Option<String>,
    /// The environment variable holding the API key.
    pub api_key_env: Option<String>,
    pub timeout_ms: Option<u64>,
    /// Retries after 429, 5xx or connection errors. The default, 0, fails fast so the
    /// router can move to the next backend instead.
    #[serde(default)]
    pub retries: u32,
    /// Jev: answer sibling questions in the same request (default true).
    pub fan_out: Option<bool>,
    /// OpenAI: `fast` (default), `priority`, `default`, `flex` or `auto`.
    pub service_tier: Option<String>,
}
impl NetworkConfig {
    /// The API key from the configured environment variable.
    pub fn api_key(&self, default_env: &str) -> Result<String, String> {
        let name = self.api_key_env.as_deref().unwrap_or(default_env);
        match std::env::var(name) {
            Ok(key) if !key.trim().is_empty() => Ok(key.trim().to_owned()),
            _ => Err(format!(
                "the API key environment variable {name} is not set"
            )),
        }
    }
    pub fn base_url(&self, env: &str, default: &str) -> String {
        self.base_url
            .clone()
            .or_else(|| std::env::var(env).ok().filter(|v| !v.is_empty()))
            .unwrap_or_else(|| default.to_owned())
    }
    /// The pinned model: `model`, or the backend's default, and the version to expect.
    pub fn pin(&self, default_model: &str) -> (String, String) {
        let model = self
            .model
            .clone()
            .unwrap_or_else(|| default_model.to_owned());
        let version = self.version.clone().unwrap_or_else(|| model.clone());
        (model, version)
    }
}

pub struct Http {
    agent: ureq::Agent,
    base: String,
    authorization: String,
    retries: u32,
}
impl Http {
    pub fn new(base: String, key: &str, timeout: Duration, retries: u32) -> Self {
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(timeout))
            .http_status_as_error(false)
            .user_agent(concat!("sway/", env!("CARGO_PKG_VERSION")))
            .build()
            .into();
        Self {
            agent,
            base: base.trim_end_matches('/').to_owned(),
            authorization: format!("Bearer {key}"),
            retries,
        }
    }
    pub fn post(&self, path: &str, body: &Value) -> Result<Value, String> {
        let payload = serde_json::to_vec(body).map_err(|e| e.to_string())?;
        let url = format!("{}{path}", self.base);
        let mut attempt = 0;
        loop {
            let sent = self
                .agent
                .post(&url)
                .header("Authorization", &self.authorization)
                .header("Content-Type", "application/json")
                .send(&payload[..]);
            let (retry, error) = match sent {
                Ok(mut response) => {
                    let status = response.status().as_u16();
                    let wait = response
                        .headers()
                        .get("retry-after")
                        .and_then(|v| v.to_str().ok())
                        .and_then(|v| v.trim().parse::<f64>().ok());
                    let text = response
                        .body_mut()
                        .read_to_string()
                        .map_err(|e| format!("reading the response failed: {e}"))?;
                    if status == 200 {
                        return serde_json::from_str(&text)
                            .map_err(|e| format!("the response is not JSON: {e}"));
                    }
                    let retry = (status == 429 || status >= 500).then_some(wait);
                    (retry, format!("HTTP {status}: {}", snippet(&text)))
                }
                Err(e) => (Some(None), e.to_string()),
            };
            match retry {
                Some(wait) if attempt < self.retries => {
                    // Exponential backoff from 100 ms, or the server's retry-after, capped.
                    let backoff = 0.1 * f64::from(1u32 << attempt.min(6));
                    let seconds = wait.unwrap_or(backoff).clamp(0.0, 5.0);
                    std::thread::sleep(Duration::from_secs_f64(seconds));
                    attempt += 1;
                }
                _ => return Err(error),
            }
        }
    }
}
/// The start of an error body, on one line.
fn snippet(text: &str) -> String {
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    match flat.char_indices().nth(300) {
        Some((cut, _)) => format!("{}...", &flat[..cut]),
        None => flat,
    }
}
