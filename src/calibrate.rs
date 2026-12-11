//! `sway calibrate`: how well a backend's probabilities match its accuracy.
//!
//! Thresholds only mean something when a probability of 0.9 is right about 90% of the
//! time. This runs one backend over labelled examples and reports accuracy, expected
//! calibration error (ECE), log loss, Brier score and a reliability table, then suggests
//! the policy threshold that reaches a target precision and the temperature that best
//! calibrates the backend.
use crate::{
    diag::Diagnostic,
    runtime::{Judge, Question, Schema},
};
use serde_json::Value;
use std::{collections::BTreeMap, fmt::Write, path::Path, sync::Arc};

/// One scored example: the probabilities over the question's answers and the true answer.
pub struct Scored {
    pub question: String,
    pub probabilities: Vec<f64>,
    pub truth: usize,
}

/// Read labelled examples: one JSON object per line with `question`, `arguments` (the
/// judge's parameters by name) and the true `answer`.
pub fn examples(
    path: &Path,
    schemas: &[Arc<Schema>],
) -> Result<Vec<(Question, usize)>, Diagnostic> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Diagnostic::error("IO01", format!("{}: {e}", path.display()), None))?;
    let mut examples = vec![];
    for (index, line) in text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
    {
        let error = |message: String| {
            Diagnostic::error(
                "J001",
                format!("{}:{}: {message}", path.display(), index + 1),
                None,
            )
        };
        let record: Value = serde_json::from_str(line).map_err(|e| error(e.to_string()))?;
        let name = record["question"]
            .as_str()
            .ok_or_else(|| error("no \"question\"".into()))?;
        let schema = schemas
            .iter()
            .find(|s| s.name == name)
            .ok_or_else(|| error(format!("the program declares no judge '{name}'")))?;
        let answer = record["answer"]
            .as_str()
            .ok_or_else(|| error("no \"answer\"".into()))?;
        let truth = schema
            .answers
            .iter()
            .position(|a| a == answer)
            .ok_or_else(|| error(format!("'{answer}' is not an answer of {name}")))?;
        let arguments = record["arguments"]
            .as_object()
            .cloned()
            .ok_or_else(|| error("no \"arguments\" object".into()))?;
        if let Some((param, _)) = schema
            .params
            .iter()
            .find(|(p, _)| !arguments.contains_key(p))
        {
            return Err(error(format!("no argument for parameter '{param}'")));
        }
        let subject: Vec<String> = schema
            .params
            .iter()
            .map(|(p, _)| display(&arguments[p]))
            .collect();
        examples.push((
            Question::new(schema.clone(), arguments, subject.join(", ")),
            truth,
        ));
    }
    if examples.is_empty() {
        return Err(Diagnostic::error(
            "J001",
            format!("{}: no examples", path.display()),
            None,
        ));
    }
    Ok(examples)
}
/// JSON arguments rendered like the interpreter's Display of the same values, so that
/// scripted judges find the same entries (enum values are `{"variant", "payload"}`).
pub fn display(value: &Value) -> String {
    match value {
        Value::Null => "()".into(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => match n.as_i64() {
            Some(i) => i.to_string(),
            None => n.as_f64().unwrap_or(f64::NAN).to_string(),
        },
        Value::String(s) => s.clone(),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(display).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(fields) => match (fields.get("variant"), fields.get("payload")) {
            (Some(Value::String(name)), Some(Value::Array(payload))) if fields.len() == 2 => {
                if payload.is_empty() {
                    name.clone()
                } else {
                    format!(
                        "{name}({})",
                        payload.iter().map(display).collect::<Vec<_>>().join(", ")
                    )
                }
            }
            _ => format!(
                "{{{}}}",
                fields
                    .iter()
                    .map(|(k, v)| format!("{k}: {}", display(v)))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        },
    }
}
pub fn score(
    judge: &impl Judge,
    examples: &[(Question, usize)],
) -> Result<Vec<Scored>, Diagnostic> {
    examples
        .iter()
        .map(|(question, truth)| {
            let verdict = judge.consult(question, &[], None)?;
            Ok(Scored {
                question: question.name().to_owned(),
                probabilities: question
                    .answers()
                    .iter()
                    .map(|a| verdict.distribution.p(a))
                    .collect(),
                truth: *truth,
            })
        })
        .collect()
}

struct Metrics {
    n: usize,
    accuracy: f64,
    ece: f64,
    nll: f64,
    brier: f64,
}
fn top(p: &[f64]) -> (usize, f64) {
    p.iter()
        .copied()
        .enumerate()
        .fold((0, f64::NEG_INFINITY), |best, (i, v)| {
            if v > best.1 {
                (i, v)
            } else {
                best
            }
        })
}
const BINS: usize = 10;
fn bin(confidence: f64) -> usize {
    ((confidence * BINS as f64) as usize).min(BINS - 1)
}
fn metrics(rows: &[(Vec<f64>, usize)]) -> Metrics {
    let n = rows.len().max(1) as f64;
    let mut bins = [(0usize, 0.0f64, 0usize); BINS];
    let (mut correct, mut nll, mut brier) = (0usize, 0.0, 0.0);
    for (p, truth) in rows {
        let (guess, confidence) = top(p);
        let hit = guess == *truth;
        correct += usize::from(hit);
        nll -= p[*truth].max(1e-12).ln();
        brier += p
            .iter()
            .enumerate()
            .map(|(i, v)| (v - f64::from(u8::from(i == *truth))).powi(2))
            .sum::<f64>();
        let b = &mut bins[bin(confidence)];
        b.0 += 1;
        b.1 += confidence;
        b.2 += usize::from(hit);
    }
    let ece = bins
        .iter()
        .filter(|b| b.0 > 0)
        .map(|(count, confidence, hits)| {
            let c = *count as f64;
            (confidence / c - *hits as f64 / c).abs() * c / n
        })
        .sum();
    Metrics {
        n: rows.len(),
        accuracy: correct as f64 / n,
        ece,
        nll: nll / n,
        brier: brier / n,
    }
}
/// Probabilities as logits scaled by 1/T.
fn scaled(p: &[f64], temperature: f64) -> Vec<f64> {
    let z: Vec<f64> = p.iter().map(|v| v.max(1e-12).ln() / temperature).collect();
    let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|v| (v - max).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.into_iter().map(|v| v / sum).collect()
}
/// The temperature minimising log loss, by golden-section search on log T in [0.05, 20].
fn temperature(rows: &[(Vec<f64>, usize)]) -> f64 {
    let loss = |log_t: f64| {
        let t = log_t.exp();
        rows.iter()
            .map(|(p, truth)| -scaled(p, t)[*truth].max(1e-12).ln())
            .sum::<f64>()
    };
    let (mut a, mut b) = (0.05f64.ln(), 20f64.ln());
    let ratio = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..80 {
        let (c, d) = (b - ratio * (b - a), a + ratio * (b - a));
        if loss(c) < loss(d) {
            b = d;
        } else {
            a = c;
        }
    }
    ((a + b) / 2.0).exp()
}
/// The lowest threshold on the top answer's probability whose decisions reach `target`
/// precision, with how many examples it acts on.
fn threshold(rows: &[(Vec<f64>, usize)], target: f64) -> Option<(f64, usize)> {
    let mut sorted: Vec<(f64, bool)> = rows
        .iter()
        .map(|(p, truth)| {
            let (guess, confidence) = top(p);
            (confidence, guess == *truth)
        })
        .collect();
    sorted.sort_by(|x, y| y.0.total_cmp(&x.0));
    let (mut best, mut hits) = (None, 0usize);
    for (i, (confidence, hit)) in sorted.iter().enumerate() {
        hits += usize::from(*hit);
        let group_ends = sorted.get(i + 1).is_none_or(|next| next.0 < *confidence);
        if group_ends && hits as f64 / (i + 1) as f64 >= target && *confidence > 0.0 {
            best = Some((*confidence, i + 1));
        }
    }
    best
}
pub fn report(backend: &str, scored: &[Scored], target: f64) -> String {
    let mut groups: BTreeMap<&str, Vec<(Vec<f64>, usize)>> = BTreeMap::new();
    for s in scored {
        groups
            .entry(&s.question)
            .or_default()
            .push((s.probabilities.clone(), s.truth));
    }
    let all: Vec<(Vec<f64>, usize)> = scored
        .iter()
        .map(|s| (s.probabilities.clone(), s.truth))
        .collect();
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Calibration of judge backend '{backend}' on {} examples\n",
        scored.len()
    );
    let _ = writeln!(
        out,
        "{:<16} {:>8} {:>9} {:>7} {:>7} {:>7}",
        "question", "examples", "accuracy", "ECE", "NLL", "Brier"
    );
    let rows = groups
        .iter()
        .map(|(q, r)| (*q, r))
        .chain(std::iter::once(("all", &all)));
    for (name, r) in rows {
        let m = metrics(r);
        let _ = writeln!(
            out,
            "{name:<16} {:>8} {:>9.3} {:>7.3} {:>7.3} {:>7.3}",
            m.n, m.accuracy, m.ece, m.nll, m.brier
        );
    }
    let _ = writeln!(out, "\nReliability of the top answer's probability:");
    let _ = writeln!(
        out,
        "{:<12} {:>8} {:>11} {:>9}",
        "probability", "examples", "confidence", "accuracy"
    );
    let mut bins = [(0usize, 0.0f64, 0usize); BINS];
    for (p, truth) in &all {
        let (guess, confidence) = top(p);
        let b = &mut bins[bin(confidence)];
        b.0 += 1;
        b.1 += confidence;
        b.2 += usize::from(guess == *truth);
    }
    for (i, (count, confidence, hits)) in bins.iter().enumerate().filter(|(_, b)| b.0 > 0) {
        let c = *count as f64;
        let range = format!(
            "{:.1}-{:.1}",
            i as f64 / BINS as f64,
            (i + 1) as f64 / BINS as f64
        );
        let _ = writeln!(
            out,
            "{range:<12} {count:>8} {:>11.3} {:>9.3}",
            confidence / c,
            *hits as f64 / c
        );
    }
    let _ = writeln!(out);
    for (name, r) in groups
        .iter()
        .map(|(q, r)| (*q, r))
        .chain(std::iter::once(("all", &all)))
    {
        let line = match threshold(r, target) {
            Some((t, acted)) => format!(
                "threshold {t:.3} reaches precision {target} and acts on {acted} of {} examples ({:.0}%)",
                r.len(),
                100.0 * acted as f64 / r.len() as f64
            ),
            None => format!("no threshold reaches precision {target}"),
        };
        let _ = writeln!(out, "{name:<16} {line}");
    }
    let t = temperature(&all);
    let rescaled: Vec<(Vec<f64>, usize)> = all
        .iter()
        .map(|(p, truth)| (scaled(p, t), *truth))
        .collect();
    let _ = writeln!(
        out,
        "\nTemperature scaling: T = {t:.3} changes ECE from {:.3} to {:.3} and log loss from {:.3} to {:.3}.",
        metrics(&all).ece,
        metrics(&rescaled).ece,
        metrics(&all).nll,
        metrics(&rescaled).nll
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn metrics_and_suggestions() {
        // Perfectly calibrated: 0.8 confidence, right 4 times in 5.
        let rows: Vec<(Vec<f64>, usize)> = (0..5)
            .map(|i| (vec![0.8, 0.2], usize::from(i == 4)))
            .collect();
        let m = metrics(&rows);
        assert!((m.accuracy - 0.8).abs() < 1e-9 && m.ece < 1e-9);
        // Overconfident answers are softened by a temperature above 1.
        let over: Vec<(Vec<f64>, usize)> = (0..10)
            .map(|i| (vec![0.99, 0.01], usize::from(i < 3)))
            .collect();
        assert!(temperature(&over) > 1.5);
        // 0.95 precision needs the confident half.
        let mixed = vec![
            (vec![0.99, 0.01], 0),
            (vec![0.97, 0.03], 0),
            (vec![0.6, 0.4], 1),
            (vec![0.55, 0.45], 0),
        ];
        assert_eq!(threshold(&mixed, 0.95), Some((0.97, 2)));
        assert_eq!(threshold(&mixed, 1.1), None);
        assert_eq!(
            display(&serde_json::json!({"variant": "C.a", "payload": []})),
            "C.a"
        );
        assert_eq!(
            display(&serde_json::json!({"id": 1, "w": 0.5, "tag": "x"})),
            "{id: 1, tag: x, w: 0.5}"
        );
    }
}
