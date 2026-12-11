//! Replaying a run from its trace, with no backend and no network.
//!
//! A trace records every input a run took from outside the program: each judgment, when
//! each robot tick or message ran, and each clock reading. Replay feeds them back in order.
//! Every judgment record answers the next question the program asks, which must be the
//! same question (name and schema fingerprint) with the same arguments (inputs
//! fingerprint), and must lead to the same decision; robots follow the recorded schedule.
//! Anything else is a divergence: the program, its question text or its policies changed
//! since the trace was recorded.
use crate::{
    diag::Diagnostic,
    runtime::{Arm, Attempt, Distribution, Judge, Question, Verdict},
};
use serde_json::Value;
use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    path::Path,
    rc::Rc,
    time::Duration,
};

/// A recorded input other than a judgment: when a robot ran what, and what the clock read.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Tick {
        robot: String,
        behavior: usize,
        tick: usize,
        t: Duration,
    },
    Message {
        robot: String,
        behavior: usize,
        index: usize,
        t: Duration,
    },
    Stop {
        robot: String,
        reason: String,
        t: Duration,
    },
    Now {
        t: Duration,
    },
}
impl Event {
    pub fn describe(event: Option<&Event>) -> String {
        match event {
            None => "nothing more".into(),
            Some(Event::Tick {
                robot,
                behavior,
                tick,
                ..
            }) => format!("tick {tick} of behavior {behavior} of robot {robot}"),
            Some(Event::Message {
                robot,
                behavior,
                index,
                ..
            }) => format!("message {index} for behavior {behavior} of robot {robot}"),
            Some(Event::Stop { robot, reason, .. }) => format!("robot {robot} stopping ({reason})"),
            Some(Event::Now { .. }) => "a clock reading".into(),
        }
    }
}
/// The recorded events, taken in order by the interpreter.
#[derive(Debug, Default)]
pub struct Events(RefCell<VecDeque<Event>>);
impl Events {
    pub fn next(&self) -> Option<Event> {
        self.0.borrow_mut().pop_front()
    }
    pub fn peek(&self) -> Option<Event> {
        self.0.borrow().front().cloned()
    }
}

struct Recorded {
    line: u64,
    predicate: String,
    schema: String,
    inputs: String,
    subject: String,
    distribution: Distribution,
    backend: String,
    model: Option<String>,
    latency_ms: f64,
    cached: bool,
    attempts: Vec<Attempt>,
    within_ms: Option<f64>,
    chosen: Option<String>,
}
pub struct ReplayJudge {
    records: Vec<Recorded>,
    next: Cell<usize>,
    events: Rc<Events>,
}
fn parse<T: serde::de::DeserializeOwned>(record: &Value, name: &str) -> Result<T, String> {
    serde_json::from_value(record[name].clone()).map_err(|e| format!("{name}: {e}"))
}
/// A recorded time: seconds as written; rounding to nanoseconds recovers it exactly.
fn time(record: &Value) -> Duration {
    let seconds = record["t"].as_f64().unwrap_or(0.0).max(0.0);
    Duration::from_nanos((seconds * 1e9).round() as u64)
}
fn divergence(message: String) -> Diagnostic {
    let mut d = Diagnostic::error("R007", format!("replay diverged: {message}"), None);
    d.help = Some(
        "the program, its question text or its arguments changed since the trace was recorded"
            .into(),
    );
    d
}
impl ReplayJudge {
    pub fn from_file(path: &Path) -> Result<Self, Diagnostic> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Diagnostic::error("IO01", format!("{}: {e}", path.display()), None))?;
        let (mut records, mut events) = (vec![], VecDeque::new());
        for (index, line) in text
            .lines()
            .enumerate()
            .filter(|(_, l)| !l.trim().is_empty())
        {
            let error = |message: &str| {
                Diagnostic::error(
                    "J001",
                    format!("{}:{}: {message}", path.display(), index + 1),
                    None,
                )
            };
            let record: Value = serde_json::from_str(line).map_err(|e| error(&e.to_string()))?;
            let text = |name: &str| record[name].as_str().unwrap_or_default().to_owned();
            let number = |name: &str| record[name].as_u64().unwrap_or(0) as usize;
            let event = match record["kind"].as_str() {
                Some("tick") => Event::Tick {
                    robot: text("robot"),
                    behavior: number("behavior"),
                    tick: number("tick"),
                    t: time(&record),
                },
                Some("message") => Event::Message {
                    robot: text("robot"),
                    behavior: number("behavior"),
                    index: number("index"),
                    t: time(&record),
                },
                Some("stop") => Event::Stop {
                    robot: text("robot"),
                    reason: text("reason"),
                    t: time(&record),
                },
                Some("now") => Event::Now { t: time(&record) },
                // Decisions are recomputed; overruns, late answers and summaries are notes.
                Some("decision" | "overrun" | "late" | "robot") => continue,
                _ => {
                    let field = |name: &str| {
                        record[name].as_str().map(str::to_owned).ok_or_else(|| {
                            error(&format!("the record has no {name}; replay needs a trace recorded by this version of sway"))
                        })
                    };
                    records.push(Recorded {
                        line: record["line"].as_u64().unwrap_or(0),
                        predicate: field("predicate")?,
                        schema: field("schema")?,
                        inputs: field("inputs")?,
                        subject: field("subject")?,
                        distribution: parse(&record, "distribution").map_err(|e| error(&e))?,
                        backend: field("backend")?,
                        model: record["model"].as_str().map(str::to_owned),
                        latency_ms: record["latency_ms"].as_f64().unwrap_or(0.0),
                        cached: record["cached"].as_bool().unwrap_or(false),
                        attempts: parse(&record, "attempts").map_err(|e| error(&e))?,
                        within_ms: record["within_ms"].as_f64(),
                        chosen: record["chosen"].as_str().map(str::to_owned),
                    });
                    continue;
                }
            };
            events.push_back(event);
        }
        Ok(Self {
            records,
            next: Cell::new(0),
            events: Rc::new(Events(RefCell::new(events))),
        })
    }
    /// The recorded schedule and clock readings, for the interpreter.
    pub fn events(&self) -> Rc<Events> {
        self.events.clone()
    }
    /// After the run: every recorded judgment and event must have been replayed.
    pub fn finish(&self) -> Result<(), Diagnostic> {
        let (asked, recorded) = (self.next.get(), self.records.len());
        if let Some(r) = self.records.get(asked) {
            return Err(divergence(format!(
                "the program ended after {asked} of {recorded} recorded judgments; the next was '{}' at line {}",
                r.predicate, r.line
            )));
        }
        match self.events.peek() {
            Some(event) => Err(divergence(format!(
                "the program ended before the recorded {}",
                Event::describe(Some(&event))
            ))),
            None => Ok(()),
        }
    }
}
impl Judge for ReplayJudge {
    fn judge(&self, _: &str, _: &str, answers: &[&str]) -> Distribution {
        Distribution::uniform(answers)
    }
    fn name(&self) -> &str {
        "replay"
    }
    fn consult(
        &self,
        question: &Question,
        _: &[Arm],
        within: Option<Duration>,
    ) -> Result<Verdict, Diagnostic> {
        let index = self.next.get();
        let Some(r) = self.records.get(index) else {
            return Err(divergence(format!(
                "the program asks '{}' after the last of {} recorded judgments",
                question.name(),
                self.records.len()
            )));
        };
        if r.predicate != question.name() {
            return Err(divergence(format!(
                "the program asks '{}' where the trace recorded '{}' (recorded at line {})",
                question.name(),
                r.predicate,
                r.line
            )));
        }
        if r.schema != question.schema.fingerprint {
            return Err(divergence(format!(
                "question '{}' changed: its parameters, answers or instructions differ from the recording (line {})",
                r.predicate, r.line
            )));
        }
        if r.inputs != question.inputs {
            return Err(divergence(format!(
                "'{}' is asked about {} but the trace recorded {}",
                r.predicate, question.subject, r.subject
            )));
        }
        // Timing is not replayed but recorded: a changed deadline would change the outcome.
        if within.map(crate::runtime::millis) != r.within_ms {
            let show =
                |ms: Option<f64>| ms.map_or("no deadline".to_owned(), |ms| format!("{ms} ms"));
            return Err(divergence(format!(
                "'{}' is asked with {} but the trace recorded {} (line {})",
                r.predicate,
                show(within.map(crate::runtime::millis)),
                show(r.within_ms),
                r.line
            )));
        }
        self.next.set(index + 1);
        Ok(Verdict {
            distribution: r.distribution.clone(),
            backend: r.backend.clone(),
            model: r.model.clone(),
            latency: Duration::from_secs_f64(r.latency_ms / 1e3),
            cached: r.cached,
            attempts: r.attempts.clone(),
            late: r.chosen.as_deref() == Some("late"),
            within,
            recorded: Some(r.chosen.clone()),
        })
    }
}
