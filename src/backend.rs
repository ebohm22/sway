//! Judge backends, and the router that tries them in order.
//!
//! The interpreter stays synchronous: a backend call blocks the decide that asked it, which
//! costs nothing next to the network. Network backends keep a pooled keep-alive connection,
//! opened and checked at startup, so a question pays for one request and no handshake.
pub mod http;
pub mod jev;
pub mod local;
pub mod openai;

use crate::{
    clock::{Clock, WallClock},
    diag::Diagnostic,
    project::BackendConfig,
    runtime::{
        decisive, millis, Arm, Attempt, Distribution, Judge, LateAnswer, Question, Schema,
        ScriptedJudge, Verdict,
    },
};
use std::{
    collections::{HashMap, VecDeque},
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc, Mutex, MutexGuard,
    },
    time::{Duration, Instant},
};

/// Construct a backend from its sway.toml settings; paths are relative to `root`.
pub fn build(config: &BackendConfig, root: &Path) -> Result<Box<dyn Backend>, String> {
    Ok(match config {
        BackendConfig::Uniform(_) => Box::new(Uniform),
        BackendConfig::Scripted(s) => Box::new(Scripted {
            judge: ScriptedJudge::from_file(root.join(&s.path)).map_err(|d| d.message)?,
            latency: s
                .latency_ms
                .iter()
                .map(|ms| Duration::from_millis(*ms))
                .collect(),
            asked: AtomicUsize::new(0),
        }),
        BackendConfig::Jev(settings) => Box::new(jev::Jev::new(settings)?),
        BackendConfig::Openai(settings) => Box::new(openai::OpenAi::new(settings)?),
        BackendConfig::Local(settings) => Box::new(local::Local::new(settings, root)?),
    })
}

pub trait Backend: Send + Sync {
    /// `uniform`, `scripted`, `jev`, `openai` or `local`.
    fn kind(&self) -> &'static str;
    fn network(&self) -> bool {
        false
    }
    /// Whether answering does real work that takes time: a request or a model run. Under a
    /// deadline on the wall clock such a call runs on a worker thread, so the decide goes
    /// on at its deadline; a virtual clock counts the call's wall time. Other backends
    /// answer at once, apart from the latency they simulate (`Reply::delay`).
    fn blocks(&self) -> bool {
        self.network()
    }
    /// Whether one request can also answer other questions over the same arguments.
    fn fans_out(&self) -> bool {
        false
    }
    /// Get ready before the program runs: load models, open connections, check the pinned
    /// model version. Returns warnings.
    fn start(&self) -> Result<Vec<String>, String> {
        Ok(vec![])
    }
    /// A request as small as possible, timed after `start` to estimate the backend's
    /// latency on a warm connection.
    fn probe(&self) -> Result<(), String> {
        Ok(())
    }
    /// Answer `question`. `siblings` are other declared questions over the same arguments,
    /// which a fanning-out backend may answer in the same request.
    fn answer(&self, question: &Question, siblings: &[Arc<Schema>]) -> Result<Reply, Failure>;
}
pub struct Reply {
    pub distribution: Distribution,
    pub model: Option<String>,
    /// Answers to sibling questions from the same request, kept for when they are asked.
    pub extra: Vec<(Arc<Schema>, Distribution)>,
    /// Latency the backend only simulates (scripted `latency_ms`): the router waits it out
    /// on its clock, no longer than the deadline. Real backends take their time in `answer`.
    pub delay: Duration,
}
#[derive(Debug)]
pub enum Failure {
    /// The backend has nothing to say about this question (e.g. no local model for it).
    Unsupported,
    Error(String),
}
impl From<String> for Failure {
    fn from(message: String) -> Self {
        Self::Error(message)
    }
}

/// A v0 judge script as a backend, optionally taking time to answer (`latency_ms`, one
/// entry per request in turn) to test deadlines.
pub struct Scripted {
    pub judge: ScriptedJudge,
    pub latency: Vec<Duration>,
    pub asked: AtomicUsize,
}
impl Scripted {
    pub fn new(judge: ScriptedJudge) -> Self {
        Self {
            judge,
            latency: vec![],
            asked: AtomicUsize::new(0),
        }
    }
}
impl Backend for Scripted {
    fn kind(&self) -> &'static str {
        "scripted"
    }
    fn answer(&self, question: &Question, _: &[Arc<Schema>]) -> Result<Reply, Failure> {
        let n = self.asked.fetch_add(1, Ordering::Relaxed);
        let delay = self.latency.get(n % self.latency.len().max(1));
        Ok(Reply {
            distribution: self.judge.ask(question),
            model: None,
            extra: vec![],
            delay: delay.copied().unwrap_or_default(),
        })
    }
}
/// Every answer equally likely: never decisive, so decides take their unsure arms.
pub struct Uniform;
impl Backend for Uniform {
    fn kind(&self) -> &'static str {
        "uniform"
    }
    fn answer(&self, question: &Question, _: &[Arc<Schema>]) -> Result<Reply, Failure> {
        let answers: Vec<&str> = question.answers().iter().map(String::as_str).collect();
        Ok(Reply {
            distribution: Distribution::uniform(&answers),
            model: None,
            extra: vec![],
            delay: Duration::ZERO,
        })
    }
}

/// At most this many speculative questions ride along with one request.
const SIBLINGS: usize = 15;
/// Speculative answers kept for later asks; the oldest are dropped first.
const SPECULATIVE: usize = 1024;
/// Latencies remembered per backend; their median is its typical latency.
const LATENCIES: usize = 16;
/// A backend skipped this many times in a row as too slow is tried anyway, so that its
/// latency is measured again and a backend that got faster is used again.
const RETRY_AFTER: usize = 8;

struct Stage {
    name: String,
    backend: Arc<dyn Backend>,
    latencies: Mutex<VecDeque<Duration>>,
    skipped: AtomicUsize,
}
impl Stage {
    fn record(&self, latency: Duration) {
        let mut latencies = lock(&self.latencies);
        latencies.push_back(latency);
        if latencies.len() > LATENCIES {
            latencies.pop_front();
        }
    }
    /// The median of recent latencies (the lower one of an even count): more than half of
    /// them were slower when it is over the time left.
    fn typical(&self) -> Option<Duration> {
        let mut sorted: Vec<Duration> = lock(&self.latencies).iter().copied().collect();
        sorted.sort_unstable();
        sorted.get(sorted.len().saturating_sub(1) / 2).copied()
    }
    /// With `left` until the deadline: the typical latency when this backend should be
    /// skipped, or None to ask it.
    fn too_slow(&self, left: Duration) -> Option<Duration> {
        let Some(typical) = self.typical().filter(|t| *t > left) else {
            self.skipped.store(0, Ordering::Relaxed);
            return None;
        };
        if self.skipped.fetch_add(1, Ordering::Relaxed) >= RETRY_AFTER {
            self.skipped.store(0, Ordering::Relaxed);
            return None;
        }
        Some(typical)
    }
}
/// (stage, schema fingerprint, inputs fingerprint)
type Key = (usize, String, String);
/// Speculative answers, each used at most once. Entries carry a generation so that the
/// eviction queue never drops a newer answer stored under the key of a consumed one.
#[derive(Default)]
struct Speculative {
    answers: HashMap<Key, (u64, Distribution, Option<String>)>,
    order: VecDeque<(Key, u64)>,
    generation: u64,
}
/// A request that missed its deadline and is still running on a worker thread.
struct Pending {
    stage: usize,
    question: String,
    subject: String,
    reply: mpsc::Receiver<(Result<Reply, Failure>, Duration)>,
}
/// Tries backends in order and stops at the first answer that selects an arm of the asking
/// decide ("decisive"); a plain read takes the first answer. When no backend is decisive,
/// the last answer stands and the decide takes its unsure arm. With a deadline, backends
/// that typically answer slower than the time left are skipped, and a decide still waiting
/// at the deadline is late: its answer, if it comes, is logged and never used.
pub struct Router {
    stages: Vec<Stage>,
    schemas: Mutex<Vec<Arc<Schema>>>,
    speculative: Mutex<Speculative>,
    clock: Arc<dyn Clock>,
    pending: Mutex<Vec<Pending>>,
    late: Mutex<Vec<LateAnswer>>,
}
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}
fn ms(d: Duration) -> String {
    format!("{:.1} ms", d.as_secs_f64() * 1e3)
}
impl Router {
    pub fn new(stages: Vec<(String, Box<dyn Backend>)>) -> Self {
        Self {
            stages: stages
                .into_iter()
                .map(|(name, backend)| Stage {
                    name,
                    backend: Arc::from(backend),
                    latencies: Mutex::default(),
                    skipped: AtomicUsize::new(0),
                })
                .collect(),
            schemas: Mutex::default(),
            speculative: Mutex::default(),
            clock: Arc::new(WallClock::new()),
            pending: Mutex::default(),
            late: Mutex::default(),
        }
    }
    /// The clock deadlines are measured on.
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.stages.iter().map(|s| s.name.as_str())
    }
    pub fn network(&self) -> bool {
        self.stages.iter().any(|s| s.backend.network())
    }
    /// The questions declared so far.
    pub fn schemas(&self) -> Vec<Arc<Schema>> {
        lock(&self.schemas).clone()
    }
    /// Start every backend at once, so startup takes as long as the slowest one. Network
    /// backends are then probed once on their warm connection to seed their latency.
    pub fn start(&self) -> Result<Vec<String>, Diagnostic> {
        let results: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .stages
                .iter()
                .map(|stage| {
                    scope.spawn(|| {
                        let warnings = stage.backend.start()?;
                        if stage.backend.network() {
                            let began = Instant::now();
                            stage.backend.probe()?;
                            stage.record(began.elapsed());
                        }
                        Ok::<_, String>(warnings)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Err("startup panicked".into())))
                .collect()
        });
        let mut warnings = vec![];
        for (stage, result) in self.stages.iter().zip(results) {
            match result {
                Ok(w) => warnings.extend(w.into_iter().map(|w| format!("{}: {w}", stage.name))),
                Err(e) => {
                    return Err(Diagnostic::error(
                        "J002",
                        format!("judge backend '{}' could not start: {e}", stage.name),
                        None,
                    ))
                }
            }
        }
        Ok(warnings)
    }
    fn siblings(&self, question: &Question) -> Vec<Arc<Schema>> {
        lock(&self.schemas)
            .iter()
            .filter(|s| s.name != question.name() && s.params == question.schema.params)
            .take(SIBLINGS)
            .cloned()
            .collect()
    }
    fn take_speculative(
        &self,
        stage: usize,
        question: &Question,
    ) -> Option<(Distribution, Option<String>)> {
        let key = (
            stage,
            question.schema.fingerprint.clone(),
            question.inputs.clone(),
        );
        lock(&self.speculative)
            .answers
            .remove(&key)
            .map(|(_, distribution, model)| (distribution, model))
    }
    fn keep_speculative(&self, key: Key, answer: (Distribution, Option<String>)) {
        let mut speculative = lock(&self.speculative);
        speculative.generation += 1;
        let generation = speculative.generation;
        speculative
            .answers
            .insert(key.clone(), (generation, answer.0, answer.1));
        speculative.order.push_back((key, generation));
        while speculative.answers.len() > SPECULATIVE {
            let Some((old, stamp)) = speculative.order.pop_front() else {
                break;
            };
            if speculative
                .answers
                .get(&old)
                .is_some_and(|(g, ..)| *g == stamp)
            {
                speculative.answers.remove(&old);
            }
        }
        // Drop queue entries of answers that were used or replaced.
        if speculative.order.len() > 2 * SPECULATIVE {
            let Speculative { answers, order, .. } = &mut *speculative;
            order.retain(|(key, stamp)| answers.get(key).is_some_and(|(g, ..)| g == stamp));
        }
    }
    /// Collect answers that arrived after their deadline.
    fn collect_late(&self) {
        let mut arrived = vec![];
        lock(&self.pending).retain(|p| match p.reply.try_recv() {
            Ok(result) => {
                arrived.push((p.stage, p.question.clone(), p.subject.clone(), result));
                false
            }
            Err(mpsc::TryRecvError::Empty) => true,
            Err(mpsc::TryRecvError::Disconnected) => false,
        });
        for (stage, question, subject, (result, latency)) in arrived {
            self.stages[stage].record(latency);
            if let Ok(reply) = result {
                lock(&self.late).push(LateAnswer {
                    question,
                    subject,
                    backend: self.stages[stage].name.clone(),
                    latency,
                    distribution: reply.distribution,
                });
            }
        }
    }
    /// Ask one backend, within `remaining` if given. `Err(None)` means the deadline passed.
    fn ask(
        &self,
        index: usize,
        question: &Question,
        siblings: Vec<Arc<Schema>>,
        remaining: Option<Duration>,
    ) -> Result<Result<Reply, Failure>, ()> {
        let stage = &self.stages[index];
        if let (Some(remaining), true, true) =
            (remaining, stage.backend.blocks(), self.clock.real())
        {
            // The request runs on a worker thread; the decide waits only until its deadline.
            let (sender, receiver) = mpsc::channel();
            let (backend, q) = (stage.backend.clone(), question.clone());
            std::thread::spawn(move || {
                let began = Instant::now();
                let reply = backend.answer(&q, &siblings);
                let _ = sender.send((reply, began.elapsed()));
            });
            return match receiver.recv_timeout(remaining) {
                Ok((reply, latency)) => {
                    stage.record(latency);
                    Ok(reply)
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    lock(&self.pending).push(Pending {
                        stage: index,
                        question: question.name().to_owned(),
                        subject: question.subject.clone(),
                        reply: receiver,
                    });
                    Err(())
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => Ok(Err(Failure::Error(
                    "the backend's worker thread failed".into(),
                ))),
            };
        }
        let began = self.clock.now();
        let wall = Instant::now();
        let reply = stage.backend.answer(question, &siblings);
        // Real work counts on every clock; an instant backend costs no virtual time, so
        // virtual runs stay exact. Simulated latency is waited out, up to the deadline.
        let work = if self.clock.real() || stage.backend.blocks() {
            wall.elapsed()
        } else {
            Duration::ZERO
        };
        let latency = work + reply.as_ref().map_or(Duration::ZERO, |r| r.delay);
        self.clock
            .wait_until(began + remaining.map_or(latency, |r| latency.min(r)));
        stage.record(latency);
        if remaining.is_some_and(|r| latency > r) {
            if let Ok(reply) = reply {
                lock(&self.late).push(LateAnswer {
                    question: question.name().to_owned(),
                    subject: question.subject.clone(),
                    backend: stage.name.clone(),
                    latency,
                    distribution: reply.distribution,
                });
            }
            return Err(());
        }
        Ok(reply)
    }
}
impl Judge for Router {
    fn judge(&self, subject: &str, predicate: &str, answers: &[&str]) -> Distribution {
        let schema = Schema::inline(predicate, answers.iter().map(|a| (*a).to_owned()).collect());
        let arguments = [("subject".to_owned(), subject.into())]
            .into_iter()
            .collect();
        let question = Question::new(Arc::new(schema), arguments, subject.to_owned());
        self.consult(&question, &[], None)
            .map(|v| v.distribution)
            .unwrap_or_else(|_| Distribution::uniform(answers))
    }
    fn name(&self) -> &str {
        "router"
    }
    fn declare(&self, schema: &Arc<Schema>) {
        let mut schemas = lock(&self.schemas);
        if !schemas.iter().any(|s| s.fingerprint == schema.fingerprint) {
            schemas.push(schema.clone());
        }
    }
    fn consult(
        &self,
        question: &Question,
        arms: &[Arm],
        within: Option<Duration>,
    ) -> Result<Verdict, Diagnostic> {
        self.collect_late();
        let start = self.clock.now();
        let deadline = within.map(|w| start + w);
        let mut attempts = Vec::new();
        let mut answer = None;
        let (mut late, mut skipped) = (false, false);
        for (index, stage) in self.stages.iter().enumerate() {
            let began = self.clock.now();
            let remaining = deadline.map(|d| d.saturating_sub(began));
            let mut attempt = |result: String| {
                attempts.push(Attempt {
                    backend: stage.name.clone(),
                    latency_ms: millis(self.clock.now().saturating_sub(began)),
                    result,
                })
            };
            if remaining == Some(Duration::ZERO) {
                attempt("late".into());
                late = true;
                break;
            }
            let (reply, cached) = match self.take_speculative(index, question) {
                Some((distribution, model)) => (
                    Ok(Reply {
                        distribution,
                        model,
                        extra: vec![],
                        delay: Duration::ZERO,
                    }),
                    true,
                ),
                None => {
                    if let Some(left) = remaining {
                        if let Some(typical) = stage.too_slow(left) {
                            attempt(format!(
                                "skipped: typically {}, {} left",
                                ms(typical),
                                ms(left)
                            ));
                            skipped = true;
                            continue;
                        }
                    }
                    let siblings = if stage.backend.fans_out() {
                        self.siblings(question)
                    } else {
                        vec![]
                    };
                    match self.ask(index, question, siblings, remaining) {
                        Ok(reply) => (reply, false),
                        Err(()) => {
                            attempt("late".into());
                            late = true;
                            break;
                        }
                    }
                }
            };
            let result = match reply {
                Ok(reply) => {
                    for (schema, distribution) in reply.extra {
                        let key = (index, schema.fingerprint.clone(), question.inputs.clone());
                        self.keep_speculative(key, (distribution, reply.model.clone()));
                    }
                    let distribution = reply.distribution.aligned(question.answers());
                    let decided = decisive(&distribution, arms);
                    answer = Some((stage.name.clone(), distribution, reply.model, cached));
                    let result = if decided { "decisive" } else { "undecided" };
                    if cached {
                        format!("cached, {result}")
                    } else {
                        result.to_owned()
                    }
                }
                Err(Failure::Unsupported) => "skipped".to_owned(),
                Err(Failure::Error(message)) => format!("error: {message}"),
            };
            let decided = result.ends_with("decisive");
            attempt(result);
            if decided {
                break;
            }
        }
        // Nothing answered because the backends were too slow for the time left.
        late |= skipped && answer.is_none();
        let zeros = || Distribution(vec![]).aligned(question.answers());
        let (backend, distribution, model, cached) = match answer {
            Some(answer) if !late => answer,
            _ => ("none".to_owned(), zeros(), None, false),
        };
        Ok(Verdict {
            distribution,
            backend,
            model,
            latency: self.clock.now().saturating_sub(start),
            cached,
            attempts,
            late,
            within,
            recorded: None,
        })
    }
    fn late_answers(&self) -> Vec<LateAnswer> {
        self.collect_late();
        std::mem::take(&mut *lock(&self.late))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Answers every question with a fixed distribution, counting requests; can fan out.
    struct Fixed {
        answers: Vec<(&'static str, f64)>,
        fan_out: bool,
        requests: Arc<AtomicUsize>,
    }
    impl Backend for Fixed {
        fn kind(&self) -> &'static str {
            "fixed"
        }
        fn fans_out(&self) -> bool {
            self.fan_out
        }
        fn answer(&self, _: &Question, siblings: &[Arc<Schema>]) -> Result<Reply, Failure> {
            self.requests.fetch_add(1, Ordering::Relaxed);
            let distribution = Distribution(
                self.answers
                    .iter()
                    .map(|(a, p)| ((*a).to_owned(), *p))
                    .collect(),
            );
            Ok(Reply {
                extra: siblings
                    .iter()
                    .map(|s| (s.clone(), distribution.clone()))
                    .collect(),
                distribution,
                model: Some("m1".into()),
                delay: Duration::ZERO,
            })
        }
    }
    /// Answers yes after a simulated delay.
    struct Delayed(Duration);
    impl Backend for Delayed {
        fn kind(&self) -> &'static str {
            "delayed"
        }
        fn answer(&self, _: &Question, _: &[Arc<Schema>]) -> Result<Reply, Failure> {
            Ok(Reply {
                distribution: Distribution(vec![("yes".into(), 0.95), ("no".into(), 0.05)]),
                model: None,
                extra: vec![],
                delay: self.0,
            })
        }
    }
    struct Broken;
    impl Backend for Broken {
        fn kind(&self) -> &'static str {
            "broken"
        }
        fn answer(&self, _: &Question, _: &[Arc<Schema>]) -> Result<Reply, Failure> {
            Err(Failure::Error("offline".into()))
        }
    }
    fn fixed(answers: Vec<(&'static str, f64)>, fan_out: bool) -> Box<Fixed> {
        Box::new(Fixed {
            answers,
            fan_out,
            requests: Arc::default(),
        })
    }
    fn schema(name: &str) -> Arc<Schema> {
        Arc::new(
            Schema::new(
                name,
                vec![("obj".into(), "Object".into())],
                vec!["yes".into(), "no".into()],
                None,
            )
            .unwrap(),
        )
    }
    fn question(schema: &Arc<Schema>, id: i64) -> Question {
        let arguments = [("obj".to_owned(), serde_json::json!({ "id": id }))]
            .into_iter()
            .collect();
        Question::new(schema.clone(), arguments, format!("{{id: {id}}}"))
    }
    fn arm(answer: &str, threshold: f64) -> Arm {
        Arm {
            answer: Some(answer.into()),
            threshold,
        }
    }

    #[test]
    fn escalates_until_an_answer_selects_an_arm() {
        let router = Router::new(vec![
            ("broken".into(), Box::new(Broken)),
            (
                "local".into(),
                fixed(vec![("yes", 0.7), ("no", 0.3)], false),
            ),
            (
                "cloud".into(),
                fixed(vec![("yes", 0.95), ("no", 0.05)], false),
            ),
        ]);
        let g = schema("graspable");
        let verdict = router
            .consult(&question(&g, 1), &[arm("yes", 0.9)], None)
            .unwrap();
        assert_eq!(verdict.backend, "cloud");
        assert_eq!(verdict.distribution.p("yes"), 0.95);
        let results: Vec<_> = verdict.attempts.iter().map(|a| a.result.as_str()).collect();
        assert_eq!(results, ["error: offline", "undecided", "decisive"]);
        // A looser threshold stops at the first backend that answers.
        let verdict = router
            .consult(&question(&g, 1), &[arm("yes", 0.6)], None)
            .unwrap();
        assert_eq!(verdict.backend, "local");
        // A plain read takes the first answer; `any` arms clear on any answer.
        assert_eq!(
            router.consult(&question(&g, 1), &[], None).unwrap().backend,
            "local"
        );
        let any = Arm {
            answer: None,
            threshold: 0.9,
        };
        assert_eq!(
            router
                .consult(&question(&g, 1), &[any], None)
                .unwrap()
                .backend,
            "cloud"
        );
        // No decisive answer: the last one stands.
        let verdict = router
            .consult(&question(&g, 1), &[arm("no", 0.9)], None)
            .unwrap();
        assert_eq!(verdict.backend, "cloud");
        assert_eq!(verdict.distribution.p("no"), 0.05);
    }

    #[test]
    fn fan_out_answers_siblings_in_one_request() {
        let backend = fixed(vec![("yes", 0.99)], true);
        let requests = backend.requests.clone();
        let router = Router::new(vec![("jev".into(), backend)]);
        let (graspable, fragile) = (schema("graspable"), schema("fragile"));
        let other = Arc::new(
            Schema::new(
                "fits",
                vec![("bin".into(), "Bin".into())],
                vec!["yes".into(), "no".into()],
                None,
            )
            .unwrap(),
        );
        for s in [&graspable, &fragile, &other] {
            router.declare(s);
        }
        let first = router.consult(&question(&graspable, 1), &[], None).unwrap();
        assert!(!first.cached);
        // The sibling over the same arguments was answered by that request...
        let second = router.consult(&question(&fragile, 1), &[], None).unwrap();
        assert!(second.cached);
        assert_eq!(second.attempts[0].result, "cached, decisive");
        assert_eq!(second.model.as_deref(), Some("m1"));
        // ...once: a later ask goes to the backend again, as do other arguments.
        assert!(
            !router
                .consult(&question(&fragile, 1), &[], None)
                .unwrap()
                .cached
        );
        assert!(
            !router
                .consult(&question(&fragile, 2), &[], None)
                .unwrap()
                .cached
        );
        assert_eq!(requests.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn deadlines_skip_backends_too_slow_for_them() {
        let clock: Arc<dyn Clock> = Arc::new(crate::clock::VirtualClock::default());
        let slow = || Box::new(Delayed(Duration::from_millis(100))) as Box<dyn Backend>;
        let router = Router::new(vec![
            ("slow".into(), slow()),
            ("fast".into(), fixed(vec![("yes", 0.95)], false)),
        ])
        .with_clock(clock.clone());
        let q = question(&schema("near"), 1);
        let within = Some(Duration::from_millis(50));
        let ask = || router.consult(&q, &[arm("yes", 0.9)], within).unwrap();
        // Latency unknown: asked, and late at the deadline; the answer is logged, not used.
        assert!(ask().late);
        assert_eq!(clock.now(), Duration::from_millis(50));
        assert_eq!(router.late_answers()[0].latency, Duration::from_millis(100));
        // Known to be too slow: skipped at once for the next backend...
        for _ in 0..RETRY_AFTER {
            let verdict = ask();
            assert_eq!((verdict.late, verdict.backend.as_str()), (false, "fast"));
            assert_eq!(
                verdict.attempts[0].result,
                "skipped: typically 100.0 ms, 50.0 ms left"
            );
        }
        assert_eq!(clock.now(), Duration::from_millis(50));
        // ...until it is measured again.
        assert!(ask().late);
        assert_eq!(clock.now(), Duration::from_millis(100));
        // With nothing else to ask, skipping makes the decide late without waiting.
        let alone = Router::new(vec![("slow".into(), slow())]).with_clock(clock.clone());
        assert!(alone.consult(&q, &[], within).unwrap().late);
        let verdict = alone.consult(&q, &[], within).unwrap();
        assert_eq!((verdict.late, verdict.backend.as_str()), (true, "none"));
        assert_eq!(clock.now(), Duration::from_millis(150));
    }

    #[test]
    fn no_answer_is_an_empty_distribution() {
        let router = Router::new(vec![("broken".into(), Box::new(Broken))]);
        let verdict = router
            .consult(&question(&schema("q"), 1), &[], None)
            .unwrap();
        assert_eq!(verdict.backend, "none");
        assert_eq!(
            verdict.distribution.0,
            vec![("yes".into(), 0.0), ("no".into(), 0.0)]
        );
    }
}
