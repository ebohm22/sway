//! Project-relative module loading with deterministic ordering and source mapping.
use crate::{
    ast::*,
    backend::{http::NetworkConfig, local::LocalConfig},
    diag::Diagnostic,
    parser::parse_at,
    runtime::JudgeSettings,
};
use std::{
    collections::{BTreeMap, HashSet},
    path::{Path, PathBuf},
};

pub struct SourceFile {
    pub path: PathBuf,
    pub source: String,
    pub offset: usize,
}
/// Settings from `sway.toml` in the project directory.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Config {
    /// Thresholds that replace the values of `policy` declarations with these names.
    pub policies: BTreeMap<String, f64>,
    /// `[judge] chain`: the backends to try, in order.
    pub chain: Option<Vec<String>>,
    /// `[judge] offline`: refuse every network backend.
    pub offline: bool,
    /// `[backends.<name>]`
    pub backends: BTreeMap<String, BackendConfig>,
    /// `[judges.<name>]`: question text for judges.
    pub judges: BTreeMap<String, JudgeSettings>,
    /// The project directory: relative paths in sway.toml start here.
    pub root: PathBuf,
}
/// A `[backends.<name>]` table; `kind` selects the backend.
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum BackendConfig {
    Uniform(NoSettings),
    Scripted(ScriptedConfig),
    Jev(NetworkConfig),
    Openai(NetworkConfig),
    Local(LocalConfig),
}
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoSettings {}
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScriptedConfig {
    /// A v0 judge script, relative to the project directory.
    pub path: PathBuf,
    /// Time each answer takes, per request in turn: for testing deadlines.
    #[serde(default)]
    pub latency_ms: Vec<u64>,
}
impl BackendConfig {
    pub fn network(&self) -> bool {
        matches!(self, Self::Jev(_) | Self::Openai(_))
    }
}
impl Config {
    /// A configured backend, or a built-in one: `uniform`, `jev` and `openai` work without
    /// a table, with default settings.
    pub fn backend(&self, name: &str) -> Option<BackendConfig> {
        self.backends.get(name).cloned().or_else(|| match name {
            "uniform" => Some(BackendConfig::Uniform(NoSettings {})),
            "jev" => Some(BackendConfig::Jev(NetworkConfig::default())),
            "openai" => Some(BackendConfig::Openai(NetworkConfig::default())),
            _ => None,
        })
    }
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    #[serde(default)]
    policies: BTreeMap<String, toml::Value>,
    #[serde(default)]
    judge: JudgeSection,
    #[serde(default)]
    backends: BTreeMap<String, BackendConfig>,
    #[serde(default)]
    judges: BTreeMap<String, JudgeSettings>,
}
#[derive(Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct JudgeSection {
    chain: Option<Vec<String>>,
    #[serde(default)]
    offline: bool,
}
pub struct Project {
    pub program: Program,
    pub source: String,
    pub files: Vec<SourceFile>,
    pub diagnostics: Vec<Diagnostic>,
    pub config: Config,
}
impl Project {
    pub fn load(path: &Path) -> Self {
        let root = path.parent().unwrap_or(Path::new("."));
        let mut project = Self {
            program: vec![],
            source: String::new(),
            files: vec![],
            diagnostics: vec![],
            config: Config {
                root: root.to_owned(),
                ..Config::default()
            },
        };
        let mut loader = Loader {
            project: &mut project,
            root: root.to_owned(),
            loaded: HashSet::new(),
            loading: HashSet::new(),
        };
        let main = loader.load(path, None, None);
        loader.project.program.extend(main);
        let config = root.join("sway.toml");
        if config.is_file() {
            project.read_config(&config);
        }
        project
    }
    fn read_config(&mut self, path: &Path) {
        let error = |message: String| {
            Diagnostic::error("C002", format!("{}: {message}", path.display()), None)
        };
        let file: File = match std::fs::read_to_string(path) {
            Ok(text) => match toml::from_str(&text) {
                Ok(file) => file,
                Err(e) => {
                    return self
                        .diagnostics
                        .push(error(e.to_string().trim_end().to_owned()))
                }
            },
            Err(e) => {
                return self.diagnostics.push(Diagnostic::error(
                    "IO01",
                    format!("{}: {e}", path.display()),
                    None,
                ))
            }
        };
        let declared_policies = declared(&self.program, |s| match s {
            Stmt::Policy { name, .. } => Some(name),
            _ => None,
        });
        let declared_judges = declared(&self.program, |s| match s {
            Stmt::Judge { name, .. } => Some(name),
            _ => None,
        });
        let mut errors = vec![];
        for (name, value) in file.policies {
            let threshold = match value {
                toml::Value::Float(v) => v,
                toml::Value::Integer(v) => v as f64,
                _ => f64::NAN,
            };
            if !(threshold > 0.0 && threshold <= 1.0) {
                errors.push(format!("policy '{name}' must be a number in (0.0, 1.0]"));
            } else if !declared_policies.contains(&name) {
                errors.push(format!("policy '{name}' is not declared in the program"));
            } else {
                self.config.policies.insert(name, threshold);
            }
        }
        for name in file.judges.keys() {
            if !declared_judges.contains(name) {
                errors.push(format!(
                    "[judges.{name}]: judge '{name}' is not declared in the program"
                ));
            }
        }
        for (name, backend) in &file.backends {
            match backend {
                BackendConfig::Jev(n) if n.service_tier.is_some() => errors.push(format!(
                    "[backends.{name}]: service_tier is an OpenAI setting"
                )),
                BackendConfig::Openai(n) if n.fan_out.is_some() => {
                    errors.push(format!("[backends.{name}]: fan_out is a Jev setting"))
                }
                BackendConfig::Openai(NetworkConfig {
                    service_tier: Some(tier),
                    ..
                }) if !["fast", "priority", "default", "flex", "auto"].contains(&tier.as_str()) => {
                    errors.push(format!("[backends.{name}]: unknown service_tier '{tier}'"))
                }
                BackendConfig::Local(local) => {
                    for judge in local.judges.keys() {
                        if !declared_judges.contains(judge) {
                            errors.push(format!(
                                "[backends.{name}.judges.{judge}]: judge '{judge}' is not declared in the program"
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
        self.config.backends = file.backends;
        self.config.judges = file.judges;
        self.config.offline = file.judge.offline;
        if let Some(chain) = &file.judge.chain {
            if chain.is_empty() {
                errors.push("[judge] chain must name at least one backend".into());
            }
            for name in chain {
                match self.config.backend(name) {
                    None => errors.push(format!(
                        "[judge] chain names '{name}', which is neither a [backends.{name}] table nor a built-in backend (uniform, jev, openai)"
                    )),
                    Some(backend) if backend.network() && self.config.offline => errors.push(format!(
                        "[judge] offline = true forbids the network backend '{name}'"
                    )),
                    _ => {}
                }
            }
        }
        self.config.chain = file.judge.chain;
        self.diagnostics.extend(errors.into_iter().map(error));
    }
    pub fn render(&self, diagnostic: &Diagnostic) -> String {
        if let Some(span) = &diagnostic.span {
            if let Some(file) = self
                .files
                .iter()
                .find(|f| span.start >= f.offset && span.start <= f.offset + f.source.len())
            {
                let mut d = diagnostic.clone();
                d.span = Some(
                    span.start - file.offset
                        ..span.end.saturating_sub(file.offset).min(file.source.len()),
                );
                return crate::diag::render(&d, &file.path.display().to_string(), &file.source);
            }
        }
        crate::diag::render(diagnostic, "project", "")
    }
}
/// Names of top-level declarations in the entry file and in every module.
fn declared(program: &Program, pick: fn(&Stmt) -> Option<&Spanned<String>>) -> HashSet<String> {
    let mut names = HashSet::new();
    for stmt in program {
        if let Stmt::Module { body, .. } = &stmt.node {
            names.extend(declared(body, pick));
        } else if let Some(name) = pick(&stmt.node) {
            names.insert(name.node.clone());
        }
    }
    names
}
struct Loader<'a> {
    project: &'a mut Project,
    root: PathBuf,
    loaded: HashSet<PathBuf>,
    loading: HashSet<PathBuf>,
}
impl Loader<'_> {
    fn load(&mut self, path: &Path, module: Option<&str>, import_span: Option<&Span>) -> Program {
        let canonical = match path.canonicalize() {
            Ok(p) => p,
            Err(e) => {
                self.project.diagnostics.push(Diagnostic::error(
                    "IO01",
                    format!("{}: {e}", path.display()),
                    import_span.cloned(),
                ));
                return vec![];
            }
        };
        if self.loading.contains(&canonical) {
            self.project.diagnostics.push(Diagnostic::error(
                "M002",
                format!("cyclic import of {}", path.display()),
                import_span.cloned(),
            ));
            return vec![];
        }
        if self.loaded.contains(&canonical) {
            return vec![];
        }
        self.loading.insert(canonical.clone());
        let source = match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                self.project.diagnostics.push(Diagnostic::error(
                    "IO01",
                    format!("{}: {e}", path.display()),
                    import_span.cloned(),
                ));
                return vec![];
            }
        };
        let offset = self.project.source.len();
        self.project.source.push_str(&source);
        self.project.source.push('\n');
        let (program, diagnostics) = parse_at(&source, offset);
        self.project.diagnostics.extend(diagnostics);
        self.project.files.push(SourceFile {
            path: path.to_owned(),
            source,
            offset,
        });
        for stmt in &program {
            if let Stmt::Import { module, .. } = &stmt.node {
                let candidate = self
                    .root
                    .join(module.node.replace('.', "/"))
                    .with_extension("sway");
                if candidate.is_file() || !crate::stdlib::is_module(&module.node) {
                    self.load(&candidate, Some(&module.node), Some(&module.span));
                }
            }
        }
        self.loading.remove(&canonical);
        self.loaded.insert(canonical);
        if let Some(name) = module {
            self.project.program.push(Spanned {
                node: Stmt::Module {
                    name: name.to_owned(),
                    body: program,
                },
                span: offset..self.project.source.len(),
            });
            vec![]
        } else {
            program
        }
    }
}
