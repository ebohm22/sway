use crate::ast::Span;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("[{code}] {message}")]
pub struct Diagnostic {
    pub code: &'static str,
    pub message: String,
    pub span: Option<Span>,
    pub severity: Severity,
    pub help: Option<String>,
}

impl Diagnostic {
    pub fn error(code: &'static str, message: impl Into<String>, span: Option<Span>) -> Self {
        Self {
            code,
            message: message.into(),
            span,
            severity: Severity::Error,
            help: None,
        }
    }
}

pub fn render(d: &Diagnostic, path: &str, src: &str) -> String {
    use ariadne::{Config, IndexType, Label, Report, ReportKind, Source};
    use std::io::IsTerminal;
    let kind = match d.severity {
        Severity::Error => ReportKind::Error,
        Severity::Warning => ReportKind::Warning,
    };
    let span = d.span.clone().unwrap_or(0..0);
    let mut report = Report::build(kind, (path, span.clone()))
        .with_code(d.code)
        .with_message(&d.message)
        .with_config(
            Config::default()
                .with_color(std::io::stderr().is_terminal())
                .with_index_type(IndexType::Byte),
        );
    if d.span.is_some() {
        report = report.with_label(Label::new((path, span)).with_message(&d.message));
    }
    if let Some(help) = &d.help {
        report = report.with_help(help);
    }
    let mut buffer = Vec::new();
    if report
        .finish()
        .write((path, Source::from(src)), &mut buffer)
        .is_err()
    {
        return format!(
            "[{}] {:?}: {} ({path})\n{}\n",
            d.code,
            d.severity,
            d.message,
            d.help.as_deref().unwrap_or("")
        );
    }
    String::from_utf8_lossy(&buffer).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rendering_contains_location_and_help() {
        let src = "// é\nlet n = 4\ndecide n is even { yes (>= 0.9) -> skip }";
        let program = crate::parser::parse(src).unwrap();
        let diagnostics = crate::check::check(&program);
        let text = render(&diagnostics[0], "input.sway", src);
        for expected in [
            "E001",
            "Error",
            "decide requires",
            "input.sway:3:",
            "decide n is even",
            "add an 'unsure",
        ] {
            assert!(text.contains(expected), "{text}");
        }
        assert!(render(&diagnostics[1], "input.sway", src).contains("Warning"));
    }
    #[test]
    fn eof_and_absent_spans() {
        let src = "for i in 0..3 {";
        let text = render(&crate::parser::parse(src).unwrap_err(), "input.sway", src);
        assert!(text.contains("P002"));
        assert!(text.contains("input.sway:1:"));
        let text = render(
            &Diagnostic::error("IO01", "missing.sway: unreadable", None),
            "missing.sway",
            "",
        );
        assert!(text.contains("IO01"));
        assert!(text.contains("missing.sway"));
    }
}
