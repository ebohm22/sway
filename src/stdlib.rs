//! Small exact standard library. Collection updates return new values.
use crate::{
    ast::Span,
    diag::Diagnostic,
    interp::{Interpreter, Signal, Value},
    runtime::Judge,
};
use std::io::Write;

pub fn is_module(name: &str) -> bool {
    matches!(
        name,
        "str" | "math" | "list" | "map" | "json" | "io" | "time" | "stream"
    )
}
pub fn has(module: &str, name: &str) -> bool {
    match module {
        "str" => matches!(
            name,
            "from"
                | "len"
                | "trim"
                | "lower"
                | "upper"
                | "contains"
                | "starts_with"
                | "split"
                | "join"
                | "int"
        ),
        "math" => matches!(name, "abs" | "min" | "max" | "sqrt" | "floor" | "ceil"),
        "list" => matches!(
            name,
            "len" | "is_empty" | "push" | "get" | "map" | "filter" | "max_by"
        ),
        "map" => matches!(name, "new" | "len" | "get" | "insert" | "contains" | "keys"),
        "json" => matches!(
            name,
            "parse" | "stringify" | "get" | "array" | "str" | "int" | "float" | "bool"
        ),
        "io" => matches!(name, "read" | "write"),
        "time" => matches!(name, "now" | "seconds" | "millis"),
        "stream" => name == "replay",
        _ => false,
    }
}
pub(crate) fn call<J: Judge, W: Write>(
    interpreter: &mut Interpreter<'_, J, W>,
    name: &str,
    args: Vec<Value>,
    span: &Span,
) -> Result<Value, Signal> {
    use Value::*;
    let mismatch = || {
        Signal::Error(Diagnostic::error(
            "R002",
            format!("invalid arguments to {name}"),
            Some(span.clone()),
        ))
    };
    let overflow = || {
        Signal::Error(Diagnostic::error(
            "R004",
            "integer overflow",
            Some(span.clone()),
        ))
    };
    match (name, args.as_slice()) {
        ("stop", [Str(reason)]) => Err(Signal::Stop(reason.clone())),
        ("time.now", []) => {
            let t = interpreter.now(span)?;
            Ok(Duration(i64::try_from(t.as_nanos()).unwrap_or(i64::MAX)))
        }
        ("time.seconds", [Duration(ns)]) => Ok(Float(*ns as f64 / 1e9)),
        ("time.millis", [Duration(ns)]) => Ok(Float(*ns as f64 / 1e6)),
        ("stream.replay", [Str(path)]) => crate::interp::Recording::load(path)
            .map(|r| Stream(std::rc::Rc::new(r)))
            .map_err(|e| Signal::Error(Diagnostic::error("R009", e, Some(span.clone())))),
        ("Ok", [v]) => Ok(Value::ok(v.clone())),
        ("Err", [v]) => Ok(Variant {
            name: "Err".into(),
            payload: vec![v.clone()],
        }),
        ("Some", [v]) => Ok(Value::some(v.clone())),
        ("str.from", [v]) => Ok(Str(v.to_string())),
        ("str.len", [Str(s)]) => Ok(Int(s.chars().count() as i64)),
        ("str.trim", [Str(s)]) => Ok(Str(s.trim().to_owned())),
        ("str.lower", [Str(s)]) => Ok(Str(s.to_lowercase())),
        ("str.upper", [Str(s)]) => Ok(Str(s.to_uppercase())),
        ("str.contains", [Str(a), Str(b)]) => Ok(Bool(a.contains(b))),
        ("str.starts_with", [Str(a), Str(b)]) => Ok(Bool(a.starts_with(b))),
        ("str.split", [Str(a), Str(b)]) => {
            Ok(List(a.split(b).map(|s| Str(s.to_owned())).collect()))
        }
        ("str.join", [List(values), Str(separator)]) => {
            let values = values
                .iter()
                .map(|v| match v {
                    Str(s) => Ok(s.as_str()),
                    _ => Err(mismatch()),
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Str(values.join(separator)))
        }
        ("str.int", [Str(s)]) => Ok(match s.parse::<i64>() {
            Ok(n) => Value::ok(Int(n)),
            Err(e) => Value::err(e.to_string()),
        }),
        ("math.abs", [Int(n)]) => n.checked_abs().map(Int).ok_or_else(overflow),
        ("math.abs", [v]) => number(v).map(|n| Float(n.abs())).ok_or_else(mismatch),
        ("math.min" | "math.max", [Int(a), Int(b)]) => Ok(Int(if name == "math.min" {
            *a.min(b)
        } else {
            *a.max(b)
        })),
        ("math.min" | "math.max", [a, b]) => {
            let a = number(a).ok_or_else(mismatch)?;
            let b = number(b).ok_or_else(mismatch)?;
            Ok(Float(if name == "math.min" {
                a.min(b)
            } else {
                a.max(b)
            }))
        }
        ("math.sqrt" | "math.floor" | "math.ceil", [v]) => {
            let n = number(v).ok_or_else(mismatch)?;
            Ok(Float(match name {
                "math.sqrt" => n.sqrt(),
                "math.floor" => n.floor(),
                _ => n.ceil(),
            }))
        }
        ("io.read", [Str(path)]) => Ok(match std::fs::read_to_string(path) {
            Ok(s) => Value::ok(Str(s)),
            Err(e) => Value::err(format!("{path}: {e}")),
        }),
        ("io.write", [Str(path), Str(text)]) => Ok(match std::fs::write(path, text) {
            Ok(()) => Value::ok(Unit),
            Err(e) => Value::err(format!("{path}: {e}")),
        }),
        ("json.parse", [Str(text)]) => Ok(match serde_json::from_str(text) {
            Ok(v) => Value::ok(Json(v)),
            Err(e) => Value::err(e.to_string()),
        }),
        ("json.stringify", [v]) => Ok(Str(to_json(v)
            .map_err(|e| Signal::Error(Diagnostic::error("R005", e, Some(span.clone()))))?
            .to_string())),
        ("json.get", [Json(v), Str(key)]) => Ok(v.get(key).cloned().map_or_else(
            || Value::err(format!("missing JSON field '{key}'")),
            |v| Value::ok(Json(v)),
        )),
        ("json.array", [Json(v)]) => Ok(v.as_array().map_or_else(
            || Value::err("expected JSON array"),
            |a| Value::ok(List(a.iter().cloned().map(Json).collect())),
        )),
        ("json.str", [Json(v)]) => Ok(v.as_str().map_or_else(
            || Value::err("expected JSON string"),
            |s| Value::ok(Str(s.to_owned())),
        )),
        ("json.int", [Json(v)]) => Ok(v.as_i64().map_or_else(
            || Value::err("expected JSON integer"),
            |n| Value::ok(Int(n)),
        )),
        ("json.float", [Json(v)]) => Ok(v.as_f64().map_or_else(
            || Value::err("expected JSON number"),
            |n| Value::ok(Float(n)),
        )),
        ("json.bool", [Json(v)]) => Ok(v.as_bool().map_or_else(
            || Value::err("expected JSON boolean"),
            |n| Value::ok(Bool(n)),
        )),
        ("list.len", [List(items)]) => Ok(Int(items.len() as i64)),
        ("list.is_empty", [List(items)]) => Ok(Bool(items.is_empty())),
        ("list.push", [List(items), value]) => {
            let mut items = items.clone();
            items.push(value.clone());
            Ok(List(items))
        }
        ("list.get", [List(items), Int(i)]) => Ok(usize::try_from(*i)
            .ok()
            .and_then(|i| items.get(i))
            .map_or_else(Value::none, |v| Value::some(v.clone()))),
        ("list.map" | "list.filter" | "list.max_by", [List(items), function]) => {
            let mut out = vec![];
            let mut best: Option<(f64, Value)> = None;
            for item in items {
                let result = interpreter.call(function.clone(), vec![item.clone()], span)?;
                match name {
                    "list.map" => out.push(result),
                    "list.filter" => match result {
                        Bool(true) => out.push(item.clone()),
                        Bool(false) => {}
                        _ => return Err(mismatch()),
                    },
                    _ => {
                        let key = number(&result).ok_or_else(mismatch)?;
                        if best.as_ref().is_none_or(|(old, _)| key > *old) {
                            best = Some((key, item.clone()));
                        }
                    }
                }
            }
            Ok(if name == "list.max_by" {
                best.map_or_else(Value::none, |(_, v)| Value::some(v))
            } else {
                List(out)
            })
        }
        ("map.new", []) => Ok(Map(vec![])),
        ("map.len", [Map(entries)]) => Ok(Int(entries.len() as i64)),
        ("map.keys", [Map(entries)]) => Ok(List(entries.iter().map(|(k, _)| k.clone()).collect())),
        ("map.get", [Map(entries), key]) => Ok(entries
            .iter()
            .find(|(k, _)| k == key)
            .map_or_else(Value::none, |(_, v)| Value::some(v.clone()))),
        ("map.contains", [Map(entries), key]) => Ok(Bool(entries.iter().any(|(k, _)| k == key))),
        ("map.insert", [Map(entries), key, value]) => {
            let mut entries = entries.clone();
            if let Some((_, v)) = entries.iter_mut().find(|(k, _)| k == key) {
                *v = value.clone();
            } else {
                entries.push((key.clone(), value.clone()));
            }
            Ok(Map(entries))
        }
        _ => Err(mismatch()),
    }
}
fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Int(n) => Some(*n as f64),
        Value::Float(n) => Some(*n),
        _ => None,
    }
}
pub(crate) fn to_json(v: &Value) -> Result<serde_json::Value, String> {
    use serde_json::Value as J;
    match v {
        Value::Int(n) => Ok(J::from(*n)),
        Value::Float(n) => serde_json::Number::from_f64(*n)
            .map(J::Number)
            .ok_or_else(|| "non-finite number cannot be JSON".into()),
        Value::Bool(b) => Ok(J::Bool(*b)),
        Value::Str(s) => Ok(J::String(s.clone())),
        Value::Unit => Ok(J::Null),
        // Durations reach judges as seconds.
        Value::Duration(ns) => serde_json::Number::from_f64(*ns as f64 / 1e9)
            .map(J::Number)
            .ok_or_else(|| "invalid duration".into()),
        Value::Json(v) => Ok(v.clone()),
        Value::List(items) => items
            .iter()
            .map(to_json)
            .collect::<Result<Vec<_>, _>>()
            .map(J::Array),
        Value::Record(fields) => fields
            .iter()
            .map(|(k, v)| Ok((k.clone(), to_json(v)?)))
            .collect::<Result<serde_json::Map<_, _>, _>>()
            .map(J::Object),
        Value::Map(entries) => entries
            .iter()
            .map(|(k, v)| {
                if let Value::Str(k) = k {
                    Ok((k.clone(), to_json(v)?))
                } else {
                    Err("JSON object keys must be strings".into())
                }
            })
            .collect::<Result<serde_json::Map<_, _>, _>>()
            .map(J::Object),
        Value::Variant { name, payload } => Ok(
            serde_json::json!({"variant":name,"payload":payload.iter().map(to_json).collect::<Result<Vec<_>,_>>()?}),
        ),
        _ => Err("functions cannot be serialized to JSON".into()),
    }
}
