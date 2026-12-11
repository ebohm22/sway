//! A small ONNX runtime for local judges.
//!
//! It covers the classifiers that answer judges on the robot: dense layers (Gemm, MatMul),
//! elementwise arithmetic with broadcasting, activations, softmax and shape operators, on
//! 32-bit floats. Models are read straight from their protobuf encoding, with no
//! dependency, and a run evaluates only the nodes its output needs. Convolutional image
//! models (M7) are what ONNX Runtime bindings are for.
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}
impl Tensor {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self, String> {
        let count: usize = shape.iter().product();
        if count != data.len() {
            return Err(format!(
                "shape {shape:?} does not hold {} values",
                data.len()
            ));
        }
        Ok(Self { shape, data })
    }
    fn count(shape: &[usize]) -> usize {
        shape.iter().product()
    }
}

#[derive(Debug, Clone)]
enum Attribute {
    Float(f32),
    Int(i64),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
    Tensor(Tensor),
    Other,
}
#[derive(Debug, Clone)]
struct Node {
    op: String,
    domain: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attributes: HashMap<String, Attribute>,
}
impl Node {
    fn int(&self, name: &str) -> Option<i64> {
        match self.attributes.get(name) {
            Some(Attribute::Int(v)) => Some(*v),
            _ => None,
        }
    }
    fn float(&self, name: &str) -> Option<f32> {
        match self.attributes.get(name) {
            Some(Attribute::Float(v)) => Some(*v),
            _ => None,
        }
    }
    fn ints(&self, name: &str) -> Option<Vec<i64>> {
        match self.attributes.get(name) {
            Some(Attribute::Ints(v)) => Some(v.clone()),
            _ => None,
        }
    }
}

/// A graph input: its name and declared dimensions (None when symbolic or undeclared).
#[derive(Debug, Clone, PartialEq)]
pub struct Input {
    pub name: String,
    pub dims: Option<Vec<Option<usize>>>,
}
#[derive(Debug, Clone)]
pub struct Model {
    nodes: Vec<Node>,
    initializers: HashMap<String, Tensor>,
    /// Inputs fed at run time.
    inputs: Vec<Input>,
    outputs: Vec<String>,
    /// Opset version of the default domain; some operators changed their inputs over time.
    opset: i64,
}

// ---------------------------------------------------------------------------------------
// Protobuf decoding

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}
enum Field<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}
impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|end| *end <= self.bytes.len())
            .ok_or("truncated model file")?;
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }
    fn varint(&mut self) -> Result<u64, String> {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = self.take(1)?[0];
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err("malformed varint in model file".into())
    }
    fn next(&mut self) -> Result<Option<(u64, Field<'a>)>, String> {
        if self.pos >= self.bytes.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let field = match key & 7 {
            0 => Field::Varint(self.varint()?),
            1 => Field::Fixed64(u64::from_le_bytes(
                self.take(8)?.try_into().unwrap_or([0; 8]),
            )),
            2 => {
                let len = usize::try_from(self.varint()?).map_err(|_| "field too long")?;
                Field::Bytes(self.take(len)?)
            }
            5 => Field::Fixed32(u32::from_le_bytes(
                self.take(4)?.try_into().unwrap_or([0; 4]),
            )),
            wire => return Err(format!("unsupported protobuf wire type {wire}")),
        };
        Ok(Some((key >> 3, field)))
    }
}
fn text(field: Field) -> Result<String, String> {
    match field {
        Field::Bytes(b) => {
            String::from_utf8(b.to_vec()).map_err(|_| "invalid UTF-8 in model".into())
        }
        _ => Err("expected a string field".into()),
    }
}
/// Repeated integers, packed or one per field.
fn varints(field: Field, out: &mut Vec<i64>) -> Result<(), String> {
    match field {
        Field::Varint(v) => out.push(v as i64),
        Field::Bytes(b) => {
            let mut r = Reader::new(b);
            while r.pos < b.len() {
                out.push(r.varint()? as i64);
            }
        }
        _ => return Err("expected integers".into()),
    }
    Ok(())
}
/// Repeated floats, packed or one per field.
fn floats(field: Field, out: &mut Vec<f32>) -> Result<(), String> {
    match field {
        Field::Fixed32(v) => out.push(f32::from_bits(v)),
        Field::Bytes(b) => out.extend(
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        ),
        _ => return Err("expected floats".into()),
    }
    Ok(())
}
fn doubles(field: Field, out: &mut Vec<f32>) -> Result<(), String> {
    match field {
        Field::Fixed64(v) => out.push(f64::from_bits(v) as f32),
        Field::Bytes(b) => {
            out.extend(b.chunks_exact(8).map(|c| {
                f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32
            }))
        }
        _ => return Err("expected doubles".into()),
    }
    Ok(())
}
/// A TensorProto, with every numeric element type converted to f32.
fn tensor(bytes: &[u8]) -> Result<(String, Tensor), String> {
    let (mut dims, mut kind, mut name) = (vec![], 1u64, String::new());
    let (mut values, mut integers, mut raw) = (vec![], vec![], None);
    let mut r = Reader::new(bytes);
    while let Some((number, field)) = r.next()? {
        match number {
            1 => varints(field, &mut dims)?,
            2 => {
                if let Field::Varint(v) = field {
                    kind = v;
                }
            }
            4 => floats(field, &mut values)?,
            5 | 7 | 11 => varints(field, &mut integers)?,
            8 => name = text(field)?,
            9 => {
                if let Field::Bytes(b) = field {
                    raw = Some(b);
                }
            }
            10 => doubles(field, &mut values)?,
            13 | 14 => return Err("tensors stored outside the model file are not supported".into()),
            _ => {}
        }
    }
    let shape = dims
        .iter()
        .map(|d| usize::try_from(*d).map_err(|_| format!("negative dimension in {name}")))
        .collect::<Result<Vec<_>, _>>()?;
    let data: Vec<f32> = match raw {
        Some(raw) => {
            let fixed = |width: usize, read: &dyn Fn(&[u8]) -> f32| -> Vec<f32> {
                raw.chunks_exact(width).map(read).collect()
            };
            match kind {
                1 => fixed(4, &|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                11 => fixed(8, &|c| {
                    f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32
                }),
                6 => fixed(4, &|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32),
                7 => fixed(8, &|c| {
                    i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32
                }),
                2 | 9 => raw.iter().map(|b| f32::from(*b)).collect(),
                3 => raw.iter().map(|b| f32::from(*b as i8)).collect(),
                _ => return Err(format!("tensor {name} has unsupported element type {kind}")),
            }
        }
        None if matches!(kind, 1 | 11) => values,
        None => integers.iter().map(|v| *v as f32).collect(),
    };
    let tensor = Tensor::new(shape, data).map_err(|e| format!("tensor {name}: {e}"))?;
    Ok((name, tensor))
}
fn attribute(bytes: &[u8]) -> Result<(String, Attribute), String> {
    let (mut name, mut kind) = (String::new(), 0u64);
    let (mut f, mut i, mut t) = (None, None, None);
    let (mut fs, mut is) = (vec![], vec![]);
    let mut r = Reader::new(bytes);
    while let Some((number, field)) = r.next()? {
        match number {
            1 => name = text(field)?,
            2 => {
                if let Field::Fixed32(v) = field {
                    f = Some(f32::from_bits(v));
                }
            }
            3 => {
                if let Field::Varint(v) = field {
                    i = Some(v as i64);
                }
            }
            5 => {
                if let Field::Bytes(b) = field {
                    t = Some(tensor(b)?.1);
                }
            }
            7 => floats(field, &mut fs)?,
            8 => varints(field, &mut is)?,
            20 => {
                if let Field::Varint(v) = field {
                    kind = v;
                }
            }
            _ => {}
        }
    }
    // AttributeType: 1 FLOAT, 2 INT, 4 TENSOR, 6 FLOATS, 7 INTS. Older writers omit it.
    let value = match (kind, f, i, t) {
        (1, Some(f), ..) | (0, Some(f), None, None) => Attribute::Float(f),
        (2, _, Some(i), _) | (0, None, Some(i), None) => Attribute::Int(i),
        (4, .., Some(t)) | (0, None, None, Some(t)) => Attribute::Tensor(t),
        (6, ..) => Attribute::Floats(fs),
        (7, ..) => Attribute::Ints(is),
        (0, None, None, None) if !fs.is_empty() => Attribute::Floats(fs),
        (0, None, None, None) if !is.is_empty() => Attribute::Ints(is),
        _ => Attribute::Other,
    };
    Ok((name, value))
}
fn node(bytes: &[u8]) -> Result<Node, String> {
    let mut node = Node {
        op: String::new(),
        domain: String::new(),
        inputs: vec![],
        outputs: vec![],
        attributes: HashMap::new(),
    };
    let mut r = Reader::new(bytes);
    while let Some((number, field)) = r.next()? {
        match number {
            1 => node.inputs.push(text(field)?),
            2 => node.outputs.push(text(field)?),
            4 => node.op = text(field)?,
            5 => {
                if let Field::Bytes(b) = field {
                    let (name, value) = attribute(b)?;
                    node.attributes.insert(name, value);
                }
            }
            7 => node.domain = text(field)?,
            _ => {}
        }
    }
    Ok(node)
}
/// A ValueInfoProto's name and, when declared, the dimensions of its tensor type.
fn value_info(bytes: &[u8]) -> Result<Input, String> {
    let (mut name, mut dims) = (String::new(), None);
    let mut r = Reader::new(bytes);
    while let Some((number, field)) = r.next()? {
        match (number, field) {
            (1, field) => name = text(field)?,
            // TypeProto.tensor_type (1) -> TypeProto.Tensor.shape (2) -> dim (1)*
            (2, Field::Bytes(type_proto)) => {
                let mut t = Reader::new(type_proto);
                while let Some((1, Field::Bytes(tensor_type))) = t.next()? {
                    let mut tt = Reader::new(tensor_type);
                    while let Some((n, f)) = tt.next()? {
                        if let (2, Field::Bytes(shape)) = (n, f) {
                            // TensorShapeProto.dim (1): dim_value (1) or dim_param (2).
                            let mut s = Reader::new(shape);
                            let mut found = vec![];
                            while let Some((d, field)) = s.next()? {
                                if let (1, Field::Bytes(dim)) = (d, field) {
                                    let mut value = None;
                                    let mut v = Reader::new(dim);
                                    while let Some((k, f)) = v.next()? {
                                        if let (1, Field::Varint(x)) = (k, f) {
                                            value = usize::try_from(x).ok();
                                        }
                                    }
                                    found.push(value);
                                }
                            }
                            dims = Some(found);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(Input { name, dims })
}

impl Model {
    pub fn load(bytes: &[u8]) -> Result<Self, String> {
        let mut model = Self {
            nodes: vec![],
            initializers: HashMap::new(),
            inputs: vec![],
            outputs: vec![],
            opset: 1,
        };
        let mut graph = None;
        let mut r = Reader::new(bytes);
        while let Some((number, field)) = r.next()? {
            match (number, field) {
                (7, Field::Bytes(b)) => graph = Some(b),
                (8, Field::Bytes(b)) => {
                    let (mut domain, mut version) = (String::new(), 1);
                    let mut o = Reader::new(b);
                    while let Some((n, f)) = o.next()? {
                        match (n, f) {
                            (1, f) => domain = text(f)?,
                            (2, Field::Varint(v)) => version = v as i64,
                            _ => {}
                        }
                    }
                    if domain.is_empty() || domain == "ai.onnx" {
                        model.opset = version;
                    }
                }
                _ => {}
            }
        }
        let graph = graph.ok_or("the file holds no ONNX graph")?;
        let mut declared = vec![];
        let mut r = Reader::new(graph);
        while let Some((number, field)) = r.next()? {
            match (number, field) {
                (1, Field::Bytes(b)) => model.nodes.push(node(b)?),
                (5, Field::Bytes(b)) => {
                    let (name, t) = tensor(b)?;
                    model.initializers.insert(name, t);
                }
                (11, Field::Bytes(b)) => declared.push(value_info(b)?),
                (12, Field::Bytes(b)) => model.outputs.push(value_info(b)?.name),
                _ => {}
            }
        }
        model.inputs = declared
            .into_iter()
            .filter(|input| !model.initializers.contains_key(&input.name))
            .collect();
        if model.outputs.is_empty() {
            return Err("the ONNX graph has no outputs".into());
        }
        Ok(model)
    }
    /// The inputs fed at run time.
    pub fn inputs(&self) -> &[Input] {
        &self.inputs
    }
    pub fn outputs(&self) -> &[String] {
        &self.outputs
    }
    /// Evaluate `output` from the model's single run-time input.
    pub fn run(&self, input: Tensor, output: &str) -> Result<Tensor, String> {
        let [Input {
            name: input_name, ..
        }] = self.inputs.as_slice()
        else {
            return Err(format!(
                "the model has {} run-time inputs; local judges use models with one",
                self.inputs.len()
            ));
        };
        // Evaluate only the nodes the output depends on (nodes are topologically sorted).
        let mut needed: HashSet<&str> = HashSet::from([output]);
        let mut plan = vec![];
        for node in self.nodes.iter().rev() {
            if node.outputs.iter().any(|o| needed.contains(o.as_str())) {
                needed.extend(node.inputs.iter().map(String::as_str));
                plan.push(node);
            }
        }
        let mut values: HashMap<&str, Tensor> = HashMap::from([(input_name.as_str(), input)]);
        for node in plan.into_iter().rev() {
            let results = {
                let args: Vec<Option<&Tensor>> = node
                    .inputs
                    .iter()
                    .map(|name| {
                        if name.is_empty() {
                            return Ok(None);
                        }
                        values
                            .get(name.as_str())
                            .or_else(|| self.initializers.get(name))
                            .map(Some)
                            .ok_or_else(|| {
                                format!("{} reads {name}, which nothing computes", node.op)
                            })
                    })
                    .collect::<Result<_, String>>()?;
                self.apply(node, &args)?
            };
            for (name, tensor) in node.outputs.iter().zip(results) {
                values.insert(name, tensor);
            }
        }
        values
            .remove(output)
            .or_else(|| self.initializers.get(output).cloned())
            .ok_or_else(|| format!("the model computes no output named {output}"))
    }
    fn apply(&self, node: &Node, args: &[Option<&Tensor>]) -> Result<Vec<Tensor>, String> {
        let arg = |i: usize| {
            args.get(i)
                .copied()
                .flatten()
                .ok_or_else(|| format!("{} is missing input {i}", node.op))
        };
        if !(node.domain.is_empty() || node.domain == "ai.onnx") {
            return Err(format!(
                "unsupported ONNX operator {}.{}",
                node.domain, node.op
            ));
        }
        let result = match node.op.as_str() {
            "Identity" | "Dropout" => arg(0)?.clone(),
            "Relu" => unary(arg(0)?, |x| x.max(0.0)),
            "LeakyRelu" => {
                let alpha = node.float("alpha").unwrap_or(0.01);
                unary(arg(0)?, |x| if x < 0.0 { alpha * x } else { x })
            }
            "Sigmoid" => unary(arg(0)?, |x| 1.0 / (1.0 + (-x).exp())),
            "Tanh" => unary(arg(0)?, f32::tanh),
            "Exp" => unary(arg(0)?, f32::exp),
            "Log" => unary(arg(0)?, f32::ln),
            "Neg" => unary(arg(0)?, |x| -x),
            "Abs" => unary(arg(0)?, f32::abs),
            "Sqrt" => unary(arg(0)?, f32::sqrt),
            "Reciprocal" => unary(arg(0)?, f32::recip),
            "Floor" => unary(arg(0)?, f32::floor),
            "Ceil" => unary(arg(0)?, f32::ceil),
            "Softplus" => unary(arg(0)?, |x| x.exp().ln_1p()),
            "Erf" => unary(arg(0)?, erf),
            "Add" | "Sub" | "Mul" | "Div" | "Pow" => binary(&node.op, arg(0)?, arg(1)?)?,
            "MatMul" => matmul(arg(0)?, arg(1)?)?,
            "Gemm" => gemm(node, arg(0)?, arg(1)?, args.get(2).copied().flatten())?,
            "Softmax" | "LogSoftmax" => {
                let x = arg(0)?;
                let default = if self.opset >= 13 { -1 } else { 1 };
                let axis = axis(node.int("axis").unwrap_or(default), x.shape.len())?;
                // Before opset 13 the input is flattened to 2-D at `axis`.
                let (outer, dim, inner) = if self.opset >= 13 {
                    let s = &x.shape;
                    (
                        Tensor::count(&s[..axis]),
                        s[axis],
                        Tensor::count(&s[axis + 1..]),
                    )
                } else {
                    let s = &x.shape;
                    (Tensor::count(&s[..axis]), Tensor::count(&s[axis..]), 1)
                };
                softmax(x, outer, dim, inner, node.op == "LogSoftmax")
            }
            "Flatten" => {
                let x = arg(0)?;
                let axis = axis(node.int("axis").unwrap_or(1), x.shape.len() + 1)?;
                let shape = vec![
                    Tensor::count(&x.shape[..axis]),
                    Tensor::count(&x.shape[axis..]),
                ];
                Tensor::new(shape, x.data.clone())?
            }
            "Reshape" => reshape(arg(0)?, arg(1)?, node.int("allowzero").unwrap_or(0) != 0)?,
            "Squeeze" | "Unsqueeze" => {
                let axes = match node.ints("axes") {
                    Some(axes) => Some(axes),
                    None => args
                        .get(1)
                        .copied()
                        .flatten()
                        .map(|t| t.data.iter().map(|v| *v as i64).collect()),
                };
                squeeze(arg(0)?, axes, node.op == "Unsqueeze")?
            }
            "Concat" => {
                let inputs: Vec<&Tensor> = args.iter().copied().flatten().collect();
                let rank = inputs.first().map_or(0, |t| t.shape.len());
                concat(&inputs, axis(node.int("axis").unwrap_or(0), rank)?)?
            }
            "Transpose" => transpose(arg(0)?, node.ints("perm"))?,
            "Clip" => {
                let (low, high) = if self.opset >= 11 {
                    let bound = |i: usize| {
                        args.get(i)
                            .copied()
                            .flatten()
                            .and_then(|t| t.data.first().copied())
                    };
                    (bound(1), bound(2))
                } else {
                    (node.float("min"), node.float("max"))
                };
                let (low, high) = (
                    low.unwrap_or(f32::NEG_INFINITY),
                    high.unwrap_or(f32::INFINITY),
                );
                unary(arg(0)?, |x| x.max(low).min(high))
            }
            "Constant" => match node.attributes.get("value") {
                Some(Attribute::Tensor(t)) => t.clone(),
                _ => match (node.float("value_float"), node.int("value_int")) {
                    (Some(v), _) => Tensor::new(vec![], vec![v])?,
                    (_, Some(v)) => Tensor::new(vec![], vec![v as f32])?,
                    _ => match (node.attributes.get("value_floats"), node.ints("value_ints")) {
                        (Some(Attribute::Floats(v)), _) => Tensor::new(vec![v.len()], v.clone())?,
                        (_, Some(v)) => {
                            Tensor::new(vec![v.len()], v.iter().map(|x| *x as f32).collect())?
                        }
                        _ => return Err("Constant has no supported value".into()),
                    },
                },
            },
            "Cast" => match node.int("to").unwrap_or(1) {
                6 | 7 | 3 | 5 | 12 | 13 => unary(arg(0)?, f32::trunc),
                9 => unary(arg(0)?, |x| f32::from(u8::from(x != 0.0))),
                _ => arg(0)?.clone(),
            },
            "BatchNormalization" => batch_norm(
                [arg(0)?, arg(1)?, arg(2)?, arg(3)?, arg(4)?],
                node.float("epsilon").unwrap_or(1e-5),
            )?,
            other => return Err(format!("unsupported ONNX operator {other}")),
        };
        Ok(vec![result])
    }
}

// ---------------------------------------------------------------------------------------
// Operators

fn unary(x: &Tensor, f: impl Fn(f32) -> f32) -> Tensor {
    Tensor {
        shape: x.shape.clone(),
        data: x.data.iter().map(|v| f(*v)).collect(),
    }
}
/// A normalized axis in 0..rank.
fn axis(axis: i64, rank: usize) -> Result<usize, String> {
    let rank_i = rank as i64;
    let a = if axis < 0 { axis + rank_i } else { axis };
    usize::try_from(a)
        .ok()
        .filter(|a| *a < rank.max(1))
        .ok_or_else(|| format!("axis {axis} is out of range for rank {rank}"))
}
/// Strides for reading a tensor of `shape` broadcast to `rank` dimensions.
fn broadcast_strides(shape: &[usize], rank: usize) -> Vec<usize> {
    let padded: Vec<usize> = std::iter::repeat_n(1, rank - shape.len())
        .chain(shape.iter().copied())
        .collect();
    let mut strides = vec![0; rank];
    let mut stride = 1;
    for d in (0..rank).rev() {
        strides[d] = if padded[d] == 1 { 0 } else { stride };
        stride *= padded[d];
    }
    strides
}
fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, String> {
    let rank = a.len().max(b.len());
    let pad = |s: &[usize]| -> Vec<usize> {
        std::iter::repeat_n(1, rank - s.len())
            .chain(s.iter().copied())
            .collect()
    };
    pad(a)
        .into_iter()
        .zip(pad(b))
        .map(|(x, y)| match (x, y) {
            (x, y) if x == y || y == 1 => Ok(x),
            (1, y) => Ok(y),
            _ => Err(format!("shapes {a:?} and {b:?} do not broadcast")),
        })
        .collect()
}
fn binary(op: &str, a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    let f: fn(f32, f32) -> f32 = match op {
        "Add" => |x, y| x + y,
        "Sub" => |x, y| x - y,
        "Mul" => |x, y| x * y,
        "Div" => |x, y| x / y,
        _ => f32::powf,
    };
    if a.shape == b.shape {
        let data = a.data.iter().zip(&b.data).map(|(x, y)| f(*x, *y)).collect();
        return Ok(Tensor {
            shape: a.shape.clone(),
            data,
        });
    }
    let shape = broadcast_shape(&a.shape, &b.shape)?;
    let (sa, sb) = (
        broadcast_strides(&a.shape, shape.len()),
        broadcast_strides(&b.shape, shape.len()),
    );
    let count = Tensor::count(&shape);
    let mut data = Vec::with_capacity(count);
    let mut index = vec![0; shape.len()];
    for _ in 0..count {
        let offset =
            |strides: &[usize]| -> usize { index.iter().zip(strides).map(|(i, s)| i * s).sum() };
        data.push(f(a.data[offset(&sa)], b.data[offset(&sb)]));
        for d in (0..shape.len()).rev() {
            index[d] += 1;
            if index[d] < shape[d] {
                break;
            }
            index[d] = 0;
        }
    }
    Ok(Tensor { shape, data })
}
/// Row-major [m, k] x [k, n].
fn product(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let x = a[i * k + p];
            if x != 0.0 {
                let row = &b[p * n..(p + 1) * n];
                for (o, y) in out[i * n..(i + 1) * n].iter_mut().zip(row) {
                    *o += x * y;
                }
            }
        }
    }
    out
}
fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    // numpy semantics for 1-D operands; leading dimensions of `a` are batch rows.
    let k = *a.shape.last().ok_or("MatMul of a scalar")?;
    let (bk, n) = match b.shape.as_slice() {
        [k] => (*k, 1),
        [k, n] => (*k, *n),
        _ => {
            return Err(format!(
                "MatMul supports 1-D or 2-D right operands, not {:?}",
                b.shape
            ))
        }
    };
    if k != bk {
        return Err(format!(
            "MatMul shapes {:?} and {:?} do not match",
            a.shape, b.shape
        ));
    }
    let m = a.data.len() / k.max(1);
    let data = product(&a.data, &b.data, m, k, n);
    let mut shape = a.shape[..a.shape.len() - 1].to_vec();
    if b.shape.len() == 2 {
        shape.push(n);
    }
    Tensor::new(shape, data)
}
fn transpose2(t: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = t[r * cols + c];
        }
    }
    out
}
fn gemm(node: &Node, a: &Tensor, b: &Tensor, c: Option<&Tensor>) -> Result<Tensor, String> {
    let (alpha, beta) = (
        node.float("alpha").unwrap_or(1.0),
        node.float("beta").unwrap_or(1.0),
    );
    let two = |t: &Tensor| match t.shape.as_slice() {
        [r, c] => Ok((*r, *c)),
        s => Err(format!("Gemm needs 2-D inputs, not {s:?}")),
    };
    let ((ar, ac), (br, bc)) = (two(a)?, two(b)?);
    let (a_data, m, k) = if node.int("transA").unwrap_or(0) != 0 {
        (transpose2(&a.data, ar, ac), ac, ar)
    } else {
        (a.data.clone(), ar, ac)
    };
    let (b_data, bk, n) = if node.int("transB").unwrap_or(0) != 0 {
        (transpose2(&b.data, br, bc), bc, br)
    } else {
        (b.data.clone(), br, bc)
    };
    if k != bk {
        return Err(format!(
            "Gemm shapes {:?} and {:?} do not match",
            a.shape, b.shape
        ));
    }
    let mut out = product(&a_data, &b_data, m, k, n);
    for v in &mut out {
        *v *= alpha;
    }
    let mut y = Tensor::new(vec![m, n], out)?;
    if let Some(c) = c {
        let scaled = unary(c, |v| v * beta);
        y = binary("Add", &y, &scaled)?;
        if y.shape != [m, n] {
            return Err(format!(
                "Gemm bias {:?} does not broadcast to [{m}, {n}]",
                c.shape
            ));
        }
    }
    Ok(y)
}
fn softmax(x: &Tensor, outer: usize, dim: usize, inner: usize, log: bool) -> Tensor {
    let mut data = x.data.clone();
    for o in 0..outer {
        for i in 0..inner {
            let at = |d: usize| o * dim * inner + d * inner + i;
            let max = (0..dim)
                .map(|d| data[at(d)])
                .fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = (0..dim).map(|d| (data[at(d)] - max).exp()).sum();
            for d in 0..dim {
                let z = data[at(d)] - max;
                data[at(d)] = if log { z - sum.ln() } else { z.exp() / sum };
            }
        }
    }
    Tensor {
        shape: x.shape.clone(),
        data,
    }
}
fn reshape(x: &Tensor, shape: &Tensor, allow_zero: bool) -> Result<Tensor, String> {
    let mut out = Vec::with_capacity(shape.data.len());
    let mut infer = None;
    for (i, v) in shape.data.iter().enumerate() {
        match *v as i64 {
            -1 => infer = Some(i),
            0 if !allow_zero => {
                out.push(*x.shape.get(i).ok_or("Reshape copies a missing dimension")?)
            }
            d => out.push(usize::try_from(d).map_err(|_| "Reshape to a negative size")?),
        }
        if infer == Some(i) {
            out.push(1);
        }
    }
    if let Some(i) = infer {
        let known: usize = out
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, d)| d)
            .product();
        out[i] = x.data.len() / known.max(1);
    }
    Tensor::new(out, x.data.clone())
}
fn squeeze(x: &Tensor, axes: Option<Vec<i64>>, unsqueeze: bool) -> Result<Tensor, String> {
    let mut shape = x.shape.clone();
    if unsqueeze {
        let axes = axes.ok_or("Unsqueeze needs axes")?;
        let rank = shape.len() + axes.len();
        let mut axes = axes
            .iter()
            .map(|a| axis(*a, rank))
            .collect::<Result<Vec<_>, _>>()?;
        axes.sort_unstable();
        for a in axes {
            shape.insert(a, 1);
        }
    } else {
        match axes {
            Some(axes) => {
                let mut axes = axes
                    .iter()
                    .map(|a| axis(*a, shape.len()))
                    .collect::<Result<Vec<_>, _>>()?;
                axes.sort_unstable();
                for a in axes.into_iter().rev() {
                    if shape[a] != 1 {
                        return Err(format!("Squeeze of a dimension of size {}", shape[a]));
                    }
                    shape.remove(a);
                }
            }
            None => shape.retain(|d| *d != 1),
        }
    }
    Tensor::new(shape, x.data.clone())
}
fn concat(inputs: &[&Tensor], axis: usize) -> Result<Tensor, String> {
    let first = inputs.first().ok_or("Concat of nothing")?;
    let rank = first.shape.len();
    let mut shape = first.shape.clone();
    shape[axis] = 0;
    for t in inputs {
        let same = t.shape.len() == rank
            && t.shape
                .iter()
                .zip(&first.shape)
                .enumerate()
                .all(|(d, (x, y))| d == axis || x == y);
        if !same {
            return Err(format!(
                "Concat shapes {:?} and {:?} differ",
                first.shape, t.shape
            ));
        }
        shape[axis] += t.shape[axis];
    }
    let outer = Tensor::count(&shape[..axis]);
    let mut data = Vec::with_capacity(Tensor::count(&shape));
    for o in 0..outer {
        for t in inputs {
            let block = Tensor::count(&t.shape[axis..]);
            data.extend_from_slice(&t.data[o * block..(o + 1) * block]);
        }
    }
    Tensor::new(shape, data)
}
fn transpose(x: &Tensor, perm: Option<Vec<i64>>) -> Result<Tensor, String> {
    let rank = x.shape.len();
    let perm: Vec<usize> = match perm {
        Some(p) => p.iter().map(|a| axis(*a, rank)).collect::<Result<_, _>>()?,
        None => (0..rank).rev().collect(),
    };
    let shape: Vec<usize> = perm.iter().map(|p| x.shape[*p]).collect();
    let strides = broadcast_strides(&x.shape, rank);
    let mut data = Vec::with_capacity(x.data.len());
    let mut index = vec![0; rank];
    for _ in 0..x.data.len() {
        let offset: usize = index.iter().zip(&perm).map(|(i, p)| i * strides[*p]).sum();
        data.push(x.data[offset]);
        for d in (0..rank).rev() {
            index[d] += 1;
            if index[d] < shape[d] {
                break;
            }
            index[d] = 0;
        }
    }
    Tensor::new(shape, data)
}
fn batch_norm([x, scale, bias, mean, var]: [&Tensor; 5], epsilon: f32) -> Result<Tensor, String> {
    let channels = *x
        .shape
        .get(1)
        .ok_or("BatchNormalization needs [N, C, ...]")?;
    let inner = Tensor::count(&x.shape[2..]);
    let mut data = x.data.clone();
    for (i, v) in data.iter_mut().enumerate() {
        let c = (i / inner.max(1)) % channels;
        let (s, b, m, var) = (scale.data[c], bias.data[c], mean.data[c], var.data[c]);
        *v = s * (*v - m) / (var + epsilon).sqrt() + b;
    }
    Tensor::new(x.shape.clone(), data)
}
/// Abramowitz and Stegun 7.1.26 (absolute error below 1.5e-7).
fn erf(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_7 + t * (1.421_413_8 + t * (-1.453_152 + t * 1.061_405_4))));
    let y = 1.0 - poly * (-x * x).exp();
    y.copysign(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn broadcasting_and_shapes() {
        let a = Tensor::new(vec![2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap();
        let b = Tensor::new(vec![3], vec![10., 20., 30.]).unwrap();
        assert_eq!(
            binary("Add", &a, &b).unwrap().data,
            vec![11., 22., 33., 14., 25., 36.]
        );
        let col = Tensor::new(vec![2, 1], vec![1., 2.]).unwrap();
        assert_eq!(
            binary("Mul", &a, &col).unwrap().data,
            vec![1., 2., 3., 8., 10., 12.]
        );
        assert!(binary("Add", &a, &Tensor::new(vec![2], vec![1., 2.]).unwrap()).is_err());
        let t = transpose(&a, None).unwrap();
        assert_eq!(
            (t.shape.clone(), t.data.clone()),
            (vec![3, 2], vec![1., 4., 2., 5., 3., 6.])
        );
        let m = matmul(&a, &Tensor::new(vec![3, 1], vec![1., 1., 1.]).unwrap()).unwrap();
        assert_eq!((m.shape, m.data), (vec![2, 1], vec![6., 15.]));
        let s = softmax(
            &Tensor::new(vec![1, 2], vec![0., 0.]).unwrap(),
            1,
            2,
            1,
            false,
        );
        assert_eq!(s.data, vec![0.5, 0.5]);
        assert!((erf(1.0) - 0.842_700_8).abs() < 1e-6 && erf(-1.0) < 0.0);
    }
    #[test]
    fn protobuf_errors_are_reported() {
        assert!(Model::load(&[0x0a]).is_err());
        assert!(Model::load(&[]).unwrap_err().contains("no ONNX graph"));
    }
}
