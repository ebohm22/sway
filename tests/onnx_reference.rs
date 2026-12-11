//! Sway's ONNX runtime against ONNX Runtime's own results (tests/fixtures/onnx, generated
//! by scripts/onnx_fixtures.py): every operator, every intermediate value.
use sway::onnx::{Model, Tensor};

fn check(model_file: &str, cases_file: &str) -> usize {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/onnx");
    let model = Model::load(&std::fs::read(dir.join(model_file)).unwrap()).unwrap();
    let cases: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join(cases_file)).unwrap()).unwrap();
    let mut compared = 0;
    for case in cases.as_array().unwrap() {
        let numbers = |v: &serde_json::Value| -> Vec<f64> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        };
        let shape: Vec<usize> = numbers(&case["input_shape"])
            .iter()
            .map(|d| *d as usize)
            .collect();
        let input: Vec<f32> = numbers(&case["input"]).iter().map(|v| *v as f32).collect();
        for (name, expected) in case["outputs"].as_object().unwrap() {
            let actual = model
                .run(Tensor::new(shape.clone(), input.clone()).unwrap(), name)
                .unwrap_or_else(|e| panic!("{model_file} {name}: {e}"));
            let want_shape: Vec<usize> = numbers(&expected["shape"])
                .iter()
                .map(|d| *d as usize)
                .collect();
            assert_eq!(actual.shape, want_shape, "{model_file} {name}");
            for (a, e) in actual.data.iter().zip(numbers(&expected["data"])) {
                let tolerance = 2e-5 * e.abs().max(1.0);
                assert!(
                    (f64::from(*a) - e).abs() <= tolerance,
                    "{model_file} {name}: {a} vs {e}"
                );
            }
            compared += 1;
        }
    }
    compared
}

#[test]
fn every_operator_matches_onnx_runtime() {
    // 3 inputs x 37 values: every node output of the graph.
    assert_eq!(check("ops.onnx", "ops.json"), 111);
}

#[test]
fn legacy_opset_semantics_match_onnx_runtime() {
    // Opset 9: Clip and Unsqueeze take attributes; Softmax normalises everything after its
    // axis as one flattened row.
    assert_eq!(check("legacy.onnx", "legacy.json"), 3);
}

#[test]
fn models_evaluate_only_what_the_output_needs() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/grasping/models");
    let model = Model::load(&std::fs::read(dir.join("graspable.onnx")).unwrap()).unwrap();
    assert_eq!(model.inputs()[0].dims, Some(vec![Some(1), Some(5)]));
    assert_eq!(model.outputs(), ["probabilities", "logits"]);
    let mug = Tensor::new(vec![1, 5], vec![80.0, 95.0, 80.0, 300.0, 1.0]).unwrap();
    let p = model.run(mug.clone(), "probabilities").unwrap();
    assert!(p.data[0] > 0.99 && (p.data.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    assert!(model
        .run(mug, "missing")
        .unwrap_err()
        .contains("no output named missing"));
    let wrong = Tensor::new(vec![1, 3], vec![1.0, 2.0, 3.0]).unwrap();
    assert!(model.run(wrong, "probabilities").is_err());
}
