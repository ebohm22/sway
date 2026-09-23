use sway::parser::parse;

#[test]
fn primes() {
    let program = parse(include_str!("../examples/primes.sway")).unwrap();
    insta::assert_debug_snapshot!(program);
}

#[test]
fn arith() {
    let program = parse(include_str!("../examples/arith.sway")).unwrap();
    insta::assert_debug_snapshot!(program);
}
