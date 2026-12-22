use jx_ir::reference::interpreter::Value;
use jx_ir::vm::helpers::{as_f64, bit_binop, BitOp};

#[test]
fn unsigned_shift_keeps_full_u32_range() {
    let cases = [
        (Value::Int(-1), 0, 4294967295.0),
        (Value::Int(-1), 32, 4294967295.0),
        (Value::Int(-1), 1, 2147483647.0),
        (Value::Int(-1), 31, 1.0),
        (Value::Int(i32::MIN), 0, 2147483648.0),
        (Value::Float(4294967295.0), 0, 4294967295.0),
        (Value::Float(-4294967297.0), 0, 4294967295.0),
        (Value::Float(-3.9), 0, 4294967293.0),
        (Value::Float(4294967296.0), 0, 0.0),
        (Value::Float(f64::NAN), 0, 0.0),
        (Value::Float(f64::INFINITY), 0, 0.0),
    ];
    for (a,b,expected) in cases {
        let r = bit_binop(BitOp::UShr,a,Value::Int(b)).unwrap();
        assert_eq!(as_f64(&r).unwrap(),expected);
        if expected <= i32::MAX as f64 {
            assert!(matches!(r,Value::Int(_)));
        } else {
            assert!(matches!(r,Value::Float(_)));
        }
    }
}

#[test]
fn signed_bitwise_operations_keep_int_fast_path() {
    assert!(matches!(bit_binop(BitOp::Shr,Value::Int(-1),Value::Int(1)).unwrap(),Value::Int(-1)));
    assert!(matches!(bit_binop(BitOp::Shl,Value::Int(1),Value::Int(31)).unwrap(),Value::Int(i32::MIN)));
    assert!(matches!(bit_binop(BitOp::And,Value::Int(-1),Value::Int(3)).unwrap(),Value::Int(3)));
    assert!(matches!(bit_binop(BitOp::Or,Value::Int(4),Value::Int(1)).unwrap(),Value::Int(5)));
    assert!(matches!(bit_binop(BitOp::Xor,Value::Int(7),Value::Int(3)).unwrap(),Value::Int(4)));
}
