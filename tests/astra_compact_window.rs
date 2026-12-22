//! Test-only compact spill for a suspended VM register window.
//! No native code may keep a register pointer across this boundary.
use jx_ir::runtime::value::{CanonicalRoot, Heap, ObjectRef, Value};
use jx_ir::vm::interpreter::Interpreter;

const PREFIX: u64 = 0x7ff9_0000_0000_0000;
const MASK: u64 = 0xffff_0000_0000_0000;
const SIDE: u64 = 1 << 40;
const INT: u64 = 2 << 40;
const PAYLOAD: u64 = SIDE - 1;

fn leaf(v: &mut Value) -> &mut Value {
    let mut v = v;
    while let Value::BuiltinMethod { receiver, .. } = v {
        v = receiver;
    }
    v
}

#[derive(Default)]
struct Window {
    words: Vec<u64>,
    // One bit for the second numeric variant. Both keep their original bits.
    numbers: Vec<u64>,
    side: Vec<Value>,
    roots: Vec<(usize, CanonicalRoot)>,
}

impl Window {
    fn capture(vm: &mut Interpreter) -> Result<Self, &'static str> {
        let frame = vm.frames.last_mut().ok_or("no parked activation")?;
        let mut window = Self::default();
        // Validate and pin the entire root map before moving any value.
        // An invalid object must leave the frame unchanged.
        for (slot, value) in frame.regs.iter_mut().enumerate() {
            if let Value::Object(o) = leaf(value) {
                let Some(token) = vm.heap.pin_root(*o) else {
                    window.release(&mut vm.heap);
                    return Err("invalid object");
                };
                window.roots.push((slot, token));
            }
        }
        let len = frame.regs.len();
        window.words.reserve(len);
        window.numbers.resize(len.div_ceil(64), 0);
        for (i, mut v) in std::mem::take(&mut frame.regs).into_iter().enumerate() {
            let word = match v {
                Value::Undefined => PREFIX,
                Value::Null => PREFIX | 1,
                Value::Bool(b) => PREFIX | (2 + u64::from(b)),
                Value::TdzSentinel => PREFIX | 4,
                Value::Int(x) => PREFIX | INT | x as u32 as u64,
                Value::Float(x) | Value::Number(x) if x.to_bits() & MASK != PREFIX => {
                    if matches!(v, Value::Number(_)) {
                        window.numbers[i / 64] |= 1 << (i % 64);
                    }
                    x.to_bits()
                }
                _ => {
                    // Reserved NaNs, owned strings, opaque closures, symbols and
                    // receivers use side cells. No stale object ID survives GC.
                    if matches!(leaf(&mut v), Value::Object(_)) {
                        *leaf(&mut v) = Value::Undefined;
                    }
                    let index = window.side.len() as u64;
                    assert!(index <= PAYLOAD);
                    window.side.push(v);
                    PREFIX | SIDE | index
                }
            };
            window.words.push(word);
        }
        Ok(window)
    }

    fn release(&mut self, heap: &mut Heap) {
        for (_, token) in self.roots.drain(..) {
            assert!(heap.release_root(token));
        }
    }

    fn restore(&mut self, vm: &mut Interpreter) -> Result<(), &'static str> {
        let frame = vm.frames.last_mut().ok_or("no parked activation")?;
        if !frame.regs.is_empty() {
            return Err("occupied register window");
        }
        let live = self
            .roots
            .iter()
            .map(|(_, t)| vm.heap.resolve_root(*t).ok_or("foreign or stale root"))
            .collect::<Result<Vec<_>, _>>()?;
        let mut regs = Vec::with_capacity(self.words.len());
        for (i, &word) in self.words.iter().enumerate() {
            let tag = word & !MASK;
            let value = if word & MASK != PREFIX {
                let x = f64::from_bits(word);
                if self.numbers[i / 64] & (1 << (i % 64)) != 0 {
                    Value::Number(x)
                } else {
                    Value::Float(x)
                }
            } else {
                match tag {
                    0 => Value::Undefined,
                    1 => Value::Null,
                    2 => Value::Bool(false),
                    3 => Value::Bool(true),
                    4 => Value::TdzSentinel,
                    _ if tag & !PAYLOAD == INT => Value::Int(word as i32),
                    _ if tag & !PAYLOAD == SIDE => std::mem::replace(
                        &mut self.side[(tag & PAYLOAD) as usize],
                        Value::Undefined,
                    ),
                    _ => unreachable!("private word encoding"),
                }
            };
            regs.push(value);
        }
        for ((slot, _), o) in self.roots.iter().zip(live) {
            *leaf(&mut regs[*slot]) = Value::Object(o);
        }
        frame.regs = regs;
        self.release(&mut vm.heap);
        self.words.clear();
        Ok(())
    }
}

fn activation() -> Interpreter {
    let mut vm = Interpreter::new();
    let m = jx_ir::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(
        &jx_ir::frontend::parse_script_only("var t=1;").unwrap(),
    )
    .unwrap()
    .module;
    jx_ir::vm::verify::verify_module(&m).unwrap();
    vm.prepare_call(
        &m,
        Value::Closure {
            func: m.entry as usize,
            env: 0,
        },
        Value::Undefined,
        None,
        vec![],
    )
    .unwrap();
    vm
}

#[test]
fn exact_materialization() {
    let mut vm = activation();
    let mut values = vec![
        Value::Null,
        Value::Undefined,
        Value::TdzSentinel,
        Value::Bool(false),
        Value::Bool(true),
        Value::Int(i32::MIN),
        Value::Int(i32::MAX),
        Value::String("λ".into()),
        Value::Utf16String(vec![0xd800].into()),
        Value::Symbol(u64::MAX),
        Value::Closure { func: 7, env: 5 },
    ];
    let ordinary = values.clone();
    let mut bits = vec![
        0,
        1 << 63,
        PREFIX,
        PREFIX | INT | 1,
        PREFIX | SIDE,
        u64::MAX,
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
    ];
    let mut x = 7u64;
    for _ in 0..65536 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        bits.push(x);
    }
    for &x in &bits {
        values.extend([
            Value::Number(f64::from_bits(x)),
            Value::Float(f64::from_bits(x)),
        ]);
    }
    vm.frames[0].regs = values;
    let mut window = Window::capture(&mut vm).unwrap();
    window.restore(&mut vm).unwrap();
    let regs = &vm.frames[0].regs;
    assert_eq!(&regs[..ordinary.len()], ordinary.as_slice());
    for (pair, x) in regs[ordinary.len()..].chunks_exact(2).zip(bits) {
        let [Value::Number(a), Value::Float(b)] = pair else {
            panic!("kind changed")
        };
        assert_eq!((a.to_bits(), b.to_bits()), (x, x));
    }
}

#[test]
fn aliases_survive_compaction_and_foreign_restore_is_rejected() {
    let mut vm = activation();
    for _ in 0..3000 {
        vm.vm_new_object().unwrap();
    }
    let v = vm.vm_new_object().unwrap();
    vm.frames[0].regs = vec![
        v.clone(),
        Value::BuiltinMethod {
            receiver: Box::new(v.clone()),
            method: "m".into(),
        },
    ];
    let mut window = Window::capture(&mut vm).unwrap();
    let token = window.roots[0].1;
    let mut foreign = activation();
    foreign.frames[0].regs.clear();
    assert_eq!(window.restore(&mut foreign), Err("foreign or stale root"));
    assert!(vm.collect_garbage(&[]).compacted);
    let moved = Value::Object(vm.heap.resolve_root(token).unwrap());
    assert_ne!(moved, v);
    window.restore(&mut vm).unwrap();
    assert_eq!(vm.frames[0].regs[0], moved);
    assert_eq!(*leaf(&mut vm.frames[0].regs[1]), moved);
    assert!(vm.heap.resolve_root(token).is_none());
    vm.frames[0].regs.push(Value::Object(ObjectRef(usize::MAX)));
    let before = vm.frames[0].regs.clone();
    assert!(Window::capture(&mut vm).is_err());
    assert_eq!(vm.frames[0].regs, before);
}
