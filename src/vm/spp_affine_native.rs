//! P9-P12: fail-closed source-to-affine native leaf for pure Int32Array stores.
//!
//! Supports one or two canonical counted loops (distinct IV names), dynamic
//! integer trip counts, affine index arithmetic including runtime row strides,
//! and 1-8 constant i32 stores. No arbitrary JS callbacks, allocation,
//! getters, prototype operations, traps or deoptimization are permitted.
//! Every entry must be tied to the real immutable bytecode source identity,
//! and independently checked by P3/M0 with a fresh VM-owned backing lease.

use crate::frontend::ast::{
    BinOp, Expr, ForInit, FunctionDecl, Literal, Program, Stmt, UnOp, UpdateOp, VarKind,
};
use crate::opt::spp_affine_math::{AffineByteAccess, AffineRegion};
use crate::reference::interpreter::Value;
use crate::runtime::buffer::ElemType;
use crate::vm::helpers;
use crate::vm::interpreter::Interpreter;
use crate::vm::native_root_bridge::NativeVmRootSet;
use std::sync::{Arc, Condvar, Mutex};

const MAX_SAFE_INTEGER: i128 = 9_007_199_254_740_991;
const MAX_TOTAL_ITERATIONS: usize = 20_000_000;
const MAX_STORES: usize = 8;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SourceKernel {
    pub function: String,
    pub params: Vec<String>,
    ivs: Vec<String>,
    bounds: Vec<String>,
    stores: Vec<IndexStore>,
}
#[derive(Clone, Debug, PartialEq)]
struct IndexStore {
    index: Expr,
    rhs: StoreRhs,
}
#[derive(Clone, Debug, PartialEq)]
enum StoreRhs {
    Constant(i32),
    /// Direct, same-owner Int32Array read, without getter or conversion.
    Read(Expr),
}
#[derive(Clone, Debug)]
struct Form {
    coeff: Vec<i128>,
    offset: i128,
}
impl Form {
    fn constant(n: i128, dimensions: usize) -> Self {
        Self {
            coeff: vec![0; dimensions],
            offset: n,
        }
    }
    fn fixed(&self) -> bool {
        self.coeff.iter().all(|v| *v == 0)
    }
    fn scalar(mut self, factor: i128) -> Option<Self> {
        self.offset = self.offset.checked_mul(factor)?;
        for c in &mut self.coeff {
            *c = c.checked_mul(factor)?;
        }
        Some(self)
    }
    fn plus(mut self, other: Self, sign: i128) -> Option<Self> {
        self.offset = self.offset.checked_add(other.offset.checked_mul(sign)?)?;
        for (c, b) in self.coeff.iter_mut().zip(other.coeff) {
            *c = c.checked_add(b.checked_mul(sign)?)?;
        }
        Some(self)
    }
    fn limits(&self, trips: &[usize]) -> Option<(i128, i128)> {
        let (mut lo, mut hi) = (self.offset, self.offset);
        for (&c, &n) in self.coeff.iter().zip(trips) {
            let bound = c.checked_mul(i128::try_from(n.checked_sub(1)?).ok()?)?;
            lo = lo.checked_add(bound.min(0))?;
            hi = hi.checked_add(bound.max(0))?;
        }
        Some((lo, hi))
    }
    fn js_exact(self, trips: &[usize]) -> Option<Self> {
        let (lo, hi) = self.limits(trips)?;
        if lo < -MAX_SAFE_INTEGER || hi > MAX_SAFE_INTEGER {
            None
        } else {
            Some(self)
        }
    }
}
fn matches_var(e: &Expr, name: &str) -> bool {
    matches!(e,Expr::Var(x) if x==name)
}
fn counted_loop<'a>(
    stmt: &'a Stmt,
    params: &[String],
    occupied: &[String],
) -> Option<(String, String, &'a Vec<Stmt>)> {
    let Stmt::For {
        init,
        cond: Some(cond),
        update: Some(update),
        body,
    } = stmt
    else {
        return None;
    };
    let ForInit::Var {
        kind: VarKind::Let,
        decls,
    } = init
    else {
        return None;
    };
    let decl = decls.get(0)?;
    if decls.len() != 1
        || decl.pattern.is_some()
        || occupied.contains(&decl.name)
        || params.contains(&decl.name)
        || !matches!(decl.init.as_ref(), Some(Expr::Lit(Literal::Int(0))))
    {
        return None;
    }
    let iv = decl.name.clone();
    if !matches!(cond,Expr::Binary{op:BinOp::Lt,left,right}
        if matches_var(left,&iv) &&
            matches!(right.as_ref(),Expr::Var(n)
                if params.iter().skip(1).any(|p|p==n)))
    {
        return None;
    }
    if !matches!(update,Expr::Update{op:UpdateOp::Inc,arg,..}
        if matches_var(arg,&iv))
    {
        return None;
    }
    let Stmt::Block(body) = body.as_ref() else {
        return None;
    };
    let Expr::Binary { right, .. } = cond else {
        return None;
    };
    let Expr::Var(bound) = right.as_ref() else {
        return None;
    };
    Some((iv, bound.clone(), body))
}
fn extract_source_kernel(f: &FunctionDecl) -> Option<SourceKernel> {
    if !(2..=5).contains(&f.params.len())
        || f.body.len() != 1
        || f.params.iter().any(|p| p.starts_with("..."))
        || f.params
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len()
            != f.params.len()
    {
        return None;
    }
    let mut ivs = Vec::new();
    let mut bounds = Vec::new();
    let mut statements = &f.body;
    // Recognize loop-nest structure, not parameter positions: additional
    // integer parameters can legally supply a dynamic stride or offset.
    while statements.len() == 1 && ivs.len() < 2 {
        let Some((iv, bound, body)) = counted_loop(&statements[0], &f.params, &ivs) else {
            break;
        };
        ivs.push(iv);
        bounds.push(bound);
        statements = body;
    }
    if ivs.is_empty() || statements.is_empty() || statements.len() > MAX_STORES {
        return None;
    }
    let mut stores = Vec::new();
    for stmt in statements {
        let Stmt::Expr(Expr::Assign {
            target,
            op: None,
            value,
        }) = stmt
        else {
            return None;
        };
        let Expr::Member {
            obj,
            prop,
            computed: true,
        } = target.as_ref()
        else {
            return None;
        };
        if !matches_var(obj, &f.params[0]) {
            return None;
        }
        let rhs = match value.as_ref() {
            Expr::Lit(Literal::Int(n)) => StoreRhs::Constant(i32::try_from(*n).ok()?),
            Expr::Member {
                obj,
                prop,
                computed: true,
            } if matches_var(obj, &f.params[0]) => StoreRhs::Read(prop.as_ref().clone()),
            _ => return None,
        };
        stores.push(IndexStore {
            index: prop.as_ref().clone(),
            rhs,
        });
    }
    // The current M0 checker requires at least one cross-access witness.
    // A single constant write carries only self-dependence proof, so refuse.
    if stores.len() == 1 && !matches!(stores[0].rhs, StoreRhs::Read(_)) {
        return None;
    }
    Some(SourceKernel {
        function: f.name.clone(),
        params: f.params.clone(),
        ivs,
        bounds,
        stores,
    })
}
/// Structural source admission is name-agnostic. Multiple qualifying
/// function bodies refuse because the VM binding must have a unique fid.
pub(crate) fn recognize(program: &Program) -> Option<SourceKernel> {
    if program.dynamic
        || program.module_goal
        || program.module.is_some()
        || program.dynamic_import
        || program.import_meta
    {
        return None;
    }
    let mut matches = program.body.iter().filter_map(|stmt| {
        let Stmt::Function(f) = stmt else {
            return None;
        };
        extract_source_kernel(f)
    });
    let result = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    if program
        .body
        .iter()
        .filter(|s| matches!(s,Stmt::Function(f) if f.name==result.function))
        .count()
        != 1
    {
        return None;
    }
    Some(result)
}

/// Every AST operation must be proven exact in JS Number semantics at
/// runtime. A parameter is accepted as a scalar only when its live Value
/// is already an exact integer; multiplication of two varying IVs refuses.
fn linearize(
    expr: &Expr,
    ivs: &[String],
    params: &[(String, i128)],
    trips: &[usize],
) -> Option<Form> {
    let d = ivs.len();
    let form = match expr {
        Expr::Lit(Literal::Int(n)) => Form::constant(i128::from(*n), d),
        Expr::Var(v) => {
            if let Some(k) = ivs.iter().position(|n| n == v) {
                let mut f = Form::constant(0, d);
                f.coeff[k] = 1;
                f
            } else {
                let (_, v) = params.iter().find(|(n, _)| n == v)?;
                Form::constant(*v, d)
            }
        }
        Expr::Unary { op: UnOp::Neg, arg } => linearize(arg, ivs, params, trips)?.scalar(-1)?,
        Expr::Unary {
            op: UnOp::Plus,
            arg,
        } => linearize(arg, ivs, params, trips)?,
        Expr::Binary {
            op: BinOp::Add,
            left,
            right,
        } => linearize(left, ivs, params, trips)?.plus(linearize(right, ivs, params, trips)?, 1)?,
        Expr::Binary {
            op: BinOp::Sub,
            left,
            right,
        } => {
            linearize(left, ivs, params, trips)?.plus(linearize(right, ivs, params, trips)?, -1)?
        }
        Expr::Binary {
            op: BinOp::Mul,
            left,
            right,
        } => {
            let l = linearize(left, ivs, params, trips)?;
            let r = linearize(right, ivs, params, trips)?;
            if l.fixed() {
                r.scalar(l.offset)?
            } else if r.fixed() {
                l.scalar(r.offset)?
            } else {
                return None;
            }
        }
        _ => return None,
    };
    form.js_exact(trips)
}
#[derive(Clone, Debug)]
pub(crate) struct Materialized {
    pub region: AffineRegion,
    pub values: Vec<i32>,
    /// Index of an optional read access, paired with one output write.
    reads: Vec<Option<usize>>,
    writes: Vec<usize>,
    pub total: usize,
}
fn materialize(
    spec: &SourceKernel,
    argv: &[Value],
    backing: usize,
    bytes: usize,
) -> Option<Materialized> {
    if argv.len() != spec.params.len() || bytes % 4 != 0 {
        return None;
    }
    let mut trips = Vec::new();
    let mut params = Vec::new();
    let mut total = 1usize;
    for (name, value) in spec.params.iter().skip(1).zip(argv.iter().skip(1)) {
        let Value::Int(raw) = value else {
            return None;
        };
        let scalar = i128::from(*raw);
        if scalar.abs() > MAX_SAFE_INTEGER {
            return None;
        }
        params.push((name.clone(), scalar));
    }
    for bound in &spec.bounds {
        let count = i128::try_from(params.iter().find(|(name, _)| name == bound)?.1).ok()?;
        let count = usize::try_from(count).ok()?;
        if count == 0 || count > MAX_TOTAL_ITERATIONS {
            return None;
        }
        total = total.checked_mul(count)?;
        if total > MAX_TOTAL_ITERATIONS {
            return None;
        }
        trips.push(count);
    }
    if trips.len() != spec.ivs.len() || !(1..=2).contains(&trips.len()) {
        return None;
    }
    let mut accesses = Vec::with_capacity(spec.stores.len() * 2);
    let mut values = Vec::with_capacity(spec.stores.len());
    let mut reads = Vec::with_capacity(spec.stores.len());
    let mut writes = Vec::with_capacity(spec.stores.len());
    let access_for = |expr: &Expr, write: bool| -> Option<AffineByteAccess> {
        let form = linearize(expr, &spec.ivs, &params, &trips)?;
        let (lo, hi) = form.limits(&trips)?;
        if lo < 0 || hi >= i128::try_from(bytes / 4).ok()? {
            return None;
        }
        Some(AffineByteAccess {
            backing: backing as u64,
            offset: form.offset.checked_mul(4)?,
            coefficients: form
                .coeff
                .iter()
                .map(|c| c.checked_mul(4))
                .collect::<Option<Vec<_>>>()?,
            width: 4,
            write,
            backing_bytes: bytes as u64,
        })
    };
    for store in &spec.stores {
        let read = match &store.rhs {
            StoreRhs::Read(index) => {
                let access = access_for(index, false)?;
                let read_idx = accesses.len();
                accesses.push(access);
                values.push(0);
                Some(read_idx)
            }
            StoreRhs::Constant(value) => {
                values.push(*value);
                None
            }
        };
        reads.push(read);
        let write_idx = accesses.len();
        accesses.push(access_for(&store.index, true)?);
        writes.push(write_idx);
    }
    let mut region = AffineRegion {
        trip_counts: trips.iter().map(|&n| n as u64).collect(),
        accesses,
    };
    // P10: proof-preserving row-major flattening. The independent M0 checker
    // deliberately limits general two-dimensional enumeration to at most
    // 2048 executing iterations per access. Do not raise or bypass its
    // budget. For the EXACT special case in which each address function is
    //
    //   offset + (inner * coeff)*outer_iv + coeff*inner_iv,
    //
    // k = outer_iv*inner + inner_iv is a bijection between the rectangular
    // iteration domain and [0,total).  Every access, including reads, then
    // has exactly the same address AND source order in the canonical 1-D
    // loop: offset + coeff*k. Use this *equivalent* model as the proof
    // subject AND execution model. Ineligible layouts stay 2-D and must
    // satisfy the original strict M0 budget or run on the JS VM.
    if region.trip_counts.len() == 2 {
        let inner = i128::from(region.trip_counts[1]);
        let is_row_major = region.accesses.iter().all(|a| {
            a.coefficients.len() == 2
                && a.coefficients[1].checked_mul(inner) == Some(a.coefficients[0])
        });
        if is_row_major {
            for a in &mut region.accesses {
                a.coefficients = vec![a.coefficients[1]];
            }
            region.trip_counts = vec![total as u64];
        }
    }
    Some(Materialized {
        region,
        values,
        reads,
        writes,
        total,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Strategy {
    Scalar,
    Avx2,
    Parallel2,
}
pub(crate) fn choose_strategy(region: &AffineRegion, total: usize) -> Strategy {
    // P5 measurements found two threads helpful only for very large allocations.
    // Four workers were slower than two. Cached AVX2 code wins on the
    // independently certified unit-stride pair layout at medium scale.
    if total >= 1_000_000
        && region.accesses.len() >= 1
        && std::thread::available_parallelism().is_ok_and(|n| n.get() >= 2)
    {
        Strategy::Parallel2
    } else if total >= 1_024
        && region.trip_counts.len() == 1
        && region.accesses.len() == 2
        && region.accesses.iter().enumerate().all(|(idx, a)| {
            a.write
                && a.width == 4
                && a.coefficients.as_slice() == [8]
                && a.offset == i128::try_from(idx * 4).unwrap_or(-1)
        })
        && {
            #[cfg(target_arch = "x86_64")]
            {
                std::arch::is_x86_feature_detected!("avx2")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        }
    {
        Strategy::Avx2
    } else {
        Strategy::Scalar
    }
}

/// Entire iteration domain and every access are independently certified
/// in-bounds and cross-iteration independent BEFORE this leaf is called.
/// No branch can call into the VM/GC or throw a JS exception once it starts.
unsafe fn run_range(address: usize, starts: usize, ends: usize, model: &Materialized) {
    let region = &model.region;
    let dimensions = region.trip_counts.len();
    for linear in starts..ends {
        let mut rem = linear;
        let mut coord = [0i128; 2];
        for axis in (0..dimensions).rev() {
            let trip = region.trip_counts[axis] as usize;
            coord[axis] = (rem % trip) as i128;
            rem /= trip;
        }
        let addr_for = |access: &AffineByteAccess| -> usize {
            let mut offset = access.offset;
            for (coeff, k) in access.coefficients.iter().zip(coord.iter()) {
                offset += coeff * k;
            }
            address + offset as usize
        };
        for (i, (write, &constant)) in model.writes.iter().zip(&model.values).enumerate() {
            let data = match model.reads[i] {
                Some(read) => i32::from_le(std::ptr::read_unaligned(
                    addr_for(&region.accesses[read]) as *const i32,
                )),
                None => constant,
            };
            // The independently verified byte proof certifies *all* reads
            // and writes: aligned bounds and no cross-iteration overlap.
            // Preserve JS source order inside an iteration.
            std::ptr::write_unaligned(addr_for(&region.accesses[*write]) as *mut i32, data.to_le());
        }
    }
}
fn execute_guarded(bytes: &mut [u8], model: &Materialized) -> Strategy {
    let strategy = choose_strategy(&model.region, model.total);
    let address = bytes.as_mut_ptr() as usize;
    if strategy != Strategy::Parallel2 {
        // A failed AVX2 compilation never performs writes; its bounded
        // fallback is the scalar kernel, not speculative multicore launch.
        unsafe { run_range(address, 0, model.total, model) };
        return Strategy::Scalar;
    }
    // All workers wait behind a gate before the first guest store. A thread
    // creation failure releases them with cancellation and executes scalar,
    // preserving no-replay semantics and strong VM backing ownership.
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let mid = model.total / 2;
    let outcome = std::thread::scope(|scope| {
        let mut workers = Vec::new();
        let mut failed = false;
        for (first, last) in [(0, mid), (mid, model.total)] {
            let lock = Arc::clone(&gate);
            let model = model;
            match std::thread::Builder::new()
                .name("jx-p11-native".into())
                .spawn_scoped(scope, move || {
                    let (mu, cv) = &*lock;
                    let mut state = mu.lock().unwrap();
                    while !state.0 && !state.1 {
                        state = cv.wait(state).unwrap();
                    }
                    let canceled = state.1;
                    drop(state);
                    if !canceled {
                        unsafe {
                            run_range(address, first, last, model);
                        }
                    }
                }) {
                Ok(handle) => workers.push(handle),
                Err(_) => {
                    failed = true;
                    break;
                }
            }
        }
        {
            let (mu, cv) = &*gate;
            let mut state = mu.lock().unwrap();
            if failed {
                state.1 = true;
            } else {
                state.0 = true;
            }
            cv.notify_all();
        }
        for worker in workers {
            worker.join().expect("no-panics in proved native leaf");
        }
        !failed
    });
    if !outcome {
        unsafe { run_range(address, 0, model.total, model) };
        Strategy::Scalar
    } else {
        Strategy::Parallel2
    }
}

impl Interpreter {
    pub(crate) fn try_verified_general_affine_native(
        &mut self,
        src: &str,
        argv: &[Value],
        checker: &std::path::Path,
        allow_caller_frame: bool,
    ) -> Result<Option<Value>, String> {
        if !allow_caller_frame && !self.frames.is_empty() {
            return Ok(None);
        }
        let Ok(program) = crate::frontend::parse(src) else {
            return Ok(None);
        };
        let Some(spec) = recognize(&program) else {
            return Ok(None);
        };
        let Ok(lowered) =
            crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&program)
        else {
            return Ok(None);
        };
        if crate::vm::verify::verify_module(&lowered.module).is_err() {
            return Ok(None);
        }
        if !lowered.module.functions.iter().any(|f| {
            f.param_count == spec.params.len() as u32
                && helpers::decode_fn_meta(&f.name).is_some_and(|(name, count, _, _)| {
                    name == spec.function && count == spec.params.len() as u32
                })
        }) {
            return Ok(None);
        }
        let Some(Value::Object(view)) = argv.first() else {
            return Ok(None);
        };
        if helpers::shape_name_of(&self.heap, *view).as_deref() != Some("Int32Array") {
            return Ok(None);
        }
        let Some((buffer, off, Some(view_len))) = self.ta_view(*view) else {
            return Ok(None);
        };
        let bytes = self.buffers.byte_len(buffer.0);
        if off != 0
            || self.ta_valid_view_length(*view).ok() != Some(view_len)
            || bytes != view_len.saturating_mul(4)
        {
            return Ok(None);
        }
        let Some(model) = materialize(&spec, argv, buffer.0, bytes) else {
            return Ok(None);
        };
        let Ok(packet) = crate::opt::spp_proof_packet::propose(&model.region) else {
            return Ok(None);
        };
        if crate::opt::spp_proof_packet::independent_m0_check_cached(
            &model.region,
            &packet,
            checker,
        )
        .is_err()
        {
            return Ok(None);
        }
        let roots = match if allow_caller_frame {
            let hidden = self.gc_hidden_roots();
            let mut live = helpers::gather_vm_roots(self, &hidden);
            live.push(*view);
            live.push(buffer);
            NativeVmRootSet::pin_object_roots(&mut self.heap, &live)
        } else {
            NativeVmRootSet::pin_object_roots(&mut self.heap, &[*view, buffer])
        } {
            Ok(roots) => roots,
            Err(_) => return Ok(None),
        };
        let result = (|| {
            if roots.validate(&mut self.heap).is_err() {
                return Ok(None);
            }
            let strategy = if choose_strategy(&model.region, model.total) == Strategy::Avx2 {
                // A failed P4 native build/exact-pattern guard performs no
                // guest writes; scalar fallback is legal only at that point.
                match crate::backend::llvm::spp_fill_pairs::execute_proved_fill_pairs(
                    &mut self.buffers,
                    buffer.0,
                    model.total,
                    model.values[0],
                    model.values[1],
                    &packet,
                ) {
                    Ok(stats) if stats.entered_llvm => Strategy::Avx2,
                    Ok(_) => {
                        return Err("P11 AVX2 reported success without native execution".into())
                    }
                    Err(_) => {
                        let mut lease = match crate::opt::spp_runtime_gate::bind_single_backing(
                            &mut self.buffers,
                            buffer.0,
                            ElemType::I32,
                            &model.region,
                            &packet.byte_certificate,
                        ) {
                            Ok(v) => v,
                            Err(_) => return Ok(None),
                        };
                        execute_guarded(lease.llvm_bytes_mut(), &model)
                    }
                }
            } else {
                let mut lease = match crate::opt::spp_runtime_gate::bind_single_backing(
                    &mut self.buffers,
                    buffer.0,
                    ElemType::I32,
                    &model.region,
                    &packet.byte_certificate,
                ) {
                    Ok(v) => v,
                    Err(_) => return Ok(None),
                };
                execute_guarded(lease.llvm_bytes_mut(), &model)
            };
            // Guest effects have occurred; never rerun the JS function.
            self.forbid_native_replay_after_entry();
            if std::env::var_os("JX_SPP_STRATEGY_TRACE").is_some() {
                eprintln!(
                    "JX-SPP-P11 strategy={:?} iterations={}",
                    strategy, model.total
                );
            }
            roots.validate(&mut self.heap)?;
            Ok(Some(Value::Undefined))
        })();
        let released = roots.release(&mut self.heap);
        released?;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn p9_source_recognizes_arbitrary_affine_stride_and_name() {
        let s="function stripe(buffer,limit){for(let k=0;k<limit;k++){buffer[3*k+1]=7;buffer[3*k+2]=9;}}";
        let p = crate::frontend::parse(s).unwrap();
        let spec = recognize(&p).unwrap();
        assert_eq!(spec.function, "stripe");
        let m = materialize(&spec, &[Value::Undefined, Value::Int(10)], 3, 256).unwrap();
        assert_eq!(m.region.accesses[0].coefficients, vec![12]);
        assert_eq!(m.region.accesses[0].offset, 4);
        let cert = crate::opt::spp_proof_packet::propose(&m.region).unwrap();
        crate::opt::spp_proof_packet::replay(&m.region, &cert).unwrap();
    }
    #[test]
    fn p9_negative_stride_with_safe_index_bounds() {
        let s =
            "function rev(a,n){for(let index=0;index<n;index++){a[49-3*index]=7;a[48-3*index]=8;}}";
        let spec = recognize(&crate::frontend::parse(s).unwrap()).unwrap();
        let m = materialize(&spec, &[Value::Undefined, Value::Int(16)], 2, 256).unwrap();
        assert_eq!(m.region.accesses[0].coefficients, vec![-12]);
        assert_eq!(m.region.accesses[0].offset, 196);
        crate::opt::spp_proof_packet::propose(&m.region).unwrap();
    }

    #[test]
    fn p9_dynamic_stride_and_offset_are_runtime_checked() {
        let source = "function stepper(a,n,s,o){for(let k=0;k<n;k++){a[s*k+o]=7;a[s*k+o+1]=9;}}";
        let spec = recognize(&crate::frontend::parse(source).unwrap()).unwrap();
        let params = [
            Value::Undefined,
            Value::Int(10),
            Value::Int(3),
            Value::Int(1),
        ];
        let model = materialize(&spec, &params, 5, 128).unwrap();
        assert_eq!(model.region.trip_counts, vec![10]);
        assert_eq!(model.region.accesses[0].coefficients, vec![12]);
        assert_eq!(model.region.accesses[0].offset, 4);
        let packet = crate::opt::spp_proof_packet::propose(&model.region).unwrap();
        crate::opt::spp_proof_packet::replay(&model.region, &packet).unwrap();
        assert!(
            materialize(
                &spec,
                &[
                    Value::Undefined,
                    Value::Int(10),
                    Value::Int(0),
                    Value::Int(1),
                ],
                5,
                128
            )
            .is_some(),
            "nonindependence is refused at P2, not AST"
        );
    }
    #[test]
    fn p10_nested_matrix_affine_coordinates() {
        let s="function tile(a,rows,cols){for(let y=0;y<rows;y++){for(let x=0;x<cols;x++){a[2*(y*cols+x)]=12;a[2*(y*cols+x)+1]=13;}}}";
        let p = crate::frontend::parse(s).unwrap();
        let spec = recognize(&p).unwrap();
        let m = materialize(
            &spec,
            &[Value::Undefined, Value::Int(4), Value::Int(8)],
            4,
            256,
        )
        .unwrap();
        // Row-major two-dimensional coordinates are provably equivalent
        // to one monotonically increasing flat coordinate.
        assert_eq!(m.region.trip_counts, vec![32]);
        assert_eq!(m.region.accesses[0].coefficients, vec![8]);
        let packet = crate::opt::spp_proof_packet::propose(&m.region).unwrap();
        crate::opt::spp_proof_packet::replay(&m.region, &packet).unwrap();
    }
    #[test]
    fn p10_large_matrix_row_major_normalization_retains_independent_m0() {
        let source = concat!(
            "function tile(a,rows,cols){for(let y=0;y<rows;y++){",
            "for(let x=0;x<cols;x++){a[2*(y*cols+x)]=12;",
            "a[2*(y*cols+x)+1]=13;}}}"
        );
        let spec = recognize(&crate::frontend::parse(source).unwrap()).unwrap();
        let model = materialize(
            &spec,
            &[Value::Undefined, Value::Int(128), Value::Int(256)],
            42,
            128 * 256 * 8,
        )
        .unwrap();
        assert_eq!(model.region.trip_counts, vec![32768]);
        assert_eq!(model.region.accesses.len(), 2);
        assert_eq!(model.region.accesses[0].coefficients, vec![8]);
        assert_eq!(model.region.accesses[1].coefficients, vec![8]);
        let packet = crate::opt::spp_proof_packet::propose(&model.region).unwrap();
        crate::opt::spp_proof_packet::replay(&model.region, &packet).unwrap();
        if let Ok(checker) = std::env::var("JX_M0_CHECKER_BIN") {
            crate::opt::spp_proof_packet::independent_m0_check_cached(
                &model.region,
                &packet,
                std::path::Path::new(&checker),
            )
            .unwrap();
        }
        // Explicit boundary check: last 2-D iteration (127,255) maps to
        // k=32767, preserving both exact physical byte addresses.
        for (i, access) in model.region.accesses.iter().enumerate() {
            let addr = access.offset + access.coefficients[0] * 32767;
            assert_eq!(addr, ((32767 * 2 + i) * 4) as i128);
        }
    }
    #[test]
    fn p10_non_rowmajor_matrix_not_falsely_flattened() {
        let source = concat!(
            "function transpose(a,rows,cols){for(let y=0;y<rows;y++){",
            "for(let x=0;x<cols;x++){a[2*(x*rows+y)]=12;",
            "a[2*(x*rows+y)+1]=13;}}}"
        );
        let spec = recognize(&crate::frontend::parse(source).unwrap()).unwrap();
        let model = materialize(
            &spec,
            &[Value::Undefined, Value::Int(4), Value::Int(8)],
            55,
            256,
        )
        .unwrap();
        assert_eq!(
            model.region.trip_counts,
            vec![4, 8],
            "non row-major layout must retain original 2-D proof"
        );
    }
    fn run_real_js(source: &str) -> Option<Interpreter> {
        let Ok(checker) = std::env::var("JX_M0_CHECKER_BIN") else {
            return None;
        };
        let p = crate::frontend::parse(source).unwrap();
        let lowered =
            crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&p).unwrap();
        crate::vm::verify::verify_module(&lowered.module).unwrap();
        let mut vm = Interpreter::new();
        assert!(
            vm.register_verified_fill_pairs_source(source, &p, &lowered.module, &checker),
            "generic source registration must bind the real verified module"
        );
        assert!(vm.verified_spp_source.as_ref().unwrap().general);
        vm.run(&lowered.module).unwrap();
        assert!(
            vm.run(&lowered.module)
                .unwrap_err()
                .contains("replay is forbidden"),
            "real JS Call must enter native and forbid whole-script replay"
        );
        Some(vm)
    }
    #[test]
    fn p12_named_affine_source_admits_real_vm_call() {
        let src = concat!(
            "function stripe(buf,limit){for(let k=0;k<limit;k++){",
            "buf[3*k+1]=17;buf[3*k+2]=23;}}",
            "var buf=new Int32Array(90);stripe(buf,30);",
            "if(buf[1]!==17||buf[2]!==23||buf[88]!==17||buf[89]!==23)",
            "throw Error('stripe wrong');"
        );
        let _ = run_real_js(src);
    }
    #[test]
    fn p10_real_nested_matrix_native_entry() {
        let src = concat!(
            "function tile(buf,rows,cols){for(let y=0;y<rows;y++){",
            "for(let x=0;x<cols;x++){buf[2*(y*cols+x)]=12;",
            "buf[2*(y*cols+x)+1]=13;}}}",
            "var out=new Int32Array(64);tile(out,4,8);",
            "if(out[0]!==12||out[1]!==13||out[62]!==12||out[63]!==13)",
            "throw Error('matrix wrong');"
        );
        let _ = run_real_js(src);
    }
    #[test]
    fn p11_chooses_simd_for_medium_interleaved_loop() {
        let source =
            "function stripe(buf,limit){for(let i=0;i<limit;i++){buf[2*i]=17;buf[2*i+1]=23;}}";
        let spec = recognize(&crate::frontend::parse(source).unwrap()).unwrap();
        let model = materialize(
            &spec,
            &[Value::Undefined, Value::Int(65_536)],
            2,
            65_536 * 8,
        )
        .unwrap();
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            assert_eq!(choose_strategy(&model.region, model.total), Strategy::Avx2);
        }
    }
    #[test]
    fn p11_proven_parallel_dispatch_matches_scalar() {
        let n = 1_000_001usize;
        let source =
            "function stripe(buf,limit){for(let i=0;i<limit;i++){buf[2*i]=17;buf[2*i+1]=23;}}";
        let spec = recognize(&crate::frontend::parse(source).unwrap()).unwrap();
        let model =
            materialize(&spec, &[Value::Undefined, Value::Int(n as i32)], 2, n * 8).unwrap();
        let packet = crate::opt::spp_proof_packet::propose(&model.region).unwrap();
        crate::opt::spp_proof_packet::replay(&model.region, &packet).unwrap();
        let mut bytes = vec![0u8; n * 8];
        let selected = execute_guarded(&mut bytes, &model);
        if std::thread::available_parallelism().is_ok_and(|n| n.get() >= 2) {
            assert_eq!(selected, Strategy::Parallel2);
        } else {
            assert_eq!(selected, Strategy::Scalar);
        }
        for i in [0, 1, n / 2, n - 2, n - 1] {
            let off = i * 8;
            assert_eq!(
                i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
                17
            );
            assert_eq!(
                i32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
                23
            );
        }
    }

    #[test]
    fn p10_read_stencil_refuses_until_multiple_backing_noalias_is_proven() {
        // A read/write stencil is NOT a constant-store leaf. Supporting it
        // requires two VM-owned leases and independently proven NoAlias.
        let s = "function stencil(a,n){for(let i=0;i<n;i++){a[i]=a[i+1];a[i+1]=0;}}";
        let spec = recognize(&crate::frontend::parse(s).unwrap()).unwrap();
        let model = materialize(&spec, &[Value::Undefined, Value::Int(16)], 1, 128).unwrap();
        assert!(
            crate::opt::spp_proof_packet::propose(&model.region).is_err(),
            "loop-carried stencil dependencies must not reach native"
        );
    }

    #[test]
    fn p10_proves_neighbor_copy_read_stencil() {
        let source = "function halo(a,n){for(let k=0;k<n;k++){a[2*k+1]=a[2*k];}}";
        let spec = recognize(&crate::frontend::parse(source).unwrap()).unwrap();
        let m = materialize(&spec, &[Value::Undefined, Value::Int(32)], 3, 256).unwrap();
        assert_eq!(m.region.accesses.len(), 2);
        assert!(!m.region.accesses[0].write);
        assert!(m.region.accesses[1].write);
        let packet = crate::opt::spp_proof_packet::propose(&m.region).unwrap();
        crate::opt::spp_proof_packet::replay(&m.region, &packet).unwrap();
    }
    #[test]
    fn p10_real_neighbor_stencil_native_entry() {
        let source = concat!(
            "function halo(a,n){for(let k=0;k<n;k++){a[2*k+1]=a[2*k];}}",
            "var a=new Int32Array(64);a[0]=3;a[2]=8;a[62]=21;",
            "halo(a,32);",
            "if(a[1]!==3||a[3]!==8||a[63]!==21)throw Error('halo wrong');"
        );
        let _ = run_real_js(source);
    }
    #[test]
    fn p10_real_nested_matrix_read_stencil() {
        let source = concat!(
            "function halo(a,rows,cols){for(let y=0;y<rows;y++){",
            "for(let x=0;x<cols;x++){",
            "a[2*(y*cols+x)+1]=a[2*(y*cols+x)];}}}",
            "var a=new Int32Array(64);a[0]=4;a[2]=11;a[62]=29;",
            "halo(a,4,8);",
            "if(a[1]!==4||a[3]!==11||a[63]!==29)throw Error('matrix halo wrong');"
        );
        let _ = run_real_js(source);
    }
    #[test]
    fn p12_rejects_callbacks_non_affine_and_bounds() {
        for s in [
            "function f(a,n){for(let i=0;i<n;i++){a[i]=foo();}}",
            "function f(a,n){for(let i=0;i<n;i++){a[i*i]=10;}}",
            "function f(a,n){for(let i=0;i<n;i++){a[i]=1;foo();}}",
        ] {
            let p = crate::frontend::parse(s).unwrap();
            if let Some(spec) = recognize(&p) {
                assert!(materialize(&spec, &[Value::Undefined, Value::Int(10)], 1, 36).is_none());
            }
        }
    }
}
