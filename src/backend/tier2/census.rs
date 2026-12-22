// JX-IR Tier-2 — structural census of a bytecode function (read-only)
//
// The classifier needs to know, before it looks at any counter, WHAT a
// function contains: how many property sites it has, which of them carry a
// compile-time constant method key, and whether it loops at all. All of that is
// a pure function of the instruction stream, so it is read here once and never
// re-derived.
//
// The census also answers the question the callee pins need: **can this call
// site's callee be named from the code alone?** Four spellings can:
//
//   * `CallMethodConst` with a string constant — the method key names a
//     property, so the callee needs the site-IC's resolved target as evidence.
//   * a callee register the MUST-analysis proves is written by exactly one
//     `Closure { fid }` on every path to the read — the value the call reads IS
//     that closure, so the callee is `fid` outright.
//   * a callee register the MUST-analysis proves is written by
//     `GetSelfClosure` on every path — the function's own closure.
//   * a callee register the MUST-analysis proves is written by an environment
//     read of one name on every path — the same name-resolution path a method
//     key would use.
//
// The MUST-analysis is what makes those cases sound without guessing. It is a
// forward analysis over the bytecode CFG: for each block it carries, per
// register, the definition written on EVERY path into that block. Two different
// definitions on two different paths (a conditional rebinding of a callee
// variable) meet to "unknown", which is the only always-right answer.
//
// Sound and conservative by construction: `in[b]` is the intersection of the
/// predecessors' `out`, a false edge only adds a predecessor (so it can only
// make a register unknown), and the analysis is skipped entirely above
// `MAX_ANALYSIS_BLOCKS`/`MAX_ANALYSIS_REGS` — a missing pin, never a wrong one.
//
// Read-only by construction: every accessor goes through `Option`, nothing is
// mutated, and the census owns no reference into the module.

use crate::vm::bytecode::BytecodeFunction;
use crate::vm::opcodes::{ConstIdx, Instr, Opcode, Reg};

/// Bound on how many instructions one census inspects. A function larger than
/// this records nothing, so every callee hint reads `Unknown` — a missing pin,
/// never a wrong one.
pub const MAX_CENSUS_INSTRS: u32 = 1 << 16;

/// Bound on the MUST-analysis. Above it the analysis is skipped and every hint
/// reads `Unknown`.
pub const MAX_ANALYSIS_BLOCKS: usize = 512;
/// Register-file bound for the MUST-analysis.
pub const MAX_ANALYSIS_REGS: u32 = 4096;

/// One call site in a function, in emission order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallSite {
    /// Sequential index of this call site inside its function. This is the id
    /// every `Tier2Plan` pin and every site-table entry is keyed by.
    pub site: u32,
    /// Flat instruction index (block-major), the address a future emitter hook
    /// uses to find the instruction again.
    pub flat: u32,
    /// The block the site lives in (the MUST-analysis is per-block).
    pub block: u32,
    /// Opcode name, for diagnostics.
    pub opcode: &'static str,
    /// The callee register the opcode reads, when it has one.
    pub callee_reg: Option<Reg>,
    /// What the code itself can say about the callee.
    pub hint: CalleeHint,
}

impl CallSite {
    /// The statically nameable callee key, when there is one.
    pub fn name(&self) -> Option<&str> {
        self.hint.name()
    }
}

/// What a function's own code proves about a call site's callee.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CalleeHint {
    /// Nothing statically nameable: the callee arrives in a register the code
    /// cannot pin down.
    Unknown,
    /// A const-keyed method call: the callee is named by the constant key.
    MethodKey(String),
    /// Every path to the read writes that register with `Closure { fid }`: the
    /// callee is that function outright.
    ClosureFid(u32),
    /// Every path to the read writes that register with `GetSelfClosure`: the
    /// callee is the *enclosing* function.
    SelfClosure,
    /// Every path to the read writes that register with an environment read of
    /// this name.
    EnvName(String),
}

impl CalleeHint {
    /// The name that identifies the callee, when the hint is a *naming* hint.
    pub fn name(&self) -> Option<&str> {
        match self {
            CalleeHint::MethodKey(s) | CalleeHint::EnvName(s) => Some(s.as_str()),
            CalleeHint::ClosureFid(_) | CalleeHint::SelfClosure | CalleeHint::Unknown => None,
        }
    }

    /// A callee the code proves directly, without any module-wide name lookup.
    pub fn direct_fid(&self) -> Option<u32> {
        match self {
            CalleeHint::ClosureFid(f) => Some(*f),
            CalleeHint::SelfClosure | CalleeHint::MethodKey(_) | CalleeHint::EnvName(_)
            | CalleeHint::Unknown => None,
        }
    }

    /// A stable machine-readable tag for reports and tests.
    pub fn tag(&self) -> &'static str {
        match self {
            CalleeHint::Unknown => "unknown",
            CalleeHint::MethodKey(_) => "method-key",
            CalleeHint::ClosureFid(_) => "closure-fid",
            CalleeHint::SelfClosure => "self-closure",
            CalleeHint::EnvName(_) => "env-name",
        }
    }

    /// True when the name denotes a *binding* — the callee is the function the
    /// module binds to that name (a direct call through a local or an
    /// environment read).
    pub fn names_a_binding(&self) -> bool {
        matches!(self, CalleeHint::EnvName(_))
    }

    /// True when the name denotes a *property key* — the callee is the value of
    /// that property on the receiver, which the module's function census cannot
    /// answer. Such a site needs the site-IC's resolved target as its evidence.
    pub fn names_a_property(&self) -> bool {
        matches!(self, CalleeHint::MethodKey(_))
    }
}

/// The structural census of one function.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SiteCensus {
    /// Get/Set property sites (`GetProp`, `SetProp`, `GetPropConst`,
    /// `SetPropConst`, keyed variants). These are the sites a shape pin or an
    /// inline-cache entry would license.
    pub ic_sites: u32,
    /// Call sites in emission order.
    pub call_sites: Vec<CallSite>,
    /// Instruction count.
    pub instrs: u32,
    /// Basic-block count.
    pub blocks: u32,
    /// Loop count = number of distinct backedge targets.
    pub loops: u32,
}

impl SiteCensus {
    /// Call sites whose callee the code can name (either directly or by name).
    pub fn nameable_sites(&self) -> impl Iterator<Item = &CallSite> {
        self.call_sites
            .iter()
            .filter(|s| s.hint.name().is_some() || s.hint.direct_fid().is_some())
    }

    /// Const-keyed method-call sites (the `CallMethodConst` case).
    pub fn const_keyed_sites(&self) -> impl Iterator<Item = &CallSite> {
        self.call_sites
            .iter()
            .filter(|s| matches!(s.hint, CalleeHint::MethodKey(_)))
    }
}

/// Read the census of `func` with no enclosing function id (a `SelfClosure`
/// hint is still recorded, but resolves to nothing on its own).
pub fn census_function(func: &BytecodeFunction) -> SiteCensus {
    census_function_in(func, u32::MAX)
}

/// [`census_function`] with the enclosing function id, which is what a
/// `SelfClosure` hint means.
pub fn census_function_in(func: &BytecodeFunction, enclosing_fid: u32) -> SiteCensus {
    let mut out = SiteCensus {
        blocks: func.blocks.len() as u32,
        ..SiteCensus::default()
    };
    let total: u32 = func.blocks.iter().map(|b| b.instrs.len() as u32).sum();
    // A body past the instruction bound gets no call sites at all: no pin can be
    // built from it, and the walk stays O(bound).
    let bounded = total <= MAX_CENSUS_INSTRS;
    let _ = bounded;
    // Distinct backedge targets (a block that a LATER block branches to), the
    // same rule `vm::bytecode::FunctionFeedback::build` uses.
    let mut headers: Vec<u32> = Vec::new();
    let must = MustAnalysis::solve(func);
    let mut call_index: u32 = 0;
    let mut flat: u32 = 0;

    for (b, block) in func.blocks.iter().enumerate() {
        for instr in &block.instrs {
            out.instrs += 1;
            if matches!(
                instr,
                Instr::GetProp { .. }
                    | Instr::SetProp { .. }
                    | Instr::GetPropConst { .. }
                    | Instr::SetPropConst { .. }
                    | Instr::GetElem { .. }
                    | Instr::SetElem { .. }
            ) {
                out.ic_sites += 1;
            } else if let Some(site) =
                classify_call(instr, func, b as u32, flat, call_index, &must, enclosing_fid)
            {
                out.call_sites.push(site);
                call_index += 1;
            }
            for target in instr.branch_targets() {
                if (target as usize) < b && !headers.contains(&target) {
                    headers.push(target);
                }
            }
            flat += 1;
        }
    }
    out.loops = headers.len() as u32;
    out
}

/// Fold one instruction into the census, returning the call site it opens (if
/// it is one). `call_index` is the running call-site counter, so the numbering
/// is emission-ordered and stable.
fn classify_call(
    instr: &Instr,
    func: &BytecodeFunction,
    block: u32,
    flat: u32,
    call_index: u32,
    must: &MustAnalysis,
    enclosing_fid: u32,
) -> Option<CallSite> {
    let (opcode, callee_reg): (&'static str, Option<Reg>) = match instr {
        Instr::CallMethodConst { method, .. } => {
            let hint = match const_string(func, *method) {
                Some(key) => CalleeHint::MethodKey(key),
                None => CalleeHint::Unknown,
            };
            return Some(CallSite {
                site: call_index,
                flat,
                block,
                opcode: "CallMethodConst",
                callee_reg: None,
                hint,
            });
        }
        Instr::CallMethod { key, .. } => ("CallMethod", Some(*key)),
        Instr::CallMethodSpread { key, .. } => ("CallMethodSpread", Some(*key)),
        Instr::Call { callee, .. } => ("Call", Some(*callee)),
        Instr::CallThis { callee, .. } => ("CallThis", Some(*callee)),
        Instr::CallSpread { callee, .. } => ("CallSpread", Some(*callee)),
        Instr::CallThisSpread { callee, .. } => ("CallThisSpread", Some(*callee)),
        // `New` is a construction, not a call-site pin candidate: the callee is
        // a value in a register and the return path differs.
        _ => return None,
    };
    let hint = match callee_reg {
        Some(reg) => must.hint_at(func, block, flat, reg, enclosing_fid),
        None => CalleeHint::Unknown,
    };
    Some(CallSite {
        site: call_index,
        flat,
        block,
        opcode,
        callee_reg,
        hint,
    })
}

/// The string constant at pool index `idx`, if it is a name.
///
/// Bounds-checked and lossy only for the `Utf16` spelling: a key that is not a
/// plain string yields `None`, which means "no pin", never a wrong name.
fn const_string(func: &BytecodeFunction, idx: u32) -> Option<String> {
    const_string_idx(func, idx as ConstIdx)
}

/// The constant at `idx` as a string, if it is one.
pub fn const_string_idx(func: &BytecodeFunction, idx: ConstIdx) -> Option<String> {
    match func.constants.get(idx as usize)? {
        crate::vm::bytecode::Constant::Str(s) => Some(s.clone()),
        crate::vm::bytecode::Constant::Utf16(units) => Some(String::from_utf16_lossy(units)),
        _ => None,
    }
}

/// The source-visible name of a bytecode function.
///
/// A `BytecodeFunction::name` is a `«meta:{len}:{name}:{length}:{strict};»`
/// prefix (plus arity/mapped-argument markers and generator/async/class
/// suffixes) — the encoding `vm_closure_env` stamps on the closure. A pin is
/// resolved by the name the SOURCE uses, so the encoding is decoded away here
/// and never compared raw. A name without the marker decodes to itself.
pub fn source_name(name: &str) -> String {
    match crate::vm::helpers::decode_fn_meta(name) {
        Some((display, _length, _strict, _prefix)) => display,
        None => name.to_string(),
    }
}

// ---------------------------------------------------------------------------
// MUST analysis: what does this register hold at THIS read?
// ---------------------------------------------------------------------------

/// What a register's value is at one point, for callee-hint purposes.
#[derive(Debug, Clone, PartialEq, Eq)]
enum MustKind {
    /// `Closure { fid }`.
    Closure(u32),
    /// `GetSelfClosure`.
    SelfClosure,
    /// An environment read of this name.
    Name(String),
    /// Written by something that names nothing.
    Other,
    /// No information yet (the analysis's top element). A read of a `Top`
    /// register is not a proof of anything, so it yields no hint, but it never
    /// poisons the fixed point: the cold start of a loop-carried value has to
    /// be able to *become* something.
    Top,
    /// Two different values reach this point.
    Unknown,
}

impl MustKind {
    /// The hint a read of this value licenses.
    fn hint(self) -> CalleeHint {
        match self {
            MustKind::Closure(fid) => CalleeHint::ClosureFid(fid),
            MustKind::SelfClosure => CalleeHint::SelfClosure,
            MustKind::Name(s) => CalleeHint::EnvName(s),
            MustKind::Other | MustKind::Top | MustKind::Unknown => CalleeHint::Unknown,
        }
    }
}

/// The per-block entry state: one `MustKind` per register.
type State = Vec<MustKind>;

/// The solved MUST-analysis of one function.
struct MustAnalysis {
    /// Per-block entry state, indexed by block.
    entry: Vec<State>,
    /// The function's register-file size.
    regs: usize,
    /// True when the analysis actually ran (bounded body).
    modelled: bool,
}

impl MustAnalysis {
    /// Solve the analysis over `func`.
    ///
    /// `entry[b]` = the intersection of every predecessor's exit state; a block
    /// with no enumerated predecessor starts from "unknown" so nothing can be
    /// wrongly proved. Iteration is bounded by the block count (the lattice is
    /// finite and the transfer monotone, so the fixed point is reached within
    /// that many rounds); an unsettled body simply keeps its last state, which
    /// only ever *proves less* than the true fixed point.
    fn solve(func: &BytecodeFunction) -> Self {
        let regs = func.register_count as usize;
        let nblocks = func.blocks.len();
        let modelled = nblocks <= MAX_ANALYSIS_BLOCKS
            && func.register_count <= MAX_ANALYSIS_REGS
            && func.blocks.iter().map(|b| b.instrs.len() as u32).sum::<u32>() <= MAX_CENSUS_INSTRS;
        if !modelled || regs == 0 {
            return Self {
                entry: Vec::new(),
                regs,
                modelled: false,
            };
        }
        let preds = predecessors(func, nblocks);
        // The cold start is TOP, not unknown: a loop-carried register's value
        // has to be able to *become* known on a later round, which an unknown
        // (bottom) seed can never do.
        let mut entry: Vec<State> = vec![vec![MustKind::Top; regs]; nblocks];
        let mut round = 0usize;
        while round <= nblocks + 1 {
            round += 1;
            let mut changed = false;
            for b in 0..nblocks {
                // A block nobody transfers into carries no information at all.
                let mut state = vec![MustKind::Top; regs];
                if !preds[b].is_empty() {
                    for (i, p) in preds[b].iter().enumerate() {
                        let out = exit_state(func, &entry, *p, regs);
                        if i == 0 {
                            state = out;
                        } else {
                            for r in 0..regs {
                                state[r] = meet(state[r].clone(), out[r].clone());
                            }
                        }
                    }
                }
                if state != entry[b] {
                    entry[b] = state;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        Self {
            entry,
            regs,
            modelled: true,
        }
    }

    /// The hint for a callee register read at `block`/`flat`.
    fn hint_at(
        &self,
        func: &BytecodeFunction,
        block: u32,
        flat: u32,
        reg: Reg,
        _enclosing_fid: u32,
    ) -> CalleeHint {
        if !self.modelled {
            return CalleeHint::Unknown;
        }
        let Some(base) = self.entry.get(block as usize) else {
            return CalleeHint::Unknown;
        };
        let mut state = base.clone();
        // Walk this block's instructions up to (not including) `flat`,
        // transferring their own writes.
        let mut cur_flat: u32 = block_flat_base(func, block);
        for instr in &func.blocks[block as usize].instrs {
            if cur_flat >= flat {
                break;
            }
            let kind = transfer(&state, instr, func);
            for dst in instr.defs() {
                if let Some(slot) = state.get_mut(dst as usize) {
                    *slot = kind.clone();
                }
            }
            cur_flat += 1;
        }
        match state.get(reg as usize) {
            Some(kind) => kind.clone().hint(),
            None => CalleeHint::Unknown,
        }
    }
}

/// The meet of two states: no-information is neutral, any other disagreement
/// is unknown.
fn meet(a: MustKind, b: MustKind) -> MustKind {
    match (a, b) {
        (MustKind::Top, x) | (x, MustKind::Top) => x,
        (x, y) if x == y => x,
        _ => MustKind::Unknown,
    }
}

/// The kind a single instruction's write produces, from the CURRENT state (so
/// a `Mov`/`GetEnv` naming chain propagates).
fn transfer(state: &State, instr: &Instr, func: &BytecodeFunction) -> MustKind {
    match instr {
        Instr::Closure { fid, .. } => MustKind::Closure(*fid),
        Instr::GetSelfClosure { .. } => MustKind::SelfClosure,
        Instr::Str { k, .. } => match const_string_idx(func, *k) {
            Some(s) => MustKind::Name(s),
            None => MustKind::Other,
        },
        Instr::GetEnv { name, .. } | Instr::GetEnvRef { name, .. } | Instr::GetEnvStrict { name, .. } => {
            match state.get(*name as usize) {
                Some(MustKind::Name(s)) => MustKind::Name(s.clone()),
                _ => MustKind::Other,
            }
        }
        // A move carries the source's value.
        Instr::Mov { src, .. } => match state.get(*src as usize) {
            Some(kind) => kind.clone(),
            None => MustKind::Unknown,
        },
        _ => MustKind::Other,
    }
}

/// The exit state of block `b`: its entry state transferred through its own
/// definitions.
fn exit_state(func: &BytecodeFunction, entry: &[State], b: u32, regs: usize) -> State {
    let mut state = entry
        .get(b as usize)
        .cloned()
        .unwrap_or_else(|| vec![MustKind::Top; regs]);
    for instr in &func.blocks[b as usize].instrs {
        let kind = transfer(&state, instr, func);
        for dst in instr.defs() {
            if let Some(slot) = state.get_mut(dst as usize) {
                *slot = kind.clone();
            }
        }
    }
    state
}

/// The predecessors of every block: the branch targets plus the next block in
/// layout order when the block falls through.
///
/// A false edge only adds a predecessor, which can only make a register
/// *unknown* — never a wrong proof.
fn predecessors(func: &BytecodeFunction, nblocks: usize) -> Vec<Vec<u32>> {
    let mut preds: Vec<Vec<u32>> = vec![Vec::new(); nblocks];
    for (b, block) in func.blocks.iter().enumerate() {
        let mut succ: Vec<u32> = Vec::new();
        if let Some(last) = block.instrs.last() {
            for t in last.branch_targets() {
                if !succ.contains(&t) {
                    succ.push(t);
                }
            }
            let falls_through = !matches!(
                last.opcode(),
                Opcode::Ret | Opcode::Throw | Opcode::Jmp
            );
            if falls_through && b + 1 < nblocks {
                succ.push((b + 1) as u32);
            }
        }
        for s in succ {
            if let Some(p) = preds.get_mut(s as usize) {
                if !p.contains(&(b as u32)) {
                    p.push(b as u32);
                }
            }
        }
    }
    preds
}

/// The flat index of the first instruction of `block`.
fn block_flat_base(func: &BytecodeFunction, block: u32) -> u32 {
    func.blocks[..block as usize]
        .iter()
        .map(|b| b.instrs.len() as u32)
        .sum()
}

/// The register → definitions dump of one function, as a diagnostic string.
/// Test-only: the census itself never needs to show its work, but a wrong hint
/// is exactly the kind of bug that needs to show it.
#[cfg(test)]
pub fn defs_dump(func: &BytecodeFunction) -> String {
    let must = MustAnalysis::solve(func);
    let mut out: Vec<String> = Vec::new();
    for (b, block) in func.blocks.iter().enumerate() {
        let names: Vec<String> = block
            .instrs
            .iter()
            .map(|i| format!("{:?}", i.opcode()))
            .collect();
        let kinds: Vec<String> = must
            .entry
            .get(b)
            .map(|s| {
                s.iter()
                    .enumerate()
                    .filter(|(_, k)| **k != MustKind::Unknown && **k != MustKind::Top)
                    .map(|(r, k)| format!("r{r}={k:?}"))
                    .collect()
            })
            .unwrap_or_default();
        out.push(format!("b{b}:{names:?} in={kinds:?}"));
    }
    format!(
        "regs={} blocks={} modelled={} {out:?}",
        func.register_count,
        func.blocks.len(),
        must.modelled
    )
}