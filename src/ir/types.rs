// JX-IR Type Lattice — Phase 2 (Part 2 of spec)
// The lattice IS the IR. Every VReg carries a Type = the proof.

use crate::region::Region;
use std::fmt;

/// Type lattice from Part 2
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Type {
    /// Bottom - unreachable
    Bot,
    /// Signed 32-bit integer with optional constant range proof
    I32 { range: Option<(i32, i32)> },
    /// Unsigned 32-bit integer with optional constant range proof
    U32 { range: Option<(u32, u32)> },
    /// Signed 64-bit integer with optional constant range proof
    I64 { range: Option<(i64, i64)> },
    /// IEEE 754 double
    F64,
    /// F64 excluding NaN
    OrderedF64,
    /// F64 excluding NaN and -0.0 — licenses C double semantics verbatim
    NonNaNNonNegZeroF64,
    /// Boolean
    Bool,
    /// Null
    Null,
    /// Undefined
    Undefined,
    /// Any JS value (top of object sub-lattice)
    JxValue,
    /// Object with known shape #shape_id
    ShapeObject(u16),
    /// Union of ≤4 shapes
    ShapeUnion(Vec<u16>),
    /// Object with unknown shape
    GenericObject,
    /// Array with known element kind
    ArrayObject(ElemKind),
    /// Map<K, V>
    MapObject(Box<Type>, Box<Type>),
    /// Set<K>
    SetObject(Box<Type>),
    /// WeakMap — a pointer to the same runtime hash table a `Map` uses
    /// (`CollTable` in `backend::x86_64`), but every key is an object read
    /// by *identity* (`MK_OBJ`), and the GC holds each value only while its
    /// key is alive (ephemeron marking, Readme Part 8; see
    /// `gc::generational::write_barrier_weak`). The lattice type carries no
    /// K/V parameters: keys are always objects, and the value type a `set`
    /// established rides in the lowerer's `weakmap_vty` side table.
    WeakMapObject,
    /// Latin-1 string
    Latin1String,
    /// UTF-16 string
    UTF16String,
    /// Rope string (concatenation)
    RopeString(Vec<Type>),
    /// Closure with known target set
    ClosureObject(Vec<usize>),
    /// Function object
    FunctionObject(FunctionTarget),
    /// Proxy object with known handler and target types (dynamic extension, Part 2)
    ProxyObject(Box<Type>, Box<Type>),
    /// Object with unknown shape set — shape not provable at compile time (dynamic extension, Part 2)
    DynamicObject,
    /// Function with unknown call target — call target not provable (dynamic extension, Part 2)
    DynamicFunction(Box<Type>),
    /// With-block scope chain entry (dynamic extension, Part 2)
    WithScope(Box<Type>, Box<Type>),
    /// Top - any value
    Top,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ElemKind {
    PackedSmi = 0,
    PackedFloat64 = 1,
    PackedDouble = 2,
    PackedObject = 3,
    HoleySmi = 4,
    HoleyFloat64 = 5,
    HoleyDouble = 6,
    HoleyObject = 7,
    Dictionary = 8,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum FunctionTarget {
    Known(usize),
    Multi(Vec<usize>),
    Unknown,
}

impl Type {
    /// Join (lub) - for merge points
    pub fn join(&self, other: &Type) -> Type {
        use Type::*;
        match (self, other) {
            (Bot, t) | (t, Bot) => t.clone(),
            (Top, _) | (_, Top) => Top,
            (I32 { range: r1 }, I32 { range: r2 }) => I32 { range: join_range(*r1, *r2) },
            (U32 { range: r1 }, U32 { range: r2 }) => U32 { range: join_range(*r1, *r2) },
            (I64 { range: r1 }, I64 { range: r2 }) => I64 { range: join_range(*r1, *r2) },
            (F64, F64) | (OrderedF64, OrderedF64) | (NonNaNNonNegZeroF64, NonNaNNonNegZeroF64) => self.clone(),
            (F64, OrderedF64) | (OrderedF64, F64) => F64,
            (F64, NonNaNNonNegZeroF64) | (NonNaNNonNegZeroF64, F64) => F64,
            (OrderedF64, NonNaNNonNegZeroF64) | (NonNaNNonNegZeroF64, OrderedF64) => OrderedF64,
            // An integer and a double join to the *double*, not to `JxValue`.
            // A double represents every i32 exactly, so a merge point can pick
            // the double as its one representation and convert the integer
            // edge on the way in — which is what V8 does at a representation
            // change. Joining to `JxValue` instead lands on the integer-by-
            // default top of the object sub-lattice, where the double's raw
            // IEEE-754 bits are used as an integer (see `AstLowerer::coerce`).
            (I32 { .. } | U32 { .. } | I64 { .. }, F64 | OrderedF64 | NonNaNNonNegZeroF64)
            | (F64 | OrderedF64 | NonNaNNonNegZeroF64, I32 { .. } | U32 { .. } | I64 { .. }) => F64,
            (Bool, Bool) => Bool,
            (Null, Null) => Null,
            (Undefined, Undefined) => Undefined,
            (ShapeObject(s1), ShapeObject(s2)) if s1 == s2 => ShapeObject(*s1),
            (ShapeObject(s1), ShapeObject(s2)) => {
                let mut v = vec![*s1, *s2];
                v.sort();
                v.dedup();
                ShapeUnion(v)
            }
            (ShapeObject(s1), ShapeUnion(s2)) | (ShapeUnion(s2), ShapeObject(s1)) => {
                let mut v = s2.clone();
                if !v.contains(s1) && v.len() < 4 { v.push(*s1); }
                ShapeUnion(v)
            }
            (ShapeUnion(s1), ShapeUnion(s2)) => {
                let mut v = s1.clone();
                for s in s2 { if !v.contains(s) && v.len() < 4 { v.push(*s); } }
                ShapeUnion(v)
            }
            (GenericObject, _) | (_, GenericObject) => GenericObject,
            (ArrayObject(k1), ArrayObject(k2)) if k1 == k2 => ArrayObject(*k1),
            (MapObject(k1, v1), MapObject(k2, v2)) => MapObject(Box::new(k1.join(k2)), Box::new(v1.join(v2))),
            (SetObject(k1), SetObject(k2)) => SetObject(Box::new(k1.join(k2))),
            (WeakMapObject, WeakMapObject) => WeakMapObject,
            (Latin1String, Latin1String) => Latin1String,
            (UTF16String, UTF16String) => UTF16String,
            (RopeString(p1), RopeString(p2)) => RopeString(p1.iter().zip(p2.iter()).map(|(a,b)| a.join(b)).collect()),
            (ClosureObject(t1), ClosureObject(t2)) => ClosureObject({ let mut v = t1.clone(); v.extend(t2); v }),
            (FunctionObject(t1), FunctionObject(t2)) => FunctionObject(FunctionTarget::join(t1, t2)),
            // Dynamic extension types (Part 2) — same-type joins
            (ProxyObject(h1, t1), ProxyObject(h2, t2)) => {
                ProxyObject(Box::new(h1.join(h2)), Box::new(t1.join(t2)))
            }
            (DynamicObject, DynamicObject) => DynamicObject,
            (DynamicFunction(t1), DynamicFunction(t2)) => {
                DynamicFunction(Box::new(t1.join(t2)))
            }
            (WithScope(o1, s1), WithScope(o2, s2)) => {
                WithScope(Box::new(o1.join(o2)), Box::new(s1.join(s2)))
            }
            (JxValue, _) | (_, JxValue) => JxValue,
            _ => JxValue, // Conservative join
        }
    }

    /// Meet (glb) - for guard discharge
    pub fn meet(&self, other: &Type) -> Type {
        use Type::*;
        match (self, other) {
            (Bot, _) | (_, Bot) => Bot,
            (Top, t) | (t, Top) => t.clone(),
            (I32 { range: r1 }, I32 { range: r2 }) => {
                match meet_range(*r1, *r2) {
                    Some(range) => I32 { range },
                    None => Bot,
                }
            }
            (U32 { range: r1 }, U32 { range: r2 }) => {
                match meet_range(*r1, *r2) {
                    Some(range) => U32 { range },
                    None => Bot,
                }
            }
            (I64 { range: r1 }, I64 { range: r2 }) => {
                match meet_range(*r1, *r2) {
                    Some(range) => I64 { range },
                    None => Bot,
                }
            }
            (F64, F64) => F64,
            (OrderedF64, OrderedF64) => OrderedF64,
            (NonNaNNonNegZeroF64, NonNaNNonNegZeroF64) => NonNaNNonNegZeroF64,
            (OrderedF64, NonNaNNonNegZeroF64) | (NonNaNNonNegZeroF64, OrderedF64) => NonNaNNonNegZeroF64,
            // `F64` is the top of the float sub-lattice (Part 2.1), so meeting a
            // refinement with it yields the refinement. Without these arms
            // `OrderedF64 ⊓ F64` is ⊥ and no float refinement is a subtype of
            // `F64`, which is what a `TypeGuard` on a float operand asks for.
            (F64, OrderedF64) | (OrderedF64, F64) => OrderedF64,
            (F64, NonNaNNonNegZeroF64) | (NonNaNNonNegZeroF64, F64) => NonNaNNonNegZeroF64,
            (Bool, Bool) => Bool,
            (Null, Null) => Null,
            (Undefined, Undefined) => Undefined,
            (ShapeObject(s1), ShapeObject(s2)) if s1 == s2 => ShapeObject(*s1),
            (ShapeUnion(s1), ShapeObject(s2)) | (ShapeObject(s2), ShapeUnion(s1)) => {
                if s1.contains(s2) { ShapeObject(*s2) } else { Bot }
            }
            (ShapeUnion(s1), ShapeUnion(s2)) => {
                let v: Vec<_> = s1.iter().filter(|s| s2.contains(s)).copied().collect();
                if v.is_empty() { Bot } else if v.len() == 1 { ShapeObject(v[0]) } else { ShapeUnion(v) }
            }
            (GenericObject, GenericObject) => GenericObject,
            (ArrayObject(k1), ArrayObject(k2)) if k1 == k2 => ArrayObject(*k1),
            (WeakMapObject, WeakMapObject) => WeakMapObject,
            // Dynamic extension types (Part 2) — same-type meets
            (ProxyObject(h1, t1), ProxyObject(h2, t2)) => {
                let h = h1.meet(h2);
                let t = t1.meet(t2);
                if h == Bot || t == Bot { Bot } else { ProxyObject(Box::new(h), Box::new(t)) }
            }
            (DynamicObject, DynamicObject) => DynamicObject,
            (DynamicFunction(t1), DynamicFunction(t2)) => {
                let t = t1.meet(t2);
                if t == Bot { Bot } else { DynamicFunction(Box::new(t)) }
            }
            (WithScope(o1, s1), WithScope(o2, s2)) => {
                let o = o1.meet(o2);
                let s = s1.meet(s2);
                if o == Bot || s == Bot { Bot } else { WithScope(Box::new(o), Box::new(s)) }
            }
            // JxValue is the top of the object sub-lattice: JxValue ⊓ t = t if t ≤ JxValue
            (JxValue, JxValue) => JxValue,
            (JxValue, t) | (t, JxValue) if is_jxvalue_subtype(t) => t.clone(),
            (JxValue, _) | (_, JxValue) => Bot,
            _ => Bot, // Conservative meet
        }
    }

    /// Subtype check: self ≤ other
    pub fn is_subtype(&self, other: &Type) -> bool {
        self.meet(other) == *self
    }

    /// Can this type prove the operation is monomorphic?
    pub fn is_monomorphic(&self) -> bool {
        matches!(self, 
            Type::ShapeObject(_) 
            | Type::I32 { .. } 
            | Type::U32 { .. } 
            | Type::I64 { .. }
            | Type::F64 
            | Type::Bool 
            | Type::NonNaNNonNegZeroF64 
            | Type::OrderedF64
            | Type::Latin1String
            | Type::UTF16String
        )
    }

    /// Can this type prove no overflow for I32 add?
    pub fn proves_no_overflow_add(&self, other: &Type) -> bool {
        match (self, other) {
            (Type::I32 { range: Some((lo1, hi1)) }, Type::I32 { range: Some((lo2, hi2)) }) => {
                let sum_lo = (*lo1 as i64) + (*lo2 as i64);
                let sum_hi = (*hi1 as i64) + (*hi2 as i64);
                sum_lo >= i32::MIN as i64 && sum_hi <= i32::MAX as i64
            }
            (Type::U32 { range: Some((lo1, hi1)) }, Type::U32 { range: Some((lo2, hi2)) }) => {
                let sum_hi = (*hi1 as u64) + (*hi2 as u64);
                sum_hi <= u32::MAX as u64
            }
            _ => false,
        }
    }

    /// Can this type prove no overflow for I32 mul?
    pub fn proves_no_overflow_mul(&self, other: &Type) -> bool {
        match (self, other) {
            (Type::I32 { range: Some((lo1, hi1)) }, Type::I32 { range: Some((lo2, hi2)) }) => {
                // Check all corner cases
                let corners = [
                    (*lo1) as i64 * (*lo2) as i64,
                    (*lo1) as i64 * (*hi2) as i64,
                    (*hi1) as i64 * (*lo2) as i64,
                    (*hi1) as i64 * (*hi2) as i64,
                ];
                corners.iter().all(|&c| c >= i32::MIN as i64 && c <= i32::MAX as i64)
            }
            _ => false,
        }
    }

    /// Is this a numeric type (for arithmetic)?
    pub fn is_numeric(&self) -> bool {
        matches!(self, Type::I32 { .. } | Type::U32 { .. } | Type::I64 { .. } | Type::F64 | Type::OrderedF64 | Type::NonNaNNonNegZeroF64)
    }

    /// Is this an object type?
    pub fn is_object(&self) -> bool {
        matches!(self, 
            Type::ShapeObject(_) 
            | Type::ShapeUnion(_) 
            | Type::GenericObject 
            | Type::ArrayObject(_)
            | Type::MapObject(_, _)
            | Type::SetObject(_)
            | Type::WeakMapObject
            | Type::Latin1String
            | Type::UTF16String
            | Type::RopeString(_)
            | Type::ClosureObject(_)
            | Type::FunctionObject(_)
            | Type::JxValue
        )
    }

    /// Is this a dynamic type from the dynamic extension (Part 2)?
    /// These types require runtime dispatch / inline caches.
    pub fn is_dynamic(&self) -> bool {
        matches!(self,
            Type::ProxyObject(_, _)
            | Type::DynamicObject
            | Type::DynamicFunction(_)
            | Type::WithScope(_, _)
        )
    }

    /// Is this a ProxyObject (runtime-dispatched via handler traps)?
    pub fn is_proxy(&self) -> bool {
        matches!(self, Type::ProxyObject(_, _))
    }

    /// Is this a WeakMap (object-identity keys, ephemeron GC)?
    pub fn is_weakmap(&self) -> bool {
        matches!(self, Type::WeakMapObject)
    }

    /// True when this is one of the three string representations, so a value
    /// of this type occupies a register as a pointer to character data rather
    /// than as a number.
    ///
    /// The same predicate the lowering's `Repr::Str` arm and the backend's
    /// `print_kind_of` each spell out inline; naming it here keeps the three
    /// from drifting apart as string operations land.
    pub fn is_string(&self) -> bool {
        matches!(
            self,
            Type::Latin1String | Type::UTF16String | Type::RopeString(_)
        )
    }

    /// The representation a *concatenation* of two strings takes, or `None`
    /// when either side is not a string.
    ///
    /// Latin-1 + Latin-1 stays Latin-1: one byte per character is enough for
    /// both runs, so the common case needs no widening at all. A UTF-16
    /// operand forces the result to UTF-16, because a UTF-16 code unit above
    /// `0xFF` cannot be represented in one byte — the Latin-1 operand's bytes
    /// are widened on the way in. That is a *concatenation* rule, not a merge
    /// rule: `join` deliberately does not promote `Latin1String ⊔ UTF16String`
    /// to `UTF16String`, because a merge point has no way to widen the value
    /// arriving on the Latin-1 edge, whereas a concatenation builds a fresh
    /// buffer and can.
    pub fn concat_with(&self, other: &Type) -> Option<Type> {
        use Type::*;
        match (self, other) {
            (Latin1String, Latin1String) => Some(Latin1String),
            (UTF16String, UTF16String) => Some(UTF16String),
            (Latin1String, UTF16String) | (UTF16String, Latin1String) => Some(UTF16String),
            _ => None,
        }
    }

    /// Get the shape ID if monomorphic object
    pub fn shape_id(&self) -> Option<u16> {
        match self {
            Type::ShapeObject(id) => Some(*id),
            _ => None,
        }
    }

    /// Get element kind if array
    pub fn elem_kind(&self) -> Option<ElemKind> {
        match self {
            Type::ArrayObject(k) => Some(*k),
            _ => None,
        }
    }

    /// Widen for fixpoint convergence
    pub fn widen(&self, other: &Type) -> Type {
        // For ranges, widen to unbounded after a few iterations
        use Type::*;
        match (self, other) {
            (I32 { range: Some(_) }, I32 { range: Some(_) }) => I32 { range: None },
            (U32 { range: Some(_) }, U32 { range: Some(_) }) => U32 { range: None },
            (I64 { range: Some(_) }, I64 { range: Some(_) }) => I64 { range: None },
            _ => self.join(other),
        }
    }
}

impl FunctionTarget {
    fn join(t1: &FunctionTarget, t2: &FunctionTarget) -> FunctionTarget {
        match (t1, t2) {
            (FunctionTarget::Known(a), FunctionTarget::Known(b)) if a == b => FunctionTarget::Known(*a),
            (FunctionTarget::Known(a), FunctionTarget::Multi(v)) | (FunctionTarget::Multi(v), FunctionTarget::Known(a)) => {
                let mut v2 = v.clone();
                if !v2.contains(a) { v2.push(*a); }
                FunctionTarget::Multi(v2)
            }
            (FunctionTarget::Multi(v1), FunctionTarget::Multi(v2)) => {
                let mut v = v1.clone();
                for x in v2 { if !v.contains(x) { v.push(*x); } }
                FunctionTarget::Multi(v)
            }
            _ => FunctionTarget::Unknown,
        }
    }
}

fn join_range<T: Copy + Ord>(r1: Option<(T, T)>, r2: Option<(T, T)>) -> Option<(T, T)> {
    match (r1, r2) {
        (Some((lo1, hi1)), Some((lo2, hi2))) => Some((lo1.min(lo2), hi1.max(hi2))),
        _ => None,
    }
}

/// The meet of two constant ranges.
///
/// * `None` — the meet is empty (⊥).
/// * `Some(None)` — the meet is the whole domain (unbounded).
/// * `Some(Some(r))` — the meet is the bounded range `r`.
///
/// The three-valued answer is what makes `meet` reflexive: `I32 ⊓ I32` is
/// `I32`, not ⊥, and `I32[0,10] ⊓ I32` is `I32[0,10]` — a range refinement is a
/// subtype of the type it refines. Collapsing "unbounded" and "empty" into one
/// `None` made `Type::is_subtype` non-reflexive for every unbounded integer
/// type, so no range proof could ever discharge.
fn meet_range<T: Copy + Ord>(r1: Option<(T, T)>, r2: Option<(T, T)>) -> Option<Option<(T, T)>> {
    match (r1, r2) {
        (Some((lo1, hi1)), Some((lo2, hi2))) => {
            let lo = lo1.max(lo2);
            let hi = hi1.min(hi2);
            if lo <= hi { Some(Some((lo, hi))) } else { None }
        }
        (Some(a), None) | (None, Some(a)) => Some(Some(a)),
        (None, None) => Some(None),
    }
}

/// True if `t` is a strict subtype of `JxValue` (an object or dynamic type).
/// Used by `meet` to compute `JxValue ⊓ t = t` for object subtypes.
fn is_jxvalue_subtype(t: &Type) -> bool {
    matches!(t,
        Type::ShapeObject(_) | Type::ShapeUnion(_) | Type::GenericObject
        | Type::ArrayObject(_) | Type::MapObject(_, _) | Type::SetObject(_) | Type::WeakMapObject
        | Type::Latin1String | Type::UTF16String | Type::RopeString(_)
        | Type::ClosureObject(_) | Type::FunctionObject(_)
        | Type::ProxyObject(_, _) | Type::DynamicObject | Type::DynamicFunction(_)
        | Type::WithScope(_, _)
    )
}

/// Type pretty printing for debugging
impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use Type::*;
        match self {
            Bot => write!(f, "⊥"),
            Top => write!(f, "⊤"),
            I32 { range: Some((lo, hi)) } => write!(f, "I32[{},{}]", lo, hi),
            I32 { range: None } => write!(f, "I32"),
            U32 { range: Some((lo, hi)) } => write!(f, "U32[{},{}]", lo, hi),
            U32 { range: None } => write!(f, "U32"),
            I64 { range: Some((lo, hi)) } => write!(f, "I64[{},{}]", lo, hi),
            I64 { range: None } => write!(f, "I64"),
            F64 => write!(f, "F64"),
            OrderedF64 => write!(f, "OrderedF64"),
            NonNaNNonNegZeroF64 => write!(f, "NonNaNNonNegZeroF64"),
            Bool => write!(f, "Bool"),
            Null => write!(f, "Null"),
            Undefined => write!(f, "Undefined"),
            JxValue => write!(f, "JxValue"),
            ShapeObject(id) => write!(f, "Shape#{}", id),
            ShapeUnion(ids) => write!(f, "ShapeUnion({:?})", ids),
            GenericObject => write!(f, "GenericObject"),
            ArrayObject(k) => write!(f, "Array[{:?}]", k),
            MapObject(k, v) => write!(f, "Map<{}, {}>", k, v),
            SetObject(k) => write!(f, "Set<{}>", k),
            WeakMapObject => write!(f, "WeakMap"),
            Latin1String => write!(f, "Latin1String"),
            UTF16String => write!(f, "UTF16String"),
            RopeString(parts) => write!(f, "Rope({:?})", parts),
            ClosureObject(targets) => write!(f, "Closure({:?})", targets),
            FunctionObject(target) => write!(f, "Function({:?})", target),
            ProxyObject(handler, target) => write!(f, "ProxyObject({}, {})", handler, target),
            DynamicObject => write!(f, "DynamicObject"),
            DynamicFunction(target) => write!(f, "DynamicFunction({})", target),
            WithScope(obj, outer) => write!(f, "WithScope({}, {})", obj, outer),
        }
    }
}

impl ElemKind {
    pub fn is_packed(self) -> bool {
        matches!(self, ElemKind::PackedSmi | ElemKind::PackedFloat64 | ElemKind::PackedDouble | ElemKind::PackedObject)
    }

    pub fn is_holey(self) -> bool {
        matches!(self, ElemKind::HoleySmi | ElemKind::HoleyFloat64 | ElemKind::HoleyDouble | ElemKind::HoleyObject)
    }

    pub fn is_smi(self) -> bool {
        matches!(self, ElemKind::PackedSmi | ElemKind::HoleySmi)
    }

    pub fn is_double(self) -> bool {
        matches!(self, ElemKind::PackedFloat64 | ElemKind::PackedDouble | ElemKind::HoleyFloat64 | ElemKind::HoleyDouble)
    }

    pub fn is_object(self) -> bool {
        matches!(self, ElemKind::PackedObject | ElemKind::HoleyObject)
    }
}

/// The object-header guard word: the low 32 bits of a header,
/// `[u16 shape_id | u16 flags]` (Readme Part 2.3).
///
/// This is the one word `GuardShape`/`GuardElemKind` compare against in the
/// backend (`cmp_mem_i16(v, 0, shape)` after `guard_is_object`'s alignment
/// pre-check) and the one an inline cache hashes on (Readme Part 11.1): the
/// shape and the element kind are checked by the same load (INVARIANT 8), so a
/// cache entry records the whole word rather than the shape alone. An entry
/// recorded from a real object therefore matches that object — and only that
/// object's shape *and* kind — on the next execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GuardWord(u32);

impl GuardWord {
    /// The word a real object header carries at offset 0.
    #[inline]
    pub fn from_header(word: u32) -> Self {
        GuardWord(word)
    }

    /// Pack a shape id and a flags half-word into the guard word.
    #[inline]
    pub fn new(shape_id: u16, flags: u16) -> Self {
        GuardWord((shape_id as u32) | ((flags as u32) << 16))
    }

    /// The guard word of an array header, whose element kind rides in the
    /// flags half-word's low three bits and whose shape half is zero.
    #[inline]
    pub fn of_array(kind: ElemKind) -> Self {
        GuardWord::new(0, kind as u16)
    }

    /// The shape half of the word.
    #[inline]
    pub fn shape_id(self) -> u16 {
        (self.0 & 0xFFFF) as u16
    }

    /// The flags half of the word.
    #[inline]
    pub fn flags(self) -> u16 {
        (self.0 >> 16) as u16
    }

    /// The element kind the flags half-word carries in its low three bits.
    #[inline]
    pub fn elem_kind(self) -> ElemKind {
        match (self.0 >> 16) & 0x7 {
            0 => ElemKind::PackedSmi,
            1 => ElemKind::PackedFloat64,
            2 => ElemKind::PackedDouble,
            3 => ElemKind::PackedObject,
            4 => ElemKind::HoleySmi,
            5 => ElemKind::HoleyFloat64,
            6 => ElemKind::HoleyDouble,
            _ => ElemKind::HoleyObject,
        }
    }

    /// The raw word, as the emitted code compares it.
    #[inline]
    pub fn bits(self) -> u32 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_i32_range_join() {
        let t1 = Type::I32 { range: Some((0, 100)) };
        let t2 = Type::I32 { range: Some((50, 200)) };
        assert_eq!(t1.join(&t2), Type::I32 { range: Some((0, 200)) });
    }

    #[test]
    fn test_i32_range_meet() {
        let t1 = Type::I32 { range: Some((0, 100)) };
        let t2 = Type::I32 { range: Some((50, 200)) };
        assert_eq!(t1.meet(&t2), Type::I32 { range: Some((50, 100)) });
    }

    #[test]
    fn test_overflow_proof_add() {
        let t1 = Type::I32 { range: Some((0, 100)) };
        let t2 = Type::I32 { range: Some((0, 100)) };
        assert!(t1.proves_no_overflow_add(&t2));

        let t3 = Type::I32 { range: Some((0, 2_000_000_000)) };
        let t4 = Type::I32 { range: Some((0, 2_000_000_000)) };
        assert!(!t3.proves_no_overflow_add(&t4));
    }

    #[test]
    fn test_overflow_proof_mul() {
        let t1 = Type::I32 { range: Some((0, 100)) };
        let t2 = Type::I32 { range: Some((0, 100)) };
        assert!(t1.proves_no_overflow_mul(&t2));

        let t3 = Type::I32 { range: Some((0, 50000)) };
        let t4 = Type::I32 { range: Some((0, 50000)) };
        assert!(!t3.proves_no_overflow_mul(&t4)); // 50000*50000 > i32::MAX
    }

    #[test]
    fn test_shape_union() {
        let t1 = Type::ShapeObject(1);
        let t2 = Type::ShapeObject(2);
        let union = t1.join(&t2);
        assert!(matches!(union, Type::ShapeUnion(v) if v.len() == 2));
    }

    #[test]
    fn test_shape_union_limit_4() {
        let mut union = Type::ShapeUnion(vec![1,2,3,4]);
        let t5 = Type::ShapeObject(5);
        let result = union.join(&t5);
        // Should not exceed 4, becomes conservative
        assert!(matches!(result, Type::ShapeUnion(v) if v.len() == 4));
    }

    #[test]
    fn test_subtype() {
        let t1 = Type::I32 { range: Some((10, 20)) };
        let t2 = Type::I32 { range: Some((0, 100)) };
        assert!(t1.is_subtype(&t2));
        assert!(!t2.is_subtype(&t1));
    }

    #[test]
    fn test_widen() {
        let t1 = Type::I32 { range: Some((0, 10)) };
        let t2 = Type::I32 { range: Some((0, 20)) };
        let widened = t1.widen(&t2);
        assert_eq!(widened, Type::I32 { range: None });
    }

    // --- Dynamic extension type tests (Part 2) ---

    #[test]
    fn test_is_dynamic() {
        assert!(Type::DynamicObject.is_dynamic());
        assert!(Type::DynamicFunction(Box::new(Type::JxValue)).is_dynamic());
        assert!(Type::ProxyObject(Box::new(Type::JxValue), Box::new(Type::JxValue)).is_dynamic());
        assert!(Type::WithScope(Box::new(Type::JxValue), Box::new(Type::JxValue)).is_dynamic());

        assert!(!Type::I32 { range: None }.is_dynamic());
        assert!(!Type::ShapeObject(1).is_dynamic());
        assert!(!Type::GenericObject.is_dynamic());
        assert!(!Type::JxValue.is_dynamic());
        assert!(!Type::Top.is_dynamic());
        assert!(!Type::Bot.is_dynamic());
    }

    #[test]
    fn test_is_proxy() {
        assert!(Type::ProxyObject(Box::new(Type::JxValue), Box::new(Type::JxValue)).is_proxy());
        assert!(!Type::DynamicObject.is_proxy());
        assert!(!Type::DynamicFunction(Box::new(Type::JxValue)).is_proxy());
        assert!(!Type::WithScope(Box::new(Type::JxValue), Box::new(Type::JxValue)).is_proxy());
        assert!(!Type::ShapeObject(1).is_proxy());
        assert!(!Type::JxValue.is_proxy());
    }

    #[test]
    fn test_proxy_join_same_type() {
        let h1 = Type::ShapeObject(1);
        let t1 = Type::ShapeObject(2);
        let h2 = Type::ShapeObject(3);
        let t2 = Type::ShapeObject(4);
        let p1 = Type::ProxyObject(Box::new(h1), Box::new(t1));
        let p2 = Type::ProxyObject(Box::new(h2), Box::new(t2));
        let joined = p1.join(&p2);
        let expected = Type::ProxyObject(
            Box::new(Type::ShapeUnion(vec![1, 3])),
            Box::new(Type::ShapeUnion(vec![2, 4])),
        );
        assert_eq!(joined, expected);
    }

    #[test]
    fn test_proxy_join_with_jxvalue() {
        let p = Type::ProxyObject(Box::new(Type::ShapeObject(1)), Box::new(Type::ShapeObject(2)));
        assert_eq!(p.join(&Type::JxValue), Type::JxValue);
        assert_eq!(Type::JxValue.join(&p), Type::JxValue);
    }

    #[test]
    fn test_proxy_join_with_bot_top() {
        let p = Type::ProxyObject(Box::new(Type::JxValue), Box::new(Type::JxValue));
        assert_eq!(p.join(&Type::Bot), p);
        assert_eq!(Type::Bot.join(&p), p);
        assert_eq!(p.join(&Type::Top), Type::Top);
        assert_eq!(Type::Top.join(&p), Type::Top);
    }

    #[test]
    fn test_proxy_cross_type_join() {
        let p = Type::ProxyObject(Box::new(Type::JxValue), Box::new(Type::JxValue));
        let d = Type::DynamicObject;
        // Different dynamic subtypes join to JxValue
        assert_eq!(p.join(&d), Type::JxValue);
        assert_eq!(d.join(&p), Type::JxValue);

        let df = Type::DynamicFunction(Box::new(Type::JxValue));
        assert_eq!(p.join(&df), Type::JxValue);
        assert_eq!(df.join(&p), Type::JxValue);

        let ws = Type::WithScope(Box::new(Type::JxValue), Box::new(Type::JxValue));
        assert_eq!(p.join(&ws), Type::JxValue);
        assert_eq!(ws.join(&p), Type::JxValue);

        // Dynamic type joined with existing object type = JxValue
        assert_eq!(d.join(&Type::ShapeObject(1)), Type::JxValue);
        assert_eq!(df.join(&Type::FunctionObject(FunctionTarget::Unknown)), Type::JxValue);
    }

    #[test]
    fn test_dynamic_object_join_meet() {
        assert_eq!(Type::DynamicObject.join(&Type::DynamicObject), Type::DynamicObject);
        assert_eq!(Type::DynamicObject.meet(&Type::DynamicObject), Type::DynamicObject);
        assert_eq!(Type::DynamicObject.join(&Type::Bot), Type::DynamicObject);
        assert_eq!(Type::DynamicObject.meet(&Type::Bot), Type::Bot);
        assert_eq!(Type::DynamicObject.join(&Type::Top), Type::Top);
        assert_eq!(Type::DynamicObject.meet(&Type::Top), Type::DynamicObject);
    }

    #[test]
    fn test_dynamic_function_join_meet() {
        let df1 = Type::DynamicFunction(Box::new(Type::I32 { range: Some((0, 10)) }));
        let df2 = Type::DynamicFunction(Box::new(Type::I32 { range: Some((5, 20)) }));
        let joined = df1.join(&df2);
        let expected = Type::DynamicFunction(Box::new(Type::I32 { range: Some((0, 20)) }));
        assert_eq!(joined, expected);

        let met = df1.meet(&df2);
        let expected_met = Type::DynamicFunction(Box::new(Type::I32 { range: Some((5, 10)) }));
        assert_eq!(met, expected_met);

        // Disjoint ranges meet to Bot
        let df3 = Type::DynamicFunction(Box::new(Type::I32 { range: Some((0, 5)) }));
        let df4 = Type::DynamicFunction(Box::new(Type::I32 { range: Some((10, 20)) }));
        assert_eq!(df3.meet(&df4), Type::Bot);
    }

    #[test]
    fn test_with_scope_join_meet() {
        let ws1 = Type::WithScope(Box::new(Type::ShapeObject(1)), Box::new(Type::JxValue));
        let ws2 = Type::WithScope(Box::new(Type::ShapeObject(2)), Box::new(Type::JxValue));
        let joined = ws1.join(&ws2);
        let expected = Type::WithScope(
            Box::new(Type::ShapeUnion(vec![1, 2])),
            Box::new(Type::JxValue),
        );
        assert_eq!(joined, expected);

        // Different shapes meet to Bot for the obj part
        assert_eq!(ws1.meet(&ws2), Type::Bot);

        // Same WithScope meets to itself
        assert_eq!(ws1.meet(&ws1), ws1);
    }

    #[test]
    fn test_jxvalue_meet_with_object_subtype() {
        // JxValue is the top of the object sub-lattice: JxValue ⊓ t = t for object subtypes
        assert_eq!(Type::JxValue.meet(&Type::ShapeObject(5)), Type::ShapeObject(5));
        assert_eq!(Type::ShapeObject(5).meet(&Type::JxValue), Type::ShapeObject(5));
        assert_eq!(Type::JxValue.meet(&Type::DynamicObject), Type::DynamicObject);
        assert_eq!(Type::DynamicObject.meet(&Type::JxValue), Type::DynamicObject);
        assert_eq!(Type::JxValue.meet(&Type::ProxyObject(Box::new(Type::JxValue), Box::new(Type::JxValue))),
                   Type::ProxyObject(Box::new(Type::JxValue), Box::new(Type::JxValue)));
        assert_eq!(Type::JxValue.meet(&Type::JxValue), Type::JxValue);

        // JxValue ⊓ scalar = Bot (scalars are not ≤ JxValue)
        assert_eq!(Type::JxValue.meet(&Type::I32 { range: None }), Type::Bot);
        assert_eq!(Type::I32 { range: None }.meet(&Type::JxValue), Type::Bot);
        assert_eq!(Type::JxValue.meet(&Type::Bool), Type::Bot);
    }

    #[test]
    fn test_subtype_with_dynamic_types() {
        // Dynamic types are subtypes of JxValue
        assert!(Type::DynamicObject.is_subtype(&Type::JxValue));
        assert!(Type::DynamicFunction(Box::new(Type::JxValue)).is_subtype(&Type::JxValue));
        assert!(Type::ProxyObject(Box::new(Type::JxValue), Box::new(Type::JxValue)).is_subtype(&Type::JxValue));
        assert!(Type::WithScope(Box::new(Type::JxValue), Box::new(Type::JxValue)).is_subtype(&Type::JxValue));

        // JxValue is not a subtype of dynamic types
        assert!(!Type::JxValue.is_subtype(&Type::DynamicObject));
        assert!(!Type::JxValue.is_subtype(&Type::DynamicFunction(Box::new(Type::JxValue))));

        // Reflexive
        assert!(Type::DynamicObject.is_subtype(&Type::DynamicObject));
        assert!(Type::ProxyObject(Box::new(Type::JxValue), Box::new(Type::JxValue)).is_subtype(
            &Type::ProxyObject(Box::new(Type::JxValue), Box::new(Type::JxValue))));
    }

    #[test]
    fn test_serde_round_trip_dynamic_types() {
        let types = vec![
            Type::DynamicObject,
            Type::DynamicFunction(Box::new(Type::I32 { range: Some((0, 100)) })),
            Type::ProxyObject(Box::new(Type::ShapeObject(1)), Box::new(Type::ShapeObject(2))),
            Type::WithScope(Box::new(Type::ShapeObject(1)), Box::new(Type::JxValue)),
            Type::I32 { range: Some((0, 100)) },
            Type::ShapeUnion(vec![1, 2, 3]),
            Type::Top,
            Type::Bot,
        ];
        for t in types {
            let encoded = bincode::serialize(&t).unwrap();
            let back: Type = bincode::deserialize(&encoded).unwrap();
            assert_eq!(t, back, "bincode round-trip failed for {:?}", t);
        }
    }
    #[test]
    fn test_meet_is_reflexive_for_unbounded_ranges() {
        // `I32 ⊓ I32` is `I32`, not ⊥. A non-reflexive meet made
        // `Type::is_subtype` false for a type against itself, so no range proof
        // could ever discharge.
        assert!(Type::I32 { range: None }.is_subtype(&Type::I32 { range: None }));
        assert!(Type::U32 { range: None }.is_subtype(&Type::U32 { range: None }));
        assert!(Type::I64 { range: None }.is_subtype(&Type::I64 { range: None }));
    }

    #[test]
    fn test_a_range_refinement_is_a_subtype_of_its_type() {
        // `I32[0,10] ⊓ I32` is `I32[0,10]`: a bounded range refines the
        // unbounded one rather than being incomparable with it.
        let narrow = Type::I32 { range: Some((0, 10)) };
        let wide = Type::I32 { range: None };
        assert!(narrow.is_subtype(&wide));
        assert!(!wide.is_subtype(&narrow));
        assert_eq!(narrow.meet(&wide), narrow);
        assert_eq!(wide.meet(&narrow), narrow);
        // Two overlapping ranges meet to their intersection.
        let a = Type::I32 { range: Some((0, 10)) };
        let b = Type::I32 { range: Some((5, 20)) };
        assert_eq!(a.meet(&b), Type::I32 { range: Some((5, 10)) });
        // Disjoint ranges meet to ⊥.
        let c = Type::I32 { range: Some((20, 30)) };
        assert_eq!(a.meet(&c), Type::Bot);
    }

    #[test]
    fn test_is_string_covers_the_three_representations() {
        assert!(Type::Latin1String.is_string());
        assert!(Type::UTF16String.is_string());
        assert!(Type::RopeString(vec![Type::Latin1String]).is_string());

        assert!(!Type::I32 { range: None }.is_string());
        assert!(!Type::F64.is_string());
        assert!(!Type::JxValue.is_string());
        assert!(!Type::ShapeObject(1).is_string());
    }

    #[test]
    fn test_concat_with_promotes_only_at_a_mixed_concat() {
        // Latin-1 + Latin-1 is the common case and stays one byte per char.
        assert_eq!(
            Type::Latin1String.concat_with(&Type::Latin1String),
            Some(Type::Latin1String)
        );
        assert_eq!(
            Type::UTF16String.concat_with(&Type::UTF16String),
            Some(Type::UTF16String)
        );
        // A provably-mixed concat promotes, because the result has to hold a
        // code unit the Latin-1 representation cannot express.
        assert_eq!(
            Type::Latin1String.concat_with(&Type::UTF16String),
            Some(Type::UTF16String)
        );
        assert_eq!(
            Type::UTF16String.concat_with(&Type::Latin1String),
            Some(Type::UTF16String)
        );
        // Anything that is not a pair of strings is the caller's signal to
        // coerce the other side first (or to reject).
        assert_eq!(Type::Latin1String.concat_with(&Type::I32 { range: None }), None);
        assert_eq!(Type::I32 { range: None }.concat_with(&Type::Latin1String), None);
        assert_eq!(Type::Latin1String.concat_with(&Type::JxValue), None);
    }

    #[test]
    fn test_join_does_not_promote_a_mixed_string_merge() {
        // A merge point cannot widen the value arriving on the Latin-1 edge,
        // so the conservative answer is the untyped one — which is exactly
        // why `concat_with` exists as a separate rule.
        assert_eq!(Type::Latin1String.join(&Type::UTF16String), Type::JxValue);
        assert_eq!(Type::Latin1String.join(&Type::Latin1String), Type::Latin1String);
    }

    #[test]
    fn test_float_refinements_are_subtypes_of_f64() {
        // `F64` is the top of the float sub-lattice (Part 2.1), so both
        // refinements sit below it. Without this a `TypeGuard` on a float
        // operand could never discharge.
        assert!(Type::OrderedF64.is_subtype(&Type::F64));
        assert!(Type::NonNaNNonNegZeroF64.is_subtype(&Type::F64));
        assert!(Type::NonNaNNonNegZeroF64.is_subtype(&Type::OrderedF64));
        assert!(!Type::OrderedF64.is_subtype(&Type::NonNaNNonNegZeroF64));
        assert_eq!(Type::OrderedF64.meet(&Type::F64), Type::OrderedF64);
        assert_eq!(Type::NonNaNNonNegZeroF64.meet(&Type::F64), Type::NonNaNNonNegZeroF64);
    }

    #[test]
    fn test_guard_word_packs_shape_and_flags() {
        // The header's low 32 bits: shape in the low half-word, flags in the
        // high one. `GuardShape` compares the shape half; the same word also
        // carries the element kind (INVARIANT 8).
        let w = GuardWord::new(17, 0);
        assert_eq!(w.shape_id(), 17);
        assert_eq!(w.flags(), 0);
        assert_eq!(w.bits(), 17);
        // A kind in the flags half-word survives the round trip.
        let arr = GuardWord::of_array(ElemKind::PackedDouble);
        assert_eq!(arr.shape_id(), 0);
        assert_eq!(arr.elem_kind(), ElemKind::PackedDouble);
        assert_eq!(GuardWord::from_header(arr.bits()), arr);
        // Two shapes never share a word, and neither does a shape with two
        // kinds — that is what makes one compare enough.
        assert_ne!(GuardWord::new(1, 0), GuardWord::new(2, 0));
        assert_ne!(GuardWord::of_array(ElemKind::PackedSmi), GuardWord::of_array(ElemKind::PackedObject));
    }
}
