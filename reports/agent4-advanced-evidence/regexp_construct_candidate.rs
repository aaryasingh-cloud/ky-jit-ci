//! Staged RegExp constructor orchestration. Native state contains no heap
//! references. The backend retains rooted values in the requested slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    GetMatch,
    GetConstructor,
    ReadNativeSource,
    ReadNativeFlags,
    GetSource,
    GetFlags,
    CopyPattern,
    CopyExplicitFlags,
    EmptyFlags,
    Allocate,
    ConvertPattern,
    ConvertFlags,
    CompileAndInitialize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reply {
    Done,
    IsRegExp(bool),
    SameConstructor(bool),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResultKind {
    ReturnPattern,
    ReturnAllocated,
}
#[derive(Debug)]
pub struct Constructor {
    is_new: bool,
    explicit_flags: bool,
    native_brand: bool,
    regexp_like: bool,
    next: Option<Step>,
    result: Option<ResultKind>,
    failed: bool,
}
impl Constructor {
    pub fn new(
        is_new: bool,
        explicit_flags: bool,
        pattern_object: bool,
        native_brand: bool,
    ) -> Self {
        let mut state = Self {
            is_new,
            explicit_flags,
            native_brand,
            regexp_like: false,
            next: None,
            result: None,
            failed: false,
        };
        state.next = Some(if pattern_object {
            Step::GetMatch
        } else {
            state.source_step()
        });
        state
    }
    fn source_step(&self) -> Step {
        if self.native_brand {
            Step::ReadNativeSource
        } else if self.regexp_like {
            Step::GetSource
        } else {
            Step::CopyPattern
        }
    }
    fn flags_step(&self) -> Step {
        if self.explicit_flags {
            Step::CopyExplicitFlags
        } else if self.native_brand {
            Step::ReadNativeFlags
        } else if self.regexp_like {
            Step::GetFlags
        } else {
            Step::EmptyFlags
        }
    }
    pub fn request(&self) -> Option<Step> {
        self.next
    }
    /// GetMatch returns the full IsRegExp decision: undefined falls back to
    /// internal brand, other values go through canonical ToBoolean.
    /// Allocate includes observable newTarget.prototype lookup and realm
    /// selection. It must happen before either ToString conversion.
    pub fn accept(&mut self, reply: Reply) -> Result<(), String> {
        use Step::*;
        let next = match (self.next, reply) {
            (Some(GetMatch), Reply::IsRegExp(v)) => {
                self.regexp_like = v;
                Some(if v && !self.is_new && !self.explicit_flags {
                    GetConstructor
                } else {
                    self.source_step()
                })
            }
            (Some(GetConstructor), Reply::SameConstructor(true)) => {
                self.result = Some(ResultKind::ReturnPattern);
                None
            }
            (Some(GetConstructor), Reply::SameConstructor(false)) => Some(self.source_step()),
            (Some(ReadNativeSource | GetSource | CopyPattern), Reply::Done) => {
                Some(self.flags_step())
            }
            (Some(ReadNativeFlags | GetFlags | CopyExplicitFlags | EmptyFlags), Reply::Done) => {
                Some(Allocate)
            }
            (Some(Allocate), Reply::Done) => Some(ConvertPattern),
            (Some(ConvertPattern), Reply::Done) => Some(ConvertFlags),
            (Some(ConvertFlags), Reply::Done) => Some(CompileAndInitialize),
            (Some(CompileAndInitialize), Reply::Done) => {
                self.result = Some(ResultKind::ReturnAllocated);
                None
            }
            _ => {
                self.next = None;
                self.failed = true;
                return Err("InternalError: invalid RegExp constructor continuation".into());
            }
        };
        self.next = next;
        Ok(())
    }
    pub fn finish(self) -> Result<ResultKind, String> {
        if self.failed || self.next.is_some() {
            return Err("InternalError: incomplete RegExp constructor".into());
        }
        self.result
            .ok_or_else(|| "InternalError: missing RegExp constructor result".into())
    }
}
/// A synchronous reference adapter can use the exact same progression.
/// Guest errors are preserved rather than recategorized.
pub fn run<E: From<String>>(
    mut op: Constructor,
    mut step: impl FnMut(Step) -> Result<Reply, E>,
) -> Result<ResultKind, E> {
    while let Some(request) = op.request() {
        op.accept(step(request)?)?;
    }
    Ok(op.finish()?)
}
#[cfg(test)]
mod tests {
    use super::*;
    use Step::*;
    fn trace(op: Constructor, matched: bool, same: bool) -> (ResultKind, Vec<Step>) {
        let mut t = Vec::new();
        let r = run::<String>(op, |s| {
            t.push(s);
            Ok(match s {
                GetMatch => Reply::IsRegExp(matched),
                GetConstructor => Reply::SameConstructor(same),
                _ => Reply::Done,
            })
        })
        .unwrap();
        (r, t)
    }
    #[test]
    fn identity_and_explicit_flags() {
        let (r, t) = trace(Constructor::new(false, false, true, true), true, true);
        assert_eq!(r, ResultKind::ReturnPattern);
        assert_eq!(t, [GetMatch, GetConstructor]);
        let (_, t) = trace(Constructor::new(false, true, true, true), true, true);
        assert_eq!(
            t,
            [
                GetMatch,
                ReadNativeSource,
                CopyExplicitFlags,
                Allocate,
                ConvertPattern,
                ConvertFlags,
                CompileAndInitialize
            ]
        );
    }
    #[test]
    fn regexp_like_gets_precede_conversion() {
        let (_, t) = trace(Constructor::new(true, false, true, false), true, false);
        assert_eq!(
            t,
            [
                GetMatch,
                GetSource,
                GetFlags,
                Allocate,
                ConvertPattern,
                ConvertFlags,
                CompileAndInitialize
            ]
        );
    }
    #[test]
    fn real_regexp_slots_even_match_false() {
        let (_, t) = trace(Constructor::new(false, false, true, true), false, false);
        assert_eq!(
            t,
            [
                GetMatch,
                ReadNativeSource,
                ReadNativeFlags,
                Allocate,
                ConvertPattern,
                ConvertFlags,
                CompileAndInitialize
            ]
        );
    }
    #[test]
    fn primitive_and_plain_object() {
        let (_, t) = trace(Constructor::new(true, false, false, false), false, false);
        assert_eq!(
            t,
            [
                CopyPattern,
                EmptyFlags,
                Allocate,
                ConvertPattern,
                ConvertFlags,
                CompileAndInitialize
            ]
        );
        let (_, t) = trace(Constructor::new(false, false, true, false), false, false);
        assert_eq!(
            t,
            [
                GetMatch,
                CopyPattern,
                EmptyFlags,
                Allocate,
                ConvertPattern,
                ConvertFlags,
                CompileAndInitialize
            ]
        );
    }
    #[test]
    fn original_exception_stops_steps() {
        #[derive(Debug, PartialEq)]
        enum E {
            Guest(u64),
            Internal(String),
        }
        impl From<String> for E {
            fn from(s: String) -> Self {
                Self::Internal(s)
            }
        }
        let mut t = Vec::new();
        let result = run::<E>(Constructor::new(true, false, true, false), |s| {
            t.push(s);
            match s {
                GetMatch => Ok(Reply::IsRegExp(true)),
                GetFlags => Err(E::Guest(99)),
                _ => Ok(Reply::Done),
            }
        });
        assert_eq!(result, Err(E::Guest(99)));
        assert_eq!(t, [GetMatch, GetSource, GetFlags]);
    }
    #[test]
    fn wrong_reply_cannot_complete() {
        let mut op = Constructor::new(false, false, true, false);
        assert_eq!(op.request(), Some(GetMatch));
        assert_eq!(op.request(), Some(GetMatch));
        assert!(op.accept(Reply::Done).is_err());
        assert!(op.finish().is_err());
    }
}
