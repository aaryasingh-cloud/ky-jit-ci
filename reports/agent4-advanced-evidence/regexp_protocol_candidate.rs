//! Staged extraction of reference observable RegExp flag and empty-match
//! protocols. All Get/ToBoolean/Set calls are owned by the backend.
const READS: [(&str, char, usize); 8] = [
    ("hasIndices", 'd', 0),
    ("global", 'g', 1),
    ("ignoreCase", 'i', 2),
    ("multiline", 'm', 3),
    ("dotAll", 's', 4),
    ("unicode", 'u', 5),
    ("sticky", 'y', 7),
    ("unicodeSets", 'v', 6),
];

#[derive(Default, Debug)]
pub struct FlagsGetter {
    next: usize,
    set: [bool; 8],
}
impl FlagsGetter {
    pub fn request(&self) -> Option<&'static str> {
        READS.get(self.next).map(|x| x.0)
    }
    pub fn accept(&mut self, truth: bool) -> Result<(), String> {
        let (_, _, slot) = READS
            .get(self.next)
            .ok_or("InternalError: flags getter already complete")?;
        self.set[*slot] = truth;
        self.next += 1;
        Ok(())
    }
    pub fn finish(self) -> Result<String, String> {
        if self.next != READS.len() {
            return Err("InternalError: incomplete flags getter".into());
        }
        Ok("dgimsuvy"
            .chars()
            .zip(self.set)
            .filter_map(|(c, b)| b.then_some(c))
            .collect())
    }
}
/// Reference adapter preserves exact error values and does not read ahead.
pub fn flags_with<E: From<String>>(
    mut get_bool: impl FnMut(&str) -> Result<bool, E>,
) -> Result<String, E> {
    let mut state = FlagsGetter::default();
    while let Some(key) = state.request() {
        state.accept(get_bool(key)?)?;
    }
    Ok(state.finish()?)
}
/// AdvanceStringIndex after ToLength. Do not clamp at end of input.
/// A valid JS ToLength result is <= 2^53-1.
pub fn advance_string_index(s: &[u16], index: u64, unicode: bool) -> Result<u64, String> {
    if index > 9_007_199_254_740_991 {
        return Err("InternalError: invalid ToLength input".into());
    }
    let paired = unicode
        && usize::try_from(index).ok().is_some_and(|i| {
            s.get(i).is_some_and(|x| (0xd800..=0xdbff).contains(x))
                && i.checked_add(1)
                    .and_then(|j| s.get(j))
                    .is_some_and(|x| (0xdc00..=0xdfff).contains(x))
        });
    Ok(index + if paired { 2 } else { 1 })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_and_output_have_different_orders() {
        let mut trace = Vec::new();
        let flags = flags_with::<String>(|k| {
            trace.push(k.to_owned());
            Ok(true)
        })
        .unwrap();
        assert_eq!(
            trace,
            [
                "hasIndices",
                "global",
                "ignoreCase",
                "multiline",
                "dotAll",
                "unicode",
                "sticky",
                "unicodeSets"
            ]
        );
        assert_eq!(flags, "dgimsuvy"); // getter permits both u and v on generic receiver
    }
    #[test]
    fn abrupt_completion_stops_exactly() {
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
        let mut trace = Vec::new();
        let r = flags_with::<E>(|k| {
            trace.push(k.to_owned());
            if k == "multiline" {
                Err(E::Guest(17))
            } else {
                Ok(true)
            }
        });
        assert_eq!(r, Err(E::Guest(17)));
        assert_eq!(trace, ["hasIndices", "global", "ignoreCase", "multiline"]);
    }
    #[test]
    fn suspend_and_resume() {
        let mut s = FlagsGetter::default();
        for (i, (key, _, _)) in READS.iter().enumerate() {
            assert_eq!(s.request(), Some(*key));
            assert_eq!(s.request(), Some(*key));
            s.accept(i % 2 == 0).unwrap();
        }
        assert_eq!(s.request(), None);
        assert!(s.accept(true).is_err());
        assert_eq!(s.finish().unwrap(), "disy");
        assert!(FlagsGetter::default().finish().is_err());
    }
    #[test]
    fn advance_units_not_scalar_indices() {
        let s = [0xd83d, 0xde00, 0xd800, 0x61, 0xdc00];
        for (i, u, expected) in [
            (0, true, 2),
            (0, false, 1),
            (1, true, 2),
            (2, true, 3),
            (4, true, 5),
            (5, true, 6),
        ] {
            assert_eq!(advance_string_index(&s, i, u).unwrap(), expected);
        }
        assert_eq!(
            advance_string_index(&s, 9_007_199_254_740_991, true).unwrap(),
            9_007_199_254_740_992
        );
    }
}
