// Uniform trailer walk — BASELINE.md C3 (Package Format) + F2/C4.
//
// Two optional, self-describing sections ride *beside* an artifact's base
// container rather than inside it:
//
// * **JXSM** — the C3/P9 summaries section
//   ([`crate::artifact::format::summaries`]).
// * **JXGM** — the F2/C4 GC stack map section
//   ([`crate::artifact::format::jxgm`], the one path that names the container
//   in every configuration this crate compiles in: it resolves to the LLVM
//   codec when `llvm-backend` is on, to Cranelift's when only that feature
//   is, and refuses when neither is).
//
// Both are framed `magic(4) | version(4) | body_len(8)`, and both are
// appended by whoever *finishes* the container — the packager, or a backend
// emitter attaching image-side data after the manifest has already been
// signed. Because two independent producers append to the same container, a
// decoder cannot assume which one is outermost, or that either is present at
// all. A decoder that hard-codes "the last 16 bytes are the summaries
// trailer" reads an LLVM-produced `.jxma` as a corrupt one, which is exactly
// the interop failure this module exists to end.
//
// # The rule
//
// **Walk in from the end, split off one recognized trailer at a time, and
// refuse anything else.** Concretely:
//
// 1. *Trailer form* (`body | magic | version | body_len`) is located from the
//    end of the container, so the walk peels it off and repeats on what is
//    left. Either kind may be outermost; each kind is collected at most once.
// 2. *Section form* (`magic | version | body_len | body`) can only begin
//    where a base container with a length word of its own ends, so it is
//    scanned forward from that known boundary and must stop exactly where the
//    trailer walk stopped.
// 3. Anything left over — an unknown magic, a stale version, a body that runs
//    past the container or into the base, a duplicated section, a single byte
//    of trailing garbage — is a refusal, never a guess.
//
// # What the walk does not do
//
// It does not decode a section body. Each section keeps its own fail-closed
// rules — the summaries section's canonical re-encode check, the GC section's
// hash and coverage checks — and [`split_artifact_trailers`] hands the located
// bytes to exactly those rules, so a container is never accepted on framing
// alone.
//
// # The base is byte-recoverable
//
// `base_len` is the length of the bytes that precede the first section, and
// the signature a container carries covers the base only: both producers
// append *after* signing, so `signed_message` never sees a trailer byte. A
// loader therefore verifies the MAC over `&bytes[..base_len]` and reads its
// own body from that same prefix, which is why an old decoder still reads an
// old container and a new one reads both.

use crate::artifact::format::summaries::{self, ArtifactSummaries};
use crate::artifact::format::jxgm::{
    self, decode_gc_stack_map_section, split_gc_stack_map_trailer, GcStackMapSection,
};

/// `magic(4) | version(4) | body_len(8)`, before or after the body depending
/// on the attachment form. One length, both forms.
pub const TRAILER_HEADER_LEN: usize = 16;

/// The sections this build knows how to find beside a base container.
///
/// The list is closed on purpose: a magic that is not in it is not a section
/// this build can read, and a container carrying one is refused rather than
/// skimmed for the parts that happen to be recognizable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrailerKind {
    /// JXSM: the C3/P9 summaries section.
    Summaries,
    /// JXGM: the F2/C4 GC stack map section.
    GcStackMaps,
}

impl TrailerKind {
    /// Every recognized kind, in a fixed order so error messages and the
    /// duplicate check do not depend on iteration order.
    pub const ALL: [TrailerKind; 2] = [TrailerKind::Summaries, TrailerKind::GcStackMaps];

    /// The section's magic, taken from the section itself rather than spelled
    /// out again here: a second copy is a second thing to keep in step.
    pub fn magic(self) -> [u8; 4] {
        match self {
            TrailerKind::Summaries => summaries::SUMMARIES_SECTION_MAGIC,
            TrailerKind::GcStackMaps => jxgm::GC_STACK_MAP_SECTION_MAGIC,
        }
    }

    /// The only version this build decodes. An artifact written by version
    /// *n* is never read as version *n+1*.
    pub fn version(self) -> u32 {
        match self {
            TrailerKind::Summaries => summaries::SUMMARIES_SECTION_VERSION,
            TrailerKind::GcStackMaps => jxgm::GC_STACK_MAP_SECTION_VERSION,
        }
    }

    /// A stable name for diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            TrailerKind::Summaries => "summaries",
            TrailerKind::GcStackMaps => "GC stack map",
        }
    }

    /// Which recognized kind, if any, `bytes` starts with.
    pub fn from_magic(bytes: &[u8]) -> Option<TrailerKind> {
        if bytes.len() < 4 {
            return None;
        }
        TrailerKind::ALL
            .into_iter()
            .find(|kind| kind.magic() == bytes[..4])
    }

    /// Index into the fixed-size "already seen" set.
    fn slot(self) -> usize {
        match self {
            TrailerKind::Summaries => 0,
            TrailerKind::GcStackMaps => 1,
        }
    }
}

/// How a located section is attached to its container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrailerForm {
    /// `magic | version | body_len | body`, beginning at a known base
    /// boundary. What [`summaries::append_section`] writes after a container
    /// that already carries its own length word.
    Section,
    /// `body | magic | version | body_len`, ending at the end of the
    /// container. What [`summaries::append_trailer`] and
    /// [`jxgm::append_gc_stack_map_trailer`] write
    /// after a bare body with no length word of its own.
    Trailer,
}

/// One section the walk found, as a location rather than as decoded data.
///
/// The body is *not* decoded here: [`split_artifact_trailers`] hands these
/// bytes to the section's own strict decoder, so framing and content rules
/// stay separate and neither is weakened by the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocatedTrailer {
    /// Which section this is.
    pub kind: TrailerKind,
    /// How it is attached.
    pub form: TrailerForm,
    /// Offset of the body: after the 16-byte header in [`TrailerForm::Section`],
    /// before the 16-byte trailer in [`TrailerForm::Trailer`].
    pub body_start: usize,
    /// Length of the body, excluding the 16-byte frame.
    pub body_len: usize,
}

/// The result of a walk: where the base container ends, and what rides beside
/// it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrailerWalk {
    /// Length of the bytes that precede the first section. A caller decodes
    /// its own body from `&bytes[..base_len]` and never has to rely on a
    /// decoder tolerating trailing bytes.
    pub base_len: usize,
    /// The sections found, outermost (last appended) first.
    pub trailers: Vec<LocatedTrailer>,
}

impl TrailerWalk {
    /// Whether `kind` was found.
    pub fn has(&self, kind: TrailerKind) -> bool {
        self.trailers.iter().any(|t| t.kind == kind)
    }

    /// The located trailer for `kind`, if present.
    pub fn find(&self, kind: TrailerKind) -> Option<&LocatedTrailer> {
        self.trailers.iter().find(|t| t.kind == kind)
    }

    /// The sections in container order — base first, outermost last.
    pub fn order(&self) -> Vec<TrailerKind> {
        self.trailers.iter().map(|t| t.kind).collect()
    }
}

/// Read a trailer frame at `bytes[end - 16..end]` and validate it.
///
/// Returns the kind and the body length. Every refusal here is a refusal of
/// the whole container: a frame that does not name a section this build reads,
/// at the version it reads, with a body that fits, is not a frame at all.
fn read_trailer_frame(bytes: &[u8], end: usize) -> Result<Option<(TrailerKind, usize)>, String> {
    if end < TRAILER_HEADER_LEN {
        return Ok(None);
    }
    let frame = &bytes[end - TRAILER_HEADER_LEN..end];
    let Some(kind) = TrailerKind::from_magic(&frame[0..4]) else {
        return Ok(None);
    };
    let version = u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
    if version != kind.version() {
        return Err(format!(
            "{} section version mismatch: got {version}, expected {}",
            kind.name(),
            kind.version()
        ));
    }
    let body_len = u64::from_le_bytes([
        frame[8], frame[9], frame[10], frame[11], frame[12], frame[13], frame[14], frame[15],
    ]) as usize;
    let total = body_len
        .checked_add(TRAILER_HEADER_LEN)
        .ok_or_else(|| format!("{} section length overflow", kind.name()))?;
    if total > end {
        return Err(format!("{} section body out of bounds", kind.name()));
    }
    Ok(Some((kind, body_len)))
}

/// Walk the sections that ride beside a base container.
///
/// `base_end` is the exact end of the base container when the container
/// carries a length word of its own (`Some`), and `None` when it is a bare
/// body whose end is only knowable by decoding it. With `Some`, the walk is
/// exhaustive: every byte after the base must belong to a recognized section,
/// so trailing garbage is a refusal. With `None`, an unrecognized magic at the
/// end is simply the base's own last bytes — which is how every container
/// written before sections existed decodes.
pub fn walk_trailers(bytes: &[u8], base_end: Option<usize>) -> Result<TrailerWalk, String> {
    let mut trailers: Vec<LocatedTrailer> = Vec::new();
    let mut seen = [false; TrailerKind::ALL.len()];

    // A base boundary past the end of the container is not a boundary at all:
    // the caller is describing a container that was truncated, and the honest
    // answer is a refusal rather than a walk that starts somewhere that does
    // not exist.
    if let Some(base) = base_end {
        if base > bytes.len() {
            return Err(format!(
                "base container ends at {base}, past the {} bytes present",
                bytes.len()
            ));
        }
    }

    // 1. Trailer form, peeled off the end. Either kind may be outermost, so
    //    the loop repeats until the bytes that are left do not end in a
    //    recognized frame. What comes off the end comes off outermost first,
    //    so the collected list is reversed into container order below.
    let mut end = bytes.len();
    let mut from_the_end: Vec<LocatedTrailer> = Vec::new();
    while let Some((kind, body_len)) = read_trailer_frame(bytes, end)? {
        if seen[kind.slot()] {
            return Err(format!("duplicate {} section trailer", kind.name()));
        }
        let body_start = end - TRAILER_HEADER_LEN - body_len;
        if let Some(base) = base_end {
            if body_start < base {
                return Err(format!(
                    "{} section body overlaps the base container",
                    kind.name()
                ));
            }
        }
        seen[kind.slot()] = true;
        from_the_end.push(LocatedTrailer {
            kind,
            form: TrailerForm::Trailer,
            body_start,
            body_len,
        });
        end = body_start;
    }
    from_the_end.reverse();

    // 2. Section form, scanned forward from a known base boundary. A section
    //    in this form has no length word at the end of the container, so the
    //    only place it can start is where the base ends — and the only place
    //    it can stop is where the trailer walk stopped.
    if let Some(base) = base_end {
        let mut pos = base;
        while pos + TRAILER_HEADER_LEN <= end {
            let Some(kind) = TrailerKind::from_magic(&bytes[pos..pos + 4]) else {
                break;
            };
            if seen[kind.slot()] {
                return Err(format!("duplicate {} section", kind.name()));
            }
            let frame = &bytes[pos..pos + TRAILER_HEADER_LEN];
            let version = u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
            if version != kind.version() {
                return Err(format!(
                    "{} section version mismatch: got {version}, expected {}",
                    kind.name(),
                    kind.version()
                ));
            }
            let body_len = u64::from_le_bytes([
                frame[8], frame[9], frame[10], frame[11], frame[12], frame[13], frame[14], frame[15],
            ]) as usize;
            let section_end = pos
                .checked_add(TRAILER_HEADER_LEN)
                .and_then(|v| v.checked_add(body_len))
                .ok_or_else(|| format!("{} section length overflow", kind.name()))?;
            if section_end > end {
                return Err(format!("{} section body out of bounds", kind.name()));
            }
            seen[kind.slot()] = true;
            trailers.push(LocatedTrailer {
                kind,
                form: TrailerForm::Section,
                body_start: pos + TRAILER_HEADER_LEN,
                body_len,
            });
            pos = section_end;
        }
        // `end` is where the trailer walk stopped, so `pos` must land exactly
        // there: anything short of it is a gap, and anything past it is a base
        // boundary that was never real.
        if pos < end {
            return Err(format!(
                "trailing bytes after the base container: {} unread",
                end - pos
            ));
        }
        // Container order: what the forward scan found, then what came off the
        // end, which by definition sits outside everything the scan saw.
        let mut ordered = trailers;
        ordered.extend_from_slice(&from_the_end);
        trailers = ordered;
    } else {
        trailers = from_the_end;
    }

    Ok(TrailerWalk {
        base_len: base_end.unwrap_or(end),
        trailers,
    })
}

/// The sections an artifact container carries, decoded.
///
/// This is the decode API: the base length, the summaries section when there
/// is one, the GC stack map section when there is one, and the order they were
/// found in. `None` for a section means the container does not carry it, which
/// is how every container written before that section existed decodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactTrailers {
    /// Length of the base container: everything before the first section.
    pub base_len: usize,
    /// The JXSM summaries section, when present.
    pub summaries: Option<ArtifactSummaries>,
    /// The JXGM GC stack map section, when present.
    pub gc_stack_maps: Option<GcStackMapSection>,
    /// The sections in container order — base first, outermost last.
    pub order: Vec<TrailerKind>,
}

/// Walk `bytes` and decode every section it carries.
///
/// `base_end` is the exact end of the base container when it has a length word
/// of its own, and `None` otherwise. Each located section is handed to its own
/// strict decoder, so a container is accepted only when its framing *and* its
/// contents both check out.
pub fn split_artifact_trailers(
    bytes: &[u8],
    base_end: Option<usize>,
) -> Result<ArtifactTrailers, String> {
    let walk = walk_trailers(bytes, base_end)?;
    let mut out = ArtifactTrailers {
        base_len: walk.base_len,
        summaries: None,
        gc_stack_maps: None,
        order: walk.order(),
    };
    for located in &walk.trailers {
        // The slice handed to a section's own splitter is exactly that
        // section, and nothing else: its body plus its own 16-byte frame in
        // whichever form it was written. The splitter re-checks the magic,
        // the version, the bound and the body, so the walk's framing work
        // cannot be used to smuggle in a section that does not decode exactly.
        match located.kind {
            TrailerKind::Summaries => {
                let section = match located.form {
                    TrailerForm::Trailer => {
                        let framed = &bytes[located.body_start
                            ..located.body_start + located.body_len + TRAILER_HEADER_LEN];
                        let (base_len, section) = summaries::split_trailer(framed)?;
                        debug_assert_eq!(base_len, 0, "the slice is exactly one section");
                        section
                    }
                    TrailerForm::Section => Some(summaries::decode_section(
                        &bytes[located.body_start - TRAILER_HEADER_LEN
                            ..located.body_start + located.body_len],
                    )?),
                };
                out.summaries = Some(section.ok_or_else(|| {
                    "summaries section trailer did not yield a section".to_string()
                })?);
            }
            TrailerKind::GcStackMaps => {
                let section = match located.form {
                    TrailerForm::Trailer => {
                        let framed = &bytes[located.body_start
                            ..located.body_start + located.body_len + TRAILER_HEADER_LEN];
                        let (base_len, section) = split_gc_stack_map_trailer(framed)?;
                        debug_assert_eq!(base_len, 0, "the slice is exactly one section");
                        section
                    }
                    TrailerForm::Section => Some(decode_gc_stack_map_section(
                        &bytes[located.body_start - TRAILER_HEADER_LEN
                            ..located.body_start + located.body_len],
                    )?),
                };
                out.gc_stack_maps = Some(section.ok_or_else(|| {
                    "GC stack map section trailer did not yield a section".to_string()
                })?);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    // A VM-only build (`--no-default-features`, the CI `unit` configuration)
    // deliberately has no JXGM codec — `jxgm`'s fail-closed stub refuses every
    // encode and decode — while a native build has one. The walk cases below
    // therefore frame their sections by hand where they can (the walk never
    // decodes a body), and the one case that really *decodes* is compiled only
    // where a codec exists. `no_codec_refuses_a_gc_section` covers the other
    // side: a container this build cannot decode must be refused, never
    // skimmed.

    /// A summaries section in trailer form, as `Package::encode` writes it.
    fn summaries_trailer() -> Vec<u8> {
        let section = ArtifactSummaries::default();
        let mut out = Vec::new();
        summaries::append_trailer(&mut out, &section);
        out
    }

    /// A GC stack map section in trailer form (`body | magic | version |
    /// body_len`), as the artifact emitters write it.
    ///
    /// With a native backend the real encoder produces the bytes, so the walk
    /// is tested against what `jxgm` actually writes. A VM-only build has no
    /// codec by design (`jxgm`'s fail-closed stub refuses to encode), so the
    /// same frame is hand-written around an empty body: the walk never
    /// decodes a body, and the frame layout is the one `jxgm` pins in its own
    /// tests. That keeps the framing cases covered in *both* configurations
    /// instead of skipping them where the CI `unit` job runs.
    fn gc_trailer() -> Vec<u8> {
        #[cfg(any(feature = "llvm-backend", feature = "cranelift-backend"))]
        let out = {
            let section = GcStackMapSection {
                version: jxgm::GC_STACK_MAP_SECTION_VERSION,
                func_id: 7,
                frame_size: 32,
                offset_kind: jxgm::GC_SITE_LOGICAL,
                records: vec![jxgm::GcStackMapRecord {
                    safepoint_id: 3,
                    instruction_offset: 1,
                    live_gc_refs: vec![jxgm::GcStackMapLocation {
                        value_id: 1,
                        kind: jxgm::LOC_KIND_STACK,
                        reg_or_const: 0,
                        offset: 8,
                    }],
                    live_values: Vec::new(),
                    record_hash: [0; 32],
                }],
                section_hash: [0; 32],
            };
            let mut out = Vec::new();
            jxgm::append_gc_stack_map_trailer(&mut out, &section)
                .expect("a hand-built section encodes");
            out
        };
        #[cfg(not(any(feature = "llvm-backend", feature = "cranelift-backend")))]
        let out = {
            let mut out = Vec::new();
            out.extend_from_slice(&jxgm::GC_STACK_MAP_SECTION_MAGIC);
            out.extend_from_slice(&jxgm::GC_STACK_MAP_SECTION_VERSION.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
            out
        };
        out
    }

    /// `magic | version | body_len | body` — the *section* form of the same
    /// frame, hand-written for the same reason, around a short placeholder
    /// body so the section cannot be mistaken for a trailer when the walk
    /// peels frames off the end.
    fn gc_section() -> Vec<u8> {
        const BODY: [u8; 4] = *b"jxgc";
        let mut out = Vec::new();
        out.extend_from_slice(&jxgm::GC_STACK_MAP_SECTION_MAGIC);
        out.extend_from_slice(&jxgm::GC_STACK_MAP_SECTION_VERSION.to_le_bytes());
        out.extend_from_slice(&(BODY.len() as u64).to_le_bytes());
        out.extend_from_slice(&BODY);
        out
    }

    #[cfg(not(any(feature = "llvm-backend", feature = "cranelift-backend")))]
    #[test]
    fn no_codec_refuses_a_gc_section() {
        // `base | JXGM | version | body_len | body`, hand-framed: the walk
        // locates the section, then `decode_gc_stack_map_section` refuses
        // because this build has no codec.
        let mut container = b"base".to_vec();
        container.extend_from_slice(&jxgm::GC_STACK_MAP_SECTION_MAGIC);
        container.extend_from_slice(&jxgm::GC_STACK_MAP_SECTION_VERSION.to_le_bytes());
        container.extend_from_slice(&0u64.to_le_bytes());
        let err = split_artifact_trailers(&container, Some(4))
            .expect_err("a section this build cannot decode is a refusal");
        assert!(err.contains("no JXGM codec"), "got: {err}");
    }

    #[test]
    fn a_bare_container_walks_to_itself() {
        let base = b"just a base container, no sections at all";
        let walk = walk_trailers(base, None).expect("no magic means no section");
        assert_eq!(walk.base_len, base.len());
        assert!(walk.trailers.is_empty());
        assert!(walk.order().is_empty());
    }

    #[test]
    fn a_container_shorter_than_a_frame_walks_to_itself() {
        let walk = walk_trailers(b"abc", None).expect("too short to hold a frame");
        assert_eq!(walk.base_len, 3);
        assert!(walk.trailers.is_empty());
    }

    #[test]
    fn each_section_alone_is_found() {
        for (kind, bytes) in [
            (TrailerKind::Summaries, summaries_trailer()),
            (TrailerKind::GcStackMaps, gc_trailer()),
        ] {
            let mut container = b"base".to_vec();
            container.extend_from_slice(&bytes);
            let walk = walk_trailers(&container, None).expect("walks");
            assert_eq!(walk.base_len, 4, "{kind:?}");
            assert_eq!(walk.order(), vec![kind], "{kind:?}");
            let found = walk.find(kind).expect("located");
            assert_eq!(found.form, TrailerForm::Trailer);
            assert_eq!(found.body_start, 4);
            assert_eq!(found.body_len, bytes.len() - TRAILER_HEADER_LEN);
        }
    }


    #[test]
    fn both_sections_are_found_in_either_order() {
        let sm = summaries_trailer();
        let gm = gc_trailer();
        for (first, second, label) in [
            (TrailerKind::Summaries, TrailerKind::GcStackMaps, "summaries then GC"),
            (TrailerKind::GcStackMaps, TrailerKind::Summaries, "GC then summaries"),
        ] {
            let mut container = b"base".to_vec();
            container.extend_from_slice(if first == TrailerKind::Summaries { &sm } else { &gm });
            container.extend_from_slice(if second == TrailerKind::Summaries { &sm } else { &gm });
            let walk = walk_trailers(&container, None).expect("walks");
            assert_eq!(walk.base_len, 4, "{label}");
            // Outermost first: the last thing appended is split off first.
            assert_eq!(walk.order(), vec![first, second], "{label}");
            assert!(walk.has(first) && walk.has(second), "{label}");
        }
    }

    #[test]
    fn a_section_form_section_is_found_at_a_known_base_boundary() {
        let mut container = b"base".to_vec();
        summaries::append_section(&mut container, &ArtifactSummaries::default());
        let walk = walk_trailers(&container, Some(4)).expect("walks");
        assert_eq!(walk.base_len, 4);
        assert_eq!(walk.order(), vec![TrailerKind::Summaries]);
        assert_eq!(
            walk.find(TrailerKind::Summaries).expect("located").form,
            TrailerForm::Section
        );
    }

    #[test]
    fn a_section_form_section_and_a_trailer_form_section_coexist() {
        // Exactly the layout the artifact emitters write: the packager's
        // summaries section, then the backend's GC trailer appended after the
        // manifest was signed.
        let mut container = b"base".to_vec();
        summaries::append_section(&mut container, &ArtifactSummaries::default());
        container.extend_from_slice(&gc_trailer());
        let walk = walk_trailers(&container, Some(4)).expect("walks");
        assert_eq!(walk.base_len, 4);
        assert_eq!(
            walk.order(),
            vec![TrailerKind::Summaries, TrailerKind::GcStackMaps]
        );
    }

    #[test]
    fn two_section_form_sections_are_both_found() {
        let mut container = b"base".to_vec();
        summaries::append_section(&mut container, &ArtifactSummaries::default());
        // The GC section in *section* form, hand-framed so the case runs in
        // a VM-only build too: the walk locates frames and never decodes a
        // body.
        container.extend_from_slice(&gc_section());
        let walk = walk_trailers(&container, Some(4)).expect("walks");
        assert_eq!(walk.base_len, 4);
        assert_eq!(
            walk.order(),
            vec![TrailerKind::Summaries, TrailerKind::GcStackMaps]
        );
        // Both really are in section form, which is what this case is about.
        for kind in [TrailerKind::Summaries, TrailerKind::GcStackMaps] {
            let found = walk.find(kind).expect("located");
            assert_eq!(found.form, TrailerForm::Section, "{kind:?}");
        }
    }

    #[test]
    fn a_duplicate_section_is_refused_in_either_form() {
        let sm = summaries_trailer();
        let mut twice = b"base".to_vec();
        twice.extend_from_slice(&sm);
        twice.extend_from_slice(&sm);
        let err = walk_trailers(&twice, None).expect_err("two of a kind is a refusal");
        assert!(err.contains("duplicate"), "got: {err}");

        // Section form plus trailer form of the same section is the same
        // duplication wearing a different hat.
        let mut mixed = b"base".to_vec();
        summaries::append_section(&mut mixed, &ArtifactSummaries::default());
        mixed.extend_from_slice(&sm);
        let err = walk_trailers(&mixed, Some(4)).expect_err("still a duplicate");
        assert!(err.contains("duplicate"), "got: {err}");
    }

    #[test]
    fn a_stale_version_is_refused() {
        let mut container = b"base".to_vec();
        container.extend_from_slice(&summaries_trailer());
        let last = container.len() - TRAILER_HEADER_LEN;
        container[last + 4] = 99;
        let err = walk_trailers(&container, None).expect_err("a stale version is a refusal");
        assert!(err.contains("version"), "got: {err}");
    }

    #[test]
    fn an_over_long_body_is_refused() {
        let mut container = b"base".to_vec();
        container.extend_from_slice(&summaries_trailer());
        let last = container.len() - TRAILER_HEADER_LEN;
        // A high byte of the u64 length: raising a low one would only shorten
        // the body, and a shortened body is a different refusal.
        container[last + 15] = 0x7f;
        let err = walk_trailers(&container, None).expect_err("an over-long body is a refusal");
        assert!(err.contains("out of bounds"), "got: {err}");
    }

    #[test]
    fn a_body_that_reaches_into_the_base_is_refused() {
        let mut container = b"base".to_vec();
        container.extend_from_slice(&summaries_trailer());
        let last = container.len() - TRAILER_HEADER_LEN;
        // Claim a body four bytes longer than the base that precedes it.
        let body_len = u64::from_le_bytes([
            container[last + 8], container[last + 9], container[last + 10], container[last + 11],
            container[last + 12], container[last + 13], container[last + 14], container[last + 15],
        ]);
        let longer = (body_len + 4).to_le_bytes();
        container[last + 8..last + 16].copy_from_slice(&longer);
        let err = walk_trailers(&container, Some(4)).expect_err("overlap is a refusal");
        assert!(err.contains("overlaps"), "got: {err}");
    }

    #[test]
    fn an_unknown_magic_at_a_known_boundary_is_trailing_garbage() {
        let mut container = b"base".to_vec();
        container.extend_from_slice(b"XXXXgarbage");
        let err = walk_trailers(&container, Some(4)).expect_err("garbage is a refusal");
        assert!(err.contains("trailing bytes"), "got: {err}");
    }

    #[test]
    fn a_short_gap_at_a_known_boundary_is_trailing_garbage() {
        let mut container = b"base".to_vec();
        container.extend_from_slice(b"ab");
        let err = walk_trailers(&container, Some(4)).expect_err("a gap is a refusal");
        assert!(err.contains("trailing bytes"), "got: {err}");
    }

    #[test]
    fn a_truncated_base_at_a_known_boundary_is_refused() {
        let container = b"base".to_vec();
        let err = walk_trailers(&container, Some(9)).expect_err("the base cannot be short");
        assert!(err.contains("past the"), "got: {err}");
    }

    #[test]
    fn an_unknown_magic_without_a_known_boundary_is_the_base_itself() {
        // A bare body has no length word, so its last bytes are its own: an
        // unrecognized magic there is not a damaged section, it is the base.
        let mut container = b"base".to_vec();
        container.extend_from_slice(b"ZZZZ");
        let walk = walk_trailers(&container, None).expect("no magic means no section");
        assert_eq!(walk.base_len, container.len());
        assert!(walk.trailers.is_empty());
    }

    #[cfg(any(feature = "llvm-backend", feature = "cranelift-backend"))]
    #[test]
    fn the_decoded_sections_are_the_sections_that_were_written() {
        let mut container = b"base".to_vec();
        summaries::append_section(&mut container, &ArtifactSummaries::default());
        let gc = gc_trailer();
        container.extend_from_slice(&gc);
        let trailers = split_artifact_trailers(&container, Some(4)).expect("decodes");
        assert_eq!(trailers.base_len, 4);
        assert_eq!(trailers.summaries, Some(ArtifactSummaries::default()));
        assert!(trailers.gc_stack_maps.is_some());
        assert_eq!(
            trailers.order,
            vec![TrailerKind::Summaries, TrailerKind::GcStackMaps]
        );
    }

    #[test]
    fn a_container_with_no_sections_decodes_to_no_sections() {
        let trailers = split_artifact_trailers(b"base", None).expect("decodes");
        assert_eq!(trailers.base_len, 4);
        assert!(trailers.summaries.is_none());
        assert!(trailers.gc_stack_maps.is_none());
        assert!(trailers.order.is_empty());
    }

    #[test]
    fn a_tampered_section_body_is_refused_by_the_sections_own_rules() {
        let mut container = b"base".to_vec();
        container.extend_from_slice(&summaries_trailer());
        // Flip a byte inside the body: the framing still locates it, and the
        // summaries section's own canonical check refuses it.
        container[6] ^= 0xff;
        let err = split_artifact_trailers(&container, None).expect_err("tampering is a refusal");
        assert!(
            err.contains("summaries") || err.contains("canonical"),
            "got: {err}"
        );
    }
}