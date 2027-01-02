//! VM modules — Phase C9: module records, imports, exports, linking, and
//! evaluation order (ECMAScript Module semantics, FINAL.md §4.5).
//!
//! A [`ModuleRegistry`] owns every loaded module as a [`ModuleRecord`]
//! (bytecode + import/export tables + lifecycle status). Two operations drive
//! the spec algorithms:
//!
//!   - [`ModuleRegistry::link`] — DFS linking with cycle detection
//!     (ECMAScript `Link` / `ResolveExport`): every import edge is resolved
//!     against the target module's export table, cyclic dependency edges are legal; missing exports
//!     are `Err`, and status changes commit only after validation. Returns
//!     the link order (dependencies first, post-order).
//!   - [`ModuleRegistry::evaluation_order`] — post-order DFS over the import
//!     graph (dependencies before dependents, each module exactly once), the
//!     order the interpreter evaluates modules in.
//!
//! Determinism: records live in a `BTreeMap` keyed by `ModuleId`, DFS follows
//! the declared import order, and all visited sets are ordered — the same
//! registry state always produces the same order. No panics: every fallible
//! step returns `Result<_, String>`.

use super::bytecode::{BytecodeFunction, BytecodeModule};
use super::opcodes::FuncIdx;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

/// Load and compile an explicitly requested local JavaScript module graph.
    /// Only local relative/absolute file paths are supported in this lane.
    /// All requested sources are parsed and verified before evaluation.
#[derive(Debug)]
pub enum GraphLoadError {
    ResolutionSyntax(String),
    // Local host resolution failures reject a dynamic import capability.
    // Keep these distinct from internal/unsupported implementation failures.
    HostResolution(String),
    /// A module URL the host cannot provide. `code` is node's
    /// "ERR_MODULE_NOT_FOUND" / "ERR_UNSUPPORTED_DIR_IMPORT". The legacy
    /// `Display` text keeps the CLI's static-graph diagnostic (which names the
    /// specifier, the importing module and the resolved path); a *dynamic*
    /// `import(…)` rebuilds node's wording from these fields and sets the
    /// `code`, so the guest observes node's error instead of a host one.
    Unresolvable {
        spec: String,
        importer: std::path::PathBuf,
        resolved: std::path::PathBuf,
        code: &'static str,
    },
    Unsupported(String),
}
impl From<String> for GraphLoadError {
    fn from(s:String)->Self{Self::Unsupported(s)}
}
impl From<&str> for GraphLoadError {
    fn from(s:&str)->Self{Self::Unsupported(s.into())}
}
impl std::fmt::Display for GraphLoadError {
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result{
        match self{
            Self::ResolutionSyntax(s)=>write!(f,"SyntaxError: {s}"),
            Self::HostResolution(s)=>write!(f,"TypeError: {s}"),
            Self::Unresolvable{spec,importer,resolved,code}=>match *code{
                "ERR_UNSUPPORTED_DIR_IMPORT"=>write!(f,
                    "TypeError: directory import {spec} requested by {} is not supported",
                    importer.display()),
                _=>write!(f,"TypeError: cannot resolve module {spec} requested by {} (resolved to {})",
                    importer.display(),resolved.display()),
            },
            Self::Unsupported(s)=>f.write_str(s),
        }
    }
}
pub fn load_source_graph(path:&std::path::Path,root_program:&crate::frontend::ast::Program)->Result<(ModuleRegistry,ModuleId),GraphLoadError>{
    let mut registry=ModuleRegistry::new();
    let root=extend_source_graph(&mut registry,path,root_program)?;
    Ok((registry,root))
}

/// Extend an existing local source graph, preserving canonical module IDs.
/// Only newly registered records can be mutated by this transaction; an
/// unsuccessful parse, lowering or link removes the new records and restores
/// the next-ID counter. Evaluation is intentionally a separate VM operation.
pub fn extend_source_graph(registry:&mut ModuleRegistry,path:&std::path::Path,root_program:&crate::frontend::ast::Program)->Result<ModuleId,GraphLoadError>{
    use crate::frontend::ast::{ImportClause,ExportEntryAst,Program};
    use crate::lower::semantic_to_bytecode::BytecodeLowerer;
    use std::path::{Path,PathBuf};
    fn resolve(base:&Path,spec:&str)->Result<PathBuf,GraphLoadError>{
        // Match the reference runtime's file-path resolution subset, with
        // no implicit extension or package resolution.
        let path=if spec.starts_with("./")||spec.starts_with("../"){
            base.parent().unwrap_or(Path::new(".")).join(spec)
        }else if Path::new(spec).is_absolute(){PathBuf::from(spec)}
        else{return Err(GraphLoadError::HostResolution(format!("unsupported local module specifier: {spec}")));};
        Ok(path)
    }
    /// Lexically drop `.` segments for diagnostics only; the real resolution
    /// is the canonicalize at the request site (real `..`/symlink handling).
    fn clean_display(p:&Path)->PathBuf{
        let mut out=PathBuf::new();
        for c in p.components(){
            if !matches!(c,std::path::Component::CurDir){out.push(c.as_os_str());}
        }
        if out.as_os_str().is_empty(){out.push(".");}
        out
    }
    fn visit(path:PathBuf,p:Program,r:&mut ModuleRegistry,ids:&mut BTreeMap<PathBuf,ModuleId>,depth:usize,content_type:&str)->Result<ModuleId,GraphLoadError>{
        let physical=path.canonicalize().map_err(|e|GraphLoadError::HostResolution(format!("cannot resolve module {}: {e}",path.display())))?;
        // The same physical URL requested as JavaScript and as a text/bytes
        // module produces distinct Module Records. The tagged identity is an
        // internal registry key only; source_path retains the real file.
        let identity=if content_type=="javascript"{physical}
            else{PathBuf::from(format!("{}#jx-import-{content_type}",physical.display()))};
        if let Some(id)=ids.get(&identity){return Ok(*id);}
        if depth>=128{return Err("module graph nesting limit exceeded".into());}
        let info=p.module.as_ref().ok_or("missing module declaration table")?;
        // Local synthetic module formats require an explicit `type` attribute.
        // Unknown attribute keys remain SyntaxErrors before source loading;
        // mismatched JSON types are host-resolution failures, not parser
        // errors in an otherwise valid JavaScript importing module.
        for (source,attrs) in &info.requests {
            let json=Path::new(source).extension().is_some_and(|ext|ext=="json");
            let mut ty=None;
            for (key,val) in attrs {
                if key!="type" {
                    return Err(GraphLoadError::ResolutionSyntax(
                        format!("unsupported import attribute key {key:?}")
                    ));
                }
                if !matches!(val.as_str(),"json"|"text"|"bytes") {
                    return Err(GraphLoadError::HostResolution(
                        format!("unsupported module type {val:?} for {source}")
                    ));
                }
                ty=Some(val.as_str());
            }
            if (json && ty.is_none()) || (ty==Some("json") && !json) {
                return Err(GraphLoadError::HostResolution(format!(
                    "JSON module {source} requires type: json import attribute"
                )));
            }
        }
        // A source-phase import must bind to the ModuleSource object returned
        // by GetModuleSource, never the default export or namespace. The
        // current local-file host does not provide that object, so reject at
        // host resolution (non-SyntaxError) before graph compilation/execution.
        // Do not silently load the module as an ordinary import.
        if info.imports.iter().any(|i|matches!(i.clause,ImportClause::Source(_))){
            return Err(GraphLoadError::HostResolution(
                "source-phase ModuleSource representation unavailable in local host".into()
            ));
        }
        if r.next==u32::MAX{return Err("module identity space exhausted".into());}
        let unit=BytecodeLowerer::lower_linked_module(&p)?.module;
        let id=r.register(unit);
        let record=r.get_mut(id).ok_or("missing registered module")?;
        record.has_tla=info.has_tla;
        record.source_path=Some(path.clone());
        record.identity_path=Some(identity.clone());
        record.has_import_meta=p.import_meta;
        record.has_dynamic_import=p.dynamic_import;
        ids.insert(identity,id);
        let mut requests=BTreeMap::new();
        for (source,attrs) in &info.requests{
            let target=resolve(&path,source)?;
            let kind=attrs.iter().find(|(k,_)|k=="type")
                .map(|(_,v)|v.as_str()).unwrap_or("javascript");
            let physical=target.canonicalize().map_err(|_e|GraphLoadError::Unresolvable{
                spec:source.clone(),importer:path.clone(),resolved:clean_display(&target),
                code:"ERR_MODULE_NOT_FOUND"})?;
            // A resolved directory is its own failure: ES modules have no
            // directory/index resolution (node: ERR_UNSUPPORTED_DIR_IMPORT).
            // Reported here rather than at the read, which would only produce a
            // raw host errno string.
            if physical.is_dir(){
                return Err(GraphLoadError::Unresolvable{
                    spec:source.clone(),importer:path.clone(),resolved:clean_display(&target),
                    code:"ERR_UNSUPPORTED_DIR_IMPORT"});
            }
            let identity=if kind=="javascript"{physical}
                else{PathBuf::from(format!("{}#jx-import-{kind}",physical.display()))};
            let child=if let Some(id)=ids.get(&identity){*id}else{
                let bytes=std::fs::read(&target).map_err(|e|GraphLoadError::HostResolution(format!("module read failed: {e}")))?;
                let source_text=match kind {
                    "json"=>{
                        let text=std::str::from_utf8(&bytes).map_err(|e|GraphLoadError::ResolutionSyntax(format!("JSON UTF-8: {e}")))?;
                        // JSON.parse (not an object literal) gives __proto__
                        // the correct ordinary-own-property semantics.
                        serde_json::from_str::<serde_json::Value>(text).map_err(|e|
                            GraphLoadError::ResolutionSyntax(format!("invalid JSON module: {e}")))?;
                        let quoted=serde_json::to_string(text).map_err(|e|
                            GraphLoadError::Unsupported(format!("JSON escaping failed: {e}")))?;
                        format!("export default JSON.parse({quoted});")
                    }
                    "text"=>{
                        let text=String::from_utf8_lossy(&bytes);
                        let quoted=serde_json::to_string(&text).map_err(|e|
                            GraphLoadError::Unsupported(format!("text escaping failed: {e}")))?;
                        format!("export default {quoted};")
                    }
                    "bytes"=>{
                        let vals=bytes.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
                        format!("export default new Uint8Array(new Uint8Array([{vals}]).buffer.transferToImmutable());")
                    }
                    _=>std::str::from_utf8(&bytes)
                        .map_err(|e|GraphLoadError::ResolutionSyntax(format!("module UTF-8: {e}")))?.to_string(),
                };
                let program=crate::frontend::parse_module_program(&source_text)
                    .map_err(GraphLoadError::ResolutionSyntax)?;
                visit(target,program,r,ids,depth+1,kind)?
            };
            r.add_request(id,child)?;
            requests.insert(source.clone(),child);
        }
        for i in &info.imports{
            let child=*requests.get(&i.source).ok_or("missing parsed module request")?;
            let mut add=|name:&str,local:&str|r.add_import(id,ImportEntry{module:child,imported_name:name.into(),local_binding:local.into()});
            match &i.clause{
                ImportClause::SideEffect=>{},
                ImportClause::Default(local)=>add("default",local)?,
                ImportClause::Source(_)=>return Err(GraphLoadError::HostResolution(
                    "source-phase ModuleSource representation unavailable in local host".into()
                )),
                ImportClause::Named(names)=>for (name,local) in names{add(name,local)?;},
                ImportClause::DefaultAndNamed(local,names)=>{add("default",local)?;for (name,local) in names{add(name,local)?;}},
                ImportClause::Namespace(local)=>add("*",local)?,
                ImportClause::DeferredNamespace(local)=>add("*",local)?,
                ImportClause::DefaultAndNamespace(local,ns)=>{add("default",local)?;add("*",ns)?;},
                _=>return Err("deferred namespace imports not supported by graph entry".into()),
            }
        }
        for e in &info.exports{
            match e{
                ExportEntryAst::Local{exported,local}=>r.add_export(id,ExportEntry{exported_name:exported.clone(),local_binding:local.clone()})?,
                ExportEntryAst::DefaultLocal(local)=>r.add_export(id,ExportEntry{exported_name:"default".into(),local_binding:local.clone()})?,
                ExportEntryAst::DefaultExpr=>r.add_export(id,ExportEntry{exported_name:"default".into(),local_binding:"«default-export»".into()})?,
                ExportEntryAst::ReExport{source,imported,exported,..}=>{
                    let target=*requests.get(source).ok_or("missing re-export request")?;
                    r.add_indirect_export(id,IndirectExport{module:target,imported_name:imported.clone(),exported_name:exported.clone()})?;
                },
                ExportEntryAst::Star{source,as_name:None,..}=>r.add_star_export(id,*requests.get(source).ok_or("missing star request")?)?,
                ExportEntryAst::Star{source,as_name:Some(name),..}=>r.add_indirect_export(id,IndirectExport{module:*requests.get(source).ok_or("missing namespace request")?,imported_name:"*".into(),exported_name:name.clone()})?,
            }
        }
        // Attach deferred binding names after releasing the mutable graph
        // importer closure, so the same registry handles cyclic graphs.
        for i in &info.imports {
            if let ImportClause::DeferredNamespace(local)=&i.clause {
                r.get_mut(id).ok_or("missing deferred import owner")?
                    .deferred_import_bindings.insert(local.clone());
            }
        }
        // A module requested only through import-defer is linked and its
        // declarations instantiated, but must NOT run its body eagerly.
        let mut eager=BTreeSet::new();
        for i in &info.imports {
            if !matches!(i.clause,ImportClause::DeferredNamespace(_)) {
                if let Some(target)=requests.get(&i.source){eager.insert(*target);}
            }
        }
        for e in &info.exports {
            match e {
                ExportEntryAst::ReExport{source,..}|ExportEntryAst::Star{source,..}=>{
                    if let Some(target)=requests.get(source){eager.insert(*target);}
                },
                _=>{},
            }
        }
        let record=r.get_mut(id).ok_or("missing deferred edge record")?;
        for target in requests.values().copied() {
            if !eager.contains(&target){record.deferred_only_edges.insert(target);}
        }
        Ok(id)
    }
    let path=std::path::absolute(path).map_err(|e|format!("cannot resolve module entry: {e}"))?;
    let mut identities=BTreeMap::new();
    for (id,record) in &registry.records{
        if let Some(identity)=&record.identity_path{
            if identities.insert(identity.clone(),*id).is_some(){
                return Err("duplicate canonical module identity".into());
            }
        }
    }
    let start=registry.next;
    let result=(||{
        let root=visit(path,root_program.clone(),registry,&mut identities,0,"javascript")?;
        registry.link(root).map_err(|e|match e.strip_prefix("SyntaxError: "){
            Some(message)=>GraphLoadError::ResolutionSyntax(message.into()),
            None=>GraphLoadError::Unsupported(e),
        })?;
        Ok(root)
    })();
    if result.is_err(){
        registry.records.retain(|id,_|id.0<start);
        registry.next=start;
        // Ids at/above `start` are removed and `next` rewinds, so a later load
        // can reuse them; drop every memoized resolution that named a removed id.
        registry.resolve_cache.borrow_mut().retain(|id,_|id.0<start);
    }
    result
}

/// Stable identifier of a registered module (insertion order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModuleId(pub u32);

/// One `import { imported_name as local_binding } from <module>` edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportEntry {
    pub module: ModuleId,
    pub imported_name: String,
    pub local_binding: String,
}

/// One `export { local_binding as exported_name }` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportEntry {
    pub exported_name: String,
    pub local_binding: String,
}

/// An indirect export resolves to a binding in another module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndirectExport {
    pub module: ModuleId,
    pub imported_name: String,
    pub exported_name: String,
}

/// Canonical identity, not a snapshot of the exported value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedBinding {
    Local { module: ModuleId, name: String },
    Namespace(ModuleId),
    DeferredNamespace(ModuleId),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExportResolution {
    Missing,
    Ambiguous,
    Binding(ResolvedBinding),
}

/// Module lifecycle (ECMAScript SourceTextModule status).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModuleStatus {
    Unlinked,
    Linking,
    Linked,
    Evaluating,
    Evaluated,
}

/// One loaded module: its verified bytecode plus the import/export tables the
/// linker resolves.
#[derive(Debug, Clone)]
pub struct ModuleRecord {
    pub id: ModuleId,
    pub module: BytecodeModule,
    pub imports: Vec<ImportEntry>,
    pub exports: Vec<ExportEntry>,
    pub indirect_exports: Vec<IndirectExport>,
    pub star_exports: Vec<ModuleId>,
    /// Requested modules in source order, including side-effect-only
    /// imports. Legacy callers that populate tables directly are supported.
    pub requested_modules: Vec<ModuleId>,
    pub status: ModuleStatus,
    pub has_tla: bool,
    pub source_path: Option<std::path::PathBuf>,
    pub identity_path: Option<std::path::PathBuf>,
    pub has_import_meta: bool,
    pub has_dynamic_import: bool,
    /// Per-request distinction: a deferred-only edge is linked/instantiated,
    /// but does not schedule dependency evaluation until a triggering get.
    pub deferred_only_edges: BTreeSet<ModuleId>,
    /// Name bindings created by `import defer * as name from ...`.
    pub deferred_import_bindings: BTreeSet<String>,
    /// Fast `exported_name -> position in exports`. Populated by
    /// [`ModuleRegistry::add_export`]; consult through [`ModuleRecord::find_export`],
    /// which revalidates the slot and falls back to a linear scan on any miss.
    export_index: BTreeMap<String, usize>,
    /// Same, for `indirect_exports` (checked after explicit exports).
    indirect_index: BTreeMap<String, usize>,
    /// Fast `local_binding -> position in imports` for the imported-local
    /// re-export hop in `resolve_binding`.
    import_index: BTreeMap<String, usize>,
}

/// Fail-closed diagnostic switch: `JX_MODULE_EXPORT_INDEX=0` disables the
/// by-name index fast path in one binary (falling back to the exact original
/// linear scan) so the two arms can be A/B'd without a second build. The
/// default (index on) is the shipped path.
fn export_index_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("JX_MODULE_EXPORT_INDEX") {
        Ok(v) => v != "0",
        Err(_) => true,
    })
}

/// Fail-closed diagnostic switch: `JX_MODULE_RESOLVE_CACHE=0` disables the
/// top-level `resolve_binding` memo in one binary (falling back to the exact
/// recursive ResolveExport) so the two arms can be A/B'd without a second build.
/// The default (memo on) is the shipped path.
fn resolve_cache_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("JX_MODULE_RESOLVE_CACHE") {
        Ok(v) => v != "0",
        Err(_) => true,
    })
}

impl ModuleRecord {
    /// Fast equivalent of `exports.iter().find(|e| e.exported_name == name)`.
    /// The cached slot is trusted only while it still carries `name`, so a
    /// table populated directly (legacy callers and the unit tests) or a stale
    /// index degrades to the exact linear scan instead of a wrong answer.
    fn find_export(&self, name: &str) -> Option<&ExportEntry> {
        if export_index_enabled() {
            if let Some(&position) = self.export_index.get(name) {
                if let Some(entry) = self.exports.get(position) {
                    if entry.exported_name == name {
                        return Some(entry);
                    }
                }
            }
        }
        self.exports.iter().find(|entry| entry.exported_name == name)
    }

    fn find_indirect(&self, name: &str) -> Option<&IndirectExport> {
        if export_index_enabled() {
            if let Some(&position) = self.indirect_index.get(name) {
                if let Some(entry) = self.indirect_exports.get(position) {
                    if entry.exported_name == name {
                        return Some(entry);
                    }
                }
            }
        }
        self.indirect_exports
            .iter()
            .find(|entry| entry.exported_name == name)
    }

    fn find_import(&self, local_binding: &str) -> Option<&ImportEntry> {
        if export_index_enabled() {
            if let Some(&position) = self.import_index.get(local_binding) {
                if let Some(entry) = self.imports.get(position) {
                    if entry.local_binding == local_binding {
                        return Some(entry);
                    }
                }
            }
        }
        self.imports
            .iter()
            .find(|entry| entry.local_binding == local_binding)
    }
}

/// The module registry: every module the VM has loaded, keyed by id.
#[derive(Debug, Default)]
pub struct ModuleRegistry {
    pub records: BTreeMap<ModuleId, ModuleRecord>,
    next: u32,
    /// Memoized top-level `resolve_binding` answers, keyed by module then export
    /// name. Only a top-level call (empty resolve-set) is stored: that is the
    /// canonical ECMAScript ResolveExport result and does not depend on any
    /// caller's cycle set, so a hit is exactly what a fresh recursive call would
    /// return. Cleared on the one graph path that reuses module ids (rollback
    /// after a failed load); the export/import tables cannot change once a
    /// module leaves `Unlinked`, so the cache cannot otherwise go stale.
    resolve_cache: RefCell<BTreeMap<ModuleId, BTreeMap<String, ExportResolution>>>,
}

impl ModuleRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a module; it starts `Unlinked` with empty import/export tables.
    pub fn register(&mut self, module: BytecodeModule) -> ModuleId {
        self.resolve_cache.borrow_mut().clear();
        let id = ModuleId(self.next);
        self.next += 1;
        self.records.insert(
            id,
            ModuleRecord {
                id,
                module,
                imports: Vec::new(),
                exports: Vec::new(),
                indirect_exports: Vec::new(),
                star_exports: Vec::new(),
                requested_modules: Vec::new(),
                status: ModuleStatus::Unlinked,
                has_tla:false,
                source_path:None,identity_path:None,
                has_import_meta:false,has_dynamic_import:false,
                deferred_only_edges:BTreeSet::new(),
                deferred_import_bindings:BTreeSet::new(),
                export_index:BTreeMap::new(),
                indirect_index:BTreeMap::new(),
                import_index:BTreeMap::new(),
            },
        );
        id
    }

    pub fn get(&self, id: ModuleId) -> Option<&ModuleRecord> {
        self.records.get(&id)
    }

    pub fn get_mut(&mut self, id: ModuleId) -> Option<&mut ModuleRecord> {
        self.records.get_mut(&id)
    }

    /// The module's entry (`<main>`) function, if present.
    pub fn entry_function(&self, id: ModuleId) -> Option<&BytecodeFunction> {
        let r = self.records.get(&id)?;
        r.module.functions.get(r.module.entry as usize)
    }

    /// Any function of a module by index.
    pub fn function(&self, id: ModuleId, fid: FuncIdx) -> Option<&BytecodeFunction> {
        self.records.get(&id)?.module.functions.get(fid as usize)
    }

    /// Append an import edge (call before `link`).
    pub fn add_import(&mut self, id: ModuleId, entry: ImportEntry) -> Result<(), String> {
        self.resolve_cache.borrow_mut().clear();
        let r = self
            .records
            .get_mut(&id)
            .ok_or_else(|| format!("add_import: unknown module {id:?}"))?;
        if r.status!=ModuleStatus::Unlinked {return Err("cannot mutate a linked module".into());}
        if !r.requested_modules.contains(&entry.module){r.requested_modules.push(entry.module);}
        let position=r.imports.len();
        r.import_index.entry(entry.local_binding.clone()).or_insert(position);
        r.imports.push(entry);
        Ok(())
    }

    /// Append an export entry (call before `link`).
    pub fn add_export(&mut self, id: ModuleId, entry: ExportEntry) -> Result<(), String> {
        self.resolve_cache.borrow_mut().clear();
        let r = self
            .records
            .get_mut(&id)
            .ok_or_else(|| format!("add_export: unknown module {id:?}"))?;
        if r.status!=ModuleStatus::Unlinked {return Err("cannot mutate a linked module".into());}
        let position=r.exports.len();
        r.export_index.entry(entry.exported_name.clone()).or_insert(position);
        r.exports.push(entry);
        Ok(())
    }

    /// ECMAScript `ResolveExport`: the export named `name` in module `id`.
    /// `Ok(None)` means "not found" (or a `*` namespace import, which always
    /// resolves to the module namespace object); `Err` means the module itself
    /// is unknown.
    pub fn resolve_export(&self, id: ModuleId, name: &str) -> Result<Option<&ExportEntry>, String> {
        let r = self
            .records
            .get(&id)
            .ok_or_else(|| format!("resolve_export: unknown module {id:?}"))?;
        if name == "*" {
            return Ok(None);
        }
        Ok(r.find_export(name))
    }

    pub fn add_request(&mut self,id:ModuleId,target:ModuleId)->Result<(),String>{
        self.resolve_cache.borrow_mut().clear();
        let r=self.records.get_mut(&id).ok_or_else(||format!("unknown module {id:?}"))?;
        if r.status!=ModuleStatus::Unlinked{return Err("cannot mutate a linked module".into());}
        if !r.requested_modules.contains(&target){r.requested_modules.push(target);}
        Ok(())
    }

    pub fn add_indirect_export(&mut self,id:ModuleId,entry:IndirectExport)->Result<(),String>{
        self.add_request(id,entry.module)?;
        let r=self.records.get_mut(&id).ok_or("missing module record")?;
        let position=r.indirect_exports.len();
        r.indirect_index.entry(entry.exported_name.clone()).or_insert(position);
        r.indirect_exports.push(entry);
        Ok(())
    }

    pub fn add_star_export(&mut self,id:ModuleId,target:ModuleId)->Result<(),String>{
        self.add_request(id,target)?;
        self.records.get_mut(&id).ok_or("missing module record")?.star_exports.push(target);
        Ok(())
    }

    fn eager_dependencies(r:&ModuleRecord)->Vec<ModuleId>{
        Self::dependencies(r).into_iter()
            .filter(|id|!r.deferred_only_edges.contains(id)).collect()
    }

    fn dependencies(r:&ModuleRecord)->Vec<ModuleId>{
        let mut ids=r.requested_modules.clone();
        let mut seen:BTreeSet<_>=ids.iter().copied().collect();
        for id in r.imports.iter().map(|e|e.module)
            .chain(r.indirect_exports.iter().map(|e|e.module))
            .chain(r.star_exports.iter().copied()){
            if seen.insert(id){ids.push(id);}
        }
        ids
    }

    /// ResolveExport: explicit declarations take precedence over stars;
    /// default never propagates through a star; two paths to the same
    /// canonical binding are not ambiguous. A repeated pair terminates
    /// that branch, not the entire graph. Imported-local re-exports are
    /// followed to the original live binding.
    pub fn resolve_binding(&self,id:ModuleId,name:&str)->Result<ExportResolution,String>{
        let cache_on=resolve_cache_enabled();
        if cache_on{
            if let Some(hit)=self.resolve_cache.borrow().get(&id).and_then(|m|m.get(name)){
                return Ok(hit.clone());
            }
        }
        let resolved=self.resolve_binding_inner(id,name,&mut BTreeSet::new())?;
        if cache_on{
            self.resolve_cache
                .borrow_mut()
                .entry(id)
                .or_default()
                .insert(name.to_string(),resolved.clone());
        }
        Ok(resolved)
    }

    fn resolve_binding_inner(&self,id:ModuleId,name:&str,seen:&mut BTreeSet<(ModuleId,String)>)->Result<ExportResolution,String>{
        use ExportResolution::*;
        let r=self.records.get(&id).ok_or_else(||format!("resolve export: unknown module {id:?}"))?;
        if !seen.insert((id,name.to_owned())){return Ok(Missing);}
        if let Some(e)=r.find_export(name){
            if let Some(i)=r.find_import(&e.local_binding){
                return if i.imported_name=="*" {
                    if !self.records.contains_key(&i.module){return Err(format!("unknown module {:?}",i.module));}
                    if r.deferred_import_bindings.contains(&i.local_binding){
                        Ok(Binding(ResolvedBinding::DeferredNamespace(i.module)))
                    } else {Ok(Binding(ResolvedBinding::Namespace(i.module)))}
                }else{self.resolve_binding_inner(i.module,&i.imported_name,seen)};
            }
            return Ok(Binding(ResolvedBinding::Local{module:id,name:e.local_binding.clone()}));
        }
        if let Some(e)=r.find_indirect(name){
            return if e.imported_name=="*" {
                if !self.records.contains_key(&e.module){return Err(format!("unknown module {:?}",e.module));}
                Ok(Binding(ResolvedBinding::Namespace(e.module)))
            }else{self.resolve_binding_inner(e.module,&e.imported_name,seen)};
        }
        if name=="default"{return Ok(Missing);}
        let mut found=None;
        for target in &r.star_exports {
            match self.resolve_binding_inner(*target,name,seen)? {
                Missing=>{},
                Ambiguous=>return Ok(Ambiguous),
                Binding(binding)=>{
                    if found.as_ref().is_some_and(|prev|prev!=&binding){return Ok(Ambiguous);}
                    found=Some(binding);
                }
            }
        }
        Ok(found.map(Binding).unwrap_or(Missing))
    }

    /// GetExportedNames followed by ResolveExport, as required by
    /// GetModuleNamespace. Exclude unresolved and ambiguous star names.
    /// Names use ECMAScript UTF-16 code-unit order, not UTF-8 byte order
    /// or the ordinary object's numeric-index ordering.
    pub fn namespace_bindings(&self,id:ModuleId)->Result<Vec<(String,ResolvedBinding)>,String>{
        let mut seen=BTreeSet::new();
        let mut names=BTreeSet::new();
        let mut stack=vec![id];
        while let Some(current)=stack.pop(){
            if !seen.insert(current){continue;}
            let r=self.records.get(&current).ok_or_else(||format!("unknown module {current:?}"))?;
            for name in r.exports.iter().map(|e|&e.exported_name)
                .chain(r.indirect_exports.iter().map(|e|&e.exported_name)){
                if current==id||name!="default"{names.insert(name.clone());}
            }
            stack.extend(r.star_exports.iter().rev().copied());
        }
        let mut resolved=Vec::new();
        for name in names{
            if let ExportResolution::Binding(binding)=self.resolve_binding(id,&name)?{
                resolved.push((name,binding));
            }
        }
        resolved.sort_by(|a,b|a.0.encode_utf16().cmp(b.0.encode_utf16()));
        Ok(resolved)
    }

    fn validate_exports(&self,id:ModuleId)->Result<(),String>{
        let r=self.records.get(&id).ok_or_else(||format!("unknown module {id:?}"))?;
        let mut names=BTreeSet::new();
        for name in r.exports.iter().map(|e|&e.exported_name).chain(r.indirect_exports.iter().map(|e|&e.exported_name)){
            if !names.insert(name){return Err(format!("SyntaxError: link: duplicate export {name} in {id:?}"));}
            if !matches!(self.resolve_binding(id,name)?,ExportResolution::Binding(_)){
                return Err(format!("SyntaxError: link: unresolved explicit export {name} in {id:?}"));
            }
        }
        for i in &r.imports{self.check_export(i.module,&i.imported_name,id)?;}
        Ok(())
    }

    /// Validate the reachable graph before publishing Linked states.
    /// Dependencies include side-effect imports and all re-export requests.
    /// Back edges are legal; a circular export with no binding is not.
    pub fn link(&mut self, root: ModuleId) -> Result<Vec<ModuleId>, String> {
        let status=self.records.get(&root).ok_or_else(||format!("link: unknown root module {root:?}"))?.status;
        if matches!(status,ModuleStatus::Linked|ModuleStatus::Evaluating|ModuleStatus::Evaluated){return Ok(Vec::new());}
        if status!=ModuleStatus::Unlinked{return Err(format!("link: invalid initial status for {root:?}"));}
        // A prior failed link can leave memoized answers computed against a
        // half-validated graph; drop them so this attempt re-resolves exactly.
        self.resolve_cache.borrow_mut().clear();
        let mut order=Vec::new();
        let mut visited=BTreeSet::new();
        visited.insert(root);
        self.check_local_bindings(root)?;
        self.validate_exports(root)?;
        let mut stack=vec![(root,Self::dependencies(&self.records[&root]).into_iter())];
        while let Some((id,mut children))=stack.pop(){
            if let Some(child)=children.next(){
                stack.push((id,children));
                let r=self.records.get(&child).ok_or_else(||format!("link: unknown module {child:?}"))?;
                match r.status {
                    ModuleStatus::Unlinked=>{
                        if visited.insert(child){
                            self.check_local_bindings(child)?;
                            self.validate_exports(child)?;
                            stack.push((child,Self::dependencies(r).into_iter()));
                        }
                    }
                    ModuleStatus::Linked|ModuleStatus::Evaluating|ModuleStatus::Evaluated=>{},
                    ModuleStatus::Linking=>return Err(format!("link: invalid initial status for {child:?}")),
                }
            }else{order.push(id);}
        }
        for id in &order {
            self.records.get_mut(id).ok_or_else(||format!("link: missing validated module {id:?}"))?.status=ModuleStatus::Linked;
        }
        Ok(order)
    }

    fn check_export(&self,child:ModuleId,imported_name:&str,importer:ModuleId)->Result<(),String>{
        if !self.records.contains_key(&child){return Err(format!("link: unknown module {child:?}"));}
        if imported_name=="*"{return Ok(());}
        match self.resolve_binding(child,imported_name)?{
            ExportResolution::Binding(_)=>Ok(()),
            ExportResolution::Missing=>Err(format!("SyntaxError: link: module {child:?} has no export named `{imported_name}` (imported by {importer:?})")),
            ExportResolution::Ambiguous=>Err(format!("SyntaxError: link: ambiguous export `{imported_name}` in module {child:?}")),
        }
    }

    /// Each local binding of a module's imports must be unique (Link step).
    fn check_local_bindings(&self, id: ModuleId) -> Result<(), String> {
        let r = self
            .records
            .get(&id)
            .ok_or_else(|| format!("link: unknown module {id:?}"))?;
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for e in &r.imports {
            if !seen.insert(e.local_binding.as_str()) {
                return Err(format!(
                    "SyntaxError: link: module {id:?} binds `{}` more than once",
                    e.local_binding
                ));
            }
        }
        Ok(())
    }

    /// Evaluation order: post-order DFS over the import graph — dependencies
    /// before dependents, each module exactly once. The interpreter evaluates
    /// modules in this sequence (and drives `Evaluating`/`Evaluated` via
    /// [`ModuleRegistry::set_status`]).
    /// Module evaluation excludes deferred-only requested edges. Linking
    /// and declaration instantiation still traverse the complete graph.
    pub fn eager_evaluation_order(&self,root:ModuleId)->Result<Vec<ModuleId>,String>{
        if !self.records.contains_key(&root){return Err("unknown eager root module".into());}
        let mut order=Vec::new();let mut seen=BTreeSet::new();seen.insert(root);
        let mut stack=vec![(root,Self::eager_dependencies(&self.records[&root]).into_iter())];
        while let Some((id,mut children))=stack.pop(){
            if let Some(child)=children.next(){
                stack.push((id,children));
                let record=self.records.get(&child).ok_or("unknown eager dependency")?;
                if seen.insert(child){stack.push((child,Self::eager_dependencies(record).into_iter()));}
            } else {order.push(id);}
        }
        Ok(order)
    }

    pub fn evaluation_order(&self, root: ModuleId) -> Result<Vec<ModuleId>, String> {
        if !self.records.contains_key(&root) {
            return Err(format!("evaluation_order: unknown root module {root:?}"));
        }
        let mut order: Vec<ModuleId> = Vec::new();
        let mut visited: BTreeSet<ModuleId> = BTreeSet::new();
        visited.insert(root);
        let mut stack=vec![(root,Self::dependencies(&self.records[&root]).into_iter())];
        while let Some((id,mut children))=stack.pop(){
            if let Some(child)=children.next(){
                stack.push((id,children));
                let r=self.records.get(&child).ok_or_else(||format!("evaluation_order: module {id:?} imports unknown module {child:?}"))?;
                if visited.insert(child){stack.push((child,Self::dependencies(r).into_iter()));}
            }else{order.push(id);}
        }
        Ok(order)
    }

    /// Static async evaluation prerequisites. Inside an SCC, DFS
    /// back-edges do not delay the first module body. Across SCCs the
    /// importer waits for the whole dependency component to finish.
    pub fn cycle_groups(&self,order:&[ModuleId])->Result<(BTreeMap<ModuleId,ModuleId>,BTreeMap<ModuleId,Vec<ModuleId>>),String>{
        let positions:BTreeMap<_,_>=order.iter().enumerate().map(|(i,id)|(*id,i)).collect();
        let mut reverse:BTreeMap<ModuleId,Vec<ModuleId>>=BTreeMap::new();
        for id in order{
            let record=self.get(*id).ok_or("missing module in evaluation order")?;
            for target in Self::eager_dependencies(record){
                if !positions.contains_key(&target){return Err("dependency outside graph".into());}
                reverse.entry(target).or_default().push(*id);
            }
        }
        // Kosaraju's second pass using the existing DFS finish order.
        let mut group=BTreeMap::new();
        let mut members:BTreeMap<ModuleId,Vec<ModuleId>>=BTreeMap::new();
        for id in order.iter().rev(){
            if group.contains_key(id){continue;}
            let mut stack=vec![*id];
            while let Some(n)=stack.pop(){
                if group.contains_key(&n){continue;}
                group.insert(n,*id);members.entry(*id).or_default().push(n);
                stack.extend(reverse.get(&n).into_iter().flatten().copied());
            }
        }
        Ok((group,members))
    }

    pub fn async_dependencies(&self,order:&[ModuleId])->Result<BTreeMap<ModuleId,BTreeSet<ModuleId>>,String>{
        let positions:BTreeMap<_,_>=order.iter().enumerate().map(|(i,id)|(*id,i)).collect();
        let (group,members)=self.cycle_groups(order)?;
        let mut result=BTreeMap::new();
        for id in order{
            let mut deps=BTreeSet::new();
            for target in Self::eager_dependencies(self.get(*id).ok_or("missing module")?){
                if group[id]==group[&target]{
                    if positions[&target]<positions[id]{deps.insert(target);}
                }else{deps.extend(members[&group[&target]].iter().copied());}
            }
            result.insert(*id,deps);
        }
        Ok(result)
    }

    /// Drive the lifecycle while evaluating in `evaluation_order` sequence.
    pub fn set_status(&mut self, id: ModuleId, status: ModuleStatus) -> Result<(), String> {
        let r = self
            .records
            .get_mut(&id)
            .ok_or_else(|| format!("set_status: unknown module {id:?}"))?;
        r.status = status;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::bytecode::Block;
    use crate::vm::opcodes::Instr;

    /// A minimal valid module: one `<main>`-style function that returns
    /// `undefined` (`Undef` defines reg 0 so the verifier's def-dominates-use
    /// check passes).
    fn dummy_module(name: &str) -> BytecodeModule {
        let f = BytecodeFunction {
            name: name.to_string(),
            param_count: 0,
            register_count: 1,
            constants: Vec::new(),
            blocks: vec![Block {
                instrs: vec![Instr::Undef { dst: 0 }, Instr::Ret { val: 0 }],
            }],
            handlers: Vec::new(),
            markers: Vec::new(),
            src_map: Vec::new(),
        };
        BytecodeModule::new(vec![f], 0)
    }

    fn imp(module: u32, imported: &str, local: &str) -> ImportEntry {
        ImportEntry {
            module: ModuleId(module),
            imported_name: imported.to_string(),
            local_binding: local.to_string(),
        }
    }

    fn exp(name: &str, local: &str) -> ExportEntry {
        ExportEntry {
            exported_name: name.to_string(),
            local_binding: local.to_string(),
        }
    }

    /// Graph: A imports {y} from B and {x} from C; B imports {x} from C;
    /// C exports x, B exports y.
    fn three_module_graph() -> (ModuleRegistry, ModuleId, ModuleId, ModuleId) {
        let mut reg = ModuleRegistry::new();
        let a = reg.register(dummy_module("a"));
        let b = reg.register(dummy_module("b"));
        let c = reg.register(dummy_module("c"));
        reg.records.get_mut(&c).unwrap().exports.push(exp("x", "x"));
        reg.records.get_mut(&b).unwrap().exports.push(exp("y", "y"));
        reg.records.get_mut(&b).unwrap().imports.push(imp(c.0, "x", "x"));
        reg.records.get_mut(&a).unwrap().imports.push(imp(b.0, "y", "y"));
        reg.records.get_mut(&a).unwrap().imports.push(imp(c.0, "x", "x2"));
        (reg, a, b, c)
    }

    #[test]
    fn register_assigns_ids_and_unlinked_status() {
        let mut reg = ModuleRegistry::new();
        let a = reg.register(dummy_module("a"));
        let b = reg.register(dummy_module("b"));
        assert_eq!(a, ModuleId(0));
        assert_eq!(b, ModuleId(1));
        assert_eq!(reg.get(a).unwrap().status, ModuleStatus::Unlinked);
        assert!(reg.get(a).unwrap().imports.is_empty());
        assert!(reg.get(ModuleId(2)).is_none());
    }

    #[test]
    fn link_order_is_dependencies_first() {
        let (mut reg, a, b, c) = three_module_graph();
        let order = reg.link(a).expect("link must succeed");
        assert_eq!(order, vec![c, b, a], "post-order: deps before dependents");
        for id in [a, b, c] {
            assert_eq!(reg.get(id).unwrap().status, ModuleStatus::Linked);
        }
    }

    #[test]
    fn link_accepts_local_export_cycle() {
        let mut reg = ModuleRegistry::new();
        let x = reg.register(dummy_module("x"));
        let y = reg.register(dummy_module("y"));
        reg.records.get_mut(&x).unwrap().exports.push(exp("b", "b"));
        reg.records.get_mut(&y).unwrap().exports.push(exp("a", "a"));
        reg.records.get_mut(&x).unwrap().imports.push(imp(y.0, "a", "a"));
        reg.records.get_mut(&y).unwrap().imports.push(imp(x.0, "b", "b"));
        assert_eq!(reg.link(x).unwrap(),vec![y,x]);
        assert_eq!(reg.evaluation_order(x).unwrap(),vec![y,x]);
        assert_eq!(reg.get(x).unwrap().status,ModuleStatus::Linked);
        assert_eq!(reg.get(y).unwrap().status,ModuleStatus::Linked);
        assert!(reg.link(x).unwrap().is_empty());
    }

    #[test]
    fn link_self_import_resolves_local_export(){
        let mut reg=ModuleRegistry::new();
        let a=reg.register(dummy_module("a"));
        reg.add_export(a,exp("x","x")).unwrap();
        reg.add_import(a,imp(a.0,"x","alias")).unwrap();
        assert_eq!(reg.link(a).unwrap(),vec![a]);
    }

    #[test]
    fn failed_link_is_transactional_and_can_retry(){
        let (mut reg,a,b,c)=three_module_graph();
        reg.add_import(a,imp(c.0,"missing","later")).unwrap();
        assert!(reg.link(a).is_err());
        for id in [a,b,c]{assert_eq!(reg.get(id).unwrap().status,ModuleStatus::Unlinked);}
        reg.add_export(c,exp("missing","missing")).unwrap();
        assert_eq!(reg.link(a).unwrap(),vec![c,b,a]);
    }

    #[test]
    fn linking_preserves_evaluated_dependency(){
        let (mut reg,a,b,c)=three_module_graph();
        reg.link(c).unwrap();
        reg.set_status(c,ModuleStatus::Evaluated).unwrap();
        assert_eq!(reg.link(a).unwrap(),vec![b,a]);
        assert_eq!(reg.get(c).unwrap().status,ModuleStatus::Evaluated);
    }

    #[test]
    fn missing_export_in_cycle_does_not_commit(){
        let mut reg=ModuleRegistry::new();
        let a=reg.register(dummy_module("a"));let b=reg.register(dummy_module("b"));
        reg.add_export(a,exp("x","x")).unwrap();
        reg.add_export(b,exp("y","y")).unwrap();
        reg.add_import(a,imp(b.0,"y","y")).unwrap();
        reg.add_import(b,imp(a.0,"missing","alias")).unwrap();
        assert!(reg.link(a).is_err());
        for id in [a,b]{assert_eq!(reg.get(id).unwrap().status,ModuleStatus::Unlinked);}
    }

    #[test]
    fn reexports_resolve_original_binding() {
        let mut r=ModuleRegistry::new();
        let a=r.register(dummy_module("a"));let b=r.register(dummy_module("b"));let c=r.register(dummy_module("c"));
        r.add_export(c,exp("x","local")).unwrap();
        r.add_indirect_export(b,IndirectExport{module:c,imported_name:"x".into(),exported_name:"y".into()}).unwrap();
        r.add_import(a,imp(b.0,"y","z")).unwrap();
        r.add_export(a,exp("z","z")).unwrap();
        assert_eq!(r.resolve_binding(a,"z").unwrap(),ExportResolution::Binding(ResolvedBinding::Local{module:c,name:"local".into()}));
        assert_eq!(r.link(a).unwrap(),vec![c,b,a]);
    }

    #[test]
    fn star_ambiguity_and_explicit_precedence(){
        let mut r=ModuleRegistry::new();
        let a=r.register(dummy_module("a"));let b=r.register(dummy_module("b"));let c=r.register(dummy_module("c"));
        for id in [b,c] {r.add_export(id,exp("x","x")).unwrap();r.add_export(id,exp("default","d")).unwrap();}
        r.add_star_export(a,b).unwrap();r.add_star_export(a,c).unwrap();
        assert_eq!(r.resolve_binding(a,"x").unwrap(),ExportResolution::Ambiguous);
        assert_eq!(r.resolve_binding(a,"default").unwrap(),ExportResolution::Missing);
        r.add_export(a,exp("x","own")).unwrap();
        assert_eq!(r.resolve_binding(a,"x").unwrap(),ExportResolution::Binding(ResolvedBinding::Local{module:a,name:"own".into()}));
    }

    #[test]
    fn star_diamond_same_binding_not_ambiguous(){
        let mut r=ModuleRegistry::new();
        let a=r.register(dummy_module("a"));let b=r.register(dummy_module("b"));let c=r.register(dummy_module("c"));let d=r.register(dummy_module("d"));
        r.add_export(d,exp("x","x")).unwrap();
        for id in [b,c]{r.add_indirect_export(id,IndirectExport{module:d,imported_name:"x".into(),exported_name:"x".into()}).unwrap();r.add_star_export(a,id).unwrap();}
        assert_eq!(r.resolve_binding(a,"x").unwrap(),ExportResolution::Binding(ResolvedBinding::Local{module:d,name:"x".into()}));
        assert_eq!(r.link(a).unwrap(),vec![d,b,c,a]);
    }

    #[test]
    fn unresolved_indirect_cycle_fails_without_committing(){
        let mut r=ModuleRegistry::new();
        let a=r.register(dummy_module("a"));let b=r.register(dummy_module("b"));
        for (from,to) in [(a,b),(b,a)]{r.add_indirect_export(from,IndirectExport{module:to,imported_name:"x".into(),exported_name:"x".into()}).unwrap();}
        assert_eq!(r.resolve_binding(a,"x").unwrap(),ExportResolution::Missing);
        assert!(r.link(a).is_err());
        for id in [a,b]{assert_eq!(r.get(id).unwrap().status,ModuleStatus::Unlinked);}
    }

    #[test]
    fn side_effect_requests_and_namespace_exports(){
        let mut r=ModuleRegistry::new();
        let a=r.register(dummy_module("a"));let b=r.register(dummy_module("b"));let c=r.register(dummy_module("c"));
        r.add_request(a,c).unwrap();
        r.add_indirect_export(a,IndirectExport{module:b,imported_name:"*".into(),exported_name:"ns".into()}).unwrap();
        assert_eq!(r.resolve_binding(a,"ns").unwrap(),ExportResolution::Binding(ResolvedBinding::Namespace(b)));
        assert_eq!(r.link(a).unwrap(),vec![c,b,a]);
        assert_eq!(r.evaluation_order(a).unwrap(),vec![c,b,a]);
        assert!(r.add_request(a,b).is_err());
    }

    #[test]
    fn namespace_excludes_ambiguous_and_star_default(){
        let mut r=ModuleRegistry::new();
        let a=r.register(dummy_module("a"));let b=r.register(dummy_module("b"));let c=r.register(dummy_module("c"));
        for id in [b,c]{r.add_export(id,exp("collision","x")).unwrap();r.add_export(id,exp("default","d")).unwrap();}
        r.add_export(b,exp("b","b")).unwrap();
        r.add_export(c,exp("c","c")).unwrap();
        r.add_star_export(a,b).unwrap();r.add_star_export(a,c).unwrap();
        r.add_export(a,exp("default","local")).unwrap();
        assert_eq!(r.namespace_bindings(a).unwrap(),vec![
            ("b".into(),ResolvedBinding::Local{module:b,name:"b".into()}),
            ("c".into(),ResolvedBinding::Local{module:c,name:"c".into()}),
            ("default".into(),ResolvedBinding::Local{module:a,name:"local".into()}),
        ]);
    }
    #[test]
    fn namespace_utf16_order_not_numeric_order(){
        let mut r=ModuleRegistry::new();let a=r.register(dummy_module("a"));
        for n in ["2","10","a","\u{e000}","\u{10000}"]{r.add_export(a,exp(n,n)).unwrap();}
        let names:Vec<_>=r.namespace_bindings(a).unwrap().into_iter().map(|(n,_)|n).collect();
        assert_eq!(names,vec!["10","2","a","\u{10000}","\u{e000}"]);
    }
    #[test]
    fn namespace_traverses_star_cycle_once(){
        let mut r=ModuleRegistry::new();
        let a=r.register(dummy_module("a"));let b=r.register(dummy_module("b"));
        r.add_export(a,exp("a","a")).unwrap();r.add_export(b,exp("b","b")).unwrap();
        r.add_star_export(a,b).unwrap();r.add_star_export(b,a).unwrap();
        assert_eq!(r.namespace_bindings(a).unwrap(),vec![
            ("a".into(),ResolvedBinding::Local{module:a,name:"a".into()}),
            ("b".into(),ResolvedBinding::Local{module:b,name:"b".into()}),
        ]);
    }

    #[test]
    fn link_missing_export_is_err() {
        let mut reg = ModuleRegistry::new();
        let a = reg.register(dummy_module("a"));
        let b = reg.register(dummy_module("b"));
        reg.records.get_mut(&b).unwrap().exports.push(exp("x", "x"));
        reg.records.get_mut(&a).unwrap().imports.push(imp(b.0, "nope", "n"));
        let err = reg.link(a).unwrap_err();
        assert!(err.contains("no export named `nope`"), "got {err}");
    }

    #[test]
    fn link_unknown_imported_module_is_err() {
        let mut reg = ModuleRegistry::new();
        let a = reg.register(dummy_module("a"));
        reg.records.get_mut(&a).unwrap().imports.push(imp(999, "x", "x"));
        let err = reg.link(a).unwrap_err();
        assert!(err.contains("unknown module"), "got {err}");
    }

    #[test]
    fn link_unknown_root_is_err() {
        let mut reg = ModuleRegistry::new();
        assert!(reg.link(ModuleId(42)).is_err());
    }

    #[test]
    fn link_duplicate_local_binding_is_err() {
        let mut reg = ModuleRegistry::new();
        let a = reg.register(dummy_module("a"));
        let b = reg.register(dummy_module("b"));
        reg.records.get_mut(&b).unwrap().exports.push(exp("x", "x"));
        reg.records.get_mut(&b).unwrap().exports.push(exp("y", "y"));
        reg.records.get_mut(&a).unwrap().imports.push(imp(b.0, "x", "dup"));
        reg.records.get_mut(&a).unwrap().imports.push(imp(b.0, "y", "dup"));
        let err = reg.link(a).unwrap_err();
        assert!(err.contains("more than once"), "got {err}");
    }

    #[test]
    fn evaluation_order_is_post_order_each_once() {
        let (reg, a, b, c) = three_module_graph();
        let order = reg.evaluation_order(a).expect("order");
        assert_eq!(order, vec![c, b, a]);

        // Diamond: D imported by both B and C appears exactly once, first.
        let mut reg2 = ModuleRegistry::new();
        let a2 = reg2.register(dummy_module("a"));
        let b2 = reg2.register(dummy_module("b"));
        let c2 = reg2.register(dummy_module("c"));
        let d2 = reg2.register(dummy_module("d"));
        reg2.records.get_mut(&a2).unwrap().imports.push(imp(b2.0, "y", "y"));
        reg2.records.get_mut(&a2).unwrap().imports.push(imp(c2.0, "z", "z"));
        reg2.records.get_mut(&b2).unwrap().imports.push(imp(d2.0, "w", "w"));
        reg2.records.get_mut(&c2).unwrap().imports.push(imp(d2.0, "w", "w2"));
        let order = reg2.evaluation_order(a2).unwrap();
        assert_eq!(order.len(), 4);
        assert_eq!(order.first(), Some(&d2));
        assert_eq!(order.last(), Some(&a2));
        assert_eq!(order.iter().filter(|&&i| i == d2).count(), 1);
    }

    #[test]
    fn evaluation_order_unknown_module_is_err() {
        let reg = ModuleRegistry::new();
        assert!(reg.evaluation_order(ModuleId(7)).is_err());
        let mut reg = ModuleRegistry::new();
        let a = reg.register(dummy_module("a"));
        reg.records.get_mut(&a).unwrap().imports.push(imp(9, "x", "x"));
        assert!(reg.evaluation_order(a).is_err());
    }

    #[test]
    fn status_transitions() {
        let (mut reg, a, _b, _c) = three_module_graph();
        assert_eq!(reg.get(a).unwrap().status, ModuleStatus::Unlinked);
        reg.link(a).unwrap();
        assert_eq!(reg.get(a).unwrap().status, ModuleStatus::Linked);
        reg.set_status(a, ModuleStatus::Evaluating).unwrap();
        assert_eq!(reg.get(a).unwrap().status, ModuleStatus::Evaluating);
        reg.set_status(a, ModuleStatus::Evaluated).unwrap();
        assert_eq!(reg.get(a).unwrap().status, ModuleStatus::Evaluated);
        assert!(reg.set_status(ModuleId(123), ModuleStatus::Evaluated).is_err());
    }

    #[test]
    fn resolve_export_finds_named_and_star() {
        let (reg, _a, b, _c) = three_module_graph();
        assert!(reg.resolve_export(b, "y").unwrap().is_some());
        assert!(reg.resolve_export(b, "x").unwrap().is_none());
        // `*` is a namespace import: always resolvable, no named entry.
        assert!(reg.resolve_export(b, "*").unwrap().is_none());
        assert!(reg.resolve_export(ModuleId(77), "y").is_err());
    }

    #[test]
    fn function_accessors() {
        let (reg, a, _b, _c) = three_module_graph();
        let f = reg.entry_function(a).expect("entry function");
        assert_eq!(f.name, "a");
        assert!(reg.function(a, 0).is_some());
        assert!(reg.function(a, 5).is_none());
        assert!(reg.entry_function(ModuleId(3)).is_none());
    }
}
