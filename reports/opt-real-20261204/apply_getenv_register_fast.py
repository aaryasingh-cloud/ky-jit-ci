#!/usr/bin/env python3
"""Apply a guarded GetEnv register-read optimization to the REAL JX source.

Run after the sixth Release + its scenario gates complete. Source preconditions
are pinned to SIXTH_SOURCE_SHA256; backups and source diffs are retained.
No production build cache or unrelated agent code is touched by this script.
"""
from pathlib import Path
import hashlib,shutil,subprocess,difflib
repo=Path("/root/extraction/dataset/data/ky-jit/ir")
rec=Path("/mnt/sharedata/worktrack/jx-real-source-optimizations-20261204")
assert (rec/"jx-real-sixth-release").is_file(),"sixth Release binary required"
assert (rec/"logs/STRICT_SIXTH_GATES_COMPLETE").exists(),"sixth correctness gates required"
for line in (rec/"SIXTH_SOURCE_SHA256.txt").read_text().splitlines():
    digest,rel=line.split(maxsplit=1)
    assert hashlib.sha256((repo/rel).read_bytes()).hexdigest()==digest,(rel,"concurrent source edit detected")
files=("src/vm/ops_calls.rs","src/vm/interpreter.rs")
backup=rec/"before-seventh";backup.mkdir(exist_ok=True)
for rel in files:
    shutil.copy2(repo/rel,backup/Path(rel).name)
p=repo/"src/vm/ops_calls.rs"
s=p.read_text()
anchor='''    /// `get_env rd, rname`: read a binding from the frame's closure env,'''
helper='''    /// Strictly read-only fast path for a proven ordinary own binding at the
    /// *current head* environment. The opcode can pass a borrowed String
    /// register, avoiding the otherwise unconditional Value::String clone.
    /// Module aliases, with, Proxy, TDZ, unusual shapes, outer-env bindings,
    /// compiler-private markers and guest-observable paths remain delegated
    /// to the original vm_get_env chain lookup.
    #[inline]
    pub(crate) fn vm_try_direct_head_env_value(
        &self, name: &Value,
    ) -> Option<Result<Value, String>> {
        let Value::String(n) = name else { return None; };
        if n.starts_with('«') { return None; }
        let Some(Value::Object(o)) = self.env_head().ok().flatten() else {
            return None;
        };
        let linked_modules = self.has_linked_module_envs();
        match self.env_chain_probe(o, name, linked_modules).ok()? {
            EnvChainProbe::Own(v) => {
                if matches!(v,Value::TdzSentinel) {
                    Some(Err(format!(
                        "ReferenceError: Cannot access '{n}' before initialization"
                    )))
                } else {
                    Some(Ok(v))
                }
            }
            EnvChainProbe::With(_) | EnvChainProbe::Other => None,
        }
    }

'''
assert s.count(anchor)==1
p.write_text(s.replace(anchor,helper+anchor))
p=repo/"src/vm/interpreter.rs"
s=p.read_text()
old='''            Instr::GetEnv { dst, name } => {
                let (dst, name) = (*dst, *name);
                let n = self.get_reg(name)?;
                let v = self.vm_get_env(n)?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }'''
new='''            Instr::GetEnv { dst, name } => {
                let (dst, name) = (*dst, *name);
                // Local lexical/global own-data binding read without cloning
                // the identifier String. Failed guards never observe guest
                // state and fall through to full env-chain/with/module logic.
                let direct = self.frames.last().and_then(|frame|
                    frame.regs.get(name as usize)
                        .and_then(|n| self.vm_try_direct_head_env_value(n))
                );
                if let Some(result) = direct {
                    self.set_reg(dst,result?)?;
                    self.step(pc);
                    return Ok(());
                }
                let n = self.get_reg(name)?;
                let v = self.vm_get_env(n)?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }'''
assert s.count(old)==1
p.write_text(s.replace(old,new))
for rel in files:
    f=repo/rel
    result=subprocess.run(["/root/.cargo/bin/rustfmt","--edition","2021","--emit",
        "stdout",str(f)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
    if result.returncode!=0:raise RuntimeError("Rust parser: "+rel+": "+result.stderr[-1600:])
    patch=''.join(difflib.unified_diff(
        (backup/f.name).read_text().splitlines(keepends=True),
        f.read_text().splitlines(keepends=True),
        fromfile="a/"+rel,tofile="b/"+rel))
    assert patch
    (rec/("seventh-"+f.name+".patch")).write_text(patch)
with (rec/"SEVENTH_SOURCE_SHA256.txt").open("w") as o:
    for rel in ("src/vm/ops_calls.rs","src/vm/ops_objects.rs",
                "src/vm/ops_classes.rs","src/vm/interpreter.rs"):
        o.write(hashlib.sha256((repo/rel).read_bytes()).hexdigest()+"  "+rel+"\n")
print("Seventh LIVE GetEnv register fast path applied, syntax parsed and hashed.")
