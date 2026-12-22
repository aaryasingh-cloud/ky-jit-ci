from pathlib import Path
p=Path("src/bin/jx/llvm_entry.rs");s=p.read_text()
# Use the tuple representation already consumed by all of the existing
# alias analysis joins and escape-set operations.
a='    Root(u32, u32),'; b='    Root((u32, u32)),'
assert s.count(a)==1 and s.count(b)==0
s=s.replace(a,b,1)
a='state[e.dst][pv.0 as usize]';b='state[e.dst][pv.0.0 as usize]'
assert s.count(a)==2
s=s.replace(a,b)
p.write_text(s)
