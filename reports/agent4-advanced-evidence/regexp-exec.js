let r=new RegExp("a","g"); let m=r.exec("ba"); if(m[0]!=="a" || m.index!==1 || r.lastIndex!==2) throw Error("bad exec");
print("AGENT4_COMPLETE");
