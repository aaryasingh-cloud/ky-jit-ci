let r=/./gu; let m=r.exec("😀"); if(m[0]!=="😀" || r.lastIndex!==2) throw Error("bad unicode");
print("AGENT4_COMPLETE");
