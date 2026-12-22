// Known failing invariant: preserve all ECMAScript UTF-16 code units.
const out = typeof print === "function" ? print : s => console.log(s);
const lone = "\ud800";
if (lone.charCodeAt(0) !== 0xd800 || lone === "\ufffd" || lone.isWellFormed())
  throw new Error("unpaired surrogate was lost");
if (String.fromCharCode(0xd800) !== lone || JSON.parse(JSON.stringify(lone)) !== lone)
  throw new Error("unpaired surrogate round trip");
out("SURROGATE_COMPLETE");
