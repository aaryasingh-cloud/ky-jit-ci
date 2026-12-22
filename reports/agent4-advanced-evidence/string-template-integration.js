function check(v) { if (!v) throw new Error("string conversion"); }
check(String(Temporal.Now) === "[object Temporal.Now]");
check(String() === "");
check(String(undefined) === "undefined");
let log = "";
let x = { [Symbol.toPrimitive](hint) { log += hint; return "ok"; } };
check(`a${x}b` === "aokb");
check(log === "string");
let saved = String;
String = function(){ return "wrong"; };
check(`${12}` === "12");
String = saved;
let e = {};
try { `${Symbol()}`; throw e; } catch (v) { check(v instanceof TypeError); }
print("AGENT4_STRING_INTEGRATION_OK");
