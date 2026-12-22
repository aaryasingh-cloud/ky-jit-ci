// Acceptance gate for real host-created realms. Do not replace the host
// function with a same-global shim, and do not count this as a Test262 pass.
function check(ok,msg){if(!ok)throw new Error(msg);}
var a=$262.createRealm(), b=$262.createRealm();
check(a.global!==globalThis && b.global!==globalThis && a.global!==b.global,"independent globals");
check(a.global.Object!==Object && a.global.Object!==b.global.Object,"constructor identity");
check(a.global.Object.prototype!==Object.prototype,"prototype identity");
check(a.global.TypeError!==TypeError,"error constructor identity");
a.global.realmOnly=42;
check(b.global.realmOnly===undefined && globalThis.realmOnly===undefined,"global mutation isolation");
a.global.Object.prototype.realmOnly=17;
check(b.global.Object.prototype.realmOnly===undefined && Object.prototype.realmOnly===undefined,"prototype mutation isolation");
var f=a.global.eval("(function () { return [this, realmOnly, Object.prototype]; })");
var result=f();
check(result[0]===a.global && result[1]===42 && result[2]===a.global.Object.prototype,"callee realm execution");
check(Object.getPrototypeOf(result)===a.global.Array.prototype,"callee allocation realm");
var thrown=false;
try { new a.global.Proxy({},null); } catch(e) {
 thrown=true;check(e instanceof a.global.TypeError && !(e instanceof TypeError),"cross realm error identity");
}
check(thrown,"cross realm error required");
print("PASS");
