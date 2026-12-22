function check(v, label) {
    if (!v) throw new Error(label);
}
let outerLexical = 42;
$262.evalScript("let scriptLexical = 17; var scriptVar = 12; function scriptFn(){return scriptLexical;}");
check(scriptLexical === 17 && scriptVar === 12 && scriptFn() === 17, "global script bindings");
check(!Object.hasOwn(globalThis, "scriptLexical"), "lexical is not a global object property");
check(Object.getOwnPropertyDescriptor(globalThis, "scriptVar").configurable === false, "var nondeletable");
try {
    $262.evalScript("var shouldNotExist; var outerLexical;");
    throw new Error("global collision did not throw");
} catch(e) {
    check(e.constructor === SyntaxError, "typed global declaration collision");
}
check(typeof shouldNotExist === "undefined", "atomic global declaration validation");
try { neverDeclaredForRegression; throw new Error("missing error"); }
catch(e) { check(e.constructor === ReferenceError, "typed missing binding"); }
try { eval("let = ;"); throw new Error("missing syntax error"); }
catch(e) { check(e.constructor === SyntaxError, "typed eval parse failure"); }
const p = Promise.resolve(42);
check(p.then === Promise.prototype.then && p.catch === Promise.prototype.catch && p.finally === Promise.prototype.finally, "shared Promise prototype methods");
check(!Object.hasOwn(p,"then"),"then is inherited");
check(Object.getOwnPropertyDescriptor(Promise.prototype,"then").enumerable === false, "prototype descriptor");
try { Promise.prototype.then.call({}); throw new Error("missing brand error"); }
catch(e) { check(e.constructor === TypeError,"then brand"); }
p.then(function(v){check(v===42,"promise fulfillment");print("NATIVE_SCRIPT_PROMISE_ERROR_OK");});
