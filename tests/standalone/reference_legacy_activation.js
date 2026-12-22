function check(v,m){if(!v)throw new Error(m);}
function inspect(a){
    a=17;
    return [inspect.caller,inspect.arguments,arguments];
}
function parent(){return inspect(3);}
function strictParent(){"use strict";return inspect(4);}
let r=parent();
check(r[0]===parent,"dynamic caller");
check(r[1][0]===3&&r[2][0]===17,"legacy snapshot independent of mapped binding");
check(r[1].callee===inspect,"legacy callee");
check(strictParent()[0]===null,"strict caller is hidden");
check(inspect.caller===null&&inspect.arguments===null,"inactive function");
function other(arguments){return other.arguments[0];}
check(other(5)===5,"arguments parameter does not replace activation snapshot");
function viaEval(){return eval("inspect(1)");}
check(viaEval()[0]===viaEval,"eval does not create a JS function caller");
let d=Object.getOwnPropertyDescriptor(inspect,"caller");
check(d.value===null&&!d.writable&&!d.enumerable&&!d.configurable,"legacy descriptor");
check(!Reflect.deleteProperty(inspect,"caller"),"legacy property cannot be deleted");
check(!Reflect.defineProperty(inspect,"caller",{value:parent}),"legacy property cannot be changed");
function strictFn(){"use strict";}
let threw=false;try{strictFn.caller;}catch(e){threw=e instanceof TypeError;}
check(threw,"strict poison accessor preserved");
print("REFERENCE_LEGACY_ACTIVATION_OK");
