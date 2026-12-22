function check(v,label){if(!v)throw new Error(label);}
Object.defineProperty(globalThis,"jxRegressionBinding",{value:2,writable:true,configurable:true});
function deletedBinding(){
    "use strict";
    try {
        jxRegressionBinding += (delete globalThis.jxRegressionBinding, 3);
    } catch (e) {return e instanceof ReferenceError;}
    return false;
}
check(deletedBinding(),"strict resolved global binding must not be recreated");
check(!Object.hasOwn(globalThis,"jxRegressionBinding"),"deleted global remains absent");
function f(x){return x+1;}
check(f.call===Function.prototype.call,"shared Function.prototype.call");
check(f.apply===Function.prototype.apply,"shared Function.prototype.apply");
check(Reflect.apply(f,undefined,[4])===5,"Reflect.apply dispatch");
let d=Object.getOwnPropertyDescriptor(Function.prototype,"arguments");
check(d.configurable&&!d.enumerable&&d.get===d.set,"arguments accessor descriptor");
Object.defineProperty(Function.prototype,"jxRegressionMethod",{value:42,configurable:true});
check(f.jxRegressionMethod===42,"function prototype definition visible");
check(delete Function.prototype.jxRegressionMethod,"configurable prototype deletion");
check(!Object.hasOwn(Function.prototype,"jxRegressionMethod"),"prototype deletion reflected");
print("REFERENCE_BINDING_PROTOTYPE_OK");
