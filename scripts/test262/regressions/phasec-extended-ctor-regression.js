var foreign=$262.createRealm().global;
var Target=new foreign.Function(); Target.prototype=null;
for(var name of ['Number','String','Boolean','Date','RegExp','Map','Set','WeakMap','WeakSet']) {
 var val=Reflect.construct(globalThis[name],[],Target);
 if (Object.getPrototypeOf(val)!==foreign[name].prototype)throw Error(name+' foreign fallback wrong');
}
print('PHASEC_EXTENDED_CTORS_OK');
