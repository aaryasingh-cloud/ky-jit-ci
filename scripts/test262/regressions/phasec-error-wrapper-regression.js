var foreign=$262.createRealm().global;
var nt=new foreign.Function(); nt.prototype=null;
for(var name of ['Error','TypeError','RangeError','ReferenceError','SyntaxError','EvalError','URIError']) {
 var e=Reflect.construct(globalThis[name],[],nt);
 if(Object.getPrototypeOf(e)!==foreign[name].prototype)throw Error(name+' prototype default wrong');
}
for(var name of ['Number','String','Boolean']) {
 var a=Reflect.construct(globalThis[name],[],nt);
 if(Object.getPrototypeOf(a)!==foreign[name].prototype)throw Error(name+' wrapper prototype wrong');
}
var own={}; var times=0;
var nt2=new Proxy(new foreign.Function(),{get:function(target,key,receiver){
 if(key==='prototype'){times++;return own;}
 return Reflect.get(target,key,receiver);
}});
var v=Reflect.construct(TypeError,['abc'],nt2);
if(Object.getPrototypeOf(v)!==own || times!==1)throw Error('Error constructor getter was not observed exactly once');
print('PHASEC_ERROR_WRAPPER_OK');
