var foreign=$262.createRealm().global;
var NewTarget=new foreign.Function();
NewTarget.prototype=null;
for (var n of ['Int8Array','Float64Array','BigInt64Array']) {
  var result=Reflect.construct(globalThis[n],[],NewTarget);
  if(Object.getPrototypeOf(result)!==foreign[n].prototype) throw Error(n+' realm fallback incorrect');
}
var buffer=Reflect.construct(ArrayBuffer,[8],NewTarget);
if(Object.getPrototypeOf(buffer)!==foreign.ArrayBuffer.prototype)throw Error('buffer fallback');
var dataview=Reflect.construct(DataView,[buffer],NewTarget);
if(Object.getPrototypeOf(dataview)!==foreign.DataView.prototype)throw Error('DataView fallback');
var nf=Reflect.construct(Intl.NumberFormat,[],NewTarget);
if(Object.getPrototypeOf(nf)!==foreign.Intl.NumberFormat.prototype)throw Error('Intl.NumberFormat fallback');
var obs=0;
var observed={};
var NewTarget2=new Proxy(new foreign.Function(),{get:function(target,key,recv){
 if(key==='prototype'){obs++;return observed;}
 return Reflect.get(target,key,recv);
}});
var result=Reflect.construct(Uint8Array,[3],NewTarget2);
if(obs!==1 || Object.getPrototypeOf(result)!==observed)throw Error('observable newTarget prototype getter');
print('PHASEB_FALLBACK_OK');
