// Test callable host-exotic own getter and native newTarget with allocations.
var host=$262.IsHTMLDDA;
var r=$262.createRealm().global;
var getterHits=0;
var output=function(text){return 'ok:'+text};
Object.defineProperty(host,Symbol.match,{configurable:true,get:function(){
  getterHits++;
  for(var k=0;k<22000;k++) {var obj={left:k,right:[k,k+1,k+2]};}
  return output;
}});
var s='a'.match(host);
if(s!=='ok:a'||getterHits!==1)throw Error('host getter/GC lost liveness '+s+' '+getterHits);
if(!delete host[Symbol.match])throw Error('host getter delete failed');
var protop={marker:1};var ctorHits=0;
var other=new Proxy(function(){},{get:function(t,key,receiver){
 if(key==='prototype'){
   ctorHits++;
   for(var j=0;j<22000;j++){var arr=[j,j+1,j+2];}
   return protop;
 }
 return Reflect.get(t,key,receiver);
}});
var value=Reflect.construct(r.Array,[12],other);
if(ctorHits!==1||Object.getPrototypeOf(value)!==protop||value.length!==12)throw Error('newTarget prototype GC or realm invalid');
print('ROUND3_GC_CROSS_REALM_OK');
