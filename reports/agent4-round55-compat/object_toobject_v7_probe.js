function check(n,b){if(!b)throw new Error('V7_TOOBJECT_FAIL:'+n);print('V7_TOOBJECT_PASS:'+n)}
var cases=[[0,'x'],[-2,'foo'],[true,'bar'],[false,'xyz'],[Symbol('a'),'x'],['',0]];
for(var i=0;i<cases.length;i++) {
 var x=cases[i][0],k=cases[i][1];
 check('missing-primitive-'+i,Object.getOwnPropertyDescriptor(x,k)===undefined);
}
var a=Object.getOwnPropertyDescriptor('hello','0');
check('string-index',a&&a.value==='h'&&a.enumerable&&!a.writable&&!a.configurable);
var b=Object.getOwnPropertyDescriptor('hello','length');
check('string-length',b&&b.value===5&&!b.enumerable&&!b.writable&&!b.configurable);
check('null-reject',(function(){try{Object.getOwnPropertyDescriptor(null,'x');return false}catch(e){return e instanceof TypeError}})());
check('undef-reject',(function(){try{Object.getOwnPropertyDescriptor(undefined,'x');return false}catch(e){return e instanceof TypeError}})());
print('V7_TOOBJECT_DONE');
