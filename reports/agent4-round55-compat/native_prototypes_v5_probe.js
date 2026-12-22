// Native ECMAScript intrinsic prototype descriptors and inheritance oracle.
function check(label, cond){if(!cond)throw new Error('V5_PROTOTYPE_FAIL:'+label);print('V5_PROTOTYPE_PASS:'+label);}
var ctors=[Number,Boolean,String,Error,TypeError,RangeError,ReferenceError,SyntaxError,EvalError,URIError,AggregateError];
for(var i=0;i<ctors.length;i++){
 var C=ctors[i];
 var p=C.prototype;
 var d=Object.getOwnPropertyDescriptor(p,'constructor');
 check('ctor-present-'+C.name,!!d && d.value===C);
 check('ctor-attrs-'+C.name,d.writable && !d.enumerable && d.configurable);
 check('constructor-identity-'+C.name,p.constructor===C);
}
var e=Error.prototype;
var td=Object.getOwnPropertyDescriptor(e,'toString');
check('error-tostring-own',!!td && typeof td.value==='function');
check('error-tostring-attrs',td.writable && !td.enumerable && td.configurable);
check('error-tostring-identity',e.toString===td.value);
for (var j=0;j<ctors.length;j++){
 var E=ctors[j];
 if(E===Number||E===Boolean||E===String||E===Error)continue;
 check('error-derive-'+E.name,Object.getPrototypeOf(E.prototype)===Error.prototype);
 check('error-inherited-tostring-'+E.name,E.prototype.toString===Error.prototype.toString);
}
check('error-name-instance',(new TypeError('x')).name==='TypeError');
check('error-inherited-msg',(new RangeError()).message==='');
print('V5_PROTOTYPES_DONE');
