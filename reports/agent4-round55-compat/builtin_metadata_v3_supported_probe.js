// Agent4: subset with existing VM native functions. Number.prototype.toLocaleString is presently an unsupported ObjectProto.toLocaleString alias, and is intentionally not credited.
function check(n,b){if(!b)throw new Error('V3_METADATA_FAIL:'+n);print('V3_METADATA_PASS:'+n);}
var cases=[
 [Number,'Number',1], [Number.isFinite,'isFinite',1],
 [Number.isNaN,'isNaN',1], [Number.isInteger,'isInteger',1],
 [Number.isSafeInteger,'isSafeInteger',1],
 [Number.prototype.toString,'toString',1],
 [Promise,'Promise',1], [Promise.resolve,'resolve',1],
 [Promise.reject,'reject',1], [Promise.all,'all',1],
 [Promise.race,'race',1], [Promise.any,'any',1],
 [RegExp,'RegExp',2], [String,'String',1], [Boolean,'Boolean',1],
 [Function,'Function',1], [Error,'Error',1], [TypeError,'TypeError',1],
 [RangeError,'RangeError',1], [AggregateError,'AggregateError',2],
 [String.fromCharCode,'fromCharCode',1], [String.fromCodePoint,'fromCodePoint',1]
];
for(var i=0;i<cases.length;i++){
 var fn=cases[i][0],name=cases[i][1],arity=cases[i][2];
 var d=Object.getOwnPropertyDescriptor(fn,'length');
 check('fn-len-'+name,d!==undefined&&d.value===arity&&!d.writable&&!d.enumerable&&d.configurable);
 var nm=Object.getOwnPropertyDescriptor(fn,'name');
 check('fn-name-'+name,nm!==undefined&&nm.value===name&&!nm.writable&&!nm.enumerable&&nm.configurable);
 check('fn-hasOwn-'+name,Object.prototype.hasOwnProperty.call(fn,'length'));
 check('fn-keys-'+name,Object.getOwnPropertyNames(fn).includes('length'));
}
var constants=['MAX_VALUE','MIN_VALUE','MAX_SAFE_INTEGER','MIN_SAFE_INTEGER','EPSILON','NaN','POSITIVE_INFINITY','NEGATIVE_INFINITY'];
for(var j=0;j<constants.length;j++){
 var n=constants[j],x=Object.getOwnPropertyDescriptor(Number,n);
 check('constant-desc-'+n,!!x&&!x.writable&&!x.enumerable&&!x.configurable&&Object.is(x.value,Number[n]));
 check('constant-hasOwn-'+n,Object.prototype.hasOwnProperty.call(Number,n));
 check('constant-delete-'+n,Reflect.deleteProperty(Number,n)===false);
 check('constant-still-'+n,Object.is(Number[n],x.value));
}
var cap=Number.isFinite;
check('native-before-delete',Object.prototype.hasOwnProperty.call(cap,'length'));
check('native-delete',delete cap.length && !Object.prototype.hasOwnProperty.call(cap,'length'));
check('native-inherited-length',cap.length===0);
check('native-property-names',Object.getOwnPropertyNames(cap).indexOf('length')===-1);
print('V3_METADATA_DONE');
