// Independent Node/V8 differential of ported UTF-16 string algorithms.
function check(name,truth){if(!truth)throw new Error('STR_BATCH_FAIL:'+name);print('STR_BATCH_PASS:'+name)}
function isTypeError(f){try{f();return false}catch(e){return e instanceof TypeError}}
function isRangeError(f){try{f();return false}catch(e){return e instanceof RangeError}}
var names=['startsWith','endsWith','includes','repeat','concat','normalize','toUpperCase','toLowerCase','toLocaleUpperCase','toLocaleLowerCase','split','replace','replaceAll'];
for(var i=0;i<names.length;i++){var n=names[i];check('method-'+n,typeof String.prototype[n]==='function')}
check('startsWith-basic','abcdef'.startsWith('abc'));
check('startsWith-position','abcdef'.startsWith('cd',2));
check('startsWith-negative','abc'.startsWith('a',-3));
check('startsWith-surrogate','😀'.startsWith('\ud83d'));
check('startsWith-not','abc'.startsWith('a',1)===false);
check('endsWith-basic','abcdef'.endsWith('def'));
check('endsWith-position','abcdef'.endsWith('abc',3));
check('endsWith-surrogate','😀'.endsWith('\ude00'));
check('endsWith-empty','abc'.endsWith('',1));
check('includes-basic','abcd'.includes('bc'));
check('includes-position','abcde'.includes('bc',1));
check('includes-not','abcde'.includes('bc',2)===false);
check('includes-empty','abc'.includes('',4));
check('search-regexp-reject',isTypeError(function(){'abc'.startsWith(/a/)}));
check('end-regexp-reject',isTypeError(function(){'abc'.endsWith(/a/)}));
check('includes-regexp-reject',isTypeError(function(){'abc'.includes(/a/)}));
check('repeat-zero','abc'.repeat(0)==='');
check('repeat-two','abc'.repeat(2)==='abcabc');
check('repeat-fraction','abc'.repeat(2.8)==='abcabc');
check('repeat-negative',isRangeError(function(){'a'.repeat(-1)}));
check('repeat-infinity',isRangeError(function(){'a'.repeat(Infinity)}));
check('repeat-surrogate','😀'.repeat(2).length===4);
check('concat-basic','ab'.concat('cd','ef')==='abcdef');
check('concat-empty','ab'.concat()==='ab');
check('concat-primitive','a'.concat(1,true,null)==='a1truenull');
check('upper-basic','abc'.toUpperCase()==='ABC');
check('lower-basic','ABC'.toLowerCase()==='abc');
check('upper-german','straße'.toUpperCase()==='STRASSE');
check('lower-surrogate','A\ud800B'.toLowerCase()==='a\ud800b');
check('upper-surrogate','a\ud800b'.toUpperCase()==='A\ud800B');
check('locale-upper','istanbul'.toLocaleUpperCase('tr')==='İSTANBUL');
check('locale-lower','I'.toLocaleLowerCase('tr')==='ı');
check('normalize-default','e\u0301'.normalize()==='é');
check('normalize-nfc','e\u0301'.normalize('NFC')==='é');
check('normalize-nfd','é'.normalize('NFD')==='e\u0301');
check('normalize-nfkc','①'.normalize('NFKC')==='1');
check('normalize-bad-form',isRangeError(function(){'x'.normalize('other')}));
check('normalize-surrogate','e\u0301\ud800'.normalize()==='é\ud800');
check('split-comma','a,b,c'.split(',').length===3);
check('split-contents','a,b,c'.split(',')[1]==='b');
check('split-empty','😀'.split('').length===2);
check('split-empty-surrogate','😀'.split('')[0]==='\ud83d');
check('split-no-arg','abc'.split()[0]==='abc');
check('split-limit','a,b,c'.split(',',2).length===2);
check('split-zero','abc'.split(',',0).length===0);
check('split-unmatched','abc'.split('X')[0]==='abc');
check('replace-basic','abcabc'.replace('ab','Z')==='Zcabc');
check('replace-all-basic','abcabc'.replaceAll('ab','Z')==='ZcZc');
check('replace-first-empty','abc'.replace('','X')==='Xabc');
check('replaceall-empty','ab'.replaceAll('','.')==='.a.b.');
check('replace-match','abc'.replace('b','$&')==='abc');
check('replace-prefix','abc'.replace('b','$`')==='aac');
check('replace-suffix','abc'.replace('b',"$'")==='acc');
check('replace-dollar','abc'.replace('b','$$')==='a$c');
check('replace-preserve-surrogate','A\ud800B'.replace('\ud800','x')==='AxB');
check('borrowed-startsWith',String.prototype.startsWith.call(42,'4'));
check('borrowed-repeat',String.prototype.repeat.call(7,2)==='77');
check('borrowed-null-reject',isTypeError(function(){String.prototype.repeat.call(null,2)}));
// RegExp @@split is a distinct guest protocol; tracked by official failures, not credited here.

print('STR_BATCH_ORACLE_COMPLETED');
