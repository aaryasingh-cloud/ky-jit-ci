function check(x,m){if(!x)throw Error(m);}
const iter=/./g[Symbol.matchAll]("abc");
let n=0;const result=["ab"];const original=RegExp.prototype.exec;
try{
 RegExp.prototype.exec=function(s){check(s==="abc","subject");return n++===0?result:null;};
 check(n===0,"no eager exec");
 const a=iter.next();check(a.value===result&&!a.done,"custom match");
 const b=iter.next();check(b.done&&b.value===undefined,"done");
 check(iter.next().done&&n===2,"no repeat exec");
}finally{RegExp.prototype.exec=original;}
const p=Object.getPrototypeOf(iter);
check(p[Symbol.toStringTag]==="RegExp String Iterator","tag");
check(!Object.getOwnPropertyDescriptor(p,Symbol.toStringTag).writable,"tag attrs");
check(Object.getPrototypeOf(p)===Object.getPrototypeOf(Object.getPrototypeOf([][Symbol.iterator]())),"ancestry");
print("REFERENCE_REGEXP_LAZY_ITERATOR_OK");
