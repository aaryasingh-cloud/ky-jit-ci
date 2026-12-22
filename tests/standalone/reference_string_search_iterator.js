function eq(a,b){if(!Object.is(a,b))throw Error("expected "+String(b)+" got "+String(a));}
let a=[];eq(String.prototype.includes.call(a,a),true);eq(String.prototype.includes.apply(a,[a]),true);
eq(String.prototype.indexOf.call([1,2],","),1);eq(String.prototype.startsWith.call([1,2],"1"),true);eq(String.prototype.endsWith.call([1,2],"2"),true);
eq("abc".includes.call(["abc"],"bc"),true);
let i="a😀\ud800b"[Symbol.iterator]();let p=Object.getPrototypeOf(i);
eq(p.hasOwnProperty("constructor"),false);eq(Object.getOwnPropertyNames(p).join(","),"next");
eq(Object.prototype.toString.call(i),"[object String Iterator]");eq(p[Symbol.toStringTag],"String Iterator");
eq(Object.getPrototypeOf(Object.getPrototypeOf(p)),Object.prototype);
eq(p.next.length,0);eq(p.next.name,"next");eq(i[Symbol.iterator](),i);
eq("abc"[Symbol.iterator],String.prototype[Symbol.iterator]);
eq((new String("a"))[Symbol.iterator],String.prototype[Symbol.iterator]);
eq(i.next().value,"a");eq(i.next().value,"😀");eq(i.next().value,"\ud800");eq(i.next().value,"b");eq(i.next().done,true);eq(i.next().done,true);
let bad=false;try{Object.create(i).next();}catch(e){bad=e instanceof TypeError;}eq(bad,true);
for(let s of ["😀","\ud800"]){let thrown=false;try{s.includes(/x/)}catch(e){thrown=e instanceof TypeError;}eq(thrown,true);}
let count=0;for(let c of "a😀b"){count++;}eq(count,3);
print("REFERENCE_STRING_SEARCH_ITERATOR_OK");

let huge=[];huge.length=4000000000;huge[10]="a";huge[3999999999]="b";
let inherited=Object.create(Array.prototype);inherited[20]="p";Object.setPrototypeOf(huge,inherited);
let cat=huge.concat(["c"]);eq(cat.length,4000000001);eq(cat[10],"a");eq(cat[20],"p");eq(cat[3999999999],"b");eq(cat[4000000000],"c");eq(11 in cat,false);
eq(huge.join(""),"apb");eq(new Array(4294967295).join(""),"");
print("REFERENCE_SPARSE_CONCAT_JOIN_OK");
