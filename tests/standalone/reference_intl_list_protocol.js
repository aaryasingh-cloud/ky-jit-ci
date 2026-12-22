function check(x,m){if(!x)throw Error(m);}
let f=new Intl.ListFormat("en-US",{type:"disjunction"});
let p=f.formatToParts("foo");
check(p.length===5 && p[3].value===", or " && p[4].value==="o","element boundary");
let n=0,c=0;
let input={[Symbol.iterator](){return {next(){n++;return {value:n===1?"ok":1,done:false}},return(){c++;return {done:true}}}}};
let threw=false;try{f.format(input)}catch(e){threw=e instanceof TypeError;}
check(threw&&n===2&&c===1,"early iterator close");
let surrogate=String.fromCharCode(0xd800);
check(f.formatToParts([surrogate,"x"])[0].value===surrogate,"surrogate element");
check(f.format([surrogate,"x"]).charCodeAt(0)===0xd800,"surrogate format");
for(let ctor of [Intl.ListFormat,Intl.Segmenter,Intl.DisplayNames]){
  let threw=false;try{new ctor("en",1)}catch(e){threw=e instanceof TypeError;}
  check(threw,"options object");
}
print("REFERENCE_INTL_LIST_PROTOCOL_OK");
let segment=new Intl.Segmenter("en").segment(surrogate);
check(segment.containing(0).segment===surrogate && segment.containing(0).input===surrogate,"surrogate segment");
check(segment.containing(NaN).segment===surrogate,"NaN segment index");
