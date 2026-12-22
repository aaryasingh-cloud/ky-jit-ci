function eq(a,b){if(a!==b)throw new Error('join mismatch: '+JSON.stringify([a,b]));}
let a=[1];a.push(a);eq(a.join(), '1,');eq(a.join('|'),'1|');
let child=[2];eq([child,child].join('|'),'2|2');
let b=[{toLocaleString(){return [1,b];}}];eq(b.toLocaleString(),'1,');eq(b.toLocaleString(),'1,');
let c=[{toString(){throw 42;}}];try{c.join();throw Error('missing throw')}catch(e){eq(e,42)}c[0]='ok';eq(c.join(),'ok');
let d=[1];d.push(d);d.toString=()=> 'custom';eq(d.join(),'1,custom');
let high='\uD800',low='\uDC00';eq([high,low].join('').length,2);eq([high,low].join('|').charCodeAt(0),0xD800);eq([high,low].join('|').charCodeAt(2),0xDC00);eq(['a','b'].join(high).charCodeAt(1),0xD800);
let lc=[{toLocaleString(){return high;}}];eq(lc.toLocaleString().charCodeAt(0),0xD800);
print('array-join-cycle-utf16-ok');
