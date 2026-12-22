/* Agent2 Round54 generic relational coercion differential, original JS inputs. */
const log=[];
function observe(label, value){
  const key = label;
  if(value && typeof value==='object'){
    const v = value;
    if(v.getOutput) return v.getOutput();
  }
  return String(value);
}
function run(label,fn){
  const events=[];
  try {
    const val=fn(events);
    log.push(label + '|' + String(val) + '|' + events.join(','));
  } catch(e) {
    log.push(label + '|THROW:' + (e&&e.name ? e.name : typeof e) + ':' +
      (e&&e.message ? e.message : String(e)) + '|' + events.join(','));
  }
}
for(const op of ['<','<=','>','>=']) {
 run('two-objs-'+op,ev=>{
   let x={ [Symbol.toPrimitive](hint){ev.push('left:'+hint);return 5;} };
   let y={ [Symbol.toPrimitive](hint){ev.push('right:'+hint);return 9;} };
   return op==='<'?x<y:op==='<='?x<=y:op==='>'?x>y:x>=y;
 });
 run('one-left-'+op,ev=>{
   let x={valueOf(){ev.push('valueOf');return 5;},toString(){ev.push('toString');return '7';}};
   return op==='<'?x<9:op==='<='?x<=9:op==='>'?x>9:x>=9;
 });
 run('one-right-'+op,ev=>{
   let y={valueOf(){ev.push('valueOf');return 9;}};
   return op==='<'?5<y:op==='<='?5<=y:op==='>'?5>y:5>=y;
 });
}
run('symbol-call-count',ev=>{
 let x={get [Symbol.toPrimitive](){ev.push('getSymbol');return function(h){ev.push('call:'+h);return 3;}},
        valueOf(){ev.push('valueOf');return 2;},toString(){ev.push('toString');return '2';}};
 return x<4;
});
run('symbol-null',ev=>{
 let x={[Symbol.toPrimitive]:null,valueOf(){ev.push('valueOf');return 3;}};
 return x<4;
});
run('symbol-false',ev=>({[Symbol.toPrimitive]:false,valueOf(){ev.push('valueOf');return 2;}})<4);
run('symbol-returns-object',ev=>({[Symbol.toPrimitive](hint){ev.push(hint);return {};}})<4);
run('valueOf-returns-object',ev=>{
 let x={valueOf(){ev.push('valueOf');return {}},toString(){ev.push('toString');return '5'}};
 return x<=5;
});
run('noncallable-valueOf',ev=>{
 let x={valueOf:42,toString(){ev.push('toString');return '5'}};
 return x<=5;
});
run('both-noncallable',ev=>({valueOf:42,toString:42})<5);
run('valueOf-throws',ev=>{
 let o={valueOf(){ev.push('throw-left');throw new RangeError('left-throws');}};
 return o<({valueOf(){ev.push('right');return 7}});
});
run('getter-throws',ev=>{
 let x=Object.defineProperty({},'valueOf',{get(){ev.push('get');throw new RangeError('getter-throws')}});
 return x<7;
});
run('getter-of-symbol-throws',ev=>{
 let x=Object.defineProperty({},Symbol.toPrimitive,{get(){ev.push('getSymbol');throw new RangeError('symbol-getter-throws')}});
 return x<7;
});
run('right-throws-after-left',ev=>{
 let left={valueOf(){ev.push('left');return 1}};
 let right={valueOf(){ev.push('right');throw new RangeError('right-throws')}};
 return left<=right;
});
run('reciprocal-mutation',ev=>{
 let right={valueOf(){ev.push('right');return 6}};
 let left={valueOf(){ev.push('left');right.valueOf=function(){ev.push('new-right');return 8};return 7}};
 return left<right;
});
run('relational-strings',ev=>{
 let x={[Symbol.toPrimitive](h){ev.push('left-'+h);return 'A'}};
 let y={[Symbol.toPrimitive](h){ev.push('right-'+h);return 'B'}};
 return x<y;
});
run('relational-symbol-error',ev=>{
 let x={[Symbol.toPrimitive](h){ev.push(h);return Symbol('x')}};
 return x<5;
});
run('temporal-original',ev=>{
 let x=new Temporal.Instant(100n);
 return x<x;
});
for (let i=0;i<log.length;i++) print(log[i]);
