function check(v,m){if(!v)throw Error(m)}
async function basic(){let {x=await Promise.resolve(42)}={};let [y=await Promise.resolve(1)]=[];return x+y;}
async function ordered(){let release;const pending=new Promise(r=>release=r);let log=[];let item={get x(){log.push('get x');return undefined},get y(){log.push('get y');return 9}};let p=(async()=>{let {x=await pending,y}=item;check(x===7&&y===9,'bindings');log.push('done')})();check(log.join(',')==='get x','park at default');release(7);await p;check(log.join(',')==='get x,get y,done','getter order');}
async function close(){let log=[];let reason={};const iter={ [Symbol.iterator](){return this},next(){log.push('next');return {value:undefined,done:false}},return(){log.push('close');throw Error('secondary')}};try{let [x=await Promise.reject(reason)]=iter;throw Error('missing rejection')}catch(e){check(e===reason,'original rejection')}check(log.join(',')==='next,close','close once')}
async function gen(){let x;async function* g(){for await ({x=yield} of [{}]) {check(x===3,'yield default')}}let it=g();let r=await it.next();check(r.value===undefined&&r.done===false,'yield suspended');r=await it.next(3);check(r.done===true&&x===3,'yield resumed');}
async function run(){check(await basic()===43,'basic');await ordered();await close();await gen();print('ASYNC_PATTERN_OK')}
run().catch(e=>{print('FAIL',e.message);throw e});
