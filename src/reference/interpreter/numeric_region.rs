//! Transactional register execution for bounded, non-reentrant numeric regions.
//! Not native code: the reusable register IR removes AST traversal and name
//! lookup from the loop. All writes are staged; failed guards replay nothing.
use super::{BinOp,Expr,Interpreter,ObjectRef,Stmt,UnOp,UpdateOp,Value};
use crate::vm::helpers::proto_of;
const MAX_ARRAY:usize=512;
const MAX_OPS:usize=768;
type R=usize;
#[derive(Clone,Copy)]
enum S { N(f64), B(bool), U }
impl S {
    fn runtime(v:&Value)->Option<Self>{Some(match v{Value::Number(n)=>Self::N(*n),Value::Bool(b)=>Self::B(*b),Value::Undefined=>Self::U,_=>return None})}
    fn literal(v:&Value)->Option<Self>{match v{Value::Int(n)=>Some(Self::N(*n as f64)),Value::Float(n)=>Some(Self::N(*n)),_=>Self::runtime(v)}}
    fn value(self)->Value{match self{Self::N(n)=>Value::Number(n),Self::B(b)=>Value::Bool(b),Self::U=>Value::Undefined}}
    fn num(self)->f64{match self{Self::N(n)=>n,Self::B(b)=>if b{1.0}else{0.0},Self::U=>f64::NAN}}
    fn truth(self)->bool{match self{Self::N(n)=>n!=0.0&&!n.is_nan(),Self::B(b)=>b,Self::U=>false}}
    fn index(self)->Option<usize>{let Self::N(n)=self else{return None};if n>=0.0&&n<(MAX_ARRAY as f64)&&n.fract()==0.0{Some(n as usize)}else{None}}
}
#[derive(Clone,Copy)]
enum Op { Copy(R,R), Bin(R,BinOp,R,R), Unary(R,UnOp,R), Read(R,usize,R), Write(usize,R,R), Branch(R,usize), Jump(usize) }
struct Binding { env:usize, name:String, reg:R, written:bool }
struct Array { object:ObjectRef, slots:Vec<Option<S>>, initial:usize, dirty:[bool;MAX_ARRAY], writable:bool, created:bool }
struct Plan { regs:Vec<S>, code:Vec<Op>, bindings:Vec<Binding>, arrays:Vec<Array>, induction:R, last:R, undef:R, fn_env:usize }
fn resolve(i:&Interpreter,n:&str)->Option<usize>{
    if matches!(n,"arguments"|"this"|"import")||n.starts_with('«'){return None;}
    let mut at=Some(i.current_env);
    while let Some(e)=at{
        if e==0||i.envs[e].with_obj.is_some(){return None;}
        if i.envs[e].vars.contains_key(n){return Some(e);}
        at=i.envs[e].parent;
    }
    None
}
fn clean_array(i:&Interpreter,o:ObjectRef)->bool{
    let ob=i.heap.get(o);
    i.heap.get_shape(ob.shape_id).is_some_and(|s|s.name=="Array"&&s.field_names.is_empty()&&s.flags&0x10!=0)
        &&!i.proto_overrides.contains_key(&o.0)
        &&ob.fields.len()<=MAX_ARRAY
        &&!i.array_logical_lengths.contains_key(&o.0)
        &&i.array_holes.get(&o.0).is_none_or(|h|h.iter().all(|k|*k<ob.fields.len()))
        &&i.array_named.get(&o.0).is_none_or(|m|m.is_empty())
}
fn clean_index_prototypes(i:&Interpreter,o:ObjectRef)->bool{
    let Some(p)=i.array_proto else{return false};
    let Some(b)=i.object_proto else{return false};
    let clean=|k:&str|super::canonical_index(k.strip_prefix("«get»").or_else(||k.strip_prefix("«set»")).unwrap_or(k)).is_none();
    proto_of(i.heap.get(o))==Some(p)&&proto_of(i.heap.get(p))==Some(b)&&proto_of(i.heap.get(b)).is_none()
        && i.null_prototype_objects.contains(&b.0)
        && ![o,p,b].iter().any(|x|i.proto_overrides.contains_key(&x.0))
        &&i.heap.get_shape(i.heap.get(p).shape_id).is_some_and(|s|s.name=="ArrayPrototype"&&s.field_names.is_empty())
        &&i.heap.get(p).fields.is_empty()
        &&i.heap.get_shape(i.heap.get(b).shape_id).is_some_and(|s|s.name=="ObjectPrototype"&&s.field_names.iter().all(|k|clean(k)))
        &&[p,b].iter().all(|x|i.array_named.get(&x.0).is_none_or(|m|m.keys().all(|k|clean(k))))
}
impl Plan {
    fn reg(&mut self,v:S)->R{let r=self.regs.len();self.regs.push(v);r}
    fn temp(&mut self)->R{self.reg(S::U)}
    fn binding(&mut self,i:&Interpreter,n:&str,write:bool,decl:bool)->Option<R>{
        let e=resolve(i,n)?;
        if decl&&e!=self.fn_env{return None;}
        if write&&(i.envs[e].constants.contains(n)||i.envs[e].name_binding.as_deref()==Some(n)){return None;}
        if let Some(b)=self.bindings.iter_mut().find(|b|b.env==e&&b.name==n){
            if write&&b.reg==self.induction{return None;}
            b.written|=write;return Some(b.reg)
        }
        let v=S::runtime(i.envs[e].vars.get(n)?)?;
        let r=self.reg(v);
        self.bindings.push(Binding{env:e,name:n.into(),reg:r,written:write});
        Some(r)
    }
    fn arr(&mut self,i:&Interpreter,e:&Expr,write:bool)->Option<usize>{
        let Expr::Var(n)=e else{return None};
        // An object binding cannot also be a numeric destination in this plan.
        let env=resolve(i,n)?;
        let Value::Object(o)=i.envs[env].vars.get(n)? else{return None};
        if let Some((j,a))=self.arrays.iter_mut().enumerate().find(|(_,a)|a.object==*o){
            a.writable|=write;return Some(j);
        }
        if !clean_array(i,*o)||self.arrays.len()>=8{return None;}
        let holes=i.array_holes.get(&o.0);
        if holes.is_some_and(|h|!h.is_empty())&&!clean_index_prototypes(i,*o){return None;}
        let slots=i.heap.get(*o).fields.iter().enumerate().map(|(k,v)|{
            if holes.is_some_and(|h|h.contains(&k)){Some(None)}else{S::runtime(v).map(Some)}
        }).collect::<Option<Vec<_>>>()?;
        let initial=slots.len();let j=self.arrays.len();
        self.arrays.push(Array{object:*o,slots,initial,dirty:[false;MAX_ARRAY],writable:write,created:false});
        Some(j)
    }
    fn expr(&mut self,i:&Interpreter,e:&Expr)->Option<R>{
        if self.code.len()>MAX_OPS{return None;}
        match e{
            Expr::Const(v)=>Some(self.reg(S::literal(v)?)),
            Expr::Var(n)=>{let r=self.binding(i,n,false,false)?;let d=self.temp();self.code.push(Op::Copy(d,r));Some(d)}
            Expr::Unary{op,arg} if matches!(op,UnOp::Neg|UnOp::Plus|UnOp::Not|UnOp::BitNot)=>{
                let a=self.expr(i,arg)?;let d=self.temp();self.code.push(Op::Unary(d,*op,a));Some(d)
            }
            Expr::Binary{op,left,right} if matches!(op,BinOp::Add|BinOp::Sub|BinOp::Mul|BinOp::Div|BinOp::Mod|BinOp::Eq|BinOp::Ne|BinOp::LooseEq|BinOp::LooseNe|BinOp::Lt|BinOp::Le|BinOp::Gt|BinOp::Ge|BinOp::BitAnd|BinOp::BitOr|BinOp::BitXor|BinOp::Shl|BinOp::Shr|BinOp::UShr)=>{
                let a=self.expr(i,left)?;let b=self.expr(i,right)?;let d=self.temp();self.code.push(Op::Bin(d,*op,a,b));Some(d)
            }
            Expr::GetProp{obj,key}=>{let a=self.arr(i,obj,false)?;let k=self.expr(i,key)?;let d=self.temp();self.code.push(Op::Read(d,a,k));Some(d)}
            Expr::Assign{target,op:None,value}=>{
                match target.as_ref(){
                    Expr::Var(n)=>{let d=self.binding(i,n,true,false)?;let v=self.expr(i,value)?;self.code.push(Op::Copy(d,v));Some(v)}
                    Expr::GetProp{obj,key}=>{let a=self.arr(i,obj,true)?;let k=self.expr(i,key)?;let v=self.expr(i,value)?;self.code.push(Op::Write(a,k,v));Some(v)}
                    _=>None
                }
            }
            _=>None
        }
    }
    fn stmt(&mut self,i:&Interpreter,s:&Stmt)->Option<()>{
        if self.code.len()>MAX_OPS{return None;}
        match s{
            Stmt::Var{name,init}=>{let d=self.binding(i,name,true,true)?;let v=self.expr(i,init)?;self.code.push(Op::Copy(d,v));}
            Stmt::VarHoist{name}=>{self.binding(i,name,false,true)?;}
            Stmt::Expr(e)=>{let v=self.expr(i,e)?;self.code.push(Op::Copy(self.last,v));}
            Stmt::Seq(ss)|Stmt::Block(ss)=>{
                if !Interpreter::stmt_empty_completion(s){self.code.push(Op::Copy(self.last,self.undef));}
                for s in ss{self.stmt(i,s)?;}
            }
            Stmt::If{cond,then,else_}=>{
                let c=self.expr(i,cond)?;
                self.code.push(Op::Copy(self.last,self.undef));
                let at=self.code.len();self.code.push(Op::Branch(c,0));
                self.stmt(i,then)?;
                let j=self.code.len();self.code.push(Op::Jump(0));
                self.code[at]=Op::Branch(c,self.code.len());
                if let Some(s)=else_{self.stmt(i,s)?;}
                self.code[j]=Op::Jump(self.code.len());
            }
            _=>return None
        }
        Some(())
    }
    fn run(&mut self,start:f64,delta:f64,count:usize)->Option<()>{
        use BinOp::*;
        for t in 0..count{
            // Preserve the initial negative zero: adding +0 to -0
            // would change the observable first iteration.
            self.regs[self.induction]=S::N(if t==0{start}else{start+delta*t as f64});self.regs[self.last]=S::U;
            let mut pc=0;
            while let Some(op)=self.code.get(pc).copied(){
                pc+=1;
                match op{
                    Op::Copy(d,r)=>self.regs[d]=self.regs[r],
                    Op::Unary(d,op,r)=>{let a=self.regs[r];self.regs[d]=match op{UnOp::Neg=>S::N(-a.num()),UnOp::Plus=>S::N(a.num()),UnOp::Not=>S::B(!a.truth()),UnOp::BitNot=>S::N((!Interpreter::f64_to_int32(a.num())) as f64),_=>return None};}
                    Op::Bin(d,op,l,r)=>{
                        let a=self.regs[l];let b=self.regs[r];let x=a.num();let y=b.num();
                        self.regs[d]=match op{
                            Add=>S::N(x+y),Sub=>S::N(x-y),Mul=>S::N(x*y),Div=>S::N(x/y),Mod=>S::N(x%y),
                            Lt=>S::B(x<y),Le=>S::B(x<=y),Gt=>S::B(x>y),Ge=>S::B(x>=y),
                            Eq|Ne|LooseEq|LooseNe=>{
                                let equal=match (a,b){(S::U,S::U)=>true,(S::N(x),S::N(y))=>x==y,(S::B(x),S::B(y))=>x==y,(S::U,_)|(_,S::U)=>false,_=>matches!(op,LooseEq|LooseNe)&&x==y};
                                S::B(equal==matches!(op,Eq|LooseEq))
                            }
                            BitAnd|BitOr|BitXor|Shl|Shr|UShr=>{
                                let x=Interpreter::f64_to_int32(x);let y=Interpreter::f64_to_int32(y);let k=(y as u32)&31;
                                S::N(match op{BitAnd=>(x&y) as f64,BitOr=>(x|y) as f64,BitXor=>(x^y) as f64,Shl=>x.wrapping_shl(k) as f64,Shr=>(x>>k) as f64,UShr=>((x as u32)>>k) as f64,_=>return None})
                            }
                            _=>return None
                        };
                    }
                    Op::Read(d,a,k)=>{let k=self.regs[k].index()?;self.regs[d]=self.arrays[a].slots.get(k)?.unwrap_or(S::U);}
                    Op::Write(a,k,v)=>{let k=self.regs[k].index()?;let a=&mut self.arrays[a];let v=self.regs[v];
                        if k>a.slots.len(){return None;}
                        if k==a.slots.len(){a.slots.push(Some(v));a.created=true;}
                        else{a.created|=a.slots[k].is_none();a.slots[k]=Some(v);}
                        a.dirty[k]=true;
                    }
                    Op::Branch(c,to)=>if !self.regs[c].truth(){pc=to;},
                    Op::Jump(to)=>pc=to,
                }
            }
        }
        self.regs[self.induction]=S::N(start+delta*count as f64);Some(())
    }
}
impl Interpreter {
    pub(super) fn try_numeric_region(&mut self,cond:Option<&Expr>,update:Option<&Expr>,body:&Stmt)->Option<Value>{
        // Opt-in during validation. The baseline interpreter is unchanged
        // when the candidate tier is disabled.
        if std::env::var_os("JX_ENABLE_NUMERIC_REGION").is_none()||self.ever_with||!self.module_imports.is_empty()||!self.module_namespaces.is_empty(){return None;}
        let Expr::Binary{op,left,right}=cond? else{return None};
        let Expr::Var(n)=left.as_ref() else{return None};
        let Expr::Const(v)=right.as_ref() else{return None};
        let S::N(bound)=S::literal(v)? else{return None};
        let Expr::Update{op:inc,arg,..}=update? else{return None};
        if !matches!(arg.as_ref(),Expr::Var(k) if k==n){return None;}
        let env=resolve(self,n)?;
        if self.envs[env].constants.contains(n)||self.envs[env].name_binding.as_deref()==Some(n){return None;}
        let Value::Number(start)=*self.envs[env].vars.get(n)? else{return None};
        if !start.is_finite()||!bound.is_finite()||start.fract()!=0.0||bound.fract()!=0.0||start.abs()>1e12||bound.abs()>1e12{return None;}
        let (delta,count)=match (inc,op){(UpdateOp::Inc,BinOp::Lt)=>(1.0,bound-start),(UpdateOp::Inc,BinOp::Le)=>(1.0,bound-start+1.0),(UpdateOp::Dec,BinOp::Gt)=>(-1.0,start-bound),(UpdateOp::Dec,BinOp::Ge)=>(-1.0,start-bound+1.0),_=>return None};
        if !(16.0..=4096.0).contains(&count){return None;}
        let mut fn_env=self.current_env;
        while !self.envs[fn_env].is_fn{fn_env=self.envs[fn_env].parent?;}
        if fn_env==0||env!=fn_env{return None;}
        let mut p=Plan{regs:vec![S::N(start),S::U,S::U],code:Vec::new(),bindings:vec![Binding{env,name:n.clone(),reg:0,written:true}],arrays:Vec::new(),induction:0,last:1,undef:2,fn_env};
        p.stmt(self,body)?;
        if p.code.len()>MAX_OPS||p.regs.len()>MAX_OPS||p.arrays.is_empty(){return None;}
        p.run(start,delta,count as usize)?;
        // Validate all staged writes before any observable change. Any
        // failed descriptor/prototype guard discards the entire transaction.
        for a in &p.arrays{
            if !a.writable{continue;}
            if a.created&&(self.non_extensible.contains(&a.object.0)||!clean_index_prototypes(self,a.object)){return None;}
            if a.slots.len()>a.initial&&!self.own_attrs(&Value::Object(a.object),"length").0{return None;}
            for (k,dirty) in a.dirty.iter().enumerate(){
                if *dirty&&self.property_attrs.contains_key(&(a.object.0,k.to_string())){return None;}
            }
        }
        // Reserve before publishing any changes.
        for a in &p.arrays{
            if a.writable{self.heap.get_mut(a.object).fields.try_reserve(a.slots.len().saturating_sub(a.initial)).ok()?;}
        }
        for a in &p.arrays{
            if a.writable{
                let fields=&mut self.heap.get_mut(a.object).fields;
                for (k,v) in a.slots.iter().enumerate(){
                    if k>=fields.len(){fields.push(v.expect("append staged").value());}
                    else if a.dirty[k]{fields[k]=v.expect("write staged").value();}
                }
                if let Some(holes)=self.array_holes.get_mut(&a.object.0){
                    holes.retain(|k|!a.dirty[*k]);
                }
            }
        }
        for b in &p.bindings{if b.written{*self.envs[b.env].vars.get_mut(&b.name).unwrap()=p.regs[b.reg].value();}}
        if std::env::var_os("JX_TRACE_NUMERIC_REGION").is_some(){eprintln!("jx: numeric register region: {} iterations, {} ops",count,p.code.len());}
        Some(p.regs[p.last].value())
    }
}
