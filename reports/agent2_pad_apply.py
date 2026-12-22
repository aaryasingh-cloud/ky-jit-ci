#!/usr/bin/env python3
from pathlib import Path

def edit(name, old, new, n=1):
    p=Path(name); s=p.read_text()
    count=s.count(old)
    if count!=n: raise RuntimeError(f"Expected {n} {name} anchor, found {count}: {old[:80]!r}")
    p.write_text(s.replace(old,new,n))
    print("PATCH",name)

# One backend-neutral StringPad core, without AST/heap/VM dependencies.
edit("src/runtime/string.rs",
     "/// Return the Unicode code point beginning at an ECMAScript code-unit index.",
     """/// Maximum String length accepted by the current runtime. This is a
/// resource limit, not ToLength's ECMAScript 2**53-1 conversion ceiling.
pub const MAX_STRING_CODE_UNITS: usize = 536_870_911;

/// ECMAScript StringPad after all observable coercions have completed.
/// Input and output are lossless UTF-16; truncation may produce a lone
/// surrogate. May allocate, but calls no guest code and has no heap pointers.
pub fn pad_units(source: &[u16], target: usize, fill: &[u16], start: bool)
    -> Result<Vec<u16>, String>
{
    if target <= source.len() || fill.is_empty() {
        return Ok(source.to_vec());
    }
    if target > MAX_STRING_CODE_UNITS {
        return Err("RangeError: Invalid string length".into());
    }
    let need = target - source.len();
    let mut result = Vec::new();
    result.try_reserve_exact(target)
        .map_err(|_| "RangeError: Invalid string length".to_string())?;
    if !start {
        result.extend_from_slice(source);
    }
    // Copy repeated UTF-16 slices rather than decoding Unicode scalars or
    // repeatedly allocating intermediate string representations.
    let mut left = need;
    while left != 0 {
        let take = left.min(fill.len());
        result.extend_from_slice(&fill[..take]);
        left -= take;
    }
    if start {
        result.extend_from_slice(source);
    }
    Ok(result)
}

/// Return the Unicode code point beginning at an ECMAScript code-unit index.""")
edit("src/runtime/string.rs",
     "pub fn pad_units(source: &[u16], target: usize, fill: &[u16], start: bool)",
     "pub fn pad_units(source: &[u16], target: usize, fill: &[u16], start: bool)")
# Test the canonical helper, including exact surrogate half preservation.
p=Path("src/runtime/string.rs")
s=p.read_text()
s += """
#[cfg(test)]
mod agent2_padding_tests {
    use super::*;
    #[test]
    fn preserves_utf16_partial_pairs_and_direction() {
        assert_eq!(pad_units(&[65],3,&[0xd83d,0xde00],true).unwrap(),vec![0xd83d,0xde00,65]);
        assert_eq!(pad_units(&[65],2,&[0xd83d,0xde00],false).unwrap(),vec![65,0xd83d]);
        assert_eq!(pad_units(&[65],5,&[66,67],true).unwrap(),vec![66,67,66,67,65]);
        assert_eq!(pad_units(&[65],5,&[],true).unwrap(),vec![65]);
        assert_eq!(pad_units(&[65],1,&[32],true).unwrap(),vec![65]);
        assert!(pad_units(&[65],MAX_STRING_CODE_UNITS+1,&[32],true).is_err());
    }
}
"""
p.write_text(s)
print("PATCH",p)

# Remove duplicated padding algorithm from reference interpreter: conversions
# remain there, the actual algorithm is from runtime::string.
edit("src/reference/interpreter/utf16_string.rs",
"""                if fill.is_empty(){return Ok(Some(Value::from_utf16_units(u.to_vec())));}
                if max>536870911{return Err("RangeError: Invalid string length".into());}
                let mut out=Vec::new();
                out.try_reserve_exact(max).map_err(|_|"RangeError: Invalid string length")?;
                if m=="padEnd"{out.extend_from_slice(u);}
                out.extend(fill.iter().copied().cycle().take(max-u.len()));
                if m=="padStart"{out.extend_from_slice(u);}
                Value::from_utf16_units(out)""",
"""                Value::from_utf16_units(crate::runtime::string::pad_units(u,max,&fill,m=="padStart")?)""")

# VM primitive adapter preserves the source/filler as UTF-16 values.
edit("src/vm/ops_strings.rs",
"""    pub fn vm_string_well_formed(&mut self,src:Value,convert:bool)->Result<Value,String>{""",
"""    /// After ToString/ToLength callbacks settle, execute the same
    /// backend-neutral StringPad primitive used by the reference interpreter.
    pub fn vm_string_pad_units(&self,source:Value,target:usize,fill:Value,start:bool)
        -> Result<Value,String>
    {
        let source=source.string_units().ok_or("InternalError: StringPad source not string")?;
        let fill=fill.string_units().ok_or("InternalError: StringPad fill not string")?;
        Ok(Value::from_utf16_units(crate::runtime::string::pad_units(&source,target,&fill,start)?))
    }

    pub fn vm_string_well_formed(&mut self,src:Value,convert:bool)->Result<Value,String>{""")

# Real own String prototype functions.
edit("src/vm/ops_classes.rs",
    'for m in ["trim","trimStart","trimEnd","trimLeft","trimRight"]{',
    'for m in ["trim","trimStart","trimEnd","trimLeft","trimRight","padStart","padEnd"]{')

edit("src/vm/ops_objects.rs",
    '&& !matches!(method,"String.trim"|"String.trimStart"|"String.trimEnd")',
    '&& !matches!(method,"String.trim"|"String.trimStart"|"String.trimEnd"|"String.padStart"|"String.padEnd")')
edit("src/vm/ops_objects.rs",
    '    "String.trim" | "String.trimStart" | "String.trimEnd" => 0,',
    '    "String.trim" | "String.trimStart" | "String.trimEnd" => 0,\n    "String.padStart" | "String.padEnd" => 1,')

# String.prototype.call/apply/detached receiver is dynamic this.
edit("src/vm/interpreter.rs",
    'matches!(method.as_str(),"String.trim"|"String.trimStart"|"String.trimEnd");',
    'matches!(method.as_str(),"String.trim"|"String.trimStart"|"String.trimEnd"|"String.padStart"|"String.padEnd");')
edit("src/vm/interpreter.rs",
    'matches!(method.as_str(),"String.trim"|"String.trimStart"|"String.trimEnd"|"Symbol.valueOf"',
    'matches!(method.as_str(),"String.trim"|"String.trimStart"|"String.trimEnd"|"String.padStart"|"String.padEnd"|"Symbol.valueOf"')

# VM continuation state: all Value fields are relocated in precise GC.
edit("src/vm/ops_async.rs",
    '    StringTrim{leading:bool,trailing:bool},',
    '    StringTrim{leading:bool,trailing:bool},\n    StringPad{text:Value,length:Value,fill:Value,max:usize,start:bool,phase:u8},')
edit("src/vm/ops_async.rs",
    '            Self::SetDone|Self::StringTrim{..}|Self::ToStringTag{..}=>{},',
    '            Self::StringPad{text,length,fill,..}=>{f(text);f(length);f(fill);},\n            Self::SetDone|Self::StringTrim{..}|Self::ToStringTag{..}=>{},',
    n=2)
# Previous replacement same on both visit functions, need second one as mutable f:
p=Path("src/vm/ops_async.rs")
s=p.read_text()
anchor='Self::StringPad{text,length,fill,..}=>{f(text);f(length);f(fill);},'
assert s.count(anchor)==2
# Rust visit_values_mut accepts &mut, same f(text) inferred &mut.
# VM-facing methods ahead of existing pure string conversion completion.
anchor='    fn vm_finish_string_value(&self,v:Value)->Result<BuiltinOutcome,String>{'
assert s.count(anchor)==1
pad_methods="""    // StringPad is an explicit, rooted three-phase operation. A completed
    // receiver/length/fill coercion is never rerun after a guest callback.
    fn string_pad_start(&mut self,module:&BytecodeModule,receiver:Value,argv:Vec<Value>,start:bool)
        -> Result<BuiltinOutcome,String>
    {
        if matches!(receiver,Value::Null|Value::Undefined){
            return Err("TypeError: nullish string receiver".into());
        }
        let length=argv.first().cloned().unwrap_or(Value::Undefined);
        let fill=argv.get(1).cloned().unwrap_or(Value::Undefined);
        if self.reflect_object(&receiver){
            return self.reflect_callback(module,ReflectContinuation::StringPad{
                text:Value::Undefined,length,fill,max:0,start,phase:0,
            },Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},
              Value::Undefined,vec![receiver]);
        }
        let BuiltinOutcome::Direct(text)=self.vm_finish_string_value(receiver)? else{
            return Err("InternalError: primitive StringPad conversion suspended".into());
        };
        self.string_pad_length(module,text,length,fill,start)
    }
    fn string_pad_length(&mut self,module:&BytecodeModule,text:Value,length:Value,fill:Value,start:bool)
        -> Result<BuiltinOutcome,String>
    {
        if self.reflect_object(&length){
            return self.reflect_callback(module,ReflectContinuation::StringPad{
                text,length:Value::Undefined,fill,max:0,start,phase:1,
            },Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()},
              Value::Undefined,vec![length]);
        }
        self.string_pad_fill(module,text,length,fill,start)
    }
    fn string_pad_fill(&mut self,module:&BytecodeModule,text:Value,length:Value,fill:Value,start:bool)
        -> Result<BuiltinOutcome,String>
    {
        // ToLength is ToIntegerOrInfinity clamped to 2**53-1.  Detect
        // BigInt before parsing the numeric primitive; ToNumber(BigInt) throws.
        if crate::vm::helpers::bigint_digits(&self.heap,&length).is_some(){
            return Err("TypeError: Cannot convert BigInt to number".into());
        }
        let n=match &length{
            Value::Utf16String(units)=>String::from_utf16(units).ok()
                .map(|s|crate::runtime::number::string_to_number(&s))
                .unwrap_or(f64::NAN),
            _=>crate::runtime::coercion::primitive_to_number(&length)
                .ok_or("TypeError: StringPad ToLength needs primitive")??,
        };
        let max=if n.is_nan()||n<=0.0 {0} else {n.trunc().min(9_007_199_254_740_991.0) as usize};
        let source_len=text.string_units().ok_or("InternalError: StringPad source")?.len();
        // Per spec: do NOT coerce fillString at all if no padding needed.
        if max<=source_len{return Ok(BuiltinOutcome::Direct(text));}
        if matches!(fill,Value::Undefined){
            return self.string_pad_done(text,max,Value::String(" ".into()),start);
        }
        if self.reflect_object(&fill){
            return self.reflect_callback(module,ReflectContinuation::StringPad{
                text,length:Value::Undefined,fill:Value::Undefined,max,start,phase:2,
            },Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},
              Value::Undefined,vec![fill]);
        }
        let BuiltinOutcome::Direct(fill)=self.vm_finish_string_value(fill)? else{
            return Err("InternalError: StringPad fill conversion suspended".into());
        };
        self.string_pad_done(text,max,fill,start)
    }
    fn string_pad_done(&mut self,text:Value,max:usize,fill:Value,start:bool)
        -> Result<BuiltinOutcome,String>
    {
        Ok(BuiltinOutcome::Direct(self.vm_string_pad_units(text,max,fill,start)?))
    }
"""
s=s.replace(anchor,pad_methods+anchor,1)
p.write_text(s)
print("PATCH",p,"methods")

edit("src/vm/ops_async.rs",
    '            "String.isWellFormed"|"String.toWellFormed" =>',
    '            "String.padStart"|"String.padEnd" => self.string_pad_start(module,receiver,argv,method=="String.padStart"),\n            "String.isWellFormed"|"String.toWellFormed" =>')
edit("src/vm/ops_async.rs",
    '            ReflectContinuation::StringTrim{leading,trailing}=>{\n                Ok(BuiltinOutcome::Direct(self.vm_string_trim(v,leading,trailing)?))\n            },',
    '''            ReflectContinuation::StringTrim{leading,trailing}=>{
                Ok(BuiltinOutcome::Direct(self.vm_string_trim(v,leading,trailing)?))
            },
            ReflectContinuation::StringPad{text,length,fill,max,start,phase}=>match phase{
                0=>self.string_pad_length(module,v,length,fill,start),
                1=>self.string_pad_fill(module,text,v,fill,start),
                2=>self.string_pad_done(text,max,v,start),
                _=>Err("InternalError: invalid StringPad continuation".into()),
            },''')
print("AGENT2_STRING_PAD_PATCH_APPLIED")
