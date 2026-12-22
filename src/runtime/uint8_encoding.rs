//! Shared Uint8Array text-encoding semantic family, migrated from the
//! reference interpreter. Both execution tiers use these algorithms.
use crate::runtime::value::Value;
use crate::runtime::buffer::BufferTable;
const STD:&[u8;64]=b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const URL:&[u8;64]=b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
fn ws(b:u8)->bool{matches!(b,b' '|b'\t'|b'\n'|b'\r'|0x0c)}
fn hex(b:u8)->Option<u8>{match b{b'0'..=b'9'=>Some(b-b'0'),b'a'..=b'f'=>Some(b-b'a'+10),b'A'..=b'F'=>Some(b-b'A'+10),_=>None}}
pub struct Decoded{pub read:usize,pub bytes:Vec<u8>,pub error:bool}
pub fn decode_hex(s:&[u16],max:usize)->Decoded{
    let b=s.iter().map(|&u|u8::try_from(u).unwrap_or(255)).collect::<Vec<_>>();let mut out=Decoded{read:0,bytes:vec![],error:false};
    if s.len()%2!=0{out.error=true;return out;}
    while out.read<b.len()&&out.bytes.len()<max{
        let i=out.read;
        match (b.get(i).copied().and_then(hex),b.get(i+1).copied().and_then(hex)){
            (Some(a),Some(b))=>{out.bytes.push(a*16+b);out.read+=2;},
            _=>{out.error=true;break;}
        }
    }out
}
fn digit(b:u8,url:bool)->Option<u8>{match b{
    b'A'..=b'Z'=>Some(b-b'A'),b'a'..=b'z'=>Some(b-b'a'+26),b'0'..=b'9'=>Some(b-b'0'+52),
    b'+' if !url=>Some(62),b'/' if !url=>Some(63),b'-' if url=>Some(62),b'_' if url=>Some(63),_=>None
}}
pub fn decode64(s:&[u16],max:usize,url:bool,mode:&str)->Decoded{
    let b=s.iter().map(|&u|u8::try_from(u).unwrap_or(255)).collect::<Vec<_>>();let mut out=Decoded{read:0,bytes:Vec::new(),error:false};
    if max==0{return out;}
    let(mut pos,mut n)=(0,0);let mut chunk=[0u8;4];
    loop{
        while pos<b.len()&&ws(b[pos]){pos+=1;}
        if pos==b.len(){
            if n==0{out.read=pos;return out;}
            if mode=="stop-before-partial"{return out;}
            if mode=="strict"||n==1{out.error=true;return out;}
            if n-1>max-out.bytes.len(){return out;}
            out.bytes.push(chunk[0]<<2|chunk[1]>>4);
            if n==3{out.bytes.push(chunk[1]<<4|chunk[2]>>2);}
            out.read=pos;return out;
        }
        let c=b[pos];pos+=1;
        if c==b'='{
            if n<2{out.error=true;return out;}
            if n==2{
                while pos<b.len()&&ws(b[pos]){pos+=1;}
                if pos==b.len()&&mode=="stop-before-partial"{return out;}
                if b.get(pos)!=Some(&b'='){out.error=true;return out;}
                pos+=1;
            }
            while pos<b.len()&&ws(b[pos]){pos+=1;}
            if pos!=b.len(){out.error=true;return out;}
            if mode=="strict"&&((n==2&&chunk[1]&15!=0)||(n==3&&chunk[2]&3!=0)){out.error=true;return out;}
            if n-1>max-out.bytes.len(){return out;}
            out.bytes.push(chunk[0]<<2|chunk[1]>>4);
            if n==3{out.bytes.push(chunk[1]<<4|chunk[2]>>2);}
            out.read=pos;return out;
        }
        let Some(v)=digit(c,url)else{out.error=true;return out;};
        if n>=2&&n>max-out.bytes.len(){return out;}
        chunk[n]=v;n+=1;
        if n==4{
            if max-out.bytes.len()<3{return out;}
            out.bytes.extend([chunk[0]<<2|chunk[1]>>4,chunk[1]<<4|chunk[2]>>2,chunk[2]<<6|chunk[3]]);
            n=0;out.read=pos;
            if out.bytes.len()==max{return out;}
        }
    }
}
pub fn encode64(bytes:&[u8],url:bool,omit:bool)->String{
    let alphabet=if url{URL}else{STD};
    let mut s=String::with_capacity((bytes.len()+2)/3*4);
    for chunk in bytes.chunks(3){
        let a=chunk[0];let b=chunk.get(1).copied().unwrap_or(0);let c=chunk.get(2).copied().unwrap_or(0);
        s.push(alphabet[(a>>2)as usize]as char);
        s.push(alphabet[((a&3)<<4|b>>4)as usize]as char);
        if chunk.len()>1{s.push(alphabet[((b&15)<<2|c>>6)as usize]as char);}else if !omit{s.push('=');}
        if chunk.len()>2{s.push(alphabet[(c&63)as usize]as char);}else if !omit{s.push('=');}
    }s
}

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum EncodingOp{FromBase64,FromHex,ToBase64,ToHex,SetFromBase64,SetFromHex}
impl EncodingOp{
    pub fn parse(m:&str)->Result<Self,String>{Ok(match m{
        "fromBase64"=>Self::FromBase64,"fromHex"=>Self::FromHex,
        "toBase64"=>Self::ToBase64,"toHex"=>Self::ToHex,
        "setFromBase64"=>Self::SetFromBase64,"setFromHex"=>Self::SetFromHex,
        _=>return Err("unknown Uint8Array encoding operation".into()),
    })}
    pub fn is_static(self)->bool{matches!(self,Self::FromBase64|Self::FromHex)}
    pub fn encode(self)->bool{matches!(self,Self::ToBase64|Self::ToHex)}
    pub fn base64(self)->bool{matches!(self,Self::FromBase64|Self::ToBase64|Self::SetFromBase64)}
    pub fn input(self,v:Option<&Value>)->Result<Vec<u16>,String>{
        if self.encode(){return Ok(vec![]);}
        match v{
            Some(Value::String(s))=>Ok(s.encode_utf16().collect()),
            Some(Value::Utf16String(u))=>Ok(u.to_vec()),
            _=>Err("TypeError: encoding input must be String".into()),
        }
    }
}
#[derive(Debug,Clone,Copy,Default)]
pub struct EncodingOptions{pub url:bool,pub mode:ChunkMode,pub omit:bool}
#[derive(Debug,Clone,Copy,Default)]
pub enum ChunkMode{#[default] Loose,Strict,StopBeforePartial}
impl ChunkMode{
    fn name(self)->&'static str{match self{Self::Loose=>"loose",Self::Strict=>"strict",Self::StopBeforePartial=>"stop-before-partial"}}
}
pub fn alphabet(v:&Value)->Result<bool,String>{
    match v{
        Value::Undefined=>Ok(false),
        Value::String(s) if s=="base64"=>Ok(false),
        Value::String(s) if s=="base64url"=>Ok(true),
        _=>Err("TypeError: invalid alphabet".into()),
    }
}
pub fn last_chunk(v:&Value)->Result<ChunkMode,String>{
    match v{
        Value::Undefined=>Ok(ChunkMode::Loose),
        Value::String(s) if s=="loose"=>Ok(ChunkMode::Loose),
        Value::String(s) if s=="strict"=>Ok(ChunkMode::Strict),
        Value::String(s) if s=="stop-before-partial"=>Ok(ChunkMode::StopBeforePartial),
        _=>Err("TypeError: invalid lastChunkHandling".into()),
    }
}
pub fn decode(op:EncodingOp,input:&[u16],cap:usize,opts:EncodingOptions)->Decoded{
    if op.base64(){decode64(input,cap,opts.url,opts.mode.name())}else{decode_hex(input,cap)}
}
pub fn encode(op:EncodingOp,bytes:&[u8],opts:EncodingOptions)->String{
    if op.base64(){encode64(bytes,opts.url,opts.omit)}else{hex::encode(bytes)}
}
pub fn decode_static(op:EncodingOp,input:&[u16],cap:usize,opts:EncodingOptions)->Result<Vec<u8>,String>{
    let d=decode(op,input,cap,opts);
    if d.error{return Err("SyntaxError: invalid encoded string".into());}
    if d.read<input.len()&&!matches!(opts.mode,ChunkMode::StopBeforePartial){return Err("RangeError: encoded output exceeds limit".into());}
    Ok(d.bytes)
}
/// Write the valid decoded prefix even when a later input chunk is invalid.
pub fn decode_into(buffers:&mut BufferTable,id:usize,offset:usize,cap:usize,op:EncodingOp,input:&[u16],opts:EncodingOptions)->Result<(usize,usize),String>{
    let d=decode(op,input,cap,opts);
    if !buffers.write_range(id,offset,&d.bytes){return Err("TypeError: invalid Uint8Array".into());}
    if d.error{return Err("SyntaxError: invalid encoded string".into());}
    Ok((d.read,d.bytes.len()))
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn shared_encoding_family(){
        let op=EncodingOp::FromBase64;
        for len in 0..=256{
            let bytes=(0..len).map(|i|(i*37)as u8).collect::<Vec<_>>();
            for url in [false,true]{for omit in [false,true]{
                let opts=EncodingOptions{url,omit,..Default::default()};
                let text=encode(EncodingOp::ToBase64,&bytes,opts);
                assert_eq!(decode_static(op,&text.encode_utf16().collect::<Vec<_>>(),1024,opts).unwrap(),bytes);
            }}
            let text=encode(EncodingOp::ToHex,&bytes,Default::default());
            assert_eq!(decode_static(EncodingOp::FromHex,&text.encode_utf16().collect::<Vec<_>>(),1024,Default::default()).unwrap(),bytes);
        }
        let mut table=BufferTable::default();table.insert(0,vec![0;4],None);
        let result=decode_into(&mut table,0,0,4,EncodingOp::SetFromHex,&"aaffzz00".encode_utf16().collect::<Vec<_>>(),Default::default());
        assert!(result.is_err());assert_eq!(table.read_range(0,0,4).unwrap(),vec![170,255,0,0]);
        assert!(decode_static(EncodingOp::FromHex,&[0xd800,0xd800],4,Default::default()).is_err());
    }
}
