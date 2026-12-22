//! Shared well-known symbol identity table.
pub fn well_known_symbol(name: &str) -> Option<u64> {
    Some(match name {
        "toPrimitive" => u64::MAX - 1,
        "iterator" => u64::MAX - 2,
        "toStringTag" => u64::MAX - 3,
        "hasInstance" => u64::MAX - 4,
        "isConcatSpreadable" => u64::MAX - 5,
        "species" => u64::MAX - 6,
        "match" => u64::MAX - 7,
        "replace" => u64::MAX - 8,
        "search" => u64::MAX - 9,
        "split" => u64::MAX - 10,
        "unscopables" => u64::MAX - 11,
        "asyncIterator" => u64::MAX - 12,
        "dispose" => u64::MAX - 13,
        "asyncDispose" => u64::MAX - 14,
        "matchAll" => u64::MAX - 15,
        _ => return None,
    })
}

/// The reference registry's forward/reverse identity maps, keyed by exact
/// UTF-16 code units. The owner supplies the fresh-symbol counter so local
/// symbols and registered symbols always occupy one identity namespace.
#[derive(Default,Debug)]
pub struct SymbolRegistry {
    forward: std::collections::HashMap<Vec<u16>,u64>,
    reverse: std::collections::HashMap<u64,Vec<u16>>,
    local_descriptions: std::collections::HashMap<u64,Vec<u16>>,
}
impl SymbolRegistry {
    pub fn get_or_create(&mut self,key:Vec<u16>,next:&mut u64)->Result<u64,String>{
        if let Some(&id)=self.forward.get(&key){return Ok(id);}
        if *next>=u64::MAX-15{return Err("RangeError: symbol identity space exhausted".into());}
        let id=*next;
        *next+=1;
        self.forward.insert(key.clone(),id);
        self.reverse.insert(id,key);
        Ok(id)
    }
    pub fn create_local(&mut self,desc:Option<Vec<u16>>,next:&mut u64)->Result<u64,String>{
        if *next>=u64::MAX-15{return Err("RangeError: symbol identity space exhausted".into());}
        let id=*next;*next+=1;
        if let Some(desc)=desc{self.local_descriptions.insert(id,desc);}
        Ok(id)
    }

    /// ECMAScript [[Description]]; local descriptions do not participate
    /// in the global Symbol.for registry. Preserve exact UTF-16 units.
    pub fn description(&self,id:u64)->Option<Vec<u16>>{
        const NAMES:[&str;15]=["toPrimitive","iterator","toStringTag","hasInstance","isConcatSpreadable","species","match","replace","search","split","unscopables","asyncIterator","dispose","asyncDispose","matchAll"];
        if let Some(name)=NAMES.iter().find(|name|well_known_symbol(name)==Some(id)){
            return Some(format!("Symbol.{name}").encode_utf16().collect());
        }
        self.reverse.get(&id).or_else(||self.local_descriptions.get(&id)).cloned()
    }

    pub fn descriptive_string(&self,id:u64)->Vec<u16>{
        let mut units:Vec<_>="Symbol(".encode_utf16().collect();
        if let Some(desc)=self.description(id){units.extend(desc);}
        units.push(b')' as u16);units
    }

    pub fn key_for(&self,id:u64)->Option<&[u16]>{self.reverse.get(&id).map(Vec::as_slice)}
    pub fn is_registered(&self,id:u64)->bool{self.reverse.contains_key(&id)}
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn local_description_is_not_global_registry_key(){
        let mut r=SymbolRegistry::default();let mut next=1;
        let a=r.create_local(Some(vec![0xd800]),&mut next).unwrap();
        let b=r.get_or_create(vec![0xd800],&mut next).unwrap();
        let c=r.create_local(None,&mut next).unwrap();
        let d=r.create_local(Some(vec![]),&mut next).unwrap();
        assert_ne!(a,b);assert_eq!(r.description(a),Some(vec![0xd800]));
        assert_eq!(r.key_for(a),None);assert_eq!(r.key_for(b),Some(&[0xd800][..]));
        assert_eq!(r.description(c),None);assert_eq!(r.description(d),Some(vec![]));
        assert_eq!(r.description(well_known_symbol("iterator").unwrap()),Some("Symbol.iterator".encode_utf16().collect()));
        let mut expect:Vec<u16>="Symbol(".encode_utf16().collect();expect.extend([0xd800,41]);
        assert_eq!(r.descriptive_string(a),expect);
    }

    #[test]
    fn registry_preserves_utf16_identity(){
        let mut r=SymbolRegistry::default();let mut next=2;
        let a=r.get_or_create(vec![0xd800],&mut next).unwrap();
        assert_eq!(r.get_or_create(vec![0xd800],&mut next).unwrap(),a);
        let b=r.get_or_create(vec![0xfffd],&mut next).unwrap();
        assert_ne!(a,b);assert_eq!(next,4);
        assert_eq!(r.key_for(a),Some(&[0xd800][..]));
        assert!(r.is_registered(b));assert!(!r.is_registered(1));
    }
}
