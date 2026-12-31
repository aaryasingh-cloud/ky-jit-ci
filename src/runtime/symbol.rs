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
///
/// Local descriptions live in ONE packed arena rather than a `Vec<u16>` per
/// symbol. A local symbol is a bare `u64` id with no GC edge, so nothing can
/// tell this table when the symbol dies — the engine's symbol identity space
/// is immortal by design (`gc::generational::intern_symbol` roots every
/// symbol "never collected"), which means a description must be kept for the
/// process lifetime and cannot be reclaimed without making symbols
/// GC-managed values. What CAN be removed is the per-symbol allocation: an
/// owned `Vec` per described symbol cost ~82 B/symbol measured (20 k vs
/// 200 k `Symbol("d"+i)`: 18 752 -> 33 100 KiB RSS), and the arena replaces
/// it with an 8-byte `(offset, len)` pair plus 2 bytes per UTF-16 unit.
#[derive(Default,Debug)]
pub struct SymbolRegistry {
    forward: std::collections::HashMap<Vec<u16>,u64>,
    reverse: std::collections::HashMap<u64,Vec<u16>>,
    /// Local symbol id -> `(offset, len)` into `desc_arena`.
    local_descriptions: std::collections::HashMap<u64,(u32,u32)>,
    /// One packed UTF-16 buffer shared by every local description.
    desc_arena: Vec<u16>,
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
        if let Some(desc)=desc{
            let offset=u32::try_from(self.desc_arena.len())
                .map_err(|_|"RangeError: symbol description space exhausted".to_owned())?;
            let len=u32::try_from(desc.len())
                .map_err(|_|"RangeError: symbol description space exhausted".to_owned())?;
            self.desc_arena.extend_from_slice(&desc);
            self.local_descriptions.insert(id,(offset,len));
        }
        Ok(id)
    }

    /// ECMAScript [[Description]]; local descriptions do not participate
    /// in the global Symbol.for registry. Preserve exact UTF-16 units.
    pub fn description(&self,id:u64)->Option<Vec<u16>>{
        const NAMES:[&str;15]=["toPrimitive","iterator","toStringTag","hasInstance","isConcatSpreadable","species","match","replace","search","split","unscopables","asyncIterator","dispose","asyncDispose","matchAll"];
        if let Some(name)=NAMES.iter().find(|name|well_known_symbol(name)==Some(id)){
            return Some(format!("Symbol.{name}").encode_utf16().collect());
        }
        if let Some(text)=self.reverse.get(&id){return Some(text.clone());}
        let (offset,len)=*self.local_descriptions.get(&id)?;
        let start=offset as usize;
        self.desc_arena.get(start..start.checked_add(len as usize)?).map(<[u16]>::to_vec)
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

    /// Descriptions share one packed arena: 2 UTF-16 units per symbol, no
    /// per-symbol `Vec` allocation, and every description still round-trips.
    #[test]
    fn descriptions_share_one_arena(){
        let mut r=SymbolRegistry::default();let mut next=1;
        let mut ids=Vec::new();
        for i in 0..1000u16{ids.push(r.create_local(Some(vec![i,0xfffd]),&mut next).unwrap());}
        for (i,id) in ids.iter().enumerate(){assert_eq!(r.description(*id),Some(vec![i as u16,0xfffd]));}
        assert_eq!(r.desc_arena.len(),2000,"one arena, two units per symbol");
        assert_eq!(r.local_descriptions.len(),1000);
        // A local symbol and a registered symbol with the same text stay
        // distinct: the arena is only consulted for local ids.
        let reg=r.get_or_create(vec![0xfffd],&mut next).unwrap();
        assert_ne!(reg,ids[0]);
        assert_eq!(r.description(reg),Some(vec![0xfffd]));
    }

    /// `Symbol()` (no description) must not grow the description table at all.
    #[test]
    fn undescribed_symbols_take_no_arena_space(){
        let mut r=SymbolRegistry::default();let mut next=1;
        for _ in 0..1000{r.create_local(None,&mut next).unwrap();}
        assert!(r.desc_arena.is_empty());
        assert!(r.local_descriptions.is_empty());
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
