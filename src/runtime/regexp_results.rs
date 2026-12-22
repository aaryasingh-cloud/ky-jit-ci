//! Shared RegExp match-result shaping algorithms.
//! Backends allocate their own JS arrays/objects; duplicate-name resolution
//! and capture-range selection are canonical here.
use crate::runtime::regexp::Match;

pub fn index_ranges(m:&Match)->Vec<Option<(usize,usize)>>{
    let mut out=Vec::with_capacity(m.groups.len().max(1));
    out.push(Some((m.start,m.end)));
    out.extend(m.groups.iter().skip(1).copied());
    out
}

/// Resolve named captures to the last participating duplicate. A later
/// non-participating duplicate never clobbers an earlier captured value.
pub fn named_ranges(m:&Match)->Vec<(String,Option<(usize,usize)>)>{
    let mut pairs:Vec<(String,Option<(usize,usize)>)>=Vec::new();
    for (name,idx) in &m.names{
        let v=m.groups.get(*idx).copied().flatten();
        if v.is_none()&&pairs.iter().any(|(n,_)|n==name){continue;}
        if let Some(p)=pairs.iter_mut().find(|(n,_)|n==name){p.1=v;}
        else{pairs.push((name.clone(),v));}
    }
    pairs
}

#[cfg(test)]
mod tests{
 use super::*;
 #[test] fn duplicate_names_keep_participant(){
   let mut m=Match{start:2,end:3,groups:vec![Some((2,3)),Some((2,3)),None],names:vec![("x".into(),1),("x".into(),2)]};
   assert_eq!(named_ranges(&m),vec![("x".into(),Some((2,3)))]);
   m.groups[1]=None;m.groups[2]=Some((4,5));
   assert_eq!(named_ranges(&m),vec![("x".into(),Some((4,5)))]);
 }
}
