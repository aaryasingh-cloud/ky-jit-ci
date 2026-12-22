//! Engine-independent ECMAScript BigInt conversions; no AST evaluation.
use num_bigint::BigInt;
use num_traits::FromPrimitive;

/// StringToBigInt accepts JS whitespace and unsigned radix prefixes.
/// Sign characters are permitted only on decimal input.
pub fn string_to_bigint(input:&str)->Option<BigInt>{
    let t=input.trim_matches(|c:char|matches!(c,'\u{0009}'..='\u{000D}'|'\u{0020}'|'\u{00A0}'|'\u{1680}'|'\u{2000}'..='\u{200A}'|'\u{2028}'|'\u{2029}'|'\u{202F}'|'\u{205F}'|'\u{3000}'|'\u{FEFF}'));
    if t.is_empty(){return Some(BigInt::from(0));}
    let (signed,negative,rest)=if let Some(r)=t.strip_prefix('-'){(true,true,r)}
        else if let Some(r)=t.strip_prefix('+'){(true,false,r)}else{(false,false,t)};
    let (radix,digits)=if let Some(r)=rest.strip_prefix("0x").or_else(||rest.strip_prefix("0X")){(16,r)}
        else if let Some(r)=rest.strip_prefix("0o").or_else(||rest.strip_prefix("0O")){(8,r)}
        else if let Some(r)=rest.strip_prefix("0b").or_else(||rest.strip_prefix("0B")){(2,r)}
        else{(10,rest)};
    if signed&&radix!=10{return None;}
    if digits.is_empty()||!digits.bytes().all(|b|(b as char).is_digit(radix)){return None;}
    let n=BigInt::parse_bytes(digits.as_bytes(),radix)?;
    Some(if negative{-n}else{n})
}

/// Convert the exact integral value of the binary64 input, including
/// represented integers beyond Number.MAX_SAFE_INTEGER.
pub fn number_to_bigint(n:f64)->Option<BigInt>{
    if !n.is_finite()||n.fract()!=0.0{return None;}
    BigInt::from_f64(n)
}

/// ECMAScript width wrapping. A no-op at enormous widths never allocates
/// a modulus. For genuinely large results, enforce a documented resource
/// ceiling before allocating; do not silently truncate.
pub fn wrap_width(n:BigInt,bits:u64,signed:bool)->Result<BigInt,String>{
    use num_bigint::Sign;
    use num_traits::{One,Zero};
    if bits==0||n.is_zero(){return Ok(BigInt::zero());}
    let negative=n.sign()==Sign::Minus;
    let fits=if signed {
        if negative {(-&n-BigInt::one()).bits()<bits}
        else {n.bits()<bits}
    }else{!negative&&n.bits()<=bits};
    if fits{return Ok(n);}
    if bits>16_777_216{return Err("RangeError: BigInt result exceeds supported size".into());}
    let width=bits as usize;
    let modulus=BigInt::one()<<width;
    let mask=&modulus-BigInt::one();
    let r=n & mask;
    if signed && r.bits()==bits {Ok(r-modulus)}else{Ok(r)}
}

/// Compare an arbitrary integer to the *exact* represented binary64
/// number. Never round the BigInt down to a floating-point approximation.
pub fn compare_number(n:&BigInt,f:f64)->Option<std::cmp::Ordering>{
    use std::cmp::Ordering::*;
    if f.is_nan(){return None;}
    if f==f64::INFINITY{return Some(Less);}
    if f==f64::NEG_INFINITY{return Some(Greater);}
    let trunc=BigInt::from_f64(f.trunc())?;
    Some(match n.cmp(&trunc){
        Equal if f.fract()>0.0=>Less,
        Equal if f.fract()<0.0=>Greater,
        o=>o,
    })
}

/// Pure exact arithmetic shared by the VM and future Metal semantic calls.
#[derive(Clone,Copy)]
pub enum Binary{Add,Sub,Mul,Div,Rem,And,Or,Xor,Shl,Shr,Pow,UShr}

pub fn binary(op:Binary,a:BigInt,b:BigInt)->Result<BigInt,String>{
    use num_traits::{Zero,One,ToPrimitive,Signed};
    const MAX_BITS:u64=16_777_216;
    use Binary::*;
    match op{
        Add=>Ok(a+b),Sub=>Ok(a-b),
        Mul=>{
            if a.bits().saturating_add(b.bits())>MAX_BITS{return Err("RangeError: BigInt result exceeds supported size".into());}
            Ok(a*b)
        },
        Div|Rem=>{
            if b.is_zero(){return Err("RangeError: Division by zero".into());}
            Ok(if matches!(op,Div){a/b}else{a%b})
        },
        And=>Ok(a&b),Or=>Ok(a|b),Xor=>Ok(a^b),
        UShr=>Err("TypeError: BigInts have no unsigned right shift".into()),
        Shl|Shr=>{
            let left=matches!(op,Shl)!=b.is_negative();
            let magnitude=b.abs();
            if a.is_zero(){return Ok(a);}
            if !left && magnitude>=BigInt::from(a.bits()){
                return Ok(if a.is_negative(){-BigInt::one()}else{BigInt::zero()});
            }
            let width=magnitude.to_u64().ok_or("RangeError: BigInt shift exceeds supported size")?;
            if left&&a.bits().saturating_add(width)>MAX_BITS{return Err("RangeError: BigInt result exceeds supported size".into());}
            Ok(if left{a<<(width as usize)}else{a>>(width as usize)})
        },
        Pow=>{
            if b.is_negative(){return Err("RangeError: BigInt exponent must be nonnegative".into());}
            if b.is_zero(){return Ok(BigInt::one());}
            if a.is_zero()||a.is_one(){return Ok(a);}
            if a == -BigInt::one(){return Ok(if (&b&BigInt::one()).is_zero(){BigInt::one()}else{a});}
            let exp=b.to_u32().ok_or("RangeError: BigInt exponent exceeds supported size")?;
            if a.bits().saturating_mul(exp as u64)>MAX_BITS{return Err("RangeError: BigInt result exceeds supported size".into());}
            Ok(a.pow(exp))
        }
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test] fn grammar(){
        for (s,want) in [("0xFF","255"),("0b101010","42"),("0O52","42"),("-00042","-42"),("\u{FEFF}\u{00a0}42\n","42"),("","0"),("340282366920938463463374607431768211456","340282366920938463463374607431768211456")]{
            assert_eq!(string_to_bigint(s).unwrap().to_string(),want);
        }
        for s in ["-0x1","+0b1","0x","1_2","1e2","1.0","\u{0085}42","+"]{assert!(string_to_bigint(s).is_none(),"{s:?}");}
    }
    #[test]fn exact_numbers(){
        assert_eq!(number_to_bigint(1e30).unwrap().to_string(),"1000000000000000019884624838656");
        assert_eq!(number_to_bigint(-0.0).unwrap().to_string(),"0");
        for n in [1.5,f64::NAN,f64::INFINITY]{assert!(number_to_bigint(n).is_none());}
    }
}

#[cfg(test)]
#[test]
fn width_wrapping_matches_signed_and_unsigned_residues(){
    for n in -520i64..=520{
        for width in 0..=10u64{
            let m=1i64<<width;
            let u=n.rem_euclid(m);
            let s=if width>0&&u>=m/2{u-m}else{u};
            assert_eq!(wrap_width(BigInt::from(n),width,false).unwrap(),BigInt::from(u));
            assert_eq!(wrap_width(BigInt::from(n),width,true).unwrap(),BigInt::from(s));
        }
    }
    assert_eq!(wrap_width(BigInt::from(-1),9007199254740991,true).unwrap(),BigInt::from(-1));
    assert_eq!(wrap_width(BigInt::from(42),9007199254740991,false).unwrap(),BigInt::from(42));
    assert!(wrap_width(BigInt::from(-1),9007199254740991,false).is_err());
}

#[cfg(test)]
#[test]
fn binary_exact_arithmetic(){
    use Binary::*;
    for (op,a,b,want) in [
        (Add,42,9,51),(Sub,42,9,33),(Mul,-42,9,-378),
        (Div,-42,9,-4),(Rem,-42,9,-6),(And,-1,42,42),
        (Or,1,42,43),(Xor,1,42,43),(Shl,42,-1,21),
        (Shr,-43,1,-22),(Shr,21,-1,42),(Pow,3,5,243)
    ]{assert_eq!(binary(op,BigInt::from(a),BigInt::from(b)).unwrap(),BigInt::from(want));}
    assert!(binary(Div,BigInt::from(1),BigInt::from(0)).is_err());
    assert!(binary(Pow,BigInt::from(2),BigInt::from(-1)).is_err());
    assert!(binary(UShr,BigInt::from(1),BigInt::from(1)).is_err());
    assert_eq!(binary(Shr,BigInt::from(-42),BigInt::from(u64::MAX)).unwrap(),BigInt::from(-1));
}

#[cfg(test)]
#[test]
fn comparisons_do_not_round_bigint_to_float(){
    use std::cmp::Ordering::*;
    let x=BigInt::from(9007199254740993u64);
    assert_eq!(compare_number(&x,9007199254740992.0),Some(Greater));
    assert_eq!(compare_number(&BigInt::from(-1),-1.5),Some(Greater));
    assert_eq!(compare_number(&BigInt::from(1),1.5),Some(Less));
    assert_eq!(compare_number(&x,f64::INFINITY),Some(Less));
    assert_eq!(compare_number(&x,f64::NAN),None);
}
