//! Shared Math calculations. Argument coercion and iteration remain caller-owned.
pub fn scalar(m: &str, x: f64, y: f64) -> Result<f64,String> {
    Ok(match m{
            "abs"=>x.abs(),"floor"=>x.floor(),"ceil"=>x.ceil(),"trunc"=>x.trunc(),"sqrt"=>x.sqrt(),
            "round"=>{if !x.is_finite()||x==0.{x}else if x>=-0.5&&x<0.{-0.}else{let f=x.floor();if x-f<0.5{f}else{f+1.}}},
            "sign"=>if x.is_nan()||x==0.{x}else if x>0.{1.}else{-1.},
            "pow"=>if y==0.{1.}else if y.is_nan()||x.is_nan()||(x.abs()==1.&&y.is_infinite()){f64::NAN}else{x.powf(y)},
            "log"=>x.ln(),"log2"=>x.log2(),"log10"=>x.log10(),"log1p"=>x.ln_1p(),"exp"=>x.exp(),"expm1"=>x.exp_m1(),
            "sin"=>x.sin(),"cos"=>x.cos(),"tan"=>x.tan(),"asin"=>x.asin(),"acos"=>x.acos(),"atan"=>x.atan(),"atan2"=>x.atan2(y),
            "sinh"=>x.sinh(),"cosh"=>x.cosh(),"tanh"=>x.tanh(),"asinh"=>x.asinh(),"acosh"=>x.acosh(),"atanh"=>x.atanh(),"cbrt"=>x.cbrt(),
            "fround"=>x as f32 as f64,"f16round"=>crate::runtime::number::f16_to_f64(crate::runtime::number::f64_to_f16(x)),
            "imul"=>crate::runtime::number::to_int32(x).wrapping_mul(crate::runtime::number::to_int32(y)) as f64,
            "clz32"=>(crate::runtime::number::to_int32(x) as u32).leading_zeros() as f64,
            _=>return Err(format!("TypeError: unknown Math method {m}"))
    })
}
pub fn variadic(m: &str, args: &[f64]) -> f64 {
            let mut out=match m{"min"=>f64::INFINITY,"max"=>f64::NEG_INFINITY,_=>0.};
            let mut nan=false;let mut infinite=false;let mut nums=Vec::new();
            for &n in args{
                nan|=n.is_nan();infinite|=n.is_infinite();
                if m=="min"{if n<out||(n==0.&&out==0.&&n.is_sign_negative()){out=n;}}
                else if m=="max"{if n>out||(n==0.&&out==0.&&!n.is_sign_negative()){out=n;}}
                else{nums.push(n.abs());}
            }
            if m=="hypot"{
                if infinite{return f64::INFINITY;}
                if nan{return f64::NAN;}
                let scale=nums.iter().copied().fold(0.,f64::max);
                if scale==0.{return 0.;}
                let mut sum=0.;let mut correction=0.;
                for n in nums{let x=(n/scale).powi(2)-correction;let t=sum+x;correction=(t-sum)-x;sum=t;}
                out=sum.sqrt()*scale;
            }else if nan{out=f64::NAN;}
            out

}
/// Exact finite sum in units of the least binary64 subnormal. Guest
/// iteration, Number validation and IteratorClose belong to the caller.
/// This is the reference interpreter's tested accumulator, shared so VM
/// continuation handlers can incrementally consume arbitrary iterables.
pub struct PreciseSum {
    total: num_bigint::BigInt,
    nan: bool,
    pos_inf: bool,
    neg_inf: bool,
    only_neg_zero: bool,
}
impl PreciseSum {
    pub fn new() -> Self {
        Self { total: 0.into(), nan: false, pos_inf: false, neg_inf: false, only_neg_zero: true }
    }
    pub fn push(&mut self, n: f64) {
        if n.is_nan() { self.nan = true; return; }
        if n == f64::INFINITY { self.pos_inf = true; return; }
        if n == f64::NEG_INFINITY { self.neg_inf = true; return; }
        if n == 0. {
            if !n.is_sign_negative() { self.only_neg_zero = false; }
            return;
        }
        self.only_neg_zero = false;
        let bits = n.to_bits();
        let e = ((bits >> 52) & 0x7ff) as usize;
        let mant = (bits & ((1u64 << 52) - 1)) | if e == 0 { 0 } else { 1u64 << 52 };
        let term = num_bigint::BigInt::from(mant) << e.saturating_sub(1);
        if n.is_sign_negative() { self.total -= term; } else { self.total += term; }
    }
    pub fn finish(self) -> f64 {
        use num_bigint::{BigUint, Sign};
        use num_traits::{ToPrimitive, Zero};
        if self.nan || (self.pos_inf && self.neg_inf) { return f64::NAN; }
        if self.pos_inf { return f64::INFINITY; }
        if self.neg_inf { return f64::NEG_INFINITY; }
        if self.total.is_zero() { return if self.only_neg_zero { -0. } else { 0. }; }
        let sign = if self.total.sign() == Sign::Minus { 1u64 << 63 } else { 0 };
        let a = self.total.magnitude();
        let bits = a.bits() as usize;
        if bits <= 52 { return f64::from_bits(sign | a.to_u64().unwrap()); }
        let shift = bits - 53;
        let mut top = (a >> shift).to_u64().unwrap();
        let mut exp = shift + 1;
        if shift > 0 {
            let rem = a - (BigUint::from(top) << shift);
            let half = BigUint::from(1u32) << (shift - 1);
            if rem > half || (rem == half && top & 1 == 1) {
                top += 1;
                if top == 1u64 << 53 { top >>= 1; exp += 1; }
            }
        }
        if exp >= 2047 { return f64::from_bits(sign | 0x7ff0000000000000); }
        f64::from_bits(sign | ((exp as u64) << 52) | (top & ((1u64 << 52) - 1)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn precise_sum_edges() {
        fn sum(xs: &[f64]) -> f64 {
            let mut s = PreciseSum::new();
            for &x in xs { s.push(x); }
            s.finish()
        }
        assert_eq!(sum(&[]).to_bits(), (-0.0f64).to_bits());
        assert_eq!(sum(&[-0., -0.]).to_bits(), (-0.0f64).to_bits());
        assert_eq!(sum(&[-0., 0.]).to_bits(), 0.0f64.to_bits());
        assert_eq!(sum(&[1e100, 1., -1e100]), 1.);
        assert_eq!(sum(&[f64::MAX, f64::MAX, -f64::MAX]), f64::MAX);
        assert_eq!(sum(&[f64::MAX, f64::MAX]), f64::INFINITY);
        assert_eq!(sum(&[f64::from_bits(1), f64::from_bits(1)]).to_bits(), 2);
        assert_eq!(sum(&[1., 2f64.powi(-53)]), 1.);
        assert_eq!(sum(&[1., 3. * 2f64.powi(-53)]).to_bits(), 1.0f64.to_bits() + 2);
        assert!(sum(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
        assert!(sum(&[f64::NAN, f64::INFINITY]).is_nan());
    }
    #[test]
    fn math_edges() {
        assert_eq!(scalar("round",2.5,0.).unwrap(),3.);
        assert_eq!(scalar("round",-0.5,0.).unwrap().to_bits(),(-0.0f64).to_bits());
        assert_eq!(scalar("sign",-0.,0.).unwrap().to_bits(),(-0.0f64).to_bits());
        assert!(scalar("pow",1.,f64::INFINITY).unwrap().is_nan());
        assert!(variadic("max",&[1.,f64::NAN]).is_nan());
        assert_eq!(variadic("min",&[0.,-0.]).to_bits(),(-0.0f64).to_bits());
        assert_eq!(variadic("hypot",&[f64::NAN,f64::INFINITY]),f64::INFINITY);
    }
}
