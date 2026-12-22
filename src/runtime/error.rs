//! Shared native Error formatting semantics.
//! Property lookup and ToString coercion remain execution-tier adapters.
pub fn format_error(name:String,message:String)->String{
    if name.is_empty(){message}
    else if message.is_empty(){name}
    else{format!("{name}: {message}")}
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test] fn formatting(){
        assert_eq!(format_error("Error".into(),"x".into()),"Error: x");
        assert_eq!(format_error("".into(),"x".into()),"x");
        assert_eq!(format_error("TypeError".into(),"".into()),"TypeError");
    }
}
