//! Strict, bounded explicit session manifest for the existing managed
//! video program. No external command or model selection fallback.
use crate::{generation::{GenerationShape,VideoTaskMode,video_task_mode},json::{self,Value}};
use std::{collections::BTreeSet,path::{Path,PathBuf,Component}};
pub const MAX_MANIFEST:usize=64*1024;
pub const SCHEMA:&str="mmh3.managed-video-still-sequence/v1";
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct CheckpointPin {pub path:PathBuf,pub bytes:u64,pub sha256:String}
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct SessionJob {pub id:String,pub mode:VideoTaskMode,pub frames:usize,pub output:String}
#[derive(Clone,Debug,PartialEq)]
pub struct VideoSession {
    pub dit:CheckpointPin,pub text_encoder:CheckpointPin,pub video_vae:CheckpointPin,pub audio_vae:CheckpointPin,
    pub width:usize,pub height:usize,pub steps:usize,pub seed:u64,
    pub shift_video:f32,pub shift_audio:f32,pub vram_budget_gib:u64,
    pub prompt:String,pub jobs:Vec<SessionJob>,
}
fn exact<'a>(v:&'a Value,keys:&[&str])->Result<&'a Value,String>{
    let o=v.as_object().ok_or("expected object")?;
    let set:BTreeSet<&str>=o.iter().map(|(k,_)|k.as_str()).collect();
    let want:BTreeSet<&str>=keys.iter().copied().collect();
    if o.len()!=keys.len() || set!=want {return Err("unknown, missing or duplicate manifest field".into());}
    Ok(v)
}
fn get<'a>(v:&'a Value,k:&str)->Result<&'a Value,String>{v.get(k).ok_or_else(||format!("missing {k}"))}
fn text<'a>(v:&'a Value,k:&str)->Result<&'a str,String>{get(v,k)?.as_str().ok_or_else(||format!("{k} must be string"))}
fn integer(v:&Value,k:&str)->Result<u64,String>{get(v,k)?.as_u64().ok_or_else(||format!("{k} must be unsigned exact integer"))}
pub fn sha256_text(s:&str)->bool{s.len()==64&&s.bytes().all(|b|b.is_ascii_digit()||(b'a'..=b'f').contains(&b))}
fn simple(s:&str)->bool{!s.is_empty()&&s.len()<=64&&s.bytes().all(|b|b.is_ascii_alphanumeric()||b==b'-'||b==b'_')}
fn model(v:&Value)->Result<CheckpointPin,String>{
    exact(v,&["path","bytes","sha256"])?;
    let s=text(v,"path")?;
    let p=Path::new(s);
    if s.len()>4096 || !p.is_absolute() || p.components().any(|c|!matches!(c,Component::RootDir|Component::Normal(_))) ||
       s.as_bytes().contains(&0) || p.extension().and_then(|x|x.to_str())!=Some("safetensors") {
        return Err("checkpoint must have a reviewed absolute safetensors path".into());
    }
    let bytes=integer(v,"bytes")?;let hash=text(v,"sha256")?;
    if bytes==0 || !sha256_text(hash){return Err("checkpoint bytes/SHA pin required".into());}
    Ok(CheckpointPin{path:p.to_path_buf(),bytes,sha256:hash.into()})
}
pub fn parse(raw:&[u8])->Result<VideoSession,String>{
    if raw.is_empty() || raw.len()>MAX_MANIFEST{return Err("session manifest size".into());}
    let raw=std::str::from_utf8(raw).map_err(|_|"manifest must be UTF-8")?;
    let v=json::parse(raw).map_err(|e|e.to_string())?;
    exact(&v,&["schema","models","config","jobs"])?;
    if text(&v,"schema")?!=SCHEMA{return Err("session schema".into());}
    let models=exact(get(&v,"models")?,&["dit","text_encoder","video_vae","audio_vae"])?;
    let dit=model(get(models,"dit")?)?;let te=model(get(models,"text_encoder")?)?;
    let vae=model(get(models,"video_vae")?)?;let audio=model(get(models,"audio_vae")?)?;
    let paths=BTreeSet::from([&dit.path,&te.path,&vae.path,&audio.path]);
    if paths.len()!=4{return Err("distinct reviewed checkpoint roles required".into());}
    let c=exact(get(&v,"config")?,&["width","height","steps","seed","shift_video","shift_audio","vram_budget_gib","prompt","linear_precision","attention_precision"])?;
    let width=usize::try_from(integer(c,"width")?).map_err(|_|"width overflow")?;
    let height=usize::try_from(integer(c,"height")?).map_err(|_|"height overflow")?;
    // First native trial only. Larger square/landscape geometries are a
    // separate qualified capability, not a silent resize or implied pass.
    if !matches!((width,height),(512,288)|(512,512)){return Err("first session canvas is 512x288 or 512x512".into());}
    GenerationShape::new_video_still(width,height)?;
    let steps=usize::try_from(integer(c,"steps")?).map_err(|_|"steps overflow")?;
    let seed=integer(c,"seed")?;let budget=integer(c,"vram_budget_gib")?;
    let shift=|k|->Result<f32,String>{
        let n=get(c,k)?.as_f64().ok_or_else(||format!("{k} must be numeric"))?;
        if !n.is_finite()||!(0.1..=64.0).contains(&n){return Err(format!("{k} out of range"));}
        Ok(n as f32)
    };
    let prompt=text(c,"prompt")?;
    if !(1..=20).contains(&steps) || !(16..=80).contains(&budget) || prompt.trim().is_empty() ||
       prompt.len()>8192 || prompt.chars().any(|ch|ch.is_control()&&ch!='\n'&&ch!='\t') ||
       text(c,"linear_precision")?!="int8"||text(c,"attention_precision")?!="fp16" {
        return Err("session settings, explicit native INT8/FP16, prompt or budget invalid".into());
    }
    let jobs=get(&v,"jobs")?.as_array().ok_or("jobs must be array")?;
    if !matches!(jobs.len(),3|11){return Err("sequence requires one or five videos on each side of one still".into());}
    let middle=jobs.len()/2;
    let mut ids=BTreeSet::new();let mut outputs=BTreeSet::new();let mut parsed=Vec::with_capacity(jobs.len());
    let mut fixed_video=None;
    for (i,j) in jobs.iter().enumerate(){
        exact(j,&["id","frames","image_vae","output"])?;
        let id=text(j,"id")?;let output=text(j,"output")?;
        let frames=usize::try_from(integer(j,"frames")?).map_err(|_|"frames overflow")?;
        let image=text(j,"image_vae")?;
        let mode=video_task_mode(frames,Some(image))?;
        let still=i==middle;
        let extension=if still{".png"}else{".mp4"};
        let Some(stem)=output.strip_suffix(extension) else{return Err("wrong output extension".into());};
        if !simple(id)||!simple(stem)||!ids.insert(id)||!outputs.insert(output)||image!="off"||
           still!=(mode==VideoTaskMode::ExplicitVideoStill) || (!still&&(!matches!(frames,5|22)||(jobs.len()==3&&frames!=5))) {
            return Err("job order, frames, ID, output name or modality invalid".into());
        }
        if !still {
            if fixed_video.is_some_and(|f|f!=frames){return Err("video frame recipe changed within session".into());}
            fixed_video=Some(frames);
        }
        parsed.push(SessionJob{id:id.into(),mode,frames,output:output.into()});
    }
    Ok(VideoSession{dit,text_encoder:te,video_vae:vae,audio_vae:audio,width,height,steps,seed,
       shift_video:shift("shift_video")?,shift_audio:shift("shift_audio")?,vram_budget_gib:budget,
       prompt:prompt.into(),jobs:parsed})
}
#[cfg(test)]
mod tests{
    use super::*;
    fn valid_n(n:usize,video:usize)->String{
        let pin=|s:&str|format!(r#"{{"path":"/models/{s}.safetensors","bytes":123,"sha256":"{}"}}"#,"a".repeat(64));
        let jobs=(0..n).map(|i|{
            let still=i==n/2;format!(r#"{{"id":"job-{i}","frames":{},"image_vae":"off","output":"job-{i}.{}"}}"#,
                if still{1}else{video},if still{"png"}else{"mp4"})
        }).collect::<Vec<_>>().join(",");
        format!(r#"{{"schema":"{SCHEMA}","models":{{"dit":{},"text_encoder":{},"video_vae":{},"audio_vae":{}}},"config":{{"width":512,"height":288,"steps":8,"seed":42,"shift_video":12,"shift_audio":3,"vram_budget_gib":48,"prompt":"Original lantern scene","linear_precision":"int8","attention_precision":"fp16"}},"jobs":[{jobs}]}}"#,
                pin("dit"),pin("te"),pin("vae"),pin("audio"))
    }
    fn valid()->String{valid_n(11,22)}
    #[test]
    fn exact_three_job_minimum(){
        let p=parse(valid_n(3,5).as_bytes()).unwrap();
        assert_eq!(p.jobs.iter().map(|j|j.frames).collect::<Vec<_>>(),vec![5,1,5]);
        assert!(parse(valid_n(3,22).as_bytes()).is_err());
        assert!(parse(valid_n(5,5).as_bytes()).is_err());
    }
    #[test]
    fn exact_first_sequence(){
        let p=parse(valid().as_bytes()).unwrap();assert_eq!(p.jobs.len(),11);
        assert_eq!(p.jobs[5].mode,VideoTaskMode::ExplicitVideoStill);
        assert_eq!(p.jobs.iter().filter(|j|j.frames==22).count(),10);
    }
    #[test]
    fn rejects_unknown_duplicate_escape_wrong_order_and_precision(){
        let good=valid();
        for bad in [
            good.replacen(r#""width":512"#,r#""width":512,"width":512"#,1),
            good.replacen(r#""width":512"#,r#""width":768"#,1),
            good.replacen(r#""frames":22"#,r#""frames":1"#,1),
            good.replacen(r#""output":"job-0.mp4""#,r#""output":"../job-0.mp4""#,1),
            good.replacen(r#""output":"job-1.mp4""#,r#""output":"job-0.mp4""#,1),
            good.replacen(r#""image_vae":"off""#,r#""image_vae":"on""#,1),
            good.replacen(r#""linear_precision":"int8""#,r#""linear_precision":"fp16""#,1),
            good.replacen(r#""bytes":123"#,r#""bytes":0"#,1),
            good.replacen(r#""schema":"#,r#""argv":["sh"],"schema":"#,1),
        ]{assert!(parse(bad.as_bytes()).is_err(),"{bad}");}
        assert!(parse(&vec![b' ';MAX_MANIFEST+1]).is_err());
    }
}
