//! Qwen3-VL language tower for prompts of text and of the pictures the vision tower embeds. The
//! output precedes the final model norm.
//!
//! The layers are units, which a Mac without the room for all of them reads on the way. The
//! embedding table stays on the disk, and an encoder reads the rows of the prompt from there.
use crate::{
    Error, Result,
    model::{Concatenated, Weight, Weights},
    ops::Array,
    streaming::{Stream, fits},
    vision::VisionEmbeddings,
};
use mmh3_core::{
    direct_file::DirectFile,
    safetensors::{DType, SafeTensors},
    streaming::{Arrangement, Files, give_up_order},
    tensor::Tensor,
    vision::VisionPrompt,
};
use std::cell::RefCell;
use std::fs::File;
use std::os::unix::fs::FileExt;

/// Explicit local research capture, disabled unless the caller requests it. At most
/// eight selected blocks and four rows per tensor; full residuals only at selected
/// block inputs, never weight files. Each named output must be new.
struct TextTrace {
    dir: std::path::PathBuf,
    blocks: Vec<usize>,
    rows: Vec<usize>,
}
impl TextTrace {
    fn open(tokens:usize,layers:usize)->Result<Option<Self>>{
        let Some(dir)=std::env::var_os("MMH3_METAL_TEXT_TRACE_DIR") else{return Ok(None)};
        if std::env::var("MMH3_METAL_TEXT_PHASE_PROBE").as_deref()!=Ok("1"){
            return Err(Error::new("text trace requires the native pressure/paging probe".into()));
        }
        let parse=|key:&str,limit:usize,max:usize|->Result<Vec<usize>>{
            let value=std::env::var(key).map_err(|_|Error::new(format!("missing {key}")))?;
            let mut values=value.split(',').map(|v|v.parse::<usize>().map_err(|_|Error::new(format!("invalid {key}")))).collect::<Result<Vec<_>>>()?;
            values.sort_unstable();values.dedup();
            if values.is_empty() || values.len()>max || values.iter().any(|&v|v>=limit){
                return Err(Error::new(format!("invalid bounded text trace selection {key}")));
            }
            Ok(values)
        };
        let dir=std::path::PathBuf::from(dir);
        if !dir.is_dir(){return Err(Error::new("trace directory must already exist".into()));}
        Ok(Some(Self{dir,blocks:parse("MMH3_METAL_TEXT_TRACE_BLOCKS",layers,8)?,rows:parse("MMH3_METAL_TEXT_TRACE_ROWS",tokens,4)?}))
    }
    fn write(&self,name:&str,values:&[f32])->Result<()>{
        use std::io::Write;
        let path=self.dir.join(name);
        let file=std::fs::OpenOptions::new().write(true).create_new(true).open(path)?;
        let mut output=std::io::BufWriter::new(file);
        // Preserve exact IEEE float bits and explicit little-endian encoding.
        for &v in values {if !v.is_finite(){return Err(Error::new(format!("nonfinite trace in {name}")));}output.write_all(&v.to_le_bytes())?;}
        output.flush()?;
        Ok(())
    }
    fn selected(&self,layer:usize)->bool{self.blocks.binary_search(&layer).is_ok()}
    fn tensor(&self,layer:usize,stage:&str,x:&Array,all_layers:bool)->Result<()>{
        if !all_layers && !self.selected(layer){return Ok(());}
        let [rows,cols]=x.shape();
        if stage=="input" && self.selected(layer){
            self.write(&format!("L{layer:02}.{stage}.full.{rows}x{cols}.f32"),&x.to_f32()?)?;
        }
        for &row in &self.rows{
            if row>=rows{return Err(Error::new("trace row extent mismatch".into()));}
            let values=x.slice(row,1,0,cols)?.to_f32()?;
            self.write(&format!("L{layer:02}.{stage}.r{row}.{cols}.f32"),&values)?;
        }
        Ok(())
    }
}

const PREFIX: &str = "model.";
const EMBEDDING: &str = "embed_tokens.weight";
const HEAD_DIM: usize = 128;
const ROPE_THETA: f32 = 5_000_000.0;
/// The layers of a block that read one input, read as one layer each so that the input is rotated
/// and packed once for them and one product covers their outputs.
const CONCATENATED: [(&str, &[&str]); 2] = [
    (
        "self_attn.qkv_proj",
        &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    ),
    ("mlp.gate_up_proj", &["mlp.gate_proj", "mlp.up_proj"]),
];

/// The layers of the checkpoint's `layers` blocks that are read concatenated.
fn concatenations(layers: usize) -> Vec<Concatenated> {
    (0..layers)
        .flat_map(|layer| {
            CONCATENATED.iter().map(move |(name, parts)| Concatenated {
                name: format!("layers.{layer}.{name}"),
                parts: parts
                    .iter()
                    .map(|part| format!("layers.{layer}.{part}"))
                    .collect(),
            })
        })
        .collect()
}

/// How many blocks the checkpoint has.
fn layer_count(file: &SafeTensors) -> usize {
    (0..)
        .take_while(|i| {
            file.get(&format!("{PREFIX}layers.{i}.input_layernorm.weight"))
                .is_some()
        })
        .count()
}

pub struct MetalTextEncoder {
    weights: Weights,
    hidden: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    /// The layers read on the way, when some are.
    stream: Option<RefCell<Stream>>,
    /// The checkpoint, the offset and the type of the embedding table.
    embedding: Embedding,
    nvfp4: bool,
}

enum EmbeddingReader { Ordinary(File), Uncached(DirectFile) }
struct Embedding { reader:EmbeddingReader,offset:u64,dtype:DType,scale_offset:Option<u64> }
impl EmbeddingReader {
    fn read_exact_at(&self,data:&mut [u8],offset:u64)->std::io::Result<()> {
        match self {
            Self::Ordinary(f)=>f.read_exact_at(data,offset),
            Self::Uncached(f)=>if f.read_at(offset,data)?==data.len(){Ok(())}else{Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof,"short embedding read"))},
        }
    }
}

pub struct TextEncoding {
    pub context: Tensor,
    pub layers: Vec<(usize, Tensor)>,
}

/// The layer a tensor belongs to.
fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("layers.")?
        .split_once('.')?
        .0
        .parse()
        .ok()
}

/// The checkpoint, the offset and the type of the embedding table, whose rows a prompt reads.
fn embedding(file: &SafeTensors, nvfp4: bool) -> Result<Embedding> {
    let embedding = file
        .get(&format!("{PREFIX}{EMBEDDING}"))
        .ok_or_else(|| Error::new(format!("missing tensor {PREFIX}{EMBEDDING}")))?;
    let reader=if nvfp4 {
        let r=DirectFile::open_buffered(file.path())?;
        if !r.has_cache_bypass(){return Err(Error::new("embedding cache bypass refused".into()));}
        EmbeddingReader::Uncached(r)
    }else{EmbeddingReader::Ordinary(File::open(file.path())?)};
    let scale_offset=if nvfp4 {
        let sc=file.get(&format!("{PREFIX}embed_tokens.weight_scale")).ok_or_else(||Error::new("missing INT8 embedding row scales".into()))?;
        if embedding.dtype!=DType::I8 || embedding.shape.len()!=2 || sc.dtype!=DType::F32 || sc.element_count()!=embedding.shape[0] {return Err(Error::new("invalid INT8 embedding scale layout".into()));}
        Some(file.file_offset(sc))
    } else {None};
    Ok(Embedding{reader,offset:file.file_offset(embedding),dtype:embedding.dtype,scale_offset})
}

impl MetalTextEncoder {
    /// R15b: page-touch the text-encoder weights so they stay hot between server jobs.
    pub fn warm_touch(&self) -> Result<usize> {
        self.weights.warm_touch()
    }
    /// Loads the whole encoder but its embedding table, or fails as out of memory when it does not
    /// fit in the GPU's share, which Metal would fill past by paging rather than refuse.
    pub fn load(file: &SafeTensors) -> Result<Self> {
        let embedding = embedding(file,false)?;
        let bytes = file
            .tensors()
            .iter()
            .filter(|info| {
                info.name
                    .strip_prefix(PREFIX)
                    .is_some_and(|name| name != EMBEDDING)
            })
            .map(|info| info.byte_count())
            .sum();
        if !fits(bytes)? {
            return Err(Error::out_of_memory(format!(
                "the text encoder's {bytes} bytes do not fit in the GPU's share of memory"
            )));
        }
        let weights = Weights::load_concatenating(
            file,
            PREFIX,
            |_| true,
            |name| name == EMBEDDING,
            &concatenations(layer_count(file)),
        )?;
        Self::from_weights(file, weights, None, embedding,false)
    }

    /// `load`, or, without the room for the whole encoder, an encoder that reads its layers on the
    /// way and keeps back what fits once it knows the prompt.
    /// Select the precisions of the encoder's INT8 layers and of its attention.
    pub fn set_precision(
        &mut self,
        linear: crate::LinearPrecision,
        attention: crate::AttentionPrecision,
    ) -> Result<()> {
        self.weights.set_precision((linear, attention))
    }

    pub fn load_fitting(file: &SafeTensors) -> Result<Self> {
        if file.get("model.layers.0.self_attn.q_proj.weight_scale_2").is_some() {
            return Self::load_bounded(file);
        }
        match Self::load(file) {
            Err(error) if error.is_out_of_memory() => {}
            result => return result,
        }
        Self::load_streaming(file, false)
    }

    /// A low-memory one-shot encoder that skips dense loading and streams one layer at a time.
    pub fn load_bounded(file: &SafeTensors) -> Result<Self> {
        Self::load_streaming(file, true)
    }

    fn load_streaming(file: &SafeTensors, bounded: bool) -> Result<Self> {
        let mut files = Files::default();
        let layers = layer_count(file);
        let nvfp4=file.get("model.layers.0.self_attn.q_proj.weight_scale_2").is_some();
        if nvfp4 && !bounded {return Err(Error::new("packed NVFP4 encoder requires bounded streaming".into()));}
        // Separate packed projections preserve their individual global and AWQ scales.
        let concatenated = if nvfp4 {Vec::new()} else {concatenations(layers)};
        let mut units: Vec<_> = (0..layers)
            .map(|layer| crate::streaming::unit(&format!("layers.{layer}")))
            .collect();
        let is_part = |layer: &str| {
            concatenated
                .iter()
                .any(|whole| whole.parts.iter().any(|part| part == layer))
        };
        for info in file.tensors() {
            let Some(name) = info.name.strip_prefix(PREFIX) else {
                continue;
            };
            let Some(layer) = layer_of(name) else {
                continue;
            };
            if name.ends_with(".comfy_quant")
                || name
                    .rsplit_once('.')
                    .is_some_and(|(layer, _)| is_part(layer))
            {
                continue;
            }
            units[layer].insert(
                name,
                info.dtype,
                info.shape.clone(),
                vec![files.piece(file, info)],
                Arrangement::Contiguous,
            );
        }
        for whole in &concatenated {
            let layer = layer_of(&whole.name).expect("a block's layer");
            for (name, infos, shape) in whole.tensors(file, PREFIX)? {
                units[layer].insert(
                    &name,
                    infos[0].dtype,
                    shape,
                    infos.iter().map(|info| files.piece(file, info)).collect(),
                    Arrangement::Contiguous,
                );
            }
        }
        let embedding = embedding(file,nvfp4)?;
        let weights = if nvfp4 {Weights::load_nvfp4_streaming(file,PREFIX,|name|name==EMBEDDING || name=="embed_tokens.weight_scale" || layer_of(name).is_some())?} else {Weights::load_concatenating(
            file,
            PREFIX,
            |_| true,
            |name| name == EMBEDDING || layer_of(name).is_some(),
            &concatenated,
        )?};
        let order = give_up_order(units.len());
        let mut stream = Stream::new("text encoder layers", files, units, order);
        if bounded {
            stream.serial_read_once();
        }
        Self::from_weights(file, weights, Some(stream), embedding,nvfp4)
    }

    /// Reads every layer on the way, keeping none back, for an encoder that encodes one prompt.
    /// It reads each layer once either way, and layers kept back would press the rest of the
    /// system's memory into swap and hold what the DiT wants next.
    pub fn read_once(&mut self) {
        if let Some(stream) = &self.stream {
            stream.borrow_mut().keep_none();
        }
    }

    fn from_weights(
        file: &SafeTensors,
        weights: Weights,
        stream: Option<Stream>,
        embedding: Embedding,
        nvfp4: bool,
    ) -> Result<Self> {
        let hidden = weights.shape(EMBEDDING)?[1];
        // The query, key and value projections are read as one layer, so their widths come from
        // the checkpoint.
        let outputs = |name: &str| -> Result<usize> {
            let name = format!("{PREFIX}layers.0.self_attn.{name}_proj.weight");
            file.get(&name)
                .and_then(|info| info.shape.first().copied())
                .ok_or_else(|| Error::new(format!("missing tensor {name}")))
        };
        let heads = outputs("q")? / HEAD_DIM;
        let kv_heads = outputs("k")? / HEAD_DIM;
        let layers = layer_count(file);
        if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) || layers == 0 {
            return Err(Error::new("unsupported text encoder configuration".into()));
        }

        Ok(Self {
            weights,
            hidden,
            layers,
            heads,
            kv_heads,
            stream: stream.map(RefCell::new),
            embedding,
            nvfp4,
        })
    }

    /// The prompt's rows of the embedding table.
    fn embed(&self, ids: &[u32]) -> Result<Array> {
        let w = &self.weights;
        let Embedding{reader,offset,dtype,scale_offset}=&self.embedding;
        let row_bytes = self.hidden * dtype.size_in_bytes();
        let vocab=w.shape(EMBEDDING)?[0];
        if ids.is_empty() || ids.iter().any(|&id|id as usize>=vocab){return Err(Error::new("invalid text embedding ids".into()));}
        let mut rows = vec![0; ids.len() * row_bytes];
        for (&id, row) in ids.iter().zip(rows.chunks_exact_mut(row_bytes)) {
            reader.read_exact_at(row, offset + (id as usize * row_bytes) as u64)?;
        }
        if let Some(scale_offset)=scale_offset {
            let mut scales=Vec::with_capacity(ids.len());
            for &id in ids {let mut b=[0;4]; reader.read_exact_at(&mut b,scale_offset+id as u64*4)?; let s=f32::from_le_bytes(b); if !s.is_finite() || s<0.{return Err(Error::new("invalid INT8 token scale".into()));} scales.push(s);}
            let raw=w.device.alloc(rows.len(),Some(&rows))?;
            let scale=Array::from_f32(&w.device,1,ids.len(),&scales)?;
            let out=Array::empty(&w.device,ids.len(),self.hidden)?;
            w.device.run("embedding_i8_row_scales",&[&raw,&scale.buffer,&out.buffer],&[out.len() as u32,self.hidden as u32],out.len(),false)?;
            return Ok(out);
        }
        let table = Weight {
            buffer: w.device.alloc(rows.len(), Some(&rows))?,
            shape: vec![ids.len(), self.hidden],
            dtype: *dtype,
        };
        let order: Vec<u32> = (0..ids.len() as u32).collect();
        w.embedding_of(&table, &order)
    }

    /// Rotary angles `[tokens, 64]` of (time, height, width) positions with Qwen3-VL's interleaved
    /// MRoPE: frequency i rotates by the height for i % 3 == 1 and by the width for i % 3 == 2
    /// among the first 60, and by the time otherwise. Text sits at the same position on all three
    /// axes, which makes these the plain rotary angles of its position.
    fn rope_angles(positions: &[[usize; 3]]) -> Vec<f32> {
        let axis = |index: usize| match index % 3 {
            1 if index < 60 => 1,
            2 if index < 60 => 2,
            _ => 0,
        };
        positions
            .iter()
            .flat_map(|position| {
                (0..HEAD_DIM / 2).map(move |i| {
                    position[axis(i)] as f32 / ROPE_THETA.powf(i as f32 / (HEAD_DIM / 2) as f32)
                })
            })
            .collect()
    }

    /// `rows` with each picture's rows replaced by what `replacement` gives for the picture, when
    /// it gives anything. The pictures come in order and do not overlap.
    fn with_pictures<'a>(
        rows: &Array,
        pictures: &[(usize, &'a VisionEmbeddings)],
        replacement: impl Fn(&'a VisionEmbeddings) -> Option<&'a Array>,
    ) -> Result<Array> {
        let [count, width] = rows.shape();
        let mut parts = Vec::new();
        let mut next = 0;
        for &(start, picture) in pictures {
            let Some(replacement) = replacement(picture) else {
                continue;
            };
            if start > next {
                parts.push(rows.slice(next, start - next, 0, width)?);
            }
            parts.push(replacement.clone());
            next = start + picture.tokens;
        }
        if next < count {
            parts.push(rows.slice(next, count - next, 0, width)?);
        }
        Array::concat(&parts, false)
    }

    /// Encodes token ids and returns the conditioning `[tokens, hidden]`, capturing the hidden
    /// states after the listed layers.
    pub fn encode(&self, ids: &[u32], capture: &[usize]) -> Result<TextEncoding> {
        let positions: Vec<[usize; 3]> = (0..ids.len()).map(|position| [position; 3]).collect();
        self.encode_positions(ids, &positions, &[], capture, None)
    }

    /// Encodes a prompt with the embeddings of its pictures, in order: the pictures' rows take
    /// their embeddings in place of the pad tokens' and add their DeepStack features after the
    /// first layers, after those layers' hidden states are captured.
    pub fn encode_prompt(
        &self,
        prompt: &VisionPrompt,
        pictures: &[VisionEmbeddings],
        capture: &[usize],
    ) -> Result<TextEncoding> {
        self.encode_prompt_impl(prompt,pictures,capture,None)
    }

    /// Explicit research path: use a matching, bounded INT8 checkpoint for a bounded number of final
    /// transformer tail (at most eight blocks). All prior layers, embedding and vision remain the packed model.
    pub fn encode_prompt_with_final_layer(
        &self, prompt: &VisionPrompt, pictures: &[VisionEmbeddings], capture: &[usize],
        final_layer: &Self, final_blocks: usize,
    ) -> Result<TextEncoding> {
        if final_blocks==0 || final_blocks>self.layers.min(8) || !self.nvfp4 || final_layer.nvfp4 || self.stream.is_none() || final_layer.stream.is_none()
            || (self.hidden,self.layers,self.heads,self.kv_heads)!=(final_layer.hidden,final_layer.layers,final_layer.heads,final_layer.kv_heads)
            || self.weights.shape(EMBEDDING)? != final_layer.weights.shape(EMBEDDING)? {
            return Err(Error::new("final-layer override requires matching bounded packed and INT8 encoders".into()));
        }
        self.encode_prompt_impl(prompt,pictures,capture,Some((final_layer,final_blocks)))
    }

    fn encode_prompt_impl(
        &self, prompt: &VisionPrompt, pictures: &[VisionEmbeddings], capture: &[usize],
        final_layer: Option<(&Self,usize)>,
    ) -> Result<TextEncoding> {
        if pictures.len() != prompt.picture_starts.len() {
            return Err(Error::new(format!(
                "the prompt holds {} pictures, not {}",
                prompt.picture_starts.len(),
                pictures.len()
            )));
        }
        let pictures: Vec<(usize, &VisionEmbeddings)> = prompt
            .picture_starts
            .iter()
            .copied()
            .zip(pictures)
            .collect();
        self.encode_positions(&prompt.ids, &prompt.positions, &pictures, capture, final_layer)
    }

    fn run_text_block(&self,w:&Weights,packed:bool,layer:usize,mut hidden:Array,angles:&Array,trace:Option<&TextTrace>)->Result<Array>{
        let p=format!("layers.{layer}");
        let rows=hidden.shape()[0];
        let record=|name:&str,x:&Array|->Result<()>{
            if let Some(t)=trace{t.tensor(layer,name,x,false)?;}
            Ok(())
        };
        record("input",&hidden)?;
        let normalized=w.norm(&hidden,&format!("{p}.input_layernorm"),1e-6)?;
        record("input_norm",&normalized)?;
        let qkv=if packed {
            Array::concat(&[
                w.linear(&normalized,&format!("{p}.self_attn.q_proj"))?,
                w.linear(&normalized,&format!("{p}.self_attn.k_proj"))?,
                w.linear(&normalized,&format!("{p}.self_attn.v_proj"))?,
            ],true)?
        }else{w.linear(&normalized,&format!("{p}.self_attn.qkv_proj"))?};
        record("qkv",&qkv)?;
        let(q_width,kv_width)=(self.heads*HEAD_DIM,self.kv_heads*HEAD_DIM);
        let project=|name:&str,column:usize,heads:usize|->Result<Array>{
            let x=qkv.slice(0,rows,column,heads*HEAD_DIM)?;
            let normalized=w.norm(&x.reshape(rows*heads,HEAD_DIM)?,&format!("{p}.self_attn.{name}_norm"),1e-6)?.reshape(rows,heads*HEAD_DIM)?;
            record(&format!("{name}_norm"),&normalized)?;
            let rotated=normalized.rope(heads,angles)?;
            record(&format!("{name}_rope"),&rotated)?;
            Ok(rotated)
        };
        let q=project("q",0,self.heads)?;
        let k=project("k",q_width,self.kv_heads)?;
        let v=qkv.slice(0,rows,q_width+kv_width,kv_width)?;
        record("v",&v)?;
        let attended=q.attention_at(&k,&v,self.heads,self.kv_heads,true,w.attention_precision)?;
        record("attention",&attended)?;
        let projected=w.linear(&attended,&format!("{p}.self_attn.o_proj"))?;
        record("o_proj",&projected)?;
        hidden=hidden.add(&projected)?;
        drop(projected);drop(attended);
        record("after_attention",&hidden)?;
        let normalized=w.norm(&hidden,&format!("{p}.post_attention_layernorm"),1e-6)?;
        record("post_norm",&normalized)?;
        let gate_up=if packed{Array::concat(&[
            w.linear(&normalized,&format!("{p}.mlp.gate_proj"))?,
            w.linear(&normalized,&format!("{p}.mlp.up_proj"))?,
        ],true)?}else{w.linear(&normalized,&format!("{p}.mlp.gate_up_proj"))?};
        record("gate_up",&gate_up)?;
        if trace.is_some_and(|t|t.selected(layer)){
            // Separate diagnostic only. For the fused INT8 ConvRot path this is the
            // mathematical SwiGLU before the packed/rotated projection, not its internal buffer.
            record("swiglu_diagnostic",&gate_up.swiglu()?)?;
        }
        let down=w.linear_gated(&gate_up,&format!("{p}.mlp.down_proj"))?;
        record("down_proj",&down)?;
        hidden=hidden.add(&down)?;
        record("after_mlp",&hidden)?;
        Ok(hidden)
    }

    /// Replay a single already captured residual using this checkpoint's same block
    /// implementation, with the exact original RoPE positions and bounded weight stream.
    /// No vision or other language blocks are loaded for this experiment.
    pub fn trace_text_block(&self,input:&Tensor,positions:&[[usize;3]],layer:usize)->Result<Tensor>{
        if layer>=self.layers || input.shape!=[positions.len(),self.hidden] || positions.is_empty(){
            return Err(Error::new("invalid text block replay shape or layer".into()));
        }
        if std::env::var("MMH3_METAL_TEXT_PHASE_PROBE").as_deref()!=Ok("1"){
            return Err(Error::new("text replay requires the native pressure/paging probe".into()));
        }
        let w=&self.weights;
        let trace=TextTrace::open(positions.len(),self.layers)?.ok_or_else(||Error::new("text replay requires a new trace directory".into()))?;
        if !trace.selected(layer){return Err(Error::new("replay layer not selected for capture".into()));}
        let mut stream=self.stream.as_ref().ok_or_else(||Error::new("text replay requires a bounded stream".into()))?.borrow_mut();
        let ffn=if self.nvfp4{w.shape("layers.0.mlp.gate_proj.weight")?[0]}else{w.shape("layers.0.mlp.gate_up_proj.weight")?[0]/2};
        stream.settle(w,positions.len()*(self.hidden*64+ffn*16))?;
        let angles=Array::from_f32(&w.device,positions.len(),HEAD_DIM/2,&Self::rope_angles(positions))?;
        let hidden=Array::from_f32(&w.device,positions.len(),self.hidden,&input.data)?;
        let mut pass=stream.pass(w,layer..layer+1)?;
        pass.enter(layer)?;
        let hidden=self.run_text_block(w,self.nvfp4,layer,hidden,&angles,Some(&trace))?;
        pass.leave(layer);
        w.device.synchronize()?;
        Ok(Tensor::new(vec![positions.len(),self.hidden],hidden.to_f32()?))
    }

    fn encode_positions(
        &self,
        ids: &[u32],
        positions: &[[usize; 3]],
        pictures: &[(usize, &VisionEmbeddings)],
        capture: &[usize],
        final_layer: Option<(&Self,usize)>,
    ) -> Result<TextEncoding> {
        let w = &self.weights;
        let vocabulary = w.shape(EMBEDDING)?[0];
        if ids.is_empty() || ids.iter().any(|&id| id as usize >= vocabulary) {
            return Err(Error::new("invalid prompt token ids".into()));
        }
        if positions.len() != ids.len() {
            return Err(Error::new(
                "the prompt's positions do not match its ids".into(),
            ));
        }
        let mut end = 0;
        for &(start, picture) in pictures {
            let fits = |rows: &Array| rows.shape() == [picture.tokens, self.hidden];
            if start < end
                || start + picture.tokens > ids.len()
                || !fits(&picture.merged)
                || !picture.deepstack.iter().all(fits)
            {
                return Err(Error::new(
                    "a picture's embeddings do not fit the prompt".into(),
                ));
            }
            end = start + picture.tokens;
        }

        let mut stream = self.stream.as_ref().map(RefCell::borrow_mut);
        if let Some(stream) = &mut stream {
            // FP32 rows of the residual, the projections and the MLP, several of each alive at once.
            let ffn = if self.nvfp4 {w.shape("layers.0.mlp.gate_proj.weight")?[0]} else {w.shape("layers.0.mlp.gate_up_proj.weight")?[0] / 2};
            stream.settle(w, ids.len() * (self.hidden * 64 + ffn * 16))?;
        }
        let mut hidden = self.embed(ids)?;
        if !pictures.is_empty() {
            hidden = Self::with_pictures(&hidden, pictures, |picture| Some(&picture.merged))?;
        }
        let angles = Array::from_f32(
            &w.device,
            ids.len(),
            HEAD_DIM / 2,
            &Self::rope_angles(positions),
        )?;
        let mut layers = Vec::new();
        let trace=TextTrace::open(ids.len(),self.layers)?;
        let early_end=self.layers-final_layer.map_or(0,|(_,count)|count);
        let final_layer=final_layer.map(|(encoder,_)|encoder);
        let mut pass = stream.as_mut().map(|stream| stream.pass(w, 0..early_end)).transpose()?;
        let mut final_stream=final_layer.and_then(|e|e.stream.as_ref()).map(RefCell::borrow_mut);
        if let (Some(e),Some(s))=(final_layer,final_stream.as_mut()) {
            let ffn=e.weights.shape("layers.0.mlp.gate_up_proj.weight")?[0]/2;
            s.settle(&e.weights,ids.len()*(self.hidden*64+ffn*16))?;
        }

        // Optional native phase probe for explicit one-shot encoder validation.
        // Memory pressure and actual change in paging are observed, never an
        // estimated free-page or file-cache credit. Keep the allocation cap.
        let probe=std::env::var("MMH3_METAL_TEXT_PHASE_PROBE").as_deref()==Ok("1");
        let swap_start=if probe {crate::host_memory()[2]} else {None};
        let swapouts_start=if probe {crate::vm_counters()[5]} else {None};

        for layer in 0..self.layers {
            let chosen=final_layer.filter(|_|layer>=early_end);
            if chosen.is_some() && layer==early_end{drop(pass.take());w.device.synchronize()?;}
            let mut last_pass=match (chosen,final_stream.as_mut()) {
                (Some(e),Some(s))=>Some(s.pass(&e.weights,layer..layer+1)?),
                _=>None,
            };
            if let Some(p)=last_pass.as_mut(){p.enter(layer)?;} else if let Some(p)=pass.as_mut(){p.enter(layer)?;}
            let packed=chosen.map_or(self.nvfp4,|e|e.nvfp4);
            let w=chosen.map_or(w,|e|&e.weights);
            hidden=self.run_text_block(w,packed,layer,hidden,&angles,trace.as_ref())?;
            if let Some(p)=last_pass.as_mut(){p.leave(layer);} else if let Some(p)=pass.as_mut(){p.leave(layer);}

            if probe {
                w.device.synchronize()?;
                let [rss,footprint,swap,pressure]=crate::host_memory();
                let [free,cache,anon,wired,compressed,swapouts]=crate::vm_counters();
                eprintln!("text_phase tier_packed={} layer={} free={free:?} file_backed={cache:?} anonymous={anon:?} wired={wired:?} compressed={compressed:?} swap={swap:?} swapouts={swapouts:?} pressure={pressure:?} rss={rss:?} footprint={footprint:?} metal_peak={}",self.nvfp4,layer,w.device.stats().peak_allocated_bytes);
                let safe=matches!((pressure,swap,swap_start,swapouts,swapouts_start),(Some(1),Some(s),Some(s0),Some(o),Some(o0)) if s.saturating_sub(s0)<=512*(1<<20) && o.saturating_sub(o0)<=16384);
                if !safe {return Err(Error::new(format!("unsafe or unverified pressure/paging at text block {layer}")));}
            }

            if let Some(t)=&trace{t.tensor(layer,"hidden_block_output",&hidden,true)?;}
            if capture.contains(&layer) {
                layers.push((
                    layer,
                    Tensor::new(vec![ids.len(), self.hidden], hidden.to_f32()?),
                ));
            }
            // The pictures' DeepStack features for this layer, with zeros in the other rows,
            // which leave them as they are.
            if pictures
                .iter()
                .any(|(_, picture)| picture.deepstack.len() > layer)
            {
                let zeros = Array::zeros(&w.device, ids.len(), self.hidden)?;
                hidden = hidden.add(&Self::with_pictures(&zeros, pictures, |picture| {
                    picture.deepstack.get(layer)
                })?)?;
            }
        }

        Ok(TextEncoding {
            context: Tensor::new(vec![ids.len(), self.hidden], hidden.to_f32()?),
            layers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires existing INT8 and NVFP4 model files; bounded one-block native Metal comparison"]
    fn real_packed_one_block_vs_int8() {
        use std::path::Path;
        let paths=[std::env::var("MMH3_NVFP4_TEST_INT8").unwrap(),std::env::var("MMH3_NVFP4_TEST_CHECKPOINT").unwrap()];
        let ids=mmh3_core::tokenizer::Tokenizer::h3().encode("A dancer raises her knee.");
        assert!(!ids.is_empty() && ids.len()<=32);
        crate::set_allocation_limit(2usize<<30);
        let mut embeddings=Vec::new(); let mut encoded=Vec::new();
        for (i,path) in paths.iter().enumerate() {
            let start=std::time::Instant::now();
            let f=SafeTensors::open(Path::new(path)).unwrap();
            let mut e=MetalTextEncoder::load_bounded(&f).unwrap();
            assert_eq!(e.nvfp4,i==1);
            // Deliberately exercise only the first actual transformer block;
            // this is not full language or vision conditioning.
            e.layers=1;
            e.read_once();
            e.set_precision(crate::LinearPrecision::Int8,crate::AttentionPrecision::Fp16).unwrap();
            embeddings.push(e.embed(&ids).unwrap().to_f32().unwrap());
            let out=e.encode(&ids,&[0]).unwrap();
            assert_eq!(out.context.shape,[ids.len(),5120]);
            assert!(out.context.data.iter().all(|x|x.is_finite()));
            encoded.push(out.context.data);
            let dev=e.weights.device.clone(); drop(e); drop(f);
            let receipt=dev.release_idle().unwrap();
            println!("tier={i} tokens={} total_ms={} release={receipt:?} context_peak={}",ids.len(),start.elapsed().as_millis(),dev.stats().peak_allocated_bytes);
        }
        let cosine=|a:&[f32],b:&[f32]|{let(mut xy,mut xx,mut yy)=(0f64,0f64,0f64);for(&x,&y)in a.iter().zip(b){let(x,y)=(x as f64,y as f64);xy+=x*y;xx+=x*x;yy+=y*y;}xy/(xx*yy).sqrt()};
        let emb=cosine(&embeddings[0],&embeddings[1]);let block=cosine(&encoded[0],&encoded[1]);
        println!("INT8/NVFP4 embedding cosine={emb:.6}, first-block cosine={block:.6}");
        assert!(emb>0.98 && block>0.97,"first block parity gate failed");
    }

    #[test]
    fn interleaves_the_axes_of_the_rotary_positions() {
        let angles = MetalTextEncoder::rope_angles(&[[3; 3], [7, 30, 48]]);
        assert_eq!(angles.len(), 2 * 64);
        let frequency = |i: usize| 5_000_000f32.powf(i as f32 / 64.0);
        // Text rotates like the plain rotary embedding of its position.
        for (i, &angle) in angles[..64].iter().enumerate() {
            assert_eq!(angle, 3.0 / frequency(i));
        }
        let picture = &angles[64..];
        assert_eq!(picture[0], 7.0 / frequency(0));
        assert_eq!(picture[1], 30.0 / frequency(1));
        assert_eq!(picture[2], 48.0 / frequency(2));
        assert_eq!(picture[58], 30.0 / frequency(58));
        assert_eq!(picture[59], 48.0 / frequency(59));
        // Past the first 60 frequencies every one takes the time.
        for (i, &angle) in picture.iter().enumerate().skip(60) {
            assert_eq!(angle, 7.0 / frequency(i));
        }
    }
}
