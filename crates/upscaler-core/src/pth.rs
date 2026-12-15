//! Leser für PyTorch-Checkpoint-Dateien (`.pth`, ZIP-Format seit torch 1.6).
//!
//! Enthält eine kleine Pickle-VM, die genau die Konstrukte versteht, die
//! `torch.save(state_dict)` erzeugt. Beliebiger Code wird nie ausgeführt:
//! unbekannte Globals führen zu einem Fehler.

use anyhow::{anyhow, bail, Context, Result};
use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::Path;

/// Ein dichter f32-Tensor in zeilenweiser (C-)Reihenfolge.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

pub type StateDict = BTreeMap<String, Tensor>;

#[derive(Debug, Clone, Copy, PartialEq)]
enum DType {
    F32,
    F16,
    BF16,
    F64,
}

impl DType {
    fn size(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::F64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)] // Inhalte werden für Fehlermeldungen/Debug behalten
enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<Value>),
    List(Vec<Value>),
    Dict(Vec<(Value, Value)>),
    Global(String),
    /// Verweis auf eine Storage-Datei im Archiv.
    Storage { key: String, dtype: DType },
    Tensor(Box<TensorRef>),
    Mark,
}

#[derive(Debug, Clone)]
struct TensorRef {
    key: String,
    dtype: DType,
    offset: usize,
    shape: Vec<usize>,
    stride: Vec<usize>,
}

/// Lädt ein State-Dict. Verschachtelte Checkpoints (`params_ema`, `params`,
/// `state_dict`, `model`) werden automatisch ausgepackt; `params_ema` hat Vorrang.
pub fn load(path: &Path) -> Result<StateDict> {
    let file = std::fs::File::open(path).with_context(|| format!("{} öffnen", path.display()))?;
    let mut zip = zip::ZipArchive::new(file)
        .with_context(|| format!("{} ist kein PyTorch-ZIP-Checkpoint", path.display()))?;

    let pkl_name = (0..zip.len())
        .filter_map(|i| zip.by_index(i).ok().map(|f| f.name().to_string()))
        .find(|n| n.ends_with("data.pkl") && n.matches('/').count() == 1)
        .ok_or_else(|| anyhow!("data.pkl fehlt im Checkpoint"))?;
    let prefix = pkl_name.trim_end_matches("data.pkl").to_string();

    let mut pkl = Vec::new();
    zip.by_name(&pkl_name)?.read_to_end(&mut pkl)?;
    let root = Unpickler::new(&pkl).run().context("Pickle-Daten nicht lesbar")?;

    let dict = select_state_dict(root)?;
    let mut storages: HashMap<String, Vec<u8>> = HashMap::new();
    let mut out = StateDict::new();
    for (k, v) in dict {
        let Value::Str(name) = k else { continue };
        let Value::Tensor(t) = v else { continue };
        if !storages.contains_key(&t.key) {
            let mut buf = Vec::new();
            zip.by_name(&format!("{prefix}data/{}", t.key))
                .with_context(|| format!("Storage {} fehlt", t.key))?
                .read_to_end(&mut buf)?;
            storages.insert(t.key.clone(), buf);
        }
        let tensor = materialize(&t, &storages[&t.key]).with_context(|| format!("Tensor {name}"))?;
        out.insert(name, tensor);
    }
    if out.is_empty() {
        bail!("Checkpoint enthält keine Tensoren");
    }
    Ok(out)
}

fn select_state_dict(root: Value) -> Result<Vec<(Value, Value)>> {
    let Value::Dict(items) = root else { bail!("Checkpoint ist kein Dictionary") };
    let has_tensors = items.iter().any(|(_, v)| matches!(v, Value::Tensor(_)));
    if has_tensors {
        return Ok(items);
    }
    for key in ["params_ema", "params", "state_dict", "model"] {
        if let Some((_, v)) = items.iter().find(|(k, _)| matches!(k, Value::Str(s) if s == key)) {
            if let Value::Dict(inner) = v {
                return Ok(inner.clone());
            }
        }
    }
    bail!("kein State-Dict im Checkpoint gefunden")
}

fn materialize(t: &TensorRef, raw: &[u8]) -> Result<Tensor> {
    let es = t.dtype.size();
    let numel: usize = t.shape.iter().product();
    let read = |idx: usize| -> Result<f32> {
        let b = raw
            .get(idx * es..idx * es + es)
            .ok_or_else(|| anyhow!("Storage zu kurz"))?;
        Ok(match t.dtype {
            DType::F32 => f32::from_le_bytes(b.try_into().unwrap()),
            DType::F64 => f64::from_le_bytes(b.try_into().unwrap()) as f32,
            DType::F16 => half::f16::from_le_bytes(b.try_into().unwrap()).to_f32(),
            DType::BF16 => half::bf16::from_le_bytes(b.try_into().unwrap()).to_f32(),
        })
    };
    let mut data = Vec::with_capacity(numel);
    let nd = t.shape.len();
    let mut idx = vec![0usize; nd];
    for _ in 0..numel {
        let off = t.offset + idx.iter().zip(&t.stride).map(|(i, s)| i * s).sum::<usize>();
        data.push(read(off)?);
        for d in (0..nd).rev() {
            idx[d] += 1;
            if idx[d] < t.shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Ok(Tensor { shape: t.shape.clone(), data })
}

struct Unpickler<'a> {
    data: &'a [u8],
    pos: usize,
    stack: Vec<Value>,
    memo: HashMap<u32, Value>,
}

impl<'a> Unpickler<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, stack: Vec::new(), memo: HashMap::new() }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let s = self.data.get(self.pos..self.pos + n).ok_or_else(|| anyhow!("Pickle abgeschnitten"))?;
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn line(&mut self) -> Result<String> {
        let start = self.pos;
        while self.u8()? != b'\n' {}
        Ok(String::from_utf8_lossy(&self.data[start..self.pos - 1]).into_owned())
    }
    fn pop(&mut self) -> Result<Value> {
        self.stack.pop().ok_or_else(|| anyhow!("Pickle-Stack leer"))
    }
    fn pop_mark(&mut self) -> Result<Vec<Value>> {
        let m = self
            .stack
            .iter()
            .rposition(|v| matches!(v, Value::Mark))
            .ok_or_else(|| anyhow!("MARK fehlt"))?;
        let items = self.stack.split_off(m + 1);
        self.stack.pop();
        Ok(items)
    }
    fn top(&mut self) -> Result<&mut Value> {
        self.stack.last_mut().ok_or_else(|| anyhow!("Pickle-Stack leer"))
    }
    fn str(&mut self, n: usize) -> Result<Value> {
        Ok(Value::Str(String::from_utf8(self.take(n)?.to_vec())?))
    }

    fn run(mut self) -> Result<Value> {
        loop {
            let op = self.u8()?;
            match op {
                0x80 => {
                    self.u8()?; // PROTO
                }
                0x95 => {
                    self.u64()?; // FRAME
                }
                b'.' => return self.pop(), // STOP
                b'(' => self.stack.push(Value::Mark),
                b'N' => self.stack.push(Value::None),
                0x88 => self.stack.push(Value::Bool(true)),
                0x89 => self.stack.push(Value::Bool(false)),
                b'J' => {
                    let v = self.u32()? as i32 as i64;
                    self.stack.push(Value::Int(v))
                }
                b'K' => {
                    let v = self.u8()? as i64;
                    self.stack.push(Value::Int(v))
                }
                b'M' => {
                    let v = self.u16()? as i64;
                    self.stack.push(Value::Int(v))
                }
                0x8a => {
                    // LONG1
                    let n = self.u8()? as usize;
                    let b = self.take(n)?;
                    let mut v: i64 = 0;
                    for (i, byte) in b.iter().enumerate().take(8) {
                        v |= (*byte as i64) << (8 * i);
                    }
                    if n > 0 && n < 8 && b[n - 1] & 0x80 != 0 {
                        v -= 1i64 << (8 * n);
                    }
                    self.stack.push(Value::Int(v))
                }
                b'G' => {
                    let v = f64::from_be_bytes(self.take(8)?.try_into().unwrap());
                    self.stack.push(Value::Float(v))
                }
                b'X' => {
                    let n = self.u32()? as usize;
                    let v = self.str(n)?;
                    self.stack.push(v)
                }
                0x8c => {
                    let n = self.u8()? as usize;
                    let v = self.str(n)?;
                    self.stack.push(v)
                }
                0x8d => {
                    let n = self.u64()? as usize;
                    let v = self.str(n)?;
                    self.stack.push(v)
                }
                b'U' => {
                    let n = self.u8()? as usize;
                    let v = self.take(n)?.to_vec();
                    self.stack.push(Value::Bytes(v))
                }
                b'T' => {
                    let n = self.u32()? as usize;
                    let v = self.take(n)?.to_vec();
                    self.stack.push(Value::Bytes(v))
                }
                b'C' => {
                    let n = self.u8()? as usize;
                    let v = self.take(n)?.to_vec();
                    self.stack.push(Value::Bytes(v))
                }
                b'B' => {
                    let n = self.u32()? as usize;
                    let v = self.take(n)?.to_vec();
                    self.stack.push(Value::Bytes(v))
                }
                b')' => self.stack.push(Value::Tuple(vec![])),
                b']' => self.stack.push(Value::List(vec![])),
                b'}' => self.stack.push(Value::Dict(vec![])),
                b't' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Value::Tuple(items))
                }
                b'l' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Value::List(items))
                }
                0x85 => {
                    let a = self.pop()?;
                    self.stack.push(Value::Tuple(vec![a]))
                }
                0x86 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(Value::Tuple(vec![a, b]))
                }
                0x87 => {
                    let c = self.pop()?;
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(Value::Tuple(vec![a, b, c]))
                }
                b'a' => {
                    let v = self.pop()?;
                    if let Value::List(l) = self.top()? {
                        l.push(v)
                    }
                }
                b'e' => {
                    let items = self.pop_mark()?;
                    if let Value::List(l) = self.top()? {
                        l.extend(items)
                    }
                }
                b's' => {
                    let v = self.pop()?;
                    let k = self.pop()?;
                    match self.top()? {
                        Value::Dict(d) => d.push((k, v)),
                        _ => bail!("SETITEM ohne Dict"),
                    }
                }
                b'u' => {
                    let items = self.pop_mark()?;
                    match self.top()? {
                        Value::Dict(d) => {
                            let mut it = items.into_iter();
                            while let (Some(k), Some(v)) = (it.next(), it.next()) {
                                d.push((k, v));
                            }
                        }
                        _ => bail!("SETITEMS ohne Dict"),
                    }
                }
                b'q' => {
                    let i = self.u8()? as u32;
                    let v = self.top()?.clone();
                    self.memo.insert(i, v);
                }
                b'r' => {
                    let i = self.u32()?;
                    let v = self.top()?.clone();
                    self.memo.insert(i, v);
                }
                0x94 => {
                    let i = self.memo.len() as u32;
                    let v = self.top()?.clone();
                    self.memo.insert(i, v);
                }
                b'h' => {
                    let i = self.u8()? as u32;
                    let v = self.memo.get(&i).cloned().ok_or_else(|| anyhow!("Memo {i} fehlt"))?;
                    self.stack.push(v)
                }
                b'j' => {
                    let i = self.u32()?;
                    let v = self.memo.get(&i).cloned().ok_or_else(|| anyhow!("Memo {i} fehlt"))?;
                    self.stack.push(v)
                }
                b'c' => {
                    let module = self.line()?;
                    let name = self.line()?;
                    self.stack.push(Value::Global(format!("{module}.{name}")))
                }
                0x93 => {
                    let name = self.pop()?;
                    let module = self.pop()?;
                    match (module, name) {
                        (Value::Str(m), Value::Str(n)) => self.stack.push(Value::Global(format!("{m}.{n}"))),
                        _ => bail!("STACK_GLOBAL mit ungültigen Argumenten"),
                    }
                }
                b'Q' => {
                    let pid = self.pop()?;
                    let v = persistent_load(pid)?;
                    self.stack.push(v)
                }
                b'R' => {
                    let args = self.pop()?;
                    let func = self.pop()?;
                    let v = reduce(func, args)?;
                    self.stack.push(v)
                }
                0x81 => {
                    // NEWOBJ
                    let args = self.pop()?;
                    let cls = self.pop()?;
                    let v = reduce(cls, args)?;
                    self.stack.push(v)
                }
                b'b' => {
                    // BUILD: Zustand (z. B. _metadata) ignorieren
                    self.pop()?;
                }
                other => bail!("nicht unterstützter Pickle-Opcode 0x{other:02x}"),
            }
        }
    }
}

fn persistent_load(pid: Value) -> Result<Value> {
    let Value::Tuple(items) = pid else { bail!("ungültige persistent_id") };
    match items.as_slice() {
        [Value::Str(kind), Value::Global(storage_type), Value::Str(key), _location, _size] if kind == "storage" => {
            let dtype = match storage_type.rsplit('.').next().unwrap_or("") {
                "FloatStorage" => DType::F32,
                "HalfStorage" => DType::F16,
                "BFloat16Storage" => DType::BF16,
                "DoubleStorage" => DType::F64,
                other => bail!("Storage-Typ {other} nicht unterstützt"),
            };
            Ok(Value::Storage { key: key.clone(), dtype })
        }
        _ => bail!("unbekannte persistent_id"),
    }
}

fn as_usize_vec(v: &Value) -> Result<Vec<usize>> {
    match v {
        Value::Tuple(items) | Value::List(items) => items
            .iter()
            .map(|i| match i {
                Value::Int(n) if *n >= 0 => Ok(*n as usize),
                _ => bail!("ungültige Dimension"),
            })
            .collect(),
        _ => bail!("Tupel erwartet"),
    }
}

fn reduce(func: Value, args: Value) -> Result<Value> {
    let Value::Global(name) = func else { bail!("REDUCE auf Nicht-Global") };
    let Value::Tuple(args) = args else { bail!("REDUCE ohne Argument-Tupel") };
    match name.as_str() {
        "collections.OrderedDict" | "builtins.dict" => Ok(Value::Dict(vec![])),
        "torch._utils._rebuild_tensor_v2" | "torch._utils._rebuild_tensor" => {
            let (key, dtype) = match args.first() {
                Some(Value::Storage { key, dtype }) => (key.clone(), *dtype),
                _ => bail!("Tensor ohne Storage"),
            };
            let offset = match args.get(1) {
                Some(Value::Int(n)) => *n as usize,
                _ => bail!("Tensor-Offset fehlt"),
            };
            let shape = as_usize_vec(args.get(2).ok_or_else(|| anyhow!("Shape fehlt"))?)?;
            let stride = as_usize_vec(args.get(3).ok_or_else(|| anyhow!("Stride fehlt"))?)?;
            if shape.len() != stride.len() {
                bail!("Shape/Stride passen nicht zusammen");
            }
            Ok(Value::Tensor(Box::new(TensorRef { key, dtype, offset, shape, stride })))
        }
        // torch.Size, Parameter-Wrapper usw.
        "torch._utils._rebuild_parameter" => Ok(args.into_iter().next().unwrap_or(Value::None)),
        "torch.Size" => Ok(args.into_iter().next().unwrap_or(Value::None)),
        other => bail!("nicht erlaubtes Pickle-Global {other}"),
    }
}
