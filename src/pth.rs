//! Reads an RVC voice's .pth (PyTorch's zip format) without Python: a small
//! unpickler, enough for torch.save's dictionaries of tensors.

use std::collections::HashMap;
use std::io::{Cursor, Read};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};

#[derive(Clone, Debug)]
pub enum V {
    None,
    Bool(bool),
    Int(i64),
    #[allow(dead_code)]
    Float(f64),
    Str(String),
    #[allow(dead_code)]
    Bytes(Vec<u8>),
    List(Vec<V>),
    Tuple(Vec<V>),
    Dict(Vec<(V, V)>),
    Global(String, String),
    Pid(Box<V>),
    Tensor(TensorInfo),
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dtype {
    F16,
    BF16,
    F32,
    F64,
    /// Any other storage (integers, bytes): not a weight read here.
    Other(String),
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub key: String,
    pub dtype: Dtype,
    pub offset: usize,
    pub shape: Vec<usize>,
    pub stride: Vec<usize>,
}

impl V {
    pub fn get(&self, key: &str) -> Option<&V> {
        match self {
            V::Dict(items) => items
                .iter()
                .find(|(k, _)| matches!(k, V::Str(s) if s == key))
                .map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn str(&self) -> Option<&str> {
        match self {
            V::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn int(&self) -> Option<i64> {
        match self {
            V::Int(i) => Some(*i),
            V::Bool(b) => Some(i64::from(*b)),
            _ => None,
        }
    }
}

/// A .pth opened: its dictionary and the archive the tensors' bytes are in.
pub struct Pth {
    pub root: V,
    files: HashMap<String, Vec<u8>>,
    prefix: String,
}

impl Pth {
    pub fn open(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("non leggo {}", path.display()))?;
        if bytes.len() < 4 || &bytes[..2] != b"PK" {
            bail!("non è un .pth di PyTorch recente (zip)");
        }
        let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).context("zip del .pth")?;
        // What the archive may hold once unpacked: a voice is tens of MB, a
        // training checkpoint a few hundred; more is a zip bomb.
        const MAX_UNPACKED: u64 = 4 << 30;
        let mut files = HashMap::new();
        let mut left = MAX_UNPACKED;
        for i in 0..archive.len() {
            let entry = archive.by_index(i)?;
            let name = entry.name().to_owned();
            // The size in the zip is only a hint: not trusted for memory.
            let mut data = Vec::with_capacity((entry.size() as usize).min(256 << 20));
            entry.take(left + 1).read_to_end(&mut data)?;
            left = left
                .checked_sub(data.len() as u64)
                .ok_or_else(|| anyhow!("il .pth estratto supera i 4 GB: non è un modello valido"))?;
            files.insert(name, data);
        }
        // The archive's own data.pkl, the least deep (then the first by
        // name), not whichever the map gives first.
        let pkl = files
            .keys()
            .filter(|name| name.ends_with("data.pkl"))
            .min_by(|a, b| (a.matches('/').count(), a).cmp(&(b.matches('/').count(), b)))
            .cloned()
            .ok_or_else(|| anyhow!("data.pkl mancante"))?;
        let prefix = pkl.trim_end_matches("data.pkl").to_owned();
        let root = unpickle(&files[&pkl])?;
        Ok(Self { root, files, prefix })
    }

    /// The tensor's values as f32, in row-major order.
    pub fn read(&self, info: &TensorInfo) -> Result<Vec<f32>> {
        let name = format!("{}data/{}", self.prefix, info.key);
        let data = self
            .files
            .get(&name)
            .ok_or_else(|| anyhow!("manca {name}"))?;
        let size = match &info.dtype {
            Dtype::F16 | Dtype::BF16 => 2,
            Dtype::F32 => 4,
            Dtype::F64 => 8,
            Dtype::Other(name) => bail!("{}: tensore di tipo {name}, non a virgola mobile", info.key),
        };
        let at = |i: usize| -> f32 {
            let b = &data[i * size..i * size + size];
            match info.dtype {
                Dtype::F16 => half::f16::from_le_bytes([b[0], b[1]]).to_f32(),
                Dtype::BF16 => half::bf16::from_le_bytes([b[0], b[1]]).to_f32(),
                Dtype::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                Dtype::F64 => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32,
                Dtype::Other(_) => 0.0,
            }
        };
        let count = info
            .shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or_else(|| anyhow!("tensore troppo grande"))?;
        if info.stride.len() != info.shape.len() {
            bail!("tensore con passi incoerenti");
        }
        // No more values than its storage holds: a weight never repeats its
        // values, and a shape far past the data (strides of 0) would fill
        // the memory.
        if count > data.len() / size {
            bail!("tensore {}: forma {:?} più grande dei suoi dati", info.key, info.shape);
        }
        let mut out = Vec::with_capacity(count.min(data.len() / size));
        let dims = info.shape.len();
        let mut index = vec![0usize; dims];
        for _ in 0..count {
            // Checked: the offset and the strides come from the file.
            let pos = index
                .iter()
                .zip(&info.stride)
                .try_fold(info.offset, |at, (i, s)| i.checked_mul(*s).and_then(|x| at.checked_add(x)));
            let Some(pos) = pos else {
                bail!("tensore fuori dai dati");
            };
            if pos.checked_add(1).and_then(|e| e.checked_mul(size)).is_none_or(|e| e > data.len()) {
                bail!("tensore fuori dai dati");
            }
            out.push(at(pos));
            for d in (0..dims).rev() {
                index[d] += 1;
                if index[d] < info.shape[d] {
                    break;
                }
                index[d] = 0;
            }
        }
        Ok(out)
    }
}

/// How deep containers may nest: torch's dictionaries go a few levels; a
/// deeper pickle is built to overflow the stack (dropping a value recurses).
const MAX_DEPTH: u32 = 64;
/// How many values a pickle may make in all, its memo's copies included: a
/// model's dictionary has thousands; a pickle that copies a list of itself
/// over and over would double in memory at every step.
const MAX_NODES: usize = 5_000_000;

/// A value on the unpickler's stack, with how deep it nests and how many
/// values it holds (itself included).
#[derive(Clone)]
struct Item {
    v: V,
    depth: u32,
    nodes: usize,
}

impl Item {
    fn leaf(v: V) -> Self {
        Self { v, depth: 0, nodes: 1 }
    }

    /// A container of `items`, with their depth and count (the items were
    /// counted when they were made).
    fn of(items: Vec<Item>, make: impl FnOnce(Vec<V>) -> V) -> Result<Self> {
        let depth = items.iter().map(|i| i.depth + 1).max().unwrap_or(1);
        if depth > MAX_DEPTH {
            bail!("pickle annidato troppo a fondo");
        }
        let nodes = items.iter().fold(1usize, |n, i| n.saturating_add(i.nodes));
        Ok(Self { v: make(items.into_iter().map(|i| i.v).collect()), depth, nodes })
    }

    /// `child`'s depth and count added to this container's.
    fn grow(&mut self, child: &Item) -> Result<()> {
        self.depth = self.depth.max(child.depth + 1);
        if self.depth > MAX_DEPTH {
            bail!("pickle annidato troppo a fondo");
        }
        self.nodes = self.nodes.saturating_add(child.nodes);
        Ok(())
    }
}

fn pairs(items: Vec<V>) -> Vec<(V, V)> {
    let mut dict = Vec::new();
    let mut it = items.into_iter();
    while let (Some(k), Some(v)) = (it.next(), it.next()) {
        dict.push((k, v));
    }
    dict
}

fn unpickle(b: &[u8]) -> Result<V> {
    let mut p = 0usize;
    let mut stack: Vec<Item> = Vec::new();
    let mut marks: Vec<usize> = Vec::new();
    let mut memo: HashMap<u32, Item> = HashMap::new();
    // Every value made, copies from the memo included, against MAX_NODES.
    let mut made = 0usize;
    macro_rules! take {
        ($n:expr) => {{
            let n = $n;
            if p + n > b.len() {
                bail!("pickle troncato");
            }
            let s = &b[p..p + n];
            p += n;
            s
        }};
    }
    macro_rules! pop {
        () => {
            stack.pop().ok_or_else(|| anyhow!("pila vuota"))?
        };
    }
    macro_rules! push {
        ($item:expr) => {{
            let item: Item = $item;
            made = made.saturating_add(item.nodes);
            if made > MAX_NODES {
                bail!("pickle troppo grande");
            }
            stack.push(item);
        }};
    }
    macro_rules! leaf {
        ($v:expr) => {
            push!(Item::leaf($v))
        };
    }
    fn to_mark(stack: &mut Vec<Item>, marks: &mut Vec<usize>) -> Result<Vec<Item>> {
        let m = marks.pop().ok_or_else(|| anyhow!("mark mancante"))?;
        if m > stack.len() {
            bail!("pickle incoerente");
        }
        Ok(stack.split_off(m))
    }
    // A BINPUT copies the top of the stack: counted as a copy too.
    macro_rules! memo_put {
        ($i:expr) => {{
            made = made.saturating_add(stack.last().map_or(1, |i| i.nodes));
            if made > MAX_NODES {
                bail!("pickle troppo grande");
            }
            memo.insert($i, stack.last().cloned().unwrap_or(Item::leaf(V::None)));
        }};
    }
    loop {
        let op = take!(1)[0];
        match op {
            0x80 => {
                take!(1);
            }
            0x95 => {
                take!(8);
            }
            b'.' => return stack.pop().map(|i| i.v).ok_or_else(|| anyhow!("pickle vuoto")),
            b'}' => leaf!(V::Dict(Vec::new())),
            b']' => leaf!(V::List(Vec::new())),
            b')' => leaf!(V::Tuple(Vec::new())),
            b'(' => marks.push(stack.len()),
            b'N' => leaf!(V::None),
            0x88 => leaf!(V::Bool(true)),
            0x89 => leaf!(V::Bool(false)),
            b'q' => {
                let i = u32::from(take!(1)[0]);
                memo_put!(i);
            }
            b'r' => {
                let s = take!(4);
                let i = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                memo_put!(i);
            }
            0x94 => {
                let i = memo.len() as u32;
                memo_put!(i);
            }
            b'h' | b'j' => {
                let i = if op == b'h' {
                    u32::from(take!(1)[0])
                } else {
                    let s = take!(4);
                    u32::from_le_bytes([s[0], s[1], s[2], s[3]])
                };
                let item = memo.get(&i).ok_or_else(|| anyhow!("memo {i}"))?;
                // Counted before the copy is made: the copy is the danger.
                if made.saturating_add(item.nodes) > MAX_NODES {
                    bail!("pickle troppo grande");
                }
                let item = item.clone();
                push!(item);
            }
            b'X' => {
                let s = take!(4);
                let n = u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize;
                leaf!(V::Str(String::from_utf8_lossy(take!(n)).into_owned()));
            }
            0x8c => {
                let n = take!(1)[0] as usize;
                leaf!(V::Str(String::from_utf8_lossy(take!(n)).into_owned()));
            }
            b'T' | b'B' => {
                let s = take!(4);
                let n = u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize;
                let v = take!(n).to_vec();
                leaf!(if op == b'T' { V::Str(String::from_utf8_lossy(&v).into_owned()) } else { V::Bytes(v) });
            }
            b'U' | b'C' => {
                let n = take!(1)[0] as usize;
                let v = take!(n).to_vec();
                leaf!(if op == b'U' { V::Str(String::from_utf8_lossy(&v).into_owned()) } else { V::Bytes(v) });
            }
            b'J' => {
                let s = take!(4);
                leaf!(V::Int(i64::from(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))));
            }
            b'K' => {
                let v = take!(1)[0];
                leaf!(V::Int(i64::from(v)));
            }
            b'M' => {
                let s = take!(2);
                leaf!(V::Int(i64::from(u16::from_le_bytes([s[0], s[1]]))));
            }
            0x8a => {
                let n = take!(1)[0] as usize;
                let s = take!(n);
                let mut v: i64 = 0;
                for (i, byte) in s.iter().enumerate().take(8) {
                    v |= i64::from(*byte) << (8 * i);
                }
                if n > 0 && n < 8 && s[n - 1] & 0x80 != 0 {
                    v -= 1i64 << (8 * n);
                }
                leaf!(V::Int(v));
            }
            b'G' => {
                let s = take!(8);
                let mut a = [0u8; 8];
                a.copy_from_slice(s);
                leaf!(V::Float(f64::from_be_bytes(a)));
            }
            b'c' => {
                let mut line = || -> Result<String> {
                    if p >= b.len() {
                        bail!("pickle troncato");
                    }
                    let start = p;
                    while p < b.len() && b[p] != b'\n' {
                        p += 1;
                    }
                    let s = String::from_utf8_lossy(&b[start..p]).into_owned();
                    p += 1;
                    Ok(s)
                };
                let module = line()?;
                let name = line()?;
                leaf!(V::Global(module, name));
            }
            0x93 => {
                let name = pop!();
                let module = pop!();
                leaf!(V::Global(
                    module.v.str().unwrap_or_default().to_owned(),
                    name.v.str().unwrap_or_default().to_owned(),
                ));
            }
            b't' => {
                let items = to_mark(&mut stack, &mut marks)?;
                stack.push(Item::of(items, V::Tuple)?);
            }
            b'l' => {
                let items = to_mark(&mut stack, &mut marks)?;
                stack.push(Item::of(items, V::List)?);
            }
            b'd' => {
                let items = to_mark(&mut stack, &mut marks)?;
                stack.push(Item::of(items, |v| V::Dict(pairs(v)))?);
            }
            0x85 => {
                let a = pop!();
                stack.push(Item::of(vec![a], V::Tuple)?);
            }
            0x86 => {
                let b2 = pop!();
                let a = pop!();
                stack.push(Item::of(vec![a, b2], V::Tuple)?);
            }
            0x87 => {
                let c = pop!();
                let b2 = pop!();
                let a = pop!();
                stack.push(Item::of(vec![a, b2, c], V::Tuple)?);
            }
            b's' => {
                let v = pop!();
                let k = pop!();
                if let Some(top) = stack.last_mut()
                    && let V::Dict(_) = top.v
                {
                    top.grow(&k)?;
                    top.grow(&v)?;
                    if let V::Dict(d) = &mut top.v {
                        d.push((k.v, v.v));
                    }
                }
            }
            b'u' => {
                let items = to_mark(&mut stack, &mut marks)?;
                if let Some(top) = stack.last_mut()
                    && let V::Dict(_) = top.v
                {
                    for i in &items {
                        top.grow(i)?;
                    }
                    if let V::Dict(d) = &mut top.v {
                        d.extend(pairs(items.into_iter().map(|i| i.v).collect()));
                    }
                }
            }
            b'a' => {
                let v = pop!();
                if let Some(top) = stack.last_mut()
                    && let V::List(_) = top.v
                {
                    top.grow(&v)?;
                    if let V::List(l) = &mut top.v {
                        l.push(v.v);
                    }
                }
            }
            b'e' => {
                let items = to_mark(&mut stack, &mut marks)?;
                if let Some(top) = stack.last_mut()
                    && let V::List(_) = top.v
                {
                    for i in &items {
                        top.grow(i)?;
                    }
                    if let V::List(l) = &mut top.v {
                        l.extend(items.into_iter().map(|i| i.v));
                    }
                }
            }
            b'Q' => {
                let pid = pop!();
                stack.push(Item::of(vec![pid], |mut v| V::Pid(Box::new(v.pop().unwrap_or(V::None))))?);
            }
            b'R' => {
                let args = pop!();
                let callable = pop!();
                leaf!(reduce(callable.v, args.v));
            }
            0x81 => {
                let _args = pop!();
                let _cls = pop!();
                leaf!(V::Other);
            }
            b'b' => {
                let _state = pop!();
            }
            other => bail!("opcode pickle 0x{other:02x} non gestito"),
        }
    }
}

fn reduce(callable: V, args: V) -> V {
    let V::Global(module, name) = &callable else {
        return V::Other;
    };
    let V::Tuple(args) = args else {
        return V::Other;
    };
    match (module.as_str(), name.as_str()) {
        ("collections", "OrderedDict") => V::Dict(Vec::new()),
        ("torch._utils", "_rebuild_tensor_v2") | ("torch._utils", "_rebuild_tensor") => {
            let Some(V::Pid(pid)) = args.first() else {
                return V::Other;
            };
            let V::Tuple(pid) = pid.as_ref() else {
                return V::Other;
            };
            let dtype = match pid.get(1) {
                Some(V::Global(_, t)) if t == "HalfStorage" => Dtype::F16,
                Some(V::Global(_, t)) if t == "BFloat16Storage" => Dtype::BF16,
                Some(V::Global(_, t)) if t == "DoubleStorage" => Dtype::F64,
                Some(V::Global(_, t)) if t == "FloatStorage" => Dtype::F32,
                Some(V::Global(_, t)) => Dtype::Other(t.clone()),
                _ => Dtype::Other("sconosciuto".into()),
            };
            let key = pid.get(2).and_then(|k| k.str()).unwrap_or_default().to_owned();
            // A negative number becomes usize::MAX: read() then finds it out
            // of the data, rather than wrapping round into it.
            let to_usize = |i: i64| usize::try_from(i).unwrap_or(usize::MAX);
            let offset = args.get(1).and_then(V::int).map_or(0, to_usize);
            let dims = |v: Option<&V>| -> Vec<usize> {
                match v {
                    Some(V::Tuple(t)) => t.iter().filter_map(V::int).map(to_usize).collect(),
                    _ => Vec::new(),
                }
            };
            V::Tensor(TensorInfo {
                key,
                dtype,
                offset,
                shape: dims(args.get(2)),
                stride: dims(args.get(3)),
            })
        }
        ("torch._utils", "_rebuild_parameter") => args.into_iter().next().unwrap_or(V::Other),
        _ => V::Other,
    }
}
