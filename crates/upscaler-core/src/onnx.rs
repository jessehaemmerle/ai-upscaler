//! Minimaler ONNX-Schreiber (Protobuf von Hand kodiert).
//!
//! Deckt nur ab, was die Upscaling-Graphen brauchen: Knoten mit
//! int/float/ints/string-Attributen, f32/f16/i64-Initializer und
//! Ein-/Ausgänge mit teils symbolischen Dimensionen.

use half::f16;

pub const FLOAT: i32 = 1;
pub const INT64: i32 = 7;
pub const FLOAT16: i32 = 10;

#[derive(Default)]
struct Buf(Vec<u8>);

impl Buf {
    fn varint(&mut self, mut v: u64) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                self.0.push(b);
                break;
            }
            self.0.push(b | 0x80);
        }
    }
    fn key(&mut self, field: u32, wire: u32) {
        self.varint(((field << 3) | wire) as u64);
    }
    fn int(&mut self, field: u32, v: i64) {
        self.key(field, 0);
        self.varint(v as u64);
    }
    fn bytes(&mut self, field: u32, b: &[u8]) {
        self.key(field, 2);
        self.varint(b.len() as u64);
        self.0.extend_from_slice(b);
    }
    fn str(&mut self, field: u32, s: &str) {
        self.bytes(field, s.as_bytes());
    }
    fn f32(&mut self, field: u32, v: f32) {
        self.key(field, 5);
        self.0.extend_from_slice(&v.to_le_bytes());
    }
}

#[derive(Clone, Debug)]
pub enum Attr {
    Int(i64),
    Float(f32),
    Ints(Vec<i64>),
    Str(String),
}

pub enum Dim {
    Fixed(i64),
    Sym(&'static str),
}

pub struct Initializer {
    pub name: String,
    pub dims: Vec<i64>,
    pub data_type: i32,
    pub raw: Vec<u8>,
}

/// Baut einen Graphen auf und serialisiert ihn als `ModelProto`.
#[derive(Default)]
pub struct GraphBuilder {
    nodes: Buf,
    inits: Vec<Initializer>,
    inputs: Buf,
    outputs: Buf,
    counter: usize,
    pub metadata: Vec<(String, String)>,
}

impl GraphBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Eindeutiger Tensorname mit gegebenem Präfix.
    pub fn fresh(&mut self, prefix: &str) -> String {
        self.counter += 1;
        format!("{prefix}_{}", self.counter)
    }

    pub fn node(&mut self, op: &str, inputs: &[&str], attrs: &[(&str, Attr)]) -> String {
        let out = self.fresh(&op.to_lowercase());
        self.node_named(op, inputs, &[&out], attrs);
        out
    }

    pub fn node_named(&mut self, op: &str, inputs: &[&str], outputs: &[&str], attrs: &[(&str, Attr)]) {
        let mut n = Buf::default();
        for i in inputs {
            n.str(1, i);
        }
        for o in outputs {
            n.str(2, o);
        }
        n.str(3, &format!("{op}_{}", self.counter));
        n.str(4, op);
        for (name, a) in attrs {
            let mut ab = Buf::default();
            ab.str(1, name);
            match a {
                Attr::Float(f) => {
                    ab.f32(2, *f);
                    ab.int(20, 1);
                }
                Attr::Int(i) => {
                    ab.int(3, *i);
                    ab.int(20, 2);
                }
                Attr::Str(s) => {
                    ab.str(4, s);
                    ab.int(20, 3);
                }
                Attr::Ints(v) => {
                    for i in v {
                        ab.int(8, *i);
                    }
                    ab.int(20, 7);
                }
            }
            n.bytes(5, &ab.0);
        }
        self.nodes.key(1, 2);
        self.nodes.varint(n.0.len() as u64);
        self.nodes.0.extend_from_slice(&n.0);
    }

    pub fn init_f32(&mut self, name: &str, dims: &[usize], data: &[f32], as_f16: bool) -> String {
        let (data_type, raw) = if as_f16 {
            (FLOAT16, data.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect())
        } else {
            (FLOAT, data.iter().flat_map(|v| v.to_le_bytes()).collect())
        };
        self.inits.push(Initializer {
            name: name.to_string(),
            dims: dims.iter().map(|d| *d as i64).collect(),
            data_type,
            raw,
        });
        name.to_string()
    }

    pub fn init_i64(&mut self, name: &str, data: &[i64]) -> String {
        self.inits.push(Initializer {
            name: name.to_string(),
            dims: vec![data.len() as i64],
            data_type: INT64,
            raw: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        });
        name.to_string()
    }

    fn value_info(name: &str, elem: i32, dims: &[Dim]) -> Vec<u8> {
        let mut shape = Buf::default();
        for d in dims {
            let mut db = Buf::default();
            match d {
                Dim::Fixed(v) => db.int(1, *v),
                Dim::Sym(s) => db.str(2, s),
            }
            shape.bytes(1, &db.0);
        }
        let mut tt = Buf::default();
        tt.int(1, elem as i64);
        tt.bytes(2, &shape.0);
        let mut ty = Buf::default();
        ty.bytes(1, &tt.0);
        let mut vi = Buf::default();
        vi.str(1, name);
        vi.bytes(2, &ty.0);
        vi.0
    }

    pub fn input(&mut self, name: &str, elem: i32, dims: &[Dim]) {
        let v = Self::value_info(name, elem, dims);
        self.inputs.bytes(11, &v);
    }

    pub fn output(&mut self, name: &str, elem: i32, dims: &[Dim]) {
        let v = Self::value_info(name, elem, dims);
        self.outputs.bytes(12, &v);
    }

    pub fn finish(self, graph_name: &str, opset: i64) -> Vec<u8> {
        let mut g = Buf::default();
        g.0.extend_from_slice(&self.nodes.0);
        g.str(2, graph_name);
        for init in &self.inits {
            let mut t = Buf::default();
            for d in &init.dims {
                t.int(1, *d);
            }
            t.int(2, init.data_type as i64);
            t.str(8, &init.name);
            t.bytes(9, &init.raw);
            g.bytes(5, &t.0);
        }
        g.0.extend_from_slice(&self.inputs.0);
        g.0.extend_from_slice(&self.outputs.0);

        let mut m = Buf::default();
        m.int(1, 8); // ir_version
        m.str(2, "ki-upscaler");
        m.str(3, env!("CARGO_PKG_VERSION"));
        m.bytes(7, &g.0);
        let mut op = Buf::default();
        op.str(1, "");
        op.int(2, opset);
        m.bytes(8, &op.0);
        for (k, v) in &self.metadata {
            let mut e = Buf::default();
            e.str(1, k);
            e.str(2, v);
            m.bytes(14, &e.0);
        }
        m.0
    }
}
