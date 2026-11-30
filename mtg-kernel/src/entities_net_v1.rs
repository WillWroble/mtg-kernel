//! MageZero's `entities` network (NetGraph with `flat_zones: "entities"`,
//! WillWroble/MageZero `src/magezero/model.py`), in Rust, with forward,
//! backward and Adam.
//!
//! **Architecture** (the P2-1 recipe at d128): every node starts from its
//! type embedding; a leaf adds its vocab row plus `value * value_vector`
//! ("scaled" value encoding). Two top-down local passes, one pre-norm
//! transformer layer per node type, run ROOT -> PLAYER -> STACK_OBJECT ->
//! PERMANENT -> CARD -> ABILITY ("sequential": each stage reads the stages
//! before it): each node attends over itself, its leaves and its parents
//! (containment and pointer edges reversed), each token plus its edge label's
//! embedding. Then a global pre-norm encoder over `[CLS, internal nodes]`
//! with a final LayerNorm. The policy head scores each candidate node (legal
//! actions only); the value is `tanh(s_own - s_opp)` over the two PLAYER
//! tokens, the own player being the one with the `IsDecisionPlayer` leaf.
//! Leaf dropout (training only) spares that leaf. GELU is exact (erf).
//!
//! **Arithmetic.** f32, no determinism contract beyond the seeded leaf
//! dropout. Parameters are one flat vector ([`LayoutV1`]), so Adam and
//! checkpoints are plain slices. Gradients come from a small reverse-mode
//! tape ([`Tape`]) whose ops mirror the PyTorch modules.

use std::collections::HashMap;

pub const ROOT: u8 = 0;
pub const PLAYER: u8 = 1;
pub const ZONE: u8 = 2;
pub const STACK_OBJECT: u8 = 3;
pub const PERMANENT: u8 = 4;
pub const CARD: u8 = 5;
pub const ABILITY: u8 = 6;
pub const LEAF: u8 = 7;
const NODE_TYPES: usize = 8;
/// Down-pass order (NetGraph's STAGES reversed). ZONE has no nodes in the
/// entities view, so it gets no layer.
const LOCAL_TYPES: [u8; 6] = [ROOT, PLAYER, STACK_OBJECT, PERMANENT, CARD, ABILITY];

/// Groups per training forward: their substeps' graphs run as one batch.
const BATCH_GROUPS: usize = 16;

/// Edge label row of containment (a node's leaves and its abilities).
pub const EDGE_NONE: u16 = 0;
/// Edge label row of a card's name leaf.
pub const EDGE_NAME: u16 = 1;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConfigV1 {
    pub d_model: usize,
    pub heads: usize,
    pub ffn: usize,
    pub passes: usize,
    pub global_layers: usize,
    pub head_hidden: usize,
    pub leaf_vocab: usize,
    pub edge_vocab: usize,
    /// The leaf row whose leaf marks the deciding player.
    pub decision_row: usize,
    pub embed_std: f32,
    pub leaf_dropout: f32,
    /// A smooth bound on the policy logits, `cap * tanh(logit / cap)`;
    /// 0 is none (every container before it).
    pub logit_cap: f32,
}

impl ConfigV1 {
    /// The P2-1 recipe: d128, FF 256, 4 heads, 2 down passes, 2 global
    /// layers, embed_std 0.02, leaf dropout 0.1.
    pub fn p2_v1(leaf_vocab: usize, edge_vocab: usize, decision_row: usize) -> Self {
        Self {
            d_model: 128,
            heads: 4,
            ffn: 256,
            passes: 2,
            global_layers: 2,
            head_hidden: 256,
            leaf_vocab,
            edge_vocab,
            decision_row,
            embed_std: 0.02,
            leaf_dropout: 0.1,
            logit_cap: 0.0,
        }
    }

    /// The P2-1 recipe without leaf dropout and with policy logits capped at
    /// 10 (`cap * tanh(x / cap)`): uncapped, logits grew to the hundreds on a
    /// minority of decisions, and dropout at training only (not in play)
    /// could then make the played action look impossible to the update.
    pub fn p2_capped_v1(leaf_vocab: usize, edge_vocab: usize, decision_row: usize) -> Self {
        Self { leaf_dropout: 0.0, logit_cap: 10.0, ..Self::p2_v1(leaf_vocab, edge_vocab, decision_row) }
    }
}

/// A Linear's offsets: weight `[out, in]` row-major, then bias `[out]`.
#[derive(Clone, Copy, Debug)]
struct LinearIdx {
    w: usize,
    b: usize,
    i: usize,
    o: usize,
}

#[derive(Clone, Copy, Debug)]
struct NormIdx {
    g: usize,
    b: usize,
}

/// One pre-norm transformer layer (`nn.TransformerEncoderLayer`).
#[derive(Clone, Copy, Debug)]
struct BlockIdx {
    norm1: NormIdx,
    q: LinearIdx,
    k: LinearIdx,
    v: LinearIdx,
    out: LinearIdx,
    norm2: NormIdx,
    ff1: LinearIdx,
    ff2: LinearIdx,
}

#[derive(Clone, Debug)]
pub struct LayoutV1 {
    config: ConfigV1,
    leaf: usize,
    edge: usize,
    node_type: usize,
    value_vector: usize,
    cls: usize,
    /// `[pass][LOCAL_TYPES index]`.
    local: Vec<Vec<BlockIdx>>,
    global: Vec<BlockIdx>,
    final_norm: NormIdx,
    policy: (LinearIdx, LinearIdx),
    value: (LinearIdx, LinearIdx),
    len: usize,
}

impl LayoutV1 {
    pub fn of(config: ConfigV1) -> Self {
        let d = config.d_model;
        let mut len = 0;
        let mut take = |n: usize| {
            len += n;
            len - n
        };
        let linear = |take: &mut dyn FnMut(usize) -> usize, i: usize, o: usize| LinearIdx {
            w: take(o * i),
            b: take(o),
            i,
            o,
        };
        let leaf = take(config.leaf_vocab * d);
        let edge = take(config.edge_vocab * d);
        let node_type = take(NODE_TYPES * d);
        let value_vector = take(d);
        let cls = take(d);
        let block = |take: &mut dyn FnMut(usize) -> usize| {
            let norm1 = NormIdx { g: take(d), b: take(d) };
            // `in_proj` is q, k, v stacked, as PyTorch stores it.
            let (qw, kw, vw) = (take(d * d), take(d * d), take(d * d));
            let (qb, kb, vb) = (take(d), take(d), take(d));
            let q = LinearIdx { w: qw, b: qb, i: d, o: d };
            let k = LinearIdx { w: kw, b: kb, i: d, o: d };
            let v = LinearIdx { w: vw, b: vb, i: d, o: d };
            let out = linear(take, d, d);
            let norm2 = NormIdx { g: take(d), b: take(d) };
            let ff1 = linear(take, d, config.ffn);
            let ff2 = linear(take, config.ffn, d);
            BlockIdx { norm1, q, k, v, out, norm2, ff1, ff2 }
        };
        let local = (0..config.passes)
            .map(|_| LOCAL_TYPES.iter().map(|_| block(&mut take)).collect())
            .collect();
        let global = (0..config.global_layers).map(|_| block(&mut take)).collect();
        let final_norm = NormIdx { g: take(d), b: take(d) };
        let policy = (linear(&mut take, d, config.head_hidden), linear(&mut take, config.head_hidden, 1));
        let value = (linear(&mut take, d, config.head_hidden), linear(&mut take, config.head_hidden, 1));
        Self {
            config,
            leaf,
            edge,
            node_type,
            value_vector,
            cls,
            local,
            global,
            final_norm,
            policy,
            value,
            len,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    fn blocks(&self) -> impl Iterator<Item = &BlockIdx> {
        self.local.iter().flatten().chain(&self.global)
    }
}

/// One decision as a typed graph (MageZero's `Graphs` for one state).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EntityGraphV1 {
    pub node_type: Vec<u8>,
    /// Per node: the leaf's vocab row (unused for typed nodes).
    pub leaf_row: Vec<u32>,
    /// Per node: the leaf's numeric value (0 for typed nodes).
    pub leaf_value: Vec<f32>,
    /// `(child, parent, edge label row)`.
    pub edges: Vec<(u32, u32, u16)>,
    /// The candidate node of each legal action, in action order.
    pub candidates: Vec<u32>,
}

impl EntityGraphV1 {
    pub fn validate(&self, config: &ConfigV1) -> Result<(), String> {
        let n = self.node_type.len();
        if self.leaf_row.len() != n || self.leaf_value.len() != n {
            return Err("entities graph node arrays differ in length".into());
        }
        for (i, &t) in self.node_type.iter().enumerate() {
            if t as usize >= NODE_TYPES || t == ZONE {
                return Err(format!("entities graph node {i} has type {t}"));
            }
            if t == LEAF && (self.leaf_row[i] as usize >= config.leaf_vocab || !self.leaf_value[i].is_finite()) {
                return Err(format!("entities graph leaf {i} is out of range"));
            }
        }
        for &(c, p, l) in &self.edges {
            if c as usize >= n || p as usize >= n || l as usize >= config.edge_vocab {
                return Err("entities graph edge out of range".into());
            }
            if self.node_type[p as usize] == LEAF {
                return Err("entities graph edge has a leaf parent".into());
            }
        }
        if self.candidates.is_empty() {
            return Err("entities graph has no candidates".into());
        }
        if self.candidates.iter().any(|&c| c as usize >= n || self.node_type[c as usize] == LEAF) {
            return Err("entities graph candidate is not an internal node".into());
        }
        let players = self.node_type.iter().filter(|&&t| t == PLAYER).count();
        if players != 2 {
            return Err(format!("entities graph has {players} players"));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- the tape

type Id = usize;

enum Op {
    /// A constant (no gradient): cached leaf keys and values.
    Const,
    /// Rows of a training batch's leaf keys (`half` 0) or values (1); their
    /// gradient goes to the batch ([`LeafBatch`]).
    LeafRows { rows: Vec<usize>, half: usize },
    /// Rows of a parameter table: `[rows.len(), width]`.
    Gather { table: usize, width: usize, rows: Vec<usize> },
    /// One parameter vector: `[1, width]`.
    Param { off: usize },
    Linear { x: Id, l: LinearIdx },
    Add { a: Id, b: Id },
    /// `x[r] += scale[r] * w[off..off + width]`.
    AddScaled { x: Id, off: usize, scale: Vec<f32> },
    Norm { x: Id, n: NormIdx, mean: Vec<f32>, rstd: Vec<f32> },
    Gelu { x: Id },
    Relu { x: Id },
    /// `cap * tanh(x / cap)`.
    Cap { x: Id, cap: f32 },
    Rows { x: Id, idx: Vec<usize> },
    /// `base` with `rows` replaced by `src`'s rows (`index_copy`).
    Replace { base: Id, src: Id, rows: Vec<usize> },
    Concat { parts: Vec<Id> },
    /// Multi-head attention: query `i` attends over `keys[i]` (rows of k, v).
    Attend { q: Id, k: Id, v: Id, keys: Vec<Vec<usize>>, probs: Vec<f32> },
}

struct Tape<'m> {
    w: &'m [f32],
    heads: usize,
    vals: Vec<Vec<f32>>,
    width: Vec<usize>,
    ops: Vec<Op>,
}

impl<'m> Tape<'m> {
    fn new(w: &'m [f32], heads: usize) -> Self {
        Self { w, heads, vals: Vec::new(), width: Vec::new(), ops: Vec::new() }
    }

    fn push(&mut self, op: Op, val: Vec<f32>, width: usize) -> Id {
        self.ops.push(op);
        self.vals.push(val);
        self.width.push(width);
        self.vals.len() - 1
    }

    fn rows(&self, x: Id) -> usize {
        self.vals[x].len() / self.width[x]
    }

    fn gather(&mut self, table: usize, width: usize, rows: Vec<usize>) -> Id {
        let mut val = Vec::with_capacity(rows.len() * width);
        for &r in &rows {
            val.extend_from_slice(&self.w[table + r * width..table + (r + 1) * width]);
        }
        self.push(Op::Gather { table, width, rows }, val, width)
    }

    fn constant(&mut self, val: Vec<f32>, width: usize) -> Id {
        self.push(Op::Const, val, width)
    }

    fn param(&mut self, off: usize, width: usize) -> Id {
        let val = self.w[off..off + width].to_vec();
        self.push(Op::Param { off }, val, width)
    }

    fn linear(&mut self, x: Id, l: LinearIdx) -> Id {
        let n = self.rows(x);
        let mut y = Vec::with_capacity(n * l.o);
        for _ in 0..n {
            y.extend_from_slice(&self.w[l.b..l.b + l.o]);
        }
        // y += x W^T (W is [o, i] row-major).
        gemm(n, l.i, l.o, &self.vals[x], (l.i, 1), &self.w[l.w..l.w + l.o * l.i], (1, l.i), &mut y, l.o);
        self.push(Op::Linear { x, l }, y, l.o)
    }

    fn add(&mut self, a: Id, b: Id) -> Id {
        let val = self.vals[a].iter().zip(&self.vals[b]).map(|(x, y)| x + y).collect();
        let width = self.width[a];
        self.push(Op::Add { a, b }, val, width)
    }

    fn add_scaled(&mut self, x: Id, off: usize, scale: Vec<f32>) -> Id {
        let width = self.width[x];
        let mut val = self.vals[x].clone();
        for (r, s) in scale.iter().enumerate() {
            for (out, w) in val[r * width..(r + 1) * width].iter_mut().zip(&self.w[off..off + width]) {
                *out += s * w;
            }
        }
        self.push(Op::AddScaled { x, off, scale }, val, width)
    }

    fn norm(&mut self, x: Id, n: NormIdx) -> Id {
        let width = self.width[x];
        let rows = self.rows(x);
        let (mut mean, mut rstd) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
        let mut val = vec![0.0; rows * width];
        for r in 0..rows {
            let xr = &self.vals[x][r * width..(r + 1) * width];
            let m = xr.iter().sum::<f32>() / width as f32;
            let var = xr.iter().map(|v| (v - m) * (v - m)).sum::<f32>() / width as f32;
            let s = 1.0 / (var + 1e-5).sqrt();
            for c in 0..width {
                val[r * width + c] = (xr[c] - m) * s * self.w[n.g + c] + self.w[n.b + c];
            }
            mean.push(m);
            rstd.push(s);
        }
        self.push(Op::Norm { x, n, mean, rstd }, val, width)
    }

    fn gelu(&mut self, x: Id) -> Id {
        let val = self.vals[x].iter().map(|&v| gelu(v)).collect();
        let width = self.width[x];
        self.push(Op::Gelu { x }, val, width)
    }

    fn relu(&mut self, x: Id) -> Id {
        let val = self.vals[x].iter().map(|&v| v.max(0.0)).collect();
        let width = self.width[x];
        self.push(Op::Relu { x }, val, width)
    }

    fn cap(&mut self, x: Id, cap: f32) -> Id {
        let val = self.vals[x].iter().map(|&v| cap * (v / cap).tanh()).collect();
        let width = self.width[x];
        self.push(Op::Cap { x, cap }, val, width)
    }

    fn select(&mut self, x: Id, idx: Vec<usize>) -> Id {
        let width = self.width[x];
        let mut val = Vec::with_capacity(idx.len() * width);
        for &r in &idx {
            val.extend_from_slice(&self.vals[x][r * width..(r + 1) * width]);
        }
        self.push(Op::Rows { x, idx }, val, width)
    }

    fn replace(&mut self, base: Id, src: Id, rows: Vec<usize>) -> Id {
        let width = self.width[base];
        let mut val = self.vals[base].clone();
        for (k, &r) in rows.iter().enumerate() {
            val[r * width..(r + 1) * width].copy_from_slice(&self.vals[src][k * width..(k + 1) * width]);
        }
        self.push(Op::Replace { base, src, rows }, val, width)
    }

    fn concat(&mut self, parts: Vec<Id>) -> Id {
        let width = self.width[parts[0]];
        let val = parts.iter().flat_map(|&p| self.vals[p].iter().copied()).collect();
        self.push(Op::Concat { parts }, val, width)
    }

    fn attend(&mut self, q: Id, k: Id, v: Id, keys: Vec<Vec<usize>>) -> Id {
        let d = self.width[q];
        let (h, dh) = (self.heads, d / self.heads);
        let scale = 1.0 / (dh as f32).sqrt();
        let mut out = vec![0.0; keys.len() * d];
        let mut probs = Vec::new();
        let (qs, ks, vs) = (&self.vals[q], &self.vals[k], &self.vals[v]);
        for (i, list) in keys.iter().enumerate() {
            for head in 0..h {
                let qi = &qs[i * d + head * dh..i * d + (head + 1) * dh];
                let start = probs.len();
                for &j in list {
                    let kj = &ks[j * d + head * dh..j * d + (head + 1) * dh];
                    probs.push(qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale);
                }
                let p = &mut probs[start..];
                let m = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for x in p.iter_mut() {
                    *x = (*x - m).exp();
                    sum += *x;
                }
                for x in p.iter_mut() {
                    *x /= sum;
                }
                let oi = &mut out[i * d + head * dh..i * d + (head + 1) * dh];
                for (&j, &pj) in list.iter().zip(&probs[start..]) {
                    for (o, vj) in oi.iter_mut().zip(&vs[j * d + head * dh..j * d + (head + 1) * dh]) {
                        *o += pj * vj;
                    }
                }
            }
        }
        self.push(Op::Attend { q, k, v, keys, probs }, out, d)
    }

    /// Back-propagates `seed` (gradients of the given outputs) into `grad`,
    /// and leaf-row gradients into `leaf_grad` (`[k, v]` rows).
    fn backward(&self, seed: Vec<(Id, Vec<f32>)>, grad: &mut [f32], leaf_grad: &mut [f32]) {
        let mut g: Vec<Option<Vec<f32>>> = (0..self.vals.len()).map(|_| None).collect();
        for (id, s) in seed {
            acc(&mut g, id, &s, self.vals[id].len());
        }
        for id in (0..self.ops.len()).rev() {
            let Some(dy) = g[id].take() else { continue };
            let width = self.width[id];
            match &self.ops[id] {
                Op::Const => {}
                Op::LeafRows { rows, half } => {
                    for (k, &r) in rows.iter().enumerate() {
                        let at = (2 * r + half) * width;
                        for (g, d) in leaf_grad[at..at + width].iter_mut().zip(&dy[k * width..(k + 1) * width]) {
                            *g += d;
                        }
                    }
                }
                Op::Gather { table, width, rows } => {
                    for (k, &r) in rows.iter().enumerate() {
                        for c in 0..*width {
                            grad[table + r * width + c] += dy[k * width + c];
                        }
                    }
                }
                Op::Param { off } => {
                    for (gw, d) in grad[*off..*off + width].iter_mut().zip(&dy) {
                        *gw += d;
                    }
                }
                Op::Linear { x, l } => {
                    let xs = &self.vals[*x];
                    let n = xs.len() / l.i;
                    for r in 0..n {
                        for (gb, d) in grad[l.b..l.b + l.o].iter_mut().zip(&dy[r * l.o..(r + 1) * l.o]) {
                            *gb += d;
                        }
                    }
                    // dW += dy^T x, dx = dy W.
                    gemm(l.o, n, l.i, &dy, (1, l.o), xs, (l.i, 1), &mut grad[l.w..l.w + l.o * l.i], l.i);
                    let mut dx = vec![0.0; xs.len()];
                    gemm(n, l.o, l.i, &dy, (l.o, 1), &self.w[l.w..l.w + l.o * l.i], (l.i, 1), &mut dx, l.i);
                    acc(&mut g, *x, &dx, xs.len());
                }
                Op::Add { a, b } => {
                    acc(&mut g, *a, &dy, dy.len());
                    acc(&mut g, *b, &dy, dy.len());
                }
                Op::AddScaled { x, off, scale } => {
                    for (r, s) in scale.iter().enumerate() {
                        for c in 0..width {
                            grad[off + c] += s * dy[r * width + c];
                        }
                    }
                    acc(&mut g, *x, &dy, dy.len());
                }
                Op::Norm { x, n, mean, rstd } => {
                    let xs = &self.vals[*x];
                    let mut dx = vec![0.0; xs.len()];
                    for r in 0..mean.len() {
                        let xr = &xs[r * width..(r + 1) * width];
                        let dyr = &dy[r * width..(r + 1) * width];
                        let (m, s) = (mean[r], rstd[r]);
                        let (mut sum_g, mut sum_gx) = (0.0, 0.0);
                        for c in 0..width {
                            let xhat = (xr[c] - m) * s;
                            grad[n.g + c] += dyr[c] * xhat;
                            grad[n.b + c] += dyr[c];
                            let gc = dyr[c] * self.w[n.g + c];
                            sum_g += gc;
                            sum_gx += gc * xhat;
                        }
                        let inv = 1.0 / width as f32;
                        for c in 0..width {
                            let xhat = (xr[c] - m) * s;
                            let gc = dyr[c] * self.w[n.g + c];
                            dx[r * width + c] = s * (gc - inv * sum_g - xhat * inv * sum_gx);
                        }
                    }
                    acc(&mut g, *x, &dx, xs.len());
                }
                Op::Gelu { x } => {
                    let dx: Vec<f32> = self.vals[*x].iter().zip(&dy).map(|(&v, d)| d * gelu_grad(v)).collect();
                    acc(&mut g, *x, &dx, dx.len());
                }
                Op::Relu { x } => {
                    let dx: Vec<f32> =
                        self.vals[*x].iter().zip(&dy).map(|(&v, &d)| if v > 0.0 { d } else { 0.0 }).collect();
                    acc(&mut g, *x, &dx, dx.len());
                }
                Op::Cap { x, cap } => {
                    let dx: Vec<f32> = self.vals[*x]
                        .iter()
                        .zip(&dy)
                        .map(|(&v, &d)| {
                            let t = (v / cap).tanh();
                            d * (1.0 - t * t)
                        })
                        .collect();
                    acc(&mut g, *x, &dx, dx.len());
                }
                Op::Rows { x, idx } => {
                    let mut dx = vec![0.0; self.vals[*x].len()];
                    for (k, &r) in idx.iter().enumerate() {
                        for c in 0..width {
                            dx[r * width + c] += dy[k * width + c];
                        }
                    }
                    acc(&mut g, *x, &dx, dx.len());
                }
                Op::Replace { base, src, rows } => {
                    let mut db = dy.clone();
                    let mut ds = vec![0.0; rows.len() * width];
                    for (k, &r) in rows.iter().enumerate() {
                        ds[k * width..(k + 1) * width].copy_from_slice(&dy[r * width..(r + 1) * width]);
                        db[r * width..(r + 1) * width].fill(0.0);
                    }
                    acc(&mut g, *base, &db, db.len());
                    acc(&mut g, *src, &ds, ds.len());
                }
                Op::Concat { parts } => {
                    let mut at = 0;
                    for &p in parts {
                        let len = self.vals[p].len();
                        acc(&mut g, p, &dy[at..at + len], len);
                        at += len;
                    }
                }
                Op::Attend { q, k, v, keys, probs } => {
                    let d = width;
                    let (h, dh) = (self.heads, d / self.heads);
                    let scale = 1.0 / (dh as f32).sqrt();
                    let (qs, ks, vs) = (&self.vals[*q], &self.vals[*k], &self.vals[*v]);
                    let (mut dq, mut dk, mut dv) = (vec![0.0; qs.len()], vec![0.0; ks.len()], vec![0.0; vs.len()]);
                    let mut at = 0;
                    let mut dp = Vec::new();
                    for (i, list) in keys.iter().enumerate() {
                        for head in 0..h {
                            let (lo, hi) = (head * dh, (head + 1) * dh);
                            let p = &probs[at..at + list.len()];
                            at += list.len();
                            let dout = &dy[i * d + lo..i * d + hi];
                            dp.clear();
                            for (&j, &pj) in list.iter().zip(p) {
                                let vj = &vs[j * d + lo..j * d + hi];
                                dp.push(dout.iter().zip(vj).map(|(a, b)| a * b).sum::<f32>());
                                for (dvj, o) in dv[j * d + lo..j * d + hi].iter_mut().zip(dout) {
                                    *dvj += pj * o;
                                }
                            }
                            let dot: f32 = p.iter().zip(&dp).map(|(a, b)| a * b).sum();
                            for ((&j, &pj), &dpj) in list.iter().zip(p).zip(&dp) {
                                let ds = pj * (dpj - dot) * scale;
                                for c in lo..hi {
                                    dq[i * d + c] += ds * ks[j * d + c];
                                    dk[j * d + c] += ds * qs[i * d + c];
                                }
                            }
                        }
                    }
                    acc(&mut g, *q, &dq, dq.len());
                    acc(&mut g, *k, &dk, dk.len());
                    acc(&mut g, *v, &dv, dv.len());
                }
            }
        }
    }
}

/// `c += a b` for an `m x k` matrix `a` and a `k x n` matrix `b`, each given
/// with its (row, column) strides, and `c` row-major with row stride `ldc`.
#[allow(clippy::too_many_arguments)]
fn gemm(m: usize, k: usize, n: usize, a: &[f32], sa: (usize, usize), b: &[f32], sb: (usize, usize), c: &mut [f32], ldc: usize) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    assert!(
        (m - 1) * sa.0 + (k - 1) * sa.1 < a.len() && (k - 1) * sb.0 + (n - 1) * sb.1 < b.len() && (m - 1) * ldc + n <= c.len(),
        "gemm operands out of range"
    );
    // SAFETY: the assert bounds every element the strides reach.
    unsafe {
        matrixmultiply::sgemm(
            m, k, n, 1.0,
            a.as_ptr(), sa.0 as isize, sa.1 as isize,
            b.as_ptr(), sb.0 as isize, sb.1 as isize,
            1.0, c.as_mut_ptr(), ldc as isize, 1,
        );
    }
}

fn acc(g: &mut [Option<Vec<f32>>], id: Id, d: &[f32], len: usize) {
    match &mut g[id] {
        Some(x) => x.iter_mut().zip(d).for_each(|(a, b)| *a += b),
        slot => {
            debug_assert_eq!(d.len(), len);
            *slot = Some(d.to_vec());
        }
    }
}

fn erf(x: f32) -> f32 {
    // Abramowitz and Stegun 7.1.26 in f64 (|error| < 1.5e-7).
    let x = x as f64;
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
            * t
            * (-x * x).exp();
    (if x >= 0.0 { y } else { -y }) as f32
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn gelu_grad(x: f32) -> f32 {
    let cdf = 0.5 * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2));
    let pdf = (-0.5 * x * x).exp() / (2.0 * std::f32::consts::PI).sqrt();
    cdf + x * pdf
}

// --------------------------------------------------------------- the model

/// SplitMix64: parameter init and leaf dropout.
#[derive(Clone, Debug)]
pub struct RngV1(u64);

impl RngV1 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn uniform(&mut self, bound: f32) -> f32 {
        (2.0 * self.unit() - 1.0) * bound
    }

    fn normal(&mut self) -> f32 {
        let u1 = ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let u2 = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

/// A network: its layout and parameters. `id` names one set of parameter
/// values for the leaf key/value cache: a clone shares it (same values), and
/// anything that changes `values` must take a fresh one ([`next_id`]).
#[derive(Clone, Debug)]
pub struct EntitiesNetV1 {
    pub layout: LayoutV1,
    pub values: Vec<f32>,
    id: u64,
    /// The GPU server's name for these parameters (`entities_remote_v1`):
    /// when set, `score` asks the server, which holds this state.
    pub remote_state: Option<String>,
}

/// The leaf key/value rows of one batch of training forwards: each distinct
/// leaf token computed once, its gradients summed, then one backward
/// ([`EntitiesNetV1::leaf_backward`]). The weights are fixed within a batch.
#[derive(Default)]
struct LeafBatch {
    index: HashMap<LeafKey, usize>,
    keys: Vec<LeafKey>,
    /// `[k, v]` per key.
    kv: Vec<f32>,
    grad: Vec<f32>,
}

fn next_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Cache key of one leaf token's keys and values: (local block, leaf row,
/// value bits, edge label).
type LeafKey = (u16, u32, u32, u16);
/// Entries kept per thread and network before the cache starts over.
static LEAF_CACHE_CAPACITY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1 << 18);

/// The distinct `keys` a cache `map` must compute: its misses, or, when they
/// would overflow `capacity`, every key after clearing the map (a clear
/// drops this decision's hits too).
fn keys_to_fill(map: &mut HashMap<LeafKey, Box<[f32]>>, keys: &[LeafKey], capacity: usize) -> Vec<LeafKey> {
    let distinct = |keys: &mut Vec<LeafKey>| {
        keys.sort_unstable();
        keys.dedup();
    };
    let mut missing: Vec<LeafKey> = keys.iter().copied().filter(|x| !map.contains_key(x)).collect();
    distinct(&mut missing);
    if map.len() + missing.len() > capacity {
        map.clear();
        missing = keys.to_vec();
        distinct(&mut missing);
    }
    missing
}

thread_local! {
    /// Per thread, per network id: cached `[k, v]` rows of leaf tokens. Holds
    /// the last four networks a thread scored with.
    static LEAF_KV: std::cell::RefCell<Vec<(u64, HashMap<LeafKey, Box<[f32]>>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// One forward's outputs.
pub struct OutputV1 {
    pub logits: Vec<f32>,
    pub value: f32,
}

/// What [`EntitiesNetV1::forward`] keeps for the backward pass.
struct Forward<'m> {
    tape: Tape<'m>,
    logits: Id,
    /// Each graph's rows of `logits`.
    ranges: Vec<std::ops::Range<usize>>,
    score: Id,
    /// Per PLAYER row of `score`: +1 for the deciding player, -1 otherwise.
    signs: Vec<f32>,
    values: Vec<f32>,
}

impl EntitiesNetV1 {
    /// PyTorch's initialization: embedding rows N(0, embed_std²) (the edge
    /// table's padding row 0 aside, since row 0 is containment here), CLS
    /// N(0, 1), `in_proj` Xavier-uniform with zero bias, `out_proj` default
    /// weight with zero bias, other Linears U(±1/sqrt(in)), LayerNorm 1 / 0.
    pub fn init(config: ConfigV1, seed: u64) -> Self {
        let layout = LayoutV1::of(config);
        let mut w = vec![0.0f32; layout.len];
        let mut rng = RngV1::new(seed);
        let d = config.d_model;
        let std = config.embed_std;
        let tables = [
            (layout.leaf, config.leaf_vocab * d),
            (layout.edge, config.edge_vocab * d),
            (layout.node_type, NODE_TYPES * d),
            (layout.value_vector, d),
        ];
        for (off, len) in tables {
            w[off..off + len].iter_mut().for_each(|x| *x = std * rng.normal());
        }
        w[layout.cls..layout.cls + d].iter_mut().for_each(|x| *x = rng.normal());
        let default = |w: &mut [f32], l: LinearIdx, rng: &mut RngV1| {
            let bound = 1.0 / (l.i as f32).sqrt();
            w[l.w..l.w + l.o * l.i].iter_mut().for_each(|x| *x = rng.uniform(bound));
            w[l.b..l.b + l.o].iter_mut().for_each(|x| *x = rng.uniform(bound));
        };
        let norm = |w: &mut [f32], n: NormIdx| w[n.g..n.g + d].fill(1.0);
        for b in layout.blocks() {
            norm(&mut w, b.norm1);
            norm(&mut w, b.norm2);
            let xavier = (6.0 / (d + 3 * d) as f32).sqrt();
            for l in [b.q, b.k, b.v] {
                w[l.w..l.w + d * d].iter_mut().for_each(|x| *x = rng.uniform(xavier));
            }
            let bound = 1.0 / (d as f32).sqrt();
            w[b.out.w..b.out.w + d * d].iter_mut().for_each(|x| *x = rng.uniform(bound));
            default(&mut w, b.ff1, &mut rng);
            default(&mut w, b.ff2, &mut rng);
        }
        norm(&mut w, layout.final_norm);
        for l in [layout.policy.0, layout.policy.1, layout.value.0, layout.value.1] {
            default(&mut w, l, &mut rng);
        }
        Self { layout, values: w, id: next_id(), remote_state: None }
    }

    pub fn from_values(config: ConfigV1, values: Vec<f32>) -> Result<Self, String> {
        let layout = LayoutV1::of(config);
        if values.len() != layout.len {
            return Err(format!("entities net expects {} parameters, got {}", layout.len, values.len()));
        }
        Ok(Self { layout, values, id: next_id(), remote_state: None })
    }

    pub fn config(&self) -> ConfigV1 {
        self.layout.config
    }

    /// Scores one decision (inference: no dropout): on the GPU server when
    /// it holds these parameters and enough scores are in progress to batch
    /// (`entities_remote_v1::ActiveV1`), else here.
    pub fn score(&self, graph: &EntityGraphV1) -> Result<OutputV1, String> {
        #[cfg(unix)]
        let active = crate::entities_remote_v1::ActiveV1::enter();
        #[cfg(unix)]
        if let Some(state) = self.remote_state.as_ref().filter(|_| active.busy()) {
            let (logits, value) = crate::entities_remote_v1::score_v1(state, graph)?;
            return Ok(OutputV1 { logits, value });
        }
        let f = self.forward(&[graph], None, None)?;
        Ok(OutputV1 { logits: f.tape.vals[f.logits].clone(), value: f.values[0] })
    }

    /// One pre-norm transformer layer whose queries are `nodes` and whose
    /// keys are `keys[i]` rows of `[nodes, tokens, cached]` (`LocalLayer` /
    /// `TransformerEncoderLayer`): attention, then the FFN, with residuals.
    /// `cached` are precomputed key and value rows (leaf tokens).
    fn block(
        &self,
        t: &mut Tape<'_>,
        b: &BlockIdx,
        nodes: Id,
        tokens: Option<Id>,
        cached: Option<(Id, Id)>,
        keys: Vec<Vec<usize>>,
    ) -> Id {
        let xn = t.norm(nodes, b.norm1);
        let q = t.linear(xn, b.q);
        let kv_in = match tokens {
            Some(tok) => {
                let tn = t.norm(tok, b.norm1);
                t.concat(vec![xn, tn])
            }
            None => xn,
        };
        let mut k = t.linear(kv_in, b.k);
        let mut v = t.linear(kv_in, b.v);
        if let Some((ck, cv)) = cached {
            k = t.concat(vec![k, ck]);
            v = t.concat(vec![v, cv]);
        }
        let a = t.attend(q, k, v, keys);
        let o = t.linear(a, b.out);
        let x = t.add(nodes, o);
        let xn2 = t.norm(x, b.norm2);
        let f1 = t.linear(xn2, b.ff1);
        let f1 = t.gelu(f1);
        let f2 = t.linear(f1, b.ff2);
        t.add(x, f2)
    }

    /// The key and value rows of `leaves` (leaf node, edge label, owner) in
    /// local block `id`, as constants: from this thread's cache, computing
    /// the misses with the same ops (and so the same bits) as the uncached
    /// path: `LN1(type(LEAF) + row + value * value_vector + label)`, then K, V.
    /// In training (`batch`), the rows are the batch's and carry gradients.
    fn leaf_kv(
        &self,
        t: &mut Tape<'_>,
        id: u16,
        b: &BlockIdx,
        g: &EntityGraphV1,
        leaves: &[(usize, usize, usize)],
        batch: Option<&mut LeafBatch>,
    ) -> (Id, Id) {
        let d = self.layout.config.d_model;
        let key = |&(c, l, _): &(usize, usize, usize)| (id, g.leaf_row[c], g.leaf_value[c].to_bits(), l as u16);
        if let Some(batch) = batch {
            let mut missing: Vec<LeafKey> = leaves.iter().map(key).filter(|x| !batch.index.contains_key(x)).collect();
            missing.sort_unstable();
            missing.dedup();
            if !missing.is_empty() {
                let (m, mk, mv) = self.leaf_tape(b, &missing);
                for (j, x) in missing.iter().enumerate() {
                    batch.index.insert(*x, batch.keys.len());
                    batch.keys.push(*x);
                    batch.kv.extend_from_slice(&m.vals[mk][j * d..(j + 1) * d]);
                    batch.kv.extend_from_slice(&m.vals[mv][j * d..(j + 1) * d]);
                }
                batch.grad.resize(batch.kv.len(), 0.0);
            }
            let rows: Vec<usize> = leaves.iter().map(|l| batch.index[&key(l)]).collect();
            let half = |h: usize| rows.iter().flat_map(|&r| batch.kv[(2 * r + h) * d..(2 * r + h + 1) * d].iter().copied()).collect();
            let (k, v) = (half(0), half(1));
            let k = t.push(Op::LeafRows { rows: rows.clone(), half: 0 }, k, d);
            let v = t.push(Op::LeafRows { rows, half: 1 }, v, d);
            return (k, v);
        }
        let (mut k, mut v) = (Vec::with_capacity(leaves.len() * d), Vec::with_capacity(leaves.len() * d));
        LEAF_KV.with(|cell| {
            let mut all = cell.borrow_mut();
            if !all.iter().any(|(m, _)| *m == self.id) {
                if all.len() >= 4 {
                    all.remove(0);
                }
                all.push((self.id, HashMap::new()));
            }
            let map = &mut all.iter_mut().find(|(m, _)| *m == self.id).unwrap().1;
            let keys: Vec<LeafKey> = leaves.iter().map(key).collect();
            let capacity = LEAF_CACHE_CAPACITY.load(std::sync::atomic::Ordering::Relaxed);
            let missing = keys_to_fill(map, &keys, capacity);
            if !missing.is_empty() {
                let (m, mk, mv) = self.leaf_tape(b, &missing);
                for (j, x) in missing.iter().enumerate() {
                    let mut row = m.vals[mk][j * d..(j + 1) * d].to_vec();
                    row.extend_from_slice(&m.vals[mv][j * d..(j + 1) * d]);
                    map.insert(*x, row.into_boxed_slice());
                }
            }
            for leaf in leaves {
                let row = &map[&key(leaf)];
                k.extend_from_slice(&row[..d]);
                v.extend_from_slice(&row[d..]);
            }
        });
        (t.constant(k, d), t.constant(v, d))
    }

    /// The leaf tokens `keys` (all of block `b`) through `LN1`, K and V.
    fn leaf_tape(&self, b: &BlockIdx, keys: &[LeafKey]) -> (Tape<'_>, Id, Id) {
        let (lay, d) = (&self.layout, self.layout.config.d_model);
        let mut m = Tape::new(&self.values, lay.config.heads);
        let ty = m.gather(lay.node_type, d, vec![LEAF as usize; keys.len()]);
        let rows = m.gather(lay.leaf, d, keys.iter().map(|x| x.1 as usize).collect());
        let rows = m.add_scaled(rows, lay.value_vector, keys.iter().map(|x| f32::from_bits(x.2)).collect());
        let x = m.add(ty, rows);
        let lbl = m.gather(lay.edge, d, keys.iter().map(|x| x.3 as usize).collect());
        let tok = m.add(x, lbl);
        let tn = m.norm(tok, b.norm1);
        let (k, v) = (m.linear(tn, b.k), m.linear(tn, b.v));
        (m, k, v)
    }

    /// Back-propagates a batch's summed leaf-row gradients into `grad`, one
    /// leaf tape per local block.
    fn leaf_backward(&self, batch: &LeafBatch, grad: &mut [f32]) {
        let d = self.layout.config.d_model;
        let mut by_block: HashMap<u16, Vec<usize>> = HashMap::new();
        for (r, key) in batch.keys.iter().enumerate() {
            by_block.entry(key.0).or_default().push(r);
        }
        for (id, rows) in by_block {
            let id = id as usize;
            let b = &self.layout.local[id / LOCAL_TYPES.len()][id % LOCAL_TYPES.len()];
            let keys: Vec<LeafKey> = rows.iter().map(|&r| batch.keys[r]).collect();
            let (m, k, v) = self.leaf_tape(b, &keys);
            let half = |h: usize| rows.iter().flat_map(|&r| batch.grad[(2 * r + h) * d..(2 * r + h + 1) * d].iter().copied()).collect();
            m.backward(vec![(k, half(0)), (v, half(1))], grad, &mut []);
        }
    }

    /// Each leaf's visibility under leaf dropout (the deciding player's leaf
    /// is spared), drawn from `rng` in node order.
    fn dropout_mask(&self, g: &EntityGraphV1, rng: &mut RngV1) -> Vec<bool> {
        let config = self.layout.config;
        (0..g.node_type.len())
            .map(|i| {
                g.node_type[i] == LEAF
                    && (config.leaf_dropout <= 0.0
                        || g.leaf_row[i] as usize == config.decision_row
                        || rng.unit() >= config.leaf_dropout)
            })
            .collect()
    }

    /// A forward pass over a batch of graphs, packed as one graph whose
    /// components only meet in the per-graph global attention and heads.
    /// Inference (`masks` None: every leaf visible) reads leaf tokens from the
    /// thread's cache; training with a leaf `batch` reads them from it; with
    /// masks and no batch the leaf tokens run through the tape (the reference).
    fn forward<'m>(
        &'m self,
        graphs: &[&EntityGraphV1],
        masks: Option<&[Vec<bool>]>,
        mut batch: Option<&mut LeafBatch>,
    ) -> Result<Forward<'m>, String> {
        let config = self.layout.config;
        let lay = &self.layout;
        let d = config.d_model;
        let packed = pack(graphs, &config)?;
        let (g, graph_of) = (&packed.graph, &packed.graph_of);
        let n = g.node_type.len();
        let mut t = Tape::new(&self.values, config.heads);
        let visible: Vec<bool> = match masks {
            Some(masks) => masks.concat(),
            None => g.node_type.iter().map(|&x| x == LEAF).collect(),
        };
        if visible.len() != n {
            return Err("entities dropout masks do not match the graphs".into());
        }

        // Initial embeddings: type, plus a leaf's row and scaled value. With
        // a cache, leaf tokens come from it instead, and `h` holds only the
        // internal nodes: `row[i]` is node `i`'s row.
        let cache = masks.is_none() || batch.is_some();
        let held: Vec<usize> = (0..n).filter(|&i| !cache || g.node_type[i] != LEAF).collect();
        let mut row = vec![usize::MAX; n];
        for (r, &i) in held.iter().enumerate() {
            row[i] = r;
        }
        let types = t.gather(lay.node_type, d, held.iter().map(|&i| g.node_type[i] as usize).collect());
        let leaves: Vec<usize> = (0..n).filter(|&i| visible[i]).collect();
        let mut h = types;
        if !leaves.is_empty() && !cache {
            let rows = t.gather(lay.leaf, d, leaves.iter().map(|&i| g.leaf_row[i] as usize).collect());
            let rows = t.add_scaled(rows, lay.value_vector, leaves.iter().map(|&i| g.leaf_value[i]).collect());
            let typed = t.select(h, leaves.clone());
            let leaf_h = t.add(typed, rows);
            h = t.replace(h, leaf_h, leaves);
        }

        // Down passes: each node's tokens are its visible leaves and its
        // internal parents, each plus its edge label.
        let mut stages = Vec::new();
        for &ty in &LOCAL_TYPES {
            let nodes: Vec<usize> = (0..n).filter(|&i| g.node_type[i] == ty).collect();
            if nodes.is_empty() {
                stages.push(None);
                continue;
            }
            let pos: HashMap<usize, usize> = nodes.iter().enumerate().map(|(k, &i)| (i, k)).collect();
            // Tokens: (source node, edge label, owning position), internal
            // parents first, then leaves; keys index `[nodes, parents, leaves]`.
            let (mut parents, mut leaf_tokens) = (Vec::new(), Vec::new());
            for &(c, p, l) in &g.edges {
                let (c, p) = (c as usize, p as usize);
                if g.node_type[c] == LEAF {
                    if let (true, Some(&k)) = (visible[c], pos.get(&p)) {
                        leaf_tokens.push((c, l as usize, k));
                    }
                } else if let Some(&k) = pos.get(&c) {
                    parents.push((p, l as usize, k));
                }
            }
            let mut keys: Vec<Vec<usize>> = (0..nodes.len()).map(|k| vec![k]).collect();
            for (j, &(_, _, k)) in parents.iter().chain(&leaf_tokens).enumerate() {
                keys[k].push(nodes.len() + j);
            }
            stages.push(Some((nodes, parents, leaf_tokens, keys)));
        }
        let tokens_of = |t: &mut Tape<'_>, h: Id, list: &[(usize, usize, usize)]| {
            let tok = t.select(h, list.iter().map(|x| row[x.0]).collect());
            let lbl = t.gather(lay.edge, d, list.iter().map(|x| x.1).collect());
            t.add(tok, lbl)
        };
        for pass in 0..config.passes {
            for (s, stage) in stages.iter().enumerate() {
                let Some((nodes, parents, leaf_tokens, keys)) = stage else { continue };
                let block = &lay.local[pass][s];
                let rows: Vec<usize> = nodes.iter().map(|&i| row[i]).collect();
                let x = t.select(h, rows.clone());
                let parent_tokens = (!parents.is_empty()).then(|| tokens_of(&mut t, h, parents));
                let (tokens, cached) = if leaf_tokens.is_empty() {
                    (parent_tokens, None)
                } else if cache {
                    let id = (pass * LOCAL_TYPES.len() + s) as u16;
                    let (k, v) = self.leaf_kv(&mut t, id, block, g, leaf_tokens, batch.as_deref_mut());
                    (parent_tokens, Some((k, v)))
                } else {
                    let leaf = tokens_of(&mut t, h, leaf_tokens);
                    (Some(parent_tokens.map_or(leaf, |p| t.concat(vec![p, leaf]))), None)
                };
                let out = self.block(&mut t, block, x, tokens, cached, keys.clone());
                h = t.replace(h, out, rows);
            }
        }

        // Global layers over each graph's [CLS, internal nodes]: rows are the
        // graphs' CLS tokens, then every internal node; keys stay per graph.
        let count = graphs.len();
        let internal: Vec<usize> = (0..n).filter(|&i| g.node_type[i] != LEAF).collect();
        let cls = t.param(lay.cls, d);
        let cls = t.select(cls, vec![0; count]);
        let body = t.select(h, internal.iter().map(|&i| row[i]).collect());
        let mut x = t.concat(vec![cls, body]);
        let slot: HashMap<usize, usize> = internal.iter().enumerate().map(|(k, &i)| (i, count + k)).collect();
        let mut members: Vec<Vec<usize>> = (0..count).map(|k| vec![k]).collect();
        for &i in &internal {
            members[graph_of[i]].push(slot[&i]);
        }
        let mut keys = members.clone();
        keys.extend(internal.iter().map(|&i| members[graph_of[i]].clone()));
        for b in &lay.global {
            x = self.block(&mut t, b, x, None, None, keys.clone());
        }
        let z = t.norm(x, lay.final_norm);

        // Policy: each candidate node's score, the graphs' candidates in order.
        let cand = t.select(z, g.candidates.iter().map(|c| slot[&(*c as usize)]).collect());
        let p1 = t.linear(cand, lay.policy.0);
        let p1 = t.relu(p1);
        let logits = t.linear(p1, lay.policy.1);
        let logits = if lay.config.logit_cap > 0.0 { t.cap(logits, lay.config.logit_cap) } else { logits };

        // Value: tanh(own player's score - the opponent's), per graph.
        let players: Vec<usize> = (0..n).filter(|&i| g.node_type[i] == PLAYER).collect();
        let pz = t.select(z, players.iter().map(|p| slot[p]).collect());
        let v1 = t.linear(pz, lay.value.0);
        let v1 = t.relu(v1);
        let score = t.linear(v1, lay.value.1);
        let mut signs = vec![0.0f32; players.len()];
        for (k, &p) in players.iter().enumerate() {
            signs[k] = if packed.own[p] { 1.0 } else { -1.0 };
        }
        let s = &t.vals[score];
        let values = (0..count)
            .map(|k| {
                if signs[2 * k] == signs[2 * k + 1] {
                    return Err("entities graph needs exactly one deciding player".to_string());
                }
                Ok((signs[2 * k] * s[2 * k] + signs[2 * k + 1] * s[2 * k + 1]).tanh())
            })
            .collect::<Result<Vec<f32>, String>>()?;
        Ok(Forward { tape: t, logits, ranges: packed.ranges, score, signs, values })
    }

    /// Back-propagates `dlogits` and `dvalues` (gradients of a loss with
    /// respect to the batch's outputs) into `grad`.
    fn backward(f: &Forward<'_>, dlogits: &[f32], dvalues: &[f32], grad: &mut [f32], leaf_grad: &mut [f32]) {
        let dscore: Vec<f32> = f
            .signs
            .iter()
            .enumerate()
            .map(|(k, sign)| dvalues[k / 2] * (1.0 - f.values[k / 2] * f.values[k / 2]) * sign)
            .collect();
        f.tape.backward(vec![(f.logits, dlogits.to_vec()), (f.score, dscore)], grad, leaf_grad);
    }
}

/// A batch of graphs as one: nodes, edges and candidates offset per graph,
/// each node's graph, each graph's logit range, and the deciding players.
struct Packed {
    graph: EntityGraphV1,
    graph_of: Vec<usize>,
    ranges: Vec<std::ops::Range<usize>>,
    own: Vec<bool>,
}

fn pack(graphs: &[&EntityGraphV1], config: &ConfigV1) -> Result<Packed, String> {
    let mut p = Packed { graph: EntityGraphV1::default(), graph_of: Vec::new(), ranges: Vec::new(), own: Vec::new() };
    for (k, g) in graphs.iter().enumerate() {
        g.validate(config)?;
        let base = p.graph.node_type.len() as u32;
        let out = &mut p.graph;
        out.node_type.extend_from_slice(&g.node_type);
        out.leaf_row.extend_from_slice(&g.leaf_row);
        out.leaf_value.extend_from_slice(&g.leaf_value);
        out.edges.extend(g.edges.iter().map(|&(c, q, l)| (c + base, q + base, l)));
        let first = out.candidates.len();
        out.candidates.extend(g.candidates.iter().map(|c| c + base));
        p.ranges.push(first..out.candidates.len());
        p.graph_of.extend(std::iter::repeat_n(k, g.node_type.len()));
        let mut own = vec![false; g.node_type.len()];
        for &(c, q, _) in &g.edges {
            if g.node_type[c as usize] == LEAF && g.leaf_row[c as usize] as usize == config.decision_row {
                own[q as usize] = true;
            }
        }
        p.own.extend(own);
    }
    if graphs.is_empty() {
        return Err("entities forward of no graphs".into());
    }
    Ok(p)
}

// --------------------------------------------------------------- training

/// One substep of a physical decision: its graph and the selected action.
pub struct SubstepV1<'a> {
    pub graph: &'a EntityGraphV1,
    pub selected: usize,
}

/// One RT1 group with its GAE advantage and value target.
pub struct GroupV1<'a> {
    pub substeps: Vec<SubstepV1<'a>>,
    pub advantage: f32,
    pub value_target: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LossV1 {
    pub group_count: usize,
    pub policy_term: f32,
    pub value_term: f32,
    pub loss: f32,
}

impl EntitiesNetV1 {
    /// The RT1 GAE loss (S's and net-8's): `(sum_g -A_g * joint_logp_g + c *
    /// sum_g (v_g - T_g)^2) / G`, `v_g` the group's first substep's value.
    /// Its gradient is added into `grad`. Training forwards use leaf dropout.
    /// Leaf dropout draws from a stream per group: `seed` and the group's
    /// ordinal in the batch.
    pub fn gae_loss_gradient(
        &self,
        groups: &[GroupV1<'_>],
        value_coefficient: f32,
        seed: u64,
        grad: &mut [f32],
    ) -> Result<LossV1, String> {
        self.gae_loss_gradient_scaled(groups, 0, groups.len(), value_coefficient, seed, grad)
    }

    /// [`Self::gae_loss_gradient`] of a part of a batch of `batch` groups
    /// starting at ordinal `first`: every term is divided by `batch`, and each
    /// group's dropout stream is its batch ordinal's, so however a batch is
    /// split the parts add up to the whole batch's terms and gradient.
    pub fn gae_loss_gradient_scaled(
        &self,
        groups: &[GroupV1<'_>],
        first: usize,
        batch: usize,
        value_coefficient: f32,
        seed: u64,
        grad: &mut [f32],
    ) -> Result<LossV1, String> {
        if groups.is_empty() || batch < first + groups.len() {
            return Err("entities update has no groups".into());
        }
        let count = batch as f32;
        let mut leaves = LeafBatch::default();
        let (mut policy_sum, mut value_sum) = (0.0f32, 0.0f32);
        // Every substep with its group, substep index and dropout mask (each
        // group's stream, in substep order), then forwards of BATCH_GROUPS
        // groups at a time.
        let mut rows = Vec::new();
        for (gi, group) in groups.iter().enumerate() {
            if group.substeps.is_empty() || !group.advantage.is_finite() || !group.value_target.is_finite() {
                return Err(format!("entities group {gi} is empty or has a non-finite target"));
            }
            let mut rng = RngV1::new(seed ^ RngV1::new((first + gi) as u64).next_u64());
            for (si, sub) in group.substeps.iter().enumerate() {
                rows.push((gi, si, sub, self.dropout_mask(sub.graph, &mut rng)));
            }
        }
        for part in rows.chunk_by(|a, b| a.0 / BATCH_GROUPS == b.0 / BATCH_GROUPS) {
            let graphs: Vec<&EntityGraphV1> = part.iter().map(|r| r.2.graph).collect();
            let masks: Vec<Vec<bool>> = part.iter().map(|r| r.3.clone()).collect();
            let f = self.forward(&graphs, Some(&masks), Some(&mut leaves))?;
            let all = &f.tape.vals[f.logits];
            let mut dlogits = vec![0.0f32; all.len()];
            let mut dvalues = vec![0.0f32; part.len()];
            for (k, &(gi, si, sub, _)) in part.iter().enumerate() {
                let group = &groups[gi];
                let range = f.ranges[k].clone();
                let logits = &all[range.clone()];
                if sub.selected >= logits.len() {
                    return Err(format!("entities group {gi} substep {si}: selected out of range"));
                }
                let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = m + logits.iter().map(|l| (l - m).exp()).sum::<f32>().ln();
                policy_sum += -group.advantage * (logits[sub.selected] - lse);
                let d_joint = -group.advantage / count;
                for (a, (out, l)) in dlogits[range].iter_mut().zip(logits).enumerate() {
                    *out = d_joint * ((a == sub.selected) as u8 as f32 - (l - lse).exp());
                }
                if si == 0 {
                    let err = f.values[k] - group.value_target;
                    value_sum += err * err;
                    dvalues[k] = value_coefficient * 2.0 * err / count;
                }
            }
            Self::backward(&f, &dlogits, &dvalues, grad, &mut leaves.grad);
        }
        self.leaf_backward(&leaves, grad);
        let (policy_term, value_term) = (policy_sum / count, value_sum / count);
        Ok(LossV1 {
            group_count: batch,
            policy_term,
            value_term,
            loss: policy_term + value_coefficient * value_term,
        })
    }
}

/// The network with Adam's moments (betas 0.9 / 0.999, eps 1e-8, as RT1).
#[derive(Clone, Debug)]
pub struct TrainStateV1 {
    pub model: EntitiesNetV1,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step: u64,
}

impl TrainStateV1 {
    pub fn fresh(model: EntitiesNetV1) -> Self {
        let len = model.values.len();
        Self { model, m: vec![0.0; len], v: vec![0.0; len], step: 0 }
    }

    pub fn adam_step(&mut self, grad: &[f32], learning_rate: f32) {
        self.model.id = next_id();
        self.model.remote_state = None;
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        self.step += 1;
        let c1 = 1.0 - b1.powi(self.step as i32);
        let c2 = 1.0 - b2.powi(self.step as i32);
        for (((w, m), v), g) in self.model.values.iter_mut().zip(&mut self.m).zip(&mut self.v).zip(grad) {
            *m = b1 * *m + (1.0 - b1) * g;
            *v = b2 * *v + (1.0 - b2) * g * g;
            *w -= learning_rate * (*m / c1) / ((*v / c2).sqrt() + eps);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> ConfigV1 {
        ConfigV1 {
            d_model: 8,
            heads: 2,
            ffn: 12,
            passes: 2,
            global_layers: 2,
            head_hidden: 6,
            leaf_vocab: 20,
            edge_vocab: 6,
            decision_row: 19,
            embed_std: 0.5,
            leaf_dropout: 0.0,
            logit_cap: 0.0,
        }
    }

    /// ROOT, two players, a permanent with an ability, a card in hand, a
    /// stack object targeting the permanent; leaves under each.
    fn graph() -> EntityGraphV1 {
        let mut g = EntityGraphV1::default();
        let node = |g: &mut EntityGraphV1, t: u8, row: u32, value: f32| {
            g.node_type.push(t);
            g.leaf_row.push(row);
            g.leaf_value.push(value);
            (g.node_type.len() - 1) as u32
        };
        let root = node(&mut g, ROOT, 0, 0.0);
        let me = node(&mut g, PLAYER, 0, 0.0);
        let you = node(&mut g, PLAYER, 0, 0.0);
        let perm = node(&mut g, PERMANENT, 0, 0.0);
        let abil = node(&mut g, ABILITY, 0, 0.0);
        let card = node(&mut g, CARD, 0, 0.0);
        let spell = node(&mut g, STACK_OBJECT, 0, 0.0);
        let pass = node(&mut g, ABILITY, 0, 0.0);
        let leaves = [
            (root, 1, 0.3, EDGE_NONE),
            (me, 19, 0.0, EDGE_NONE),
            (me, 2, 1.0, EDGE_NONE),
            (you, 2, 0.6, EDGE_NONE),
            (perm, 3, 0.0, EDGE_NAME),
            (perm, 4, 1.0, EDGE_NONE),
            (abil, 5, 2.0, EDGE_NONE),
            (card, 6, 0.0, EDGE_NAME),
            (spell, 7, 0.0, EDGE_NAME),
            (pass, 8, 0.0, EDGE_NONE),
        ];
        for (parent, row, value, label) in leaves {
            let leaf = node(&mut g, LEAF, row, value);
            g.edges.push((leaf, parent, label));
        }
        g.edges.push((abil, perm, EDGE_NONE));
        g.edges.push((pass, me, EDGE_NONE));
        g.edges.push((perm, spell, 3));
        g.candidates = vec![pass, abil, card];
        g
    }

    fn loss(net: &EntitiesNetV1, g: &EntityGraphV1) -> f32 {
        let group = GroupV1 { substeps: vec![SubstepV1 { graph: g, selected: 1 }], advantage: 0.7, value_target: -0.4 };
        let mut sink = vec![0.0; net.values.len()];
        net.gae_loss_gradient(&[group], 0.5, 1, &mut sink).unwrap().loss
    }

    #[test]
    fn gradient_matches_finite_differences() {
        gradient_check(tiny());
    }

    /// The capped head (`logit_cap`): a small cap, so its tanh bends the
    /// logits it trains through.
    #[test]
    fn capped_gradient_matches_finite_differences() {
        gradient_check(ConfigV1 { logit_cap: 0.5, ..tiny() });
    }

    #[test]
    fn capped_logits_stay_within_the_cap() {
        let config = ConfigV1 { logit_cap: 0.25, ..tiny() };
        let mut net = EntitiesNetV1::init(config, 5);
        for v in &mut net.values {
            *v *= 40.0; // logits far beyond the cap without it
        }
        let out = net.score(&graph()).unwrap();
        assert!(out.logits.iter().all(|x| x.abs() <= 0.25), "{:?}", out.logits);
        let uncapped = EntitiesNetV1 { layout: LayoutV1::of(tiny()), ..net.clone() };
        assert!(uncapped.score(&graph()).unwrap().logits.iter().any(|x| x.abs() > 0.25));
    }

    fn gradient_check(config: ConfigV1) {
        let net = EntitiesNetV1::init(config, 7);
        let g = graph();
        let group = GroupV1 { substeps: vec![SubstepV1 { graph: &g, selected: 1 }], advantage: 0.7, value_target: -0.4 };
        let mut grad = vec![0.0; net.values.len()];
        net.gae_loss_gradient(&[group], 0.5, 1, &mut grad).unwrap();
        let mut rng = RngV1::new(3);
        let (mut checked, mut worst) = (0, 0.0f32);
        for _ in 0..4000 {
            let i = (rng.next_u64() % net.values.len() as u64) as usize;
            let mut plus = net.clone();
            plus.values[i] += 1e-2;
            let mut minus = net.clone();
            minus.values[i] -= 1e-2;
            let numeric = (loss(&plus, &g) - loss(&minus, &g)) / 2e-2;
            if numeric.abs() < 1e-3 && grad[i].abs() < 1e-3 {
                continue;
            }
            let rel = (numeric - grad[i]).abs() / (numeric.abs().max(grad[i].abs()) + 1e-3);
            worst = worst.max(rel);
            checked += 1;
        }
        assert!(checked > 200, "only {checked} parameters had a gradient");
        assert!(worst < 0.05, "worst relative error {worst}");
    }

    #[test]
    fn value_is_antisymmetric_in_the_deciding_player() {
        let net = EntitiesNetV1::init(tiny(), 9);
        let g = graph();
        let mut swapped = g.clone();
        // Move the IsDecisionPlayer leaf from player 1 to player 2.
        let leaf = swapped.edges.iter().position(|&(c, _, _)| swapped.leaf_row[c as usize] == 19).unwrap();
        swapped.edges[leaf].1 = 2;
        let (a, b) = (net.score(&g).unwrap(), net.score(&swapped).unwrap());
        assert_eq!(a.logits.len(), 3);
        assert!(a.value.abs() < 1.0 && (a.value - b.value).abs() > 0.0);
    }

    #[test]
    fn cached_leaves_give_the_uncached_bits() {
        let net = EntitiesNetV1::init(tiny(), 13);
        let g = graph();
        let uncached = net.forward(&[&g], Some(&[net.dropout_mask(&g, &mut RngV1::new(1))]), None).unwrap();
        let reference: Vec<u32> = uncached.tape.vals[uncached.logits].iter().map(|x| x.to_bits()).collect();
        for _ in 0..2 {
            let cached = net.score(&g).unwrap();
            assert_eq!(cached.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), reference);
            assert_eq!(cached.value.to_bits(), uncached.values[0].to_bits());
        }
        let mut stepped = TrainStateV1::fresh(net);
        stepped.adam_step(&vec![1e-3; stepped.model.values.len()], 1e-2);
        let after = stepped.model.forward(&[&g], Some(&[stepped.model.dropout_mask(&g, &mut RngV1::new(1))]), None).unwrap();
        assert_eq!(stepped.model.score(&g).unwrap().value.to_bits(), after.values[0].to_bits());
    }

    /// Review finding: crossing the capacity with a hit and a miss in one
    /// decision must not drop the hit (it panicked), and scores as cold.
    #[test]
    fn cache_eviction_keeps_the_decisions_keys() {
        let net = EntitiesNetV1::init(tiny(), 17);
        let g = graph();
        net.score(&g).unwrap();
        let filled = LEAF_KV.with(|c| c.borrow().iter().find(|(m, _)| *m == net.id).unwrap().1.len());
        let mut changed = g.clone();
        let leaf = changed.node_type.iter().position(|&t| t == LEAF).unwrap();
        changed.leaf_value[leaf] += 1.0;
        let cold = net.forward(&[&changed], Some(&[net.dropout_mask(&changed, &mut RngV1::new(1))]), None).unwrap();
        // One block's worth of room: the changed leaf's misses overflow it.
        let mut map: HashMap<LeafKey, Box<[f32]>> = (0..filled as u32).map(|r| ((0, r, 0, 0), vec![].into())).collect();
        let keys = [(0u16, 0u32, 0u32, 0u16), (0, u32::MAX, 0, 0)];
        assert_eq!(keys_to_fill(&mut map, &keys, filled), keys.to_vec());
        LEAF_CACHE_CAPACITY.store(filled, std::sync::atomic::Ordering::Relaxed);
        let warm = net.score(&changed);
        LEAF_CACHE_CAPACITY.store(1 << 18, std::sync::atomic::Ordering::Relaxed);
        let warm = warm.unwrap();
        assert_eq!(warm.value.to_bits(), cold.values[0].to_bits());
        assert_eq!(
            warm.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            cold.tape.vals[cold.logits].iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    /// Review finding: a group's dropout mask must not depend on how the
    /// batch is split across workers.
    #[test]
    fn dropout_masks_do_not_depend_on_the_split() {
        let net = EntitiesNetV1::init(ConfigV1 { leaf_dropout: 0.5, ..tiny() }, 19);
        let g = graph();
        let groups: Vec<GroupV1> = (0..6)
            .map(|k| GroupV1 { substeps: vec![SubstepV1 { graph: &g, selected: k % 3 }], advantage: 0.3, value_target: 0.1 })
            .collect();
        let whole = |seed| {
            let mut grad = vec![0.0; net.values.len()];
            net.gae_loss_gradient(&groups, 0.5, seed, &mut grad).unwrap();
            grad
        };
        let mut split = vec![0.0; net.values.len()];
        for (k, part) in groups.chunks(4).enumerate() {
            let mut grad = vec![0.0; net.values.len()];
            net.gae_loss_gradient_scaled(part, 4 * k, groups.len(), 0.5, 7, &mut grad).unwrap();
            split.iter_mut().zip(&grad).for_each(|(a, b)| *a += b);
        }
        let distance = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let scale = whole(7).iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(distance(&whole(7), &split) < 1e-5 * scale, "split changed the masks");
        assert!(distance(&whole(7), &whole(8)) > 1e-3 * scale, "the seed must matter");
    }

    /// A packed batch scores each graph exactly as scoring it alone.
    #[test]
    fn a_batch_scores_each_graph_as_alone() {
        let net = EntitiesNetV1::init(tiny(), 23);
        let a = graph();
        let mut b = graph();
        b.leaf_value.iter_mut().for_each(|v| *v *= 0.5);
        b.candidates.truncate(2);
        let batch = net.forward(&[&a, &b, &a], None, None).unwrap();
        for (k, g) in [&a, &b, &a].into_iter().enumerate() {
            let alone = net.score(g).unwrap();
            let logits = &batch.tape.vals[batch.logits][batch.ranges[k].clone()];
            assert_eq!(logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), alone.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            assert_eq!(batch.values[k].to_bits(), alone.value.to_bits());
        }
    }

    #[test]
    fn adam_reduces_the_loss() {
        let mut state = TrainStateV1::fresh(EntitiesNetV1::init(tiny(), 11));
        let g = graph();
        let before = loss(&state.model, &g);
        for _ in 0..50 {
            let group =
                GroupV1 { substeps: vec![SubstepV1 { graph: &g, selected: 1 }], advantage: 0.7, value_target: -0.4 };
            let mut grad = vec![0.0; state.model.values.len()];
            state.model.gae_loss_gradient(&[group], 0.5, 1, &mut grad).unwrap();
            state.adam_step(&grad, 1e-2);
        }
        assert!(loss(&state.model, &g) < before);
    }

    #[test]
    fn p2_shape_has_about_the_recipes_size() {
        let layout = LayoutV1::of(ConfigV1::p2_v1(1500, 32, 0));
        // 6 types x 2 passes + 2 global blocks of ~132K, embeddings, heads.
        assert!((1_500_000..3_000_000).contains(&layout.len()), "{}", layout.len());
    }
}
