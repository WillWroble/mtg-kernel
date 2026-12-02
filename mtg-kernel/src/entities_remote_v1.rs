//! The client of the entities GPU server (`python/tools/entities_gpu_v1/
//! server.py`): with `MTG_ENTITIES_SERVER=PATH`, the entities net trains
//! there, batched on the GPU, instead of in `entities_net_v1`; with
//! `MTG_ENTITIES_REMOTE_SCORE=1` as well, it also scores there. Scoring stays
//! local by default: collection runs one game per update group (10), so the
//! server's batches are at most that, and the cached CPU forward is faster.
//!
//! The train-state container stays the source of truth: `load` hands the
//! server a container (only if it does not hold that state), `score` names
//! the state it expects, and `train` gets the next container back.
//!
//! Framing (the server's): a little-endian u32 header length, a JSON header,
//! then the header's `arrays` ([name, dtype, count]) back to back. Each
//! thread keeps one connection.
//!
//! Scores batch here, not on the server: collection threads hand their
//! graphs to [`BATCHERS_V1`] (`MTG_ENTITIES_BATCHERS`) batcher threads, which send each batch as one
//! packed `score_batch` (one request per batch instead of one per decision,
//! so the server's Python threads do not contend per decision). A batcher
//! takes what is waiting, and what arrives within `MTG_ENTITIES_BATCH_WAIT_US`
//! (default 200) microseconds, up to [`MAX_BATCH_V1`] graphs.
//!
//! A small batch costs the GPU about as much as a large one (kernel
//! launches), more than the cached CPU forward. With
//! `MTG_ENTITIES_REMOTE_MIN=N` set, a score goes to the server only while at
//! least N scores are in progress at once ([`ActiveV1`]), and is computed
//! here otherwise (the tail of a collection, when few games are left). That
//! makes each decision's backend depend on other threads' timing, so it is
//! for throughput measurements only; unset (the default), every score goes
//! to the server.

use crate::entities_net_v1::EntityGraphV1;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Batcher threads: one batch can be packed and sent while another is on
/// the GPU.
const BATCHERS_V1: usize = 2;
/// The most graphs in one batch.
const MAX_BATCH_V1: usize = 1024;

/// The server's socket, if one is configured.
pub(crate) fn server_v1() -> Option<String> {
    std::env::var("MTG_ENTITIES_SERVER").ok().filter(|path| !path.is_empty())
}

/// Whether scoring also goes to the server.
pub(crate) fn remote_scoring_v1() -> bool {
    server_v1().is_some() && std::env::var("MTG_ENTITIES_REMOTE_SCORE").is_ok_and(|v| v == "1")
}

thread_local! {
    /// This thread's connection to each server it has used.
    static CONNECTIONS: RefCell<BTreeMap<String, UnixStream>> = const { RefCell::new(BTreeMap::new()) };
}

/// One array of a request: name, dtype (numpy), element count, bytes.
pub(crate) type ArrayV1 = (&'static str, &'static str, usize, Vec<u8>);

fn request(header: Value, arrays: Vec<ArrayV1>) -> Result<Value, String> {
    request_to(&server_v1().ok_or("MTG_ENTITIES_SERVER is not set")?, header, arrays)
}

/// One request to the server at `path`, on this thread's connection to it.
pub(crate) fn request_to(path: &str, mut header: Value, arrays: Vec<ArrayV1>) -> Result<Value, String> {
    header["arrays"] = json!(arrays.iter().map(|(name, dtype, count, _)| json!([name, dtype, count])).collect::<Vec<_>>());
    let head = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    CONNECTIONS.with(|cell| {
        let mut connections = cell.borrow_mut();
        if !connections.contains_key(path) {
            let stream = UnixStream::connect(path).map_err(|e| format!("GPU server {path}: {e}"))?;
            connections.insert(path.to_string(), stream);
        }
        let stream = connections.get_mut(path).unwrap();
        let exchange = |stream: &mut UnixStream| -> std::io::Result<Vec<u8>> {
            stream.write_all(&(head.len() as u32).to_le_bytes())?;
            stream.write_all(&head)?;
            for (_, _, _, bytes) in &arrays {
                stream.write_all(bytes)?;
            }
            let mut len = [0u8; 4];
            stream.read_exact(&mut len)?;
            let mut body = vec![0u8; u32::from_le_bytes(len) as usize];
            stream.read_exact(&mut body)?;
            Ok(body)
        };
        let body = exchange(stream).map_err(|e| {
            connections.remove(path);
            format!("GPU server {path}: {e}")
        })?;
        let reply: Value = serde_json::from_slice(&body).map_err(|e| e.to_string())?;
        match reply.get("error") {
            Some(error) => Err(format!("GPU server {path}: {error}")),
            None => Ok(reply),
        }
    })
}

pub(crate) fn le<T: Copy>(values: &[T], to: impl Fn(T) -> Vec<u8>) -> Vec<u8> {
    values.iter().flat_map(|&x| to(x)).collect()
}

/// A graph's arrays, under `prefix`-less names.
fn graph_arrays(g: &EntityGraphV1) -> Vec<ArrayV1> {
    let edges: Vec<u32> = g.edges.iter().flat_map(|&(c, p, l)| [c, p, u32::from(l)]).collect();
    vec![
        ("node_type", "u1", g.node_type.len(), g.node_type.clone()),
        ("leaf_row", "<u4", g.leaf_row.len(), le(&g.leaf_row, |x| x.to_le_bytes().to_vec())),
        ("leaf_value", "<f4", g.leaf_value.len(), le(&g.leaf_value, |x| x.to_le_bytes().to_vec())),
        ("edges", "<u4", edges.len(), le(&edges, |x| x.to_le_bytes().to_vec())),
        ("candidates", "<u4", g.candidates.len(), le(&g.candidates, |x| x.to_le_bytes().to_vec())),
    ]
}

/// Makes the server hold the state of `container` (its bytes), whose hex
/// SHA-256 is `state`; sends the bytes only if it does not hold it already.
pub(crate) fn load_v1(state: &str, container: &[u8]) -> Result<(), String> {
    let held = request(json!({"op": "held", "state": state}), vec![])?;
    if held["held"] != true {
        request(json!({"op": "load", "state": state}), vec![("container", "u1", container.len(), container.to_vec())])?;
    }
    Ok(())
}

/// Graphs' arrays (each [`graph_arrays`]) packed as the server reads packed
/// requests: each array concatenated, with node, edge and candidate offsets.
fn packed_v1<P: AsRef<[ArrayV1]>>(parts: &[P]) -> Vec<ArrayV1> {
    let names = [("node_type", "u1"), ("leaf_row", "<u4"), ("leaf_value", "<f4"), ("edges", "<u4"), ("candidates", "<u4")];
    let mut packed: Vec<ArrayV1> = names
        .into_iter()
        .enumerate()
        .map(|(k, (name, dtype))| {
            let bytes: Vec<u8> = parts.iter().flat_map(|p| p.as_ref()[k].3.iter().copied()).collect();
            (name, dtype, parts.iter().map(|p| p.as_ref()[k].2).sum(), bytes)
        })
        .collect();
    let mut offsets = [vec![0u32], vec![0u32], vec![0u32]];
    for p in parts {
        let p = p.as_ref();
        // Nodes, edges (three u32 each), candidates.
        for (o, n) in offsets.iter_mut().zip([p[0].2, p[3].2 / 3, p[4].2]) {
            o.push(o.last().unwrap() + n as u32);
        }
    }
    for (name, values) in ["nodes_offsets", "edges_offsets", "candidates_offsets"].into_iter().zip(&offsets) {
        packed.push((name, "<u4", values.len(), le(values, |x| x.to_le_bytes().to_vec())));
    }
    packed
}

/// Packs the jobs' arrays (one decision each) as one request.
pub(crate) type PackV1 = fn(&[&[ArrayV1]]) -> Vec<ArrayV1>;

/// One decision waiting to be scored by `op` of the server at `server`,
/// and where its (logits, value) go.
struct ScoreJobV1 {
    server: String,
    op: &'static str,
    pack: PackV1,
    state: String,
    arrays: Vec<ArrayV1>,
    candidates: usize,
    reply: SyncSender<Result<(Vec<f32>, f32), String>>,
}

/// The queue the batcher threads take from (started on first use).
fn jobs_v1() -> &'static Sender<ScoreJobV1> {
    static JOBS: OnceLock<Sender<ScoreJobV1>> = OnceLock::new();
    JOBS.get_or_init(|| {
        let (jobs, queue) = mpsc::channel();
        let queue = Arc::new(Mutex::new(queue));
        let wait = std::env::var("MTG_ENTITIES_BATCH_WAIT_US").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
        let batchers = std::env::var("MTG_ENTITIES_BATCHERS").ok().and_then(|v| v.parse().ok()).unwrap_or(BATCHERS_V1);
        for _ in 0..batchers {
            let queue = Arc::clone(&queue);
            std::thread::spawn(move || batcher_v1(&queue, Duration::from_micros(wait)));
        }
        jobs
    })
}

/// Takes the waiting jobs (holding the queue, so batchers take turns) and
/// scores them, one request per server, op and state.
fn batcher_v1(queue: &Mutex<Receiver<ScoreJobV1>>, wait: Duration) {
    loop {
        let jobs = {
            let queue = queue.lock().unwrap_or_else(|e| e.into_inner());
            let Ok(first) = queue.recv() else { return };
            let mut jobs = vec![first];
            let deadline = Instant::now() + wait;
            while jobs.len() < MAX_BATCH_V1 {
                match queue.try_recv() {
                    Ok(job) => jobs.push(job),
                    Err(_) => match queue.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                        Ok(job) => jobs.push(job),
                        Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => break,
                    },
                }
            }
            jobs
        };
        let mut by_state: BTreeMap<(String, &'static str, String), Vec<ScoreJobV1>> = BTreeMap::new();
        for job in jobs {
            by_state.entry((job.server.clone(), job.op, job.state.clone())).or_default().push(job);
        }
        let send = |((server, op, state), jobs): ((String, &'static str, String), Vec<ScoreJobV1>)| {
            let scored = score_batch_v1(&server, op, &state, &jobs);
            for (job, result) in jobs.into_iter().zip(scored) {
                // A collection thread that gave up is not an error here.
                let _ = job.reply.send(result);
            }
        };
        // One group on this thread (its socket persists); several (server
        // replicas) at once.
        if by_state.len() == 1 {
            by_state.into_iter().for_each(send);
        } else {
            std::thread::scope(|scope| {
                for group in by_state {
                    scope.spawn(move || send(group));
                }
            });
        }
    }
}

/// One batched score request: each job's result, in order.
fn score_batch_v1(server: &str, op: &str, state: &str, jobs: &[ScoreJobV1]) -> Vec<Result<(Vec<f32>, f32), String>> {
    let parts: Vec<&[ArrayV1]> = jobs.iter().map(|job| job.arrays.as_slice()).collect();
    let split = || -> Result<Vec<(Vec<f32>, f32)>, String> {
        let reply = request_to(server, json!({"op": op, "state": state}), (jobs[0].pack)(&parts))?;
        let floats = |key: &str| -> Option<Vec<f32>> {
            reply[key].as_array()?.iter().map(|x| x.as_f64().map(|v| v as f32)).collect()
        };
        let (Some(logits), Some(values)) = (floats("logits"), floats("values")) else {
            return Err(format!("GPU server {server}: malformed {op} reply"));
        };
        if values.len() != jobs.len() || logits.len() != jobs.iter().map(|job| job.candidates).sum::<usize>() {
            return Err(format!("GPU server {server}: {op} reply has the wrong shape"));
        }
        let mut rest = logits.as_slice();
        Ok(jobs
            .iter()
            .zip(values)
            .map(|(job, value)| {
                let (mine, tail) = rest.split_at(job.candidates);
                rest = tail;
                (mine.to_vec(), value)
            })
            .collect())
    };
    match split() {
        Ok(scored) => scored.into_iter().map(Ok).collect(),
        Err(error) => jobs.iter().map(|_| Err(error.clone())).collect(),
    }
}

/// One score in progress, counted while it lives (see the module notes).
pub(crate) struct ActiveV1 {
    busy: bool,
}

static ACTIVE_V1: AtomicUsize = AtomicUsize::new(0);

impl ActiveV1 {
    pub(crate) fn enter() -> Self {
        static MIN: OnceLock<Option<usize>> = OnceLock::new();
        let min = *MIN.get_or_init(|| std::env::var("MTG_ENTITIES_REMOTE_MIN").ok().and_then(|v| v.parse().ok()));
        let active = ACTIVE_V1.fetch_add(1, Ordering::Relaxed) + 1;
        Self { busy: min.is_none_or(|min| active >= min) }
    }

    /// Whether enough scores are in progress for the server to pay off.
    pub(crate) fn busy(&self) -> bool {
        self.busy
    }
}

impl Drop for ActiveV1 {
    fn drop(&mut self) {
        ACTIVE_V1.fetch_sub(1, Ordering::Relaxed);
    }
}

/// One decision's (logits, value) from `op` of the server at `server`
/// under `state`, scored in a batch with the other collection threads'
/// decisions for the same server, op and state (`pack` packs a batch).
pub(crate) fn submit_v1(
    server: &str,
    op: &'static str,
    pack: PackV1,
    state: &str,
    arrays: Vec<ArrayV1>,
    candidates: usize,
) -> Result<(Vec<f32>, f32), String> {
    let (reply, answer) = mpsc::sync_channel(1);
    let job = ScoreJobV1 { server: server.into(), op, pack, state: state.into(), arrays, candidates, reply };
    jobs_v1().send(job).map_err(|_| "GPU batcher stopped".to_string())?;
    answer.recv().map_err(|_| "GPU batcher dropped a score".to_string())?
}

/// The held state's (logits, value) of one graph, scored in a batch with
/// the other collection threads' graphs.
pub(crate) fn score_v1(state: &str, g: &EntityGraphV1) -> Result<(Vec<f32>, f32), String> {
    let server = server_v1().ok_or("MTG_ENTITIES_SERVER is not set")?;
    submit_v1(&server, "score_batch", pack_graphs_v1, state, graph_arrays(g), g.candidates.len())
}

fn pack_graphs_v1(parts: &[&[ArrayV1]]) -> Vec<ArrayV1> {
    packed_v1(parts)
}

/// One training row: a substep's graph and its loss inputs.
pub(crate) struct TrainRowV1<'a> {
    pub(crate) graph: &'a EntityGraphV1,
    pub(crate) group: usize,
    pub(crate) first: bool,
    pub(crate) selected: usize,
    pub(crate) advantage: f32,
    pub(crate) value_target: f32,
}

/// One Adam step of the GAE loss over `rows` (of `groups` groups) from the
/// held `state`; the next container is written to `out`. Returns the
/// server's reply: {state, policy_term, value_term, loss}.
pub(crate) fn train_v1(
    state: &str,
    rows: &[TrainRowV1<'_>],
    groups: usize,
    learning_rate: f32,
    value_coefficient: f32,
    seed: u64,
    out: &std::path::Path,
) -> Result<Value, String> {
    let parts: Vec<Vec<ArrayV1>> = rows.iter().map(|row| graph_arrays(row.graph)).collect();
    let packed = packed_v1(&parts);
    let meta: Vec<Value> = rows
        .iter()
        .map(|r| json!({"group": r.group, "first": r.first, "selected": r.selected,
            "advantage": r.advantage, "value_target": r.value_target}))
        .collect();
    request(
        json!({"op": "train", "state": state, "container_out": out, "lr": learning_rate,
            "value_coefficient": value_coefficient, "seed": seed, "groups": groups, "rows": meta}),
        packed,
    )
}
