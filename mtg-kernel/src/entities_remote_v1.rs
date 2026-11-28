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
//! thread keeps one connection, so concurrent collection threads' requests
//! batch together on the server.

use crate::entities_net_v1::EntityGraphV1;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;

/// The server's socket, if one is configured.
pub(crate) fn server_v1() -> Option<String> {
    std::env::var("MTG_ENTITIES_SERVER").ok().filter(|path| !path.is_empty())
}

/// Whether scoring also goes to the server.
pub(crate) fn remote_scoring_v1() -> bool {
    server_v1().is_some() && std::env::var("MTG_ENTITIES_REMOTE_SCORE").is_ok_and(|v| v == "1")
}

thread_local! {
    static CONNECTION: RefCell<Option<UnixStream>> = const { RefCell::new(None) };
}

/// One array of a request: name, dtype (numpy), element count, bytes.
type ArrayV1 = (&'static str, &'static str, usize, Vec<u8>);

fn request(mut header: Value, arrays: Vec<ArrayV1>) -> Result<Value, String> {
    let path = server_v1().ok_or("MTG_ENTITIES_SERVER is not set")?;
    header["arrays"] = json!(arrays.iter().map(|(name, dtype, count, _)| json!([name, dtype, count])).collect::<Vec<_>>());
    let head = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    CONNECTION.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(UnixStream::connect(&path).map_err(|e| format!("entities server {path}: {e}"))?);
        }
        let stream = slot.as_mut().unwrap();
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
            *slot = None;
            format!("entities server {path}: {e}")
        })?;
        let reply: Value = serde_json::from_slice(&body).map_err(|e| e.to_string())?;
        match reply.get("error") {
            Some(error) => Err(format!("entities server: {error}")),
            None => Ok(reply),
        }
    })
}

fn le<T: Copy>(values: &[T], to: impl Fn(T) -> Vec<u8>) -> Vec<u8> {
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

/// The held state's (logits, value) of one graph.
pub(crate) fn score_v1(state: &str, g: &EntityGraphV1) -> Result<(Vec<f32>, f32), String> {
    let reply = request(json!({"op": "score", "state": state}), graph_arrays(g))?;
    let logits = reply["logits"].as_array().ok_or("entities server: no logits")?;
    let logits = logits.iter().map(|x| x.as_f64().map(|v| v as f32)).collect::<Option<Vec<f32>>>();
    let value = reply["value"].as_f64().map(|v| v as f32);
    match (logits, value) {
        (Some(logits), Some(value)) => Ok((logits, value)),
        _ => Err("entities server: malformed score reply".into()),
    }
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
    let mut packed: Vec<ArrayV1> = Vec::new();
    let mut offsets = [vec![0u32], vec![0u32], vec![0u32]];
    let mut parts: Vec<Vec<ArrayV1>> = Vec::new();
    for row in rows {
        let g = row.graph;
        offsets[0].push(offsets[0].last().unwrap() + g.node_type.len() as u32);
        offsets[1].push(offsets[1].last().unwrap() + g.edges.len() as u32);
        offsets[2].push(offsets[2].last().unwrap() + g.candidates.len() as u32);
        parts.push(graph_arrays(g));
    }
    for (k, (name, dtype)) in [("node_type", "u1"), ("leaf_row", "<u4"), ("leaf_value", "<f4"), ("edges", "<u4"), ("candidates", "<u4")]
        .into_iter()
        .enumerate()
    {
        let bytes: Vec<u8> = parts.iter().flat_map(|p| p[k].3.iter().copied()).collect();
        let count = parts.iter().map(|p| p[k].2).sum();
        packed.push((name, dtype, count, bytes));
    }
    for (name, values) in ["nodes_offsets", "edges_offsets", "candidates_offsets"].into_iter().zip(&offsets) {
        packed.push((name, "<u4", values.len(), le(values, |x| x.to_le_bytes().to_vec())));
    }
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
