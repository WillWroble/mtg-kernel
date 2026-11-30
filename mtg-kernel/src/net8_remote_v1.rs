//! The net-8 client of the GPU server (`python/tools/entities_gpu_v1/server.py`,
//! ops `net8_*`; the PyTorch net-8 in `net8.py`): with `MTG_NET8_SERVER=PATH`,
//! collection scores net-8 decisions there, batched with the other
//! collection threads' decisions (`entities_remote_v1::submit_v1`), and the
//! net-8 update trains there (`train_v1`).
//!
//! The server holds a net-8 by the hex SHA-256 of its parameters (Rust
//! `named_parameters` order, f32 little-endian). A policy keeps that name in
//! its [`SlotV1`], cleared wherever its parameters change; the first score
//! of a net this process has not sent loads it.
//!
//! The PyTorch forward is not the CPU forward bit for bit, so a collection
//! scored here is trained here too: the CPU update's replay would refuse it.

use crate::entities_remote_v1::{le, request_to, submit_v1, ArrayV1};
use crate::native_policy_train_step_v1::{
    NativeGaugeSubstepBoundV1, NativePhysicalLossTermV1, NativePolicyForwardInputV1,
    NativePolicyPhysicalDecisionV1, NativePolicyTrainStepResultV1, NativePolicyValueTrainSnapshotV1,
    NativePolicyValueTrainStateV1, NativeScorerBiasGaugeRecordV1, NativeSelectedOutputV1,
};
use crate::native_policy_value_net_v1::{
    NativeEncodedDecisionViewV1, NativeNamedParameterV1, NativeNamedTensorRefV1, NativePolicyValueNetV1,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::sync::{Mutex, OnceLock};

/// The server's socket, if one is configured.
pub(crate) fn server_v1() -> Option<String> {
    std::env::var("MTG_NET8_SERVER").ok().filter(|path| !path.is_empty())
}

/// A policy's server name for its net: None until first use, Some(None)
/// for a net the server does not run (the V8 pairing net, other widths).
#[derive(Clone, Debug, Default)]
pub(crate) struct SlotV1(Option<Option<String>>);

impl SlotV1 {
    pub(crate) fn clear(&mut self) {
        self.0 = None;
    }
}

/// The net's parameters as the server reads them.
pub(crate) fn parameters_v1(net: &NativePolicyValueNetV1) -> Vec<f32> {
    let mut values = Vec::new();
    net.visit_parameters_v1(|_, _, tensor| values.extend_from_slice(tensor));
    values
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    le(values, |x| x.to_le_bytes().to_vec())
}

/// Makes the server hold `values` under their hash, once per process.
/// The names this process has sent (held while loading, so concurrent first
/// scores send a net once).
fn loaded_v1() -> &'static Mutex<BTreeSet<String>> {
    static LOADED: OnceLock<Mutex<BTreeSet<String>>> = OnceLock::new();
    LOADED.get_or_init(Default::default)
}

/// Makes the server hold `values` under their hash, sending them unless
/// this process already did; `resend` sends them again (the server keeps
/// only its most recently used nets, so one it held may be gone).
fn held_v1(server: &str, values: &[f32], resend: bool) -> Result<String, String> {
    let bytes = f32_bytes(values);
    let state: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    let mut loaded = loaded_v1().lock().unwrap_or_else(|e| e.into_inner());
    // Every scorer of a batch the server refused asks to resend; under the
    // lock, the first one to ask sends it and the rest find it held.
    let resend = resend && request_to(server, json!({"op": "held", "state": state}), vec![])?["held"] != true;
    if resend || !loaded.contains(&state) {
        request_to(server, json!({"op": "net8_load", "state": state}), vec![("values", "<f4", values.len(), bytes)])?;
        loaded.insert(state.clone());
    }
    Ok(state)
}

/// One decision's arrays, in `net8.FIELDS` order, with its counts.
pub(crate) fn decision_arrays_v1(view: &NativeEncodedDecisionViewV1<'_>) -> Vec<ArrayV1> {
    let f = |name, values: &[f32]| (name, "<f4", values.len(), f32_bytes(values));
    let i = |name, values: &[i64]| (name, "<i8", values.len(), le(values, |x| x.to_le_bytes().to_vec()));
    let n = |name, count: usize| (name, "<i8", 1, (count as i64).to_le_bytes().to_vec());
    vec![
        f("state", view.state),
        f("object_features", view.object_features),
        i("object_card_ids", view.object_card_ids),
        i("object_groups", view.object_groups),
        f("edge_features", view.edge_features),
        i("edge_source_indices", view.edge_source_indices),
        i("edge_target_indices", view.edge_target_indices),
        f("action_features", view.action_features),
        f("action_ref_features", view.action_ref_features),
        i("action_ref_action_indices", view.action_ref_action_indices),
        i("action_ref_node_indices", view.action_ref_node_indices),
        n("objects", view.object_card_ids.len()),
        n("edges", view.edge_source_indices.len()),
        n("actions", view.action_features.len() / ACTION_WIDTH_V1),
        n("refs", view.action_ref_node_indices.len()),
    ]
}

const ACTION_WIDTH_V1: usize = 195;

/// Decisions' arrays packed as `net8.packed` does: each array concatenated.
pub(crate) fn pack_v1(parts: &[&[ArrayV1]]) -> Vec<ArrayV1> {
    let Some(first) = parts.first() else { return Vec::new() };
    (0..first.len())
        .map(|k| {
            let (name, dtype, ..) = first[k];
            let bytes: Vec<u8> = parts.iter().flat_map(|p| p[k].3.iter().copied()).collect();
            (name, dtype, parts.iter().map(|p| p[k].2).sum(), bytes)
        })
        .collect()
}

/// Whether the server runs this net: plain net-8 (no V8 pairing, hidden 64,
/// card embedding 16, the FlatV4 action width).
fn eligible_v1(net: &NativePolicyValueNetV1) -> bool {
    let config = net.config_v1();
    !net.has_pairing_v1()
        && config.hidden_dim == 64
        && config.card_embedding_dim == 16
        && config.action_feature_dim == ACTION_WIDTH_V1
}

/// The server's (logits, value) for this decision, or None when no server
/// is configured or the server does not run this net or input.
pub(crate) fn collector_score_v1(
    slot: &mut SlotV1,
    net: &NativePolicyValueNetV1,
    view: &NativeEncodedDecisionViewV1<'_>,
) -> Option<Result<(Vec<f32>, f32), String>> {
    let server = server_v1()?;
    if !view.pairing_node_indices.is_empty() {
        return None;
    }
    if slot.0.is_none() {
        let state = match eligible_v1(net).then(|| held_v1(&server, &parameters_v1(net), false)) {
            Some(Err(error)) => return Some(Err(error)),
            Some(Ok(state)) => Some(state),
            None => None,
        };
        slot.0 = Some(state);
    }
    let state = slot.0.as_ref()?.as_ref()?;
    let actions = view.action_features.len() / ACTION_WIDTH_V1;
    let score = || submit_v1(&server, "net8_score_batch", pack_v1, state, decision_arrays_v1(view), actions);
    Some(match score() {
        // The server dropped this net (it keeps its most recently used):
        // send it again and score once more.
        Err(error) if error.contains(NOT_HELD_V1) => held_v1(&server, &parameters_v1(net), true).and_then(|_| score()),
        other => other,
    })
}

/// The server's refusal of a state it does not hold (`server.py` `Model.get`).
const NOT_HELD_V1: &str = "server does not hold state";

fn flat_v1(section: &[NativeNamedTensorRefV1<'_>]) -> Vec<f32> {
    section.iter().flat_map(|t| t.values.iter().copied()).collect()
}

/// One GAE update of `state` on the server (the CPU `train_step_gae`'s loss
/// and Adam step in PyTorch; see `server.py` `net8_train`): `advantages`
/// are the update's normalized advantages and `value_targets` its targets,
/// one per group. The next parameters, moments and step replace the state's
/// (the anchor stays the state's). The result's selected outputs and
/// per-group terms are the server's; it computes no gauge bound (zero) and
/// returns no gradients.
#[allow(clippy::too_many_arguments)]
pub(crate) fn train_v1(
    state: &mut NativePolicyValueTrainStateV1,
    groups: &[NativePolicyPhysicalDecisionV1<'_>],
    value_targets: &[f32],
    advantages: &[f32],
    value_coefficient: f32,
    learning_rate: f32,
    scratch: &std::path::Path,
) -> Result<NativePolicyTrainStepResultV1, String> {
    let server = server_v1().ok_or("MTG_NET8_SERVER is not set")?;
    let debug = |e: crate::native_policy_train_step_v1::NativePolicyTrainErrorV1| format!("{e:?}");
    let tensors = state.tensors_v1().map_err(debug)?;
    let layout: Vec<(&'static str, Vec<usize>, usize)> =
        tensors.parameters.iter().map(|t| (t.name, t.shape.clone(), t.values.len())).collect();
    let (values, first, second) =
        (flat_v1(&tensors.parameters), flat_v1(&tensors.first_moments), flat_v1(&tensors.second_moments));
    let (step, anchor_bits) = (tensors.adam_step, tensors.scorer_bias_anchor_bits);
    drop(tensors);
    let mut parts = Vec::new();
    let mut rows = Vec::new();
    let mut actions = Vec::new();
    for (gi, group) in groups.iter().enumerate() {
        for (si, sub) in group.substeps.iter().enumerate() {
            let view = match &sub.forward {
                NativePolicyForwardInputV1::Encoded(view) => view.as_ref(),
                NativePolicyForwardInputV1::Packed { encoded, .. } => encoded.as_ref(),
            };
            parts.push(decision_arrays_v1(view));
            actions.push(view.action_features.len() / ACTION_WIDTH_V1);
            rows.push(json!({"group": gi, "first": si == 0, "selected": sub.selected_action_index,
                "advantage": advantages[gi], "value_target": value_targets[gi]}));
        }
    }
    let refs: Vec<&[ArrayV1]> = parts.iter().map(|p| p.as_slice()).collect();
    let mut arrays = pack_v1(&refs);
    drop(parts);
    for (name, section) in [("values", &values), ("first_moments", &first), ("second_moments", &second)] {
        arrays.push((name, "<f4", section.len(), f32_bytes(section)));
    }
    let out = scratch.with_extension("net8-next.bin");
    let reply = request_to(
        &server,
        json!({"op": "net8_train", "lr": learning_rate, "value_coefficient": value_coefficient, "step": step,
            "groups": groups.len(), "rows": rows, "anchor": f32::from_bits(anchor_bits), "out": out}),
        arrays,
    )?;
    let raw = std::fs::read(&out).map_err(|e| e.to_string())?;
    std::fs::remove_file(&out).map_err(|e| e.to_string())?;
    let n = values.len();
    if raw.len() != 3 * 4 * n {
        return Err("net-8 server: the next state has the wrong length".into());
    }
    let floats: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let named = |section: &[f32]| {
        let mut offset = 0;
        layout
            .iter()
            .map(|(name, shape, len)| {
                let tensor = NativeNamedParameterV1 { name, shape: shape.clone(), values: section[offset..offset + len].to_vec() };
                offset += len;
                tensor
            })
            .collect::<Vec<_>>()
    };
    let snapshot = NativePolicyValueTrainSnapshotV1 {
        adam_step: step + 1,
        scorer_bias_anchor_bits: anchor_bits,
        parameters: named(&floats[..n]),
        first_moments: named(&floats[n..2 * n]),
        second_moments: named(&floats[2 * n..]),
    };
    state.replace_snapshot_v1(&snapshot).map_err(debug)?;
    result_v1(&reply, groups, &actions, step + 1, anchor_bits)
}

/// The train step result of the server's reply.
fn result_v1(
    reply: &Value,
    groups: &[NativePolicyPhysicalDecisionV1<'_>],
    actions: &[usize],
    adam_step: u64,
    anchor_bits: u32,
) -> Result<NativePolicyTrainStepResultV1, String> {
    let number = |key: &str| reply[key].as_f64().map(|v| v as f32).ok_or(format!("net-8 server: no {key}"));
    let selected = reply["selected"].as_array().ok_or("net-8 server: no selected outputs")?;
    if selected.len() != actions.len() {
        return Err("net-8 server: selected outputs have the wrong length".into());
    }
    let triple = |k: usize| -> Result<[f32; 3], String> {
        let row = selected[k].as_array().filter(|r| r.len() == 3).ok_or("net-8 server: malformed selected output")?;
        let mut out = [0.0f32; 3];
        for (o, x) in out.iter_mut().zip(row) {
            *o = x.as_f64().ok_or("net-8 server: malformed selected output")? as f32;
        }
        Ok(out)
    };
    let mut selected_outputs = Vec::with_capacity(actions.len());
    let mut physical_terms = Vec::with_capacity(groups.len());
    let mut row = 0;
    for (gi, group) in groups.iter().enumerate() {
        let mut joint = 0.0f32;
        let mut first_value = 0.0f32;
        for (si, sub) in group.substeps.iter().enumerate() {
            let [logit, log_probability, value] = triple(row)?;
            joint += log_probability;
            if si == 0 {
                first_value = value;
            }
            selected_outputs.push(NativeSelectedOutputV1 {
                group_index: gi,
                substep_index: si,
                selected_action_index: sub.selected_action_index,
                selected_logit: logit,
                value,
                selected_log_probability: log_probability,
            });
            row += 1;
        }
        physical_terms.push(NativePhysicalLossTermV1 {
            joint_log_probability: joint,
            value: first_value,
            terminal_return: group.terminal_return,
            substep_count: group.substeps.len() as u32,
        });
    }
    Ok(NativePolicyTrainStepResultV1 {
        policy_sum: number("policy_sum")?,
        value_sum: number("value_sum")?,
        loss: number("loss")?,
        adam_step,
        selected_outputs,
        physical_terms,
        gradients: Vec::new(),
        scorer_bias_gauge: NativeScorerBiasGaugeRecordV1 {
            parameter_name: "scorer.2.bias",
            substep_count: actions.len(),
            total_action_count: actions.iter().sum(),
            max_action_count: actions.iter().copied().max().unwrap_or(0),
            sum_abs_policy_coefficients: 0.0,
            substep_bounds: Vec::<NativeGaugeSubstepBoundV1>::new(),
            per_substep_bound_sum: 0.0,
            cross_substep_bound: 0.0,
            raw_gradient_residual: 0.0,
            derived_absolute_bound: 0.0,
            high_precision_residual: 0.0,
            canonical_gradient: 0.0,
            parameter_before_bits: anchor_bits,
            parameter_after_bits: anchor_bits,
        },
    })
}

