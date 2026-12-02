//! MageZero's entity net on XMage graphs (`docs/entities-faithful-port-spec.md`):
//! an `ExpandedModelSourceV1` with `x_learner` collects, updates and resumes
//! with MageZero's own `NetGraph`, run on the GPU server
//! (`python/tools/entity_net_gpu_v1/gpu_server.py`) at `MTG_XGRAPH_SERVER`.
//! GPU only: without the server every load refuses.
//!
//! **Source.** As the entities learner's (`e_learner_v1`): the play import is
//! the plain FlatV4 net-8 shell, whose samplers and RNG streams the learner
//! draws with; `x_learner.initial` pins the lineage's starting container (the
//! server's `init`, magic [`X_STATE_MAGIC_V1`], named by its hex SHA-256),
//! and with a checkpoint, `checkpoint` pins a record of the entities
//! learner's shape with this module's schema and architecture.
//!
//! **Collection.** At each of its decisions the policy encodes the session
//! as XMage's graph (`FastActorSessionV1::xmage_graph_v1`), scores it on the
//! server in a batch with the other collection threads' decisions
//! (`entities_remote_v1::submit_v1`; with `MTG_XGRAPH_SCORE_SERVERS`, a
//! comma-separated list of replicas of the server, each collection thread
//! scores on one of them, [`score_server_v1`]), and draws from the logits, in the
//! session's candidate order, with the policy's own sampler. The row keeps
//! the graph ([`XGraphRowV1`]) in place of a tensor and the server's value
//! as its GAE baseline.
//!
//! **Update.** As the entities update: the groups and baselines from the
//! saved rows (no replay), the GAE targets, then one `train` on the server,
//! which writes the next container; its hash is checked against the reply.

use super::e_learner_v1::{
    gae_settings_v1, load_shell_v1, read_learner_batch_v1, refuse_unsupported_v1, saved_gae_groups_v1,
    ELearnerCheckpointV1, ELearnerSourceV1,
};
use super::record_envelope_v1::open_v1;
use super::w_learner_v1::WUpdateInputsV1;
use super::{
    ensure, err, inference_schema_v1, publish_json, publish_json_bytes_v1, read_pinned_bytes, sha,
    CheckpointInputExpectationV1, CollectionSamplerV1, ExpandedInferenceIdentityV1, ExpandedLossSelectionV1,
    ExpandedModelSourceV1, ExpandedSeatBehaviorV1, PinnedFileV1, GAE_ADVANTAGE_VALUE_LOSS_IDENTITY_V1,
    MAX_FILE_BYTES,
};
use crate::card_def::KERNEL_CARDDB_HASH;
use crate::sideboard_play_policy_v1::FrozenPlayPolicyV1;
use crate::training_math_v1::TrainingMathV1;
use crate::xmage_graph_v1::{prepare_v1, CandidateV1, DecisionTypeV1, PreparedGraphV1, XmageGraphV1};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::sync::Arc;

pub const X_ARCHITECTURE_V1: &str = "magezero-entity-net-xmage-graph-v1";
pub const X_LEARNER_SOURCE_SCHEMA_V1: &str = "xgraph-learner/v1";
pub const X_LEARNER_CHECKPOINT_SCHEMA_V1: &str = "xgraph-learner-checkpoint/v1";
pub const X_LEARNER_STATE_FILE_V1: &str = "xgraph-train-state.bin";
/// The server's container magic (`gpu_server.MAGIC`).
pub const X_STATE_MAGIC_V1: &[u8; 8] = b"MTGMZ1\0\0";
/// The update receipt's backend.
pub(super) const X_BACKEND_V1: &str = "pytorch-gpu-server-xgraph";
pub(super) const X_LEARNER_NET8_REFUSAL_V1: &str =
    "an x-graph learner source loads only through the x-graph learner paths; this command is net-8's";
const X_SERVER_REFUSAL_V1: &str = "the x-graph learner runs only on its GPU server: set MTG_XGRAPH_SERVER";

/// The `x_learner` member of a source: the entities learner's shape.
pub type XLearnerSourceV1 = ELearnerSourceV1;
/// The record `checkpoint` pins: the entities learner's shape.
pub type XLearnerCheckpointV1 = ELearnerCheckpointV1;

/// The server's socket, if one is configured (Unix only).
pub(crate) fn server_v1() -> Option<String> {
    std::env::var("MTG_XGRAPH_SERVER").ok().filter(|path| cfg!(unix) && !path.is_empty())
}

/// The server a collection thread scores on: one of `MTG_XGRAPH_SCORE_SERVERS`
/// (replicas of `server`, each loading the state it lacks), fixed per
/// thread, else `server` itself. Replicas let the GPU take several batches at
/// once: one server's forward is mostly per-call overhead.
fn score_server_v1(server: &str) -> String {
    use std::hash::{Hash, Hasher};
    let replicas = std::env::var("MTG_XGRAPH_SCORE_SERVERS").unwrap_or_default();
    let replicas: Vec<&str> = replicas.split(',').filter(|r| !r.is_empty()).collect();
    if replicas.is_empty() {
        return server.to_string();
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::thread::current().id().hash(&mut hasher);
    replicas[hasher.finish() as usize % replicas.len()].to_string()
}

/// One candidate of a decision, in the session's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum XCandidateV1 {
    /// A graph node (local index).
    Node(u32),
    UseFalse,
    UseTrue,
}

/// One decision as `LabeledStateWriter` writes it (`xmage_graph_v1`): the
/// trajectory row of an x-graph learner decision.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct XGraphRowV1 {
    /// `ActionEncoder.ActionType` ordinal.
    pub decision_type: i32,
    pub ids: Vec<i32>,
    pub values: Vec<i32>,
    pub edge_child: Vec<i32>,
    pub edge_parent: Vec<i32>,
    pub edge_label: Vec<i32>,
    pub candidates: Vec<XCandidateV1>,
}

impl XGraphRowV1 {
    pub fn of_v1(graph: &XmageGraphV1) -> Self {
        Self {
            decision_type: graph.decision_type as i32,
            ids: graph.ids.clone(),
            values: graph.values.clone(),
            edge_child: graph.edge_child.clone(),
            edge_parent: graph.edge_parent.clone(),
            edge_label: graph.edge_label.clone(),
            candidates: graph
                .candidates
                .iter()
                .map(|c| match *c {
                    CandidateV1::Node(i) => XCandidateV1::Node(i),
                    CandidateV1::UseFalse => XCandidateV1::UseFalse,
                    CandidateV1::UseTrue => XCandidateV1::UseTrue,
                })
                .collect(),
        }
    }

    fn is_use_v1(&self) -> bool {
        self.decision_type == DecisionTypeV1::ChooseUse as i32
    }

    /// The candidate nodes the server scores (none for CHOOSE_USE, which
    /// gets the use head's two logits, false then true).
    pub fn server_candidates_v1(&self) -> Result<Vec<i32>, String> {
        let nodes = self.ids.len() as u32;
        if self.is_use_v1() {
            ensure(
                self.candidates.iter().all(|c| !matches!(c, XCandidateV1::Node(_))),
                "an x-graph CHOOSE_USE decision has a node candidate",
            )?;
            return Ok(Vec::new());
        }
        self.candidates
            .iter()
            .map(|c| match *c {
                XCandidateV1::Node(i) if i < nodes => Ok(i as i32),
                _ => Err("an x-graph decision's candidate is not one of its nodes".to_string()),
            })
            .collect()
    }

    /// The decision as the server's `NetGraph` takes it: MageZero's
    /// preprocessing (`xmage_graph_v1::prepare_v1`), done here instead of on
    /// the server.
    pub fn prepared_v1(&self) -> Result<PreparedGraphV1, String> {
        let candidates = self.server_candidates_v1()?;
        prepare_v1(&self.ids, &self.values, &self.edge_child, &self.edge_parent, &self.edge_label, &candidates)
    }

    /// How many logits the server returns for this decision.
    fn server_width_v1(&self) -> usize {
        if self.is_use_v1() {
            2
        } else {
            self.candidates.len()
        }
    }

    /// The server's logits in the session's candidate order.
    fn session_logits_v1(&self, server: Vec<f32>) -> Vec<f32> {
        if !self.is_use_v1() {
            return server;
        }
        self.candidates.iter().map(|c| server[usize::from(*c == XCandidateV1::UseTrue)]).collect()
    }

    /// The server's index of the session's candidate `selected`.
    fn server_selected_v1(&self, selected: usize) -> Result<usize, String> {
        let candidate = self.candidates.get(selected).ok_or("x-graph selection outside the candidates")?;
        Ok(if self.is_use_v1() { usize::from(*candidate == XCandidateV1::UseTrue) } else { selected })
    }
}

/// An installed x-graph net: the server, the state it holds and the
/// container that state is (resent if the server dropped it).
#[derive(Debug)]
pub(crate) struct XModelV1 {
    server: String,
    state: String,
    container: Vec<u8>,
}

impl XModelV1 {
    pub(crate) fn state_v1(&self) -> &str {
        &self.state
    }

    /// The decision's (logits in the session's order, value).
    pub(crate) fn score_v1(&self, graph: &XGraphRowV1) -> Result<(Vec<f32>, f32), String> {
        let server = score_server_v1(&self.server);
        let score = || remote::score(&server, &self.state, graph);
        let (logits, value) = match score() {
            // The server keeps its most recently used states only.
            Err(error) if error.contains("server does not hold state") => {
                remote::load(&server, &self.state, &self.container).and_then(|_| score())?
            }
            other => other?,
        };
        ensure(
            logits.iter().all(|x| x.is_finite()) && value.is_finite(),
            "invalid x-graph net output",
        )?;
        Ok((graph.session_logits_v1(logits), value))
    }
}

/// The server's client (Unix sockets, `entities_remote_v1`'s framing and
/// score batching).
#[cfg(unix)]
mod remote {
    use super::XGraphRowV1;
    use crate::entities_remote_v1::{le, request_to, submit_v1, ArrayV1};
    use serde_json::{json, Value};

    fn i32_array(name: &'static str, values: &[i32]) -> ArrayV1 {
        (name, "<i4", values.len(), le(values, |x| x.to_le_bytes().to_vec()))
    }

    /// One decision's arrays, preprocessed (the server skips its
    /// `prepare` when `node_type` is sent); packing concatenates each.
    pub(super) fn arrays(graph: &XGraphRowV1) -> Result<Vec<ArrayV1>, String> {
        let g = graph.prepared_v1()?;
        Ok(vec![
            i32_array("ids", &g.ids),
            i32_array("values", &g.values),
            i32_array("edge_child", &g.edge_child),
            i32_array("edge_parent", &g.edge_parent),
            i32_array("edge_label", &g.edge_label),
            i32_array("candidates", &g.candidates),
            i32_array("decision_types", &[graph.decision_type]),
            ("node_type", "|i1", g.node_type.len(), le(&g.node_type, |x| x.to_le_bytes().to_vec())),
        ])
    }

    /// Decisions packed as `gpu_server.packed_states` reads them: each array
    /// concatenated, with node, edge and candidate offsets.
    pub(super) fn pack(parts: &[&[ArrayV1]]) -> Vec<ArrayV1> {
        let mut packed = crate::net8_remote_v1::pack_v1(parts);
        for (name, k) in [("node_offsets", 0), ("edge_offsets", 2), ("candidate_offsets", 5)] {
            let offsets: Vec<i64> = std::iter::once(0)
                .chain(parts.iter().scan(0i64, |at, p| {
                    *at += p[k].2 as i64;
                    Some(*at)
                }))
                .collect();
            packed.push((name, "<i8", offsets.len(), le(&offsets, |x| x.to_le_bytes().to_vec())));
        }
        packed
    }

    /// Makes the server hold `state`, sending `container` unless it does.
    pub(super) fn load(server: &str, state: &str, container: &[u8]) -> Result<(), String> {
        if request_to(server, json!({"op": "held", "state": state}), vec![])?["held"] != true {
            let arrays = vec![("container", "u1", container.len(), container.to_vec())];
            request_to(server, json!({"op": "load", "state": state}), arrays)?;
        }
        Ok(())
    }

    /// The server's (logits, value) of one decision, batched with the other
    /// collection threads' decisions.
    pub(super) fn score(server: &str, state: &str, graph: &XGraphRowV1) -> Result<(Vec<f32>, f32), String> {
        submit_v1(server, "score_batch", pack, state, arrays(graph)?, graph.server_width_v1())
    }

    /// One request carrying `graphs` packed.
    pub(super) fn request(server: &str, header: Value, graphs: &[&XGraphRowV1]) -> Result<Value, String> {
        let parts = graphs.iter().map(|g| arrays(g)).collect::<Result<Vec<_>, String>>()?;
        let refs: Vec<&[ArrayV1]> = parts.iter().map(Vec::as_slice).collect();
        let packed = if graphs.is_empty() { Vec::new() } else { pack(&refs) };
        request_to(server, header, packed)
    }
}

#[cfg(not(unix))]
mod remote {
    use super::XGraphRowV1;
    use serde_json::Value;

    const UNIX_ONLY: &str = "the x-graph GPU server needs a Unix socket";

    pub(super) fn load(_: &str, _: &str, _: &[u8]) -> Result<(), String> {
        Err(UNIX_ONLY.into())
    }

    pub(super) fn score(_: &str, _: &str, _: &XGraphRowV1) -> Result<(Vec<f32>, f32), String> {
        Err(UNIX_ONLY.into())
    }

    pub(super) fn request(_: &str, _: Value, _: &[&XGraphRowV1]) -> Result<Value, String> {
        Err(UNIX_ONLY.into())
    }
}

pub(super) struct LoadedXV1 {
    pub(super) policy: FrozenPlayPolicyV1,
    pub(super) model: Arc<XModelV1>,
    pub(super) adam_step: u64,
    pub(super) checkpoint: Option<XLearnerCheckpointV1>,
}

fn x_member_v1(source: &ExpandedModelSourceV1) -> Result<&XLearnerSourceV1, String> {
    let member = source.x_learner.as_deref().ok_or("the source has no x-graph learner")?;
    ensure(member.schema == X_LEARNER_SOURCE_SCHEMA_V1, "unknown x-graph learner source schema")?;
    ensure(
        source.s_learner.is_none() && source.w_learner.is_none() && source.e_learner.is_none(),
        "a source has at most one of the S, wide, entities and x-graph learners",
    )?;
    Ok(member)
}

/// Loads `source`'s shell, container and checkpoint record and makes the
/// server hold the container. With `inputs`, the record must bind exactly
/// those trajectories and scalars.
pub(super) fn load_x_v1(
    source: &ExpandedModelSourceV1,
    inputs: Option<&CheckpointInputExpectationV1<'_>>,
) -> Result<LoadedXV1, String> {
    let member = x_member_v1(source)?;
    let server = server_v1().ok_or(X_SERVER_REFUSAL_V1)?;
    let mut policy = load_shell_v1(source)?;
    let (pin, adam_step, checkpoint) = match &source.checkpoint {
        None => {
            ensure(inputs.is_none(), "update requires checkpoint")?;
            (member.initial.clone(), 0, None)
        }
        Some(pin) => {
            read_pinned_bytes(&member.initial)?;
            let record: XLearnerCheckpointV1 = serde_json::from_slice(&read_pinned_bytes(pin)?).map_err(err)?;
            let identity = policy.feature_identity_v1();
            ensure(
                record.schema == X_LEARNER_CHECKPOINT_SCHEMA_V1
                    && record.architecture == X_ARCHITECTURE_V1
                    && record.initial_sha256 == member.initial.sha256
                    && record.source_import == *policy.identity_v1()
                    && record.feature_contract_digest == identity.feature_contract_digest
                    && record.feature_encoding_digest == identity.feature_encoding_digest
                    && record.card_db_hash == format!("{KERNEL_CARDDB_HASH:016x}")
                    && record.loss_identity == GAE_ADVANTAGE_VALUE_LOSS_IDENTITY_V1,
                "x-graph checkpoint record does not belong to this source",
            )?;
            if let Some(inputs) = inputs {
                inputs.validate_v1(&record.trajectories, record.learning_rate_bits, record.value_coefficient_bits)?;
            }
            (record.state.clone(), record.adam_step, Some(record))
        }
    };
    let container = open_v1(&read_pinned_bytes(&pin)?, MAX_FILE_BYTES)?.into_owned();
    ensure(container.starts_with(X_STATE_MAGIC_V1), "not an x-graph (MageZero) container")?;
    let state = sha(&container);
    ensure(
        checkpoint.as_ref().is_none_or(|record| record.state_sha256 == state),
        "x-graph checkpoint record and container differ",
    )?;
    remote::load(&server, &state, &container)?;
    let model = Arc::new(XModelV1 { server, state, container });
    policy.install_xgraph_model_v1(Arc::clone(&model))?;
    Ok(LoadedXV1 { policy, model, adam_step, checkpoint })
}

pub(super) fn x_identity_v1(source: &ExpandedModelSourceV1, loaded: &LoadedXV1) -> ExpandedInferenceIdentityV1 {
    let policy = &loaded.policy;
    let feature_identity = policy.feature_identity_v1();
    ExpandedInferenceIdentityV1 {
        schema: inference_schema_v1(policy.identity_v1()).into(),
        source_import: policy.identity_v1().clone(),
        checkpoint_sha256: source.checkpoint.as_ref().map(|pin| pin.sha256.clone()),
        model: policy.actual_model_identity_v1(),
        state_sha256: loaded.model.state.clone(),
        adam_step: loaded.adam_step,
        feature_schema_version: feature_identity.feature_schema_version.into(),
        feature_registry_version: feature_identity.feature_registry_version.into(),
        features_source_sha256: feature_identity.features_source_sha256.into(),
        feature_descriptor_sha256: feature_identity.feature_descriptor_sha256.into(),
    }
}

pub(super) fn load_inference_v1(
    source: &ExpandedModelSourceV1,
) -> Result<(FrozenPlayPolicyV1, ExpandedInferenceIdentityV1), String> {
    let loaded = load_x_v1(source, None)?;
    let identity = x_identity_v1(source, &loaded);
    Ok((loaded.policy, identity))
}

pub(super) fn load_update_inference_v1(
    source: &ExpandedModelSourceV1,
    inputs: &CheckpointInputExpectationV1<'_>,
) -> Result<ExpandedInferenceIdentityV1, String> {
    let loaded = load_x_v1(source, Some(inputs))?;
    Ok(x_identity_v1(source, &loaded))
}

/// The run driver's recovery check: the record carries the run's gamma,
/// lambda and zero entropy. A source without the learner passes.
pub(crate) fn validate_update_loss_v1(
    source: &ExpandedModelSourceV1,
    loss_selection: &ExpandedLossSelectionV1,
) -> Result<(), String> {
    if source.x_learner.is_none() {
        return Ok(());
    }
    let pin = source.checkpoint.as_ref().ok_or("an x-graph update requires its checkpoint")?;
    let record: XLearnerCheckpointV1 = serde_json::from_slice(&read_pinned_bytes(pin)?).map_err(err)?;
    let (gamma, lambda) = gae_settings_v1(loss_selection)?;
    ensure(
        record.gamma_bits == gamma.to_bits() && record.gae_lambda_bits == lambda.to_bits(),
        "x-graph checkpoint GAE settings differ from the run's",
    )
}

pub(super) fn collection_learner_v1(
    source: &ExpandedModelSourceV1,
    training_math: TrainingMathV1,
    collection_sampler: CollectionSamplerV1,
) -> Result<(FrozenPlayPolicyV1, ExpandedSeatBehaviorV1, String), String> {
    ensure(
        collection_sampler.is_legacy() && training_math.is_platform_libm(),
        "an x-graph learner collects with the legacy sampler under the platform libm",
    )?;
    let loaded = load_x_v1(source, None)?;
    let identity = x_identity_v1(source, &loaded);
    let state_hash = identity.state_sha256.clone();
    Ok((loaded.policy, ExpandedSeatBehaviorV1 { source: source.clone(), identity }, state_hash))
}

/// The x-graph update (see the module documentation). The caller has
/// checked the optimizer scalars and that the output does not exist.
pub(super) fn execute_x_update_v1(inputs: WUpdateInputsV1) -> Result<Value, String> {
    let (gamma, lambda) = refuse_unsupported_v1(&inputs)?;
    let WUpdateInputsV1 {
        source,
        trajectories,
        learning_rate,
        value_coefficient,
        output_directory,
        preparation_workers,
        max_batch_bytes,
        training_math,
        record_envelope,
        started,
        ..
    } = inputs;
    let loaded = load_x_v1(&source, None)?;
    if let Some(record) = &loaded.checkpoint {
        ensure(
            record.gamma_bits == gamma.to_bits() && record.gae_lambda_bits == lambda.to_bits(),
            "x-graph continuation must keep the lineage's gamma and lambda",
        )?;
    }
    let LoadedXV1 { policy, model, adam_step, .. } = loaded;
    let before = model.state.clone();
    let episodes = read_learner_batch_v1(&trajectories, max_batch_bytes, &before, &policy, training_math)?;
    let input_read_seconds = started.elapsed().as_secs_f64();

    let replay_started = std::time::Instant::now();
    let (groups, gae) = saved_gae_groups_v1(&episodes, preparation_workers, gamma, lambda)?;
    let mut graphs = Vec::new();
    let mut rows = Vec::new();
    for (gi, (_, _, substeps)) in groups.iter().enumerate() {
        for (si, (row, _)) in substeps.iter().enumerate() {
            let graph = row.xgraph.as_ref().ok_or("an x-graph learner row has no graph")?;
            let selected = graph.server_selected_v1(row.selected as usize)?;
            let first = if si == 0 { 1.0 } else { 0.0 };
            rows.push(json!({"selected": selected, "advantage": gae.advantages[gi],
                "value_target": gae.value_targets[gi], "first": first}));
            graphs.push(graph);
        }
    }
    let count = groups.len();
    let substeps = graphs.len();
    let behavior_replay_seconds = replay_started.elapsed().as_secs_f64();
    eprintln!("native x-graph update: {} episodes, {count} learner physical decisions", episodes.len());

    // One Adam step on the server, which writes the next container here.
    let learner_started = std::time::Instant::now();
    let next = output_directory.with_extension("xgraph-next.bin");
    let reply = remote::request(
        &model.server,
        json!({"op": "train", "state": before, "out": next, "lr": learning_rate,
            "value_coefficient": value_coefficient, "batch": count, "rows": rows}),
        &graphs,
    )?;
    drop((graphs, rows, groups));
    let raw = fs::read(&next).map_err(err)?;
    fs::remove_file(&next).map_err(err)?;
    let after = sha(&raw);
    ensure(
        reply["state"] == after.as_str() && raw.starts_with(X_STATE_MAGIC_V1),
        "the x-graph server's next state is not its reply's",
    )?;
    let term = |name: &str| reply[name].as_f64().map(|v| v as f32).ok_or(format!("x-graph server: no {name}"));
    let (policy_term, value_term) = (term("policy_term")?, term("value_term")?);
    let learner_update_seconds = learner_started.elapsed().as_secs_f64();

    // Publish the container and record, then read both back.
    let checkpoint_started = std::time::Instant::now();
    fs::create_dir(&output_directory).map_err(err)?;
    let container =
        publish_json_bytes_v1(&output_directory, X_LEARNER_STATE_FILE_V1, &record_envelope.seal_v1(&raw)?)?;
    let feature_identity = policy.feature_identity_v1();
    let record = XLearnerCheckpointV1 {
        schema: X_LEARNER_CHECKPOINT_SCHEMA_V1.into(),
        architecture: X_ARCHITECTURE_V1.into(),
        initial_sha256: x_member_v1(&source)?.initial.sha256.clone(),
        source_import: policy.identity_v1().clone(),
        feature_contract_digest: feature_identity.feature_contract_digest.into(),
        feature_encoding_digest: feature_identity.feature_encoding_digest.into(),
        card_db_hash: format!("{KERNEL_CARDDB_HASH:016x}"),
        state: container.clone(),
        state_sha256: after.clone(),
        adam_step: adam_step + 1,
        trajectories: trajectories.clone(),
        loss_identity: GAE_ADVANTAGE_VALUE_LOSS_IDENTITY_V1.into(),
        gamma_bits: gamma.to_bits(),
        gae_lambda_bits: lambda.to_bits(),
        entropy_coefficient_bits: 0.0f32.to_bits(),
        learning_rate_bits: learning_rate.to_bits(),
        value_coefficient_bits: value_coefficient.to_bits(),
    };
    let checkpoint_pin = publish_json(&output_directory, "checkpoint.json", &record)?;
    let read_record: XLearnerCheckpointV1 =
        serde_json::from_slice(&read_pinned_bytes(&checkpoint_pin)?).map_err(err)?;
    ensure(read_record == record, "published x-graph checkpoint record round trip differs")?;
    ensure(
        open_v1(&read_pinned_bytes(&container)?, MAX_FILE_BYTES)?.as_ref() == raw.as_slice(),
        "published x-graph container is not the server's",
    )?;
    let loss = policy_term + value_coefficient * value_term;
    let mut result = json!({"schema":"mtg-kernel-expanded-deck-update/v1", "complete":true,
        "source":source, "trajectories":trajectories, "checkpoint":checkpoint_pin,
        "before_state_sha256":before, "after_state_sha256":after,
        "adam_step":adam_step + 1, "physical_decisions":count,
        "policy_substeps":substeps, "loss":loss,
        "policy_sum":policy_term * count as f32, "value_sum":value_term * count as f32,
        "checkpoint_readback":true, "numerical_backend":X_BACKEND_V1,
        "loss_identity":GAE_ADVANTAGE_VALUE_LOSS_IDENTITY_V1,
        "claim":"engineering update only; no playing-strength or production-throughput claim",
        "x_learner":{"architecture":X_ARCHITECTURE_V1, "state":container,
            "leaf_rows":reply["leaf_rows"], "edge_rows":reply["edge_rows"]}});
    training_math.record_v1(&mut result);
    result["advantage_statistics"] = json!(gae.statistics);
    result["input_read_seconds"] = json!(input_read_seconds);
    result["behavior_replay_seconds"] = json!(behavior_replay_seconds);
    result["learner_update_seconds"] = json!(learner_update_seconds);
    result["checkpoint_io_seconds"] = json!(checkpoint_started.elapsed().as_secs_f64());
    result["update_elapsed_seconds"] = json!(started.elapsed().as_secs_f64());
    publish_json(&output_directory, "update.json", &result)?;
    Ok(result)
}

/// The comparison's two fresh starting sources under `root`: the synthetic
/// FlatV4 net-8 of `e_learner_v1::fresh_sources_v1` (the fixed opponent and
/// the learner's shell) and the x-graph net on that shell, its container
/// the server's `init` of `seed`.
pub fn fresh_sources_v1(
    root: &std::path::Path,
    seed: u64,
) -> Result<(ExpandedModelSourceV1, ExpandedModelSourceV1), String> {
    let server = server_v1().ok_or(X_SERVER_REFUSAL_V1)?;
    fs::create_dir_all(root).map_err(err)?;
    let root = root.canonicalize().map_err(err)?;
    let shell = super::s_update_fixture_v1::net8_source_v1(&root)?;
    let path = root.join("xgraph-initial.bin");
    let reply = remote::request(&server, json!({"op": "init", "seed": seed, "out": path}), &[])?;
    let bytes = fs::read(&path).map_err(err)?;
    let sha256 = sha(&bytes);
    ensure(reply["state"] == sha256.as_str(), "the x-graph server's initial state is not its reply's")?;
    let xgraph = ExpandedModelSourceV1 {
        x_learner: Some(Box::new(XLearnerSourceV1 {
            schema: X_LEARNER_SOURCE_SCHEMA_V1.into(),
            initial: PinnedFileV1 { path, sha256 },
        })),
        ..shell.clone()
    };
    load_inference_v1(&xgraph)?;
    Ok((shell, xgraph))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(decision_type: DecisionTypeV1, candidates: Vec<CandidateV1>) -> XmageGraphV1 {
        XmageGraphV1 {
            ids: vec![0, 12, 13],
            values: vec![0, 5, 0],
            edge_child: vec![1, 2],
            edge_parent: vec![0, 0],
            edge_label: vec![7, 8],
            decision_type,
            candidates,
            debug: None,
        }
    }

    #[test]
    fn rows_map_candidates_between_session_and_server() {
        let priority = XGraphRowV1::of_v1(&graph(
            DecisionTypeV1::Priority,
            vec![CandidateV1::Node(2), CandidateV1::Node(1)],
        ));
        assert_eq!(priority.server_candidates_v1().unwrap(), vec![2, 1]);
        assert_eq!(priority.server_width_v1(), 2);
        assert_eq!(priority.session_logits_v1(vec![0.5, -1.0]), vec![0.5, -1.0]);
        assert_eq!(priority.server_selected_v1(1).unwrap(), 1);
        assert!(priority.server_selected_v1(2).is_err());

        // CHOOSE_USE: no candidates sent, the (false, true) logits mapped
        // onto the session's order.
        let using =
            XGraphRowV1::of_v1(&graph(DecisionTypeV1::ChooseUse, vec![CandidateV1::UseTrue, CandidateV1::UseFalse]));
        assert!(using.server_candidates_v1().unwrap().is_empty());
        assert_eq!(using.server_width_v1(), 2);
        assert_eq!(using.session_logits_v1(vec![-2.0, 3.0]), vec![3.0, -2.0]);
        assert_eq!(using.server_selected_v1(0).unwrap(), 1);
        assert_eq!(using.server_selected_v1(1).unwrap(), 0);

        // An encoder miss (u32::MAX) or a node under CHOOSE_USE is refused.
        let missing = XGraphRowV1::of_v1(&graph(DecisionTypeV1::ChooseTarget, vec![CandidateV1::Node(u32::MAX)]));
        assert!(missing.server_candidates_v1().is_err());
        let mixed = XGraphRowV1::of_v1(&graph(DecisionTypeV1::ChooseUse, vec![CandidateV1::Node(0)]));
        assert!(mixed.server_candidates_v1().is_err());
    }

    #[test]
    fn row_json_round_trips() {
        let row = XGraphRowV1::of_v1(&graph(
            DecisionTypeV1::ChooseUse,
            vec![CandidateV1::UseFalse, CandidateV1::UseTrue],
        ));
        let text = serde_json::to_string(&row).unwrap();
        assert!(text.contains(r#""candidates":["use_false","use_true"]"#), "{text}");
        assert_eq!(serde_json::from_str::<XGraphRowV1>(&text).unwrap(), row);
        let node = serde_json::to_string(&XCandidateV1::Node(4)).unwrap();
        assert_eq!(node, r#"{"node":4}"#);
    }

    #[test]
    fn decision_rows_keep_their_bytes_without_a_graph() {
        let mut row = super::super::DecisionRecordV1 {
            step: 3,
            physical_decision_id: 2,
            substep_index: 0,
            substep_count: 1,
            actor: 0,
            selected: 1,
            logits: vec![0, 1],
            value: 7,
            tensor: super::super::TensorBitsV1::empty_v1(),
            sampler_identity: None,
            xgraph: None,
        };
        let plain = serde_json::to_string(&row).unwrap();
        assert!(!plain.contains("xgraph"), "{plain}");
        assert_eq!(serde_json::from_str::<super::super::DecisionRecordV1>(&plain).unwrap(), row);
        row.xgraph = Some(XGraphRowV1::of_v1(&graph(
            DecisionTypeV1::Priority,
            vec![CandidateV1::Node(1), CandidateV1::Node(2)],
        )));
        let with_graph = serde_json::to_string(&row).unwrap();
        assert!(with_graph.starts_with(&plain[..plain.len() - 1]), "the graph is appended: {with_graph}");
        assert_eq!(serde_json::from_str::<super::super::DecisionRecordV1>(&with_graph).unwrap(), row);
    }

    #[cfg(unix)]
    #[test]
    fn packing_concatenates_with_offsets() {
        let a = XGraphRowV1::of_v1(&graph(DecisionTypeV1::Priority, vec![CandidateV1::Node(1), CandidateV1::Node(2)]));
        let mut b = XGraphRowV1::of_v1(&graph(DecisionTypeV1::ChooseUse, vec![CandidateV1::UseFalse, CandidateV1::UseTrue]));
        b.ids.push(14);
        b.values.push(1);
        b.edge_child.push(3);
        b.edge_parent.push(0);
        b.edge_label.push(9);
        let parts = [remote::arrays(&a).unwrap(), remote::arrays(&b).unwrap()];
        let refs: Vec<&[crate::entities_remote_v1::ArrayV1]> = parts.iter().map(Vec::as_slice).collect();
        let packed = remote::pack(&refs);
        let get = |name: &str| packed.iter().find(|a| a.0 == name).unwrap();
        let ints = |name: &str| -> Vec<i64> {
            let (_, dtype, count, bytes) = get(name);
            assert_eq!(bytes.len(), count * width(dtype));
            le_ints(dtype, bytes)
        };
        assert_eq!(ints("ids"), vec![0, 12, 13, 0, 12, 13, 14]);
        assert_eq!(ints("node_type"), vec![0, 7, 7, 0, 7, 7, 7]);
        assert_eq!(ints("candidates"), vec![1, 2]);
        assert_eq!(ints("decision_types"), vec![0, 5]);
        assert_eq!(ints("node_offsets"), vec![0, 3, 7]);
        assert_eq!(ints("edge_offsets"), vec![0, 2, 5]);
        assert_eq!(ints("candidate_offsets"), vec![0, 2, 2]);
    }

    fn width(dtype: &str) -> usize {
        match dtype {
            "<i8" => 8,
            "|i1" => 1,
            _ => 4,
        }
    }

    /// Little-endian integers of `dtype` (`<i8`, `|i1` or `<i4`).
    fn le_ints(dtype: &str, bytes: &[u8]) -> Vec<i64> {
        bytes
            .chunks_exact(width(dtype))
            .map(|c| match c.len() {
                8 => i64::from_le_bytes(c.try_into().unwrap()),
                1 => i64::from(c[0] as i8),
                _ => i64::from(i32::from_le_bytes(c.try_into().unwrap())),
            })
            .collect()
    }

    /// A stand-in server: each `score_batch` gets, per state, logits
    /// 0, 1, ... over its candidates (two for CHOOSE_USE) and its node count
    /// as the value.
    #[cfg(unix)]
    #[test]
    fn scores_through_a_fake_server() {
        use std::io::{Read, Write};
        let path = std::env::temp_dir().join(format!("xgraph-fake-{}.sock", std::process::id()));
        let _ = fs::remove_file(&path);
        let listener = std::os::unix::net::UnixListener::bind(&path).unwrap();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                std::thread::spawn(move || loop {
                    let mut len = [0u8; 4];
                    if stream.read_exact(&mut len).is_err() {
                        return;
                    }
                    let mut head = vec![0u8; u32::from_le_bytes(len) as usize];
                    stream.read_exact(&mut head).unwrap();
                    let header: Value = serde_json::from_slice(&head).unwrap();
                    let mut arrays = std::collections::BTreeMap::new();
                    for a in header["arrays"].as_array().unwrap() {
                        let dtype = a[1].as_str().unwrap();
                        let mut bytes = vec![0u8; width(dtype) * a[2].as_u64().unwrap() as usize];
                        stream.read_exact(&mut bytes).unwrap();
                        let ints = le_ints(dtype, &bytes);
                        arrays.insert(a[0].as_str().unwrap().to_string(), ints);
                    }
                    assert_eq!(header["op"], "score_batch");
                    let (nodes, cands, kinds) = (&arrays["node_offsets"], &arrays["candidate_offsets"], &arrays["decision_types"]);
                    let mut logits = Vec::new();
                    let mut values = Vec::new();
                    for k in 0..kinds.len() {
                        let width = if kinds[k] == 5 { 2 } else { cands[k + 1] - cands[k] };
                        logits.extend((0..width).map(|i| i as f64));
                        values.push((nodes[k + 1] - nodes[k]) as f64);
                    }
                    let body = serde_json::to_vec(&json!({"logits": logits, "values": values})).unwrap();
                    stream.write_all(&(body.len() as u32).to_le_bytes()).unwrap();
                    stream.write_all(&body).unwrap();
                });
            }
        });
        let server = path.to_str().unwrap().to_string();
        let priority = XGraphRowV1::of_v1(&graph(DecisionTypeV1::Priority, vec![CandidateV1::Node(2), CandidateV1::Node(1), CandidateV1::Node(0)]));
        let using = XGraphRowV1::of_v1(&graph(DecisionTypeV1::ChooseUse, vec![CandidateV1::UseTrue, CandidateV1::UseFalse]));
        let model = XModelV1 { server, state: "s".into(), container: Vec::new() };
        // Several collection threads at once, batched together.
        let scored: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|k| {
                    let (model, g) = (&model, if k % 2 == 0 { &priority } else { &using });
                    scope.spawn(move || model.score_v1(g).unwrap())
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (k, (logits, value)) in scored.into_iter().enumerate() {
            if k % 2 == 0 {
                assert_eq!((logits, value), (vec![0.0, 1.0, 2.0], 3.0));
            } else {
                // (false, true) = (0, 1), in the session's order (true, false).
                assert_eq!((logits, value), (vec![1.0, 0.0], 3.0));
            }
        }
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn refuses_without_the_server() {
        let source = ExpandedModelSourceV1 {
            play_import: PinnedFileV1 { path: "/nonexistent/net8.json".into(), sha256: "a".repeat(64) },
            feature_transfer: crate::sideboard_play_policy_v1::FrozenPlayObservationTransferV3 {
                expected_feature_contract_digest: "x".into(),
                expected_feature_encoding_digest: "y".into(),
            },
            checkpoint: None,
            s_learner: None,
            w_learner: None,
            e_learner: None,
            x_learner: Some(Box::new(XLearnerSourceV1 {
                schema: X_LEARNER_SOURCE_SCHEMA_V1.into(),
                initial: PinnedFileV1 { path: "/nonexistent/x.bin".into(), sha256: "b".repeat(64) },
            })),
        };
        // Before reading any file, whatever else the source lacks.
        if server_v1().is_none() {
            assert_eq!(load_x_v1(&source, None).err().unwrap(), X_SERVER_REFUSAL_V1);
            assert_eq!(fresh_sources_v1(&std::env::temp_dir(), 1).err().unwrap(), X_SERVER_REFUSAL_V1);
        }
    }
}
