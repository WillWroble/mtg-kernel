//! MageZero's entities net in RT1 (`entities_net_v1`): an
//! `ExpandedModelSourceV1` with `e_learner` collects, updates and resumes
//! with the entities net in place of net-8, the way the wide learner
//! (`w_learner_v1`) does.
//!
//! **Source.** The play import loads the plain FlatV4 shell; the entities
//! net is installed on it (`install_entities_model_v1`) and reads each V4
//! decision tensor as an entities graph (`entities_graph_v1`).
//! `e_learner.initial` pins the lineage's starting train state, an
//! [`E_STATE_MAGIC_V1`] container (parameters, both Adam moments, step).
//! With a checkpoint, `checkpoint` pins an [`ELearnerCheckpointV1`] record.
//!
//! **Update.** The ordinary CPU GAE update (`gae_advantage_value/v1`,
//! entropy 0): the same trajectory checks and GAE targets as net-8's, but no
//! replay: the learner's groups and baselines are read from the saved rows
//! (serial updates only, since a prepared run expects replay telemetry),
//! then the entities GAE loss (training forwards with leaf dropout, one
//! stream per group, seeded by the Adam step and the group's ordinal, so the
//! worker count does not change the masks) and one Adam step. Groups are split across the preparation
//! workers. The receipt has the net-8 update's fields.
//!
//! **Platform libm only.** Refused as by the wide learner: portable math,
//! line (b), E, SQ1, TP1, EX1/W5, CUDA, fixed-partition backward, the terminal
//! and recovery losses, record format v2, verified replay, FlatV7/V8, the
//! no-state-digest contract, the line (b) sampler, net-8-only commands.

use super::record_envelope_v1::{self, open_v1};
use super::w_learner_v1::WUpdateInputsV1;
use super::{
    compute_gae_targets_of_values_v1, ensure, err, inference_schema_v1,
    publish_json, publish_json_bytes_v1, read_pinned_bytes, read_trajectory_batch_bounded_v1,
    validate_trajectory,
    CheckpointInputExpectationV1, CollectionSamplerV1, ExpandedInferenceIdentityV1,
    ExpandedLossSelectionV1, ExpandedModelSourceV1, ExpandedSeatBehaviorV1,
    ExpandedUpdateBackendV1, PinnedFileV1, GAE_ADVANTAGE_VALUE_LOSS_IDENTITY_V1,
    MAX_FILE_BYTES,
};
use crate::card_def::KERNEL_CARDDB_HASH;
use crate::entities_graph_v1::graph_of_tensor_v1;
use crate::entities_net_v1::{ConfigV1, EntitiesNetV1, GroupV1, SubstepV1, TrainStateV1};
use crate::native_flat_tensorizer_v4::{FEATURE_CONTRACT_DIGEST_V4, FEATURE_ENCODING_DIGEST_V4};
use crate::sideboard_play_policy_v1::{FrozenPlayPolicyV1, PlayPolicyOriginV1, FRESH_FEATURE_IDENTITY_V4};
use crate::training_math_v1::TrainingMathV1;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::sync::Arc;

pub const E_ARCHITECTURE_V1: &str = "magezero-entities-v1";
pub const E_LEARNER_SOURCE_SCHEMA_V1: &str = "entities-learner/v1";
pub const E_LEARNER_CHECKPOINT_SCHEMA_V1: &str = "entities-learner-checkpoint/v1";
pub const E_LEARNER_STATE_FILE_V1: &str = "entities-train-state.bin";
pub(super) const E_LEARNER_NET8_REFUSAL_V1: &str =
    "an entities learner source loads only through the entities learner paths; this command is \
     net-8's";

/// The container: this magic, `u32` version, the config (nine `u64` sizes,
/// two `f32` bits), the `u64` Adam step, then parameters and both moments
/// (f32le), all little-endian.
pub const E_STATE_MAGIC_V1: &[u8; 8] = b"MTGENT1\0";
const E_STATE_VERSION_V1: u32 = 1;
const E_HEADER_BYTES_V1: usize = 8 + 4 + 9 * 8 + 2 * 4 + 8;
/// Version 2 adds the logit cap (f32 bits) after the leaf dropout. An
/// uncapped config is still written as version 1, byte for byte as before.
const E_STATE_VERSION_V2: u32 = 2;
const E_HEADER_BYTES_V2: usize = E_HEADER_BYTES_V1 + 4;

pub fn encode_e_state_v1(state: &TrainStateV1) -> Vec<u8> {
    let c = state.model.config();
    let len = state.model.values.len();
    let capped = c.logit_cap != 0.0;
    let mut bytes = Vec::with_capacity(E_HEADER_BYTES_V2 + 12 * len);
    bytes.extend_from_slice(E_STATE_MAGIC_V1);
    bytes.extend_from_slice(&(if capped { E_STATE_VERSION_V2 } else { E_STATE_VERSION_V1 }).to_le_bytes());
    for size in [
        c.d_model,
        c.heads,
        c.ffn,
        c.passes,
        c.global_layers,
        c.head_hidden,
        c.leaf_vocab,
        c.edge_vocab,
        c.decision_row,
    ] {
        bytes.extend_from_slice(&(size as u64).to_le_bytes());
    }
    bytes.extend_from_slice(&c.embed_std.to_bits().to_le_bytes());
    bytes.extend_from_slice(&c.leaf_dropout.to_bits().to_le_bytes());
    if capped {
        bytes.extend_from_slice(&c.logit_cap.to_bits().to_le_bytes());
    }
    bytes.extend_from_slice(&state.step.to_le_bytes());
    for values in [&state.model.values, &state.m, &state.v] {
        for x in values.iter() {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
    }
    bytes
}

pub fn decode_e_state_v1(bytes: &[u8]) -> Result<TrainStateV1, String> {
    ensure(
        bytes.len() >= E_HEADER_BYTES_V1 && &bytes[..8] == E_STATE_MAGIC_V1,
        "not an entities train-state container",
    )?;
    let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    let version = u32_at(8);
    ensure(version == E_STATE_VERSION_V1 || version == E_STATE_VERSION_V2, "unknown entities container version")?;
    let header = if version == E_STATE_VERSION_V2 { E_HEADER_BYTES_V2 } else { E_HEADER_BYTES_V1 };
    ensure(bytes.len() >= header, "not an entities train-state container")?;
    let size = |k: usize| u64_at(12 + 8 * k) as usize;
    let config = ConfigV1 {
        d_model: size(0),
        heads: size(1),
        ffn: size(2),
        passes: size(3),
        global_layers: size(4),
        head_hidden: size(5),
        leaf_vocab: size(6),
        edge_vocab: size(7),
        decision_row: size(8),
        embed_std: f32::from_bits(u32_at(84)),
        leaf_dropout: f32::from_bits(u32_at(88)),
        logit_cap: if version == E_STATE_VERSION_V2 { f32::from_bits(u32_at(92)) } else { 0.0 },
    };
    ensure(
        config.logit_cap.is_finite() && config.logit_cap >= 0.0 && (version == E_STATE_VERSION_V1) == (config.logit_cap == 0.0),
        "invalid entities logit cap",
    )?;
    ensure(
        config.heads > 0 && config.d_model.is_multiple_of(config.heads) && config.d_model <= 4096,
        "invalid entities config",
    )?;
    let step = u64_at(header - 8);
    let len = crate::entities_net_v1::LayoutV1::of(config).len();
    ensure(
        bytes.len() == header + 12 * len,
        "entities container length differs from its config",
    )?;
    let floats = |k: usize| -> Vec<f32> {
        bytes[header + 4 * k * len..header + 4 * (k + 1) * len]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    };
    let model = EntitiesNetV1::from_values(config, floats(0))?;
    Ok(TrainStateV1 { model, m: floats(1), v: floats(2), step })
}

/// The hex SHA-256 of a train state's container.
pub fn e_state_sha256_v1(state: &TrainStateV1) -> String {
    hex_v1(&Sha256::digest(encode_e_state_v1(state)))
}

fn hex_v1(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// A fresh lineage's starting container: the P2-1 recipe, PyTorch's init.
pub fn initial_e_state_v1(seed: u64) -> Vec<u8> {
    initial_e_state_with_v1(crate::entities_graph_v1::p2_config_v1(), seed)
}

/// A fresh train-state container of `config`.
pub fn initial_e_state_with_v1(config: crate::entities_net_v1::ConfigV1, seed: u64) -> Vec<u8> {
    encode_e_state_v1(&TrainStateV1::fresh(EntitiesNetV1::init(config, seed)))
}

/// The `e_learner` member of a source.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ELearnerSourceV1 {
    pub schema: String,
    /// The lineage's starting train state, used whole.
    pub initial: PinnedFileV1,
}

/// The record `checkpoint` pins in an entities source.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ELearnerCheckpointV1 {
    pub schema: String,
    pub architecture: String,
    pub initial_sha256: String,
    pub source_import: PlayPolicyOriginV1,
    pub feature_contract_digest: String,
    pub feature_encoding_digest: String,
    pub card_db_hash: String,
    pub state: PinnedFileV1,
    pub state_sha256: String,
    pub adam_step: u64,
    pub trajectories: Vec<PinnedFileV1>,
    pub loss_identity: String,
    pub gamma_bits: u32,
    pub gae_lambda_bits: u32,
    pub entropy_coefficient_bits: u32,
    pub learning_rate_bits: u32,
    pub value_coefficient_bits: u32,
}

pub(super) struct LoadedEV1 {
    pub(super) policy: FrozenPlayPolicyV1,
    pub(super) state: TrainStateV1,
    pub(super) state_sha256: String,
    pub(super) checkpoint: Option<ELearnerCheckpointV1>,
}

fn e_member_v1(source: &ExpandedModelSourceV1) -> Result<&ELearnerSourceV1, String> {
    let member = source.e_learner.as_deref().ok_or("the source has no entities learner")?;
    ensure(
        member.schema == E_LEARNER_SOURCE_SCHEMA_V1,
        "unknown entities learner source schema",
    )?;
    ensure(
        source.s_learner.is_none() && source.w_learner.is_none(),
        "a source has at most one of the S, wide and entities learners",
    )?;
    Ok(member)
}

fn decode_pinned_v1(pin: &PinnedFileV1) -> Result<(TrainStateV1, String), String> {
    let state = decode_e_state_v1(&open_v1(&read_pinned_bytes(pin)?, MAX_FILE_BYTES)?)?;
    let sha = e_state_sha256_v1(&state);
    Ok((state, sha))
}

/// The plain FlatV4 net-8 shell an entities (or x-graph) learner plays on:
/// its encoder, samplers and RNG streams, under the platform libm.
pub(super) fn load_shell_v1(source: &ExpandedModelSourceV1) -> Result<FrozenPlayPolicyV1, String> {
    ensure(
        source.feature_transfer.expected_feature_contract_digest == FEATURE_CONTRACT_DIGEST_V4
            && source.feature_transfer.expected_feature_encoding_digest == FEATURE_ENCODING_DIGEST_V4,
        "an entities learner runs on the plain FlatV4 contract",
    )?;
    let bytes = read_pinned_bytes(&source.play_import)?;
    let probe: Value = serde_json::from_slice(&bytes).map_err(err)?;
    ensure(
        probe.get("schema").and_then(Value::as_str) == Some(super::fresh_initialization_source::SOURCE_SCHEMA),
        "an entities learner's shell is a fresh-initialization (FlatV4) import",
    )?;
    let policy = super::load_ordinary_policy_v1(source, &bytes)?;
    ensure(
        policy.feature_identity_v1() == FRESH_FEATURE_IDENTITY_V4 && policy.input_contract_v1().is_none(),
        "an entities learner's shell must load with the plain FlatV4 identity",
    )?;
    ensure(
        policy.training_math_v1().is_platform_libm(),
        "an entities learner runs under the platform libm only",
    )?;
    Ok(policy)
}

/// Loads `source`'s shell, train state and checkpoint record. With `inputs`,
/// the record must bind exactly those trajectories and scalars.
pub(super) fn load_e_v1(
    source: &ExpandedModelSourceV1,
    inputs: Option<&CheckpointInputExpectationV1<'_>>,
) -> Result<LoadedEV1, String> {
    let member = e_member_v1(source)?;
    let mut policy = load_shell_v1(source)?;
    let (state, state_sha256, checkpoint) = match &source.checkpoint {
        None => {
            let (state, sha) = decode_pinned_v1(&member.initial)?;
            ensure(inputs.is_none(), "update requires checkpoint")?;
            (state, sha, None)
        }
        Some(pin) => {
            read_pinned_bytes(&member.initial)?;
            let record: ELearnerCheckpointV1 = serde_json::from_slice(&read_pinned_bytes(pin)?).map_err(err)?;
            let identity = policy.feature_identity_v1();
            ensure(
                record.schema == E_LEARNER_CHECKPOINT_SCHEMA_V1
                    && record.architecture == E_ARCHITECTURE_V1
                    && record.initial_sha256 == member.initial.sha256
                    && record.source_import == *policy.identity_v1()
                    && record.feature_contract_digest == identity.feature_contract_digest
                    && record.feature_encoding_digest == identity.feature_encoding_digest
                    && record.card_db_hash == format!("{KERNEL_CARDDB_HASH:016x}")
                    && record.loss_identity == GAE_ADVANTAGE_VALUE_LOSS_IDENTITY_V1,
                "entities checkpoint record does not belong to this source",
            )?;
            if let Some(inputs) = inputs {
                inputs.validate_v1(&record.trajectories, record.learning_rate_bits, record.value_coefficient_bits)?;
            }
            let (state, sha) = decode_pinned_v1(&record.state)?;
            ensure(
                sha == record.state_sha256 && state.step == record.adam_step,
                "entities checkpoint record and container differ",
            )?;
            (state, sha, Some(record))
        }
    };
    let mut model = state.model.clone();
    #[cfg(unix)]
    if crate::entities_remote_v1::remote_scoring_v1() {
        crate::entities_remote_v1::load_v1(&state_sha256, &encode_e_state_v1(&state))?;
        model.remote_state = Some(state_sha256.clone());
    }
    policy.install_entities_model_v1(Arc::new(model))?;
    Ok(LoadedEV1 { policy, state, state_sha256, checkpoint })
}

pub(super) fn e_identity_v1(
    source: &ExpandedModelSourceV1,
    loaded: &LoadedEV1,
) -> ExpandedInferenceIdentityV1 {
    let policy = &loaded.policy;
    let feature_identity = policy.feature_identity_v1();
    ExpandedInferenceIdentityV1 {
        schema: inference_schema_v1(policy.identity_v1()).into(),
        source_import: policy.identity_v1().clone(),
        checkpoint_sha256: source.checkpoint.as_ref().map(|pin| pin.sha256.clone()),
        model: policy.actual_model_identity_v1(),
        state_sha256: loaded.state_sha256.clone(),
        adam_step: loaded.state.step,
        feature_schema_version: feature_identity.feature_schema_version.into(),
        feature_registry_version: feature_identity.feature_registry_version.into(),
        features_source_sha256: feature_identity.features_source_sha256.into(),
        feature_descriptor_sha256: feature_identity.feature_descriptor_sha256.into(),
    }
}

pub(super) fn load_inference_v1(
    source: &ExpandedModelSourceV1,
) -> Result<(FrozenPlayPolicyV1, ExpandedInferenceIdentityV1), String> {
    let loaded = load_e_v1(source, None)?;
    let identity = e_identity_v1(source, &loaded);
    Ok((loaded.policy, identity))
}

pub(super) fn load_update_inference_v1(
    source: &ExpandedModelSourceV1,
    inputs: &CheckpointInputExpectationV1<'_>,
) -> Result<ExpandedInferenceIdentityV1, String> {
    let loaded = load_e_v1(source, Some(inputs))?;
    Ok(e_identity_v1(source, &loaded))
}

/// The run driver's recovery check: the record carries the run's gamma,
/// lambda and zero entropy. A source without the learner passes.
pub(crate) fn validate_update_loss_v1(
    source: &ExpandedModelSourceV1,
    loss_selection: &ExpandedLossSelectionV1,
) -> Result<(), String> {
    if source.e_learner.is_none() {
        return Ok(());
    }
    let pin = source.checkpoint.as_ref().ok_or("an entities update requires its checkpoint")?;
    let record: ELearnerCheckpointV1 = serde_json::from_slice(&read_pinned_bytes(pin)?).map_err(err)?;
    let (gamma, lambda) = gae_settings_v1(loss_selection)?;
    ensure(
        record.gamma_bits == gamma.to_bits() && record.gae_lambda_bits == lambda.to_bits(),
        "entities checkpoint GAE settings differ from the run's",
    )
}

pub(super) fn gae_settings_v1(loss_selection: &ExpandedLossSelectionV1) -> Result<(f32, f32), String> {
    let ExpandedLossSelectionV1::GaeAdvantageValueV1 { gamma, lambda, entropy_coefficient, pregame_advantage } =
        loss_selection
    else {
        return Err("an entities learner trains only the GAE loss (gae_advantage_value/v1)".into());
    };
    ensure(
        entropy_coefficient.to_bits() == 0 && pregame_advantage.is_gae(),
        "an entities learner's GAE loss has no entropy term and no terminal pregame advantage",
    )?;
    Ok((*gamma, *lambda))
}

pub(super) fn collection_learner_v1(
    source: &ExpandedModelSourceV1,
    training_math: TrainingMathV1,
    collection_sampler: CollectionSamplerV1,
) -> Result<(FrozenPlayPolicyV1, ExpandedSeatBehaviorV1, String), String> {
    ensure(
        collection_sampler.is_legacy() && training_math.is_platform_libm(),
        "an entities learner collects with the legacy sampler under the platform libm",
    )?;
    let loaded = load_e_v1(source, None)?;
    let identity = e_identity_v1(source, &loaded);
    let state_hash = identity.state_sha256.clone();
    Ok((loaded.policy, ExpandedSeatBehaviorV1 { source: source.clone(), identity }, state_hash))
}

pub(super) fn refuse_unsupported_v1(inputs: &WUpdateInputsV1) -> Result<(f32, f32), String> {
    let u = &inputs.unsupported;
    ensure(
        !(u.line_b || u.e_supported || u.soft_q || u.search_targets || u.ex1 || u.verified_replay),
        "an entities learner refuses line (b), E, SQ1, TP1, EX1/W5 and verified replay",
    )?;
    ensure(
        inputs.training_math.is_platform_libm()
            && matches!(inputs.update_backend, ExpandedUpdateBackendV1::Cpu)
            && inputs.backward_execution.is_sequential()
            && !inputs.record_format.is_v2(),
        "an entities learner updates on the CPU under the platform libm, sequential backward, \
         record format v1",
    )?;
    gae_settings_v1(&inputs.loss_selection)
}

/// Reads and checks an update's trajectory batch: distinct files within
/// `max_batch_bytes`, distinct episodes, each collected by the state
/// `before` on `policy`'s shell under `training_math`.
pub(super) fn read_learner_batch_v1(
    trajectories: &[PinnedFileV1],
    max_batch_bytes: u64,
    before: &str,
    policy: &FrozenPlayPolicyV1,
    training_math: TrainingMathV1,
) -> Result<Vec<super::ExpandedTrajectoryV1>, String> {
    let mut hashes = BTreeSet::new();
    let mut total_bytes = 0u64;
    for pin in trajectories {
        ensure(hashes.insert(&pin.sha256), "duplicate trajectory bytes")?;
        total_bytes = total_bytes
            .checked_add(fs::metadata(&pin.path).map_err(err)?.len())
            .ok_or("batch size overflow")?;
        if total_bytes > max_batch_bytes {
            return Err(record_envelope_v1::batch_bound_error_v1(max_batch_bytes));
        }
    }
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    // The batch reader accepts at most 32 workers.
    let episodes = read_trajectory_batch_bounded_v1(trajectories, workers.min(32), max_batch_bytes)?;
    let mut ids = BTreeSet::new();
    for episode in &episodes {
        validate_trajectory(episode)?;
        ensure(
            episode.episode.london_keep_offset.is_none() && episode.search_played.is_none(),
            "an entities learner refuses the London keep offset and search-played rows",
        )?;
        ensure(ids.insert(episode.episode.id.clone()), "duplicate episode id")?;
        ensure(
            episode.behavior_state_sha256 == before,
            "stale trajectory: behavior optimizer/model state differs",
        )?;
        ensure(episode.source_import == *policy.identity_v1(), "trajectory source import differs")?;
        ensure(episode.training_math == training_math, "trajectory training math differs")?;
        ensure(episode.input_contract.is_none(), "an entities learner refuses the no-state-digest contract")?;
    }
    Ok(episodes)
}

/// The learner's groups of `episodes` read from their saved rows, and their
/// GAE targets with the collected values as the baselines.
pub(super) fn saved_gae_groups_v1(
    episodes: &[super::ExpandedTrajectoryV1],
    preparation_workers: Option<usize>,
    gamma: f32,
    lambda: f32,
) -> Result<(Vec<super::LearnerTensorGroupV1<'_>>, super::GaeTargetsV1), String> {
    // No replay. A prepared run would expect the replay's preparation
    // telemetry, so the arm runs serial updates (preparation workers 1).
    ensure(
        // Some(1) is a serial update sent as a prepared command, which is
        // how a raised trajectory bound reaches it.
        matches!(preparation_workers, None | Some(1)),
        "an entities update replays nothing: run it with preparation_workers 1",
    )?;
    let mut tensor_groups = Vec::new();
    for (ordinal, episode) in episodes.iter().enumerate() {
        tensor_groups.extend(super::saved_learner_groups_v1(ordinal, episode)?);
    }
    ensure(!tensor_groups.is_empty(), "no learner decisions")?;
    let values = tensor_groups
        .iter()
        .enumerate()
        .map(|(i, (_, _, rows))| {
            rows.first().map(|(row, _)| f32::from_bits(row.value)).ok_or(format!("gae group {i} has no substeps"))
        })
        .collect::<Result<Vec<f32>, String>>()?;
    let returns: Vec<i8> = tensor_groups.iter().map(|g| g.0).collect();
    let ordinals: Vec<usize> = tensor_groups.iter().map(|g| g.1).collect();
    let gae = compute_gae_targets_of_values_v1(&values, &returns, &ordinals, gamma, lambda)?;
    Ok((tensor_groups, gae))
}

/// The entities update (see the module documentation). The caller has
/// checked the optimizer scalars and that the output does not exist.
pub(super) fn execute_e_update_v1(inputs: WUpdateInputsV1) -> Result<Value, String> {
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
    let loaded = load_e_v1(&source, None)?;
    if let Some(record) = &loaded.checkpoint {
        ensure(
            record.gamma_bits == gamma.to_bits() && record.gae_lambda_bits == lambda.to_bits(),
            "entities continuation must keep the lineage's gamma and lambda",
        )?;
    }
    let LoadedEV1 { policy, mut state, state_sha256: before, .. } = loaded;
    // The gradient uses every core.
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    let episodes = read_learner_batch_v1(&trajectories, max_batch_bytes, &before, &policy, training_math)?;
    let input_read_seconds = started.elapsed().as_secs_f64();

    let replay_started = std::time::Instant::now();
    let (tensor_groups, gae) = saved_gae_groups_v1(&episodes, preparation_workers, gamma, lambda)?;
    // Every group's graphs, on every core (a wide update has tens of
    // thousands of rows), in group order.
    let chunk = tensor_groups.len().div_ceil(workers.max(1)).max(1);
    let graphs: Vec<Vec<crate::entities_net_v1::EntityGraphV1>> = std::thread::scope(|scope| {
        let parts: Vec<_> = tensor_groups
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .map(|(_, _, rows)| rows.iter().map(|(_, t)| graph_of_tensor_v1(t)).collect::<Result<Vec<_>, _>>())
                        .collect::<Result<Vec<_>, String>>()
                })
            })
            .collect();
        parts.into_iter().map(|part| part.join().map_err(|_| "entities graph worker panicked".to_string())?).collect::<Result<Vec<_>, String>>()
    })?
    .into_iter()
    .flatten()
    .collect();
    let groups: Vec<GroupV1<'_>> = tensor_groups
        .iter()
        .zip(&graphs)
        .enumerate()
        .map(|(i, ((_, _, rows), graphs))| GroupV1 {
            substeps: rows
                .iter()
                .zip(graphs)
                .map(|((row, _), graph)| SubstepV1 { graph, selected: row.selected as usize })
                .collect(),
            advantage: gae.advantages[i],
            value_target: gae.value_targets[i],
        })
        .collect();
    let behavior_replay_seconds = replay_started.elapsed().as_secs_f64();
    eprintln!(
        "native entities update: {} episodes, {} learner physical decisions",
        episodes.len(),
        groups.len()
    );

    // The loss gradient and one Adam step: on the GPU server when one is
    // configured, else here with the groups split across the workers (the
    // loss is a sum over groups, each term already divided by G).
    let learner_started = std::time::Instant::now();
    let count = groups.len();
    let substeps: usize = groups.iter().map(|g| g.substeps.len()).sum();
    let seed = state.step.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    #[cfg(unix)]
    let remote = crate::entities_remote_v1::server_v1().is_some();
    #[cfg(not(unix))]
    let remote = false;
    let (policy_term, value_term) = if remote {
        remote_step_v1(&mut state, &before, &groups, learning_rate, value_coefficient, seed, &output_directory)?
    } else {
        let model = &state.model;
        let chunk = count.div_ceil(workers.max(1));
        let parts: Vec<Result<(Vec<f32>, f32, f32), String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = groups
                .chunks(chunk)
                .enumerate()
                .map(|(k, part)| {
                    scope.spawn(move || {
                        let mut grad = vec![0.0f32; model.values.len()];
                        let loss =
                            model.gae_loss_gradient_scaled(part, k * chunk, count, value_coefficient, seed, &mut grad)?;
                        Ok((grad, loss.policy_term, loss.value_term))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("entities worker panicked".into()))).collect()
        });
        let mut grad = vec![0.0f32; model.values.len()];
        let (mut policy_term, mut value_term) = (0.0f32, 0.0f32);
        for part in parts {
            let (g, p, v) = part?;
            grad.iter_mut().zip(&g).for_each(|(a, b)| *a += b);
            policy_term += p;
            value_term += v;
        }
        ensure(grad.iter().all(|g| g.is_finite()), "entities gradient is not finite")?;
        state.adam_step(&grad, learning_rate);
        (policy_term, value_term)
    };
    drop(groups);
    let learner_update_seconds = learner_started.elapsed().as_secs_f64();
    let after = e_state_sha256_v1(&state);

    // Publish the container and record, then read both back.
    let checkpoint_started = std::time::Instant::now();
    fs::create_dir(&output_directory).map_err(err)?;
    let encoded = encode_e_state_v1(&state);
    let container =
        publish_json_bytes_v1(&output_directory, E_LEARNER_STATE_FILE_V1, &record_envelope.seal_v1(&encoded)?)?;
    let feature_identity = policy.feature_identity_v1();
    let record = ELearnerCheckpointV1 {
        schema: E_LEARNER_CHECKPOINT_SCHEMA_V1.into(),
        architecture: E_ARCHITECTURE_V1.into(),
        initial_sha256: e_member_v1(&source)?.initial.sha256.clone(),
        source_import: policy.identity_v1().clone(),
        feature_contract_digest: feature_identity.feature_contract_digest.into(),
        feature_encoding_digest: feature_identity.feature_encoding_digest.into(),
        card_db_hash: format!("{KERNEL_CARDDB_HASH:016x}"),
        state: container.clone(),
        state_sha256: after.clone(),
        adam_step: state.step,
        trajectories: trajectories.clone(),
        loss_identity: GAE_ADVANTAGE_VALUE_LOSS_IDENTITY_V1.into(),
        gamma_bits: gamma.to_bits(),
        gae_lambda_bits: lambda.to_bits(),
        entropy_coefficient_bits: 0.0f32.to_bits(),
        learning_rate_bits: learning_rate.to_bits(),
        value_coefficient_bits: value_coefficient.to_bits(),
    };
    let checkpoint_pin = publish_json(&output_directory, "checkpoint.json", &record)?;
    let read_record: ELearnerCheckpointV1 =
        serde_json::from_slice(&read_pinned_bytes(&checkpoint_pin)?).map_err(err)?;
    ensure(read_record == record, "published entities checkpoint record round trip differs")?;
    ensure(
        open_v1(&read_pinned_bytes(&container)?, MAX_FILE_BYTES)?.as_ref() == encoded.as_slice(),
        "published entities container is not the state's encoding",
    )?;
    let loss = policy_term + value_coefficient * value_term;
    let mut result = json!({"schema":"mtg-kernel-expanded-deck-update/v1", "complete":true,
        "source":source, "trajectories":trajectories, "checkpoint":checkpoint_pin,
        "before_state_sha256":before, "after_state_sha256":after,
        "adam_step":state.step, "physical_decisions":count,
        "policy_substeps":substeps, "loss":loss,
        "policy_sum":policy_term * count as f32, "value_sum":value_term * count as f32,
        "checkpoint_readback":true, "numerical_backend":"native-cpu-sequential",
        "loss_identity":GAE_ADVANTAGE_VALUE_LOSS_IDENTITY_V1,
        "claim":"engineering update only; no playing-strength or production-throughput claim",
        "e_learner":{"architecture":E_ARCHITECTURE_V1, "state":container}});
    training_math.record_v1(&mut result);
    result["advantage_statistics"] = json!(gae.statistics);
    result["input_read_seconds"] = json!(input_read_seconds);
    result["behavior_replay_seconds"] = json!(behavior_replay_seconds);
    result["learner_update_seconds"] = json!(learner_update_seconds);
    result["e_learner_gradient_threads"] = json!(workers);
    result["checkpoint_io_seconds"] = json!(checkpoint_started.elapsed().as_secs_f64());
    result["update_elapsed_seconds"] = json!(started.elapsed().as_secs_f64());
    publish_json(&output_directory, "update.json", &result)?;
    Ok(result)
}

/// One Adam step on the GPU server from the held state `before`: the
/// server writes the next container beside `output_directory`, which then
/// becomes `state`. Returns the (policy, value) terms.
#[cfg(unix)]
fn remote_step_v1(
    state: &mut TrainStateV1,
    before: &str,
    groups: &[GroupV1<'_>],
    learning_rate: f32,
    value_coefficient: f32,
    seed: u64,
    output_directory: &std::path::Path,
) -> Result<(f32, f32), String> {
    use crate::entities_remote_v1::{load_v1, train_v1, TrainRowV1};
    load_v1(before, &encode_e_state_v1(state))?;
    let rows: Vec<TrainRowV1<'_>> = groups
        .iter()
        .enumerate()
        .flat_map(|(gi, group)| {
            group.substeps.iter().enumerate().map(move |(si, sub)| TrainRowV1 {
                graph: sub.graph,
                group: gi,
                first: si == 0,
                selected: sub.selected,
                advantage: group.advantage,
                value_target: group.value_target,
            })
        })
        .collect();
    let next = output_directory.with_extension("entities-next.bin");
    let reply = train_v1(before, &rows, groups.len(), learning_rate, value_coefficient, seed, &next)?;
    let raw = fs::read(&next).map_err(err)?;
    fs::remove_file(&next).map_err(err)?;
    let decoded = decode_e_state_v1(&raw)?;
    ensure(
        reply["state"] == e_state_sha256_v1(&decoded) && decoded.step == state.step + 1,
        "the entities server's next state is not its reply's",
    )?;
    *state = decoded;
    let term = |name: &str| reply[name].as_f64().map(|v| v as f32).ok_or("entities server: missing loss term");
    Ok((term("policy_term")?, term("value_term")?))
}

#[cfg(not(unix))]
fn remote_step_v1(
    _: &mut TrainStateV1,
    _: &str,
    _: &[GroupV1<'_>],
    _: f32,
    _: f32,
    _: u64,
    _: &std::path::Path,
) -> Result<(f32, f32), String> {
    Err("the entities GPU server needs a Unix socket".into())
}

/// The comparison's two fresh starting sources under `root`: a synthetic
/// FlatV4 net-8 (the runner-fixed init, the fixed opponent and the entities
/// learner's shell) and the P2-1 entities net (PyTorch's init, `seed`) on
/// that shell.
pub fn fresh_sources_v1(
    root: &std::path::Path,
    seed: u64,
) -> Result<(ExpandedModelSourceV1, ExpandedModelSourceV1), String> {
    fs::create_dir_all(root).map_err(err)?;
    let root = root.canonicalize().map_err(err)?;
    let shell = super::s_update_fixture_v1::net8_source_v1(&root)?;
    let bytes = initial_e_state_v1(seed);
    let path = root.join("entities-initial.bin");
    fs::write(&path, &bytes).map_err(err)?;
    let entities = ExpandedModelSourceV1 {
        e_learner: Some(Box::new(ELearnerSourceV1 {
            schema: E_LEARNER_SOURCE_SCHEMA_V1.into(),
            initial: PinnedFileV1 { path, sha256: super::sha(&bytes) },
        })),
        ..shell.clone()
    };
    load_inference_v1(&entities)?;
    Ok((shell, entities))
}

/// The engineering smoke run: a fresh lineage under `root` (a synthetic
/// FlatV4 net-8 shell and the P2-1 entities net) collects one game against
/// itself and one against net-8 (Affinity vs Terror), updates, resumes from
/// the checkpoint, `rounds` times. Returns each update's receipt.
pub fn smoke_v1(root: &std::path::Path, rounds: u64) -> Result<Vec<Value>, String> {
    use super::s_update_fixture_v1 as fixture;
    use super::{execute_v1, CheckpointRecordFormatV1, ExpandedTrainingCommandV1, UpdateBackwardExecutionV1};
    let (shell, source) = fresh_sources_v1(root, 1)?;
    let root = root.canonicalize().map_err(err)?;
    let (_, identity) = load_inference_v1(&source)?;
    ensure(identity.adam_step == 0, "a fresh lineage starts at step 0")?;
    let mut current = source.clone();
    let mut before = identity.state_sha256;
    let mut receipts = Vec::new();
    for round in 0..rounds {
        let seed = 2_026_112_800 + 10 * round;
        let collection = execute_v1(ExpandedTrainingCommandV1::Collect {
            source: current.clone(),
            episodes: vec![
                fixture::episode_v1("e-self", seed, None)?,
                fixture::episode_v1("e-vs-net8", seed + 1, Some(shell.clone()))?,
            ],
            max_non_natural_episode_fraction: 0.0,
            collection_sampler: CollectionSamplerV1::Legacy,
            training_math: TrainingMathV1::PlatformLibm,
            ex1: None,
            output_directory: root.join(format!("collect-{round}")),
        })?;
        let trajectories: Vec<PinnedFileV1> =
            serde_json::from_value(collection["trajectories"].clone()).map_err(err)?;
        let updated = execute_v1(ExpandedTrainingCommandV1::Update {
            card_semantics: None,
            source: current.clone(),
            trajectories,
            learning_rate: 1.0e-4,
            value_coefficient: 0.5,
            update_backend: ExpandedUpdateBackendV1::Cpu,
            update_backward_execution: UpdateBackwardExecutionV1::Sequential,
            loss_selection: fixture::loss_selection_v1(),
            line_b: None,
            training_math: TrainingMathV1::PlatformLibm,
            record_format: CheckpointRecordFormatV1::V1,
            output_directory: root.join(format!("update-{round}")),
        })?;
        ensure(
            updated["adam_step"] == round + 1
                && updated["before_state_sha256"] == before
                && updated["loss"].as_f64().is_some_and(f64::is_finite),
            "entities update receipt is not the expected step",
        )?;
        let checkpoint: PinnedFileV1 = serde_json::from_value(updated["checkpoint"].clone()).map_err(err)?;
        current = ExpandedModelSourceV1 { checkpoint: Some(checkpoint), ..source.clone() };
        let (_, after) = load_inference_v1(&current)?;
        ensure(
            after.state_sha256 == updated["after_state_sha256"] && after.state_sha256 != before,
            "the resumed state is not the update's",
        )?;
        before = after.state_sha256;
        receipts.push(updated);
    }
    Ok(receipts)
}

/// The parity fixture of the PyTorch model (`python/tools/entities_gpu_v1`):
/// the first `rows` learner decisions of `trajectory` as entities graphs, the
/// P2-1 net at init `seed`, and its outputs on each. Writes `OUT/values.bin`
/// (parameters, f32le) and `OUT/parity.json`.
pub fn parity_dump_v1(
    trajectory: &std::path::Path,
    out: &std::path::Path,
    rows: usize,
    seed: u64,
    config: crate::entities_net_v1::ConfigV1,
) -> Result<(), String> {
    let bytes = fs::read(trajectory).map_err(err)?;
    let pin = PinnedFileV1 { path: trajectory.to_path_buf(), sha256: super::sha(&bytes) };
    let episodes = read_trajectory_batch_bounded_v1(&[pin], 1, super::MAX_BATCH_BYTES)?;
    let episode = &episodes[0];
    let model = EntitiesNetV1::init(config, seed);
    let mut graphs = Vec::new();
    let mut outputs = Vec::new();
    for row in episode.decisions.iter().filter(|row| row.actor == episode.episode.learner_seat).take(rows) {
        let graph = graph_of_tensor_v1(&row.tensor.tensor())?;
        let scored = model.score(&graph)?;
        graphs.push(json!({"node_type": graph.node_type, "leaf_row": graph.leaf_row, "leaf_value": graph.leaf_value,
            "edges": graph.edges.iter().map(|&(c, p, l)| [c, p, u32::from(l)]).collect::<Vec<_>>(),
            "candidates": graph.candidates}));
        outputs.push(json!({"logits": scored.logits, "value": scored.value}));
    }
    let c = model.config();
    fs::create_dir_all(out).map_err(err)?;
    fs::write(out.join("values.bin"), model.values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
        .map_err(err)?;
    let fixture = json!({"config": {"d_model": c.d_model, "heads": c.heads, "ffn": c.ffn, "passes": c.passes,
        "global_layers": c.global_layers, "head_hidden": c.head_hidden, "leaf_vocab": c.leaf_vocab,
        "edge_vocab": c.edge_vocab, "decision_row": c.decision_row, "embed_std": c.embed_std,
        "leaf_dropout": c.leaf_dropout, "logit_cap": c.logit_cap}, "graphs": graphs, "outputs": outputs});
    fs::write(out.join("parity.json"), serde_json::to_vec(&fixture).map_err(err)?).map_err(err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capped_container_round_trips_as_version_2() {
        let capped = initial_e_state_with_v1(crate::entities_graph_v1::p2_capped_config_v1(), 5);
        assert_eq!(u32::from_le_bytes(capped[8..12].try_into().unwrap()), 2);
        let state = decode_e_state_v1(&capped).unwrap();
        assert_eq!(state.model.config().logit_cap, 10.0);
        assert_eq!(state.model.config().leaf_dropout, 0.0);
        assert_eq!(encode_e_state_v1(&state), capped);
        let plain = initial_e_state_v1(5);
        assert_eq!(u32::from_le_bytes(plain[8..12].try_into().unwrap()), 1);
        assert_eq!(plain.len() + 4, capped.len());
    }

    #[test]
    fn container_round_trips() {
        let state = decode_e_state_v1(&initial_e_state_v1(5)).unwrap();
        assert_eq!(state.step, 0);
        assert_eq!(decode_e_state_v1(&encode_e_state_v1(&state)).unwrap().model.values, state.model.values);
        assert!(decode_e_state_v1(&initial_e_state_v1(5)[..100]).is_err());
    }
}
