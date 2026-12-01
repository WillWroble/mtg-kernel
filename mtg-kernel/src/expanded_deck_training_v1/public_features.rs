//! Bounded synchronous public-feature learning, with distinct trajectory and
//! checkpoint identities. No legacy trajectory is relabeled as a successor.
use super::*;
use crate::experimental_burn_net8_packed_v1::public_training::{
    self, ProjectionSnapshot, PublicDeviceTrainState, PublicTrainingGroup, PublicTrainingStep,
};
use crate::native_flat_tensorizer_v4::encoded_decision_view_v4;
use crate::native_policy_value_net_v1::public_inputs_v1::PublicInputWeightsV1;
use crate::paired_bo1_harness_v1::{PairedBo1PolicyInputV1, PairedBo1PolicyV1};
use crate::public_cost_features_v1::PublicFeatureRowsV1;
use crate::sideboard_play_policy_v1::public_inputs::PublicInputPlayPolicyV1;

pub(crate) mod opponent_kind;
pub mod replay_audit;
pub mod reuse_qualification;
pub(crate) mod search_opponent;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectionMode {
    #[default]
    All,
    StateOnly,
}

impl ProjectionMode {
    fn is_all(&self) -> bool {
        *self == Self::All
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub source: ExpandedModelSourceV1,
    pub updates: Vec<Vec<ExpandedEpisodeV1>>,
    pub inputs_enabled: bool,
    pub learning_rate: f32,
    pub value_coefficient: f32,
    pub gamma: f32,
    pub lambda: f32,
    pub gpu_ordinal: usize,
    pub max_chunk_substeps: usize,
    /// Omitted default preserves every prior serialized configuration/hash.
    #[serde(default, skip_serializing_if = "ProjectionMode::is_all")]
    pub projection_mode: ProjectionMode,
    /// A learning-only opt-in. Zero preserves all prior config bytes/hashes.
    #[serde(default, skip_serializing_if = "entropy_is_zero")]
    pub entropy_coefficient: f32,
    /// A learning-only opt-in. None preserves all prior config bytes/hashes
    /// and the single full-batch GAE step per update.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ppo: Option<PpoConfigV1>,
}

/// Clipped-surrogate PPO over the current batch only. Each update runs
/// `epochs` passes over its own freshly collected groups, each pass split into
/// `minibatches` disjoint group sets, one Adam step per minibatch. The batch is
/// discarded afterwards: no data from an earlier policy enters a later update.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PpoConfigV1 {
    pub epochs: u32,
    pub minibatches: u32,
    pub clip: f32,
    /// Seeds the per-update, per-epoch minibatch partition.
    pub shuffle_seed: u64,
}

impl PpoConfigV1 {
    fn validate(&self) -> Result<(), String> {
        ensure(
            (1..=16).contains(&self.epochs)
                && (1..=64).contains(&self.minibatches)
                && self.clip.is_finite()
                && self.clip > 0.0
                && self.clip <= 1.0,
            "public PPO epochs, minibatches or clip outside bounds",
        )
    }
}

/// Adam steps taken by one update: one for the GAE step, epochs x
/// minibatches under PPO. Optimizer ages are checked against this everywhere.
fn adam_steps_per_update(config: &Config) -> u64 {
    config
        .ppo
        .map_or(1, |ppo| u64::from(ppo.epochs) * u64::from(ppo.minibatches))
}

/// Disjoint group-index sets for one PPO epoch: a SplitMix64 Fisher-Yates
/// permutation keyed by (seed, update, epoch), dealt into contiguous slices of
/// near-equal size. Each slice is sorted so chunking keeps schedule order.
fn ppo_minibatches(
    groups: usize,
    minibatches: u32,
    seed: u64,
    update: usize,
    epoch: u32,
) -> Vec<Vec<usize>> {
    let mut state = seed
        ^ (update as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(epoch).wrapping_mul(0xD1B5_4A32_D192_ED03);
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut order: Vec<usize> = (0..groups).collect();
    for i in (1..groups).rev() {
        order.swap(i, (next() % (i as u64 + 1)) as usize);
    }
    let count = (minibatches as usize).min(groups).max(1);
    (0..count)
        .map(|m| {
            let mut slice = order[m * groups / count..(m + 1) * groups / count].to_vec();
            slice.sort_unstable();
            slice
        })
        .collect()
}

/// Behavior log-probability of one physical decision: the sum over its
/// substeps of log_softmax(recorded logits)[selected], in f64.
fn behavior_joint_log_probability(substeps: &[(&[u32], usize)]) -> Result<f32, String> {
    let mut joint = 0.0_f64;
    for (logits, selected) in substeps {
        ensure(
            *selected < logits.len(),
            "PPO behavior selection outside logits",
        )?;
        let values: Vec<f64> = logits
            .iter()
            .map(|v| f64::from(f32::from_bits(*v)))
            .collect();
        let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let log_sum = values.iter().map(|v| (v - max).exp()).sum::<f64>().ln() + max;
        joint += values[*selected] - log_sum;
    }
    ensure(joint.is_finite(), "PPO behavior log probability not finite")?;
    Ok(joint as f32)
}

/// Receipt-only PPO diagnostics over every ratio seen during the update:
/// the fraction outside the clip range, the mean |r - 1|, and the
/// `(r - 1) - ln r` KL estimate. They never enter the config or optimizer.
fn ppo_ratio_statistics(ratios: &[f32], clip: f32, groups: usize) -> Result<Value, String> {
    ensure(
        !ratios.is_empty()
            && ratios.len().is_multiple_of(groups)
            && ratios.iter().all(|r| r.is_finite() && *r > 0.0),
        "PPO ratios missing, misaligned or not finite",
    )?;
    let count = ratios.len() as f64;
    let (lower, upper) = (1.0 - f64::from(clip), 1.0 + f64::from(clip));
    let outside = ratios
        .iter()
        .filter(|r| !(lower..=upper).contains(&f64::from(**r)))
        .count() as f64;
    let deviation = ratios
        .iter()
        .map(|r| (f64::from(*r) - 1.0).abs())
        .sum::<f64>();
    let kl = ratios
        .iter()
        .map(|r| (f64::from(*r) - 1.0) - f64::from(*r).ln())
        .sum::<f64>();
    let max = ratios.iter().copied().fold(f32::MIN, f32::max);
    let min = ratios.iter().copied().fold(f32::MAX, f32::min);
    Ok(
        json!({"ratios":ratios.len(),"clip_fraction":outside / count,
        "mean_abs_ratio_deviation":deviation / count,"approx_kl":kl / count,
        "min_ratio":min,"max_ratio":max}),
    )
}

fn entropy_is_zero(value: &f32) -> bool {
    *value == 0.0
}

fn validate_entropy(config: &Config) -> Result<(), String> {
    ensure(
        config.entropy_coefficient.is_finite() && (0.0..=1.0).contains(&config.entropy_coefficient),
        "public entropy coefficient must be finite in [0,1]",
    )?;
    if let Some(ppo) = &config.ppo {
        ppo.validate()?;
        ensure(
            config.entropy_coefficient == 0.0,
            "public PPO takes no entropy term",
        )?;
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Command {
    pub config: Config,
    pub output_directory: PathBuf,
    pub resume: Option<PinnedFileV1>,
    pub stop_after: Option<usize>,
    /// Execution placement only; excluded from the scientific config hash.
    #[serde(default = "default_collector_workers")]
    pub collector_workers: usize,
    /// Explicit execution placement; preserves the frozen scientific config.
    /// Omission retains its original device assignment.
    #[serde(default)]
    pub execution_gpu_ordinal: Option<usize>,
    /// Execution-only diagnostic (FABLE-REVIEW-20260927 change 2): audit every
    /// Nth search-opponent decision of each game against perturbations of the
    /// hidden state. Excluded from the config hash; trajectories are unchanged;
    /// counts go to search-opponent-audit.json. None audits nothing.
    #[serde(default)]
    pub search_boundary_audit_every: Option<u32>,
}

fn default_collector_workers() -> usize {
    1
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Trajectory {
    schema: String,
    config_sha256: String,
    optimizer_state_sha256: String,
    inputs_enabled: bool,
    episode: ExpandedEpisodeV1,
    /// The loaded net's inference identity for ordinary and D3 opponents.
    /// None for an opt-in opponent kind, whose effective identity lives in
    /// `opponent_record`. Some serializes exactly as the former bare field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    opponent: Option<ExpandedInferenceIdentityV1>,
    configuration_sha256: [String; 2],
    decisions: Vec<DecisionRecordV1>,
    /// Absent on the existing public collector, which uses legacy draws.
    /// Replay must carry the recorded identity through both opponent hooks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    learner_sampler: Option<String>,
    auxiliary: Vec<Option<PublicFeatureRowsV1>>,
    terminal: RlSessionTerminalV1,
    /// Present only when the D3 wrapper played the opponent seat.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    search: Option<search_opponent::SearchTrajectoryV1>,
    /// Present only for an opt-in opponent kind (opponent kinds interface v1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    opponent_record: Option<opponent_kind::OpponentRecordV1>,
}

impl Trajectory {
    fn validate_records(&self) -> Result<(), String> {
        if matches!(
            self.episode.opponent_kind,
            Some(ExpandedOpponentKindV1::Current {})
        ) {
            ensure(
                self.schema == opponent_kind::CURRENT_TRAJECTORY_SCHEMA,
                "current opponent trajectory schema differs",
            )?;
            self.opponent_record
                .as_ref()
                .ok_or("missing current opponent record")?
                .validate_current_identity(
                    &self.config_sha256,
                    &self.optimizer_state_sha256,
                    self.inputs_enabled,
                )?;
        }
        let sampler = self.learner_sampler.as_deref();
        match (&self.search, &self.opponent_record) {
            (None, None) => validate_episode_records_with_learner_sampler_v1(
                &self.episode,
                &self.configuration_sha256,
                &self.decisions,
                &self.terminal,
                sampler,
            ),
            (Some(record), None) => record.validate(
                &self.episode,
                &self.configuration_sha256,
                &self.decisions,
                &self.terminal,
                sampler,
            ),
            (None, Some(record)) => record.validate(
                &self.episode,
                &self.configuration_sha256,
                &self.decisions,
                &self.terminal,
                sampler,
            ),
            (Some(_), Some(_)) => Err("two opponent records".into()),
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    schema: String,
    config_sha256: String,
    next_update: usize,
    optimizer_file: String,
    optimizer_sha256: String,
    trajectory_sha256: Vec<String>,
}

fn weights(public: &ProjectionSnapshot) -> Result<PublicInputWeightsV1, String> {
    PublicInputWeightsV1::new(floats(&public.object), floats(&public.state)).map_err(err)
}

fn validate_projection_mode(config: &Config, public: &ProjectionSnapshot) -> Result<(), String> {
    if !config.inputs_enabled || config.projection_mode == ProjectionMode::StateOnly {
        ensure(
            public
                .object
                .iter()
                .chain(&public.object_first)
                .chain(&public.object_second)
                .all(|v| f32::from_bits(*v) == 0.0),
            "disabled public cost projection acquired weights or moments",
        )?;
    }
    if !config.inputs_enabled {
        ensure(
            public
                .state
                .iter()
                .chain(&public.state_first)
                .chain(&public.state_second)
                .all(|v| f32::from_bits(*v) == 0.0),
            "disabled public state projection acquired weights or moments",
        )?;
    }
    Ok(())
}

/// CPU inference load only. Reading a CUDA-produced checkpoint creates no GPU
/// device and cannot advance either optimizer.
pub(crate) fn load_for_evaluation(
    config_pin: &PinnedFileV1,
    checkpoint_pin: &PinnedFileV1,
) -> Result<(PublicInputPlayPolicyV1, Value), String> {
    let config: Config = serde_json::from_slice(&read_pinned_bytes(config_pin)?).map_err(err)?;
    validate_entropy(&config)?;
    let checkpoint: Checkpoint =
        serde_json::from_slice(&read_pinned_bytes(checkpoint_pin)?).map_err(err)?;
    let config_hash = sha(&serde_json::to_vec(&config).map_err(err)?);
    ensure(
        checkpoint.schema == "mtg-kernel-public-input-checkpoint/v1"
            && checkpoint.config_sha256 == config_hash
            && checkpoint.optimizer_file == "optimizer.json"
            && checkpoint.next_update > 0
            && checkpoint.next_update <= config.updates.len(),
        "public evaluation checkpoint/config identity differs",
    )?;
    let optimizer_path = checkpoint_pin
        .path
        .parent()
        .ok_or("checkpoint has no parent")?
        .join("optimizer.json");
    let saved = read_pinned_bytes(&PinnedFileV1 {
        path: optimizer_path,
        sha256: checkpoint.optimizer_sha256.clone(),
    })?;
    let (legacy, public) = public_training::snapshot::decode(&saved).map_err(err)?;
    validate_projection_mode(&config, &public)?;
    let (mut base, initial) = initialize(&config.source)?;
    ensure(
        legacy.adam_step
            == initial.adam_step_v1()
                + checkpoint.next_update as u64 * adam_steps_per_update(&config)
            && public.adam_step == checkpoint.next_update as u64 * adam_steps_per_update(&config),
        "public evaluation ages differ",
    )?;
    base.replace_training_parameters_v3(&legacy.parameters)?;
    let base_model = base.actual_model_identity_v1();
    let weights_sha256 = sha(&serde_json::to_vec(&(
        crate::native_policy_value_net_v1::public_inputs_v1::ARCHITECTURE,
        &base_model.weights_sha256,
        &public.object,
        &public.state,
        config.inputs_enabled,
    ))
    .map_err(err)?);
    let mut identity = json!({"schema":"public-input-evaluation-model/v1",
        "architecture":crate::native_policy_value_net_v1::public_inputs_v1::ARCHITECTURE,
        "config_pin":config_pin,"checkpoint_pin":checkpoint_pin,"config_sha256":config_hash,
        "optimizer_sha256":checkpoint.optimizer_sha256,"weights_sha256":weights_sha256,
        "actual_base_model":base_model,"inputs_enabled":config.inputs_enabled,
        "legacy_adam_step":legacy.adam_step,"public_adam_step":public.adam_step});
    if config.projection_mode == ProjectionMode::StateOnly {
        identity["projection_mode"] = json!("state_only");
    }
    Ok((
        PublicInputPlayPolicyV1::new(base, weights(&public)?)?
            .with_inputs_enabled(config.inputs_enabled),
        identity,
    ))
}

fn collect(
    policy: &mut PublicInputPlayPolicyV1,
    episode: &ExpandedEpisodeV1,
    config_hash: &str,
    state_hash: &str,
    enabled: bool,
    audit_every: Option<u32>,
) -> Result<Trajectory, String> {
    let seat = match &episode.opponent_kind {
        Some(ExpandedOpponentKindV1::Current {}) => {
            opponent_kind::OpponentSeatV1::current(policy, config_hash, state_hash, enabled)?
        }
        Some(kind) => opponent_kind::load_seat(kind, episode)?,
        None => {
            let (net, identity) = load_expanded_inference_v1(
                episode
                    .opponent
                    .as_ref()
                    .ok_or("explicit opponent required")?,
            )?;
            ensure(
                net.feature_identity_v1().generation == FreshLineageGenerationV1::V4,
                "public collection requires V4 opponent",
            )?;
            let search = episode
                .opponent_search
                .as_ref()
                .map(|pin| search_opponent::SearchOpponentV1::load(pin, episode, &net, &identity))
                .transpose()?;
            opponent_kind::OpponentSeatV1::Net {
                net,
                identity,
                search,
            }
        }
    };
    collect_with_opponent(
        policy,
        episode,
        config_hash,
        state_hash,
        enabled,
        audit_every,
        seat,
    )
}

/// One game with an already loaded opponent seat: an ordinary V4 net, the
/// D3 wrapper around it, or an opt-in opponent kind. Split from `collect` so
/// fixture policies can drive it.
fn collect_with_opponent(
    policy: &mut PublicInputPlayPolicyV1,
    episode: &ExpandedEpisodeV1,
    config_hash: &str,
    state_hash: &str,
    enabled: bool,
    audit_every: Option<u32>,
    mut opponent: opponent_kind::OpponentSeatV1,
) -> Result<Trajectory, String> {
    use opponent_kind::OpponentSeatV1 as Seat;
    let configs = episode.configurations_for_public_collector_v1()?;
    ensure(
        match &opponent {
            Seat::Current { .. } => {
                matches!(
                    episode.opponent_kind,
                    Some(ExpandedOpponentKindV1::Current {})
                )
            }
            Seat::Net { search, .. } => {
                episode.opponent_kind.is_none()
                    && search.is_some() == episode.opponent_search.is_some()
            }
            Seat::PublicCheckpoint { .. } => matches!(
                episode.opponent_kind,
                Some(ExpandedOpponentKindV1::PublicCheckpoint { .. })
            ),
            Seat::Legacy { .. } => matches!(
                episode.opponent_kind,
                Some(ExpandedOpponentKindV1::Legacy { .. })
            ),
        },
        "opponent dispatch differs from its episode",
    )?;
    let mut session = episode_session_v1(episode, &configs)?;
    let seeds = paired_policy_seeds_v1(episode.seed);
    policy.reset_for_game_v1(seeds).map_err(err)?;
    match &mut opponent {
        Seat::Net { net, search, .. } => {
            net.reset_sampling_v1(seeds);
            if let Some(search) = search.as_mut() {
                search.reset_for_game(seeds, &episode.id)?;
            }
        }
        Seat::PublicCheckpoint { policy, .. } | Seat::Current { policy, .. } => {
            policy.reset_for_game_v1(seeds).map_err(err)?
        }
        Seat::Legacy { policy, .. } => policy.reset_for_game_v1(seeds).map_err(err)?,
    }
    let mut decisions = Vec::new();
    let mut auxiliary = Vec::new();
    loop {
        match session.current_response() {
            FastActorResponseV1::Terminal(terminal) => {
                let hashes = configs.each_ref().map(|c| hex(&c.mainboard_sha256_v1()));
                let schema = opponent.outer_schema();
                let (identity, search, opponent_record) = match opponent {
                    Seat::Current { identity, rows, .. } => (
                        None,
                        None,
                        Some(opponent_kind::OpponentRecordV1::new(
                            "current",
                            1 - episode.learner_seat,
                            identity,
                            rows,
                        )),
                    ),
                    Seat::Net {
                        identity, search, ..
                    } => (
                        Some(identity),
                        search.as_ref().map(|s| s.finish()).transpose()?,
                        None,
                    ),
                    Seat::PublicCheckpoint { identity, rows, .. } => (
                        None,
                        None,
                        Some(opponent_kind::OpponentRecordV1::new(
                            "public_checkpoint",
                            1 - episode.learner_seat,
                            identity,
                            rows,
                        )),
                    ),
                    Seat::Legacy { identity, rows, .. } => (
                        None,
                        None,
                        Some(opponent_kind::OpponentRecordV1::new(
                            "legacy",
                            1 - episode.learner_seat,
                            identity,
                            rows,
                        )),
                    ),
                };
                let trajectory = Trajectory {
                    schema: schema.into(),
                    config_sha256: config_hash.into(),
                    optimizer_state_sha256: state_hash.into(),
                    inputs_enabled: enabled,
                    episode: episode.clone(),
                    opponent: identity,
                    configuration_sha256: hashes,
                    decisions,
                    learner_sampler: None,
                    auxiliary,
                    terminal,
                    search,
                    opponent_record,
                };
                trajectory.validate_records()?;
                return Ok(trajectory);
            }
            FastActorResponseV1::Decision(d) => {
                ensure(
                    decisions.len() < episode.max_policy_steps as usize,
                    "public collection step limit",
                )?;
                let learner = seat(d.acting_player) == episode.learner_seat;
                let mut sampler_identity = None;
                let (selected, scores, tensor) = if learner {
                    let input = PairedBo1PolicyInputV1::new(&session, d);
                    let (selected, scores) = policy.select_with_scores(&input).map_err(err)?;
                    let (tensor, rows) = policy.captured()?;
                    auxiliary.push(Some(rows.clone()));
                    (selected, scores, TensorBitsV1::from_tensor(&tensor.common))
                } else {
                    match &mut opponent {
                        Seat::Net {
                            net,
                            search: Some(search),
                            ..
                        } => {
                            let (selected, scores, tensor) = search.select(net, &session, d)?;
                            if audit_every
                                .is_some_and(|n| search.decisions() % u64::from(n.max(1)) == 0)
                            {
                                search_opponent::audit_live_root(
                                    search, net, &session, d, selected,
                                )?;
                            }
                            auxiliary.push(None);
                            sampler_identity =
                                Some(search_opponent::SEARCH_SAMPLER_IDENTITY.to_owned());
                            (selected, scores, TensorBitsV1::from_tensor(&tensor.common))
                        }
                        Seat::Net {
                            net, search: None, ..
                        } => {
                            let (selected, scores, tensor) =
                                net.select_with_training_tensor_v4(&session)?;
                            auxiliary.push(None);
                            (selected, scores, TensorBitsV1::from_tensor(&tensor.common))
                        }
                        Seat::PublicCheckpoint { policy, rows, .. }
                        | Seat::Current { policy, rows, .. } => {
                            let input = PairedBo1PolicyInputV1::new(&session, d);
                            let (selected, scores) =
                                policy.select_with_scores(&input).map_err(err)?;
                            let (tensor, public_rows) = policy.captured()?;
                            auxiliary.push(Some(public_rows.clone()));
                            Seat::push_public_row(
                                rows,
                                &session,
                                d,
                                selected,
                                scores.logits.len(),
                            )?;
                            (selected, scores, TensorBitsV1::from_tensor(&tensor.common))
                        }
                        Seat::Legacy {
                            policy,
                            forced,
                            spell_adapter,
                            rows,
                            ..
                        } => {
                            let (selected, scores, tensor, identity) = Seat::legacy_decide(
                                policy,
                                *forced,
                                *spell_adapter,
                                rows,
                                &session,
                                d,
                            )?;
                            auxiliary.push(None);
                            sampler_identity = identity;
                            (selected, scores, tensor)
                        }
                    }
                };
                decisions.push(DecisionRecordV1 {
                    step: d.step,
                    physical_decision_id: d.physical_decision_id,
                    substep_index: d.substep_index,
                    substep_count: d.substep_count,
                    actor: seat(d.acting_player),
                    selected,
                    logits: bits(&scores.logits),
                    value: scores.value.to_bits(),
                    tensor,
                    sampler_identity: sampler_identity.or_else(|| {
                        decision_sampler_identity_v1(scores.logits.len()).map(str::to_owned)
                    }),
                    xgraph: None,
                });
                session.step(d.episode_id, d.step, selected).map_err(err)?;
            }
        }
    }
}

fn publish_bytes(directory: &Path, name: &str, bytes: &[u8]) -> Result<String, String> {
    ensure(
        bytes.len() as u64 <= MAX_FILE_BYTES,
        "public output size exceeds bound",
    )?;
    let parent = capture_existing_publication_parent_v1(directory).map_err(err)?;
    let receipt =
        publish_new_bytes_v1(&parent, format!(".{name}.stage"), name, bytes).map_err(err)?;
    Ok(hex(&receipt.sha256()))
}

/// The update's input from one trajectory: the learner's physical-decision
/// groups in order, each row with its tensor and public row. The learner
/// filter comes first, so no opponent row, record or auxiliary row enters.
type LearnerPublicGroupV1<'a> = Vec<(
    &'a DecisionRecordV1,
    NativeFlatDecisionTensorV4,
    &'a PublicFeatureRowsV1,
)>;

pub(super) fn learner_groups(
    trajectory: &Trajectory,
) -> Result<Vec<LearnerPublicGroupV1<'_>>, String> {
    let mut groups = Vec::new();
    let mut index = 0;
    while index < trajectory.decisions.len() {
        let first = &trajectory.decisions[index];
        let end = index + first.substep_count as usize;
        if first.actor == trajectory.episode.learner_seat {
            let mut group = Vec::new();
            for i in index..end {
                let row = &trajectory.decisions[i];
                let auxiliary = trajectory.auxiliary[i]
                    .as_ref()
                    .ok_or("missing learner public row")?;
                let tensor = NativeFlatDecisionTensorV4 {
                    common: row.tensor.tensor(),
                };
                group.push((row, tensor, auxiliary));
            }
            groups.push(group);
        }
        index = end;
    }
    Ok(groups)
}

/// All collectors use the current batch's parameters. Results are ordered by
/// the original schedule before publication and the single learning update.
#[allow(
    clippy::too_many_arguments,
    reason = "preserves the explicit numerical and collection input contract"
)]
fn collect_parallel(
    policy: &PublicInputPlayPolicyV1,
    episodes: &[ExpandedEpisodeV1],
    config_hash: &str,
    state_hash: &str,
    enabled: bool,
    audit_every: Option<u32>,
    workers: usize,
    fork_seconds: &mut f64,
) -> Result<Vec<Trajectory>, String> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let fork_started = std::time::Instant::now();
    let policies = (0..workers.min(episodes.len()))
        .map(|_| policy.fork_for_collection())
        .collect::<Result<Vec<_>, _>>()?;
    *fork_seconds = fork_started.elapsed().as_secs_f64();
    let mut results = std::thread::scope(|scope| -> Result<Vec<(usize, Trajectory)>, String> {
        let mut handles = Vec::new();
        for (worker, mut policy) in policies.into_iter().enumerate() {
            let next = &next;
            handles.push(
                std::thread::Builder::new()
                    .name(format!("public-collector-{worker}"))
                    .stack_size(16 * 1024 * 1024)
                    .spawn_scoped(
                        scope,
                        move || -> Result<Vec<(usize, Trajectory)>, String> {
                            let mut completed = Vec::new();
                            loop {
                                let index = next.fetch_add(1, Ordering::Relaxed);
                                let Some(episode) = episodes.get(index) else {
                                    break;
                                };
                                eprintln!(
                                    "public collector {worker}: episode {index} {}",
                                    episode.id
                                );
                                completed.push((
                                    index,
                                    collect(
                                        &mut policy,
                                        episode,
                                        config_hash,
                                        state_hash,
                                        enabled,
                                        audit_every,
                                    )?,
                                ));
                            }
                            Ok(completed)
                        },
                    )
                    .map_err(err)?,
            );
        }
        let mut results = Vec::new();
        // Join every worker before returning an error. No collector survives
        // into an optimizer update or starts a speculative next batch.
        let mut failure = None;
        for handle in handles {
            match handle.join() {
                Ok(Ok(mut rows)) => results.append(&mut rows),
                Ok(Err(error)) => {
                    failure.get_or_insert(error);
                }
                Err(_) => {
                    failure.get_or_insert("public collector panicked".into());
                }
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        Ok(results)
    })?;
    results.sort_by_key(|(index, _)| *index);
    ensure(
        results.len() == episodes.len()
            && results
                .iter()
                .enumerate()
                .all(|(i, (index, _))| i == *index),
        "parallel public collection lost or duplicated an episode",
    )?;
    Ok(results
        .into_iter()
        .map(|(_, trajectory)| trajectory)
        .collect())
}

/// Applies `task` to every item on up to `workers` scoped threads and returns
/// the results in item order. Every thread joins before this returns, and the
/// first failure by item index wins, so the outcome never depends on timing.
/// One worker, or one item, runs inline on the calling thread.
pub(super) fn ordered_parallel_map<'a, T: Sync, R: Send>(
    items: &'a [T],
    workers: usize,
    task: impl Fn(usize, &'a T) -> Result<R, String> + Sync,
) -> Result<Vec<R>, String> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let workers = workers.min(items.len());
    if workers <= 1 {
        return items
            .iter()
            .enumerate()
            .map(|(index, item)| task(index, item))
            .collect();
    }
    let next = AtomicUsize::new(0);
    let mut results = std::thread::scope(|scope| -> Result<Vec<_>, String> {
        let mut handles = Vec::new();
        for worker in 0..workers {
            let (next, task) = (&next, &task);
            handles.push(
                std::thread::Builder::new()
                    .name(format!("public-post-{worker}"))
                    .stack_size(16 * 1024 * 1024)
                    .spawn_scoped(scope, move || {
                        let mut completed = Vec::new();
                        loop {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            let Some(item) = items.get(index) else {
                                break;
                            };
                            completed.push((index, task(index, item)));
                        }
                        completed
                    })
                    .map_err(err)?,
            );
        }
        let mut results = Vec::new();
        let mut panicked = false;
        for handle in handles {
            match handle.join() {
                Ok(mut rows) => results.append(&mut rows),
                Err(_) => panicked = true,
            }
        }
        ensure(!panicked, "public post-collection worker panicked")?;
        Ok(results)
    })?;
    results.sort_by_key(|(index, _)| *index);
    ensure(
        results.len() == items.len()
            && results
                .iter()
                .enumerate()
                .all(|(i, (index, _))| i == *index),
        "parallel public post-collection lost or duplicated an item",
    )?;
    results.into_iter().map(|(_, result)| result).collect()
}

pub fn run(command: Command) -> Result<Value, String> {
    let config = &command.config;
    validate_entropy(config)?;
    let execution_gpu_ordinal = command.execution_gpu_ordinal.unwrap_or(config.gpu_ordinal);
    ensure(
        execution_gpu_ordinal < 16,
        "execution GPU ordinal outside bounds",
    )?;
    ensure(
        (1..=64).contains(&command.collector_workers),
        "public collector count outside bounds",
    )?;
    ensure(
        // Three complete nine-deck cycles take 486 updates. Keep a finite
        // 512-update ceiling without changing config serialization or resume.
        !config.updates.is_empty() && config.updates.len() <= 512,
        "public update count outside bounds",
    )?;
    ensure(
        config.learning_rate.to_bits() == 0.0001f32.to_bits()
            && config.value_coefficient.to_bits() == 0.5f32.to_bits()
            && config.gamma.to_bits() == 1f32.to_bits()
            && config.lambda.to_bits() == 0.9f32.to_bits(),
        "public learning uses fixed g115 GAE/loss scalars",
    )?;
    ensure(
        config.gpu_ordinal == 1 && (1..=512).contains(&config.max_chunk_substeps),
        "public GPU or chunk bound differs",
    )?;
    let mut ids = BTreeSet::new();
    for episodes in &config.updates {
        ensure(
            !episodes.is_empty() && episodes.len() <= 64,
            "public episode batch outside bounds",
        )?;
        for episode in episodes {
            episode.configurations_for_public_collector_v1()?;
            ensure(
                (episode.opponent.is_some() || episode.opponent_kind.is_some())
                    && ids.insert(episode.id.clone()),
                "missing opponent or duplicate episode",
            )?;
        }
    }
    let config_hash = sha(&serde_json::to_vec(config).map_err(err)?);
    let (base, state) = initialize(&config.source)?;
    ensure(
        base.feature_identity_v1().generation == FreshLineageGenerationV1::V4,
        "public initial source must be V4",
    )?;
    let initial_step = state.adam_step_v1();
    let (mut legacy, mut public, first_update) = if let Some(pin) = &command.resume {
        let checkpoint: Checkpoint =
            serde_json::from_slice(&read_pinned_bytes(pin)?).map_err(err)?;
        ensure(
            checkpoint.schema == "mtg-kernel-public-input-checkpoint/v1"
                && checkpoint.config_sha256 == config_hash
                && checkpoint.optimizer_file == "optimizer.json",
            "public resume identity differs",
        )?;
        let path = pin
            .path
            .parent()
            .ok_or("resume path has no parent")?
            .join("optimizer.json");
        let saved = read_pinned_bytes(&PinnedFileV1 {
            path,
            sha256: checkpoint.optimizer_sha256,
        })?;
        let (legacy, public) = public_training::snapshot::decode(&saved).map_err(err)?;
        ensure(
            legacy.adam_step
                == initial_step + checkpoint.next_update as u64 * adam_steps_per_update(config)
                && public.adam_step
                    == checkpoint.next_update as u64 * adam_steps_per_update(config),
            "resume optimizer ages differ",
        )?;
        (legacy, public, checkpoint.next_update)
    } else {
        (
            state.snapshot_v1().map_err(err)?,
            ProjectionSnapshot::zero(),
            0,
        )
    };
    let last = command.stop_after.unwrap_or(config.updates.len());
    validate_projection_mode(config, &public)?;
    ensure(
        first_update < last && last <= config.updates.len(),
        "invalid public start/stop iteration",
    )?;
    let mut policy = PublicInputPlayPolicyV1::new(base, weights(&public)?)?
        .with_inputs_enabled(config.inputs_enabled);
    policy.install(&legacy.parameters, weights(&public)?)?;
    let mut device = PublicDeviceTrainState::import(
        &legacy,
        &public,
        &burn_cuda::CudaDevice::new(execution_gpu_ordinal),
    )
    .map_err(err)?;
    fs::create_dir(&command.output_directory).map_err(err)?;
    publish_json(&command.output_directory, "config.json", config)?;
    search_opponent::reset_audit_counts();
    if let Some(receipt) = search_opponent::run_receipt(config, &config_hash, first_update..last)? {
        publish_json(
            &command.output_directory,
            "search-opponent-receipt.json",
            &receipt,
        )?;
    }
    if let Some(receipt) = opponent_kind::run_receipt(config, &config_hash)? {
        publish_json(
            &command.output_directory,
            "opponent-kinds-receipt.json",
            &receipt,
        )?;
    }
    let mut receipts = Vec::new();
    for update in first_update..last {
        let started = std::time::Instant::now();
        // Observational host wall times only. CUDA work may finish at a later
        // synchronization boundary, so these are not GPU kernel timings.
        // This map never enters the config, trajectory, optimizer or checkpoint.
        let mut stage_seconds = std::collections::BTreeMap::new();
        let directory = command.output_directory.join(format!("{update:04}"));
        fs::create_dir(&directory).map_err(err)?;
        let before_bytes = public_training::snapshot::encode(&legacy, &public).map_err(err)?;
        let before = sha(&before_bytes);
        stage_seconds.insert("prepare_and_before_state", started.elapsed().as_secs_f64());
        let mut trajectories = Vec::new();
        let mut trajectory_hashes = Vec::new();
        let mut fork_seconds = 0.0;
        let mut rollout_seconds = 0.0;
        let mut trajectory_publish_seconds = 0.0;
        if command.collector_workers > 1 {
            let collection_started = std::time::Instant::now();
            trajectories = collect_parallel(
                &policy,
                &config.updates[update],
                &config_hash,
                &before,
                config.inputs_enabled,
                command.search_boundary_audit_every,
                command.collector_workers,
                &mut fork_seconds,
            )
            .map_err(|e| search_opponent::publish_failure(&directory, e))?;
            rollout_seconds = collection_started.elapsed().as_secs_f64() - fork_seconds;
            let publish_started = std::time::Instant::now();
            // Distinct names in one directory; hashes keep schedule order.
            trajectory_hashes = ordered_parallel_map(
                &trajectories,
                command.collector_workers,
                |index, trajectory| {
                    Ok(
                        publish_json(&directory, &format!("episode-{index:03}.json"), trajectory)?
                            .sha256,
                    )
                },
            )?;
            trajectory_publish_seconds = publish_started.elapsed().as_secs_f64();
        } else {
            for (index, episode) in config.updates[update].iter().enumerate() {
                let collection_started = std::time::Instant::now();
                eprintln!(
                    "public update {update}: collect {}/{} {}",
                    index + 1,
                    config.updates[update].len(),
                    episode.id
                );
                let trajectory = collect(
                    &mut policy,
                    episode,
                    &config_hash,
                    &before,
                    config.inputs_enabled,
                    command.search_boundary_audit_every,
                )
                .map_err(|e| search_opponent::publish_failure(&directory, e))?;
                rollout_seconds += collection_started.elapsed().as_secs_f64();
                let publish_started = std::time::Instant::now();
                trajectory_hashes.push(
                    publish_json(&directory, &format!("episode-{index:03}.json"), &trajectory)?
                        .sha256,
                );
                trajectories.push(trajectory);
                trajectory_publish_seconds += publish_started.elapsed().as_secs_f64();
            }
        }
        let collection_seconds = started.elapsed().as_secs_f64();
        stage_seconds.insert("collector_forks", fork_seconds);
        stage_seconds.insert("rollout_and_join", rollout_seconds);
        stage_seconds.insert("trajectory_publication", trajectory_publish_seconds);
        let replay_started = std::time::Instant::now();
        let mut records: Vec<
            Vec<(
                &DecisionRecordV1,
                NativeFlatDecisionTensorV4,
                &PublicFeatureRowsV1,
            )>,
        > = Vec::new();
        let mut raw_advantages = Vec::new();
        let mut value_targets = Vec::new();
        // The learner itself replays every trajectory; only the checks run
        // concurrently. Groups, advantages and targets keep schedule order.
        let replayed =
            ordered_parallel_map(&trajectories, command.collector_workers, |_, trajectory| {
                let groups = learner_groups(trajectory)?;
                for group in &groups {
                    for (row, tensor, auxiliary) in group {
                        let output = policy.replay(tensor, auxiliary)?;
                        ensure(
                            bits(&output.logits) == row.logits
                                && output.value.to_bits() == row.value,
                            "public rollout replay differs from current learner",
                        )?;
                    }
                }
                Ok(groups)
            })?;
        for (trajectory, groups) in trajectories.iter().zip(replayed) {
            let group_start = records.len();
            records.extend(groups);
            ensure(
                records.len() > group_start,
                "episode has no learner physical decisions",
            )?;
            let values: Vec<_> = records[group_start..]
                .iter()
                .enumerate()
                .map(|(i, g)| {
                    (
                        f32::from_bits(g[0].0.value),
                        group_start + i == records.len() - 1,
                    )
                })
                .collect();
            let targets = gae_episode_advantages_v1(
                &values,
                trajectory.terminal.terminal_reward[trajectory.episode.learner_seat as usize]
                    as f32,
                config.gamma,
                config.lambda,
            )?;
            for (advantage, target) in targets {
                raw_advantages.push(advantage);
                value_targets.push(target);
            }
        }
        let (advantages, statistics) = normalize_advantages_v1(&raw_advantages, 1e-6)?;
        let steps: Vec<Vec<_>> = records
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|(row, tensor, auxiliary)| PublicTrainingStep {
                        view: encoded_decision_view_v4(tensor),
                        auxiliary,
                        selected: row.selected as usize,
                        expected_logits: &row.logits,
                        expected_value: row.value,
                    })
                    .collect()
            })
            .collect();
        let groups: Vec<_> = steps
            .iter()
            .map(|substeps| PublicTrainingGroup { substeps })
            .collect();
        stage_seconds.insert(
            "replay_targets_and_grouping",
            replay_started.elapsed().as_secs_f64(),
        );
        let update_started = std::time::Instant::now();
        let mut ppo_statistics = None;
        if let Some(ppo) = &config.ppo {
            let behavior_joint = steps
                .iter()
                .map(|substeps| {
                    behavior_joint_log_probability(
                        &substeps
                            .iter()
                            .map(|step| (step.expected_logits, step.selected))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let partitions: Vec<_> = (0..ppo.epochs)
                .map(|epoch| {
                    ppo_minibatches(
                        groups.len(),
                        ppo.minibatches,
                        ppo.shuffle_seed,
                        update,
                        epoch,
                    )
                })
                .collect();
            let ratios = device
                .update_groups_ppo(
                    &groups,
                    &value_targets,
                    &advantages,
                    &behavior_joint,
                    &partitions,
                    ppo.clip,
                    config.learning_rate,
                    config.value_coefficient,
                    config.inputs_enabled,
                    config.projection_mode == ProjectionMode::All,
                    config.max_chunk_substeps,
                )
                .map_err(err)?;
            ppo_statistics = Some(ppo_ratio_statistics(&ratios, ppo.clip, groups.len())?);
        } else {
            device
                .update_groups(
                    &groups,
                    &value_targets,
                    &advantages,
                    config.learning_rate,
                    config.value_coefficient,
                    config.entropy_coefficient,
                    config.inputs_enabled,
                    config.projection_mode == ProjectionMode::All,
                    config.max_chunk_substeps,
                )
                .map_err(err)?;
        }
        stage_seconds.insert("device_update_call", update_started.elapsed().as_secs_f64());
        let snapshot_started = std::time::Instant::now();
        (legacy, public) = device.snapshot().map_err(err)?;
        stage_seconds.insert(
            "device_snapshot_call",
            snapshot_started.elapsed().as_secs_f64(),
        );
        let install_started = std::time::Instant::now();
        validate_projection_mode(config, &public)?;
        ensure(
            legacy.adam_step == initial_step + (update as u64 + 1) * adam_steps_per_update(config)
                && public.adam_step == (update as u64 + 1) * adam_steps_per_update(config),
            "updated optimizer ages differ",
        )?;
        if !config.inputs_enabled {
            ensure(
                public
                    .object
                    .iter()
                    .chain(&public.state)
                    .chain(&public.object_first)
                    .chain(&public.object_second)
                    .chain(&public.state_first)
                    .chain(&public.state_second)
                    .all(|v| f32::from_bits(*v) == 0.0),
                "zero-input control acquired public weights or moments",
            )?;
        }
        policy.install(&legacy.parameters, weights(&public)?)?;
        stage_seconds.insert(
            "validate_and_install",
            install_started.elapsed().as_secs_f64(),
        );
        let encode_started = std::time::Instant::now();
        let optimizer = public_training::snapshot::encode(&legacy, &public).map_err(err)?;
        stage_seconds.insert("optimizer_encoding", encode_started.elapsed().as_secs_f64());
        let publish_started = std::time::Instant::now();
        let optimizer_hash = publish_bytes(&directory, "optimizer.json", &optimizer)?;
        stage_seconds.insert(
            "optimizer_publication",
            publish_started.elapsed().as_secs_f64(),
        );
        let checkpoint_started = std::time::Instant::now();
        let checkpoint = Checkpoint {
            schema: "mtg-kernel-public-input-checkpoint/v1".into(),
            config_sha256: config_hash.clone(),
            next_update: update + 1,
            optimizer_file: "optimizer.json".into(),
            optimizer_sha256: optimizer_hash.clone(),
            trajectory_sha256: trajectory_hashes,
        };
        publish_json(&directory, "checkpoint.json", &checkpoint)?;
        stage_seconds.insert(
            "checkpoint_publication",
            checkpoint_started.elapsed().as_secs_f64(),
        );
        let receipt = json!({"update":update,"execution_gpu_ordinal":execution_gpu_ordinal,"collector_workers":command.collector_workers,"episodes":trajectories.len(),"natural_games":trajectories.len(),"learner_groups":groups.len(),"learner_substeps":steps.iter().map(Vec::len).sum::<usize>(),
            "physical_decisions":trajectories.iter().map(|t|t.terminal.physical_decision_count).sum::<u64>(),"before_state_sha256":before,"after_state_sha256":optimizer_hash,
            "legacy_adam_step":legacy.adam_step,"public_adam_step":public.adam_step,"advantage_statistics":statistics,"collection_seconds":collection_seconds,"seconds":started.elapsed().as_secs_f64(),
            "stage_seconds":stage_seconds,"stage_timing_semantics":"host_wall/v1; CUDA calls may synchronize later; receipt publication excluded"});
        let mut receipt = receipt;
        if let Some(statistics) = ppo_statistics {
            receipt["ppo_statistics"] = statistics;
        }
        publish_json(&directory, "receipt.json", &receipt)?;
        receipts.push(receipt);
    }
    let result = json!({"schema":"mtg-kernel-public-input-run/v1","execution_gpu_ordinal":execution_gpu_ordinal,"collector_workers":command.collector_workers,"config_sha256":config_hash,"first_update":first_update,"next_update":last,"receipts":receipts,
        "non_claim":"Bounded local continuation only; no evaluation, promotion or human-strength claim."});
    if let Some(every) = command.search_boundary_audit_every {
        publish_json(
            &command.output_directory,
            "search-opponent-audit.json",
            &search_opponent::audit_report(every)?,
        )?;
    }
    publish_json(&command.output_directory, "completion.json", &result)?;
    Ok(result)
}
