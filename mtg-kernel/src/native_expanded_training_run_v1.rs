//! Resumable training with CPU V3 collection and an explicit update backend.
//! This successor owns its checkpoints; it does not reinterpret legacy Stores.

use crate::durable_publication_v1::{capture_existing_publication_parent_v1, publish_new_bytes_v1};
use crate::expanded_deck_training_v1::cache_diagnostics_v1;
use crate::expanded_deck_training_v1::e_supported_teacher_v1::{
    continuation_identity as e_supported_continuation_identity_v1, ESupportedSlotV1,
    ESupportedTeacherOptionsV1,
};
use crate::expanded_deck_training_v1::ex1_collect_v1::{
    Ex1CollectOptionsV1, W5CollectOptionsV1, EX1_BUDGET_V1,
};
use crate::expanded_deck_training_v1::ex1_update_v1::{
    continuation_identity as ex1_continuation_identity_v1, Ex1UpdateOptionsV1, W5UpdateOptionsV1,
};
use crate::expanded_deck_training_v1::loaded_source_profile_v1::{scoped_v1, LoadRoleV1};
use crate::expanded_deck_training_v1::no_state_digest_v1::is_converted_source_v1;
use crate::expanded_deck_training_v1::search_targets_v1::{
    continuation_identity as search_targets_continuation_identity_v1, SearchTargetsOpponentV1,
    SearchTargetsOptionsV1,
};
use crate::expanded_deck_training_v1::soft_q_teacher_v1::{
    continuation_identity as soft_q_continuation_identity_v1, SoftQArmV1, SoftQTeacherOptionsV1,
};
use crate::expanded_deck_training_v1::verified_bytes_cache_v1;
use crate::expanded_deck_training_v1::{
    execute_collect_with_carried_v1, execute_update_with_carried_v1, line_b_frozen_sha256_v1,
    load_fixed_roster_opponent_contract_v1, load_initial_for_run_v1, take_collection_fields_v1,
    CarriedLearnerV1, CollectionSamplerV1, CollectionTrajectoryFieldsV1, ExpandedEpisodeV1,
    ExpandedInferenceIdentityV1, ExpandedLossSelectionV1, ExpandedModelSourceV1,
    ExpandedTrainingCommandV1, ExpandedUpdateBackendV1, LineBUpdateOptionsV1,
    PendingCarriedLearnerV1, PinnedFileV1, UpdateBackwardExecutionV1,
    DEFAULT_MAX_PREPARED_TENSOR_MEBIBYTES, DEFAULT_MAX_TRAJECTORY_BATCH_MEBIBYTES,
};
use crate::native_flat_tensorizer_v3::{FEATURE_CONTRACT_DIGEST_V3, FEATURE_ENCODING_DIGEST_V3};
use crate::native_policy_train_step_v1::card_projection_e1::CardSemanticsV1;
use crate::sideboard::RegisteredDeckV1;
use crate::training_math_v1::TrainingMathV1;
use crate::w5_xact_v1::W5_XACT_VERSION_V1;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const SCHEMA: &str = "mtg-kernel-native-expanded-training-run/v1";
const SMALL_CAP: u64 = 16 * 1024 * 1024;
const ARTIFACT_CAP: u64 = 512 * 1024 * 1024;

/// How a run's process rereads files it already verified (`verified_reads`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VerifiedReadsV1 {
    /// Every read reads the file in full (the default; never serialized).
    #[default]
    Reread,
    /// Resident reads (`verified_bytes_cache_v1`).
    Resident,
}

impl VerifiedReadsV1 {
    /// The serde skip predicate: absence and an explicit `"reread"` share bytes.
    pub fn is_reread(&self) -> bool {
        matches!(self, Self::Reread)
    }
}

fn default_collection_workers() -> usize {
    1
}

fn is_serial_collection(workers: &usize) -> bool {
    *workers == 1
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedExpandedOpponentV1 {
    pub id: String,
    pub source: ExpandedModelSourceV1,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ExpandedOpponentAssignmentV1 {
    Current,
    Initial,
    Fixed { id: String },
    CompletedIteration { index: usize },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduledExpandedEpisodeV1 {
    pub episode: ExpandedEpisodeV1,
    pub opponent: ExpandedOpponentAssignmentV1,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpandedRunIterationV1 {
    pub episodes: Vec<ScheduledExpandedEpisodeV1>,
}

/// Frozen E supported-choice teacher for every update of a run
/// (`e_supported_update`). `slots[i]` is update i's schedule; an empty entry is
/// a declared ordinary update that still preserves the E continuation identity.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ESupportedRunOptionsV1 {
    pub teacher: ExpandedModelSourceV1,
    pub treatment: bool,
    pub prior_deck_indices: Vec<usize>,
    pub selection_transition_cap: u64,
    pub slots: Vec<Vec<ESupportedSlotV1>>,
}

impl ESupportedRunOptionsV1 {
    fn teacher_options_v1(&self, index: usize) -> ESupportedTeacherOptionsV1 {
        ESupportedTeacherOptionsV1 {
            teacher: self.teacher.clone(),
            treatment: self.treatment,
            slots: self.slots[index].clone(),
            prior_deck_indices: self.prior_deck_indices.clone(),
            selection_transition_cap: self.selection_transition_cap,
        }
    }
}

/// SQ1 soft rollout-Q teaching for every update of a run (collab
/// LANES/soft-q-teaching-20261018): every episode of update i is a slot, its
/// case `{case_namespace}/u{i:06}/slot{j}`, keyed without the arm so paired
/// arms share worlds and streams.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SoftQRunOptionsV1 {
    pub arm: SoftQArmV1,
    pub case_namespace: String,
    pub prior_deck_indices: Vec<usize>,
    pub teacher_workers: usize,
    /// Engineering check only: the teacher runs, no target is applied.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub engineering_zero_treatment: bool,
}

impl SoftQRunOptionsV1 {
    fn teacher_options_v1(&self, index: usize) -> SoftQTeacherOptionsV1 {
        SoftQTeacherOptionsV1 {
            arm: self.arm,
            case_prefix: format!("{}/u{index:06}", self.case_namespace),
            prior_deck_indices: self.prior_deck_indices.clone(),
            teacher_workers: self.teacher_workers,
            engineering_zero_treatment: self.engineering_zero_treatment,
        }
    }
}

/// EX1 (collab LANES/spy-primary-direction-20261028/EX1-DESIGN-DRAFT.md v3.3):
/// RT1 with the collection hook at every learner decision and the EX1 update
/// (forward-KL rows of this update's own episodes in the same Adam step).
/// Every constant of the target, placement, burst and row cap is frozen in
/// the engine; the run chooses only its id, the dose and the cap.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ex1RunOptionsV1 {
    pub run: String,
    /// The global update index of this config's first iteration.
    pub update_offset: u64,
    pub coefficient: f64,
    #[serde(default)]
    pub cap: crate::expanded_deck_training_v1::search_targets_v1::SearchTargetCapV1,
    /// W5's `w5-xact-v1` recipe (collab LANES/lead/W5-DESIGN.md v1.3 section
    /// 3) at the run's frozen budget B; omitted for EX1, so every EX1 config
    /// and run identity is unchanged. `run` is the chain id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w5: Option<W5RunOptionsV1>,
}

/// W5's run options: the frozen search budget B (Stage 0b) and the search's
/// exact key memo limit in MiB (default 512; 0 turns it off).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct W5RunOptionsV1 {
    pub budget: u64,
    #[serde(default = "default_w5_key_memo_mib")]
    pub key_memo_mib: u64,
}

fn default_w5_key_memo_mib() -> u64 {
    crate::w5_xact_v1::W5_KEY_MEMO_MIB_DEFAULT_V1
}

impl Ex1RunOptionsV1 {
    fn collect_options_v1(&self, index: usize) -> Ex1CollectOptionsV1 {
        Ex1CollectOptionsV1 {
            run: self.run.clone(),
            update: self.update_offset + index as u64,
            budget: self.w5.as_ref().map_or(EX1_BUDGET_V1, |w5| w5.budget),
            w5: self.w5.as_ref().map(|w5| W5CollectOptionsV1 {
                recipe: W5_XACT_VERSION_V1.into(),
                key_memo_mib: w5.key_memo_mib,
                capture_0b: None,
            }),
        }
    }

    fn update_options_v1(&self, index: usize, collection: PinnedFileV1) -> Ex1UpdateOptionsV1 {
        Ex1UpdateOptionsV1 {
            run: self.run.clone(),
            update: self.update_offset + index as u64,
            coefficient: self.coefficient,
            cap: self.cap,
            collection,
            w5: self.w5.as_ref().map(|w5| W5UpdateOptionsV1 {
                recipe: W5_XACT_VERSION_V1.into(),
                budget: w5.budget,
                key_memo_mib: w5.key_memo_mib,
            }),
        }
    }
}

/// W5's chain-only CPU ledger (collab LANES/lead/W5-DESIGN.md v1.3 section
/// 2.1). The guarded launcher (E10) owns the chain's cgroups and writes the
/// source file `source` (schema `w5-chain-ledger-source/v1`):
///
/// - `closed_usec`: the closed total of every earlier cgroup instance of the
///   chain (pauses, resumes, restarts, the stage transition);
/// - `cpu_stat`: the live instance's `cpu.stat`, whose `usage_usec` line the
///   driver reads (it sums every process of the chain, never the filler);
/// - `instance`: the live instance's ordinal;
/// - `stop_at_usec` (optional): the driver stops cleanly after the first
///   update whose ledger value reaches it (resume to R_i).
///
/// At every update boundary the driver re-reads the source and records
/// `closed_usec + usage_usec` in the iteration receipt as `chain_ledger`,
/// beside the wall clock. The ledger is telemetry: it never enters a train
/// state, a command or a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChainLedgerOptionsV1 {
    pub source: PathBuf,
}

pub const CHAIN_LEDGER_SOURCE_SCHEMA_V1: &str = "w5-chain-ledger-source/v1";

/// One update boundary's ledger reading and the source's stop value.
#[derive(Clone, Debug, PartialEq)]
pub struct ChainLedgerReadingV1 {
    pub record: Value,
    pub usec: u64,
    pub stop_at_usec: Option<u64>,
}

impl ChainLedgerOptionsV1 {
    fn source_v1(&self) -> Result<Value, String> {
        let source = read_json(&self.source, SMALL_CAP)?;
        check(
            source["schema"] == CHAIN_LEDGER_SOURCE_SCHEMA_V1,
            "chain ledger source has another schema",
        )?;
        Ok(source)
    }

    /// The source's stop value, read without the live counter.
    pub fn stop_at_usec_v1(&self) -> Result<Option<u64>, String> {
        let source = self.source_v1()?;
        match source.get("stop_at_usec") {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_u64()
                .map(Some)
                .ok_or_else(|| "chain ledger stop_at_usec is not an integer".into()),
        }
    }

    pub fn read_v1(&self) -> Result<ChainLedgerReadingV1, String> {
        let source = self.source_v1()?;
        let closed = source["closed_usec"]
            .as_u64()
            .ok_or("chain ledger source lacks closed_usec")?;
        let instance = source["instance"]
            .as_u64()
            .ok_or("chain ledger source lacks instance")?;
        let stop_at_usec = match source.get("stop_at_usec") {
            None | Some(Value::Null) => None,
            Some(value) => Some(
                value
                    .as_u64()
                    .ok_or("chain ledger stop_at_usec is not an integer")?,
            ),
        };
        let stat_path = PathBuf::from(
            source["cpu_stat"]
                .as_str()
                .ok_or("chain ledger source lacks cpu_stat")?,
        );
        let stat = fs::read_to_string(&stat_path)
            .map_err(|e| format!("chain ledger cpu.stat {}: {e}", stat_path.display()))?;
        let live = stat
            .lines()
            .find_map(|line| line.strip_prefix("usage_usec "))
            .and_then(|value| value.trim().parse::<u64>().ok())
            .ok_or("chain ledger cpu.stat lacks usage_usec")?;
        let usec = closed.checked_add(live).ok_or("chain ledger overflows")?;
        let unix_seconds = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(err)?
            .as_secs_f64();
        Ok(ChainLedgerReadingV1 {
            record: json!({"schema":"w5-chain-ledger/v1","usec":usec,"closed_usec":closed,
                "live_usec":live,"instance":instance,"unix_seconds":unix_seconds,
                "chain":source.get("chain").cloned().unwrap_or(Value::Null)}),
            usec,
            stop_at_usec,
        })
    }
}

/// TP1 Stage B searched-game targets (collab LANES/teacher-price-20261019,
/// STAGE-B.md). Before update `index`, the run waits for the lane
/// orchestrator's packet `{packets_directory}/u{update_offset + index:06}.json`
/// (built from this update's start checkpoint), pins it and trains on it.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchTargetsRunOptionsV1 {
    pub packets_directory: PathBuf,
    pub bank_spec: PinnedFileV1,
    pub opponents: Vec<SearchTargetsOpponentV1>,
    pub coefficient: f64,
    pub denominator: usize,
    pub run: String,
    pub arm: String,
    pub seed: u64,
    pub update_offset: usize,
    pub wait_seconds: u64,
    /// The search allocation every searched game must record (E4).
    pub allocation: Value,
    /// STAGE-B2.md: the target family and the per-update cap (defaults:
    /// Stage B's kept set, no cap).
    #[serde(default)]
    pub target: crate::expanded_deck_training_v1::search_targets_v1::SearchTargetKindV1,
    #[serde(default)]
    pub cap: crate::expanded_deck_training_v1::search_targets_v1::SearchTargetCapV1,
}

impl SearchTargetsRunOptionsV1 {
    fn packet_path_v1(&self, index: usize) -> PathBuf {
        self.packets_directory
            .join(format!("u{:06}.json", self.update_offset + index))
    }

    fn options_v1(&self, index: usize, packet: PinnedFileV1) -> SearchTargetsOptionsV1 {
        SearchTargetsOptionsV1 {
            packet,
            bank_spec: self.bank_spec.clone(),
            opponents: self.opponents.clone(),
            coefficient: self.coefficient,
            denominator: self.denominator,
            allocation: self.allocation.clone(),
            expected: json!({"run":self.run,"arm":self.arm,"seed":self.seed,
                "update":self.update_offset + index,"allocation":self.allocation}),
            target: self.target,
            cap: self.cap,
        }
    }

    /// Waits for the packet (one-second polls, `STOP` in the packets
    /// directory or the timeout ends the wait with an error) and pins it.
    fn wait_for_packet_v1(&self, index: usize) -> Result<PinnedFileV1, String> {
        let path = self.packet_path_v1(index);
        let started = Instant::now();
        loop {
            check(
                !self.packets_directory.join("STOP").exists(),
                "search-target packet wait stopped",
            )?;
            if path.exists() {
                return pin(&path);
            }
            check(
                started.elapsed().as_secs() < self.wait_seconds,
                "search-target packet did not arrive in time",
            )?;
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeExpandedTrainingRunV1 {
    pub schema: String,
    pub initial_source: ExpandedModelSourceV1,
    pub opponents: Vec<NamedExpandedOpponentV1>,
    pub iterations: Vec<ExpandedRunIterationV1>,
    pub learning_rate: f32,
    pub value_coefficient: f32,
    #[serde(default, skip_serializing_if = "ExpandedUpdateBackendV1::is_cpu")]
    pub update_backend: ExpandedUpdateBackendV1,
    /// Config-driven; absent means `auto` (checkpoint containers where the
    /// writer's scope gate admits the checkpoint, v1 JSON otherwise), and
    /// `auto` is never serialized, so every existing config keeps its wire
    /// bytes and its run identity. An explicit `"v1"` (always JSON) or `"v2"`
    /// (always the container; refused outside the gate) is serialized. See
    /// `checkpoint_container_v1` and design 4.2.
    #[serde(
        default,
        skip_serializing_if = "crate::expanded_deck_training_v1::CheckpointRecordFormatV1::is_auto"
    )]
    pub record_format: crate::expanded_deck_training_v1::CheckpointRecordFormatV1,
    /// Config-driven; absent means none (plain records), and none is never
    /// serialized, so every existing config keeps its wire bytes and its run
    /// identity. `"zstd1"` publishes every trajectory and checkpoint as one
    /// zstd frame of its exact bytes (`record_envelope_v1`): the same states
    /// and parses, about five times fewer bytes written per update. Parallel
    /// collection and prepared CPU updates of ordinary runs only.
    #[serde(
        default,
        skip_serializing_if = "crate::expanded_deck_training_v1::RecordEnvelopeV1::is_none"
    )]
    pub record_envelope: crate::expanded_deck_training_v1::RecordEnvelopeV1,
    /// Config-driven; absent means `reread`, which is never serialized, so
    /// every existing config keeps its wire bytes and its run identity.
    /// `"resident"` turns on resident reads for this process
    /// (`verified_bytes_cache_v1`): bytes it already verified against a pin
    /// are reused instead of reread, and publications keep only their
    /// bracketing readbacks. Every state and every published byte is the
    /// same; it moves less memory traffic per update.
    #[serde(default, skip_serializing_if = "VerifiedReadsV1::is_reread")]
    pub verified_reads: VerifiedReadsV1,
    /// Config-driven; default `TerminalReinforceValueV3` keeps every
    /// existing config, its wire bytes, and its run identity byte-identical.
    /// See `ExpandedLossSelectionV1`.
    #[serde(
        default,
        skip_serializing_if = "ExpandedLossSelectionV1::is_terminal_reinforce_value_v3"
    )]
    pub loss_selection: ExpandedLossSelectionV1,
    /// Config-driven; default `Sequential` keeps every existing config and
    /// the V3 lineage byte-identical. See `UpdateBackwardExecutionV1`.
    #[serde(
        default,
        skip_serializing_if = "UpdateBackwardExecutionV1::is_sequential"
    )]
    pub update_backward_execution: UpdateBackwardExecutionV1,
    #[serde(
        default = "default_collection_workers",
        skip_serializing_if = "is_serial_collection"
    )]
    pub collection_workers: usize,
    #[serde(
        default = "default_collection_workers",
        skip_serializing_if = "is_serial_collection"
    )]
    pub preparation_workers: usize,
    /// Config-driven; default `0.0` (fatal on the first non-Natural
    /// terminal) keeps every existing config byte-identical on the wire and
    /// its collection behavior unchanged. See
    /// `expanded_deck_training_v1::collect_episode_tolerant_v1`.
    #[serde(default, skip_serializing_if = "is_zero_non_natural_fraction")]
    pub max_non_natural_episode_fraction: f32,
    /// Config-driven bound (MiB) on the decoded tensor payload of one
    /// prepared update; default 256 keeps every existing config byte-identical
    /// on the wire and every prepared update's bound unchanged. Raising it
    /// admits updates of more than about fifty games. Recorded in run.json
    /// when non-default and re-verified against each update's preparation
    /// telemetry. See `ordered_update_preparation`.
    #[serde(
        default = "default_max_prepared_tensor_mebibytes",
        skip_serializing_if = "is_default_max_prepared_tensor_mebibytes"
    )]
    pub max_prepared_tensor_mebibytes: usize,
    /// Learner collection sampler (g115 line (b)); the legacy default is
    /// omitted, so every existing config and run identity is unchanged.
    #[serde(default, skip_serializing_if = "CollectionSamplerV1::is_legacy")]
    pub collection_sampler: CollectionSamplerV1,
    /// The math of every forward, loss and gradient of the run
    /// (`training_math_v1`): the platform's libm by default, omitted so
    /// every existing config and run identity is unchanged, or
    /// `portable-math-v1`, which trains the same bits on every x86-64 system.
    #[serde(default, skip_serializing_if = "TrainingMathV1::is_platform_libm")]
    pub training_math: TrainingMathV1,
    /// G115 line (b) update options (head-only optimizer mask); omitted
    /// when absent, so every existing config and run identity is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_b: Option<LineBUpdateOptionsV1>,
    /// E supported-choice policy supervision; omitted when absent, so every
    /// existing config and run identity is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub e_supported: Option<ESupportedRunOptionsV1>,
    /// SQ1 soft rollout-Q teaching; omitted when absent, so every existing
    /// config and run identity is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soft_q: Option<SoftQRunOptionsV1>,
    /// TP1 Stage B searched-game targets; omitted when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_targets: Option<SearchTargetsRunOptionsV1>,
    /// EX1's search in the training loop; omitted when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ex1: Option<Ex1RunOptionsV1>,
    /// TP1 Stage B's CPU ledger: each iteration receipt records this driver
    /// process's CPU seconds at the iteration boundary. Off by default, so
    /// every existing config and receipt is unchanged.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub record_process_cpu: bool,
    /// W5's chain-only CPU ledger; omitted when absent, so every existing
    /// config and receipt is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_ledger: Option<ChainLedgerOptionsV1>,
    /// Opt-in binary columnar trajectory container (`trajectory_container_v1`);
    /// omitted for legacy JSON, preserving every existing config and identity.
    #[serde(
        default,
        skip_serializing_if = "crate::expanded_deck_training_v1::TrajectoryRecordFormatV1::is_json"
    )]
    pub trajectory_format: crate::expanded_deck_training_v1::TrajectoryRecordFormatV1,
    pub output_directory: PathBuf,
    // Last on purpose: serde also decodes a struct from a positional array, and a
    // trailing defaulted field keeps every earlier positional config valid.
    /// Config-driven bound (MiB) on the record bytes of one prepared update's
    /// trajectory batch (decompressed for sealed files), checked at
    /// collection validation and in the update; default 512 keeps every
    /// existing config byte-identical on the wire and every bound unchanged.
    /// Raising it admits updates of more than about 190 games of 2.7 MiB.
    /// It changes no state: an update either fits or is refused. Recorded in
    /// run.json when non-default. Prepared updates only. See
    /// `ordered_update_preparation`.
    #[serde(
        default = "default_max_trajectory_batch_mebibytes",
        skip_serializing_if = "is_default_max_trajectory_batch_mebibytes"
    )]
    pub max_trajectory_batch_mebibytes: usize,
    // Trailing on purpose, after the bound above: a positional config from
    // before this option still decodes.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::expanded_deck_training_v1::card_semantics_e1::deserialize_present_v1"
    )]
    pub card_semantics: Option<crate::expanded_deck_training_v1::CardSemanticsConfigV1>,
}

fn is_zero_non_natural_fraction(value: &f32) -> bool {
    *value == 0.0
}

fn default_max_prepared_tensor_mebibytes() -> usize {
    DEFAULT_MAX_PREPARED_TENSOR_MEBIBYTES
}

fn is_default_max_prepared_tensor_mebibytes(value: &usize) -> bool {
    *value == DEFAULT_MAX_PREPARED_TENSOR_MEBIBYTES
}

fn default_max_trajectory_batch_mebibytes() -> usize {
    DEFAULT_MAX_TRAJECTORY_BATCH_MEBIBYTES
}

fn is_default_max_trajectory_batch_mebibytes(value: &usize) -> bool {
    *value == DEFAULT_MAX_TRAJECTORY_BATCH_MEBIBYTES
}

fn check(ok: bool, message: &str) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(message.into())
    }
}
fn err(value: impl std::fmt::Display) -> String {
    value.to_string()
}
fn value(value: &impl Serialize) -> Result<Value, String> {
    serde_json::to_value(value).map_err(err)
}
/// `value` as `publish` writes it and `read_json` reads it back: through the
/// JSON bytes, so f32 fields keep their shortest form.
fn published_value(value: &impl Serialize) -> Result<Value, String> {
    serde_json::from_slice(&serde_json::to_vec(value).map_err(err)?).map_err(err)
}
/// An interrupted attempt's saved collection command must be the one this
/// resume rebuilds. Compared as published, through the JSON bytes: an f32
/// field (max_non_natural_episode_fraction 0.2) is written as "0.2" but
/// becomes 0.20000000298023224 in a direct `to_value`, so a direct comparison
/// refused every interrupted attempt of such a config.
fn check_saved_collect_command(
    saved: &Path,
    command: &ExpandedTrainingCommandV1,
) -> Result<(), String> {
    check(
        read_json(saved, SMALL_CAP)? == published_value(command)?,
        "interrupted attempt collection command differs",
    )
}
/// Whether net-8 updates train on the PyTorch GPU server (`MTG_NET8_SERVER`).
fn remote_net8_v1() -> bool {
    #[cfg(unix)]
    return crate::net8_remote_v1::server_v1().is_some();
    #[cfg(not(unix))]
    false
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn identity(value: &impl Serialize) -> Result<String, String> {
    Ok(digest(&serde_json::to_vec(value).map_err(err)?))
}

impl NativeExpandedTrainingRunV1 {
    /// The trajectory batch bound in bytes (`max_trajectory_batch_mebibytes`).
    fn trajectory_batch_bytes_v1(&self) -> u64 {
        crate::expanded_deck_training_v1::trajectory_batch_bytes_v1(
            self.max_trajectory_batch_mebibytes,
        )
    }

    /// Read-only strict decoding for explicit schedule preparation. This does
    /// not load any model, open a device or create a run directory.
    pub fn from_json_v1(input: &str) -> Result<Self, String> {
        check(input.len() as u64 <= SMALL_CAP, "run config exceeds 16 MiB")?;
        let value = crate::rl::parse_strict_json_value(input).map_err(err)?;
        serde_json::from_value(value).map_err(err)
    }

    pub fn validate_v1(&self) -> Result<(), String> {
        self.validate_with_projection_v1().map(|_| ())
    }

    fn validate_with_projection_v1(&self) -> Result<Option<CardSemanticsV1>, String> {
        let mut projection = None;
        crate::expanded_deck_training_v1::validate_card_semantics_run_v1(
            self.card_semantics.as_ref(),
            &self.initial_source,
            self.update_backend,
            &self.loss_selection,
            self.line_b.is_some()
                || self.e_supported.is_some()
                || self.soft_q.is_some()
                || self.search_targets.is_some()
                || self.ex1.is_some(),
        )?;
        if let Some(config) = &self.card_semantics {
            check(
                config.table_path.is_absolute(),
                "card semantics table_path must be absolute",
            )?;
            check(
                !is_converted_source_v1(&self.initial_source),
                "card semantics requires an ordinary input contract",
            )?;
            projection = Some(config.load_v1()?);
            #[cfg(feature = "gpu-exact-v1")]
            check(
                !crate::gpu_exact_v1::learner_installed_v1(),
                "card semantics refuses GPU exact learner",
            )?;
        }
        check(self.schema == SCHEMA, "unknown successor run schema")?;
        // Line (b) teacher seeds are explicit per update and come from the
        // launcher's manifest (CODEX #572); this driver invents no schedule.
        check(
            self.line_b
                .as_ref()
                .is_none_or(|options| options.teacher.is_none()),
            "the training-run driver takes no line (b) teacher; the launcher passes per-update seeds to Update",
        )?;
        self.update_backend.validate_v1()?;
        self.loss_selection.validate_v1()?;
        // The E-supported, SQ1, TP1 Stage B and EX1 updates always write v1
        // checkpoints (outside the v2 writer's scope gate), so a run that
        // demands v2 must not select them (the default keeps v1 there).
        check(
            !self.record_format.is_v2()
                || (self.e_supported.is_none()
                    && self.soft_q.is_none()
                    && self.search_targets.is_none()
                    && self.ex1.is_none()),
            "record_format v2 is not available with e_supported, soft_q, search_targets or ex1 updates",
        )?;
        // The envelope is carried by parallel collection and prepared or EX1
        // CPU updates (net-8 and S); every other path keeps plain records.
        check(
            self.record_envelope.is_none()
                || (self.collection_workers > 1
                    && (self.preparation_workers > 1 || self.ex1.is_some())
                    && self.update_backend.is_cpu()
                    && self.line_b.is_none()
                    && self.e_supported.is_none()
                    && self.soft_q.is_none()
                    && self.search_targets.is_none()),
            "record_envelope requires parallel collection and a prepared or EX1 CPU update, \
             without line (b), E, SQ1 or search targets",
        )?;
        check(
            !self.trajectory_format.is_binary() || self.collection_workers > 1,
            "trajectory_format binary modes require parallel collection (collection_workers > 1)",
        )?;
        check(
            !self.trajectory_format.uses_zstd1_payload() || self.record_envelope.is_none(),
            "binary_zstd1 trajectory format cannot be combined with record_envelope zstd1",
        )?;
        check(
            !(self.trajectory_format.omits_opponent_tensors() && self.ex1.is_some()),
            "learner-only trajectory format refuses EX1 collection",
        )?;
        if !self.training_math.is_platform_libm() {
            check(
                self.update_backend.is_cpu()
                    && self.line_b.is_none()
                    && self.e_supported.is_none()
                    && self.soft_q.is_none()
                    && self.search_targets.is_none()
                    && self.ex1.is_none()
                    && !matches!(
                        self.loss_selection,
                        ExpandedLossSelectionV1::GaeUniformKlRecoveryV1 { .. }
                    ),
                "portable training math requires the CPU update without the recovery loss, line (b) or E",
            )?;
        }
        crate::expanded_deck_training_v1::validate_collection_workers_v1(self.collection_workers)?;
        crate::expanded_deck_training_v1::validate_preparation_workers_v1(
            self.preparation_workers,
        )?;
        crate::expanded_deck_training_v1::validate_max_non_natural_episode_fraction_v1(
            self.max_non_natural_episode_fraction,
        )?;
        crate::expanded_deck_training_v1::validate_max_prepared_tensor_mebibytes_v1(
            self.max_prepared_tensor_mebibytes,
        )?;
        check(
            self.preparation_workers > 1
                || self.max_prepared_tensor_mebibytes == DEFAULT_MAX_PREPARED_TENSOR_MEBIBYTES,
            "max_prepared_tensor_mebibytes applies to prepared updates only (preparation_workers > 1)",
        )?;
        crate::expanded_deck_training_v1::validate_max_trajectory_batch_mebibytes_v1(
            self.max_trajectory_batch_mebibytes,
        )?;
        // The entities update, and the net-8 update trained on the PyTorch
        // server (`net8_remote_v1`), read their rows without preparation, so a
        // wide update (more than 512 MiB of trajectories) may raise it too.
        check(
            self.preparation_workers > 1
                || self.initial_source.e_learner.is_some()
                || self.initial_source.x_learner.is_some()
                || remote_net8_v1()
                || self.max_trajectory_batch_mebibytes == DEFAULT_MAX_TRAJECTORY_BATCH_MEBIBYTES,
            "max_trajectory_batch_mebibytes applies to prepared updates only (preparation_workers > 1)",
        )?;
        check(
            self.output_directory.is_absolute(),
            "absolute run directory required",
        )?;
        check(
            !self.iterations.is_empty() && self.iterations.len() <= 4096,
            "run requires 1..4096 iterations",
        )?;
        check(
            self.learning_rate.is_finite()
                && self.learning_rate > 0.0
                && self.value_coefficient.is_finite()
                && self.value_coefficient > 0.0,
            "invalid optimizer configuration",
        )?;
        check(
            self.opponents.len() <= 128,
            "opponent roster exceeds 128 entries",
        )?;
        validate_source_paths(&self.initial_source)?;
        // W5's native S learner (`s_learner_v1`) runs the ordinary CPU GAE
        // update and collection, with or without EX1/W5; its own update and
        // loader refuse the rest too, this check refuses them before any work.
        // The wide learner (`w_learner_v1`, net-8w128): the ordinary CPU GAE
        // update and collection under the platform libm, without EX1/W5 or a
        // record envelope; its own update and loader refuse the rest too.
        if self.initial_source.w_learner.is_some()
            || self.initial_source.e_learner.is_some()
            || self.initial_source.x_learner.is_some()
        {
            check(
                self.initial_source.s_learner.is_none()
                    && self.training_math.is_platform_libm()
                    && self.ex1.is_none()
                    && self.update_backend.is_cpu()
                    && self.update_backward_execution.is_sequential()
                    && !self.record_format.is_v2()
                    && self.collection_sampler.is_legacy()
                    && self.line_b.is_none()
                    && self.e_supported.is_none()
                    && self.soft_q.is_none()
                    && self.search_targets.is_none()
                    && matches!(
                        self.loss_selection,
                        ExpandedLossSelectionV1::GaeAdvantageValueV1 { .. }
                    ),
                "a wide learner run requires the ordinary CPU GAE update under the platform libm, record format v1 and the legacy sampler, without EX1, net-8 backward modes, line (b), E, SQ1, search targets or an S learner",
            )?;
        }
        if self.initial_source.s_learner.is_some() {
            check(
                self.update_backend.is_cpu()
                    && self.update_backward_execution.is_sequential()
                    && !self.record_format.is_v2()
                    && self.collection_sampler.is_legacy()
                    && self.line_b.is_none()
                    && self.e_supported.is_none()
                    && self.soft_q.is_none()
                    && self.search_targets.is_none()
                    && matches!(
                        self.loss_selection,
                        ExpandedLossSelectionV1::GaeAdvantageValueV1 { .. }
                    ),
                "an S learner run requires the ordinary CPU GAE update, record format v1 and \
                 the legacy sampler, without net-8 backward modes, line (b), E, SQ1 or search targets",
            )?;
        }
        if let Some(options) = &self.e_supported {
            // The E command is the sequential CPU GAE update with full Adam and
            // the unchanged deployment sampler; nothing else may be combined.
            check(
                self.line_b.is_none()
                    && self.update_backend.is_cpu()
                    && self.update_backward_execution.is_sequential()
                    && self.preparation_workers == 1
                    && self.collection_sampler.is_legacy()
                    && matches!(
                        self.loss_selection,
                        ExpandedLossSelectionV1::GaeAdvantageValueV1 { .. }
                    ),
                "E requires ordinary sequential CPU GAE, serial preparation and the legacy sampler",
            )?;
            validate_source_paths(&options.teacher)?;
            check(
                options.slots.len() == self.iterations.len(),
                "E schedule needs one slot list per iteration",
            )?;
            let mut cases = BTreeSet::new();
            for (slots, iteration) in options.slots.iter().zip(&self.iterations) {
                for slot in slots {
                    check(
                        slot.trajectory_index < iteration.episodes.len()
                            && !slot.case_id.is_empty()
                            && slot.case_id.len() <= 256
                            && cases.insert(slot.case_id.as_str()),
                        "E slot outside its batch, or empty or repeated case id",
                    )?;
                }
            }
        }
        if let Some(options) = &self.ex1 {
            check(
                self.line_b.is_none()
                    && self.e_supported.is_none()
                    && self.soft_q.is_none()
                    && self.search_targets.is_none()
                    && self.update_backend.is_cpu()
                    && self.update_backward_execution.is_sequential()
                    && self.collection_sampler.is_legacy()
                    && matches!(
                        self.loss_selection,
                        ExpandedLossSelectionV1::GaeAdvantageValueV1 { .. }
                    ),
                "ex1 requires ordinary sequential CPU GAE and the legacy sampler",
            )?;
            options.collect_options_v1(0).validate_v1()?;
            options
                .update_options_v1(
                    0,
                    PinnedFileV1 {
                        path: PathBuf::new(),
                        sha256: String::new(),
                    },
                )
                .validate_v1()?;
        }
        if let Some(options) = &self.search_targets {
            check(
                self.line_b.is_none()
                    && self.e_supported.is_none()
                    && self.soft_q.is_none()
                    && self.update_backend.is_cpu()
                    && self.update_backward_execution.is_sequential()
                    && self.preparation_workers == 1
                    && self.collection_sampler.is_legacy()
                    && matches!(
                        self.loss_selection,
                        ExpandedLossSelectionV1::GaeAdvantageValueV1 { .. }
                    ),
                "search targets require ordinary sequential CPU GAE, serial preparation and the legacy sampler",
            )?;
            check(
                (1..=172_800).contains(&options.wait_seconds)
                    && !options.run.is_empty()
                    && !options.arm.is_empty(),
                "search-target wait, run or arm invalid",
            )?;
            options
                .options_v1(0, options.bank_spec.clone())
                .validate_v1()?;
        }
        if let Some(options) = &self.soft_q {
            // The SQ1 command is the sequential CPU GAE update with full Adam,
            // serial preparation and the unchanged deployment sampler.
            check(
                self.line_b.is_none()
                    && self.e_supported.is_none()
                    && self.update_backend.is_cpu()
                    && self.update_backward_execution.is_sequential()
                    && self.preparation_workers == 1
                    && self.collection_sampler.is_legacy()
                    && matches!(
                        self.loss_selection,
                        ExpandedLossSelectionV1::GaeAdvantageValueV1 { .. }
                    ),
                "SQ1 requires ordinary sequential CPU GAE, serial preparation and the legacy sampler",
            )?;
            check(
                !options.case_namespace.is_empty() && options.case_namespace.len() <= 128,
                "SQ1 case namespace must be 1 to 128 bytes",
            )?;
            options.teacher_options_v1(0).validate_v1()?;
        }
        let mut roster = BTreeSet::new();
        for opponent in &self.opponents {
            check(
                !opponent.id.is_empty()
                    && opponent.id.len() <= 128
                    && roster.insert(opponent.id.as_str()),
                "empty or duplicate opponent id",
            )?;
            validate_source_paths(&opponent.source)?;
        }
        let mut episode_ids = BTreeSet::new();
        for (index, iteration) in self.iterations.iter().enumerate() {
            check(
                !iteration.episodes.is_empty()
                    && iteration.episodes.len() <= crate::expanded_deck_training_v1::MAX_EPISODES_PER_ITERATION,
                "iteration requires 1..2048 episodes",
            )?;
            for scheduled in &iteration.episodes {
                let episode = &scheduled.episode;
                check(
                    episode.opponent.is_none(),
                    "schedule owns opponent source; embedded opponent is not allowed",
                )?;
                check(
                    !episode.id.is_empty()
                        && episode.id.len() <= 128
                        && episode_ids.insert(episode.id.as_str()),
                    "empty or repeated run episode id",
                )?;
                check(
                    episode.learner_seat < 2
                        && episode.starting_player < 2
                        && (1..=100_000).contains(&episode.max_physical_decisions)
                        && (1..=1_000_000).contains(&episode.max_policy_steps),
                    "invalid episode bounds or seat",
                )?;
                // The episode's deck format (absent: exactly 60/15) is the
                // size rule of every list it carries.
                for seat in 0..2 {
                    let list = &episode.registered[seat];
                    let registered = RegisteredDeckV1::new_executable_for_format_v1(
                        &list.label,
                        list.mainboard.clone(),
                        list.sideboard.clone(),
                        episode.deck_format,
                    )
                    .map_err(err)?;
                    let list = &episode.selected[seat];
                    let selected = RegisteredDeckV1::new_executable_for_format_v1(
                        &list.label,
                        list.mainboard.clone(),
                        list.sideboard.clone(),
                        episode.deck_format,
                    )
                    .map_err(err)?;
                    check(
                        registered
                            .registered_configuration()
                            .combined_card_count_map_v1()
                            == selected
                                .registered_configuration()
                                .combined_card_count_map_v1(),
                        "selected configuration changes registered 75",
                    )?;
                    check(
                        episode.postboard
                            || registered.registered_configuration()
                                == selected.registered_configuration(),
                        "game-one selection differs from registration",
                    )?;
                }
                match &scheduled.opponent {
                    ExpandedOpponentAssignmentV1::Fixed { id } => check(
                        roster.contains(id.as_str()),
                        "scheduled opponent absent from roster",
                    )?,
                    ExpandedOpponentAssignmentV1::CompletedIteration { index: previous } => check(
                        *previous < index,
                        "opponent references an unfinished or future iteration",
                    )?,
                    _ => {}
                }
            }
        }
        Ok(projection)
    }
}

fn validate_source_paths(source: &ExpandedModelSourceV1) -> Result<(), String> {
    for pin in std::iter::once(&source.play_import)
        .chain(source.checkpoint.iter())
        .chain(source.s_learner.iter().map(|member| &member.initial))
        .chain(source.w_learner.iter().map(|member| &member.initial))
        .chain(source.e_learner.iter().map(|member| &member.initial))
        .chain(source.x_learner.iter().map(|member| &member.initial))
    {
        check(
            pin.path.is_absolute()
                && pin.sha256.len() == 64
                && pin.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
            "model source requires absolute SHA-pinned inputs",
        )?;
    }
    Ok(())
}

fn read_json(path: &Path, cap: u64) -> Result<Value, String> {
    let meta = fs::metadata(path).map_err(err)?;
    check(
        meta.is_file() && meta.len() <= cap,
        "artifact is not a bounded regular file",
    )?;
    let bytes = fs::read(path).map_err(err)?;
    check(bytes.len() as u64 <= cap, "artifact grew beyond bound")?;
    serde_json::from_slice(&bytes).map_err(err)
}
fn verify_pin(pin: &PinnedFileV1) -> Result<(), String> {
    verify_pin_in_v1(verified_bytes_cache_v1::global_v1(), pin)
}
/// `verify_pin` against the verified-bytes cache `cache`.
fn verify_pin_in_v1(
    cache: &verified_bytes_cache_v1::VerifiedBytesCacheV1,
    pin: &PinnedFileV1,
) -> Result<(), String> {
    let mut file = File::open(&pin.path).map_err(err)?;
    let metadata = file.metadata().map_err(err)?;
    check(metadata.is_file(), "pinned artifact is not a file")?;
    // Resident reads: held verified bytes of the file's exact length stand
    // for the read (`verified_bytes_cache_v1`).
    if cache
        .resident_bytes_v1(&pin.path, &pin.sha256, metadata.len())
        .is_some_and(|held| held.len() as u64 <= ARTIFACT_CAP)
    {
        return Ok(());
    }
    let held = cache.held_v1(&pin.path, &pin.sha256);
    verify_pin_stream_v1(&mut file, held.as_deref().map(Vec::as_slice), &pin.sha256)?;
    Ok(())
}
/// `verify_pin`'s read loop over `file`, returning whether it hashed.
///
/// `held` are bytes this process already verified against `sha256`
/// (`verified_bytes_cache_v1`): while the file's chunks equal them, they are
/// compared instead of hashed, and a file that ends equal to all of them has
/// the pinned digest. At the first difference the bytes read so far, which
/// equal the held prefix, enter the hasher, so from there on and at the end
/// it holds exactly what the plain loop would. Every read and the size bound
/// run per chunk as before.
fn verify_pin_stream_v1(
    file: &mut impl Read,
    mut held: Option<&[u8]>,
    sha256: &str,
) -> Result<bool, String> {
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut size = 0u64;
    loop {
        let count = file.read(&mut buffer).map_err(err)?;
        if count == 0 {
            break;
        }
        let start = size as usize;
        size += count as u64;
        check(size <= ARTIFACT_CAP, "pinned artifact exceeds 512 MiB")?;
        if let Some(bytes) = held.take() {
            if bytes.get(start..start + count) == Some(&buffer[..count]) {
                held = Some(bytes);
                continue;
            }
            hasher.update(&bytes[..start]);
        }
        hasher.update(&buffer[..count]);
    }
    if let Some(bytes) = held {
        if bytes.len() as u64 == size {
            return Ok(false);
        }
        hasher.update(&bytes[..size as usize]);
    }
    check(
        format!("{:x}", hasher.finalize()) == sha256,
        "pinned artifact hash differs",
    )?;
    Ok(true)
}
fn pin(path: &Path) -> Result<PinnedFileV1, String> {
    check(
        fs::metadata(path).map_err(err)?.len() <= SMALL_CAP,
        "receipt exceeds 16 MiB",
    )?;
    Ok(PinnedFileV1 {
        path: path.to_path_buf(),
        sha256: digest(&fs::read(path).map_err(err)?),
    })
}
fn read_pin(pin: &PinnedFileV1) -> Result<Value, String> {
    read_pin_bounded(pin, SMALL_CAP)
}
/// A sealed record (`record_envelope_v1`) is parsed from its opened bytes.
fn read_pin_bounded(pin: &PinnedFileV1, cap: u64) -> Result<Value, String> {
    let bytes = read_pin_bounded_shared_v1(pin, cap)?;
    let record = crate::expanded_deck_training_v1::record_envelope_v1::open_v1(&bytes, cap)?;
    serde_json::from_slice(&record).map_err(err)
}
/// `read_pin_bounded`'s checks, returning the verified bytes as shared bytes:
/// with resident reads on and the pin's bytes held, the held allocation
/// itself (no copy); otherwise a full read (`read_pin_bounded_bytes_in_v1`).
fn read_pin_bounded_shared_v1(pin: &PinnedFileV1, cap: u64) -> Result<Arc<Vec<u8>>, String> {
    let cache = verified_bytes_cache_v1::global_v1();
    if cache.resident_v1() {
        let file = File::open(&pin.path).map_err(err)?;
        let meta = file.metadata().map_err(err)?;
        check(
            meta.is_file() && meta.len() <= cap,
            "artifact is not a bounded regular file",
        )?;
        if let Some(held) = cache.resident_bytes_v1(&pin.path, &pin.sha256, meta.len()) {
            return Ok(held);
        }
    }
    read_pin_bounded_bytes_in_v1(cache, pin, cap).map(Arc::new)
}
/// `read_pin_bounded`'s full read against the verified-bytes cache `cache`.
fn read_pin_bounded_bytes_in_v1(
    cache: &verified_bytes_cache_v1::VerifiedBytesCacheV1,
    pin: &PinnedFileV1,
    cap: u64,
) -> Result<Vec<u8>, String> {
    let file = File::open(&pin.path).map_err(err)?;
    let meta = file.metadata().map_err(err)?;
    check(
        meta.is_file() && meta.len() <= cap,
        "artifact is not a bounded regular file",
    )?;
    // Resident reads (`verified_bytes_cache_v1`).
    if let Some(held) = cache.resident_bytes_v1(&pin.path, &pin.sha256, meta.len()) {
        return Ok(held.as_ref().clone());
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.take(cap + 1).read_to_end(&mut bytes).map_err(err)?;
    check(bytes.len() as u64 <= cap, "artifact grew beyond bound")?;
    // Bytes equal to bytes this process already verified against this pin
    // have its digest (`verified_bytes_cache_v1`); anything else is hashed as
    // before.
    check(
        cache.digest_matches_v1(&pin.path, &pin.sha256, &bytes, digest),
        "pinned artifact hash differs",
    )?;
    Ok(bytes)
}
fn publish(
    directory: &Path,
    name: &str,
    document: &impl Serialize,
) -> Result<PinnedFileV1, String> {
    let bytes = serde_json::to_vec(document).map_err(err)?;
    check(
        bytes.len() as u64 <= SMALL_CAP,
        "run receipt exceeds 16 MiB",
    )?;
    let parent = capture_existing_publication_parent_v1(directory).map_err(err)?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(err)?
        .as_nanos();
    // A crashed writer may leave any previous stage. A new stage preserves
    // those bytes and allows the absent final receipt to publish on resume.
    let receipt = publish_new_bytes_v1(
        &parent,
        format!(".{name}.stage-{}-{nonce}", std::process::id()),
        name,
        &bytes,
    )
    .map_err(err)?;
    Ok(PinnedFileV1 {
        path: directory.join(name),
        sha256: receipt
            .sha256()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
    })
}
fn parse_pin(document: &Value, field: &str) -> Result<PinnedFileV1, String> {
    serde_json::from_value(
        document
            .get(field)
            .ok_or_else(|| format!("missing {field}"))?
            .clone(),
    )
    .map_err(err)
}

fn resolve_episodes(
    config: &NativeExpandedTrainingRunV1,
    index: usize,
    current: &ExpandedModelSourceV1,
    history: &[ExpandedModelSourceV1],
) -> Result<Vec<ExpandedEpisodeV1>, String> {
    config.iterations[index]
        .episodes
        .iter()
        .map(|scheduled| {
            let source =
                match &scheduled.opponent {
                    ExpandedOpponentAssignmentV1::Current => current,
                    ExpandedOpponentAssignmentV1::Initial => &config.initial_source,
                    ExpandedOpponentAssignmentV1::Fixed { id } => {
                        &config
                            .opponents
                            .iter()
                            .find(|entry| entry.id == *id)
                            .ok_or("unknown opponent")?
                            .source
                    }
                    ExpandedOpponentAssignmentV1::CompletedIteration { index } => history
                        .get(*index)
                        .ok_or("opponent checkpoint has not completed")?,
                };
            let mut episode = scheduled.episode.clone();
            episode.opponent = Some(source.clone());
            Ok(episode)
        })
        .collect()
}

/// Auditability for the config-driven tolerant-collection ledger (see
/// `expanded_deck_training_v1::collect_episode_tolerant_v1`): `collect`/
/// `collect_parallel` stamp `non_natural_ledger` on their own
/// `collection.json` receipt only when `max_non_natural_episode_fraction >
/// 0.0`, so an iteration's ledger (if any) is surfaced here, from the same
/// pinned collection receipt `validate_collection` already re-verified, for
/// the caller to record directly on the iteration's own `complete.json`
/// receipt rather than leaving it reachable only by chasing the collection
/// pin by hand.
fn collection_non_natural_ledger_pin(
    collection: &PinnedFileV1,
) -> Result<Option<PinnedFileV1>, String> {
    let document = read_pin(collection)?;
    match document.get("non_natural_ledger") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => Ok(Some(serde_json::from_value(value.clone()).map_err(err)?)),
    }
}

/// Reuse semantic checks only while all their pinned bytes still match.
/// This is invocation-local evidence, never a persisted or metadata cache.
fn reverify_validated_collection(
    collection: &PinnedFileV1,
    trajectories: &[PinnedFileV1],
) -> Result<(), String> {
    if let Some(ledger) = collection_non_natural_ledger_pin(collection)? {
        verify_pin(&ledger)?;
    }
    let checked: Vec<Result<(), String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = trajectories
            .iter()
            .map(|trajectory| scope.spawn(move || verify_pin(trajectory)))
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err("collection verification worker panicked".to_string()))
            })
            .collect()
    });
    for result in checked {
        result?;
    }
    Ok(())
}

/// `input_contract` is the run's no-state-digest contract member
/// (`no_state_digest_v1`), None for an unconverted run; the receipt and
/// every trajectory must carry exactly it.
#[allow(clippy::too_many_arguments)]
fn validate_collection(
    collection: &PinnedFileV1,
    source: &ExpandedModelSourceV1,
    episodes: &[ExpandedEpisodeV1],
    before: &ExpandedInferenceIdentityV1,
    collection_sampler: CollectionSamplerV1,
    training_math: TrainingMathV1,
    input_contract: Option<&Value>,
    batch_bytes: u64,
) -> Result<Vec<PinnedFileV1>, String> {
    let document = read_pin(collection)?;
    check(
        document["complete"] == true
            && document["source"] == value(source)?
            && document["behavior_state_sha256"] == before.state_sha256,
        "collection source/state does not match iteration",
    )?;
    check(
        document.get("collection_sampler").and_then(Value::as_str)
            == collection_sampler.identity_v1(),
        "collection sampler differs from the run config",
    )?;
    check(
        document.get("training_math").and_then(Value::as_str) == training_math.identity_v1(),
        "collection training math differs from the run config",
    )?;
    check(
        document.get("input_contract") == input_contract,
        "collection no-state-digest contract differs from the run's",
    )?;
    validate_collection_episodes_bounded_v1(
        &document,
        episodes,
        collection_sampler.identity_v1(),
        training_math,
        input_contract,
        batch_bytes,
    )
}

/// The schedule half of `validate_collection`: every published trajectory
/// must carry exactly its scheduled episode. Under tolerant collection
/// (`max_non_natural_episode_fraction > 0.0`) a slot whose ledgered attempts
/// all failed legitimately published its trajectory from the derived retry
/// seed, so for that slot alone the scheduled seed is replaced by the seed
/// the ledger re-derives (`ledgered_retry_seed_overrides_v1`, which first
/// re-verifies the whole ledger against the schedule); every other episode
/// field, and every unledgered slot, must still match the schedule exactly.
#[cfg(test)]
fn validate_collection_episodes(
    document: &Value,
    episodes: &[ExpandedEpisodeV1],
) -> Result<Vec<PinnedFileV1>, String> {
    validate_collection_episodes_with_sampler_v1(
        document,
        episodes,
        None,
        TrainingMathV1::PlatformLibm,
        None,
    )
}

/// Also binds every trajectory's `learner_sampler` to the configured
/// collection sampler (absent for the legacy samplers), its
/// `training_math` to the run's, and its `input_contract` to the run's.
#[cfg(test)]
fn validate_collection_episodes_with_sampler_v1(
    document: &Value,
    episodes: &[ExpandedEpisodeV1],
    learner_sampler: Option<&str>,
    training_math: TrainingMathV1,
    input_contract: Option<&Value>,
) -> Result<Vec<PinnedFileV1>, String> {
    validate_collection_episodes_bounded_v1(
        document,
        episodes,
        learner_sampler,
        training_math,
        input_contract,
        ARTIFACT_CAP,
    )
}

/// Validates every collected trajectory against its scheduled episode,
/// sampler, training math and input contract within the run's trajectory
/// batch bound (`max_trajectory_batch_mebibytes`, 512 MiB by default, which
/// is `ARTIFACT_CAP`).
fn validate_collection_episodes_bounded_v1(
    document: &Value,
    episodes: &[ExpandedEpisodeV1],
    learner_sampler: Option<&str>,
    training_math: TrainingMathV1,
    input_contract: Option<&Value>,
    batch_bytes: u64,
) -> Result<Vec<PinnedFileV1>, String> {
    let trajectories: Vec<PinnedFileV1> =
        serde_json::from_value(document["trajectories"].clone()).map_err(err)?;
    check(
        trajectories.len() == episodes.len(),
        "collection episode count differs",
    )?;
    let seed_overrides = match document.get("non_natural_ledger") {
        None | Some(Value::Null) => vec![None; episodes.len()],
        Some(pin) => {
            let pin: PinnedFileV1 = serde_json::from_value(pin.clone()).map_err(err)?;
            crate::expanded_deck_training_v1::ledgered_retry_seed_overrides_v1(&pin, episodes)?
        }
    };
    // Hash and parse the trajectory files on a bounded worker pool instead of
    // spawning one OS thread per file (which would spawn up to hundreds of
    // threads on large batches); the checks below still run in slot order and
    // report the first failing trajectory exactly as the serial loop did.
    // A file parsed ahead by an idle collection worker yields that parse of
    // exactly these bytes instead of a second one.
    // Sealed files (`record_envelope_v1`) open only within the update's batch
    // bound, decided in pin order before any is opened.
    let admitted = crate::expanded_deck_training_v1::record_envelope_v1::admit_batch_v1(
        trajectories.iter().map(|pin| pin.path.as_path()),
        batch_bytes,
    )?;
    let parsed_ahead = std::sync::atomic::AtomicUsize::new(0);
    const MAX_VALIDATION_WORKERS_V1: usize = 16;
    let worker_count = std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .clamp(1, MAX_VALIDATION_WORKERS_V1)
        .min(trajectories.len());
    let next_slot = std::sync::atomic::AtomicUsize::new(0);
    let saved: Vec<Result<CollectionTrajectoryFieldsV1, String>> = if worker_count <= 1 {
        trajectories
            .iter()
            .zip(&admitted)
            .map(|(trajectory, admitted)| {
                let bytes = read_pin_bounded_shared_v1(trajectory, ARTIFACT_CAP)?;
                admitted.check_v1(&bytes)?;
                match take_collection_fields_v1(&trajectory.sha256, &bytes) {
                    Some(fields) => {
                        parsed_ahead.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        Ok(fields)
                    }
                    None => {
                        crate::expanded_deck_training_v1::trajectory_container_v1::read_any_collection_fields_v1(
                            &bytes,
                            ARTIFACT_CAP,
                        )
                    }
                }
            })
            .collect()
    } else {
        std::thread::scope(|scope| {
            let parsed_ahead = &parsed_ahead;
            let next_slot = &next_slot;
            let trajectories = &trajectories;
            let admitted = &admitted;
            let handles: Vec<_> = (0..worker_count)
                .map(|_| {
                    scope.spawn(
                        move || -> Vec<(usize, Result<CollectionTrajectoryFieldsV1, String>)> {
                            let mut out = Vec::new();
                            loop {
                                let slot =
                                    next_slot.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if slot >= trajectories.len() {
                                    break;
                                }
                                let trajectory = &trajectories[slot];
                                let admitted = &admitted[slot];
                                let res = (|| -> Result<CollectionTrajectoryFieldsV1, String> {
                                    let bytes =
                                        read_pin_bounded_shared_v1(trajectory, ARTIFACT_CAP)?;
                                    admitted.check_v1(&bytes)?;
                                    match take_collection_fields_v1(&trajectory.sha256, &bytes) {
                                        Some(fields) => {
                                            parsed_ahead.fetch_add(
                                                1,
                                                std::sync::atomic::Ordering::Relaxed,
                                            );
                                            Ok(fields)
                                        }
                                        None => crate::expanded_deck_training_v1::trajectory_container_v1::read_any_collection_fields_v1(
                                            &bytes,
                                            ARTIFACT_CAP,
                                        ),
                                    }
                                })();
                                out.push((slot, res));
                            }
                            out
                        },
                    )
                })
                .collect();
            let mut by_slot: Vec<Option<Result<CollectionTrajectoryFieldsV1, String>>> =
                (0..trajectories.len()).map(|_| None).collect();
            let mut worker_panicked = false;
            for handle in handles {
                match handle.join() {
                    Ok(results) => {
                        for (slot, res) in results {
                            by_slot[slot] = Some(res);
                        }
                    }
                    Err(_) => {
                        worker_panicked = true;
                    }
                }
            }
            by_slot
                .into_iter()
                .map(|entry| {
                    entry.unwrap_or_else(|| {
                        if worker_panicked {
                            Err("collection validation worker panicked".to_string())
                        } else {
                            Err("collection validation slot missing".to_string())
                        }
                    })
                })
                .collect()
        })
    };
    for ((episode, seed_override), saved) in episodes.iter().zip(&seed_overrides).zip(saved) {
        let saved = saved?;
        let mut expected = episode.clone();
        if let Some(seed) = seed_override {
            expected.seed = *seed;
        }
        check(
            saved.episode == value(&expected)?,
            "collection episode assignment differs",
        )?;
        check(
            saved.learner_sampler.as_deref() == learner_sampler,
            "collection learner sampler differs from the run config",
        )?;
        check(
            saved.training_math.as_deref() == training_math.identity_v1(),
            "collection trajectory training math differs from the run config",
        )?;
        check(
            saved.input_contract.as_ref() == input_contract,
            "collection trajectory no-state-digest contract differs from the run's",
        )?;
    }
    eprintln!(
        "collection validation: {} of {} trajectories parsed ahead",
        parsed_ahead.into_inner(),
        trajectories.len()
    );
    Ok(trajectories)
}

fn validate_preparation_execution(
    document: &Value,
    workers: usize,
    max_prepared_tensor_mebibytes: usize,
    max_preparation_groups: usize,
) -> Result<(), String> {
    let telemetry = document.get("update_preparation");
    if workers == 1 {
        return check(
            telemetry.is_none(),
            "serial run recovered a prepared update",
        );
    }
    let telemetry =
        telemetry.ok_or("prepared run recovered an update without preparation telemetry")?;
    let jobs = telemetry["physical_group_jobs"]
        .as_u64()
        .ok_or("missing preparation job count")?;
    check(
        telemetry["schema"] == "mtg-kernel-ordered-update-preparation/v1"
            && telemetry["requested_workers"] == workers
            && (1..=max_preparation_groups as u64).contains(&jobs)
            && telemetry["started_workers"] == (workers as u64).min(jobs),
        "recovered update preparation differs from run configuration",
    )?;
    // Receipts written before the bound became config-driven carry no
    // `max_decoded_tensor_bytes`; they are valid only at the historical
    // default. A receipt that records the bound must record this run's.
    let expected_bytes = (max_prepared_tensor_mebibytes as u64) * 1024 * 1024;
    check(
        match telemetry.get("max_decoded_tensor_bytes") {
            None | Some(Value::Null) => {
                max_prepared_tensor_mebibytes == DEFAULT_MAX_PREPARED_TENSOR_MEBIBYTES
            }
            Some(recorded) => recorded == &json!(expected_bytes),
        },
        "recovered update preparation bound differs from run configuration",
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_update(
    update: &PinnedFileV1,
    source: &ExpandedModelSourceV1,
    trajectories: &[PinnedFileV1],
    before: &ExpandedInferenceIdentityV1,
    learning_rate: f32,
    value_coefficient: f32,
    update_backend: ExpandedUpdateBackendV1,
    preparation_workers: usize,
    max_prepared_tensor_mebibytes: usize,
    max_preparation_groups: usize,
    line_b_frozen_sha256: Option<&str>,
    e_supported: Option<&ESupportedTeacherOptionsV1>,
    soft_q: Option<&SoftQTeacherOptionsV1>,
    search_targets: Option<(&SearchTargetsRunOptionsV1, usize)>,
    ex1: Option<(&Ex1RunOptionsV1, usize, &PinnedFileV1)>,
    training_math: TrainingMathV1,
    input_contract: Option<&Value>,
    loss_selection: &ExpandedLossSelectionV1,
    before_projection: Option<&CardSemanticsV1>,
) -> Result<
    (
        ExpandedModelSourceV1,
        ExpandedInferenceIdentityV1,
        Option<CardSemanticsV1>,
    ),
    String,
> {
    let card_semantics_binding = before_projection.map(CardSemanticsV1::binding_v1);
    let document = read_pin(update)?;
    crate::expanded_deck_training_v1::card_semantics_e1::validate_receipt_v1(
        &document,
        card_semantics_binding,
    )?;
    check(
        document.get("input_contract") == input_contract,
        "update no-state-digest contract differs from the run's",
    )?;
    validate_e_supported_update(&document, e_supported)?;
    validate_soft_q_update(&document, soft_q)?;
    validate_search_targets_update(&document, search_targets)?;
    validate_ex1_update(&document, ex1)?;
    check(
        document.get("training_math").and_then(Value::as_str) == training_math.identity_v1(),
        "update training math differs from the run config",
    )?;
    // A masked run's every update repeats the initial source's frozen digest.
    check(
        document
            .get("line_b")
            .and_then(|line_b| line_b.get("frozen_tensor_sha256"))
            .and_then(Value::as_str)
            == line_b_frozen_sha256,
        "line (b) frozen tensors differ from the run's initial source",
    )?;
    let s_parallel_workers =
        (source.s_learner.is_some() && preparation_workers > 1).then_some(preparation_workers);
    update_backend.validate_update_execution_v1(&document, s_parallel_workers)?;
    validate_preparation_execution(
        &document,
        preparation_workers,
        max_prepared_tensor_mebibytes,
        max_preparation_groups,
    )?;
    check(
        document["complete"] == true
            && document["source"] == value(source)?
            && document["trajectories"] == value(&trajectories)?
            && document["before_state_sha256"] == before.state_sha256,
        "completed update does not belong to this iteration",
    )?;
    let checkpoint = parse_pin(&document, "checkpoint")?;
    let next = ExpandedModelSourceV1 {
        checkpoint: Some(checkpoint.clone()),
        ..source.clone()
    };
    let (after, projection) = scoped_v1(LoadRoleV1::UpdateValidation, || {
        crate::expanded_deck_training_v1::load_expanded_update_bound_projection_v1(
            &next,
            trajectories,
            learning_rate,
            value_coefficient,
            before_projection,
        )
    })?;
    // An S checkpoint also binds the run's GAE settings (`s_learner_v1`).
    crate::expanded_deck_training_v1::s_learner_v1::validate_update_loss_v1(&next, loss_selection)?;
    // And a wide checkpoint (`w_learner_v1`).
    crate::expanded_deck_training_v1::w_learner_v1::validate_update_loss_v1(&next, loss_selection)?;
    crate::expanded_deck_training_v1::e_learner_v1::validate_update_loss_v1(&next, loss_selection)?;
    crate::expanded_deck_training_v1::x_learner_v1::validate_update_loss_v1(&next, loss_selection)?;
    check(
        after.adam_step
            == before
                .adam_step
                .checked_add(1)
                .ok_or("Adam step overflow")?
            && document["adam_step"] == after.adam_step
            && document["after_state_sha256"] == after.state_sha256,
        "update does not advance exactly one optimizer step",
    )?;
    Ok((next, after, projection))
}

/// An E run's update must carry its packet, bound into the new checkpoint with
/// this run's exact continuation identity; an ordinary run's must carry neither.
fn validate_e_supported_update(
    document: &Value,
    e_supported: Option<&ESupportedTeacherOptionsV1>,
) -> Result<(), String> {
    let Some(options) = e_supported else {
        return check(
            document.get("e_supported").is_none(),
            "ordinary run recovered an E update",
        );
    };
    let checkpoint = read_pin_bounded(&parse_pin(document, "checkpoint")?, ARTIFACT_CAP)?;
    let receipt = document
        .get("e_supported")
        .ok_or("E run update lacks its teacher receipt")?;
    let packet_pin = parse_pin(receipt, "packet")?;
    let packet = read_pin_bounded(&packet_pin, ARTIFACT_CAP)?;
    check(
        checkpoint["e_supported"]["continuation"] == e_supported_continuation_identity_v1(options)
            && checkpoint["e_supported"]["packet"] == value(&packet_pin)?
            && packet["options"] == value(options)?
            && packet["scheduled"] == options.slots.len()
            && receipt["scheduled"] == options.slots.len(),
        "E update does not bind this run's teacher, schedule and packet",
    )
}

/// An SQ1 run's update must carry its packet, bound into the new checkpoint
/// with this run's exact continuation identity; any other run's must not.
fn validate_soft_q_update(
    document: &Value,
    soft_q: Option<&SoftQTeacherOptionsV1>,
) -> Result<(), String> {
    let Some(options) = soft_q else {
        return check(
            document.get("soft_q").is_none(),
            "a run without SQ1 recovered an SQ1 update",
        );
    };
    let checkpoint = read_pin_bounded(&parse_pin(document, "checkpoint")?, ARTIFACT_CAP)?;
    let receipt = document
        .get("soft_q")
        .ok_or("SQ1 run update lacks its teacher receipt")?;
    let packet_pin = parse_pin(receipt, "packet")?;
    let packet = read_pin_bounded(&packet_pin, ARTIFACT_CAP)?;
    check(
        checkpoint["soft_q"]["continuation"] == soft_q_continuation_identity_v1(options)
            && checkpoint["soft_q"]["packet"] == value(&packet_pin)?
            && packet["options"] == value(options)?
            && receipt["scheduled"] == packet["scheduled"],
        "SQ1 update does not bind this run's teacher options and packet",
    )
}

/// A search-target run's update must carry the packet at this update's
/// expected path, unchanged since, bound into the checkpoint with this run's
/// continuation identity; any other run's update must not.
fn validate_search_targets_update(
    document: &Value,
    search_targets: Option<(&SearchTargetsRunOptionsV1, usize)>,
) -> Result<(), String> {
    let Some((options, index)) = search_targets else {
        return check(
            document.get("search_targets").is_none(),
            "a run without search targets recovered a search-target update",
        );
    };
    let receipt = document
        .get("search_targets")
        .ok_or("search-target run update lacks its receipt")?;
    let packet_pin = parse_pin(receipt, "packet")?;
    check(
        Path::new(&packet_pin.path) == options.packet_path_v1(index),
        "search-target update read another packet path",
    )?;
    read_pin_bounded(&packet_pin, ARTIFACT_CAP)?;
    crate::expanded_deck_training_v1::search_targets_v1::revalidate_packet_v1(&packet_pin)?;
    let checkpoint = read_pin_bounded(&parse_pin(document, "checkpoint")?, ARTIFACT_CAP)?;
    let expected = options.options_v1(index, packet_pin.clone());
    check(
        checkpoint["search_targets"]["continuation"]
            == search_targets_continuation_identity_v1(&expected)
            && checkpoint["search_targets"]["packet"] == value(&packet_pin)?
            && receipt["packet"] == value(&packet_pin)?,
        "search-target update does not bind this run's packet and options",
    )
}

/// An EX1 run's update binds this iteration's collection with the run's
/// continuation identity; any other run's update carries no EX1 receipt.
fn validate_ex1_update(
    document: &Value,
    ex1: Option<(&Ex1RunOptionsV1, usize, &PinnedFileV1)>,
) -> Result<(), String> {
    let Some((options, index, collection)) = ex1 else {
        return check(
            document.get("ex1").is_none(),
            "a run without ex1 recovered an ex1 update",
        );
    };
    let receipt = document
        .get("ex1")
        .ok_or("ex1 run update lacks its receipt")?;
    let checkpoint = read_pin_bounded(&parse_pin(document, "checkpoint")?, ARTIFACT_CAP)?;
    let expected = options.update_options_v1(index, collection.clone());
    check(
        checkpoint["ex1"]["continuation"] == ex1_continuation_identity_v1(&expected)
            && checkpoint["ex1"]["collection"] == value(collection)?
            && receipt["collection"] == value(collection)?,
        "ex1 update does not bind this run's collection and options",
    )?;
    read_pin_bounded(&parse_pin(receipt, "receipt")?, ARTIFACT_CAP).map(|_| ())
}

fn collection_command(
    config: &NativeExpandedTrainingRunV1,
    index: usize,
    source: &ExpandedModelSourceV1,
    episodes: &[ExpandedEpisodeV1],
    output_directory: PathBuf,
) -> ExpandedTrainingCommandV1 {
    let ex1 = config
        .ex1
        .as_ref()
        .map(|options| options.collect_options_v1(index));
    if config.collection_workers == 1 {
        ExpandedTrainingCommandV1::Collect {
            source: source.clone(),
            episodes: episodes.to_vec(),
            max_non_natural_episode_fraction: config.max_non_natural_episode_fraction,
            collection_sampler: config.collection_sampler,
            training_math: config.training_math,
            ex1,
            output_directory,
        }
    } else {
        ExpandedTrainingCommandV1::CollectParallel {
            source: source.clone(),
            episodes: episodes.to_vec(),
            workers: config.collection_workers,
            max_non_natural_episode_fraction: config.max_non_natural_episode_fraction,
            collection_sampler: config.collection_sampler,
            training_math: config.training_math,
            ex1,
            record_envelope: config.record_envelope,
            trajectory_format: config.trajectory_format,
            output_directory,
        }
    }
}

/// Writes `loss_selection` into `document` next to `update_backend`,
/// exactly when it is not the default v3 identity, so a manifest or result
/// for a legacy config gains no new key, and a gae_advantage_value/v1 run's
/// receipt proves which loss ran without needing to parse the nested
/// `config` object.
fn record_loss_selection_execution(config: &NativeExpandedTrainingRunV1, document: &mut Value) {
    if !config.loss_selection.is_terminal_reinforce_value_v3() {
        document["loss_selection"] = json!(config.loss_selection);
    }
}

fn record_collection_execution(config: &NativeExpandedTrainingRunV1, document: &mut Value) {
    config.collection_sampler.record_v1(document);
    config.training_math.record_v1(document);
    if let Some(line_b) = &config.line_b {
        document["line_b"] = json!(line_b);
    }
    if config.collection_workers > 1 {
        document["collection_backend"] = json!("native-cpu-parallel-episodes-v1");
        document["collection_workers_requested"] = json!(config.collection_workers);
    }
    if config.preparation_workers > 1 {
        document["preparation_backend"] = json!("native-cpu-ordered-physical-groups-v1");
        document["preparation_workers_requested"] = json!(config.preparation_workers);
    }
    if config.max_prepared_tensor_mebibytes != DEFAULT_MAX_PREPARED_TENSOR_MEBIBYTES {
        document["max_prepared_tensor_mebibytes"] = json!(config.max_prepared_tensor_mebibytes);
    }
    if config.max_trajectory_batch_mebibytes != DEFAULT_MAX_TRAJECTORY_BATCH_MEBIBYTES {
        document["max_trajectory_batch_mebibytes"] = json!(config.max_trajectory_batch_mebibytes);
    }
}

fn update_command(
    config: &NativeExpandedTrainingRunV1,
    index: usize,
    source: &ExpandedModelSourceV1,
    trajectories: Vec<PinnedFileV1>,
    output_directory: PathBuf,
) -> ExpandedTrainingCommandV1 {
    if let Some(options) = &config.soft_q {
        ExpandedTrainingCommandV1::SoftQUpdate {
            source: source.clone(),
            trajectories,
            learning_rate: config.learning_rate,
            value_coefficient: config.value_coefficient,
            loss_selection: config.loss_selection,
            teacher: options.teacher_options_v1(index),
            output_directory,
        }
    } else if let Some(options) = &config.e_supported {
        ExpandedTrainingCommandV1::ESupportedUpdate {
            source: source.clone(),
            trajectories,
            learning_rate: config.learning_rate,
            value_coefficient: config.value_coefficient,
            loss_selection: config.loss_selection,
            teacher: options.teacher_options_v1(index),
            output_directory,
        }
    } else if config.preparation_workers == 1
        && config.max_trajectory_batch_mebibytes == DEFAULT_MAX_TRAJECTORY_BATCH_MEBIBYTES
    {
        // A raised bound with one worker (an entities run) needs the prepared
        // command, the one that carries the bound.
        ExpandedTrainingCommandV1::Update {
            card_semantics: config.card_semantics.clone(),
            line_b: config.line_b.clone(),
            source: source.clone(),
            trajectories,
            learning_rate: config.learning_rate,
            value_coefficient: config.value_coefficient,
            update_backend: config.update_backend,
            update_backward_execution: config.update_backward_execution,
            loss_selection: config.loss_selection,
            training_math: config.training_math,
            record_format: config.record_format,
            output_directory,
        }
    } else {
        ExpandedTrainingCommandV1::UpdatePrepared {
            card_semantics: config.card_semantics.clone(),
            line_b: config.line_b.clone(),
            source: source.clone(),
            trajectories,
            learning_rate: config.learning_rate,
            value_coefficient: config.value_coefficient,
            update_backend: config.update_backend,
            update_backward_execution: config.update_backward_execution,
            loss_selection: config.loss_selection,
            preparation_workers: config.preparation_workers,
            max_prepared_tensor_mebibytes: config.max_prepared_tensor_mebibytes,
            max_trajectory_batch_mebibytes: config.max_trajectory_batch_mebibytes,
            training_math: config.training_math,
            record_format: config.record_format,
            record_envelope: config.record_envelope,
            output_directory,
        }
    }
}

/// A converted (no-state-digest) run's initial source, validated: its
/// inference identity, its `input_contract` member and its converted digest.
struct ConvertedInitialV1 {
    identity: ExpandedInferenceIdentityV1,
    record: Value,
    contract_digest: String,
    carried: Option<CarriedLearnerV1>,
}

/// Never inlined: the loaded policy stays out of the driver's frame. Run
/// validation refuses card semantics for a converted source, so `projection`
/// is None: a run-start training load refuses a checkpoint section through
/// the same admission as an ordinary source (`card_semantics_e1`).
#[inline(never)]
fn load_converted_initial_v1(
    config: &NativeExpandedTrainingRunV1,
    want_carried: bool,
    projection: &mut Option<CardSemanticsV1>,
) -> Result<ConvertedInitialV1, String> {
    let loaded = scoped_v1(LoadRoleV1::RunInitial, || {
        load_initial_for_run_v1(
            &config.initial_source,
            config.training_math,
            want_carried,
            projection,
        )
    })?;
    let record = loaded
        .input_contract_record
        .ok_or("a converted initial source loaded without its contract")?;
    let contract_digest = loaded
        .contract_digest
        .ok_or("a converted initial source loaded without its contract")?;
    Ok(ConvertedInitialV1 {
        identity: loaded.identity,
        record,
        contract_digest,
        carried: loaded.carried,
    })
}

/// A fixed opponent's validated load and its converted digest, if any, warming
/// the process opponent cache so collection and update phases reuse its model.
/// Never inlined: the loaded policy stays out of the driver's frame.
#[inline(never)]
fn load_opponent_contract_v1(
    source: &ExpandedModelSourceV1,
    training_math: TrainingMathV1,
) -> Result<Option<String>, String> {
    load_fixed_roster_opponent_contract_v1(source, training_math)
}

/// The FlatV7 or FlatV8 identity a source declares in its feature transfer,
/// if any.
fn flat_identity_declared_v1(
    source: &ExpandedModelSourceV1,
) -> Option<(&'static str, &'static str)> {
    let transfer = &source.feature_transfer;
    [
        (
            crate::native_flat_tensorizer_v7::FEATURE_CONTRACT_DIGEST_V7,
            crate::native_flat_tensorizer_v7::FEATURE_ENCODING_DIGEST_V7,
        ),
        (
            crate::native_flat_tensorizer_v8::FEATURE_CONTRACT_DIGEST_V8,
            crate::native_flat_tensorizer_v8::FEATURE_ENCODING_DIGEST_V8,
        ),
    ]
    .into_iter()
    .find(|(contract, encoding)| {
        transfer.expected_feature_contract_digest == *contract
            && transfer.expected_feature_encoding_digest == *encoding
    })
}

/// The engine identity recorded for a checkpoint this trainer wrote, read
/// from the iteration receipt that commits it: the checkpoint sits in
/// `iterations/N/attempt-A/update/` beside its `update.json`, which must pin
/// it, and `iterations/N/complete.json` must pin that `update.json`. Paths
/// are taken relative to the checkpoint, so a moved run still resolves.
/// None for any other checkpoint, a receipt written before identities were
/// recorded, or anything unreadable.
fn recorded_checkpoint_engine_v1(checkpoint: &PinnedFileV1) -> Option<Value> {
    let update_directory = checkpoint.path.parent()?;
    let update_path = update_directory.join("update.json");
    let metadata = fs::metadata(&update_path).ok()?;
    if !metadata.is_file() || metadata.len() > SMALL_CAP {
        return None;
    }
    let update_bytes = fs::read(&update_path).ok()?;
    let update: Value = serde_json::from_slice(&update_bytes).ok()?;
    if update["checkpoint"]["sha256"] != checkpoint.sha256.as_str() {
        return None;
    }
    let receipt_path = update_directory.parent()?.parent()?.join("complete.json");
    let receipt = read_json(&receipt_path, SMALL_CAP).ok()?;
    if receipt["update"]["sha256"] != digest(&update_bytes) {
        return None;
    }
    receipt.get("engine").cloned()
}

/// The one line a run prints when its start checkpoint's recorded engine is
/// not `running` or is not recorded. A fresh start (no checkpoint) and a
/// match print nothing. Recording only: the run continues either way.
fn start_checkpoint_engine_note_v1(
    source: &ExpandedModelSourceV1,
    running: &Value,
) -> Option<String> {
    let checkpoint = source.checkpoint.as_ref()?;
    let running_text = crate::engine_identity_v1::describe_engine_identity_v1(running);
    match recorded_checkpoint_engine_v1(checkpoint) {
        Some(recorded) if recorded == *running => None,
        Some(recorded) => Some(format!(
            "native expanded training: note: the start checkpoint was written by a different engine ({}); this build is {running_text}; continuing",
            crate::engine_identity_v1::describe_engine_identity_v1(&recorded)
        )),
        None => Some(format!(
            "native expanded training: note: the start checkpoint has no recorded engine identity; this build is {running_text}; continuing"
        )),
    }
}

/// Runs or resumes a declared schedule. The optional invocation limit pauses
/// only at completed iteration boundaries; it never changes the saved plan.
/// Notes for the operator (`start_checkpoint_engine_note_v1`) go to stderr.
pub fn run_native_expanded_training_v1(
    config: &NativeExpandedTrainingRunV1,
    max_new_iterations: Option<usize>,
) -> Result<Value, String> {
    run_native_expanded_training_noting_v1(config, max_new_iterations, &mut std::io::stderr())
}

/// [`run_native_expanded_training_v1`] with its operator notes written to
/// `notes`, one whole line per write, so tests can read exactly what the run
/// prints. A note that cannot be written never stops the run.
fn run_native_expanded_training_noting_v1(
    config: &NativeExpandedTrainingRunV1,
    max_new_iterations: Option<usize>,
    notes: &mut dyn Write,
) -> Result<Value, String> {
    let mut projection = config.validate_with_projection_v1()?;
    config.update_backend.require_compiled_v1()?;
    // The read mode belongs to the process (`verified_bytes_cache_v1`), so the
    // run is admitted before its first pinned read: a run without resident
    // reads is refused in a process that has them on instead of silently
    // reading resident. Resident reads turn on only once the arguments below
    // are accepted; until then this invocation reads in the mode the process
    // is in (rereads, for the first resident run of a process, unless another
    // resident run is accepted meanwhile).
    let mut reads = verified_bytes_cache_v1::global_v1()
        .enter_run_v1(config.verified_reads == VerifiedReadsV1::Resident)?;
    // Masked runs compare every update's frozen digest with the initial source's.
    let line_b_frozen_sha256 = config
        .line_b
        .as_ref()
        .map(|_| line_b_frozen_sha256_v1(&config.initial_source))
        .transpose()?;
    check(
        max_new_iterations != Some(0),
        "iteration limit must be positive",
    )?;
    reads.accept_v1();
    let root = &config.output_directory;
    fs::create_dir_all(root).map_err(err)?;
    // OS lock lifetime, not a persisted PID/marker, determines writer ownership.
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(root.join("run.lock"))
        .map_err(err)?;
    lock.try_lock()
        .map_err(|e| format!("run already has an active writer or cannot lock: {e}"))?;
    // Every completion record names the engine that wrote it, outside every
    // digest (`engine_identity_v1`). A start checkpoint written by another
    // engine, or by one that recorded none, is reported on stderr (stdout
    // stays JSON lines) and never refused.
    let engine = crate::engine_identity_v1::engine_identity_v1();
    if let Some(note) = start_checkpoint_engine_note_v1(&config.initial_source, &engine) {
        let _ = notes.write_all(format!("{note}\n").as_bytes());
    }
    // A converted (no-state-digest) run loads its initial source before the
    // plan, which records its validated effective identity and contract. An
    // unconverted run keeps its plan bytes and loads afterwards, as before.
    let want_initial_carried = !root.join("iterations/000000/complete.json").exists()
        && !root.join("completion.json").exists();
    let converted_initial = is_converted_source_v1(&config.initial_source)
        .then(|| load_converted_initial_v1(config, want_initial_carried, &mut projection))
        .transpose()?;
    let input_contract = converted_initial
        .as_ref()
        .map(|initial| initial.record.clone());
    let mut manifest = json!({"schema":SCHEMA, "config":config,
        "git_commit":env!("MTG_KERNEL_BUILD_GIT_HEAD"),
        "tracked_tree_sha256":env!("MTG_KERNEL_BUILD_TRACKED_TREE_SHA256"),
        "feature_contract_digest":FEATURE_CONTRACT_DIGEST_V3,
        "feature_encoding_digest":FEATURE_ENCODING_DIGEST_V3,
        "device":"cpu", "gpu_ordinal":null,
        "implementation_sha256":digest(include_bytes!("native_expanded_training_run_v1.rs"))});
    if let Some(initial) = &converted_initial {
        manifest["feature_contract_digest"] = json!(initial.identity.model.feature_contract_digest);
        manifest["feature_encoding_digest"] = json!(initial.identity.model.feature_encoding_digest);
        manifest["input_contract"] = initial.record.clone();
    }
    // A FlatV7 or FlatV8 run records its declared identity, which its source
    // loader enforces; every other unconverted run keeps its plan bytes.
    if let Some((contract, encoding)) = flat_identity_declared_v1(&config.initial_source) {
        manifest["feature_contract_digest"] = json!(contract);
        manifest["feature_encoding_digest"] = json!(encoding);
    }
    config.update_backend.record_run_execution_v1(&mut manifest);
    record_loss_selection_execution(config, &mut manifest);
    record_collection_execution(config, &mut manifest);
    let manifest_path = root.join("run.json");
    if manifest_path.exists() {
        check(
            read_json(&manifest_path, SMALL_CAP)? == manifest,
            "resume plan or implementation differs",
        )?;
    } else {
        check(
            !root.join("iterations").exists() && !root.join("completion.json").exists(),
            "run artifacts exist without their original plan",
        )?;
        publish(root, "run.json", &manifest)?;
    }
    let iterations_root = root.join("iterations");
    fs::create_dir_all(&iterations_root).map_err(err)?;
    let (mut current_identity, initial_contract, mut carried) = match converted_initial {
        Some(initial) => (
            initial.identity,
            Some(initial.contract_digest),
            initial.carried,
        ),
        None => {
            let loaded = scoped_v1(LoadRoleV1::RunInitial, || {
                load_initial_for_run_v1(
                    &config.initial_source,
                    config.training_math,
                    want_initial_carried,
                    &mut projection,
                )
            })?;
            (loaded.identity, None, loaded.carried)
        }
    };
    // Validate the complete fixed roster before spending episode compute.
    for opponent in &config.opponents {
        check(
            load_opponent_contract_v1(&opponent.source, config.training_math)? == initial_contract,
            "fixed opponent and learner use different no-state-digest contracts",
        )?;
    }
    let mut current = config.initial_source.clone();
    let mut history = Vec::new();
    let mut receipts = Vec::new();
    let mut newly_completed = 0usize;
    let mut stopped_at_ledger = false;
    let recovered_stop_at_usec = config
        .chain_ledger
        .as_ref()
        .map(ChainLedgerOptionsV1::stop_at_usec_v1)
        .transpose()?
        .flatten();
    let mut missing_seen = false;
    for index in 0..config.iterations.len() {
        let directory = iterations_root.join(format!("{index:06}"));
        if !directory.join("complete.json").exists() {
            missing_seen = true;
        } else {
            check(
                !missing_seen,
                "completed iterations are not a contiguous prefix",
            )?;
        }
    }
    check(
        !root.join("completion.json").exists() || !missing_seen,
        "run completion exists with a missing iteration prefix",
    )?;
    for index in 0..config.iterations.len() {
        let directory = iterations_root.join(format!("{index:06}"));
        let complete_path = directory.join("complete.json");
        if let Some(options) = &config.search_targets {
            check(
                complete_path.exists() || !options.packets_directory.join("STOP").exists(),
                "search-target run stopped before its next iteration",
            )?;
        }
        let episodes = resolve_episodes(config, index, &current, &history)?;
        let episode_digest = identity(&episodes)?;
        let e_options = config
            .e_supported
            .as_ref()
            .map(|options| options.teacher_options_v1(index));
        let sq_options = config
            .soft_q
            .as_ref()
            .map(|options| options.teacher_options_v1(index));
        if complete_path.exists() {
            let receipt = read_json(&complete_path, SMALL_CAP)?;
            check(
                receipt["iteration"] == index
                    && receipt["source"] == value(&current)?
                    && receipt["episodes_sha256"] == episode_digest,
                "completed iteration schedule differs",
            )?;
            let collection = parse_pin(&receipt, "collection")?;
            let trajectories = validate_collection(
                &collection,
                &current,
                &episodes,
                &current_identity,
                config.collection_sampler,
                config.training_math,
                input_contract.as_ref(),
                config.trajectory_batch_bytes_v1(),
            )?;
            let update = parse_pin(&receipt, "update")?;
            let (next, after, next_projection) = validate_update(
                &update,
                &current,
                &trajectories,
                &current_identity,
                config.learning_rate,
                config.value_coefficient,
                config.update_backend,
                config.preparation_workers,
                config.max_prepared_tensor_mebibytes,
                crate::expanded_deck_training_v1::preparation_groups_bound_v1(
                    config.trajectory_batch_bytes_v1(),
                ),
                line_b_frozen_sha256.as_deref(),
                e_options.as_ref(),
                sq_options.as_ref(),
                config.search_targets.as_ref().map(|o| (o, index)),
                config.ex1.as_ref().map(|o| (o, index, &collection)),
                config.training_math,
                input_contract.as_ref(),
                &config.loss_selection,
                projection.as_ref(),
            )?;
            check(
                receipt["output_identity"] == value(&after)?,
                "iteration checkpoint identity differs",
            )?;
            // A recovered boundary at or past the source's stop value stops
            // the run before any new work (a relaunch never passes R_i).
            if let (Some(stop), Some(usec)) = (
                recovered_stop_at_usec,
                receipt["chain_ledger"]["usec"].as_u64(),
            ) {
                stopped_at_ledger = usec >= stop;
            }
            carried = None;
            projection = next_projection;
            current = next;
            current_identity = after;
            history.push(current.clone());
            receipts.push(pin(&complete_path)?);
            cache_diagnostics_v1::append_iteration_v1(index, false)?;
            continue;
        }
        if stopped_at_ledger || max_new_iterations.is_some_and(|limit| newly_completed >= limit) {
            break;
        }
        let mut pending_carried: Option<PendingCarriedLearnerV1> = None;
        // Invocation telemetry stays outside immutable iteration receipts. It
        // measures wall time, including verification, and never claims CPU use.
        let iteration_started = Instant::now();
        let mut collection_validation_seconds = 0.0;
        let mut update_validation_seconds = 0.0;
        let mut collection_execution_seconds = 0.0;
        let mut update_execution_seconds = 0.0;
        fs::create_dir_all(&directory).map_err(err)?;
        // Reuse a fully published phase. A checkpoint without update.json is
        // an incomplete attempt and never becomes the next learner source.
        let mut attempts = Vec::new();
        for entry in fs::read_dir(&directory).map_err(err)? {
            let entry = entry.map_err(err)?;
            if let Some(number) = entry
                .file_name()
                .to_str()
                .and_then(|name| name.strip_prefix("attempt-"))
                .and_then(|number| number.parse::<usize>().ok())
            {
                check(
                    entry.file_type().map_err(err)?.is_dir(),
                    "attempt path is not a directory",
                )?;
                attempts.push((number, entry.path()));
            }
        }
        attempts.sort_by_key(|entry| entry.0);
        let mut collection_pin = None;
        let mut update_pin = None;
        // Only a collection fully validated in this invocation may reuse its
        // parsed schedule checks. Its bytes are still reverified after update.
        let mut validated_trajectories = None;
        for (_, attempt) in &attempts {
            let saved_command = attempt.join("collect-command.json");
            if !saved_command.exists() {
                continue;
            }
            let collect_command =
                collection_command(config, index, &current, &episodes, attempt.join("collect"));
            check_saved_collect_command(&saved_command, &collect_command)?;
            let path = attempt.join("collect/collection.json");
            if path.exists() {
                let candidate = pin(&path)?;
                let started = Instant::now();
                validate_collection(
                    &candidate,
                    &current,
                    &episodes,
                    &current_identity,
                    config.collection_sampler,
                    config.training_math,
                    input_contract.as_ref(),
                    config.trajectory_batch_bytes_v1(),
                )?;
                collection_validation_seconds += started.elapsed().as_secs_f64();
                collection_pin = Some(candidate);
            }
            let path = attempt.join("update/update.json");
            if path.exists() {
                let candidate = pin(&path)?;
                let document = read_pin(&candidate)?;
                let referenced_collection = parse_pin(
                    &read_json(&attempt.join("update-input.json"), SMALL_CAP)?,
                    "collection",
                )?;
                let started = Instant::now();
                let trajectories = validate_collection(
                    &referenced_collection,
                    &current,
                    &episodes,
                    &current_identity,
                    config.collection_sampler,
                    config.training_math,
                    input_contract.as_ref(),
                    config.trajectory_batch_bytes_v1(),
                )?;
                collection_validation_seconds += started.elapsed().as_secs_f64();
                let started = Instant::now();
                validate_update(
                    &candidate,
                    &current,
                    &trajectories,
                    &current_identity,
                    config.learning_rate,
                    config.value_coefficient,
                    config.update_backend,
                    config.preparation_workers,
                    config.max_prepared_tensor_mebibytes,
                    crate::expanded_deck_training_v1::preparation_groups_bound_v1(
                        config.trajectory_batch_bytes_v1(),
                    ),
                    line_b_frozen_sha256.as_deref(),
                    e_options.as_ref(),
                    sq_options.as_ref(),
                    config.search_targets.as_ref().map(|o| (o, index)),
                    config
                        .ex1
                        .as_ref()
                        .map(|o| (o, index, &referenced_collection)),
                    config.training_math,
                    input_contract.as_ref(),
                    &config.loss_selection,
                    projection.as_ref(),
                )?;
                update_validation_seconds += started.elapsed().as_secs_f64();
                check(document["complete"] == true, "incomplete update receipt")?;
                collection_pin = Some(referenced_collection);
                update_pin = Some(candidate);
                break;
            }
        }
        if update_pin.is_none() {
            let number = attempts.last().map_or(Ok(0usize), |entry| {
                entry.0.checked_add(1).ok_or("attempt overflow")
            })?;
            let attempt = directory.join(format!("attempt-{number:06}"));
            fs::create_dir(&attempt).map_err(err)?;
            if !attempts.is_empty() {
                let mut log = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(root.join("restarts.log"))
                    .map_err(err)?;
                writeln!(log, "iteration {index}: restart incomplete phase in attempt {number} from the same input state").map_err(err)?;
                log.sync_all().map_err(err)?;
            }
            let collect_command =
                collection_command(config, index, &current, &episodes, attempt.join("collect"));
            publish(&attempt, "collect-command.json", &collect_command)?;
            if collection_pin.is_none() {
                let started = Instant::now();
                execute_collect_with_carried_v1(collect_command, carried.as_ref())?;
                collection_execution_seconds += started.elapsed().as_secs_f64();
                collection_pin = Some(pin(&attempt.join("collect/collection.json"))?);
            }
            let collection = collection_pin.as_ref().unwrap();
            let started = Instant::now();
            let trajectories = validate_collection(
                collection,
                &current,
                &episodes,
                &current_identity,
                config.collection_sampler,
                config.training_math,
                input_contract.as_ref(),
                config.trajectory_batch_bytes_v1(),
            )?;
            collection_validation_seconds += started.elapsed().as_secs_f64();
            validated_trajectories = Some(trajectories.clone());
            publish(
                &attempt,
                "update-input.json",
                &json!({"collection":collection}),
            )?;
            let update_command = match (&config.search_targets, &config.ex1) {
                (_, Some(options)) => ExpandedTrainingCommandV1::Ex1Update {
                    source: current.clone(),
                    trajectories,
                    learning_rate: config.learning_rate,
                    value_coefficient: config.value_coefficient,
                    loss_selection: config.loss_selection,
                    ex1: options.update_options_v1(index, collection.clone()),
                    preparation_workers: (config.preparation_workers > 1)
                        .then_some(config.preparation_workers),
                    max_prepared_tensor_mebibytes: config.max_prepared_tensor_mebibytes,
                    max_trajectory_batch_mebibytes: config.max_trajectory_batch_mebibytes,
                    record_envelope: config.record_envelope,
                    output_directory: attempt.join("update"),
                },
                (Some(options), None) => ExpandedTrainingCommandV1::SearchTargetsUpdate {
                    source: current.clone(),
                    trajectories,
                    learning_rate: config.learning_rate,
                    value_coefficient: config.value_coefficient,
                    loss_selection: config.loss_selection,
                    targets: options.options_v1(index, options.wait_for_packet_v1(index)?),
                    output_directory: attempt.join("update"),
                },
                (None, None) => update_command(
                    config,
                    index,
                    &current,
                    trajectories,
                    attempt.join("update"),
                ),
            };
            publish(&attempt, "update-command.json", &update_command)?;
            let want_next_carried = index + 1 < config.iterations.len()
                && max_new_iterations.is_none_or(|limit| newly_completed + 1 < limit);
            let started = Instant::now();
            let (_, next_carried) =
                execute_update_with_carried_v1(update_command, carried.take(), want_next_carried)?;
            update_execution_seconds += started.elapsed().as_secs_f64();
            pending_carried = next_carried;
            update_pin = Some(pin(&attempt.join("update/update.json"))?);
        } else {
            drop(carried.take());
        }
        let collection = collection_pin.unwrap();
        let update = update_pin.unwrap();
        let started = Instant::now();
        let trajectories = if let Some(trajectories) = validated_trajectories {
            // Hash every referenced file again to reject post-update changes,
            // including any tolerant-collection ledger. Never trust mtime.
            reverify_validated_collection(&collection, &trajectories)?;
            trajectories
        } else {
            validate_collection(
                &collection,
                &current,
                &episodes,
                &current_identity,
                config.collection_sampler,
                config.training_math,
                input_contract.as_ref(),
                config.trajectory_batch_bytes_v1(),
            )?
        };
        collection_validation_seconds += started.elapsed().as_secs_f64();
        let started = Instant::now();
        let (next, after, next_projection) = validate_update(
            &update,
            &current,
            &trajectories,
            &current_identity,
            config.learning_rate,
            config.value_coefficient,
            config.update_backend,
            config.preparation_workers,
            config.max_prepared_tensor_mebibytes,
            crate::expanded_deck_training_v1::preparation_groups_bound_v1(
                config.trajectory_batch_bytes_v1(),
            ),
            line_b_frozen_sha256.as_deref(),
            e_options.as_ref(),
            sq_options.as_ref(),
            config.search_targets.as_ref().map(|o| (o, index)),
            config.ex1.as_ref().map(|o| (o, index, &collection)),
            config.training_math,
            input_contract.as_ref(),
            &config.loss_selection,
            projection.as_ref(),
        )?;
        update_validation_seconds += started.elapsed().as_secs_f64();
        let mut receipt = json!({"schema":"mtg-kernel-native-expanded-iteration/v1", "iteration":index,
            "source":current,"episodes_sha256":episode_digest,"collection":collection,"update":update,
            "output_identity":after,"engine":engine});
        if config.record_process_cpu {
            receipt["driver_process_cpu_seconds"] =
                json!(crate::regret_census_v1::stage4a::process_cpu::seconds()?);
        }
        let ledger = config
            .chain_ledger
            .as_ref()
            .map(ChainLedgerOptionsV1::read_v1)
            .transpose()?;
        if let Some(reading) = &ledger {
            receipt["chain_ledger"] = reading.record.clone();
        }
        if let Some(ledger_pin) = collection_non_natural_ledger_pin(&collection)? {
            receipt["non_natural_ledger"] = value(&ledger_pin)?;
        }
        if e_options.is_some() {
            let document = read_pin(&update)?;
            let e = &document["e_supported"];
            receipt["e_supported"] =
                json!({"packet":e["packet"],"scheduled":e["scheduled"],"valid":e["valid"]});
        }
        if sq_options.is_some() {
            let document = read_pin(&update)?;
            let sq = &document["soft_q"];
            receipt["soft_q"] = json!({"packet":sq["packet"],"scheduled":sq["scheduled"],
                "available":sq["available"]});
        }
        #[cfg(test)]
        if take_fail_before_complete_for_test_v1(index) {
            return Err("failpoint: before complete.json".into());
        }
        receipts.push(publish(&directory, "complete.json", &receipt)?);
        carried = pending_carried.and_then(|pending| pending.commit_v1(&next, &after));
        projection = next_projection;
        current = next;
        current_identity = after;
        history.push(current.clone());
        newly_completed += 1;
        cache_diagnostics_v1::append_iteration_v1(index, true)?;
        #[cfg(test)]
        run_after_iteration_commit_for_test_v1(index, carried.is_some());
        // W5 resume to R_i: stop after the first boundary at or past it.
        if ledger
            .as_ref()
            .is_some_and(|r| r.stop_at_usec.is_some_and(|stop| r.usec >= stop))
        {
            stopped_at_ledger = true;
            carried = None;
        }
        println!(
            "{}",
            json!({"completed_iteration":index,"adam_step":current_identity.adam_step,
            "checkpoint":current.checkpoint,
            "scheduler_timing":{"schema":"phase1-scheduler-wall/v1",
                "scope":"newly_completed_iteration_excludes_initialization_and_completed_prefix_validation",
                "iteration_wall_seconds":iteration_started.elapsed().as_secs_f64(),
                "collection_execution_seconds":collection_execution_seconds,
                "update_execution_seconds":update_execution_seconds,
                "collection_validation_seconds":collection_validation_seconds,
                "update_validation_seconds":update_validation_seconds,
                "cpu_utilization_claim":false}})
        );
    }
    let complete = receipts.len() == config.iterations.len();
    let mut result = json!({"schema":SCHEMA,"complete":complete,"completed_iterations":receipts.len(),
        "planned_iterations":config.iterations.len(),"iterations":receipts,"source":current,
        "actual_identity":current_identity,"device":"cpu","gpu_ordinal":null,
        "loss_identity":config.loss_selection.loss_identity_v1(),"strength_claim":false,
        "engine":engine});
    config.update_backend.record_run_execution_v1(&mut result);
    record_loss_selection_execution(config, &mut result);
    record_collection_execution(config, &mut result);
    let final_path = root.join("completion.json");
    if complete {
        if final_path.exists() {
            let saved = read_json(&final_path, SMALL_CAP)?;
            // The completion names the engine that wrote it. run.json binds
            // the commit and tracked tree, not the clean status, so a rerun by
            // another build of the same plan keeps the saved engine rather
            // than refusing on it.
            match saved.get("engine") {
                Some(recorded) => result["engine"] = recorded.clone(),
                None => {
                    if let Some(fields) = result.as_object_mut() {
                        fields.remove("engine");
                    }
                }
            }
            check(saved == result, "saved run completion differs")?;
        } else {
            publish(root, "completion.json", &result)?;
        }
    } else {
        check(
            !final_path.exists(),
            "completion exists for an incomplete prefix",
        )?;
    }
    drop(lock);
    Ok(result)
}

#[cfg(test)]
type AfterIterationCommitHookV1 = Box<dyn FnMut(usize, bool)>;

#[cfg(test)]
thread_local! {
    static FAIL_BEFORE_COMPLETE_FOR_TEST_V1: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    static AFTER_ITERATION_COMMIT_FOR_TEST_V1: std::cell::RefCell<
        Option<AfterIterationCommitHookV1>,
    > = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn arm_fail_before_complete_for_test_v1(iteration: usize) {
    FAIL_BEFORE_COMPLETE_FOR_TEST_V1.with(|slot| slot.set(Some(iteration)));
}

#[cfg(test)]
fn take_fail_before_complete_for_test_v1(iteration: usize) -> bool {
    FAIL_BEFORE_COMPLETE_FOR_TEST_V1.with(|slot| {
        if slot.get() == Some(iteration) {
            slot.set(None);
            true
        } else {
            false
        }
    })
}

#[cfg(test)]
fn run_after_iteration_commit_for_test_v1(iteration: usize, has_carried: bool) {
    AFTER_ITERATION_COMMIT_FOR_TEST_V1.with(|slot| {
        if let Some(hook) = slot.borrow_mut().as_mut() {
            hook(iteration, has_carried);
        }
    });
}

#[cfg(test)]
mod fixture_bench_v1;

#[cfg(test)]
mod verified_pin_tests;

#[cfg(test)]
mod tests {
    use super::*;
    /// The final state of `portable_math_run_trains_one_state_on_every_system_and_worker_count`,
    /// the same on every system. Native236 and CI39598628050 observe this CPU
    /// regression state after the CR 117.3c/117.5 caster-priority correction.
    /// Paired inputs first differ at an off-turn Mystic trigger in iteration1;
    /// iteration0 and initialization match. Frozen experiment artifacts remain separate.
    const PORTABLE_PARALLEL_RUN_STATE_SHA256_V1: &str =
        "af94495eac0f2c8bd390173327afda86fd007cb81c69ac03cb2a945e80d29439";

    fn temporary_directory(label: &str) -> crate::test_temp_dir_v1::TempTestDir {
        crate::test_temp_dir_v1::TempTestDir::new_v1(&format!("native-expanded-{label}"))
    }

    #[test]
    fn bounded_pinned_parse_and_reverification_reject_changed_bytes() {
        let root = temporary_directory("reverify");
        let trajectory = publish(&root, "trajectory.json", &json!({"episode":1})).unwrap();
        let ledger = publish(&root, "ledger.json", &json!({"entries":[]})).unwrap();
        let collection = publish(
            &root,
            "collection.json",
            &json!({"trajectories":[trajectory], "non_natural_ledger":ledger}),
        )
        .unwrap();
        assert!(read_pin_bounded(&trajectory, 1).is_err());
        assert_eq!(
            read_pin_bounded(&trajectory, ARTIFACT_CAP).unwrap(),
            json!({"episode":1})
        );
        reverify_validated_collection(&collection, std::slice::from_ref(&trajectory)).unwrap();
        fs::write(&trajectory.path, b"{\"episode\":2}").unwrap();
        assert!(read_pin_bounded(&trajectory, ARTIFACT_CAP).is_err());
        assert!(
            reverify_validated_collection(&collection, std::slice::from_ref(&trajectory)).is_err()
        );
        fs::write(&trajectory.path, b"{\"episode\":1}").unwrap();
        fs::write(&ledger.path, b"{\"entries\":[1]}").unwrap();
        assert!(
            reverify_validated_collection(&collection, std::slice::from_ref(&trajectory)).is_err()
        );
        fs::write(&ledger.path, b"{\"entries\":[]}").unwrap();
        fs::write(&collection.path, b"{\"trajectories\":[]}").unwrap();
        assert!(reverify_validated_collection(&collection, &[trajectory]).is_err());
    }

    #[test]
    fn interrupted_stage_is_preserved_and_final_receipt_can_publish() {
        let directory = temporary_directory("stage");
        for name in ["run.json", "complete.json", "completion.json"] {
            let orphan = directory.join(format!(".{name}.stage"));
            fs::write(&orphan, b"interrupted partial bytes").unwrap();
            let expected = json!({"complete":true,"name":name});
            let receipt = publish(&directory, name, &expected).unwrap();
            assert_eq!(read_pin(&receipt).unwrap(), expected);
            assert_eq!(fs::read(&orphan).unwrap(), b"interrupted partial bytes");
            assert!(publish(&directory, name, &json!({"replacement":true})).is_err());
            assert_eq!(read_pin(&receipt).unwrap(), expected);
        }
    }

    #[test]
    fn run_lock_is_exclusive_and_released_by_handle_lifetime() {
        let directory = temporary_directory("lock");
        let first = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(directory.join("run.lock"))
            .unwrap();
        first.try_lock().unwrap();
        let second = OpenOptions::new()
            .read(true)
            .write(true)
            .open(directory.join("run.lock"))
            .unwrap();
        assert!(second.try_lock().is_err());
        drop(first);
        second.try_lock().unwrap();
    }

    fn schedule() -> NativeExpandedTrainingRunV1 {
        let source: ExpandedModelSourceV1 = serde_json::from_value(json!({
            "play_import":{"path":std::env::temp_dir().join("input.json"),"sha256":"a".repeat(64)},
            "feature_transfer":{"expected_feature_contract_digest":FEATURE_CONTRACT_DIGEST_V3,
                "expected_feature_encoding_digest":FEATURE_ENCODING_DIGEST_V3},"checkpoint":null
        }))
        .unwrap();
        let list = |id: &str| {
            let registration =
                crate::sideboard::checked_in_pauper_registered_deck_by_id_v1(id).unwrap();
            let cards = registration.registered_configuration();
            crate::expanded_deck_training_v1::ExpandedDeckListV1 {
                label: id.into(),
                mainboard: cards.mainboard().to_vec(),
                sideboard: cards.sideboard().to_vec(),
            }
        };
        let registered = [list("Affinity"), list("Elves")];
        NativeExpandedTrainingRunV1 {
            card_semantics: None,
            schema: SCHEMA.into(),
            initial_source: source.clone(),
            opponents: vec![NamedExpandedOpponentV1 {
                id: "archive".into(),
                source,
            }],
            iterations: vec![ExpandedRunIterationV1 {
                episodes: vec![ScheduledExpandedEpisodeV1 {
                    episode: ExpandedEpisodeV1 {
                        id: "first".into(),
                        seed: 1,
                        starting_player: 0,
                        learner_seat: 0,
                        registered: registered.clone(),
                        selected: registered,
                        postboard: false,
                        max_physical_decisions: 4000,
                        max_policy_steps: 40000,
                        max_stack_objects: None,
                        opponent: None,
                        opponent_kind: None,
                        opponent_search: None,
                        runtime_rules: None,
                        combat_decisions: Default::default(),
                        reset: None,
                        opening: None,
                        mulligan_modes: None,
                        priority_windows: None,
                        london_keep_offset: None,
                        deck_format: None,
                    },
                    opponent: ExpandedOpponentAssignmentV1::Fixed {
                        id: "archive".into(),
                    },
                }],
            }],
            record_format: Default::default(),
            record_envelope: Default::default(),
            verified_reads: Default::default(),
            learning_rate: 0.00001,
            value_coefficient: 0.5,
            update_backend: ExpandedUpdateBackendV1::Cpu,
            loss_selection: ExpandedLossSelectionV1::default(),
            update_backward_execution: UpdateBackwardExecutionV1::Sequential,
            collection_workers: 1,
            preparation_workers: 1,
            max_non_natural_episode_fraction: 0.0,
            max_prepared_tensor_mebibytes: DEFAULT_MAX_PREPARED_TENSOR_MEBIBYTES,
            max_trajectory_batch_mebibytes: DEFAULT_MAX_TRAJECTORY_BATCH_MEBIBYTES,
            collection_sampler: CollectionSamplerV1::Legacy,
            training_math: TrainingMathV1::PlatformLibm,
            line_b: None,
            e_supported: None,
            soft_q: None,
            search_targets: None,
            ex1: None,
            record_process_cpu: false,
            chain_ledger: None,
            trajectory_format: Default::default(),
            output_directory: std::env::temp_dir().join("native-expanded-validation-only"),
        }
    }

    /// `schedule()` with both seats' registered and selected lists replaced
    /// and the episode's deck format set.
    fn deck_format_schedule(
        lists: [crate::expanded_deck_training_v1::ExpandedDeckListV1; 2],
        deck_format: Option<crate::sideboard::DeckFormatV1>,
    ) -> NativeExpandedTrainingRunV1 {
        let mut run = schedule();
        let episode = &mut run.iterations[0].episodes[0].episode;
        episode.registered = lists.clone();
        episode.selected = lists;
        episode.deck_format = deck_format;
        run
    }

    /// The first `main` mainboard and `side` sideboard cards of the
    /// schedule's two decks.
    fn deck_format_lists(
        main: usize,
        side: usize,
    ) -> [crate::expanded_deck_training_v1::ExpandedDeckListV1; 2] {
        schedule().iterations[0].episodes[0]
            .episode
            .registered
            .clone()
            .map(|mut list| {
                list.mainboard.truncate(main);
                list.sideboard.truncate(side);
                list
            })
    }

    #[test]
    fn run_validation_deck_format_limited40_admits_forty_card_decks_only_with_the_field() {
        let limited = Some(crate::sideboard::DeckFormatV1::Limited40V1);
        let error = deck_format_schedule(deck_format_lists(40, 0), None)
            .validate_v1()
            .unwrap_err();
        assert!(error.contains("must contain exactly 60 cards"), "{error}");
        for side in [0, 7, 15] {
            deck_format_schedule(deck_format_lists(40, side), limited)
                .validate_v1()
                .unwrap();
        }
        deck_format_schedule(deck_format_lists(60, 15), limited)
            .validate_v1()
            .unwrap();

        let error = deck_format_schedule(deck_format_lists(39, 0), limited)
            .validate_v1()
            .unwrap_err();
        assert!(
            error.contains("limited40-v1") && error.contains("got 39"),
            "{error}"
        );
        let mut one_selected = deck_format_schedule(deck_format_lists(40, 1), limited);
        let episode = &mut one_selected.iterations[0].episodes[0].episode;
        episode.postboard = true;
        episode.selected[1].mainboard.pop();
        assert!(one_selected.validate_v1().unwrap_err().contains("got 39"));
        let mut long_side = deck_format_lists(40, 15);
        for list in &mut long_side {
            let extra = list.mainboard.pop().unwrap();
            list.sideboard.push(extra);
            list.mainboard.push(list.mainboard[0]);
        }
        assert!(deck_format_schedule(long_side, limited)
            .validate_v1()
            .unwrap_err()
            .contains("at most 15"));
    }

    /// Review finding 1 at run validation: the registered and selected
    /// multisets compare at full width (40 and 296 Forests were equal as
    /// `u8` counts), and the format's 10,000-card boundary is admitted while
    /// 10,001 is refused.
    #[test]
    fn run_validation_deck_format_limited40_counts_copies_at_full_width() {
        let limited = Some(crate::sideboard::DeckFormatV1::Limited40V1);
        let forest = crate::card_def::card_id_by_name("Forest").unwrap();
        let forests = |count: usize| crate::expanded_deck_training_v1::ExpandedDeckListV1 {
            label: "Forests".into(),
            mainboard: vec![forest; count],
            sideboard: Vec::new(),
        };
        let mut wrapped = deck_format_schedule([forests(40), forests(40)], limited);
        let episode = &mut wrapped.iterations[0].episodes[0].episode;
        episode.postboard = true;
        episode.selected[0] = forests(296);
        let error = wrapped.validate_v1().unwrap_err();
        assert!(error.contains("registered 75"), "{error}");

        deck_format_schedule([forests(10_000), forests(10_000)], limited)
            .validate_v1()
            .unwrap();
        let error = deck_format_schedule([forests(10_000), forests(10_001)], limited)
            .validate_v1()
            .unwrap_err();
        assert!(error.contains("got 10001"), "{error}");
    }

    /// The absent field writes no key and the run config round-trips at
    /// this head; that the bytes equal the parent's is the node receipt's
    /// check, not this test's.
    #[test]
    fn run_config_deck_format_absent_writes_no_key_and_unknown_is_refused() {
        let absent = schedule();
        let text = serde_json::to_string(&absent).unwrap();
        assert!(!text.contains("deck_format"));
        let parsed = NativeExpandedTrainingRunV1::from_json_v1(&text).unwrap();
        assert_eq!(serde_json::to_string(&parsed).unwrap(), text);
        assert_eq!(parsed.iterations[0].episodes[0].episode.deck_format, None);

        let present = deck_format_schedule(
            deck_format_lists(40, 0),
            Some(crate::sideboard::DeckFormatV1::Limited40V1),
        );
        let mut value = serde_json::to_value(&present).unwrap();
        assert_eq!(
            value["iterations"][0]["episodes"][0]["episode"]["deck_format"],
            json!("limited40-v1")
        );
        let parsed = NativeExpandedTrainingRunV1::from_json_v1(&value.to_string()).unwrap();
        parsed.validate_v1().unwrap();
        assert_eq!(serde_json::to_value(&parsed).unwrap(), value);
        for bad in [json!("limited40-v2"), json!("limited40"), json!(40)] {
            value["iterations"][0]["episodes"][0]["episode"]["deck_format"] = bad.clone();
            assert!(
                NativeExpandedTrainingRunV1::from_json_v1(&value.to_string()).is_err(),
                "{bad}"
            );
        }
    }

    /// Two 40-card decks of Full cube cards: refused today with "must
    /// contain exactly 60 cards", admitted with the field.
    #[cfg(feature = "eternal-fixtures")]
    #[test]
    fn run_validation_deck_format_limited40_admits_two_forty_card_cube_decks() {
        let lists =
            crate::expanded_deck_training_v1::tests::deck_format_tests::cube_forty_card_lists();
        let error = deck_format_schedule(lists.clone(), None)
            .validate_v1()
            .unwrap_err();
        assert!(error.contains("must contain exactly 60 cards"), "{error}");
        deck_format_schedule(lists, Some(crate::sideboard::DeckFormatV1::Limited40V1))
            .validate_v1()
            .unwrap();
    }

    #[test]
    fn collection_workers_preserve_serial_defaults_and_bind_parallel_resume() {
        let serial = schedule();
        let serial_value = value(&serial).unwrap();
        assert!(serial_value.get("collection_workers").is_none());
        let restored: NativeExpandedTrainingRunV1 =
            serde_json::from_value(serial_value.clone()).unwrap();
        assert_eq!(restored.collection_workers, 1);
        assert_eq!(value(&restored).unwrap(), serial_value);
        let mut execution = json!({"device":"cpu"});
        record_collection_execution(&serial, &mut execution);
        assert_eq!(execution, json!({"device":"cpu"}));

        let episodes = resolve_episodes(&serial, 0, &serial.initial_source, &[]).unwrap();
        let output = serial.output_directory.join("collect");
        let serial_command = value(&collection_command(
            &serial,
            0,
            &serial.initial_source,
            &episodes,
            output.clone(),
        ))
        .unwrap();
        assert_eq!(serial_command["mode"], "collect");

        let mut parallel = serial.clone();
        parallel.collection_workers = 4;
        parallel.validate_v1().unwrap();
        assert_ne!(identity(&serial).unwrap(), identity(&parallel).unwrap());
        let parallel_command = value(&collection_command(
            &parallel,
            0,
            &parallel.initial_source,
            &episodes,
            output,
        ))
        .unwrap();
        assert_eq!(parallel_command["mode"], "collect_parallel");
        assert_eq!(parallel_command["workers"], 4);
        assert_eq!(parallel_command["source"], serial_command["source"]);
        assert_eq!(parallel_command["episodes"], serial_command["episodes"]);
        record_collection_execution(&parallel, &mut execution);
        assert_eq!(
            execution["collection_backend"],
            "native-cpu-parallel-episodes-v1"
        );
        assert_eq!(execution["collection_workers_requested"], 4);
        parallel.collection_workers = 0;
        assert!(parallel.validate_v1().is_err());
        parallel.collection_workers = 1025;
        assert!(parallel.validate_v1().is_err());
    }

    /// An interrupted attempt's saved collection command matches the one a
    /// resume rebuilds, also for an f32 field without an exact decimal form
    /// (max_non_natural_episode_fraction 0.2, as D1 runs use). A direct
    /// `to_value` widens it to 0.20000000298023224 and once refused every
    /// such resume.
    #[test]
    fn saved_collection_command_matches_on_resume_with_f32_fields() {
        let mut config = schedule();
        config.max_non_natural_episode_fraction = 0.2;
        config.collection_workers = 4;
        let episodes = resolve_episodes(&config, 0, &config.initial_source, &[]).unwrap();
        let attempt = crate::test_temp_dir_v1::TempTestDir::new_v1("rt1-saved-command");
        let command = collection_command(
            &config,
            0,
            &config.initial_source,
            &episodes,
            attempt.join("collect"),
        );
        publish(&attempt, "collect-command.json", &command).unwrap();
        let saved = attempt.join("collect-command.json");
        assert_ne!(
            read_json(&saved, SMALL_CAP).unwrap(),
            value(&command).unwrap(),
            "the direct form widens the f32"
        );
        // The resume's own check accepts it, and still refuses a changed command.
        check_saved_collect_command(&saved, &command).unwrap();
        let mut other = config.clone();
        other.max_non_natural_episode_fraction = 0.25;
        let changed = collection_command(
            &other,
            0,
            &config.initial_source,
            &episodes,
            attempt.join("collect"),
        );
        assert!(check_saved_collect_command(&saved, &changed).is_err());
        let _ = fs::remove_dir_all(&attempt);
    }

    #[test]
    fn preparation_workers_preserve_serial_wire_and_bind_parallel_resume() {
        let serial = schedule();
        let serial_value = value(&serial).unwrap();
        assert!(serial_value.get("preparation_workers").is_none());
        let restored: NativeExpandedTrainingRunV1 =
            serde_json::from_value(serial_value.clone()).unwrap();
        assert_eq!(restored.preparation_workers, 1);
        assert_eq!(value(&restored).unwrap(), serial_value);
        let trajectories = vec![PinnedFileV1 {
            path: serial.output_directory.join("trajectory.json"),
            sha256: "b".repeat(64),
        }];
        let output = serial.output_directory.join("update");
        let serial_command = value(&update_command(
            &serial,
            0,
            &serial.initial_source,
            trajectories.clone(),
            output.clone(),
        ))
        .unwrap();
        assert_eq!(serial_command["mode"], "update");
        let mut parallel = serial.clone();
        parallel.preparation_workers = 4;
        parallel.validate_v1().unwrap();
        assert_ne!(identity(&serial).unwrap(), identity(&parallel).unwrap());
        let mut parallel_command = value(&update_command(
            &parallel,
            0,
            &parallel.initial_source,
            trajectories,
            output,
        ))
        .unwrap();
        assert_eq!(parallel_command["mode"], "update_prepared");
        assert_eq!(
            parallel_command
                .as_object_mut()
                .unwrap()
                .remove("preparation_workers"),
            Some(json!(4))
        );
        parallel_command["mode"] = json!("update");
        assert_eq!(parallel_command, serial_command);
        for invalid in [0, 33, usize::MAX] {
            parallel.preparation_workers = invalid;
            assert!(parallel.validate_v1().is_err());
        }
    }

    #[test]
    fn max_prepared_tensor_mebibytes_preserves_wire_and_validates() {
        let plan = schedule();
        let wire = value(&plan).unwrap();
        assert!(wire.get("max_prepared_tensor_mebibytes").is_none());
        let decoded: NativeExpandedTrainingRunV1 = serde_json::from_value(wire).unwrap();
        assert_eq!(decoded.max_prepared_tensor_mebibytes, 256);
        let mut raised = schedule();
        raised.preparation_workers = 4;
        raised.max_prepared_tensor_mebibytes = 1024;
        let wire = value(&raised).unwrap();
        assert_eq!(wire["max_prepared_tensor_mebibytes"], json!(1024));
        raised.validate_v1().unwrap();
        let mut serial = schedule();
        serial.max_prepared_tensor_mebibytes = 1024;
        assert!(serial
            .validate_v1()
            .unwrap_err()
            .contains("prepared updates only"));
        let mut out_of_range = schedule();
        out_of_range.preparation_workers = 4;
        out_of_range.max_prepared_tensor_mebibytes = 8192;
        assert!(out_of_range
            .validate_v1()
            .unwrap_err()
            .contains("64..=4096"));
        let mut manifest = json!({});
        record_collection_execution(&raised, &mut manifest);
        assert_eq!(manifest["max_prepared_tensor_mebibytes"], json!(1024));
        let mut default_manifest = json!({});
        record_collection_execution(&schedule(), &mut default_manifest);
        assert!(default_manifest
            .get("max_prepared_tensor_mebibytes")
            .is_none());
        match update_command(
            &raised,
            0,
            &raised.initial_source,
            Vec::new(),
            PathBuf::new(),
        ) {
            ExpandedTrainingCommandV1::UpdatePrepared {
                max_prepared_tensor_mebibytes,
                ..
            } => assert_eq!(max_prepared_tensor_mebibytes, 1024),
            _ => panic!("prepared run must issue a prepared update"),
        }
        let legacy = json!({"update_preparation": {"schema": "mtg-kernel-ordered-update-preparation/v1",
            "requested_workers": 4, "physical_group_jobs": 10, "started_workers": 4}});
        validate_preparation_execution(&legacy, 4, 256, 65_536).unwrap();
        assert!(validate_preparation_execution(&legacy, 4, 1024, 65_536)
            .unwrap_err()
            .contains("preparation bound differs"));
        let recorded = json!({"update_preparation": {"schema": "mtg-kernel-ordered-update-preparation/v1",
            "requested_workers": 4, "physical_group_jobs": 10, "started_workers": 4,
            "max_decoded_tensor_bytes": 1024u64 * 1024 * 1024}});
        validate_preparation_execution(&recorded, 4, 1024, 65_536).unwrap();
        assert!(validate_preparation_execution(&recorded, 4, 256, 65_536).is_err());
        // The recovered job count is bounded by the run's group bound, which
        // follows `max_trajectory_batch_mebibytes` (65,536 by default).
        let large = json!({"update_preparation": {"schema": "mtg-kernel-ordered-update-preparation/v1",
            "requested_workers": 4, "physical_group_jobs": 70_000, "started_workers": 4}});
        assert!(validate_preparation_execution(&large, 4, 256, 65_536).is_err());
        validate_preparation_execution(&large, 4, 256, 262_144).unwrap();
        let mut raised = schedule();
        raised.preparation_workers = 4;
        raised.max_trajectory_batch_mebibytes = 2048;
        assert_eq!(
            crate::expanded_deck_training_v1::preparation_groups_bound_v1(
                raised.trajectory_batch_bytes_v1()
            ),
            262_144
        );
        assert_eq!(
            crate::expanded_deck_training_v1::preparation_groups_bound_v1(
                schedule().trajectory_batch_bytes_v1()
            ),
            65_536
        );
    }

    /// `max_trajectory_batch_mebibytes`: absent is 512 and never serialized,
    /// so an existing config keeps its wire bytes and identity; an explicit
    /// 512 shares those bytes; 1..=16384 is admitted on prepared runs; zero,
    /// anything above 16384 and a serial run are refused; a raised bound is
    /// recorded in run.json, reaches collection validation and reaches the
    /// prepared update command.
    #[test]
    fn max_trajectory_batch_mebibytes_preserves_wire_and_validates() {
        let plan = schedule();
        let wire = value(&plan).unwrap();
        assert!(wire.get("max_trajectory_batch_mebibytes").is_none());
        let decoded: NativeExpandedTrainingRunV1 = serde_json::from_value(wire).unwrap();
        assert_eq!(decoded.max_trajectory_batch_mebibytes, 512);
        assert_eq!(decoded.trajectory_batch_bytes_v1(), ARTIFACT_CAP);
        let mut explicit = schedule();
        explicit.max_trajectory_batch_mebibytes = 512;
        assert_eq!(identity(&explicit).unwrap(), identity(&plan).unwrap());
        assert_eq!(
            serde_json::to_vec(&explicit).unwrap(),
            serde_json::to_vec(&plan).unwrap()
        );
        let prepared = |mebibytes| {
            let mut config = schedule();
            config.preparation_workers = 4;
            config.max_trajectory_batch_mebibytes = mebibytes;
            config
        };
        for admitted in [1, 511, 513, 2048, 4096, 16384] {
            prepared(admitted).validate_v1().unwrap();
        }
        for refused in [0, 16385, usize::MAX] {
            assert_eq!(
                prepared(refused).validate_v1().unwrap_err(),
                "max_trajectory_batch_mebibytes must be in 1..=16384"
            );
        }
        let raised = prepared(2048);
        assert_eq!(raised.trajectory_batch_bytes_v1(), 2048 << 20);
        let wire = value(&raised).unwrap();
        assert_eq!(wire["max_trajectory_batch_mebibytes"], json!(2048));
        assert_ne!(
            identity(&raised).unwrap(),
            identity(&prepared(512)).unwrap()
        );
        let mut serial = schedule();
        serial.max_trajectory_batch_mebibytes = 2048;
        assert!(serial
            .validate_v1()
            .unwrap_err()
            .contains("max_trajectory_batch_mebibytes applies to prepared updates only"));
        // The entities update reads its rows without preparation: serial
        // entities runs may raise the bound.
        let mut entities = serial.clone();
        entities.initial_source.e_learner =
            Some(Box::new(crate::expanded_deck_training_v1::e_learner_v1::ELearnerSourceV1 {
                schema: crate::expanded_deck_training_v1::e_learner_v1::E_LEARNER_SOURCE_SCHEMA_V1.into(),
                initial: PinnedFileV1 {
                    path: std::env::temp_dir().join("entities-initial.bin"),
                    sha256: "b".repeat(64),
                },
            }));
        entities.loss_selection = serde_json::from_value(json!({
            "kind": "gae_advantage_value_v1", "gamma": 1.0, "lambda": 0.9, "entropy_coefficient": 0.0
        }))
        .unwrap();
        entities.validate_v1().unwrap();
        assert_eq!(entities.trajectory_batch_bytes_v1(), 2048 << 20);
        let command = |config: &NativeExpandedTrainingRunV1| {
            update_command(config, 0, &config.initial_source, vec![], std::env::temp_dir().join("update"))
        };
        assert!(matches!(
            command(&entities),
            ExpandedTrainingCommandV1::UpdatePrepared {
                preparation_workers: 1,
                max_trajectory_batch_mebibytes: 2048,
                ..
            }
        ));
        let mut default_entities = entities.clone();
        default_entities.max_trajectory_batch_mebibytes = DEFAULT_MAX_TRAJECTORY_BATCH_MEBIBYTES;
        assert!(matches!(command(&default_entities), ExpandedTrainingCommandV1::Update { .. }));
        let mut manifest = json!({});
        record_collection_execution(&raised, &mut manifest);
        assert_eq!(manifest["max_trajectory_batch_mebibytes"], json!(2048));
        let mut default_manifest = json!({});
        record_collection_execution(&schedule(), &mut default_manifest);
        assert!(default_manifest
            .get("max_trajectory_batch_mebibytes")
            .is_none());
        let default_prepared = prepared(512);
        for (config, expected) in [(&raised, 2048), (&default_prepared, 512)] {
            let command = update_command(
                config,
                0,
                &config.initial_source,
                Vec::new(),
                PathBuf::new(),
            );
            let wire = value(&command).unwrap();
            assert_eq!(
                wire.get("max_trajectory_batch_mebibytes").is_some(),
                expected != 512
            );
            match command {
                ExpandedTrainingCommandV1::UpdatePrepared {
                    max_trajectory_batch_mebibytes,
                    ..
                } => assert_eq!(max_trajectory_batch_mebibytes, expected),
                _ => panic!("prepared run must issue a prepared update"),
            }
        }
        // Collection validation enforces the run's batch bound before opening
        // any sealed trajectory file.
        let root = crate::test_temp_dir_v1::TempTestDir::new_v1("run-collection-batch-bound");
        let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0xe0];
        frame.extend_from_slice(&(300u64 << 20).to_le_bytes());
        frame.extend_from_slice(&[0x01, 0x00, 0x00]);
        let pins: Vec<PinnedFileV1> = (0..2)
            .map(|index| {
                let path = root.join(format!("episode-{index:04}.json"));
                fs::write(&path, &frame).unwrap();
                PinnedFileV1 {
                    path,
                    sha256: digest(&frame),
                }
            })
            .collect();
        let mut two = schedule();
        let mut second = two.iterations[0].episodes[0].clone();
        second.episode.id = "second".into();
        two.iterations[0].episodes.push(second);
        let episodes = resolve_episodes(&two, 0, &two.initial_source, &[]).unwrap();
        let doc = json!({"trajectories": pins});
        assert_eq!(
            validate_collection_episodes_bounded_v1(
                &doc,
                &episodes,
                None,
                TrainingMathV1::PlatformLibm,
                None,
                ARTIFACT_CAP,
            )
            .unwrap_err(),
            "trajectory batch exceeds 512 MiB CPU ingestion bound"
        );
        assert_eq!(
            validate_collection_episodes_bounded_v1(
                &doc,
                &episodes,
                None,
                TrainingMathV1::PlatformLibm,
                None,
                500 << 20,
            )
            .unwrap_err(),
            "trajectory batch exceeds 500 MiB CPU ingestion bound"
        );
        let admitted_err = validate_collection_episodes_bounded_v1(
            &doc,
            &episodes,
            None,
            TrainingMathV1::PlatformLibm,
            None,
            600 << 20,
        )
        .unwrap_err();
        assert!(
            !admitted_err.contains("CPU ingestion bound"),
            "600 MiB bound should admit two 300 MiB frames before opening: {admitted_err}"
        );
    }

    /// A non-default `max_trajectory_batch_mebibytes` (513 MiB, so 65,664
    /// physical groups) through the run driver. The `Ex1Update` it issues
    /// carries the key and runs on a batch one byte over the default batch
    /// bound; each of the driver's five `validate_collection` calls admits
    /// that batch; and each of its three `validate_update` calls admits a
    /// recovered receipt of 65,600 physical groups. With the historical
    /// 512 MiB or 65,536 at any of them the run fails there: the last block
    /// shows those bounds refusing this batch and this receipt. The chain
    /// and first game are those of
    /// `w5_ex1_prepared_and_sealed_run_matches_serial_states`.
    #[test]
    fn run_driver_forwards_max_trajectory_batch_mebibytes_to_ex1_and_recovery() {
        use crate::expanded_deck_training_v1::{execute_v1, RecordEnvelopeV1};
        let gae = ExpandedLossSelectionV1::GaeAdvantageValueV1 {
            gamma: 1.0,
            lambda: 0.9,
            entropy_coefficient: 0.0,
            pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1::default(),
        };
        let (root, mut config) = real_two_iteration_config_v1(
            "batch-bound-ex1-recovery",
            gae,
            ExpandedUpdateBackendV1::Cpu,
        );
        // One update of two games: two files hold more than the default
        // batch bound, each within one file's own 512 MiB.
        config.iterations.truncate(1);
        let mut second = config.iterations[0].episodes[0].clone();
        second.episode.id = "batch-bound-ex1-recovery-iter-0-second".into();
        second.episode.seed += 1_000;
        config.iterations[0].episodes.push(second);
        config.preparation_workers = 2;
        config.max_trajectory_batch_mebibytes = 513;
        config.ex1 = Some(Ex1RunOptionsV1 {
            run: "w5/chain-prep-test".into(),
            update_offset: 0,
            coefficient: 1.0,
            cap: crate::expanded_deck_training_v1::search_targets_v1::SearchTargetCapV1::Ratio {
                kappa: 2.0,
            },
            w5: Some(W5RunOptionsV1 {
                budget: 1_500,
                key_memo_mib: 512,
            }),
        });
        config.validate_v1().unwrap();
        let groups_bound = crate::expanded_deck_training_v1::preparation_groups_bound_v1(
            config.trajectory_batch_bytes_v1(),
        );
        assert_eq!(groups_bound, 65_664);
        let run = || run_native_expanded_training_v1(&config, None).unwrap();
        let iteration = config.output_directory.join("iterations").join("000000");
        let attempt = |number: usize| iteration.join(format!("attempt-{number:06}"));
        let update_command = |number: usize| {
            read_json(&attempt(number).join("update-command.json"), SMALL_CAP).unwrap()
        };
        let update_path = |number: usize| attempt(number).join("update").join("update.json");
        let forget_completion =
            || fs::remove_file(config.output_directory.join("completion.json")).unwrap();

        // 1. A fresh run issues `Ex1Update` with the run's key.
        let initial = run();
        assert_eq!(initial["complete"], true);
        let command = update_command(0);
        assert_eq!(command["mode"], "ex1_update");
        assert_eq!(command["max_trajectory_batch_mebibytes"], 513);
        let after = read_json(&update_path(0), SMALL_CAP).unwrap()["after_state_sha256"].clone();
        assert!(after.is_string());
        assert_eq!(initial["actual_identity"]["state_sha256"], after);

        // 2. The collected games again, in place, as sealed files whose
        // records (each game followed by spaces, which parse to the same
        // game) total one byte over the default batch bound, with the update
        // removed. The resumed run validates that collection where it reuses
        // the attempt and again before its update, and its `Ex1Update`
        // reaches the first update's state.
        let collection_path = attempt(0).join("collect").join("collection.json");
        let mut collection = read_json(&collection_path, SMALL_CAP).unwrap();
        let trajectories: Vec<PinnedFileV1> =
            serde_json::from_value(collection["trajectories"].clone()).unwrap();
        assert_eq!(trajectories.len(), 2);
        let games: Vec<Vec<u8>> = trajectories
            .iter()
            .map(|pin| fs::read(&pin.path).unwrap())
            .collect();
        let played: u64 = games.iter().map(|bytes| bytes.len() as u64).sum();
        let spaces = ARTIFACT_CAP + 1 - played;
        let padded: Vec<PinnedFileV1> = trajectories
            .into_iter()
            .zip(games)
            .zip([spaces / 2, spaces - spaces / 2])
            .map(|((pin, mut bytes), count)| {
                bytes.resize(bytes.len() + count as usize, b' ');
                let sealed = RecordEnvelopeV1::Zstd1.seal_owned_v1(bytes).unwrap();
                fs::write(&pin.path, &sealed).unwrap();
                PinnedFileV1 {
                    path: pin.path,
                    sha256: digest(&sealed),
                }
            })
            .collect();
        collection["trajectories"] = json!(padded);
        fs::write(&collection_path, serde_json::to_vec(&collection).unwrap()).unwrap();
        fs::remove_dir_all(attempt(0).join("update")).unwrap();
        for name in ["update-input.json", "update-command.json"] {
            fs::remove_file(attempt(0).join(name)).unwrap();
        }
        fs::remove_file(iteration.join("complete.json")).unwrap();
        forget_completion();
        let resumed = run();
        assert_eq!(resumed["complete"], true);
        let command = update_command(1);
        assert_eq!(command["mode"], "ex1_update");
        assert_eq!(command["max_trajectory_batch_mebibytes"], 513);
        let mut receipt = read_json(&update_path(1), SMALL_CAP).unwrap();
        assert_eq!(receipt["after_state_sha256"], after);

        // The command the driver issued for that batch, executed directly:
        // without the key it is refused with the historical error, and with
        // a lower bound it names that bound.
        let issued_with_bound = |mebibytes: Option<usize>, name: &str| {
            let mut issued = update_command(1);
            let members = issued.as_object_mut().unwrap();
            match mebibytes {
                Some(mebibytes) => {
                    members.insert("max_trajectory_batch_mebibytes".into(), json!(mebibytes))
                }
                None => members.remove("max_trajectory_batch_mebibytes"),
            };
            members.insert("output_directory".into(), json!(root.join(name)));
            execute_v1(serde_json::from_value(issued).unwrap())
        };
        assert_eq!(
            issued_with_bound(None, "command-default").unwrap_err(),
            "trajectory batch exceeds 512 MiB CPU ingestion bound"
        );
        assert_eq!(
            issued_with_bound(Some(1), "command-small").unwrap_err(),
            "trajectory batch exceeds 1 MiB CPU ingestion bound"
        );

        // 3. The resumed attempt's receipt with more physical groups than
        // the historical bound, and the iteration's receipt removed: the next
        // run recovers the attempt, checking the collection and the update
        // where it reuses them and again before the iteration's receipt.
        receipt["update_preparation"]["physical_group_jobs"] = json!(65_600);
        fs::write(update_path(1), serde_json::to_vec(&receipt).unwrap()).unwrap();
        fs::remove_file(iteration.join("complete.json")).unwrap();
        forget_completion();
        let recovered = run();
        assert_eq!(recovered["complete"], true);
        assert_eq!(recovered["actual_identity"]["state_sha256"], after);

        // 4. With the iteration's receipt kept and only the run's completion
        // removed, the next run recovers the completed iteration from that
        // receipt, checking the same collection and update there.
        forget_completion();
        let recovered = run();
        assert_eq!(recovered["complete"], true);
        assert_eq!(recovered["actual_identity"]["state_sha256"], after);

        // The same checks of that collection and that receipt, as the driver
        // names them, pass at the run's bounds and are refused at the
        // historical ones.
        let receipt = read_json(&iteration.join("complete.json"), SMALL_CAP).unwrap();
        let collection = parse_pin(&receipt, "collection").unwrap();
        let update = parse_pin(&receipt, "update").unwrap();
        let episodes = resolve_episodes(&config, 0, &config.initial_source, &[]).unwrap();
        let before = load_initial_for_run_v1(
            &config.initial_source,
            config.training_math,
            false,
            &mut None,
        )
        .unwrap()
        .identity;
        let collection_within = |batch_bytes: u64| {
            validate_collection(
                &collection,
                &config.initial_source,
                &episodes,
                &before,
                config.collection_sampler,
                config.training_math,
                None,
                batch_bytes,
            )
        };
        assert_eq!(
            collection_within(config.trajectory_batch_bytes_v1()).unwrap(),
            padded
        );
        assert_eq!(
            collection_within(ARTIFACT_CAP).unwrap_err(),
            "trajectory batch exceeds 512 MiB CPU ingestion bound"
        );
        let update_within = |max_preparation_groups: usize| {
            validate_update(
                &update,
                &config.initial_source,
                &padded,
                &before,
                config.learning_rate,
                config.value_coefficient,
                config.update_backend,
                config.preparation_workers,
                config.max_prepared_tensor_mebibytes,
                max_preparation_groups,
                None,
                None,
                None,
                None,
                config.ex1.as_ref().map(|options| (options, 0, &collection)),
                config.training_math,
                None,
                &config.loss_selection,
                None,
            )
        };
        update_within(groups_bound).unwrap();
        assert_eq!(
            update_within(65_536).unwrap_err(),
            "recovered update preparation differs from run configuration"
        );
    }

    /// The default record format (`auto`, an absent field) keeps the config's
    /// wire bytes and identity: it is never serialized. An explicit `"v1"` or
    /// `"v2"` is serialized and is a different config.
    #[test]
    fn record_format_default_preserves_the_config_wire_and_identity() {
        use crate::expanded_deck_training_v1::CheckpointRecordFormatV1 as Format;
        let default = schedule();
        assert!(default.record_format.is_auto());
        let default_value = value(&default).unwrap();
        assert!(default_value.get("record_format").is_none());
        let restored: NativeExpandedTrainingRunV1 =
            serde_json::from_value(default_value.clone()).unwrap();
        assert!(restored.record_format.is_auto());
        assert_eq!(value(&restored).unwrap(), default_value);
        assert_eq!(identity(&restored).unwrap(), identity(&default).unwrap());
        for (format, name) in [(Format::V1, "v1"), (Format::V2, "v2")] {
            let mut explicit = default.clone();
            explicit.record_format = format;
            let explicit_value = value(&explicit).unwrap();
            assert_eq!(explicit_value["record_format"], name);
            assert_ne!(identity(&explicit).unwrap(), identity(&default).unwrap());
            // Without the member it is the default's bytes again.
            let mut stripped = explicit_value.clone();
            stripped.as_object_mut().unwrap().remove("record_format");
            assert_eq!(stripped, default_value);
            let back: NativeExpandedTrainingRunV1 = serde_json::from_value(explicit_value).unwrap();
            assert_eq!(back.record_format, format);
        }
    }

    #[test]
    fn record_envelope_default_preserves_the_config_wire_and_validates() {
        use crate::expanded_deck_training_v1::RecordEnvelopeV1 as Envelope;
        let default = schedule();
        assert!(default.record_envelope.is_none());
        let default_value = value(&default).unwrap();
        assert!(default_value.get("record_envelope").is_none());
        let mut explicit = default.clone();
        explicit.record_envelope = Envelope::Zstd1;
        let explicit_value = value(&explicit).unwrap();
        assert_eq!(explicit_value["record_envelope"], "zstd1");
        assert_ne!(identity(&explicit).unwrap(), identity(&default).unwrap());
        let mut stripped = explicit_value.clone();
        stripped.as_object_mut().unwrap().remove("record_envelope");
        assert_eq!(stripped, default_value);
        // Serial collection or a serial update keeps plain records.
        let (_root, mut parallel) = parallel_two_iteration_config_v1("envelope-validation");
        parallel.record_envelope = Envelope::Zstd1;
        parallel.validate_v1().unwrap();
        for (collection, preparation) in [(1, 2), (2, 1)] {
            let mut serial = parallel.clone();
            serial.collection_workers = collection;
            serial.preparation_workers = preparation;
            assert!(serial
                .validate_v1()
                .unwrap_err()
                .contains("record_envelope requires parallel collection"));
        }
    }

    #[test]
    fn verified_reads_default_preserves_the_config_wire() {
        let default = schedule();
        assert!(default.verified_reads.is_reread());
        let default_value = value(&default).unwrap();
        assert!(default_value.get("verified_reads").is_none());
        let mut explicit = default.clone();
        explicit.verified_reads = VerifiedReadsV1::Resident;
        let explicit_value = value(&explicit).unwrap();
        assert_eq!(explicit_value["verified_reads"], "resident");
        assert_ne!(identity(&explicit).unwrap(), identity(&default).unwrap());
        let mut stripped = explicit_value.clone();
        stripped.as_object_mut().unwrap().remove("verified_reads");
        assert_eq!(stripped, default_value);
        let mut reread = explicit_value.clone();
        reread["verified_reads"] = json!("reread");
        let parsed: NativeExpandedTrainingRunV1 = serde_json::from_value(reread).unwrap();
        assert_eq!(value(&parsed).unwrap(), default_value);
        let mut unknown = explicit_value;
        unknown["verified_reads"] = json!("trusted");
        assert!(serde_json::from_value::<NativeExpandedTrainingRunV1>(unknown).is_err());
    }

    const RESIDENT_READS_CHILD_ENV_V1: &str = "MTG_KERNEL_RESIDENT_READS_CHILD_V1";

    /// Resident reads change memory traffic and nothing else. The mode is a
    /// process switch that only turns on, so the comparison runs in a child
    /// process (`resident_reads_child_v1`), never beside other tests.
    #[test]
    fn resident_reads_run_keeps_every_state_and_byte() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "native_expanded_training_run_v1::tests::resident_reads_child_v1",
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(RESIDENT_READS_CHILD_ENV_V1, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "child failed:\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    /// The child of `resident_reads_run_keeps_every_state_and_byte`: a plain
    /// parallel run, then the same run with resident reads (partial, resumed,
    /// then revalidated as complete) in the same process. Every iteration
    /// reaches the same states and update records, every trajectory holds the
    /// same decisions (iteration 0's the same bytes), every checkpoint the same
    /// tensors. Skipped unless the parent set its environment variable.
    #[test]
    #[ignore = "run by resident_reads_run_keeps_every_state_and_byte in a child process"]
    fn resident_reads_child_v1() {
        use crate::expanded_deck_training_v1::checkpoint_container_v1::parse_checkpoint_v1;
        if std::env::var(RESIDENT_READS_CHILD_ENV_V1).as_deref() != Ok("1") {
            return;
        }
        let (_root, plain) = parallel_two_iteration_config_v1("resident");
        let mut resident = plain.clone();
        resident.verified_reads = VerifiedReadsV1::Resident;
        resident.output_directory = plain.output_directory.with_file_name("run-resident");
        let _ = fs::remove_dir_all(&plain.output_directory);
        let _ = fs::remove_dir_all(&resident.output_directory);
        let plain_result = run_native_expanded_training_v1(&plain, None).unwrap();
        assert!(!verified_bytes_cache_v1::global_v1().resident_v1());
        // A refused invocation leaves the process's read mode alone.
        assert!(run_native_expanded_training_v1(&resident, Some(0)).is_err());
        assert!(!verified_bytes_cache_v1::global_v1().resident_v1());
        // A masked run whose frozen-digest read cannot succeed (its checkpoint
        // does not exist). Admitted in a process without resident reads, it
        // reaches that read, whose error comes before the iteration limit's.
        let mut masked = plain.clone();
        masked.line_b = Some(crate::expanded_deck_training_v1::LineBUpdateOptionsV1 {
            optimizer_mask: crate::expanded_deck_training_v1::OptimizerMaskV1::LineBHeadOnlyV1,
            teacher: None,
        });
        masked.record_envelope = Default::default();
        masked.training_math = Default::default();
        masked.initial_source.checkpoint = Some(PinnedFileV1 {
            path: plain
                .output_directory
                .with_file_name("no-such-checkpoint.json"),
            sha256: "0".repeat(64),
        });
        masked.output_directory = plain.output_directory.with_file_name("run-masked");
        let unread = run_native_expanded_training_v1(&masked, Some(0)).unwrap_err();
        assert!(
            !unread.contains("iteration limit") && !unread.contains("needs its own process"),
            "{unread}"
        );
        assert!(!verified_bytes_cache_v1::global_v1().resident_v1());
        let partial = run_native_expanded_training_v1(&resident, Some(1)).unwrap();
        assert!(verified_bytes_cache_v1::global_v1().resident_v1());
        assert_eq!(partial["complete"], false);
        let resident_result = run_native_expanded_training_v1(&resident, None).unwrap();
        // The process now reads resident: a run without it is refused, not
        // run resident under a config that says otherwise.
        let refused = run_native_expanded_training_v1(&plain, None).unwrap_err();
        assert!(refused.contains("needs its own process"), "{refused}");
        // The masked run is refused before its frozen-digest read, which
        // would fail with another error if it were attempted first.
        let refused = run_native_expanded_training_v1(&masked, None).unwrap_err();
        assert!(refused.contains("needs its own process"), "{refused}");
        assert_eq!(resident_result["complete"], true);
        for field in ["state_sha256", "adam_step"] {
            assert_eq!(
                resident_result["actual_identity"][field], plain_result["actual_identity"][field],
                "{field}"
            );
        }
        for index in 0..2 {
            let plain_receipt = iteration_receipt_v1(&plain_result, index);
            let resident_receipt = iteration_receipt_v1(&resident_result, index);
            // Every identity field but the checkpoint file's digest: the
            // checkpoint names its run's own trajectory paths.
            let identity = |receipt: &Value| {
                let mut identity = receipt["output_identity"].clone();
                identity
                    .as_object_mut()
                    .unwrap()
                    .remove("checkpoint_sha256");
                identity
            };
            assert_eq!(identity(&resident_receipt), identity(&plain_receipt));
            let plain_update = read_pin(&parse_pin(&plain_receipt, "update").unwrap()).unwrap();
            let resident_update =
                read_pin(&parse_pin(&resident_receipt, "update").unwrap()).unwrap();
            for field in [
                "after_state_sha256",
                "before_state_sha256",
                "adam_step",
                "loss",
            ] {
                assert_eq!(resident_update[field], plain_update[field], "{field}");
            }
            let trajectories = |receipt: &Value| -> Vec<PinnedFileV1> {
                let collection = read_pin(&parse_pin(receipt, "collection").unwrap()).unwrap();
                serde_json::from_value(collection["trajectories"].clone()).unwrap()
            };
            let (plain_pins, resident_pins) = (
                trajectories(&plain_receipt),
                trajectories(&resident_receipt),
            );
            assert_eq!(plain_pins.len(), resident_pins.len());
            for (plain_pin, resident_pin) in plain_pins.iter().zip(&resident_pins) {
                let plain_file = fs::read(&plain_pin.path).unwrap();
                let resident_file = fs::read(&resident_pin.path).unwrap();
                assert_eq!(digest(&resident_file), resident_pin.sha256);
                if index == 0 {
                    assert!(resident_file == plain_file, "iteration 0 trajectory bytes");
                } else {
                    // Later trajectories name the run's own checkpoint path.
                    let plain_document: Value = serde_json::from_slice(&plain_file).unwrap();
                    let resident_document: Value = serde_json::from_slice(&resident_file).unwrap();
                    assert_eq!(
                        resident_document["decisions"], plain_document["decisions"],
                        "iteration {index} trajectory decisions"
                    );
                }
            }
            let checkpoint = |update: &Value| {
                let pin = parse_pin(update, "checkpoint").unwrap();
                let file = fs::read(&pin.path).unwrap();
                assert_eq!(digest(&file), pin.sha256);
                serde_json::to_value(parse_checkpoint_v1(&file).unwrap()).unwrap()
            };
            let (plain_checkpoint, resident_checkpoint) =
                (checkpoint(&plain_update), checkpoint(&resident_update));
            for field in [
                "state_sha256",
                "adam_step",
                "parameters",
                "first_moments",
                "second_moments",
            ] {
                assert!(
                    resident_checkpoint[field] == plain_checkpoint[field],
                    "iteration {index} checkpoint {field}"
                );
            }
        }
        // A completed resident run revalidates as complete.
        let again = run_native_expanded_training_v1(&resident, None).unwrap();
        assert_eq!(again, resident_result);
        fs::remove_dir_all(&plain.output_directory).unwrap();
        fs::remove_dir_all(&resident.output_directory).unwrap();
    }

    /// The envelope changes the bytes on disk and nothing else: every
    /// iteration reaches the plain run's state, the sealed run resumes and
    /// validates its sealed files, iteration 0's trajectories open to the
    /// plain run's bytes exactly, and every checkpoint opens to the same
    /// train state.
    #[test]
    fn record_envelope_run_keeps_every_state_and_seals_every_record() {
        use crate::expanded_deck_training_v1::checkpoint_container_v1::parse_checkpoint_v1;
        use crate::expanded_deck_training_v1::record_envelope_v1::{is_sealed_v1, open_v1};
        use crate::expanded_deck_training_v1::RecordEnvelopeV1 as Envelope;
        let (_root, plain) = parallel_two_iteration_config_v1("envelope");
        let mut sealed = plain.clone();
        sealed.record_envelope = Envelope::Zstd1;
        sealed.output_directory = plain.output_directory.with_file_name("run-sealed");
        let _ = fs::remove_dir_all(&plain.output_directory);
        let _ = fs::remove_dir_all(&sealed.output_directory);
        let plain_result = run_native_expanded_training_v1(&plain, None).unwrap();
        let partial = run_native_expanded_training_v1(&sealed, Some(1)).unwrap();
        assert_eq!(partial["complete"], false);
        let sealed_result = run_native_expanded_training_v1(&sealed, None).unwrap();
        assert_eq!(sealed_result["complete"], true);
        for field in ["state_sha256", "adam_step"] {
            assert_eq!(
                sealed_result["actual_identity"][field], plain_result["actual_identity"][field],
                "{field}"
            );
        }
        let mut plain_bytes = 0usize;
        let mut sealed_bytes = 0usize;
        for index in 0..2 {
            let plain_receipt = iteration_receipt_v1(&plain_result, index);
            let sealed_receipt = iteration_receipt_v1(&sealed_result, index);
            for field in ["state_sha256", "adam_step"] {
                assert_eq!(
                    sealed_receipt["output_identity"][field],
                    plain_receipt["output_identity"][field],
                    "{field}"
                );
            }
            let plain_update = read_pin(&parse_pin(&plain_receipt, "update").unwrap()).unwrap();
            let sealed_update = read_pin(&parse_pin(&sealed_receipt, "update").unwrap()).unwrap();
            for field in [
                "after_state_sha256",
                "before_state_sha256",
                "adam_step",
                "loss",
            ] {
                assert_eq!(sealed_update[field], plain_update[field], "{field}");
            }
            let trajectories = |receipt: &Value| -> Vec<PinnedFileV1> {
                let collection = read_pin(&parse_pin(receipt, "collection").unwrap()).unwrap();
                serde_json::from_value(collection["trajectories"].clone()).unwrap()
            };
            for (plain_pin, sealed_pin) in trajectories(&plain_receipt)
                .iter()
                .zip(&trajectories(&sealed_receipt))
            {
                let plain_file = fs::read(&plain_pin.path).unwrap();
                let sealed_file = fs::read(&sealed_pin.path).unwrap();
                assert!(!is_sealed_v1(&plain_file) && is_sealed_v1(&sealed_file));
                let opened = open_v1(&sealed_file, ARTIFACT_CAP).unwrap();
                if index == 0 {
                    assert!(opened.as_ref() == plain_file.as_slice());
                } else {
                    // Later trajectories name the run's own checkpoint path.
                    let plain_document: Value = serde_json::from_slice(&plain_file).unwrap();
                    let sealed_document: Value = serde_json::from_slice(&opened).unwrap();
                    assert_eq!(
                        sealed_document["decisions"], plain_document["decisions"],
                        "iteration {index} trajectory decisions"
                    );
                }
                plain_bytes += plain_file.len();
                sealed_bytes += sealed_file.len();
            }
            let checkpoint = |update: &Value| {
                let pin = parse_pin(update, "checkpoint").unwrap();
                let file = fs::read(&pin.path).unwrap();
                let saved = serde_json::to_value(parse_checkpoint_v1(&file).unwrap()).unwrap();
                (file, saved)
            };
            let (plain_file, plain_checkpoint) = checkpoint(&plain_update);
            let (sealed_file, sealed_checkpoint) = checkpoint(&sealed_update);
            assert!(!is_sealed_v1(&plain_file) && is_sealed_v1(&sealed_file));
            for field in [
                "state_sha256",
                "adam_step",
                "parameters",
                "first_moments",
                "second_moments",
            ] {
                assert!(
                    sealed_checkpoint[field] == plain_checkpoint[field],
                    "iteration {index} checkpoint {field}"
                );
            }
            plain_bytes += plain_file.len();
            sealed_bytes += sealed_file.len();
        }
        assert!(
            sealed_bytes * 2 < plain_bytes,
            "sealed {sealed_bytes} bytes against plain {plain_bytes}"
        );
        // A completed sealed run revalidates every sealed file on resume.
        let again = run_native_expanded_training_v1(&sealed, None).unwrap();
        assert_eq!(again, sealed_result);
        fs::remove_dir_all(&plain.output_directory).unwrap();
        fs::remove_dir_all(&sealed.output_directory).unwrap();
    }

    #[test]
    fn max_non_natural_episode_fraction_preserves_serial_wire_and_validates_range() {
        let serial = schedule();
        let serial_value = value(&serial).unwrap();
        assert!(serial_value
            .get("max_non_natural_episode_fraction")
            .is_none());
        let restored: NativeExpandedTrainingRunV1 =
            serde_json::from_value(serial_value.clone()).unwrap();
        assert_eq!(restored.max_non_natural_episode_fraction, 0.0);
        assert_eq!(value(&restored).unwrap(), serial_value);

        let mut tolerant = serial.clone();
        tolerant.max_non_natural_episode_fraction = 0.2;
        tolerant.validate_v1().unwrap();
        assert_ne!(identity(&serial).unwrap(), identity(&tolerant).unwrap());
        let tolerant_value = value(&tolerant).unwrap();
        assert_eq!(
            tolerant_value["max_non_natural_episode_fraction"],
            json!(0.2f32)
        );

        for invalid in [
            -0.1f32,
            1.0,
            1.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            tolerant.max_non_natural_episode_fraction = invalid;
            assert!(tolerant.validate_v1().is_err(), "must reject {invalid}");
        }

        let episodes = resolve_episodes(&serial, 0, &serial.initial_source, &[]).unwrap();
        tolerant.max_non_natural_episode_fraction = 0.2;
        let command = value(&collection_command(
            &tolerant,
            0,
            &tolerant.initial_source,
            &episodes,
            tolerant.output_directory.join("collect"),
        ))
        .unwrap();
        assert_eq!(command["max_non_natural_episode_fraction"], json!(0.2f32));
    }

    #[test]
    fn collection_non_natural_ledger_pin_extracts_or_omits_the_ledger_reference() {
        let directory = temporary_directory("ledger-pin");
        let write = |name: &str, document: &Value| -> PinnedFileV1 {
            let bytes = serde_json::to_vec(document).unwrap();
            let path = directory.join(name);
            fs::write(&path, &bytes).unwrap();
            PinnedFileV1 {
                path,
                sha256: digest(&bytes),
            }
        };
        let without = write(
            "collection-without.json",
            &json!({"complete": true, "trajectories": []}),
        );
        assert_eq!(collection_non_natural_ledger_pin(&without).unwrap(), None);

        let with_null = write(
            "collection-null.json",
            &json!({"complete": true, "non_natural_ledger": null}),
        );
        assert_eq!(collection_non_natural_ledger_pin(&with_null).unwrap(), None);

        let ledger_pin = PinnedFileV1 {
            path: directory.join("non-natural.json"),
            sha256: "c".repeat(64),
        };
        let with_ledger = write(
            "collection-with.json",
            &json!({"complete": true, "non_natural_ledger": value(&ledger_pin).unwrap()}),
        );
        assert_eq!(
            collection_non_natural_ledger_pin(&with_ledger).unwrap(),
            Some(ledger_pin)
        );
    }

    #[test]
    fn collection_schedule_check_admits_a_ledgered_retry_seed_and_nothing_else() {
        let directory = temporary_directory("ledgered-schedule");
        let write = |name: &str, document: &Value| -> PinnedFileV1 {
            let bytes = serde_json::to_vec(document).unwrap();
            let path = directory.join(name);
            fs::write(&path, &bytes).unwrap();
            PinnedFileV1 {
                path,
                sha256: digest(&bytes),
            }
        };
        let plan = schedule();
        let episode = plan.iterations[0].episodes[0].episode.clone();
        let retry_seed =
            crate::expanded_deck_training_v1::derived_retry_seed_v1(&episode.id, episode.seed, 1);
        let mut retried = episode.clone();
        retried.seed = retry_seed;
        let scheduled_trajectory = write(
            "scheduled.json",
            &json!({"episode": value(&episode).unwrap()}),
        );
        let retried_trajectory = write(
            "retried.json",
            &json!({"episode": value(&retried).unwrap()}),
        );
        let ledger = write(
            "non-natural.json",
            &json!({"schema": "mtg-kernel-non-natural-collection-ledger/v1", "entries": [{
                "slot": 0, "attempt": 1, "episode_id": episode.id.clone(), "seed": episode.seed,
                "decks": [episode.selected[0].label.clone(), episode.selected[1].label.clone()],
                "starting_player": episode.starting_player,
                "terminal_classification": "halted",
                "terminal_reason": "engine_halted:test", "error_text": "test", "step": 7}]}),
        );
        let empty_ledger = write(
            "empty-ledger.json",
            &json!({"schema": "mtg-kernel-non-natural-collection-ledger/v1", "entries": []}),
        );
        let collection = |trajectory: &PinnedFileV1, ledger: Option<&PinnedFileV1>| {
            let mut document = json!({"trajectories": [value(trajectory).unwrap()]});
            if let Some(ledger) = ledger {
                document["non_natural_ledger"] = value(ledger).unwrap();
            }
            document
        };
        let episodes = vec![episode.clone()];

        // Today's behavior, byte for byte: no ledger, the scheduled seed passes
        // and any other seed is rejected.
        validate_collection_episodes(&collection(&scheduled_trajectory, None), &episodes).unwrap();
        assert_eq!(
            validate_collection_episodes(&collection(&retried_trajectory, None), &episodes)
                .unwrap_err(),
            "collection episode assignment differs"
        );
        // An empty ledger (every tolerant iteration writes one) changes nothing.
        validate_collection_episodes(
            &collection(&scheduled_trajectory, Some(&empty_ledger)),
            &episodes,
        )
        .unwrap();
        assert_eq!(
            validate_collection_episodes(
                &collection(&retried_trajectory, Some(&empty_ledger)),
                &episodes
            )
            .unwrap_err(),
            "collection episode assignment differs"
        );
        // One ledgered failure: only the re-derived retry seed is admitted for
        // that slot; the scheduled seed is now the wrong one.
        validate_collection_episodes(&collection(&retried_trajectory, Some(&ledger)), &episodes)
            .unwrap();
        assert_eq!(
            validate_collection_episodes(
                &collection(&scheduled_trajectory, Some(&ledger)),
                &episodes
            )
            .unwrap_err(),
            "collection episode assignment differs"
        );
    }

    #[test]
    fn collection_learner_sampler_must_match_the_run_config() {
        let directory = temporary_directory("learner-sampler-binding");
        let write = |name: &str, document: &Value| -> PinnedFileV1 {
            let bytes = serde_json::to_vec(document).unwrap();
            let path = directory.join(name);
            fs::write(&path, &bytes).unwrap();
            PinnedFileV1 {
                path,
                sha256: digest(&bytes),
            }
        };
        let episode = schedule().iterations[0].episodes[0].episode.clone();
        let identity = CollectionSamplerV1::UnclampedSoftmaxF64IcdfU53V1
            .identity_v1()
            .unwrap();
        let legacy = write("legacy.json", &json!({"episode": value(&episode).unwrap()}));
        let unclamped = write(
            "unclamped.json",
            &json!({"episode": value(&episode).unwrap(), "learner_sampler": identity}),
        );
        let collection =
            |trajectory: &PinnedFileV1| json!({"trajectories": [value(trajectory).unwrap()]});
        let episodes = vec![episode];
        validate_collection_episodes_with_sampler_v1(
            &collection(&legacy),
            &episodes,
            None,
            TrainingMathV1::PlatformLibm,
            None,
        )
        .unwrap();
        validate_collection_episodes_with_sampler_v1(
            &collection(&unclamped),
            &episodes,
            Some(identity),
            TrainingMathV1::PlatformLibm,
            None,
        )
        .unwrap();
        for (trajectory, expected) in [(&legacy, Some(identity)), (&unclamped, None)] {
            assert_eq!(
                validate_collection_episodes_with_sampler_v1(
                    &collection(trajectory),
                    &episodes,
                    expected,
                    TrainingMathV1::PlatformLibm,
                    None,
                )
                .unwrap_err(),
                "collection learner sampler differs from the run config"
            );
        }
    }

    /// The run's no-state-digest contract member binds every trajectory: an
    /// unconverted run admits only its absence, and an explicit `null`, which
    /// the typed trajectory reader refuses, is not absence here either.
    #[test]
    fn collection_trajectory_contract_member_must_match_the_run() {
        let directory = temporary_directory("input-contract-binding");
        let write = |name: &str, document: &Value| -> PinnedFileV1 {
            let bytes = serde_json::to_vec(document).unwrap();
            let path = directory.join(name);
            fs::write(&path, &bytes).unwrap();
            PinnedFileV1 {
                path,
                sha256: digest(&bytes),
            }
        };
        let episode = schedule().iterations[0].episodes[0].episode.clone();
        let record = json!({"contract": "no-state-digest-v1", "state_digest_columns": [123, 219],
            "conversion": {"path": "conversion.json", "sha256": "c".repeat(64)}});
        let absent = write("absent.json", &json!({"episode": value(&episode).unwrap()}));
        let null = write(
            "null.json",
            &json!({"episode": value(&episode).unwrap(), "input_contract": null}),
        );
        let converted = write(
            "converted.json",
            &json!({"episode": value(&episode).unwrap(), "input_contract": record}),
        );
        let collection =
            |trajectory: &PinnedFileV1| json!({"trajectories": [value(trajectory).unwrap()]});
        let episodes = vec![episode];
        let validate = |trajectory: &PinnedFileV1, expected: Option<&Value>| {
            validate_collection_episodes_with_sampler_v1(
                &collection(trajectory),
                &episodes,
                None,
                TrainingMathV1::PlatformLibm,
                expected,
            )
        };
        validate(&absent, None).unwrap();
        validate(&converted, Some(&record)).unwrap();
        for (trajectory, expected) in [
            (&null, None),
            (&null, Some(&record)),
            (&converted, None),
            (&absent, Some(&record)),
        ] {
            assert_eq!(
                validate(trajectory, expected).unwrap_err(),
                "collection trajectory no-state-digest contract differs from the run's"
            );
        }
    }

    #[test]
    fn recovered_update_must_match_actual_preparation_mode() {
        let serial = json!({});
        validate_preparation_execution(&serial, 1, 256, 65_536).unwrap();
        assert!(validate_preparation_execution(&serial, 4, 256, 65_536).is_err());
        let prepared = json!({"update_preparation":{
            "schema":"mtg-kernel-ordered-update-preparation/v1",
            "requested_workers":4,"started_workers":3,"physical_group_jobs":3}});
        validate_preparation_execution(&prepared, 4, 256, 65_536).unwrap();
        assert!(validate_preparation_execution(&prepared, 1, 256, 65_536).is_err());
        assert!(validate_preparation_execution(&prepared, 2, 256, 65_536).is_err());
        for (field, bad) in [
            ("schema", json!("unknown")),
            ("started_workers", json!(4)),
            ("physical_group_jobs", json!(0)),
            ("physical_group_jobs", json!(65_537)),
        ] {
            let mut changed = prepared.clone();
            changed["update_preparation"][field] = bad;
            assert!(validate_preparation_execution(&changed, 4, 256, 65_536).is_err());
        }
    }

    #[test]
    fn update_backend_is_explicit_in_run_identity_and_legacy_cpu_is_unchanged() {
        let cpu = schedule();
        let cpu_value = value(&cpu).unwrap();
        assert!(cpu_value.get("update_backend").is_none());
        let restored: NativeExpandedTrainingRunV1 = serde_json::from_value(cpu_value).unwrap();
        assert_eq!(restored.update_backend, ExpandedUpdateBackendV1::Cpu);
        let mut cuda = cpu.clone();
        cuda.update_backend = ExpandedUpdateBackendV1::Cuda { device_ordinal: 1 };
        cuda.validate_v1().unwrap();
        assert_ne!(identity(&cpu).unwrap(), identity(&cuda).unwrap());
        let mut another_device = cuda.clone();
        another_device.update_backend = ExpandedUpdateBackendV1::Cuda { device_ordinal: 2 };
        assert_ne!(identity(&cuda).unwrap(), identity(&another_device).unwrap());
        let mut execution = json!({"device":"cpu", "gpu_ordinal":null});
        cpu.update_backend.record_run_execution_v1(&mut execution);
        assert_eq!(execution, json!({"device":"cpu", "gpu_ordinal":null}));
        cuda.update_backend.record_run_execution_v1(&mut execution);
        assert_eq!(execution["device"], "cpu-collection-cuda-update");
        assert_eq!(execution["collection_backend"], "native-cpu-sequential");
        assert_eq!(execution["update_backend"]["device_ordinal"], 1);
        assert_eq!(execution["gpu_ordinal"], 1);
    }

    #[cfg(not(feature = "experimental-burn-net8-packed-cuda-v1"))]
    #[test]
    fn unavailable_cuda_run_rejects_before_artifacts_or_collection() {
        let mut config = schedule();
        config.output_directory =
            std::env::temp_dir().join(format!("native-expanded-no-cuda-{}", std::process::id()));
        assert!(!config.output_directory.exists());
        config.update_backend = ExpandedUpdateBackendV1::Cuda { device_ordinal: 1 };
        let error = run_native_expanded_training_v1(&config, None).unwrap_err();
        assert!(
            error.contains("CUDA update backend was not compiled"),
            "{error}"
        );
        assert!(!config.output_directory.exists());
    }

    #[test]
    fn schedule_rejects_missing_future_and_competing_opponent_sources() {
        let config = schedule();
        config.validate_v1().unwrap();
        let mut missing = config.clone();
        missing.iterations[0].episodes[0].opponent = ExpandedOpponentAssignmentV1::Fixed {
            id: "missing".into(),
        };
        assert!(missing
            .validate_v1()
            .unwrap_err()
            .contains("absent from roster"));
        let mut future = config.clone();
        future.iterations[0].episodes[0].opponent =
            ExpandedOpponentAssignmentV1::CompletedIteration { index: 0 };
        assert!(future
            .validate_v1()
            .unwrap_err()
            .contains("future iteration"));
        let mut conflicting = config.clone();
        conflicting.iterations[0].episodes[0].episode.opponent =
            Some(config.initial_source.clone());
        assert!(conflicting
            .validate_v1()
            .unwrap_err()
            .contains("schedule owns opponent"));
    }

    #[test]
    fn historical_assignment_resolves_the_declared_completed_checkpoint() {
        let mut config = schedule();
        let mut iteration = config.iterations[0].clone();
        iteration.episodes[0].episode.id = "second".into();
        iteration.episodes[0].opponent =
            ExpandedOpponentAssignmentV1::CompletedIteration { index: 0 };
        config.iterations.push(iteration);
        config.validate_v1().unwrap();
        let mut previous = config.initial_source.clone();
        previous.checkpoint = Some(PinnedFileV1 {
            path: std::env::temp_dir().join("previous.json"),
            sha256: "b".repeat(64),
        });
        let mut current = previous.clone();
        current.checkpoint.as_mut().unwrap().sha256 = "c".repeat(64);
        let episodes = resolve_episodes(&config, 1, &current, &[previous.clone()]).unwrap();
        assert_eq!(
            value(episodes[0].opponent.as_ref().unwrap()).unwrap(),
            value(&previous).unwrap()
        );
        assert_ne!(
            value(episodes[0].opponent.as_ref().unwrap()).unwrap(),
            value(&current).unwrap()
        );
    }

    #[test]
    fn a_named_opponent_holding_the_initial_source_keeps_playing_it_from_another_start() {
        // Spy archive distillation phase 2 (collab DESIGN.md section 2): O's
        // `Initial` units become a fixed "parent" entry holding O's initial
        // source, and the run starts from a phase-1 checkpoint. Those units
        // must still play the parent, which `Initial` would no longer do.
        let mut config = schedule();
        config.iterations[0].episodes[0].opponent = ExpandedOpponentAssignmentV1::Initial;
        config.validate_v1().unwrap();
        let parent = config.initial_source.clone();
        let as_o = resolve_episodes(&config, 0, &parent, &[]).unwrap();
        let mut distilled = parent.clone();
        distilled.checkpoint = Some(PinnedFileV1 {
            path: std::env::temp_dir().join("phase1-step-1024.json"),
            sha256: "d".repeat(64),
        });
        config.initial_source = distilled.clone();
        let unnamed = resolve_episodes(&config, 0, &distilled, &[]).unwrap();
        assert_eq!(
            value(unnamed[0].opponent.as_ref().unwrap()).unwrap(),
            value(&distilled).unwrap()
        );
        config.opponents.push(NamedExpandedOpponentV1 {
            id: "parent".into(),
            source: parent.clone(),
        });
        config.iterations[0].episodes[0].opponent = ExpandedOpponentAssignmentV1::Fixed {
            id: "parent".into(),
        };
        config.validate_v1().unwrap();
        let named = resolve_episodes(&config, 0, &distilled, &[]).unwrap();
        let opponent = value(named[0].opponent.as_ref().unwrap()).unwrap();
        assert_eq!(opponent, value(as_o[0].opponent.as_ref().unwrap()).unwrap());
        assert_eq!(opponent, value(&parent).unwrap());
    }

    // --- Follow-up: the run harness must carry `loss_selection`, or arm g
    // cannot launch. Mirrors `update_backend_is_explicit_in_run_identity_and_legacy_cpu_is_unchanged`'s
    // structural style, plus a real end-to-end run for the forwarding proof.

    #[test]
    fn loss_selection_preserves_legacy_wire_and_is_explicit_in_run_identity() {
        let legacy = schedule();
        let legacy_value = value(&legacy).unwrap();
        assert!(legacy_value.get("loss_selection").is_none());
        let restored: NativeExpandedTrainingRunV1 =
            serde_json::from_value(legacy_value.clone()).unwrap();
        assert_eq!(restored.loss_selection, ExpandedLossSelectionV1::default());
        assert_eq!(value(&restored).unwrap(), legacy_value);
        let mut manifest = json!({});
        record_loss_selection_execution(&legacy, &mut manifest);
        assert_eq!(manifest, json!({}));
        let mut result = json!({});
        record_loss_selection_execution(&legacy, &mut result);
        assert_eq!(result, json!({}));

        let mut gae = legacy.clone();
        gae.loss_selection = ExpandedLossSelectionV1::GaeAdvantageValueV1 {
            gamma: 1.0,
            lambda: 0.9,
            entropy_coefficient: 0.0,
            pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1::default(),
        };
        gae.validate_v1().unwrap();
        assert_ne!(identity(&legacy).unwrap(), identity(&gae).unwrap());
        let mut gae_manifest = json!({});
        record_loss_selection_execution(&gae, &mut gae_manifest);
        assert_eq!(
            gae_manifest["loss_selection"]["kind"],
            "gae_advantage_value_v1"
        );
        assert_eq!(gae_manifest["loss_selection"]["gamma"], 1.0);
        assert_eq!(gae_manifest["loss_selection"]["lambda"], 0.9_f32 as f64);
        assert_eq!(gae_manifest["loss_selection"]["entropy_coefficient"], 0.0);

        // The forwarded selection reaches the actual Update command.
        let legacy_command = update_command(
            &legacy,
            0,
            &legacy.initial_source,
            vec![],
            legacy.output_directory.clone(),
        );
        match legacy_command {
            ExpandedTrainingCommandV1::Update { loss_selection, .. } => {
                assert_eq!(loss_selection, ExpandedLossSelectionV1::default());
            }
            _ => panic!("expected an Update command"),
        }
        let gae_command = update_command(
            &gae,
            0,
            &gae.initial_source,
            vec![],
            gae.output_directory.clone(),
        );
        match gae_command {
            ExpandedTrainingCommandV1::Update { loss_selection, .. } => {
                assert_eq!(loss_selection, gae.loss_selection);
            }
            _ => panic!("expected an Update command"),
        }
    }

    #[test]
    fn unknown_loss_selection_kind_is_rejected_with_a_readable_error() {
        let mut legacy_value = value(&schedule()).unwrap();
        legacy_value["loss_selection"] = json!({"kind": "not_a_real_loss"});
        let error = serde_json::from_value::<NativeExpandedTrainingRunV1>(legacy_value)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("unknown variant") && error.contains("not_a_real_loss"),
            "{error}"
        );
    }

    /// A real fresh V4 source plus a real two-iteration, self-play (`Current`
    /// opponent) schedule over real constructed decks, run end to end
    /// through the actual `run_native_expanded_training_v1` production path
    /// (not the lower-level `execute_v1` calls
    /// `expanded_deck_training_v1::tests::run_ordinary_two_iteration_fixture_v1`
    /// makes directly): this is what proves `update_command`'s forwarding,
    /// not just the structural match above.
    fn real_two_iteration_config_v1(
        label: &str,
        loss_selection: ExpandedLossSelectionV1,
        update_backend: ExpandedUpdateBackendV1,
    ) -> (
        crate::test_temp_dir_v1::TempTestDir,
        NativeExpandedTrainingRunV1,
    ) {
        let feature_identity = crate::sideboard_play_policy_v1::FRESH_FEATURE_IDENTITY_V4;
        let root = crate::test_temp_dir_v1::TempTestDir::new_v1(&format!(
            "native-expanded-loss-selection-{label}"
        ));
        let source_struct =
            crate::expanded_deck_training_v1::write_synthetic_fresh_source_with_parameters_v1(
                &root.join("source"),
                feature_identity,
                |_parameters| {},
            );
        let descriptor_path = root.join("descriptor.json");
        let descriptor_bytes = serde_json::to_vec(&source_struct).unwrap();
        fs::write(&descriptor_path, &descriptor_bytes).unwrap();
        let play_import = PinnedFileV1 {
            path: descriptor_path.canonicalize().unwrap(),
            sha256: digest(&descriptor_bytes),
        };
        let feature_transfer = crate::sideboard_play_policy_v1::FrozenPlayObservationTransferV3 {
            expected_feature_contract_digest: feature_identity.feature_contract_digest.into(),
            expected_feature_encoding_digest: feature_identity.feature_encoding_digest.into(),
        };
        let initial_source = ExpandedModelSourceV1 {
            play_import,
            feature_transfer,
            checkpoint: None,
            s_learner: None,
            w_learner: None,
            e_learner: None,
            x_learner: None,
        };
        let list = |id: &str| {
            let registration =
                crate::sideboard::checked_in_pauper_registered_deck_by_id_v1(id).unwrap();
            let cards = registration.registered_configuration();
            crate::expanded_deck_training_v1::ExpandedDeckListV1 {
                label: id.into(),
                mainboard: cards.mainboard().to_vec(),
                sideboard: cards.sideboard().to_vec(),
            }
        };
        let decks = [list("Affinity"), list("Terror")];
        let iterations = (0..2u64)
            .map(|iteration| ExpandedRunIterationV1 {
                episodes: vec![ScheduledExpandedEpisodeV1 {
                    episode: ExpandedEpisodeV1 {
                        id: format!("{label}-iter-{iteration}"),
                        seed: 2_026_091_601 + iteration,
                        starting_player: 0,
                        learner_seat: 0,
                        opponent: None,
                        opponent_kind: None,
                        opponent_search: None,
                        registered: decks.clone(),
                        selected: decks.clone(),
                        postboard: false,
                        max_physical_decisions: 100_000,
                        max_policy_steps: 1_000_000,
                        max_stack_objects: None,
                        runtime_rules: None,
                        combat_decisions: Default::default(),
                        reset: None,
                        opening: None,
                        mulligan_modes: None,
                        priority_windows: None,
                        london_keep_offset: None,
                        deck_format: None,
                    },
                    opponent: ExpandedOpponentAssignmentV1::Current,
                }],
            })
            .collect();
        let output_directory = root.join("run");
        (
            root,
            NativeExpandedTrainingRunV1 {
                card_semantics: None,
                schema: SCHEMA.into(),
                initial_source,
                opponents: vec![],
                iterations,
                record_format: Default::default(),
                record_envelope: Default::default(),
                verified_reads: Default::default(),
                learning_rate: 0.0003,
                value_coefficient: 0.5,
                update_backend,
                loss_selection,
                update_backward_execution: UpdateBackwardExecutionV1::Sequential,
                collection_workers: 1,
                preparation_workers: 1,
                max_non_natural_episode_fraction: 0.0,
                max_prepared_tensor_mebibytes: DEFAULT_MAX_PREPARED_TENSOR_MEBIBYTES,
                max_trajectory_batch_mebibytes: DEFAULT_MAX_TRAJECTORY_BATCH_MEBIBYTES,
                collection_sampler: CollectionSamplerV1::Legacy,
                training_math: TrainingMathV1::PlatformLibm,
                line_b: None,
                e_supported: None,
                soft_q: None,
                search_targets: None,
                ex1: None,
                record_process_cpu: false,
                chain_ledger: None,
                trajectory_format: Default::default(),
                output_directory,
            },
        )
    }

    /// `result["iterations"]` is a `Vec<PinnedFileV1>`, one pin per
    /// iteration's own `complete.json` (see `receipts.push` at both the
    /// resume-path and the newly-completed-path call sites); each
    /// `complete.json` in turn carries its own `update` field as a second
    /// `PinnedFileV1` pin to that iteration's `update.json`. Two levels of
    /// indirection to read back, not one.
    fn last_update_loss_identity_v1(result: &Value) -> String {
        let complete_pin: PinnedFileV1 =
            serde_json::from_value(result["iterations"][1].clone()).unwrap();
        let complete_document: Value =
            serde_json::from_str(&fs::read_to_string(&complete_pin.path).unwrap()).unwrap();
        let update_pin: PinnedFileV1 =
            serde_json::from_value(complete_document["update"].clone()).unwrap();
        let document: Value =
            serde_json::from_str(&fs::read_to_string(&update_pin.path).unwrap()).unwrap();
        document["loss_identity"].as_str().unwrap().to_owned()
    }

    /// The checkpoint pin of completed iteration `index` of a run result:
    /// `complete.json`, then its `update.json`, then its `checkpoint`.
    fn iteration_checkpoint_v1(result: &Value, index: usize) -> PinnedFileV1 {
        let complete_pin: PinnedFileV1 =
            serde_json::from_value(result["iterations"][index].clone()).unwrap();
        let complete: Value =
            serde_json::from_str(&fs::read_to_string(&complete_pin.path).unwrap()).unwrap();
        let update_pin: PinnedFileV1 = serde_json::from_value(complete["update"].clone()).unwrap();
        let update: Value =
            serde_json::from_str(&fs::read_to_string(&update_pin.path).unwrap()).unwrap();
        serde_json::from_value(update["checkpoint"].clone()).unwrap()
    }

    fn checkpoint_document_v1(pin: &PinnedFileV1) -> Value {
        // The default writes containers for these kinds; read either format.
        let bytes = fs::read(&pin.path).unwrap();
        let bytes =
            if crate::expanded_deck_training_v1::checkpoint_container_v1::is_container_v1(&bytes) {
                crate::expanded_deck_training_v1::checkpoint_container_v1::export_v1(&bytes)
                    .unwrap()
            } else {
                bytes
            };
        serde_json::from_slice(&bytes).unwrap()
    }

    fn checkpoint_identity_v1(pin: &PinnedFileV1) -> (String, String, u64) {
        let checkpoint = checkpoint_document_v1(pin);
        (
            checkpoint["feature_contract_digest"]
                .as_str()
                .unwrap()
                .to_owned(),
            checkpoint["feature_encoding_digest"]
                .as_str()
                .unwrap()
                .to_owned(),
            checkpoint["adam_step"].as_u64().unwrap(),
        )
    }

    /// FlatV7 and FlatV8 sources through the production run (the RT1 path):
    /// a FlatV7 run from the V4 descriptor collects, updates, saves, pauses
    /// after one iteration and resumes from its FlatV7 checkpoint, its
    /// second iteration with London openings; then the FlatV7 run's first
    /// checkpoint is converted to the V8 inclusion net and a FlatV8 run does
    /// the same. Every checkpoint records its run's identity, and each
    /// update advances Adam by one.
    #[test]
    fn flat_v7_and_v8_runs_collect_update_save_and_resume() {
        use crate::native_flat_tensorizer_v7::{
            FEATURE_CONTRACT_DIGEST_V7, FEATURE_ENCODING_DIGEST_V7,
        };
        use crate::native_flat_tensorizer_v8::{
            FEATURE_CONTRACT_DIGEST_V8, FEATURE_ENCODING_DIGEST_V8,
        };
        use crate::rl_session::pauper_london_v1::{PauperMulliganModeV1, PauperOpeningV1};
        let gae = ExpandedLossSelectionV1::GaeAdvantageValueV1 {
            gamma: 1.0,
            lambda: 0.9,
            entropy_coefficient: 0.0,
            pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1::default(),
        };
        let transfer = |contract: &str, encoding: &str| {
            crate::sideboard_play_policy_v1::FrozenPlayObservationTransferV3 {
                expected_feature_contract_digest: contract.into(),
                expected_feature_encoding_digest: encoding.into(),
            }
        };
        let london = |config: &mut NativeExpandedTrainingRunV1| {
            let episode = &mut config.iterations[1].episodes[0].episode;
            episode.opening = Some(PauperOpeningV1::LondonV1);
            episode.mulligan_modes =
                Some([PauperMulliganModeV1::Learned, PauperMulliganModeV1::Learned]);
        };
        let (_v7_root, mut v7) =
            real_two_iteration_config_v1("flat-v7", gae, ExpandedUpdateBackendV1::Cpu);
        v7.initial_source.feature_transfer =
            transfer(FEATURE_CONTRACT_DIGEST_V7, FEATURE_ENCODING_DIGEST_V7);
        london(&mut v7);
        v7.validate_v1().unwrap();
        run_native_expanded_training_v1(&v7, Some(1)).unwrap();
        let result = run_native_expanded_training_v1(&v7, None).unwrap();
        let manifest: Value = read_json(&v7.output_directory.join("run.json"), SMALL_CAP).unwrap();
        assert_eq!(
            manifest["feature_contract_digest"],
            FEATURE_CONTRACT_DIGEST_V7
        );
        let first = iteration_checkpoint_v1(&result, 0);
        let (contract, encoding, first_step) = checkpoint_identity_v1(&first);
        assert_eq!(
            (contract.as_str(), encoding.as_str()),
            (FEATURE_CONTRACT_DIGEST_V7, FEATURE_ENCODING_DIGEST_V7)
        );
        let (contract, _, last_step) = checkpoint_identity_v1(&iteration_checkpoint_v1(&result, 1));
        assert_eq!(contract, FEATURE_CONTRACT_DIGEST_V7);
        assert_eq!(last_step, first_step + 1);

        let converted =
            crate::expanded_deck_training_v1::v8_inclusion_conversion_v1::write_v8_checkpoint_v1(
                &first,
                &v7.output_directory.join("v8-start.json"),
                0x0008_0000_0000_0007,
            )
            .unwrap();
        let (_v8_root, mut v8) =
            real_two_iteration_config_v1("flat-v8", gae, ExpandedUpdateBackendV1::Cpu);
        v8.initial_source = ExpandedModelSourceV1 {
            play_import: v7.initial_source.play_import.clone(),
            feature_transfer: transfer(FEATURE_CONTRACT_DIGEST_V8, FEATURE_ENCODING_DIGEST_V8),
            checkpoint: Some(converted.pin.clone()),
            s_learner: None,
            w_learner: None,
            e_learner: None,
            x_learner: None,
        };
        london(&mut v8);
        // The RT1 chains' parallel collection and ordered update preparation.
        v8.collection_workers = 2;
        v8.preparation_workers = 2;
        v8.update_backward_execution = UpdateBackwardExecutionV1::FixedPartition4;
        v8.validate_v1().unwrap();
        run_native_expanded_training_v1(&v8, Some(1)).unwrap();
        let result = run_native_expanded_training_v1(&v8, None).unwrap();
        let manifest: Value = read_json(&v8.output_directory.join("run.json"), SMALL_CAP).unwrap();
        assert_eq!(
            manifest["feature_contract_digest"],
            FEATURE_CONTRACT_DIGEST_V8
        );
        for (index, step) in [(0, first_step + 1), (1, first_step + 2)] {
            let (contract, encoding, adam_step) =
                checkpoint_identity_v1(&iteration_checkpoint_v1(&result, index));
            assert_eq!(
                (contract.as_str(), encoding.as_str()),
                (FEATURE_CONTRACT_DIGEST_V8, FEATURE_ENCODING_DIGEST_V8)
            );
            assert_eq!(adam_step, step);
        }
        // The same two updates without a pause must reach identical full
        // train states, including all optimizer moments after the next update.
        let mut uninterrupted = v8.clone();
        let uninterrupted_root = temporary_directory("flat-v8-uninterrupted");
        uninterrupted.output_directory = uninterrupted_root.join("run");
        let continuous = run_native_expanded_training_v1(&uninterrupted, None).unwrap();
        for index in 0..2 {
            let resumed = checkpoint_document_v1(&iteration_checkpoint_v1(&result, index));
            let straight = checkpoint_document_v1(&iteration_checkpoint_v1(&continuous, index));
            assert_eq!(
                resumed["state_sha256"], straight["state_sha256"],
                "update {index} state"
            );
            for field in ["first_moments", "second_moments"] {
                assert_eq!(resumed[field].as_array().unwrap().len(), 37);
                assert_eq!(
                    resumed[field], straight[field],
                    "update {index} {field} bits"
                );
            }
        }
    }

    /// A two-iteration FlatV7 run whose every episode has a London opening
    /// and carries `offset`, under `loss`.
    fn london_v7_config_v1(
        label: &str,
        loss: ExpandedLossSelectionV1,
        offset: Option<crate::expanded_deck_training_v1::london_keep_offset_v1::LondonKeepOffsetV1>,
    ) -> (
        crate::test_temp_dir_v1::TempTestDir,
        NativeExpandedTrainingRunV1,
    ) {
        use crate::native_flat_tensorizer_v7::{
            FEATURE_CONTRACT_DIGEST_V7, FEATURE_ENCODING_DIGEST_V7,
        };
        use crate::rl_session::pauper_london_v1::{PauperMulliganModeV1, PauperOpeningV1};
        let (root, mut config) =
            real_two_iteration_config_v1(label, loss, ExpandedUpdateBackendV1::Cpu);
        config.initial_source.feature_transfer =
            crate::sideboard_play_policy_v1::FrozenPlayObservationTransferV3 {
                expected_feature_contract_digest: FEATURE_CONTRACT_DIGEST_V7.into(),
                expected_feature_encoding_digest: FEATURE_ENCODING_DIGEST_V7.into(),
            };
        for iteration in &mut config.iterations {
            for scheduled in &mut iteration.episodes {
                scheduled.episode.opening = Some(PauperOpeningV1::LondonV1);
                scheduled.episode.mulligan_modes =
                    Some([PauperMulliganModeV1::Learned, PauperMulliganModeV1::Learned]);
                scheduled.episode.london_keep_offset = offset;
            }
        }
        (root, config)
    }

    /// The `update.json` of completed iteration `index` of a run result.
    fn iteration_update_v1(result: &Value, index: usize) -> Value {
        let complete_pin: PinnedFileV1 =
            serde_json::from_value(result["iterations"][index].clone()).unwrap();
        let complete: Value =
            serde_json::from_str(&fs::read_to_string(&complete_pin.path).unwrap()).unwrap();
        let update_pin: PinnedFileV1 = serde_json::from_value(complete["update"].clone()).unwrap();
        serde_json::from_str(&fs::read_to_string(&update_pin.path).unwrap()).unwrap()
    }

    fn gae_loss_v1(
        pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1,
    ) -> ExpandedLossSelectionV1 {
        ExpandedLossSelectionV1::GaeAdvantageValueV1 {
            gamma: 1.0,
            lambda: 0.9,
            entropy_coefficient: 0.0,
            pregame_advantage,
        }
    }

    /// The per-count lean vector and the terminal pregame advantage through
    /// the production run: both are accepted on a real London FlatV7 run, the
    /// mode is in the run manifest and the update receipts (and a default run
    /// has neither key), and a run cannot resume under the other mode.
    #[test]
    fn london_vector_offset_and_terminal_pregame_advantage_reach_a_real_run() {
        use crate::expanded_deck_training_v1::london_keep_offset_v1::LondonKeepOffsetV1;
        use crate::expanded_deck_training_v1::PregameAdvantageV1;
        let vector = LondonKeepOffsetV1::PerCount([6.5, 5.5, 4.5, 0.0, 2.5, 1.5, 0.5]);
        let (_terminal_root, terminal) = london_v7_config_v1(
            "lv-terminal",
            gae_loss_v1(PregameAdvantageV1::TerminalV1),
            Some(vector),
        );
        terminal.validate_v1().unwrap();
        run_native_expanded_training_v1(&terminal, Some(1)).unwrap();
        let result = run_native_expanded_training_v1(&terminal, None).unwrap();
        let manifest: Value =
            read_json(&terminal.output_directory.join("run.json"), SMALL_CAP).unwrap();
        assert_eq!(
            manifest["loss_selection"]["pregame_advantage"],
            "terminal_v1"
        );
        assert_eq!(
            manifest["config"]["iterations"][0]["episodes"][0]["episode"]["london_keep_offset"],
            serde_json::json!([6.5, 5.5, 4.5, 0.0, 2.5, 1.5, 0.5])
        );
        for index in 0..2 {
            let update = iteration_update_v1(&result, index);
            assert_eq!(update["pregame_advantage"]["mode"], "terminal_v1");
            assert!(
                update["pregame_advantage"]["pregame_groups"]
                    .as_u64()
                    .unwrap()
                    >= 1,
                "{}",
                update["pregame_advantage"]
            );
            assert!(update.get("advantage_statistics").is_some());
        }
        // The same run under the default mode: no key anywhere, and it cannot
        // resume the terminal run's directory (one run, one mode).
        let mut mixed = terminal.clone();
        mixed.loss_selection = gae_loss_v1(PregameAdvantageV1::Gae);
        let error = run_native_expanded_training_v1(&mixed, None).unwrap_err();
        assert!(
            error.contains("resume plan or implementation differs"),
            "{error}"
        );
        let (_default_root, default) = london_v7_config_v1(
            "lv-default",
            gae_loss_v1(PregameAdvantageV1::Gae),
            Some(vector),
        );
        let result = run_native_expanded_training_v1(&default, None).unwrap();
        let manifest: Value =
            read_json(&default.output_directory.join("run.json"), SMALL_CAP).unwrap();
        assert!(manifest["loss_selection"]
            .get("pregame_advantage")
            .is_none());
        for index in 0..2 {
            assert!(iteration_update_v1(&result, index)
                .get("pregame_advantage")
                .is_none());
        }
    }

    /// A scalar offset and seven equal entries are one run: the same
    /// after-state hash and the same collected actions at every update (the
    /// episodes differ only in the field's own text).
    #[test]
    fn a_scalar_offset_and_seven_equal_entries_run_identically() {
        use crate::expanded_deck_training_v1::london_keep_offset_v1::LondonKeepOffsetV1;
        use crate::expanded_deck_training_v1::PregameAdvantageV1;
        let after_states_and_actions = |label: &str, offset: LondonKeepOffsetV1| {
            let (_root, config) =
                london_v7_config_v1(label, gae_loss_v1(PregameAdvantageV1::Gae), Some(offset));
            let result = run_native_expanded_training_v1(&config, None).unwrap();
            (0..2)
                .map(|index| {
                    let update = iteration_update_v1(&result, index);
                    let pins: Vec<PinnedFileV1> =
                        serde_json::from_value(update["trajectories"].clone()).unwrap();
                    let selected: Vec<Value> = pins
                        .iter()
                        .map(|pin| {
                            let trajectory: Value =
                                serde_json::from_str(&fs::read_to_string(&pin.path).unwrap())
                                    .unwrap();
                            let decisions = trajectory["decisions"].as_array().unwrap();
                            assert!(!decisions.is_empty());
                            Value::Array(decisions.iter().map(|d| d["selected"].clone()).collect())
                        })
                        .collect();
                    (update["after_state_sha256"].clone(), Value::Array(selected))
                })
                .collect::<Vec<_>>()
        };
        for value in [6.5f64, 1.0e4] {
            let scalar = after_states_and_actions(
                &format!("scalar-{value}"),
                LondonKeepOffsetV1::Scalar(value),
            );
            let spread = after_states_and_actions(
                &format!("spread-{value}"),
                LondonKeepOffsetV1::PerCount([value; 7]),
            );
            assert_eq!(scalar, spread, "offset {value}");
        }
    }

    /// The update's own refusals of the two London modes, on real batches:
    /// a keep offset trains only under the GAE loss, and the terminal pregame
    /// advantage needs a London opening on every episode and no auxiliary
    /// term.
    #[test]
    fn the_update_refuses_the_london_modes_outside_the_plain_cpu_gae_update() {
        use crate::expanded_deck_training_v1::london_keep_offset_v1::LondonKeepOffsetV1;
        use crate::expanded_deck_training_v1::{
            execute_v1, CheckpointRecordFormatV1, OptimizerMaskV1, PregameAdvantageV1,
        };
        // A keep offset under the terminal-reinforce loss: the first update
        // refuses the batch its own collection wrote.
        let (_offset_root, offset) = london_v7_config_v1(
            "lv-offset-terminal-loss",
            ExpandedLossSelectionV1::TerminalReinforceValueV3,
            Some(LondonKeepOffsetV1::Scalar(6.5)),
        );
        let error = run_native_expanded_training_v1(&offset, None).unwrap_err();
        assert!(
            error.contains("london_keep_offset trains only on the plain CPU GAE update"),
            "{error}"
        );
        // The terminal mode on episodes without a London opening.
        let (_keep_seven_root, keep_seven) = real_two_iteration_config_v1(
            "terminal-keep-seven",
            gae_loss_v1(PregameAdvantageV1::TerminalV1),
            ExpandedUpdateBackendV1::Cpu,
        );
        let error = run_native_expanded_training_v1(&keep_seven, None).unwrap_err();
        assert!(
            error.contains(
                "the terminal pregame advantage requires a London opening on every episode"
            ),
            "{error}"
        );
        // The terminal mode beside an auxiliary option (line (b)'s head-only
        // mask), on the first batch of a completed default run.
        let (_default_root, default) = real_two_iteration_config_v1(
            "terminal-line-b",
            gae_loss_v1(PregameAdvantageV1::Gae),
            ExpandedUpdateBackendV1::Cpu,
        );
        let result = run_native_expanded_training_v1(&default, None).unwrap();
        let trajectories: Vec<PinnedFileV1> =
            serde_json::from_value(iteration_update_v1(&result, 0)["trajectories"].clone())
                .unwrap();
        let error = execute_v1(ExpandedTrainingCommandV1::Update {
            card_semantics: None,
            source: default.initial_source.clone(),
            trajectories,
            learning_rate: default.learning_rate,
            value_coefficient: default.value_coefficient,
            update_backend: ExpandedUpdateBackendV1::Cpu,
            update_backward_execution: UpdateBackwardExecutionV1::Sequential,
            loss_selection: gae_loss_v1(PregameAdvantageV1::TerminalV1),
            line_b: Some(LineBUpdateOptionsV1 {
                optimizer_mask: OptimizerMaskV1::LineBHeadOnlyV1,
                teacher: None,
            }),
            training_math: TrainingMathV1::PlatformLibm,
            record_format: CheckpointRecordFormatV1::V1,
            output_directory: default.output_directory.join("refused-terminal-line-b"),
        })
        .unwrap_err();
        assert!(
            error
                .contains("the terminal pregame advantage trains only on the plain CPU GAE update"),
            "{error}"
        );
    }

    /// The London modes on the run's parallel path: parallel collection
    /// (whose collectors hand the trajectory they serialized to the run's
    /// collection validation and to the update) and a prepared update reach
    /// the serial run's states, with the per-count offset and the terminal
    /// pregame advantage both on.
    #[test]
    fn london_modes_reach_the_serial_states_through_parallel_collection_and_a_prepared_update() {
        use crate::expanded_deck_training_v1::london_keep_offset_v1::LondonKeepOffsetV1;
        use crate::expanded_deck_training_v1::PregameAdvantageV1;
        let vector = LondonKeepOffsetV1::PerCount([6.5, 5.5, 4.5, 0.0, 2.5, 1.5, 0.5]);
        let (_serial_root, serial) = london_v7_config_v1(
            "lv-serial",
            gae_loss_v1(PregameAdvantageV1::TerminalV1),
            Some(vector),
        );
        let (_prepared_root, mut prepared) = london_v7_config_v1(
            "lv-prepared",
            gae_loss_v1(PregameAdvantageV1::TerminalV1),
            Some(vector),
        );
        prepared.collection_workers = 2;
        prepared.preparation_workers = 2;
        prepared.validate_v1().unwrap();
        let serial_result = run_native_expanded_training_v1(&serial, None).unwrap();
        let prepared_result = run_native_expanded_training_v1(&prepared, None).unwrap();
        for index in 0..2 {
            let serial_update = iteration_update_v1(&serial_result, index);
            let prepared_update = iteration_update_v1(&prepared_result, index);
            assert_eq!(
                prepared_update["after_state_sha256"], serial_update["after_state_sha256"],
                "update {index}"
            );
            assert_eq!(
                prepared_update["pregame_advantage"], serial_update["pregame_advantage"],
                "update {index}"
            );
            assert!(prepared_update.get("update_preparation").is_some());
        }
    }

    #[test]
    fn loss_selection_reaches_a_real_two_iteration_cpu_run_receipt() {
        let (_root, config) = real_two_iteration_config_v1(
            "cpu",
            ExpandedLossSelectionV1::GaeAdvantageValueV1 {
                gamma: 1.0,
                lambda: 0.9,
                entropy_coefficient: 0.0,
                pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1::default(),
            },
            ExpandedUpdateBackendV1::Cpu,
        );
        config.validate_v1().unwrap();
        let result = run_native_expanded_training_v1(&config, None).unwrap();
        assert_eq!(result["loss_identity"], "gae_advantage_value/v1");
        assert_eq!(
            last_update_loss_identity_v1(&result),
            "gae_advantage_value/v1"
        );
        let manifest: Value =
            read_json(&config.output_directory.join("run.json"), SMALL_CAP).unwrap();
        assert_eq!(manifest["loss_selection"]["kind"], "gae_advantage_value_v1");
        // An unconverted run keeps its plan's historical digests and carries
        // no no-state-digest contract member.
        assert_eq!(
            manifest["feature_contract_digest"],
            FEATURE_CONTRACT_DIGEST_V3
        );
        assert_eq!(
            manifest["feature_encoding_digest"],
            FEATURE_ENCODING_DIGEST_V3
        );
        assert!(manifest.get("input_contract").is_none());
    }

    fn e_supported_run_config_v1(
        label: &str,
    ) -> (
        crate::test_temp_dir_v1::TempTestDir,
        NativeExpandedTrainingRunV1,
    ) {
        let (root, mut config) = real_two_iteration_config_v1(
            label,
            ExpandedLossSelectionV1::GaeAdvantageValueV1 {
                gamma: 1.0,
                lambda: 0.9,
                entropy_coefficient: 0.0,
                pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1::default(),
            },
            ExpandedUpdateBackendV1::Cpu,
        );
        config.learning_rate = 0.0001;
        config.e_supported = Some(ESupportedRunOptionsV1 {
            teacher: config.initial_source.clone(),
            treatment: true,
            prior_deck_indices: (0..9).collect(),
            selection_transition_cap: 128,
            // Update 0 is supervised; update 1 is a declared ordinary update.
            slots: vec![
                vec![ESupportedSlotV1 {
                    trajectory_index: 0,
                    case_id: format!("{label}/main/update/0/episode/0"),
                }],
                vec![],
            ],
        });
        (root, config)
    }

    fn iteration_receipt_v1(result: &Value, index: usize) -> Value {
        let pin: PinnedFileV1 =
            serde_json::from_value(result["iterations"][index].clone()).unwrap();
        read_pin(&pin).unwrap()
    }

    #[test]
    fn e_supported_run_binds_packets_resumes_and_replays() {
        let (_root, config) = e_supported_run_config_v1("e-run-a");
        config.validate_v1().unwrap();
        let first = run_native_expanded_training_v1(&config, Some(1)).unwrap();
        assert_eq!(first["completed_iterations"], 1);
        // The second invocation re-validates the E prefix before its new update.
        let result = run_native_expanded_training_v1(&config, None).unwrap();
        assert_eq!(result["complete"], true);
        let supervised = iteration_receipt_v1(&result, 0);
        let ordinary = iteration_receipt_v1(&result, 1);
        assert_eq!(supervised["e_supported"]["scheduled"], 1);
        assert_eq!(ordinary["e_supported"]["scheduled"], 0);
        assert_eq!(ordinary["e_supported"]["valid"], 0);
        let update: PinnedFileV1 = serde_json::from_value(ordinary["update"].clone()).unwrap();
        let checkpoint = parse_pin(&read_pin(&update).unwrap(), "checkpoint").unwrap();
        let checkpoint = read_pin_bounded(&checkpoint, ARTIFACT_CAP).unwrap();
        assert_eq!(checkpoint["e_supported"]["continuation"]["treatment"], true);
        assert_eq!(result["actual_identity"]["adam_step"], 2);
        // A complete rerun only verifies; a fresh directory replays identically.
        assert_eq!(
            run_native_expanded_training_v1(&config, None).unwrap(),
            result
        );
        let mut replay = config.clone();
        replay.output_directory = config.output_directory.with_file_name("run-replay");
        let again = run_native_expanded_training_v1(&replay, None).unwrap();
        assert_eq!(
            again["actual_identity"]["state_sha256"],
            result["actual_identity"]["state_sha256"]
        );
        assert_eq!(
            iteration_receipt_v1(&again, 0)["e_supported"]["packet"]["sha256"],
            supervised["e_supported"]["packet"]["sha256"]
        );
        // The plan, including the treatment bit, is bound for resume.
        let mut changed = config.clone();
        changed.e_supported.as_mut().unwrap().treatment = false;
        let error = run_native_expanded_training_v1(&changed, None).unwrap_err();
        assert!(error.contains("resume plan"), "{error}");
    }

    fn soft_q_run_config_v1(
        label: &str,
        arm: SoftQArmV1,
        workers: usize,
    ) -> (
        crate::test_temp_dir_v1::TempTestDir,
        NativeExpandedTrainingRunV1,
    ) {
        let (root, mut config) = real_two_iteration_config_v1(
            label,
            ExpandedLossSelectionV1::GaeAdvantageValueV1 {
                gamma: 1.0,
                lambda: 0.9,
                entropy_coefficient: 0.0,
                pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1::default(),
            },
            ExpandedUpdateBackendV1::Cpu,
        );
        config.learning_rate = 0.0001;
        config.soft_q = Some(SoftQRunOptionsV1 {
            arm,
            case_namespace: "sq1-test/r0/s0".into(),
            prior_deck_indices: (0..9).collect(),
            teacher_workers: workers,
            engineering_zero_treatment: false,
        });
        (root, config)
    }

    /// TP1 Stage B: a stand-in orchestrator writes each update's packet, bound
    /// to that update's start checkpoint, once the previous iteration ends.
    fn spawn_packet_writer_v1(
        config: &NativeExpandedTrainingRunV1,
        updates: usize,
        tamper_update: Option<usize>,
    ) -> std::thread::JoinHandle<()> {
        let options = config.search_targets.clone().unwrap();
        let run = config.output_directory.clone();
        let initial = config.initial_source.checkpoint.clone();
        std::thread::spawn(move || {
            std::fs::create_dir_all(&options.packets_directory).unwrap();
            for u in 0..updates {
                let start = if u == 0 {
                    json!(initial)
                } else {
                    let complete = run
                        .join("iterations")
                        .join(format!("{:06}", u - 1))
                        .join("complete.json");
                    while !complete.exists() {
                        std::thread::sleep(std::time::Duration::from_millis(50));
                    }
                    let receipt = read_json(&complete, SMALL_CAP).unwrap();
                    let update = read_pin(&parse_pin(&receipt, "update").unwrap()).unwrap();
                    update["checkpoint"].clone()
                };
                let bound = if tamper_update == Some(u) { u + 7 } else { u };
                let game = options.packets_directory.join(format!("game-{u}.jsonl"));
                std::fs::write(
                    &game,
                    format!(
                        "{{\"game\":{u}}}
"
                    ),
                )
                .unwrap();
                let packet = json!({"schema":"tp1b-search-targets/v1","binding":{
                    "run":options.run,"arm":options.arm,"seed":options.seed,"update":bound,
                    "start_checkpoint":start,"case":null,"game":pin(&game).unwrap(),
                    "allocation":{"initial":32000,"refresh":16000,"total":512000}},"rows":[]});
                std::fs::write(
                    options.packet_path_v1(u),
                    serde_json::to_vec(&packet).unwrap(),
                )
                .unwrap();
            }
        })
    }

    fn search_targets_run_config_v1(
        label: &str,
    ) -> (
        crate::test_temp_dir_v1::TempTestDir,
        NativeExpandedTrainingRunV1,
    ) {
        let (root, mut config) = soft_q_run_config_v1(label, SoftQArmV1::Treatment, 2);
        config.soft_q = None;
        let packets = config.output_directory.with_extension("packets");
        let _ = std::fs::remove_dir_all(&packets);
        std::fs::create_dir_all(&packets).unwrap();
        let spec = packets.with_extension("spec.json");
        std::fs::write(&spec, b"{}").unwrap();
        config.search_targets = Some(SearchTargetsRunOptionsV1 {
            packets_directory: packets,
            bank_spec: pin(&spec).unwrap(),
            opponents: vec![SearchTargetsOpponentV1 {
                label: "T1".into(),
                source: config.initial_source.clone(),
            }],
            coefficient: 1.0,
            denominator: 32,
            run: label.into(),
            arm: "T".into(),
            seed: 1,
            update_offset: 0,
            wait_seconds: 600,
            allocation: json!({"initial":32000,"refresh":16000,"total":512000}),
            target: Default::default(),
            cap: Default::default(),
        });
        (root, config)
    }

    /// TP1 Stage B: a packet is refused before its update when its searched
    /// game is not an authenticated record of its case (even with no rows),
    /// when it is bound to another update, or when STOP exists, even if the
    /// packet is already there.
    #[test]
    fn search_target_runs_refuse_unbound_packets_and_honor_stop() {
        let (_fake_root, config) = search_targets_run_config_v1("st-run-fake-game");
        config.validate_v1().unwrap();
        let writer = spawn_packet_writer_v1(&config, 1, None);
        let error = run_native_expanded_training_v1(&config, None).unwrap_err();
        writer.join().unwrap();
        assert!(!error.is_empty());
        assert!(!config
            .output_directory
            .join("iterations/000000/complete.json")
            .exists());
        let (_tampered_root, tampered) = search_targets_run_config_v1("st-run-tampered");
        let writer = spawn_packet_writer_v1(&tampered, 1, Some(0));
        let error = run_native_expanded_training_v1(&tampered, None).unwrap_err();
        writer.join().unwrap();
        assert!(
            error.contains("another run, arm, seed or update"),
            "{error}"
        );
        let (_stopped_root, stopped) = search_targets_run_config_v1("st-run-stopped");
        let writer = spawn_packet_writer_v1(&stopped, 1, None);
        writer.join().unwrap();
        let options = stopped.search_targets.as_ref().unwrap();
        std::fs::write(options.packets_directory.join("STOP"), b"").unwrap();
        let error = run_native_expanded_training_v1(&stopped, None).unwrap_err();
        assert!(error.contains("stopped"), "{error}");
    }

    /// W5 (`w5-xact-v1`) through the production run path: every receipt
    /// records the chain-only ledger from the launcher's source, the ledger
    /// never changes a state (two runs with different ledgers reach the same
    /// hashes), `stop_at_usec` stops after the first boundary that reaches
    /// it, and the resumed run reaches the same hashes.
    #[test]
    fn w5_run_records_the_chain_ledger_stops_at_it_and_replays() {
        let gae = ExpandedLossSelectionV1::GaeAdvantageValueV1 {
            gamma: 1.0,
            lambda: 0.9,
            entropy_coefficient: 0.0,
            pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1::default(),
        };
        let w5_config = |label: &str, closed: u64, stop: Option<u64>| {
            let (root_guard, mut config) =
                real_two_iteration_config_v1(label, gae, ExpandedUpdateBackendV1::Cpu);
            let root = config.output_directory.parent().unwrap().to_path_buf();
            let stat = root.join("cpu.stat");
            fs::write(&stat, "usage_usec 1000\nuser_usec 600\nsystem_usec 400\n").unwrap();
            let source = root.join("ledger-source.json");
            let mut document = json!({"schema":CHAIN_LEDGER_SOURCE_SCHEMA_V1,"chain":"w5/chain1",
                "closed_usec":closed,"cpu_stat":stat,"instance":2});
            if let Some(stop) = stop {
                document["stop_at_usec"] = json!(stop);
            }
            fs::write(&source, serde_json::to_vec(&document).unwrap()).unwrap();
            config.ex1 = Some(Ex1RunOptionsV1 {
                run: "w5/chain1".into(),
                update_offset: 0,
                coefficient: 1.0,
                cap:
                    crate::expanded_deck_training_v1::search_targets_v1::SearchTargetCapV1::Ratio {
                        kappa: 2.0,
                    },
                w5: Some(W5RunOptionsV1 {
                    budget: 1_500,
                    key_memo_mib: 512,
                }),
            });
            config.chain_ledger = Some(ChainLedgerOptionsV1 { source });
            config.validate_v1().unwrap();
            (root_guard, config, document)
        };
        let states = |result: &Value| {
            (0..2)
                .map(|i| {
                    let update: PinnedFileV1 =
                        serde_json::from_value(iteration_receipt_v1(result, i)["update"].clone())
                            .unwrap();
                    read_pin(&update).unwrap()["after_state_sha256"].clone()
                })
                .collect::<Vec<_>>()
        };
        let (_a_root, a, _) = w5_config("w5-ledger-a", 5_000, None);
        let result = run_native_expanded_training_v1(&a, None).unwrap();
        assert_eq!(result["complete"], true);
        for i in 0..2 {
            let receipt = iteration_receipt_v1(&result, i);
            assert_eq!(receipt["chain_ledger"]["usec"], 6_000);
            assert_eq!(receipt["chain_ledger"]["instance"], 2);
            let update: PinnedFileV1 = serde_json::from_value(receipt["update"].clone()).unwrap();
            let document = read_pin(&update).unwrap();
            let ex1 = read_pin(&parse_pin(&document["ex1"], "receipt").unwrap()).unwrap();
            assert_eq!(ex1["method"], "w5-xact-v1");
            assert_eq!(ex1["w5"]["budget"], 1_500);
            let telemetry = ex1["w5"]["step_telemetry"].as_bool().unwrap();
            assert_eq!(telemetry, i == 0, "update {i}");
        }
        let (_b_root, b, _) = w5_config("w5-ledger-b", 9_000_000, None);
        let other = run_native_expanded_training_v1(&b, None).unwrap();
        assert_eq!(
            states(&result),
            states(&other),
            "the ledger changed a state"
        );
        let (_c_root, c, mut document) = w5_config("w5-ledger-c", 5_000, Some(6_000));
        let stopped = run_native_expanded_training_v1(&c, None).unwrap();
        assert_eq!(stopped["completed_iterations"], 1);
        assert_eq!(stopped["complete"], false);
        // A relaunch with the same stop value does no new work.
        let again = run_native_expanded_training_v1(&c, None).unwrap();
        assert_eq!(again["completed_iterations"], 1);
        document["stop_at_usec"] = Value::Null;
        fs::write(
            &c.chain_ledger.as_ref().unwrap().source,
            serde_json::to_vec(&document).unwrap(),
        )
        .unwrap();
        let resumed = run_native_expanded_training_v1(&c, None).unwrap();
        assert_eq!(resumed["complete"], true);
        assert_eq!(states(&result), states(&resumed), "resume changed a state");
        // An ordinary config without the ledger keeps its receipts.
        assert!(iteration_receipt_v1(&result, 0)
            .get("chain_ledger")
            .is_some());
        let (_plain_root, plain) =
            real_two_iteration_config_v1("w5-ledger-plain", gae, ExpandedUpdateBackendV1::Cpu);
        plain.validate_v1().unwrap();
        assert!(serde_json::to_value(&plain)
            .unwrap()
            .get("chain_ledger")
            .is_none());
    }

    #[test]
    fn w5_ex1_prepared_and_sealed_run_matches_serial_states() {
        use crate::expanded_deck_training_v1::RecordEnvelopeV1 as Envelope;
        let gae = ExpandedLossSelectionV1::GaeAdvantageValueV1 {
            gamma: 1.0,
            lambda: 0.95,
            entropy_coefficient: 0.0,
            pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1::default(),
        };
        let ex1_opts = Ex1RunOptionsV1 {
            run: "w5/chain-prep-test".into(),
            update_offset: 0,
            coefficient: 1.0,
            cap: crate::expanded_deck_training_v1::search_targets_v1::SearchTargetCapV1::Ratio {
                kappa: 2.0,
            },
            w5: Some(W5RunOptionsV1 {
                budget: 1_500,
                key_memo_mib: 512,
            }),
        };
        let (_serial_dir, mut serial) =
            real_two_iteration_config_v1("w5-ex1-serial", gae, ExpandedUpdateBackendV1::Cpu);
        let serial_root = serial.output_directory.parent().unwrap().to_path_buf();
        serial.ex1 = Some(ex1_opts.clone());
        serial.validate_v1().unwrap();

        let (_prepared_dir, mut prepared) =
            real_two_iteration_config_v1("w5-ex1-prep-zstd", gae, ExpandedUpdateBackendV1::Cpu);
        let prepared_root = prepared.output_directory.parent().unwrap().to_path_buf();
        prepared.ex1 = Some(ex1_opts);
        prepared.collection_workers = 2;
        prepared.preparation_workers = 2;
        prepared.record_envelope = Envelope::Zstd1;
        prepared.validate_v1().unwrap();

        let serial_res = run_native_expanded_training_v1(&serial, None).unwrap();
        let prepared_res = run_native_expanded_training_v1(&prepared, None).unwrap();
        assert_eq!(
            prepared_res["actual_identity"]["state_sha256"],
            serial_res["actual_identity"]["state_sha256"]
        );
        for i in 0..2 {
            let s_up: PinnedFileV1 =
                serde_json::from_value(iteration_receipt_v1(&serial_res, i)["update"].clone())
                    .unwrap();
            let p_up: PinnedFileV1 =
                serde_json::from_value(iteration_receipt_v1(&prepared_res, i)["update"].clone())
                    .unwrap();
            let s_doc = read_pin(&s_up).unwrap();
            let p_doc = read_pin(&p_up).unwrap();
            assert_eq!(p_doc["after_state_sha256"], s_doc["after_state_sha256"]);
            assert!(p_doc.get("update_preparation").is_some());
        }
        let _ = fs::remove_dir_all(&serial_root);
        let _ = fs::remove_dir_all(&prepared_root);
    }

    /// Bookkeeping design 2.3, the crash point, in both record formats: an
    /// update interrupted after its checkpoint's publication and before
    /// `update.json` resumes in a new attempt that reuses the original
    /// collection and reaches the uninterrupted run's states. The inventory
    /// of both attempts is exactly the frozen one: the interrupted attempt
    /// holds its collection, both commands, its update input and an update
    /// directory with the published checkpoint and no `update.json`, whose
    /// bytes equal the resumed attempt's checkpoint; the resumed attempt's
    /// collection directory stays unused, its update input pins the original
    /// collection and its update command differs only in the output
    /// directory.
    #[test]
    fn a_crash_after_the_checkpoint_resumes_in_a_new_attempt_with_the_same_states() {
        let gae = ExpandedLossSelectionV1::GaeAdvantageValueV1 {
            gamma: 1.0,
            lambda: 0.9,
            entropy_coefficient: 0.0,
            pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1::default(),
        };
        for format in [
            crate::expanded_deck_training_v1::CheckpointRecordFormatV1::V1,
            crate::expanded_deck_training_v1::CheckpointRecordFormatV1::V2,
        ] {
            let label = format!("crash-point-{format:?}");
            let (_plain_root, mut plain) = real_two_iteration_config_v1(
                &format!("{label}-plain"),
                gae,
                ExpandedUpdateBackendV1::Cpu,
            );
            plain.record_format = format;
            let (_crashed_root, mut crashed) =
                real_two_iteration_config_v1(&label, gae, ExpandedUpdateBackendV1::Cpu);
            crashed.record_format = format;
            let reference = run_native_expanded_training_v1(&plain, None).unwrap();
            crate::expanded_deck_training_v1::arm_crash_point_for_test_v1();
            let error = run_native_expanded_training_v1(&crashed, None).unwrap_err();
            assert!(error.contains("crash point"), "{error}");
            // Every file of the interrupted attempt, recursively, with its bytes.
            let inventory = |dir: &Path| -> std::collections::BTreeMap<String, Vec<u8>> {
                let mut out = std::collections::BTreeMap::new();
                let mut stack = vec![dir.to_path_buf()];
                while let Some(next) = stack.pop() {
                    for entry in fs::read_dir(&next).unwrap() {
                        let path = entry.unwrap().path();
                        if path.is_dir() {
                            stack.push(path);
                        } else {
                            let rel = path
                                .strip_prefix(dir)
                                .unwrap()
                                .to_string_lossy()
                                .replace(std::path::MAIN_SEPARATOR, "/");
                            out.insert(rel, fs::read(&path).unwrap());
                        }
                    }
                }
                out
            };
            let interrupted = crashed
                .output_directory
                .join("iterations")
                .join("000000")
                .join("attempt-000000");
            let before = inventory(&interrupted);
            let resumed = run_native_expanded_training_v1(&crashed, None).unwrap();
            assert_eq!(
                before,
                inventory(&interrupted),
                "{label}: the resume changed the interrupted attempt"
            );
            let names: Vec<&str> = before.keys().map(String::as_str).collect();
            assert!(
                names.iter().all(|name| [
                    "collect-command.json",
                    "update-input.json",
                    "update-command.json",
                    "update/checkpoint.json",
                    "collect/collection.json"
                ]
                .contains(name)
                    || (name.starts_with("collect/episode-") && name.ends_with(".json"))),
                "{label}: {names:?}"
            );
            for required in [
                "collect-command.json",
                "update-input.json",
                "update-command.json",
                "update/checkpoint.json",
                "collect/collection.json",
            ] {
                assert!(before.contains_key(required), "{label}: {required} missing");
            }
            let after = inventory(
                &crashed
                    .output_directory
                    .join("iterations")
                    .join("000000")
                    .join("attempt-000001"),
            );
            assert_eq!(
                after.keys().map(String::as_str).collect::<Vec<_>>(),
                vec![
                    "collect-command.json",
                    "update-command.json",
                    "update-input.json",
                    "update/checkpoint.json",
                    "update/update.json"
                ],
                "{label}"
            );
            assert_eq!(resumed["complete"], true);
            let states = |result: &Value| {
                (0..2)
                    .map(|i| {
                        let update: PinnedFileV1 = serde_json::from_value(
                            iteration_receipt_v1(result, i)["update"].clone(),
                        )
                        .unwrap();
                        read_pin(&update).unwrap()["after_state_sha256"].clone()
                    })
                    .collect::<Vec<_>>()
            };
            assert_eq!(states(&reference), states(&resumed), "{label}");
            let iteration = crashed.output_directory.join("iterations").join("000000");
            let names = |dir: &Path| {
                let mut out: Vec<String> = fs::read_dir(dir)
                    .unwrap()
                    .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                    .collect();
                out.sort();
                out
            };
            assert_eq!(
                names(&iteration),
                vec!["attempt-000000", "attempt-000001", "complete.json"]
            );
            let first = iteration.join("attempt-000000");
            let second = iteration.join("attempt-000001");
            assert_eq!(
                names(&first),
                vec![
                    "collect",
                    "collect-command.json",
                    "update",
                    "update-command.json",
                    "update-input.json"
                ]
            );
            assert!(!first.join("update/update.json").exists());
            assert!(first.join("update/checkpoint.json").exists());
            assert_eq!(
                fs::read(first.join("update/checkpoint.json")).unwrap(),
                fs::read(second.join("update/checkpoint.json")).unwrap(),
                "{label}: the update is deterministic"
            );
            assert!(first.join("collect/collection.json").exists());
            assert!(!second.join("collect").exists() || names(&second.join("collect")).is_empty());
            let read = |path: PathBuf| -> Value {
                serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
            };
            let original = read(second.join("update-input.json"))["collection"]["path"]
                .as_str()
                .map(PathBuf::from)
                .unwrap();
            assert_eq!(
                original.canonicalize().unwrap(),
                first
                    .join("collect")
                    .join("collection.json")
                    .canonicalize()
                    .unwrap()
            );
            let mut a = read(first.join("update-command.json"));
            let mut b = read(second.join("update-command.json"));
            a["output_directory"] = Value::Null;
            b["output_directory"] = Value::Null;
            assert_eq!(a, b, "{label}: commands differ beyond the output directory");
            assert_ne!(
                read(first.join("collect-command.json"))["output_directory"],
                read(second.join("collect-command.json"))["output_directory"]
            );
            let log = fs::read_to_string(crashed.output_directory.join("restarts.log")).unwrap();
            assert!(log.contains("iteration 0: restart incomplete phase in attempt 1"));
        }
    }

    /// TP1 Stage B's ledger: with `record_process_cpu`, every iteration
    /// receipt records the driver's own process CPU at its boundary,
    /// nondecreasing; without it receipts are unchanged.
    #[test]
    fn record_process_cpu_marks_every_iteration_boundary() {
        let (_marks_root, mut config) = soft_q_run_config_v1("cpu-marks", SoftQArmV1::Treatment, 1);
        config.soft_q = None;
        config.record_process_cpu = true;
        let result = run_native_expanded_training_v1(&config, None).unwrap();
        let marks: Vec<f64> = (0..2)
            .map(|i| {
                iteration_receipt_v1(&result, i)["driver_process_cpu_seconds"]
                    .as_f64()
                    .unwrap()
            })
            .collect();
        assert!(marks[0] > 0.0 && marks[1] >= marks[0], "{marks:?}");
        let (_plain_root, mut plain) =
            soft_q_run_config_v1("cpu-marks-off", SoftQArmV1::Treatment, 1);
        plain.soft_q = None;
        let result = run_native_expanded_training_v1(&plain, None).unwrap();
        assert!(iteration_receipt_v1(&result, 0)
            .get("driver_process_cpu_seconds")
            .is_none());
    }

    /// Design section 6.2: with the whole teacher run but no target applied,
    /// an SQ1 update equals the ordinary update bit for bit.
    #[test]
    fn soft_q_zero_treatment_equals_the_ordinary_update() {
        let (_zero_root, mut zero) = soft_q_run_config_v1("sq-run-zero", SoftQArmV1::Treatment, 2);
        zero.soft_q.as_mut().unwrap().engineering_zero_treatment = true;
        let (_ordinary_root, mut ordinary) =
            soft_q_run_config_v1("sq-run-ordinary", SoftQArmV1::Treatment, 2);
        ordinary.soft_q = None;
        let z = run_native_expanded_training_v1(&zero, Some(1)).unwrap();
        let o = run_native_expanded_training_v1(&ordinary, Some(1)).unwrap();
        let state = |r: &Value| {
            let d = read_pin(
                &serde_json::from_value(iteration_receipt_v1(r, 0)["update"].clone()).unwrap(),
            )
            .unwrap();
            (d["after_state_sha256"].clone(), d["adam_step"].clone())
        };
        assert_eq!(state(&z), state(&o));
        let d = read_pin(
            &serde_json::from_value(iteration_receipt_v1(&z, 0)["update"].clone()).unwrap(),
        )
        .unwrap();
        assert_eq!(d["soft_q"]["available"], 1, "the teacher ran");
        assert!(
            d["soft_q"]["gradient_exposure"].is_null(),
            "no target applied"
        );
    }

    #[test]
    fn soft_q_run_binds_packets_resumes_replays_and_diagnoses() {
        let (_root, config) = soft_q_run_config_v1("sq-run-a", SoftQArmV1::Treatment, 3);
        config.validate_v1().unwrap();
        let first = run_native_expanded_training_v1(&config, Some(1)).unwrap();
        assert_eq!(first["completed_iterations"], 1);
        let result = run_native_expanded_training_v1(&config, None).unwrap();
        assert_eq!(result["complete"], true);
        let receipt = iteration_receipt_v1(&result, 0);
        assert_eq!(receipt["soft_q"]["scheduled"], 1);
        assert_eq!(receipt["soft_q"]["available"], 1);
        let update: PinnedFileV1 = serde_json::from_value(receipt["update"].clone()).unwrap();
        let document = read_pin(&update).unwrap();
        let checkpoint = parse_pin(&document, "checkpoint").unwrap();
        let checkpoint = read_pin_bounded(&checkpoint, ARTIFACT_CAP).unwrap();
        assert_eq!(checkpoint["soft_q"]["continuation"]["arm"], "treatment");
        let packet = read_pin_bounded(
            &parse_pin(&document["soft_q"], "packet").unwrap(),
            ARTIFACT_CAP,
        )
        .unwrap();
        let slot = &packet["slots"][0];
        assert_eq!(slot["status"], "available");
        assert_eq!(slot["ordinals"].as_array().unwrap().len(), 16);
        assert!(
            document["soft_q"]["gradient_exposure"]["auxiliary_loss"]
                .as_f64()
                .unwrap()
                >= 0.0
        );
        let movement = document["soft_q"]["movement"].as_array().unwrap();
        assert_eq!(movement.len(), 1);
        assert!(movement[0]["deployed_tv"].as_f64().unwrap() >= 0.0);
        // A complete rerun only verifies; a fresh directory replays identically,
        // and the teacher's worker count changes no record.
        assert_eq!(
            run_native_expanded_training_v1(&config, None).unwrap(),
            result
        );
        let (_serial_root, serial) =
            soft_q_run_config_v1("sq-run-serial", SoftQArmV1::Treatment, 1);
        let again = run_native_expanded_training_v1(&serial, None).unwrap();
        assert_eq!(
            again["actual_identity"]["state_sha256"],
            result["actual_identity"]["state_sha256"]
        );
        let again_document = read_pin(
            &serde_json::from_value(iteration_receipt_v1(&again, 0)["update"].clone()).unwrap(),
        )
        .unwrap();
        let again_packet = read_pin_bounded(
            &parse_pin(&again_document["soft_q"], "packet").unwrap(),
            ARTIFACT_CAP,
        )
        .unwrap();
        // Every slot of every update is the same apart from execution metadata
        // (teacher_workers sits in the options) and the label-dependent
        // opponent identity of these synthetic sources.
        for iteration in 0..2 {
            let packet_of = |r: &Value| {
                let d = read_pin(
                    &serde_json::from_value(iteration_receipt_v1(r, iteration)["update"].clone())
                        .unwrap(),
                )
                .unwrap();
                let mut p =
                    read_pin_bounded(&parse_pin(&d["soft_q"], "packet").unwrap(), ARTIFACT_CAP)
                        .unwrap();
                for slot in p["slots"].as_array_mut().unwrap() {
                    slot.as_object_mut().unwrap().remove("opponent_identity");
                }
                p["slots"].clone()
            };
            assert_eq!(
                packet_of(&again),
                packet_of(&result),
                "iteration {iteration}"
            );
        }
        assert!(again_packet["slots"].is_array());
        // The arm is bound for resume.
        let mut changed = config.clone();
        changed.soft_q.as_mut().unwrap().arm = SoftQArmV1::ShuffledQ;
        let error = run_native_expanded_training_v1(&changed, None).unwrap_err();
        assert!(error.contains("resume plan"), "{error}");
        // The shuffled arm shares the treatment's worlds: same census, and its
        // target is built from the permuted means.
        let (_shuffled_root, shuffled) =
            soft_q_run_config_v1("sq-run-shuffled", SoftQArmV1::ShuffledQ, 3);
        let s = run_native_expanded_training_v1(&shuffled, Some(1)).unwrap();
        let s_document = read_pin(
            &serde_json::from_value(iteration_receipt_v1(&s, 0)["update"].clone()).unwrap(),
        )
        .unwrap();
        let s_packet = read_pin_bounded(
            &parse_pin(&s_document["soft_q"], "packet").unwrap(),
            ARTIFACT_CAP,
        )
        .unwrap();
        assert_eq!(s_packet["slots"][0]["ordinals"], slot["ordinals"]);
        assert_eq!(s_packet["slots"][0]["mean_returns"], slot["mean_returns"]);
        assert!(s_packet["slots"][0]["permutation"].is_array());
        // Diagnostic: construction equals the run's teaching census at the
        // same case; assessment uses independent worlds.
        let collection = read_pin(&parse_pin(&receipt, "collection").unwrap()).unwrap();
        let trajectories: Vec<PinnedFileV1> =
            serde_json::from_value(collection["trajectories"].clone()).unwrap();
        let output = config.output_directory.with_file_name("diagnostic");
        let diagnostic = crate::expanded_deck_training_v1::execute_v1(
            ExpandedTrainingCommandV1::SoftQDiagnostic {
                parent: config.initial_source.clone(),
                prior_deck_indices: (0..9).collect(),
                teacher_workers: 2,
                cases: vec![
                    crate::expanded_deck_training_v1::soft_q_teacher_v1::SoftQDiagnosticCaseV1 {
                        case: "sq1-test/r0/s0/u000000/slot0".into(),
                        trajectory: trajectories[0].clone(),
                    },
                ],
                output_directory: output,
            },
        )
        .unwrap();
        let case = &diagnostic["cases"][0];
        assert_eq!(case["construction"], slot["ordinals"]);
        assert_eq!(case["assessment"].as_array().unwrap().len(), 16);
        assert_ne!(case["assessment"], case["construction"]);
        assert_eq!(case["target"], slot["target"]);
    }

    #[test]
    fn e_supported_run_rejects_incompatible_execution_and_schedules() {
        let (_root, base) = e_supported_run_config_v1("e-run-validation");
        base.validate_v1().unwrap();
        let mut prepared = base.clone();
        prepared.preparation_workers = 2;
        assert!(prepared.validate_v1().is_err());
        let mut short = base.clone();
        short.e_supported.as_mut().unwrap().slots.pop();
        assert!(short.validate_v1().is_err());
        let mut outside = base.clone();
        outside.e_supported.as_mut().unwrap().slots[1] = vec![ESupportedSlotV1 {
            trajectory_index: 1,
            case_id: "outside".into(),
        }];
        assert!(outside.validate_v1().is_err());
        let mut repeated = base.clone();
        let slot = repeated.e_supported.as_ref().unwrap().slots[0][0].clone();
        repeated.e_supported.as_mut().unwrap().slots[1] = vec![slot];
        assert!(repeated.validate_v1().is_err());
        let mut legacy_loss = base.clone();
        legacy_loss.loss_selection = ExpandedLossSelectionV1::TerminalReinforceValueV3;
        assert!(legacy_loss.validate_v1().is_err());
        // Absent E keeps the existing wire bytes.
        let mut ordinary = base;
        ordinary.e_supported = None;
        assert!(value(&ordinary).unwrap().get("e_supported").is_none());
    }

    /// `real_two_iteration_config_v1` with two games per iteration, collected
    /// and prepared on two workers, so the parallel collection, its idle-worker
    /// parse-ahead and the parallel update preparation all run.
    fn parallel_two_iteration_config_v1(
        label: &str,
    ) -> (
        crate::test_temp_dir_v1::TempTestDir,
        NativeExpandedTrainingRunV1,
    ) {
        let (root, mut config) = real_two_iteration_config_v1(
            label,
            ExpandedLossSelectionV1::GaeAdvantageValueV1 {
                gamma: 1.0,
                lambda: 0.9,
                entropy_coefficient: 0.0,
                pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1::default(),
            },
            ExpandedUpdateBackendV1::Cpu,
        );
        for (iteration, scheduled) in config.iterations.iter_mut().enumerate() {
            let mut second = scheduled.episodes[0].clone();
            second.episode.id = format!("{label}-iter-{iteration}-second");
            second.episode.seed += 1_000;
            second.episode.starting_player = 1;
            scheduled.episodes.push(second);
        }
        config.collection_workers = 2;
        config.preparation_workers = 2;
        (root, config)
    }

    /// B5 through the run driver: a run under `portable-math-v1` with
    /// parallel collection and preparation trains the same bits on two
    /// workers as on one, and the same bits on every system (one pin, which
    /// CI checks on Windows and Linux). Its plan and each iteration's
    /// collection, trajectories, update and checkpoint name the math; the
    /// same run under the default math names none and trains other bits.
    #[test]
    fn portable_math_run_trains_one_state_on_every_system_and_worker_count() {
        let (_root, mut config) = parallel_two_iteration_config_v1("portable-math");
        config.training_math = TrainingMathV1::PortableV1;
        config.validate_v1().unwrap();
        let result = run_native_expanded_training_v1(&config, None).unwrap();
        assert_eq!(result["complete"], true);
        assert_eq!(result["actual_identity"]["adam_step"], 2);
        let manifest: Value =
            read_json(&config.output_directory.join("run.json"), SMALL_CAP).unwrap();
        assert_eq!(manifest["training_math"], "portable-math-v1");
        assert_eq!(manifest["config"]["training_math"], "portable-math-v1");
        for index in 0..2 {
            let receipt = iteration_receipt_v1(&result, index);
            let collection = read_pin(&parse_pin(&receipt, "collection").unwrap()).unwrap();
            assert_eq!(collection["training_math"], "portable-math-v1");
            let trajectories: Vec<PinnedFileV1> =
                serde_json::from_value(collection["trajectories"].clone()).unwrap();
            assert_eq!(trajectories.len(), 2);
            for trajectory in &trajectories {
                let document = read_pin_bounded(trajectory, ARTIFACT_CAP).unwrap();
                assert_eq!(document["training_math"], "portable-math-v1");
            }
            let update = read_pin(&parse_pin(&receipt, "update").unwrap()).unwrap();
            assert_eq!(update["training_math"], "portable-math-v1");
            let checkpoint = parse_pin(&update, "checkpoint").unwrap();
            let checkpoint = read_pin_bounded(&checkpoint, ARTIFACT_CAP).unwrap();
            assert_eq!(checkpoint["training_math"], "portable-math-v1");
            // The iteration receipt names its engine; the update receipt, the
            // checkpoint and the output identity (every digest) do not.
            assert_eq!(
                receipt["engine"],
                crate::engine_identity_v1::engine_identity_v1()
            );
            assert!(receipt["output_identity"].get("engine").is_none());
            assert!(update.get("engine").is_none());
            assert!(checkpoint.get("engine").is_none());
        }
        let engine = crate::engine_identity_v1::engine_identity_v1();
        assert_eq!(result["engine"], engine);
        let completion_path = config.output_directory.join("completion.json");
        let mut saved = read_json(&completion_path, SMALL_CAP).unwrap();
        assert_eq!(saved["engine"], engine);
        // Starting from this build's own final checkpoint prints nothing;
        // the same checkpoint under another running engine prints the line.
        let last: ExpandedModelSourceV1 = serde_json::from_value(result["source"].clone()).unwrap();
        assert_eq!(start_checkpoint_engine_note_v1(&last, &engine), None);
        let mut other = engine.clone();
        other["git_commit"] = json!("0".repeat(40));
        let line = start_checkpoint_engine_note_v1(&last, &other).unwrap();
        assert!(line.contains("different engine"), "{line}");
        // A completion another build of the same plan wrote (here, with the
        // other clean status, which run.json does not bind) is kept on a
        // rerun, not refused, and the train state is unchanged.
        saved["engine"]["git_clean"] = json!(!engine["git_clean"].as_bool().unwrap());
        fs::write(&completion_path, serde_json::to_vec(&saved).unwrap()).unwrap();
        let rerun = run_native_expanded_training_v1(&config, None).unwrap();
        assert_eq!(rerun["engine"], saved["engine"]);
        assert_eq!(rerun["actual_identity"], result["actual_identity"]);
        assert_eq!(read_json(&completion_path, SMALL_CAP).unwrap(), saved);
        let mut serial = config.clone();
        serial.collection_workers = 1;
        serial.preparation_workers = 1;
        serial.output_directory = config.output_directory.with_file_name("run-serial");
        let serial = run_native_expanded_training_v1(&serial, None).unwrap();
        assert_eq!(
            serial["actual_identity"]["state_sha256"],
            result["actual_identity"]["state_sha256"]
        );
        let mut platform = config.clone();
        platform.training_math = TrainingMathV1::PlatformLibm;
        platform.output_directory = config.output_directory.with_file_name("run-platform");
        let platform_result = run_native_expanded_training_v1(&platform, None).unwrap();
        assert_ne!(
            platform_result["actual_identity"]["state_sha256"],
            result["actual_identity"]["state_sha256"]
        );
        let manifest = fs::read_to_string(platform.output_directory.join("run.json")).unwrap();
        assert!(!manifest.contains("training_math"), "{manifest}");
        assert_eq!(
            result["actual_identity"]["state_sha256"],
            PORTABLE_PARALLEL_RUN_STATE_SHA256_V1
        );
    }

    /// mtg-kernel#921 at the run entry: a run whose start checkpoint was
    /// written by another engine, or by one that recorded none, prints exactly
    /// one line and then trains as usual; a fresh start and a checkpoint this
    /// engine wrote print nothing. The note sink stands in for stderr.
    #[test]
    fn run_entry_prints_one_line_for_a_start_checkpoint_from_another_or_no_recorded_engine() {
        let gae = ExpandedLossSelectionV1::GaeAdvantageValueV1 {
            gamma: 1.0,
            lambda: 0.9,
            entropy_coefficient: 0.0,
            pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1::default(),
        };
        let (_root, config) =
            real_two_iteration_config_v1("engine-note-run", gae, ExpandedUpdateBackendV1::Cpu);
        let run = |config: &NativeExpandedTrainingRunV1| {
            let mut notes = Vec::new();
            let result =
                run_native_expanded_training_noting_v1(config, Some(1), &mut notes).unwrap();
            assert_eq!(result["completed_iterations"], 1);
            assert!(config
                .output_directory
                .join("iterations/000000/complete.json")
                .is_file());
            (result, String::from_utf8(notes).unwrap())
        };
        // A fresh start: no checkpoint, no line.
        assert!(config.initial_source.checkpoint.is_none());
        let (fresh, notes) = run(&config);
        assert_eq!(notes, "");
        assert_eq!(fresh["actual_identity"]["adam_step"], 1);
        // Continuations from the checkpoint the fresh run wrote, each into its
        // own run directory, while its iteration receipt records this engine,
        // another engine, or none.
        let start: ExpandedModelSourceV1 = serde_json::from_value(fresh["source"].clone()).unwrap();
        let receipt_pin: PinnedFileV1 =
            serde_json::from_value(fresh["iterations"][0].clone()).unwrap();
        let receipt = read_pin(&receipt_pin).unwrap();
        let engine = crate::engine_identity_v1::engine_identity_v1();
        assert_eq!(receipt["engine"], engine);
        let continue_as = |name: &str, recorded: Option<Value>| {
            let mut edited = receipt.clone();
            match recorded {
                Some(recorded) => edited["engine"] = recorded,
                None => {
                    edited.as_object_mut().unwrap().remove("engine");
                }
            }
            fs::write(&receipt_pin.path, serde_json::to_vec(&edited).unwrap()).unwrap();
            let mut next = config.clone();
            next.initial_source = start.clone();
            next.output_directory = config.output_directory.with_file_name(name);
            run(&next)
        };
        let (same, notes) = continue_as("run-same-engine", Some(engine.clone()));
        assert_eq!(notes, "");
        assert_eq!(same["actual_identity"]["adam_step"], 2);
        let mut other = engine.clone();
        other["git_commit"] = json!("f".repeat(40));
        other["rules_version"] = json!(0);
        let (different, notes) = continue_as("run-other-engine", Some(other));
        assert_eq!(notes.lines().count(), 1, "{notes}");
        assert!(notes.ends_with("; continuing\n"), "{notes}");
        assert!(notes.contains("written by a different engine"), "{notes}");
        assert!(notes.contains(&"f".repeat(40)), "{notes}");
        assert!(notes.contains(env!("MTG_KERNEL_BUILD_GIT_HEAD")), "{notes}");
        let (unrecorded, notes) = continue_as("run-no-engine", None);
        assert_eq!(notes.lines().count(), 1, "{notes}");
        assert!(notes.ends_with("; continuing\n"), "{notes}");
        assert!(notes.contains("has no recorded engine identity"), "{notes}");
        // The note changes nothing the run trains or records.
        for result in [&different, &unrecorded] {
            for field in ["adam_step", "state_sha256"] {
                assert_eq!(
                    result["actual_identity"][field],
                    same["actual_identity"][field]
                );
            }
            assert_eq!(result["engine"], engine);
        }
    }

    /// mtg-kernel#921: a run starting from a checkpoint finds the engine its
    /// iteration receipt recorded, and reports a different or missing one in
    /// one line; a match or a fresh start reports nothing.
    #[test]
    fn start_checkpoint_engine_note_reports_a_different_or_missing_engine_only() {
        let root = temporary_directory("engine-note");
        let engine = crate::engine_identity_v1::engine_identity_v1();
        let iteration = root.join("run").join("iterations").join("000003");
        let update_directory = iteration.join("attempt-000001").join("update");
        fs::create_dir_all(&update_directory).unwrap();
        let checkpoint_bytes = br#"{"checkpoint":"fixture"}"#;
        fs::write(update_directory.join("checkpoint.json"), checkpoint_bytes).unwrap();
        let checkpoint = PinnedFileV1 {
            path: update_directory.join("checkpoint.json"),
            sha256: digest(checkpoint_bytes),
        };
        let update_bytes =
            serde_json::to_vec(&json!({"complete":true,"checkpoint":checkpoint})).unwrap();
        fs::write(update_directory.join("update.json"), &update_bytes).unwrap();
        let update = PinnedFileV1 {
            path: update_directory.join("update.json"),
            sha256: digest(&update_bytes),
        };
        let write_receipt = |engine: Option<&Value>| {
            let mut receipt = json!({"iteration":3,"update":update});
            if let Some(engine) = engine {
                receipt["engine"] = engine.clone();
            }
            fs::write(
                iteration.join("complete.json"),
                serde_json::to_vec(&receipt).unwrap(),
            )
            .unwrap();
        };
        let source = |checkpoint: Option<PinnedFileV1>| ExpandedModelSourceV1 {
            play_import: PinnedFileV1 {
                path: root.join("descriptor.json"),
                sha256: "0".repeat(64),
            },
            feature_transfer: crate::sideboard_play_policy_v1::FrozenPlayObservationTransferV3 {
                expected_feature_contract_digest: String::new(),
                expected_feature_encoding_digest: String::new(),
            },
            checkpoint,
            s_learner: None,
            w_learner: None,
            e_learner: None,
            x_learner: None,
        };
        let note =
            |source: &ExpandedModelSourceV1| start_checkpoint_engine_note_v1(source, &engine);
        let unrecorded = |source: &ExpandedModelSourceV1| {
            let line = note(source).expect("a line");
            assert!(line.contains("no recorded engine identity"), "{line}");
            assert!(line.contains(env!("MTG_KERNEL_BUILD_GIT_HEAD")), "{line}");
        };
        // A fresh start has no checkpoint to compare.
        assert_eq!(note(&source(None)), None);
        let started = source(Some(checkpoint.clone()));
        // The iteration has not committed the checkpoint.
        unrecorded(&started);
        // The same engine: nothing.
        write_receipt(Some(&engine));
        assert_eq!(note(&started), None);
        // Another engine: one line naming both.
        let mut other = engine.clone();
        other["git_commit"] = json!("f".repeat(40));
        other["rules_version"] = json!(0);
        write_receipt(Some(&other));
        let line = note(&started).expect("a line");
        assert!(line.contains("different engine"), "{line}");
        assert!(line.contains(&"f".repeat(40)), "{line}");
        assert!(line.contains("rules version 0"), "{line}");
        assert!(line.contains(env!("MTG_KERNEL_BUILD_GIT_HEAD")), "{line}");
        assert!(!line.contains('\n'), "{line}");
        // A receipt written before engines were recorded.
        write_receipt(None);
        unrecorded(&started);
        // A receipt or update that does not commit this checkpoint is not
        // its record.
        write_receipt(Some(&engine));
        let mut changed = checkpoint.clone();
        changed.sha256 = "1".repeat(64);
        unrecorded(&source(Some(changed)));
        let mut respaced = update_bytes.clone();
        respaced.push(b'\n');
        fs::write(update_directory.join("update.json"), &respaced).unwrap();
        unrecorded(&started);
        fs::write(update_directory.join("update.json"), &update_bytes).unwrap();
        assert_eq!(note(&started), None);
        // A checkpoint outside a run's layout.
        let loose = root.join("loose-checkpoint.json");
        fs::write(&loose, checkpoint_bytes).unwrap();
        unrecorded(&source(Some(PinnedFileV1 {
            path: loose,
            sha256: digest(checkpoint_bytes),
        })));
    }

    /// The portable math covers the CPU update without the recovery loss,
    /// line (b) or E; a config that asks for more is refused before any work.
    #[test]
    fn portable_math_run_refuses_paths_it_does_not_cover() {
        let (_base_root, mut base) = real_two_iteration_config_v1(
            "portable-math-refusals",
            ExpandedLossSelectionV1::GaeAdvantageValueV1 {
                gamma: 1.0,
                lambda: 0.9,
                entropy_coefficient: 0.0,
                pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1::default(),
            },
            ExpandedUpdateBackendV1::Cpu,
        );
        base.training_math = TrainingMathV1::PortableV1;
        base.validate_v1().unwrap();
        let refused = |config: NativeExpandedTrainingRunV1| {
            let error = config.validate_v1().unwrap_err();
            assert!(error.contains("portable training math"), "{error}");
        };
        let mut cuda = base.clone();
        cuda.update_backend = ExpandedUpdateBackendV1::Cuda { device_ordinal: 0 };
        refused(cuda);
        let mut recovery = base.clone();
        recovery.loss_selection = ExpandedLossSelectionV1::GaeUniformKlRecoveryV1 {
            gamma: 1.0,
            lambda: 0.9,
            initial_adam_step: 32400,
            recovery: true,
            diagnostics: false,
        };
        refused(recovery);
        let (_e_root, mut e_supported) = e_supported_run_config_v1("portable-math-refusals-e");
        e_supported.training_math = TrainingMathV1::PortableV1;
        refused(e_supported);
    }

    /// Every regular file under `directory`, by its path relative to it.
    fn files_under_v1(directory: &Path) -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
        let mut files = std::collections::BTreeMap::new();
        let mut pending = vec![directory.to_path_buf()];
        while let Some(next) = pending.pop() {
            for entry in fs::read_dir(&next).unwrap() {
                let entry = entry.unwrap();
                if entry.file_type().unwrap().is_dir() {
                    pending.push(entry.path());
                } else {
                    let relative = entry.path().strip_prefix(directory).unwrap().to_path_buf();
                    files.insert(relative, fs::read(entry.path()).unwrap());
                }
            }
        }
        files
    }

    /// Stage 1's crash-state check (collab actor-learner design v1, section
    /// 2.6): a crash just before or just after any publication of a
    /// two-iteration run with parallel collection and preparation leaves only
    /// files the uninterrupted run publishes, with the same bytes apart from
    /// timing telemetry, plus staging debris; and resuming the crashed run
    /// reaches the uninterrupted run's final train state. Every case runs in
    /// the same output directory, so documents that name it compare equal.
    #[test]
    #[ignore = "slow: one crashed run and its resume per crash point; run before shipping a stage 1 change"]
    fn a_crash_at_any_publication_resumes_to_the_uninterrupted_result() {
        use crate::durable_publication_v1::crash_points_for_test_v1::{
            with_crash_point_v1, CrashPointV1,
        };
        let (_root, config) = parallel_two_iteration_config_v1("crash-points");
        config.validate_v1().unwrap();
        let directory = config.output_directory.clone();
        let reference_directory = directory.with_file_name("uninterrupted");
        let _ = fs::remove_dir_all(&directory);
        let _ = fs::remove_dir_all(&reference_directory);
        let (reference, publications, crashed) = with_crash_point_v1(&directory, None, || {
            run_native_expanded_training_v1(&config, None)
        });
        let reference = reference.unwrap();
        assert!(!crashed);
        assert_eq!(reference["complete"], true);
        assert_eq!(reference["actual_identity"]["adam_step"], 2);
        fs::rename(&directory, &reference_directory).unwrap();
        let reference_files = files_under_v1(&reference_directory);
        // Each iteration publishes its two commands, two trajectories, the
        // collection, the update input, the checkpoint, the update and its
        // receipt; the run adds its plan and completion.
        assert!(publications >= 20, "{publications} publications");
        // Documents that carry timing telemetry, or the digest of one.
        let timed = [
            "collection.json",
            "update.json",
            "update-input.json",
            "complete.json",
            "completion.json",
        ];
        for index in 0..publications {
            for point in [CrashPointV1::BeforeFinal, CrashPointV1::AfterFinal] {
                let case = format!("publication {index} {point:?}");
                let (crashed_run, _, crashed) =
                    with_crash_point_v1(&directory, Some((index, point)), || {
                        run_native_expanded_training_v1(&config, None)
                    });
                assert!(crashed, "{case}: never reached");
                let error = crashed_run.unwrap_err();
                assert!(error.contains("injected crash"), "{case}: {error}");
                for (path, bytes) in files_under_v1(&directory) {
                    let name = path.file_name().unwrap().to_str().unwrap();
                    if name.starts_with('.') && name.contains(".stage") {
                        continue;
                    }
                    let expected = reference_files
                        .get(&path)
                        .unwrap_or_else(|| panic!("{case}: unexpected file {}", path.display()));
                    if name != "run.lock" && !timed.contains(&name) {
                        assert!(
                            bytes == *expected,
                            "{case}: {} differs from the uninterrupted run",
                            path.display()
                        );
                    }
                }
                let resumed = run_native_expanded_training_v1(&config, None)
                    .unwrap_or_else(|error| panic!("{case}: resume failed: {error}"));
                assert_eq!(resumed["complete"], true, "{case}");
                for field in ["state_sha256", "adam_step"] {
                    assert_eq!(
                        resumed["actual_identity"][field], reference["actual_identity"][field],
                        "{case}: {field}"
                    );
                }
                fs::remove_dir_all(&directory).unwrap();
            }
        }
        fs::remove_dir_all(&reference_directory).unwrap();
    }

    #[test]
    fn carried_state_warm_continuation_matches_cold_process_resume_and_discards_uncommitted_state()
    {
        use crate::expanded_deck_training_v1::loaded_source_profile_v1::{
            counts_v1, reset_for_test_v1, LoadRoleV1,
        };

        const CHILD_ENV: &str = "MTG_TEST_CARRIED_SUBPROCESS_V1";
        if let Ok(spec_path) = std::env::var(CHILD_ENV) {
            let spec: Value = serde_json::from_slice(&fs::read(&spec_path).unwrap()).unwrap();
            let config_path = PathBuf::from(spec["config"].as_str().unwrap());
            let config: NativeExpandedTrainingRunV1 =
                serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
            let mode = spec["mode"].as_str().unwrap();
            reset_for_test_v1();
            match mode {
                "warm_full" => {
                    let result = run_native_expanded_training_v1(&config, None).unwrap();
                    assert_eq!(result["complete"], true);
                    assert_eq!(result["completed_iterations"], 2);
                    let collect = counts_v1(LoadRoleV1::CollectLearner);
                    let learner = counts_v1(LoadRoleV1::UpdateLearner);
                    assert_eq!(collect.carried_policy_views, 2);
                    assert_eq!(learner.carried_state_handoffs, 2);
                    assert_eq!(learner.served_state_bytes, 0);
                }
                "pause_iter0" => {
                    let result = run_native_expanded_training_v1(&config, Some(1)).unwrap();
                    assert_eq!(result["complete"], false);
                    assert_eq!(result["completed_iterations"], 1);
                    assert_eq!(
                        counts_v1(LoadRoleV1::CollectLearner).carried_policy_views,
                        1
                    );
                    assert_eq!(
                        counts_v1(LoadRoleV1::UpdateLearner).carried_state_handoffs,
                        1
                    );
                }
                "crash_after_checkpoint" => {
                    crate::expanded_deck_training_v1::arm_crash_point_for_test_v1();
                    let error = run_native_expanded_training_v1(&config, None).unwrap_err();
                    assert!(
                        error.contains("checkpoint is published, update.json is not"),
                        "{error}"
                    );
                    assert!(config
                        .output_directory
                        .join("iterations/000000/attempt-000000/update/checkpoint.json")
                        .is_file());
                    assert!(!config
                        .output_directory
                        .join("iterations/000000/attempt-000000/update/update.json")
                        .exists());
                    assert!(!config
                        .output_directory
                        .join("iterations/000000/complete.json")
                        .exists());
                }
                "crash_before_complete_json" => {
                    arm_fail_before_complete_for_test_v1(0);
                    let error = run_native_expanded_training_v1(&config, None).unwrap_err();
                    assert_eq!(error, "failpoint: before complete.json");
                    assert!(config
                        .output_directory
                        .join("iterations/000000/attempt-000000/update/update.json")
                        .is_file());
                    assert!(!config
                        .output_directory
                        .join("iterations/000000/complete.json")
                        .exists());
                }
                "cold_resume" => {
                    let result = run_native_expanded_training_v1(&config, None).unwrap();
                    assert_eq!(result["complete"], true);
                    assert_eq!(result["completed_iterations"], 2);
                }
                other => panic!("unknown child mode {other}"),
            }
            return;
        }

        fn strip_accounted_fields_v1(value: &mut Value) {
            match value {
                Value::Object(map) => {
                    let has_path =
                        map.contains_key("path") && map.len() == 2 && map.contains_key("sha256");
                    let keys: Vec<String> = map.keys().cloned().collect();
                    for key in keys {
                        if (key.ends_with("_seconds") || key.ends_with("_ns"))
                            && map[&key].is_number()
                        {
                            map.insert(key, json!(0.0));
                        } else if key == "sha256" && has_path {
                            let path_str = map["path"].as_str().unwrap_or("");
                            if path_str.ends_with("collection.json")
                                || path_str.ends_with("update.json")
                                || path_str.ends_with("complete.json")
                            {
                                map.insert(key, json!("<accounted-timed-pin>"));
                            }
                        } else if let Some(child) = map.get_mut(&key) {
                            strip_accounted_fields_v1(child);
                        }
                    }
                }
                Value::Array(items) => {
                    for item in items {
                        strip_accounted_fields_v1(item);
                    }
                }
                _ => {}
            }
        }

        fn assert_trees_match_up_to_timing_v1(reference: &Path, candidate: &Path, label: &str) {
            let ref_files = files_under_v1(reference);
            let cand_files = files_under_v1(candidate);
            let ref_keys: Vec<_> = ref_files.keys().collect();
            let cand_keys: Vec<_> = cand_files.keys().collect();
            assert_eq!(ref_keys, cand_keys, "{label}: file set differs");
            let timed = [
                "collection.json",
                "update.json",
                "update-input.json",
                "complete.json",
                "completion.json",
            ];
            for (rel, ref_bytes) in &ref_files {
                let name = rel.file_name().unwrap().to_str().unwrap();
                if name == "run.lock" {
                    continue;
                }
                let cand_bytes = &cand_files[rel];
                if !timed.contains(&name) {
                    assert_eq!(
                        cand_bytes,
                        ref_bytes,
                        "{label}: {} differs byte-for-byte",
                        rel.display()
                    );
                } else {
                    let mut ref_json: Value = serde_json::from_slice(ref_bytes).unwrap();
                    let mut cand_json: Value = serde_json::from_slice(cand_bytes).unwrap();
                    strip_accounted_fields_v1(&mut ref_json);
                    strip_accounted_fields_v1(&mut cand_json);
                    assert_eq!(
                        cand_json,
                        ref_json,
                        "{label}: {} differs beyond timing fields",
                        rel.display()
                    );
                }
            }
        }

        let (root, config) = real_two_iteration_config_v1(
            "carried-subprocess",
            ExpandedLossSelectionV1::GaeAdvantageValueV1 {
                gamma: 1.0,
                lambda: 0.9,
                entropy_coefficient: 0.0,
                pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1::default(),
            },
            ExpandedUpdateBackendV1::Cpu,
        );
        config.validate_v1().unwrap();
        let config_path = root.join("config.json");
        fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        let run_dir = config.output_directory.clone();
        let _ = fs::remove_dir_all(&run_dir);

        let exe = std::env::current_exe().unwrap();
        let mut step_counter = 0usize;
        let mut run_child = |mode: &str| {
            let spec_path = root.join(format!("child-spec-{step_counter}.json"));
            step_counter += 1;
            fs::write(
                &spec_path,
                serde_json::to_vec(&json!({"mode": mode, "config": config_path})).unwrap(),
            )
            .unwrap();
            let output = std::process::Command::new(&exe)
                .env(CHILD_ENV, &spec_path)
                .args([
                    "--exact",
                    "native_expanded_training_run_v1::tests::carried_state_warm_continuation_matches_cold_process_resume_and_discards_uncommitted_state",
                    "--nocapture",
                ])
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "child mode {mode} failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        };

        // 1. Reference: uninterrupted warm run in a fresh process.
        run_child("warm_full");
        let reference_dir = root.join("reference-warm");
        fs::rename(&run_dir, &reference_dir).unwrap();
        let ref_completion: Value =
            read_json(&reference_dir.join("completion.json"), SMALL_CAP).unwrap();

        // 2. Clean boundary pause (`max_new_iterations = Some(1)`) + fresh-process cold resume.
        run_child("pause_iter0");
        run_child("cold_resume");
        let paused_dir = root.join("paused-cold-resume");
        fs::rename(&run_dir, &paused_dir).unwrap();
        assert_trees_match_up_to_timing_v1(&reference_dir, &paused_dir, "pause_iter0+cold_resume");

        // 3. Crash before `complete.json` (after `update.json` and readback) + fresh-process cold resume.
        run_child("crash_before_complete_json");
        run_child("cold_resume");
        let before_complete_dir = root.join("before-complete-cold-resume");
        fs::rename(&run_dir, &before_complete_dir).unwrap();
        assert_trees_match_up_to_timing_v1(
            &reference_dir,
            &before_complete_dir,
            "crash_before_complete+cold_resume",
        );

        // 4. Crash after `checkpoint.json` before `update.json` + fresh-process cold resume.
        run_child("crash_after_checkpoint");
        run_child("cold_resume");
        let after_ckpt_dir = root.join("after-ckpt-cold-resume");
        fs::rename(&run_dir, &after_ckpt_dir).unwrap();
        let ckpt_completion: Value =
            read_json(&after_ckpt_dir.join("completion.json"), SMALL_CAP).unwrap();
        assert_eq!(
            ckpt_completion["actual_identity"]["state_sha256"],
            ref_completion["actual_identity"]["state_sha256"]
        );
        assert_eq!(
            ckpt_completion["actual_identity"]["adam_step"],
            ref_completion["actual_identity"]["adam_step"]
        );
        // Iteration 0's restarted checkpoint (attempt-000001) equals the uninterrupted checkpoint byte-for-byte.
        assert_eq!(
            fs::read(
                after_ckpt_dir.join("iterations/000000/attempt-000001/update/checkpoint.json")
            )
            .unwrap(),
            fs::read(reference_dir.join("iterations/000000/attempt-000000/update/checkpoint.json"))
                .unwrap()
        );

        // 5. Same-process failure before `complete.json` drops uncommitted `PendingCarriedLearnerV1`;
        //    resuming in the same process recovers from persisted `update.json` (`carried = None`)
        //    and reaches the identical tree.
        reset_for_test_v1();
        arm_fail_before_complete_for_test_v1(0);
        assert_eq!(
            run_native_expanded_training_v1(&config, None).unwrap_err(),
            "failpoint: before complete.json"
        );
        reset_for_test_v1();
        let in_proc_resumed = run_native_expanded_training_v1(&config, None).unwrap();
        assert_eq!(in_proc_resumed["complete"], true);
        assert_eq!(
            counts_v1(LoadRoleV1::UpdateLearner).carried_state_handoffs,
            0,
            "recovering an already-published update.json clears carried state so iteration 1 loads cleanly from disk"
        );
        assert_trees_match_up_to_timing_v1(&reference_dir, &run_dir, "in_proc_fail+resume");
    }

    #[test]
    fn strict_rereads_refuse_corrupted_on_disk_artifacts_despite_carried_state() {
        let (_root, config) = real_two_iteration_config_v1(
            "strict-reread-carried",
            ExpandedLossSelectionV1::GaeAdvantageValueV1 {
                gamma: 1.0,
                lambda: 0.9,
                entropy_coefficient: 0.0,
                pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1::default(),
            },
            ExpandedUpdateBackendV1::Cpu,
        );
        assert_eq!(config.verified_reads, VerifiedReadsV1::Reread);
        let descriptor: serde_json::Value =
            serde_json::from_slice(&fs::read(&config.initial_source.play_import.path).unwrap())
                .unwrap();
        let parameters_path = PathBuf::from(descriptor["parameters"]["path"].as_str().unwrap());
        let play_import_path = config.initial_source.play_import.path.clone();

        for (label, expected_substring) in [
            ("checkpoint", "input file SHA differs"),
            ("parameters", "fresh input bytes differ"),
            ("play_import", "input file SHA differs"),
        ] {
            let mut case_config = config.clone();
            case_config.output_directory = config
                .output_directory
                .with_file_name(format!("run-{label}"));
            let run_dir = case_config.output_directory.clone();
            let params_for_hook = parameters_path.clone();
            let import_for_hook = play_import_path.clone();
            let saved_bytes = std::rc::Rc::new(std::cell::RefCell::new(None::<(PathBuf, Vec<u8>)>));
            let saved_for_hook = saved_bytes.clone();
            let target_kind = label.to_owned();

            AFTER_ITERATION_COMMIT_FOR_TEST_V1.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |iteration, has_carried| {
                    if iteration == 0 {
                        assert!(
                            has_carried,
                            "iteration 0 must commit CarriedLearnerV1 in memory"
                        );
                        let target = match target_kind.as_str() {
                            "checkpoint" => run_dir
                                .join("iterations/000000/attempt-000000/update/checkpoint.json"),
                            "parameters" => params_for_hook.clone(),
                            "play_import" => import_for_hook.clone(),
                            _ => unreachable!(),
                        };
                        let original = fs::read(&target).unwrap();
                        let mut corrupted = original.clone();
                        let mid = corrupted.len() / 2;
                        corrupted[mid] ^= 0x01;
                        fs::write(&target, &corrupted).unwrap();
                        *saved_for_hook.borrow_mut() = Some((target, original));
                    }
                }));
            });

            let result = run_native_expanded_training_v1(&case_config, None);
            AFTER_ITERATION_COMMIT_FOR_TEST_V1.with(|slot| {
                *slot.borrow_mut() = None;
            });
            let (corrupted_path, original_bytes) = saved_bytes
                .borrow_mut()
                .take()
                .expect("iteration 0 commit hook must have fired");
            fs::write(&corrupted_path, &original_bytes).unwrap();

            let error = result.unwrap_err();
            assert!(
                error.contains(expected_substring),
                "{label}: expected '{expected_substring}', got '{error}'"
            );
            assert!(
                !case_config
                    .output_directory
                    .join("iterations/000001/complete.json")
                    .exists(),
                "{label}: iteration 1 must fail closed before complete.json"
            );
        }
    }

    #[test]
    #[ignore = "requires a real GPU; explicit GPU execution only"]
    #[cfg(feature = "experimental-burn-net8-packed-cuda-v1")]
    fn loss_selection_reaches_a_real_two_iteration_cuda_run_receipt() {
        let (_root, config) = real_two_iteration_config_v1(
            "cuda",
            ExpandedLossSelectionV1::GaeAdvantageValueV1 {
                gamma: 1.0,
                lambda: 0.9,
                entropy_coefficient: 0.0,
                pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1::default(),
            },
            ExpandedUpdateBackendV1::Cuda { device_ordinal: 0 },
        );
        config.validate_v1().unwrap();
        let result = run_native_expanded_training_v1(&config, None).unwrap();
        assert_eq!(result["loss_identity"], "gae_advantage_value/v1");
        assert_eq!(
            last_update_loss_identity_v1(&result),
            "gae_advantage_value/v1"
        );
    }
    #[test]
    fn projection_run_validates_table_format_paths_and_null_before_collection() {
        let (root, source, semantics, _) =
            crate::expanded_deck_training_v1::card_semantics_e1::fixture_files_v1("run-validation");
        let mut config = schedule();
        config.initial_source = source;
        config.loss_selection = ExpandedLossSelectionV1::GaeAdvantageValueV1 {
            gamma: 1.0,
            lambda: 0.9,
            entropy_coefficient: 0.0,
            pregame_advantage: Default::default(),
        };
        config.card_semantics = Some(semantics.clone());
        config.output_directory = root.join("run");
        config.validate_v1().unwrap();
        let mut value = serde_json::to_value(&config).unwrap();
        value["card_semantics"] = Value::Null;
        assert!(serde_json::from_value::<NativeExpandedTrainingRunV1>(value)
            .unwrap_err()
            .to_string()
            .contains("must not be null"));
        // The container carries the section, so an explicit v2 is admitted.
        config.record_format = crate::expanded_deck_training_v1::CheckpointRecordFormatV1::V2;
        config.validate_v1().unwrap();
        config.record_format = crate::expanded_deck_training_v1::CheckpointRecordFormatV1::V1;
        config.card_semantics.as_mut().unwrap().table_path = "relative.json".into();
        assert!(run_native_expanded_training_v1(&config, Some(1))
            .unwrap_err()
            .contains("absolute"));
        config.card_semantics = Some(semantics);
        config.card_semantics.as_mut().unwrap().table_sha256 = "0".repeat(64);
        assert!(run_native_expanded_training_v1(&config, Some(1))
            .unwrap_err()
            .contains("sha256"));
        assert!(!config.output_directory.exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn projection_run_dispatch_refuses_s_wide_and_flat_v8() {
        let (root, source, semantics, _) =
            crate::expanded_deck_training_v1::card_semantics_e1::fixture_files_v1("run-gates");
        for case in ["s-learner", "w-learner", "flat-v8"] {
            let mut config = schedule();
            config.initial_source = source.clone();
            config.card_semantics = Some(semantics.clone());
            config.output_directory = root.join(case);
            config.loss_selection = ExpandedLossSelectionV1::GaeAdvantageValueV1 {
                gamma: 1.0,
                lambda: 0.9,
                entropy_coefficient: 0.0,
                pregame_advantage: Default::default(),
            };
            if case == "s-learner" {
                config.initial_source.s_learner = Some(Box::new(
                    crate::expanded_deck_training_v1::s_learner_v1::SLearnerSourceV1 {
                        schema: crate::expanded_deck_training_v1::s_learner_v1::S_LEARNER_SOURCE_SCHEMA_V1.into(),
                        initial: source.play_import.clone(),
                    }));
            } else if case == "w-learner" {
                config.initial_source.w_learner = Some(Box::new(
                    crate::expanded_deck_training_v1::w_learner_v1::WLearnerSourceV1 {
                        schema: crate::expanded_deck_training_v1::w_learner_v1::W_LEARNER_SOURCE_SCHEMA_V1.into(),
                        initial: source.play_import.clone(),
                    }));
            } else {
                config
                    .initial_source
                    .feature_transfer
                    .expected_feature_contract_digest =
                    crate::native_flat_tensorizer_v8::FEATURE_CONTRACT_DIGEST_V8.into();
                config
                    .initial_source
                    .feature_transfer
                    .expected_feature_encoding_digest =
                    crate::native_flat_tensorizer_v8::FEATURE_ENCODING_DIGEST_V8.into();
            }
            assert_eq!(
                run_native_expanded_training_v1(&config, Some(1)).unwrap_err(),
                "card semantics requires ordinary net8 CPU GAE",
                "{case}"
            );
            assert!(!config.output_directory.exists());
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn projection_run_refuses_missing_initial_section_before_collection() {
        use crate::expanded_deck_training_v1::card_semantics_e1::{fixture_files_v1, tool_json_v1};
        let (root, source, semantics, _) = fixture_files_v1("run-initial");
        // A tiny file fixture checkpoint is produced by the same helper used
        // by the tool and loader tests; no collection is needed to admit it.
        let pin = crate::expanded_deck_training_v1::card_semantics_e1::fixture_plain_checkpoint_v1(
            &root, &source,
        );
        let mut config = schedule();
        config.initial_source = ExpandedModelSourceV1 {
            checkpoint: Some(pin),
            ..source.clone()
        };
        config.loss_selection = ExpandedLossSelectionV1::GaeAdvantageValueV1 {
            gamma: 1.0,
            lambda: 0.9,
            entropy_coefficient: 0.0,
            pregame_advantage: Default::default(),
        };
        config.card_semantics = Some(semantics.clone());
        config.output_directory = root.join("run");
        assert!(run_native_expanded_training_v1(&config, Some(1))
            .unwrap_err()
            .contains("section missing"));
        assert!(!config.output_directory.join("iterations/000000").exists());
        let fork = tool_json_v1(&json!({"mode":"fork-import", "source":config.initial_source,
            "initial_source":source,"card_semantics":semantics,"tokens":[1],"output_directory":root.join("fork")}).to_string()).unwrap();
        config.initial_source.checkpoint =
            Some(serde_json::from_value(fork["card_semantics"].clone()).unwrap());
        config.card_semantics = None;
        config.output_directory = root.join("off-run");
        assert!(run_native_expanded_training_v1(&config, Some(1))
            .unwrap_err()
            .contains("requires"));
        assert!(!config.output_directory.join("iterations/000000").exists());
        fs::remove_dir_all(root).unwrap();
    }
}
