//! Execution-only preparation of one fixed update. Independent physical groups
//! replay against immutable models; loss, backward and Adam stay in the caller's
//! original order. No model/RNG state is mutated by these workers.

use super::*;
use crate::s_transformer_v1::update_profile_v1 as s_update_profile;
use crate::sideboard_play_policy_v1::ReplayForwardRowsV1;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread;
use std::time::Instant;

const MAX_WORKERS: usize = 32;
const MAX_OPPONENTS: usize = 32;
const MAX_GROUPS: usize = 65_536;
/// Bound on the decoded tensor payload one prepared update may hold. The
/// historical constant (256 MiB) is the default; since campaign 002 it is
/// config-driven through `max_prepared_tensor_mebibytes` on the run config
/// and the prepared update command, so an update can carry more games than
/// ten without silently changing any existing config (absent means 256).
/// Admitted range 64..=4096 MiB; the actual bound is recorded in the
/// preparation telemetry (`max_decoded_tensor_bytes`) and re-verified on
/// resume against the run configuration.
pub(crate) const DEFAULT_MAX_PREPARED_TENSOR_MEBIBYTES: usize = 256;
pub(crate) const MIN_PREPARED_TENSOR_MEBIBYTES: usize = 64;
pub(crate) const MAX_PREPARED_TENSOR_MEBIBYTES: usize = 4096;
const MEBIBYTE: usize = 1024 * 1024;

pub(crate) fn validate_max_prepared_tensor_mebibytes_v1(mebibytes: usize) -> Result<(), String> {
    ensure(
        (MIN_PREPARED_TENSOR_MEBIBYTES..=MAX_PREPARED_TENSOR_MEBIBYTES).contains(&mebibytes),
        "max_prepared_tensor_mebibytes must be in 64..=4096",
    )
}
/// Bound on the record bytes (decompressed, for sealed files) of one prepared
/// update's trajectory batch. The historical constant (`MAX_BATCH_BYTES`,
/// 512 MiB) is the default; it is config-driven through
/// `max_trajectory_batch_mebibytes` on the run config and the prepared update
/// command, so an update can carry more than about 190 games of about
/// 2.7 MiB each without changing any existing config (absent means 512 and is
/// never serialized). Admitted range 1..=16384 MiB (a whole 1,620-game block
/// of about 2.7 MiB a game is about 4.3 GiB): in bytes at most 2^34, so every
/// sum and comparison against it, all in u64, cannot overflow. It
/// bounds only the batch total; each file keeps its own 512 MiB bound
/// (`MAX_FILE_BYTES`), and parse-ahead keeps its fixed retention.
pub(crate) const DEFAULT_MAX_TRAJECTORY_BATCH_MEBIBYTES: usize = 512;
pub(crate) const MAX_TRAJECTORY_BATCH_MEBIBYTES: usize = 16384;
const _: () = assert!((DEFAULT_MAX_TRAJECTORY_BATCH_MEBIBYTES as u64) << 20 == MAX_BATCH_BYTES);

pub(crate) fn validate_max_trajectory_batch_mebibytes_v1(mebibytes: usize) -> Result<(), String> {
    ensure(
        (1..=MAX_TRAJECTORY_BATCH_MEBIBYTES).contains(&mebibytes),
        "max_trajectory_batch_mebibytes must be in 1..=16384",
    )
}

/// The batch bound in bytes of a validated `max_trajectory_batch_mebibytes`.
pub(crate) fn trajectory_batch_bytes_v1(mebibytes: usize) -> u64 {
    (mebibytes as u64) << 20
}

/// The physical-group bound of a prepared update whose trajectory batch bound
/// is `batch_bytes`: the historical 65,536 up to the default batch bound, and
/// above it in proportion (128 groups per MiB), so a raised
/// `max_trajectory_batch_mebibytes` admits the games it admits (a 480-game
/// update has about 64,000). At most 2,097,152 for 16,384 MiB. The groups' rows
/// stay bounded by `max_prepared_tensor_mebibytes`.
pub(crate) fn preparation_groups_bound_v1(batch_bytes: u64) -> usize {
    let scaled =
        (MAX_GROUPS as u64).saturating_mul(batch_bytes.max(MAX_BATCH_BYTES)) / MAX_BATCH_BYTES;
    usize::try_from(scaled).unwrap_or(usize::MAX)
}
const WORKER_STACK_BYTES: usize = 8 * 1024 * 1024;

pub(crate) fn validate_preparation_workers_v1(workers: usize) -> Result<(), String> {
    ensure(
        (1..=MAX_WORKERS).contains(&workers),
        "preparation workers must be in 1..=32",
    )
}

#[derive(Debug, Serialize)]
pub(super) struct WorkerTimingV1 {
    worker: usize,
    completed_groups: usize,
    busy_wall_seconds: f64,
}

#[derive(Debug, Serialize)]
pub(super) struct PreparationTelemetryV1 {
    schema: &'static str,
    requested_workers: usize,
    started_workers: usize,
    physical_group_jobs: usize,
    distinct_opponent_sources: usize,
    opponent_load_calls: usize,
    opponent_cache_hits: usize,
    current_model_reuses: usize,
    decoded_tensor_payload_bytes: usize,
    max_decoded_tensor_bytes: usize,
    worker_stack_reservation_bytes: usize,
    validation_and_planning_seconds: f64,
    opponent_loading_seconds: f64,
    behavior_binding_seconds: f64,
    parallel_replay_seconds: f64,
    preparation_elapsed_seconds: f64,
    worker_timings: Vec<WorkerTimingV1>,
    /// The learner rows decoded but not replayed: a deferring preparation's
    /// (`prepare_deferring_learner_rows_v1`), absent otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    deferred_learner_rows: Option<usize>,
    timing_scope: &'static str,
    memory_scope: &'static str,
}

pub(super) struct PreparedGroupsV1<'a> {
    pub(super) groups: Vec<LearnerTensorGroupV1<'a>>,
    pub(super) telemetry: PreparationTelemetryV1,
}

#[derive(Clone, Copy)]
struct GroupJobV1 {
    episode: usize,
    start: usize,
    end: usize,
    opponent: Option<usize>,
}

/// The decoded numeric payload of one row, as the preparation bound counts
/// it; the saved-batch fixture (`s_update_fixture_v1`) reports a batch's sum.
pub(super) fn decoded_payload_bytes(t: &TensorBitsV1) -> Result<usize, String> {
    let mut bytes = 0usize;
    for values in [
        &t.state,
        &t.object_features,
        &t.edge_features,
        &t.action_features,
        &t.action_ref_features,
    ] {
        bytes = bytes
            .checked_add(std::mem::size_of_val(values.as_slice()))
            .ok_or("decoded tensor payload overflow")?;
    }
    for values in [
        &t.object_card_ids,
        &t.object_groups,
        &t.object_node_ids,
        &t.edge_source_indices,
        &t.edge_target_indices,
        &t.action_ref_card_ids,
        &t.action_ref_action_indices,
        &t.action_ref_node_indices,
    ] {
        bytes = bytes
            .checked_add(std::mem::size_of_val(values.as_slice()))
            .ok_or("decoded tensor payload overflow")?;
    }
    Ok(bytes)
}

fn plan_v1(
    episodes: &[ExpandedTrajectoryV1],
    max_decoded_tensor_bytes: usize,
    max_groups: usize,
) -> Result<(Vec<GroupJobV1>, Vec<ExpandedModelSourceV1>, usize), String> {
    ensure(
        !episodes.is_empty() && episodes.len() <= 1024,
        "invalid preparation episode count",
    )?;
    let mut sources = Vec::new();
    let mut jobs = Vec::new();
    let mut payload = 0usize;
    // Sequential per-trajectory validation retains the original seat RNG and
    // grouping checks. Only the independent forwards below become parallel.
    for (episode_index, episode) in episodes.iter().enumerate() {
        validate_trajectory(episode)?;
        let opponent = if let Some(source) = &episode.episode.opponent {
            let index = match sources.iter().position(|existing| existing == source) {
                Some(index) => index,
                None => {
                    ensure(
                        sources.len() < MAX_OPPONENTS,
                        "preparation exceeds 32 distinct opponents",
                    )?;
                    sources.push(source.clone());
                    sources.len() - 1
                }
            };
            Some(index)
        } else {
            None
        };
        let mut start = 0;
        while start < episode.decisions.len() {
            let end = start + episode.decisions[start].substep_count as usize;
            for row in &episode.decisions[start..end] {
                payload = payload
                    .checked_add(decoded_payload_bytes(&row.tensor)?)
                    .ok_or("preparation tensor payload overflow")?;
                if payload > max_decoded_tensor_bytes {
                    return Err(format!(
                        "preparation exceeds {} MiB decoded tensor payload",
                        max_decoded_tensor_bytes / MEBIBYTE
                    ));
                }
            }
            if jobs.len() >= max_groups {
                return Err(format!("preparation exceeds {max_groups} physical groups"));
            }
            jobs.push(GroupJobV1 {
                episode: episode_index,
                start,
                end,
                opponent,
            });
            start = end;
        }
    }
    Ok((jobs, sources, payload))
}

/// Each result occupies its original ordinal. After a failure, lower in-flight
/// jobs still finish; monotonic dispatch ensures no lower job was skipped.
/// Higher jobs already in flight may finish, but never affect error selection.
fn ordered_jobs_v1<T: Send, F: Fn(usize) -> Result<T, String> + Sync>(
    workers: usize,
    job_count: usize,
    work: F,
) -> Result<(Vec<T>, Vec<WorkerTimingV1>), String> {
    ordered_jobs_bounded_v1(workers, job_count, MAX_GROUPS, work)
}

/// [`ordered_jobs_v1`] admitting up to `max_jobs` jobs.
fn ordered_jobs_bounded_v1<T: Send, F: Fn(usize) -> Result<T, String> + Sync>(
    workers: usize,
    job_count: usize,
    max_jobs: usize,
    work: F,
) -> Result<(Vec<T>, Vec<WorkerTimingV1>), String> {
    ordered_jobs_with_state_bounded_v1(
        workers,
        job_count,
        max_jobs,
        || (),
        |_, ordinal| work(ordinal),
    )
}

/// [`ordered_jobs_v1`] whose jobs also get their worker's own state: made by
/// `state` on that worker's thread, handed to each of its jobs in turn and
/// dropped there. A job's result must not depend on which worker ran it or on
/// what that worker ran before, so state may only hold storage and exact
/// caches. A worker takes no job after one of its own fails or panics (every
/// later ordinal is past the first error), so no job sees state such a job
/// left behind.
#[cfg(test)]
fn ordered_jobs_with_state_v1<S, T, M, F>(
    workers: usize,
    job_count: usize,
    state: M,
    work: F,
) -> Result<(Vec<T>, Vec<WorkerTimingV1>), String>
where
    T: Send,
    M: Fn() -> S + Sync,
    F: Fn(&mut S, usize) -> Result<T, String> + Sync,
{
    ordered_jobs_with_state_bounded_v1(workers, job_count, MAX_GROUPS, state, work)
}

/// [`ordered_jobs_bounded_v1`] whose jobs also get their worker's own state:
/// made by `state` on that worker's thread, handed to each of its jobs in turn
/// and dropped there.
fn ordered_jobs_with_state_bounded_v1<S, T, M, F>(
    workers: usize,
    job_count: usize,
    max_jobs: usize,
    state: M,
    work: F,
) -> Result<(Vec<T>, Vec<WorkerTimingV1>), String>
where
    T: Send,
    M: Fn() -> S + Sync,
    F: Fn(&mut S, usize) -> Result<T, String> + Sync,
{
    validate_preparation_workers_v1(workers)?;
    ensure(
        job_count > 0 && job_count <= max_jobs,
        "invalid preparation job count",
    )?;
    let next = AtomicUsize::new(0);
    let first_error = AtomicUsize::new(job_count);
    let profile = s_update_profile::current_v1();
    thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut spawn_error = None;
        for worker in 0..workers.min(job_count) {
            let next = &next;
            let first_error = &first_error;
            let state = &state;
            let work = &work;
            let profile = &profile;
            match thread::Builder::new()
                .name(format!("expanded-preparation-{worker}"))
                .stack_size(WORKER_STACK_BYTES)
                .spawn_scoped(scope, move || {
                    s_update_profile::adopt_v1(profile);
                    let mut state = state();
                    let mut values = Vec::new();
                    let mut busy = 0.0;
                    loop {
                        let ordinal = next.fetch_add(1, Ordering::Relaxed);
                        if ordinal >= job_count || ordinal >= first_error.load(Ordering::Acquire) {
                            break;
                        }
                        let started = Instant::now();
                        let result = catch_unwind(AssertUnwindSafe(|| work(&mut state, ordinal)))
                            .unwrap_or_else(|_| Err("preparation worker panicked".into()));
                        busy += started.elapsed().as_secs_f64();
                        if result.is_err() {
                            first_error.fetch_min(ordinal, Ordering::AcqRel);
                        }
                        values.push((ordinal, result));
                    }
                    let timing = WorkerTimingV1 {
                        worker,
                        completed_groups: values.len(),
                        busy_wall_seconds: busy,
                    };
                    (values, timing)
                }) {
                Ok(handle) => handles.push(handle),
                Err(error) => {
                    first_error.store(0, Ordering::Release);
                    spawn_error = Some(format!(
                        "could not start preparation worker {worker}: {error}"
                    ));
                    break;
                }
            }
        }
        let mut ordered: Vec<Option<Result<T, String>>> = (0..job_count).map(|_| None).collect();
        let mut timings = Vec::new();
        let mut join_error = None;
        for handle in handles {
            match handle.join() {
                Ok((values, timing)) => {
                    timings.push(timing);
                    for (ordinal, result) in values {
                        if ordered[ordinal].replace(result).is_some() {
                            join_error = Some("duplicate preparation result ordinal".to_owned());
                        }
                    }
                }
                Err(_) => {
                    first_error.store(0, Ordering::Release);
                    join_error = Some("preparation worker panicked outside a job".to_owned());
                }
            }
        }
        if let Some(error) = spawn_error.or(join_error) {
            return Err(error);
        }
        let mut results = Vec::with_capacity(job_count);
        for (ordinal, result) in ordered.into_iter().enumerate() {
            match result {
                Some(Ok(value)) => results.push(value),
                Some(Err(error)) => return Err(format!("preparation group {ordinal}: {error}")),
                None => return Err(format!("missing preparation result {ordinal}")),
            }
        }
        Ok((results, timings))
    })
}

/// The same bounded, ordered worker executor for independent pinned input reads.
/// Numeric replay and optimizer work still begin only after all inputs validate.
#[cfg(test)]
pub(super) fn read_trajectories_v1(
    pins: &[PinnedFileV1],
    workers: usize,
) -> Result<Vec<(u64, ExpandedTrajectoryV1)>, String> {
    read_trajectories_bounded_v1(pins, workers, MAX_BATCH_BYTES)
}

/// Reads and parses pinned trajectories in order within the batch bound `batch_bytes`.
pub(super) fn read_trajectories_bounded_v1(
    pins: &[PinnedFileV1],
    workers: usize,
    batch_bytes: u64,
) -> Result<Vec<(u64, ExpandedTrajectoryV1)>, String> {
    // A file parsed ahead by an idle collection worker yields that parse of
    // exactly these bytes instead of a second one.
    let parsed_ahead = AtomicUsize::new(0);
    // Sealed files (`record_envelope_v1`) open only within the batch bound,
    // decided in pin order before any is opened.
    let admitted =
        record_envelope_v1::admit_batch_v1(pins.iter().map(|pin| pin.path.as_path()), batch_bytes)?;
    let read = |ordinal: usize| {
        let bytes = super::read_pinned_shared_v1(&pins[ordinal])?;
        admitted[ordinal].check_v1(&bytes)?;
        let length = super::trajectory_container_v1::record_length_v1(&bytes, MAX_FILE_BYTES)?;
        let episode =
            match trajectory_parse_ahead_v1::take_trajectory_v1(&pins[ordinal].sha256, &bytes) {
                Some(episode) => {
                    parsed_ahead.fetch_add(1, Ordering::Relaxed);
                    episode
                }
                None => super::trajectory_container_v1::decode_any_v1(&bytes, MAX_FILE_BYTES)?,
            };
        // The batch bound counts record bytes, sealed (`record_envelope_v1`)
        // or not.
        Ok((length, episode))
    };
    let episodes = if workers == 1 {
        (0..pins.len())
            .map(read)
            .collect::<Result<Vec<_>, String>>()?
    } else {
        ordered_jobs_v1(workers, pins.len(), read)?.0
    };
    eprintln!(
        "update input: {} of {} trajectories parsed ahead",
        parsed_ahead.into_inner(),
        pins.len()
    );
    Ok(episodes)
}

/// Process-wide cache of loaded opponent models keyed by their pinned source.
/// A run's fixed opponents (the block's initial policy and the frozen partner)
/// were parsed from their 20 MB checkpoints twice per update; now each source
/// is loaded once per process and every update receives a private fork
/// (`fork_for_collection_v3`, the path the current model already takes).
/// Replay still checks every row against the rollout's recorded logits, so a
/// fork that scored differently would fail the update rather than pass.
/// Bounded by both entry count and explicit byte budget, least-recently-used;
/// entries are immutable once inserted. A policy that cannot be forked is used
/// directly and never cached, as before. Converted (`no_state_digest_v1`) and
/// ordinary entries share both bounds, so either kind can evict the other.
///
/// An entry keeps only the verified pin descriptors (`PinnedOpponentFileV1`)
/// of the files its full load read, never duplicate `Vec<u8>` file copies. A
/// prepared or serial update's hit stream-verifies every pinned file on disk
/// (`holds_pinned_v1`, or metadata-checks under opt-in resident reads), so any
/// change is a miss whose full load reports exactly its own error; a
/// collection's hit follows the boundary's pin check of the same files
/// (`verify_collection_opponent_sources_v1`). A source of any other kind, or
/// whose checkpoint names a further file (a phase-1 archive-distillation
/// parent), is not kept and loads in full every time.
pub(crate) const DEFAULT_OPPONENT_CACHE_ENTRIES_V1: usize = 32;
pub(crate) const MAX_OPPONENT_CACHE_ENTRIES_V1: usize = 256;
pub(crate) const DEFAULT_OPPONENT_CACHE_MIB_V1: usize = 768;
pub(crate) const MAX_OPPONENT_CACHE_MIB_V1: usize = 16_384;
const OPPONENT_ENTRY_OVERHEAD_BYTES_V1: usize = 256;
const OPPONENT_PIN_OVERHEAD_BYTES_V1: usize = 96;

struct CachedOpponentV1 {
    source: ExpandedModelSourceV1,
    policy: Arc<FrozenPlayPolicyV1>,
    identity: ExpandedInferenceIdentityV1,
    /// For a converted (`no_state_digest_v1`) policy, the per-forward check
    /// setting it loaded under; a hit must match the current one, as a full
    /// load would.
    no_state_digest_check: Option<bool>,
    /// Every file the full load read, as verified pin metadata (`0` retained
    /// raw file bytes).
    pins: Arc<Vec<super::PinnedOpponentFileV1>>,
}

struct ProcessOpponentCacheStateV1 {
    entry_limit: usize,
    budget_bytes: usize,
    entries: VecDeque<CachedOpponentV1>,
}

pub(super) struct ProcessOpponentCacheV1 {
    state: Mutex<ProcessOpponentCacheStateV1>,
}

static OPPONENT_CACHE: OnceLock<ProcessOpponentCacheV1> = OnceLock::new();

pub(super) fn parse_bounded_env_usize_v1(name: &str, default: usize, max: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(default)
        .min(max)
}

fn pin_descriptor_bytes_v1(pin: &PinnedFileV1) -> usize {
    pin.path.as_os_str().len().saturating_add(pin.sha256.len())
}

pub(super) fn source_descriptor_bytes_v1(source: &ExpandedModelSourceV1) -> usize {
    pin_descriptor_bytes_v1(&source.play_import)
        .saturating_add(
            source
                .checkpoint
                .as_ref()
                .map_or(0, pin_descriptor_bytes_v1),
        )
        .saturating_add(
            source
                .feature_transfer
                .expected_feature_contract_digest
                .len(),
        )
        .saturating_add(
            source
                .feature_transfer
                .expected_feature_encoding_digest
                .len(),
        )
}

fn entry_metadata_bytes_v1(entry: &CachedOpponentV1) -> usize {
    let pins_bytes: usize = entry
        .pins
        .iter()
        .map(|file| {
            pin_descriptor_bytes_v1(&file.pin).saturating_add(OPPONENT_PIN_OVERHEAD_BYTES_V1)
        })
        .sum();
    OPPONENT_ENTRY_OVERHEAD_BYTES_V1
        .saturating_add(source_descriptor_bytes_v1(&entry.source))
        .saturating_add(pins_bytes)
}

fn pin_payload_bytes_v1(pins: &[super::PinnedOpponentFileV1]) -> u64 {
    pins.iter().map(|file| file.len).sum()
}

/// Exact live byte charge of `entries` (plus optional `extra` candidate):
/// each entry's private policy bytes and pin/source metadata, plus each
/// distinct shared model's bytes counted once.
fn live_charge_bytes_v1(
    entries: &VecDeque<CachedOpponentV1>,
    extra: Option<&CachedOpponentV1>,
) -> usize {
    let mut total = 0usize;
    let mut models = std::collections::BTreeSet::new();
    for entry in entries.iter().chain(extra) {
        total = total
            .saturating_add(opponent_cache_diagnostics_v1::policy_bytes_v1(
                &entry.policy,
            ))
            .saturating_add(entry_metadata_bytes_v1(entry));
        for (model_id, model_bytes) in
            opponent_cache_diagnostics_v1::model_allocations_v1(&entry.policy)
        {
            if models.insert(model_id) {
                total = total.saturating_add(model_bytes);
            }
        }
    }
    total
}

impl ProcessOpponentCacheV1 {
    pub(super) fn new_v1(entry_limit: usize, budget_bytes: usize) -> Self {
        Self {
            state: Mutex::new(ProcessOpponentCacheStateV1 {
                entry_limit,
                budget_bytes,
                entries: VecDeque::new(),
            }),
        }
    }

    pub(super) fn global_v1() -> &'static Self {
        OPPONENT_CACHE.get_or_init(|| {
            let entry_limit = parse_bounded_env_usize_v1(
                "MTG_KERNEL_OPPONENT_CACHE_ENTRIES",
                DEFAULT_OPPONENT_CACHE_ENTRIES_V1,
                MAX_OPPONENT_CACHE_ENTRIES_V1,
            );
            let budget_mib = parse_bounded_env_usize_v1(
                "MTG_KERNEL_OPPONENT_CACHE_MIB",
                DEFAULT_OPPONENT_CACHE_MIB_V1,
                MAX_OPPONENT_CACHE_MIB_V1,
            );
            Self::new_v1(entry_limit, budget_mib.saturating_mul(MEBIBYTE))
        })
    }

    pub(super) fn configure_v1(&self, entries: Option<usize>, budget_mib: Option<usize>) {
        let stats = &opponent_cache_diagnostics_v1::counters_v1().process_opponent;
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(limit) = entries {
            state.entry_limit = limit.min(MAX_OPPONENT_CACHE_ENTRIES_V1);
        }
        if let Some(mib) = budget_mib {
            state.budget_bytes = mib.min(MAX_OPPONENT_CACHE_MIB_V1).saturating_mul(MEBIBYTE);
        }
        while state.entries.len() > state.entry_limit
            || live_charge_bytes_v1(&state.entries, None) > state.budget_bytes
        {
            let before_charge = live_charge_bytes_v1(&state.entries, None);
            let Some(_) = state.entries.pop_front() else {
                break;
            };
            let after_charge = live_charge_bytes_v1(&state.entries, None);
            stats.evictions.add(1);
            stats
                .evicted_charged_bytes
                .add_usize(before_charge.saturating_sub(after_charge));
        }
    }

    pub(super) fn held_v1(&self) -> HeldOpponentsV1 {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let mut held = HeldOpponentsV1 {
            entry_limit: state.entry_limit,
            budget_bytes: state.budget_bytes,
            entries: state.entries.len(),
            charged_bytes: 0,
            metadata_bytes: 0,
            pins: Vec::with_capacity(state.entries.len()),
            policy_bytes: 0,
            models: 0,
            model_bytes: 0,
        };
        let mut models = std::collections::BTreeSet::new();
        for entry in &state.entries {
            held.pins.push(Arc::clone(&entry.pins));
            held.metadata_bytes = held
                .metadata_bytes
                .saturating_add(entry_metadata_bytes_v1(entry));
            held.policy_bytes =
                held.policy_bytes
                    .saturating_add(opponent_cache_diagnostics_v1::policy_bytes_v1(
                        &entry.policy,
                    ));
            for (model, bytes) in opponent_cache_diagnostics_v1::model_allocations_v1(&entry.policy)
            {
                if models.insert(model) {
                    held.model_bytes = held.model_bytes.saturating_add(bytes);
                }
            }
        }
        held.models = models.len();
        held.charged_bytes = held
            .policy_bytes
            .saturating_add(held.model_bytes)
            .saturating_add(held.metadata_bytes);
        held
    }

    pub(super) fn holds_source_v1(&self, source: &ExpandedModelSourceV1) -> bool {
        self.state
            .lock()
            .ok()
            .is_some_and(|state| state.entries.iter().any(|entry| &entry.source == source))
    }

    /// Load one opponent: a hit forks the cached policy, a miss loads in full
    /// and offers the result to the cache. The flag reports a hit.
    ///
    /// The hit, the full load and the admission are separate frames that are
    /// never inlined, so a full load runs no deeper than this small frame
    /// over its caller. Serial replay, which may run on a main thread with
    /// the platform's default stack (1 MiB on Windows), calls the same pieces
    /// itself (`OpponentCacheV1::load`).
    pub(super) fn load_v1(
        &self,
        source: &ExpandedModelSourceV1,
        revalidate: bool,
        role: super::loaded_source_profile_v1::LoadRoleV1,
    ) -> Result<(LoadedOpponentV1, bool), String> {
        if let Some(hit) = self.lookup_v1(source, revalidate)? {
            return Ok((hit, true));
        }
        let (policy, identity) = full_load_opponent_v1(source, role)?;
        Ok((self.admit_v1(source, policy, identity)?, false))
    }

    /// The cache's fork of `source`, or `None` on a miss. `revalidate`: a hit
    /// must first verify every pinned file of the entry on disk.
    #[inline(never)]
    pub(super) fn lookup_v1(
        &self,
        source: &ExpandedModelSourceV1,
        revalidate: bool,
    ) -> Result<Option<LoadedOpponentV1>, String> {
        let stats = &opponent_cache_diagnostics_v1::counters_v1().process_opponent;
        let started = Instant::now();
        stats.lookups.add(1);
        let cached = {
            let mut state = self
                .state
                .lock()
                .map_err(|_| "opponent cache poisoned".to_string())?;
            let check = no_state_digest_v1::check_enabled_v1();
            match state.entries.iter().position(|entry| {
                &entry.source == source
                    && entry.no_state_digest_check.is_none_or(|kept| kept == check)
            }) {
                Some(index) => {
                    let entry = state.entries.remove(index).ok_or("opponent cache index")?;
                    let policy = Arc::clone(&entry.policy);
                    let identity = entry.identity.clone();
                    let pins = Arc::clone(&entry.pins);
                    state.entries.push_back(entry);
                    Some((policy, identity, pins))
                }
                None => {
                    if state.entries.iter().any(|entry| &entry.source == source) {
                        stats.misses_check_setting.add(1);
                    } else {
                        stats.misses_absent.add(1);
                    }
                    None
                }
            }
        };
        // A changed, missing or replaced file makes the hit a miss: the full
        // load below reports exactly its own error.
        let held = cached.is_some();
        let revalidation_started = Instant::now();
        let cached =
            cached.filter(|(_, _, pins)| !revalidate || pins.iter().all(super::holds_pinned_v1));
        if held && revalidate {
            stats.revalidation_nanos.add_elapsed(revalidation_started);
        }
        if held && cached.is_none() {
            stats.misses_revalidation.add(1);
        }
        if let Some((policy, identity, pins)) = cached {
            // A hit bypasses loading, so the entry's input contract is resolved
            // again: its receipt and its policy must still agree. The receipt's
            // model digest is the policy's model digest (the installed contract's,
            // else the import's), never the effective FlatV7 or FlatV8 identity,
            // which a transferred opponent's import does not carry.
            ensure(
                identity.model.feature_contract_digest == policy.model_feature_contract_digest_v1(),
                "cached opponent no-state-digest contract differs from its receipt",
            )?;
            let fork_started = Instant::now();
            let fork = policy.fork_for_collection_v3()?;
            stats.fork_nanos.add_elapsed(fork_started);
            stats.forks.add(1);
            stats
                .forked_policy_bytes
                .add_usize(opponent_cache_diagnostics_v1::policy_bytes_v1(&fork));
            if revalidate {
                stats.hits_revalidated.add(1);
                stats
                    .revalidated_payload_bytes
                    .add(pin_payload_bytes_v1(&pins));
            } else {
                stats.hits_trusted.add(1);
            }
            let hit = opponent_cache_diagnostics_v1::nanos_since_v1(started);
            stats.hit_nanos.add(hit);
            stats.hit_max_nanos.raise(hit);
            return Ok(Some(LoadedOpponentV1 {
                policy: fork,
                behavior: ExpandedSeatBehaviorV1 {
                    source: source.clone(),
                    identity,
                },
            }));
        }
        Ok(None)
    }

    /// Offer a full load of `source` to the cache and return the policy to
    /// play: a fork of the kept template, or the loaded policy itself when it
    /// cannot be forked.
    #[inline(never)]
    pub(super) fn admit_v1(
        &self,
        source: &ExpandedModelSourceV1,
        policy: FrozenPlayPolicyV1,
        identity: ExpandedInferenceIdentityV1,
    ) -> Result<LoadedOpponentV1, String> {
        let stats = &opponent_cache_diagnostics_v1::counters_v1().process_opponent;
        // The tag is the check model the loaded policy actually holds, never a
        // setting sampled apart from its load.
        let no_state_digest_check = policy
            .input_contract_v1()
            .map(|_| policy.no_state_digest_check_v1());
        let behavior = ExpandedSeatBehaviorV1 {
            source: source.clone(),
            identity: identity.clone(),
        };
        // The pins this load read, verified again; a source the cache cannot
        // re-verify exactly is not kept.
        let capture = opponent_cache_diagnostics_v1::WorkMarkV1::now_v1();
        let pins = match super::opponent_cache_pins_v1(source) {
            Ok(Some(pins)) => Some(Arc::new(pins)),
            _ => None,
        };
        capture.finish_v1(&stats.capture);
        if let Some(pins) = &pins {
            stats.captured_bytes.add(pin_payload_bytes_v1(pins));
        }
        let fork = policy.fork_for_collection_v3();
        if let Ok(fork) = &fork {
            stats.forks.add(1);
            stats
                .forked_policy_bytes
                .add_usize(opponent_cache_diagnostics_v1::policy_bytes_v1(fork));
        }
        match (fork, pins) {
            (Ok(fork), Some(pins)) => {
                let candidate = CachedOpponentV1 {
                    source: source.clone(),
                    policy: Arc::new(policy),
                    identity,
                    no_state_digest_check,
                    pins,
                };
                let mut state = self
                    .state
                    .lock()
                    .map_err(|_| "opponent cache poisoned".to_string())?;
                let standalone_charge = live_charge_bytes_v1(&VecDeque::new(), Some(&candidate));
                if state.entry_limit == 0 || standalone_charge > state.budget_bytes {
                    state.entries.retain(|entry| &entry.source != source);
                    stats.not_kept_budget.add(1);
                    return Ok(LoadedOpponentV1 {
                        policy: fork,
                        behavior,
                    });
                }
                // Concurrent collectors can miss the same source before either
                // load finishes. Keep one template per descriptor rather than
                // letting duplicate insertions evict the rest of the roster.
                if let Some(index) = state
                    .entries
                    .iter()
                    .position(|entry| &entry.source == source)
                {
                    state.entries.remove(index);
                    stats.replaced.add(1);
                }
                while state.entries.len() >= state.entry_limit
                    || live_charge_bytes_v1(&state.entries, Some(&candidate)) > state.budget_bytes
                {
                    let before_charge = live_charge_bytes_v1(&state.entries, None);
                    let Some(_) = state.entries.pop_front() else {
                        break;
                    };
                    let after_charge = live_charge_bytes_v1(&state.entries, None);
                    stats.evictions.add(1);
                    stats
                        .evicted_charged_bytes
                        .add_usize(before_charge.saturating_sub(after_charge));
                }
                state.entries.push_back(candidate);
                let charged = live_charge_bytes_v1(&state.entries, None);
                stats.kept.add(1);
                stats.peak_charged_bytes.raise(charged as u64);
                Ok(LoadedOpponentV1 {
                    policy: fork,
                    behavior,
                })
            }
            (Ok(fork), None) => {
                stats.not_kept_unverifiable.add(1);
                // Nothing kept for this descriptor may outlive a load that could
                // not re-verify it.
                self.state
                    .lock()
                    .map_err(|_| "opponent cache poisoned".to_string())?
                    .entries
                    .retain(|entry| &entry.source != source);
                Ok(LoadedOpponentV1 {
                    policy: fork,
                    behavior,
                })
            }
            (Err(_), _) => {
                stats.not_kept_unforkable.add(1);
                Ok(LoadedOpponentV1 { policy, behavior })
            }
        }
    }
}

/// A full load of `source` for the process opponent cache, counted as its
/// full-load work. Never inlined: the loaded policy stays out of the caller's
/// frame.
#[inline(never)]
pub(super) fn full_load_opponent_v1(
    source: &ExpandedModelSourceV1,
    role: super::loaded_source_profile_v1::LoadRoleV1,
) -> Result<(FrozenPlayPolicyV1, ExpandedInferenceIdentityV1), String> {
    let stats = &opponent_cache_diagnostics_v1::counters_v1().process_opponent;
    let load = opponent_cache_diagnostics_v1::WorkMarkV1::now_v1();
    let loaded = super::loaded_source_profile_v1::scoped_v1(role, || {
        load_expanded_inference_any_math_v1(source)
    })?;
    load.finish_v1(&stats.full_load);
    stats.full_loads.add(1);
    Ok(loaded)
}

/// What the process opponent cache holds now, for the diagnostics file
/// (`opponent_cache_diagnostics_v1`): its bounds, each entry's pinned
/// dependencies, the bytes of its policies' own copies, and its distinct
/// models and their bytes.
pub(super) struct HeldOpponentsV1 {
    pub(super) entry_limit: usize,
    pub(super) budget_bytes: usize,
    pub(super) entries: usize,
    pub(super) charged_bytes: usize,
    pub(super) metadata_bytes: usize,
    pub(super) pins: Vec<Arc<Vec<super::PinnedOpponentFileV1>>>,
    pub(super) policy_bytes: usize,
    pub(super) models: usize,
    pub(super) model_bytes: usize,
}

impl HeldOpponentsV1 {
    /// Retained raw file buffers per entry (`0` once entries keep only pins).
    pub(super) fn holders_v1(&self) -> Vec<&dyn opponent_cache_diagnostics_v1::HeldFilesV1> {
        Vec::new()
    }
}

pub(super) fn held_v1() -> HeldOpponentsV1 {
    match OPPONENT_CACHE.get() {
        Some(cache) => cache.held_v1(),
        None => {
            let entry_limit = parse_bounded_env_usize_v1(
                "MTG_KERNEL_OPPONENT_CACHE_ENTRIES",
                DEFAULT_OPPONENT_CACHE_ENTRIES_V1,
                MAX_OPPONENT_CACHE_ENTRIES_V1,
            );
            let budget_mib = parse_bounded_env_usize_v1(
                "MTG_KERNEL_OPPONENT_CACHE_MIB",
                DEFAULT_OPPONENT_CACHE_MIB_V1,
                MAX_OPPONENT_CACHE_MIB_V1,
            );
            HeldOpponentsV1 {
                entry_limit,
                budget_bytes: budget_mib.saturating_mul(MEBIBYTE),
                entries: 0,
                charged_bytes: 0,
                metadata_bytes: 0,
                pins: Vec::new(),
                policy_bytes: 0,
                models: 0,
                model_bytes: 0,
            }
        }
    }
}

/// Whether the cache holds `source`. Its checkpoint, if any, was probed clean
/// of a further file when it was kept.
pub(super) fn holds_source_v1(source: &ExpandedModelSourceV1) -> bool {
    OPPONENT_CACHE
        .get()
        .is_some_and(|cache| cache.holds_source_v1(source))
}

pub(super) fn configure_process_opponent_cache_v1(
    entries: Option<usize>,
    budget_mib: Option<usize>,
) {
    if entries.is_none() && budget_mib.is_none() {
        return;
    }
    ProcessOpponentCacheV1::global_v1().configure_v1(entries, budget_mib);
}

/// Load one opponent, forking it from the cache when its source is cached;
/// the flag reports a cache hit. `revalidate`: a hit must first verify every
/// pinned file of the entry on disk (a prepared or serial update's load);
/// otherwise the caller verified them (a collection, at its boundary).
pub(super) fn load_opponent_cached_v1(
    source: &ExpandedModelSourceV1,
    revalidate: bool,
) -> Result<(LoadedOpponentV1, bool), String> {
    load_opponent_cached_with_role_v1(
        source,
        revalidate,
        super::loaded_source_profile_v1::LoadRoleV1::Opponent,
    )
}

pub(super) fn load_opponent_cached_with_role_v1(
    source: &ExpandedModelSourceV1,
    revalidate: bool,
    role: super::loaded_source_profile_v1::LoadRoleV1,
) -> Result<(LoadedOpponentV1, bool), String> {
    ProcessOpponentCacheV1::global_v1().load_v1(source, revalidate, role)
}

/// The process cache's fork of `source`, or `None` on a miss
/// (`ProcessOpponentCacheV1::lookup_v1`).
pub(super) fn lookup_opponent_cached_v1(
    source: &ExpandedModelSourceV1,
    revalidate: bool,
) -> Result<Option<LoadedOpponentV1>, String> {
    ProcessOpponentCacheV1::global_v1().lookup_v1(source, revalidate)
}

/// Offer a full load to the process cache (`ProcessOpponentCacheV1::admit_v1`).
pub(super) fn admit_opponent_v1(
    source: &ExpandedModelSourceV1,
    policy: FrozenPlayPolicyV1,
    identity: ExpandedInferenceIdentityV1,
) -> Result<LoadedOpponentV1, String> {
    ProcessOpponentCacheV1::global_v1().admit_v1(source, policy, identity)
}

/// Which replayed rows may take a worker's exact row cache
/// (`FrozenPlayPolicyV1::score_replay_tensor_ref_v1`) in place of the
/// reference forward. The row-cached forward is the one collection ran, so a
/// row replayed through it needs another forward to check it as well.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReplayRowCacheV1 {
    /// No row: every row takes the reference forward.
    Off,
    /// The learner's rows, for a caller whose learner step derives every
    /// learner row's outputs again with its own forward and refuses any bit
    /// that differs from the stored row (the native CPU steps:
    /// `validate_forward_output_bits_v1`). The other seat's rows have no
    /// second check and keep the reference forward.
    LearnerRows,
    /// Every row: the learner's as in `LearnerRows`, and the other seat's
    /// too. The other seat's rows are still compared with the stored rollout
    /// bits, but only by the forward that produced them, so an error that
    /// the row cache makes in collection and again in replay would pass.
    /// Those rows never enter the learner step. Only for a run whose
    /// operator asked for it (`replay_other_seat_rows_cached_v1`).
    AllRows,
}

impl ReplayRowCacheV1 {
    /// The rows an update's prepared replay takes through the row cache.
    /// `cpu_learner`: the update runs a CPU learner step, which checks every
    /// learner row again bit for bit; without one no row is cached, whatever
    /// was asked. `other_seat`: the operator asked for the other seat's rows
    /// as well.
    pub(super) fn for_update_v1(cpu_learner: bool, other_seat: bool) -> Self {
        match (cpu_learner, other_seat) {
            (false, _) => Self::Off,
            (true, false) => Self::LearnerRows,
            (true, true) => Self::AllRows,
        }
    }

    /// Whether a group of the learner's rows (`learner_rows`) or of the
    /// other seat's takes the row cache.
    fn caches_v1(self, learner_rows: bool) -> bool {
        match self {
            Self::Off => false,
            Self::LearnerRows => learner_rows,
            Self::AllRows => true,
        }
    }
}

/// The setting that asks for `ReplayRowCacheV1::AllRows`.
const REPLAY_OTHER_SEAT_SETTING_V1: &str = "MTG_KERNEL_ROW_CACHE_REPLAY_OTHER_SEAT";

/// Whether this process was asked to replay the other seat's rows through
/// the row cache as well: `MTG_KERNEL_ROW_CACHE_REPLAY_OTHER_SEAT=1`. Off by
/// default, and read once.
pub(super) fn replay_other_seat_rows_cached_v1() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| {
        replay_other_seat_setting_v1(std::env::var(REPLAY_OTHER_SEAT_SETTING_V1).ok().as_deref())
    })
}

/// Only the exact value `1` asks. Anything else, or no value, keeps the
/// reference forward for the other seat's rows.
fn replay_other_seat_setting_v1(value: Option<&str>) -> bool {
    value == Some("1")
}

/// Maximum distinct opponent models cached simultaneously per replay worker
/// when `ReplayRowCacheV1::AllRows` or deferred-replay other-seat caching is
/// active. Keeps multi-opponent rosters from thrashing one slot while bounding
/// per-worker memory.
const OTHER_ROW_CACHE_SLOTS_V1: usize = 4;

/// A replay worker's row caches, one for the learner seat and a small bounded
/// LRU of opponent-model caches keyed by opponent source index (`job.opponent`).
/// A `ReplayForwardRowsV1` keeps one model's rows at a time; with one shared
/// opponent slot, alternating opponent sources in a multi-opponent roster would
/// empty it on every switch. Unused slots allocate nothing.
#[derive(Default)]
struct SeatRowCachesV1 {
    learner: ReplayForwardRowsV1,
    other: Vec<(Option<usize>, ReplayForwardRowsV1)>,
}

impl SeatRowCachesV1 {
    fn other_for_v1(&mut self, opponent: Option<usize>) -> &mut ReplayForwardRowsV1 {
        if let Some(pos) = self.other.iter().position(|(key, _)| *key == opponent) {
            if pos != 0 {
                let entry = self.other.remove(pos);
                self.other.insert(0, entry);
            }
            return &mut self.other[0].1;
        }
        if self.other.len() >= OTHER_ROW_CACHE_SLOTS_V1 {
            self.other.pop();
        }
        self.other
            .insert(0, (opponent, ReplayForwardRowsV1::default()));
        &mut self.other[0].1
    }
}

/// The prepared replay with every row through the reference forward.
pub(super) fn prepare_v1<'a>(
    episodes: &'a [ExpandedTrajectoryV1],
    policy: &FrozenPlayPolicyV1,
    learner: &ExpandedSeatBehaviorV1,
    workers: usize,
    max_prepared_tensor_mebibytes: usize,
    max_groups: usize,
    training_math: TrainingMathV1,
) -> Result<PreparedGroupsV1<'a>, String> {
    prepare_with_row_cache_v1(
        episodes,
        policy,
        learner,
        workers,
        max_prepared_tensor_mebibytes,
        max_groups,
        training_math,
        ReplayRowCacheV1::Off,
    )
}

/// [`prepare_v1`] with `row_cache`'s rows replayed through each worker's
/// exact row cache: the same groups, telemetry and errors.
#[allow(
    clippy::too_many_arguments,
    reason = "prepare_v1's inputs, the group bound and the row cache choice"
)]
pub(super) fn prepare_with_row_cache_v1<'a>(
    episodes: &'a [ExpandedTrajectoryV1],
    policy: &FrozenPlayPolicyV1,
    learner: &ExpandedSeatBehaviorV1,
    workers: usize,
    max_prepared_tensor_mebibytes: usize,
    max_groups: usize,
    training_math: TrainingMathV1,
    row_cache: ReplayRowCacheV1,
) -> Result<PreparedGroupsV1<'a>, String> {
    prepare_loading_v1(
        episodes,
        policy,
        learner,
        workers,
        max_prepared_tensor_mebibytes,
        max_groups,
        training_math,
        LearnerRowsV1::Replay(row_cache),
    )
}

/// [`prepare_v1`] whose learner rows are decoded but not replayed, for the
/// bounded verified update (`s_learner_v1::verified_replay_v1`): its
/// learner checks each learner row's forward against the stored row before
/// learning on it. Every other row is replayed and checked as before, and
/// `other_forwards` counts their forwards, also when preparation fails. Its
/// errors are not the reference's: a learner row's failure surfaces only in
/// the learner, so a caller reports the reference's error instead.
#[allow(
    clippy::too_many_arguments,
    reason = "prepare_v1's inputs, the group bound and the other-row counter"
)]
pub(super) fn prepare_deferring_learner_rows_v1<'a>(
    episodes: &'a [ExpandedTrajectoryV1],
    policy: &FrozenPlayPolicyV1,
    learner: &ExpandedSeatBehaviorV1,
    workers: usize,
    max_prepared_tensor_mebibytes: usize,
    max_groups: usize,
    training_math: TrainingMathV1,
    other_forwards: &AtomicU64,
) -> Result<PreparedGroupsV1<'a>, String> {
    prepare_loading_v1(
        episodes,
        policy,
        learner,
        workers,
        max_prepared_tensor_mebibytes,
        max_groups,
        training_math,
        LearnerRowsV1::Defer {
            other_forwards: Some(other_forwards),
            other_row_cache: false,
        },
    )
}

/// [`prepare_deferring_learner_rows_v1`] for CPU GAE updates (Net-8 and wide)
/// whose learner step recomputes every learner row's forward tape and checks
/// every output bit (`validate_forward_output_bits_v1`) before mutating state.
/// When `other_row_cache` is true, opponent rows replay through each worker's
/// bounded per-opponent exact row cache. On any failure, the caller falls back
/// to [`prepare_with_row_cache_v1`] so error text and earliest-group precedence
/// stay identical to the reference.
#[allow(
    clippy::too_many_arguments,
    reason = "prepare_v1's inputs, the group bound, and opponent row caching"
)]
pub(super) fn prepare_deferring_learner_rows_with_cache_v1<'a>(
    episodes: &'a [ExpandedTrajectoryV1],
    policy: &FrozenPlayPolicyV1,
    learner: &ExpandedSeatBehaviorV1,
    workers: usize,
    max_prepared_tensor_mebibytes: usize,
    max_groups: usize,
    training_math: TrainingMathV1,
    other_row_cache: bool,
) -> Result<PreparedGroupsV1<'a>, String> {
    prepare_loading_v1(
        episodes,
        policy,
        learner,
        workers,
        max_prepared_tensor_mebibytes,
        max_groups,
        training_math,
        LearnerRowsV1::Defer {
            other_forwards: None,
            other_row_cache,
        },
    )
}

/// How a preparation treats the learner's rows.
#[derive(Clone, Copy)]
enum LearnerRowsV1<'c> {
    /// Replayed and checked, through the forward `ReplayRowCacheV1` picks.
    Replay(ReplayRowCacheV1),
    /// Decoded only; `other_forwards` optionally counts the other rows'
    /// forwards, and `other_row_cache` enables exact per-opponent row caching
    /// for the other seat's rows.
    Defer {
        other_forwards: Option<&'c AtomicU64>,
        other_row_cache: bool,
    },
}

#[allow(
    clippy::too_many_arguments,
    reason = "prepare_v1's inputs, the group bound and the learner-row mode"
)]
fn prepare_loading_v1<'a>(
    episodes: &'a [ExpandedTrajectoryV1],
    policy: &FrozenPlayPolicyV1,
    learner: &ExpandedSeatBehaviorV1,
    workers: usize,
    max_prepared_tensor_mebibytes: usize,
    max_groups: usize,
    training_math: TrainingMathV1,
    learner_rows: LearnerRowsV1<'_>,
) -> Result<PreparedGroupsV1<'a>, String> {
    let mut hits = 0;
    let mut prepared = prepare_counting_v1(
        episodes,
        policy,
        learner,
        workers,
        max_prepared_tensor_mebibytes,
        max_groups,
        learner_rows,
        |source| {
            let (mut loaded, hit) = load_opponent_cached_v1(source, true)?;
            hits += usize::from(hit);
            bind_opponent_math_v1(source, &mut loaded.policy, training_math)?;
            Ok(loaded)
        },
    )?;
    prepared.telemetry.opponent_cache_hits = hits;
    Ok(prepared)
}

#[cfg(test)]
fn prepare_with_loader_v1<'a, F>(
    episodes: &'a [ExpandedTrajectoryV1],
    policy: &FrozenPlayPolicyV1,
    learner: &ExpandedSeatBehaviorV1,
    workers: usize,
    max_prepared_tensor_mebibytes: usize,
    row_cache: ReplayRowCacheV1,
    load: F,
) -> Result<PreparedGroupsV1<'a>, String>
where
    F: FnMut(&ExpandedModelSourceV1) -> Result<LoadedOpponentV1, String>,
{
    prepare_counting_v1(
        episodes,
        policy,
        learner,
        workers,
        max_prepared_tensor_mebibytes,
        MAX_GROUPS,
        LearnerRowsV1::Replay(row_cache),
        load,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "prepare_v1's inputs, the group bound, learner-row mode and opponent loader"
)]
fn prepare_counting_v1<'a, F>(
    episodes: &'a [ExpandedTrajectoryV1],
    policy: &FrozenPlayPolicyV1,
    learner: &ExpandedSeatBehaviorV1,
    workers: usize,
    max_prepared_tensor_mebibytes: usize,
    max_groups: usize,
    learner_replay: LearnerRowsV1<'_>,
    mut load: F,
) -> Result<PreparedGroupsV1<'a>, String>
where
    F: FnMut(&ExpandedModelSourceV1) -> Result<LoadedOpponentV1, String>,
{
    validate_preparation_workers_v1(workers)?;
    validate_max_prepared_tensor_mebibytes_v1(max_prepared_tensor_mebibytes)?;
    let max_decoded_tensor_bytes = max_prepared_tensor_mebibytes * MEBIBYTE;
    let started = Instant::now();
    let (jobs, sources, payload) = plan_v1(episodes, max_decoded_tensor_bytes, max_groups)?;
    let planning = started.elapsed().as_secs_f64();
    let loading_started = Instant::now();
    let mut loads = 0;
    let mut current_reuses = 0;
    // Error values remain attached to the source rather than returning before
    // an earlier trajectory's replay error has been examined.
    let opponents: Vec<Result<LoadedOpponentV1, String>> = sources
        .iter()
        .map(|source| {
            if source == &learner.source {
                current_reuses += 1;
                policy
                    .fork_for_collection_v3()
                    .map(|policy| LoadedOpponentV1 {
                        policy,
                        behavior: learner.clone(),
                    })
            } else {
                loads += 1;
                load(source)
            }
            .and_then(|loaded| {
                // Every opponent row is replayed under the learner's contract.
                ensure(
                    loaded.policy.input_contract_v1() == policy.input_contract_v1(),
                    "learner and opponent use different no-state-digest contracts",
                )?;
                Ok(loaded)
            })
        })
        .collect();
    let loading = loading_started.elapsed().as_secs_f64();
    let binding_started = Instant::now();
    let bindings: Vec<Result<(), String>> = episodes
        .iter()
        .map(|episode| {
            let other = if let Some(source) = &episode.episode.opponent {
                let index = sources
                    .iter()
                    .position(|candidate| candidate == source)
                    .ok_or("preparation opponent index absent")?;
                Some(opponents[index].as_ref().map_err(Clone::clone)?)
            } else {
                None
            };
            validate_actual_behaviors_v1(episode, learner, other.map(|other| &other.behavior))
        })
        .collect();
    let binding = binding_started.elapsed().as_secs_f64();
    let replay_started = Instant::now();
    // A worker replays the rows `learner_replay`'s row cache names through
    // its own exact row caches, one for each seat's rows: the same outputs,
    // bit for bit, for a fraction of the work.
    let replay_group = |caches: &mut SeatRowCachesV1, ordinal: usize| -> Result<_, String> {
        let job = jobs[ordinal];
        bindings[job.episode].as_ref().map_err(Clone::clone)?;
        let trajectory = &episodes[job.episode];
        let first = &trajectory.decisions[job.start];
        let opponent = job
            .opponent
            .map(|index| opponents[index].as_ref().map_err(Clone::clone))
            .transpose()?;
        let learner_rows = first.actor == trajectory.episode.learner_seat;
        let acting = if learner_rows {
            policy
        } else {
            opponent.map_or(policy, |other| &other.policy)
        };
        let contract = trajectory_contract_v1(trajectory)?;
        contract.require_policy_contract_v1(policy)?;
        let generation = contract.generation;
        let stage = if learner_rows {
            s_update_profile::StageV1::ReplayLearnerRow
        } else {
            s_update_profile::StageV1::ReplayOtherRow
        };
        // A deferring preparation replays only the other seat's rows; the
        // learner's rows are left to the verified learner step.
        let (defer_learner, row_cache, other_forwards) = match learner_replay {
            LearnerRowsV1::Replay(row_cache) => (false, row_cache, None),
            LearnerRowsV1::Defer {
                other_forwards,
                other_row_cache,
            } => (
                true,
                if other_row_cache {
                    ReplayRowCacheV1::AllRows
                } else {
                    ReplayRowCacheV1::Off
                },
                other_forwards,
            ),
        };
        let mut cache = if defer_learner && learner_rows {
            None
        } else {
            row_cache.caches_v1(learner_rows).then(|| {
                if learner_rows {
                    &mut caches.learner
                } else {
                    caches.other_for_v1(job.opponent)
                }
            })
        };
        let mut rows = Vec::new();
        for row in &trajectory.decisions[job.start..job.end] {
            if trajectory.opponent_tensors_omitted && !learner_rows {
                ensure(
                    row.tensor.is_empty_v1(),
                    "learner-only trajectory carries unexpected opponent tensor",
                )?;
                continue;
            }
            let common = row.tensor.tensor();
            if learner_rows && defer_learner {
                rows.push((row, common));
                continue;
            }
            let span = s_update_profile::span_v1(stage);
            let output = acting.score_replay_tensor_ref_v1(
                generation,
                &common,
                &row.tensor.pairing_node_indices,
                cache.as_deref_mut(),
            )?;
            span.finish_v1(&output.logits, output.value);
            if let Some(other_forwards) = other_forwards {
                other_forwards.fetch_add(1, Ordering::Relaxed);
            }
            ensure(
                bits(&output.logits) == row.logits && output.value.to_bits() == row.value,
                "stored tensor does not reproduce rollout outputs",
            )?;
            if learner_rows {
                rows.push((row, common));
            }
        }
        Ok(if rows.is_empty() {
            None
        } else {
            Some((
                trajectory.terminal.terminal_reward[first.actor as usize] as i8,
                job.episode,
                rows,
            ))
        })
    };
    let (ordered, worker_timings) = ordered_jobs_with_state_bounded_v1(
        workers,
        jobs.len(),
        max_groups,
        SeatRowCachesV1::default,
        replay_group,
    )?;
    let replay = replay_started.elapsed().as_secs_f64();
    drop(opponents);
    let groups: Vec<LearnerTensorGroupV1<'a>> = ordered.into_iter().flatten().collect();
    let deferred = matches!(learner_replay, LearnerRowsV1::Defer { .. });
    let deferred_learner_rows =
        deferred.then(|| groups.iter().map(|(_, _, rows)| rows.len()).sum());
    Ok(PreparedGroupsV1 {
        groups,
        telemetry: PreparationTelemetryV1 {
            schema: "mtg-kernel-ordered-update-preparation/v1",
            requested_workers: workers,
            started_workers: workers.min(jobs.len()),
            physical_group_jobs: jobs.len(),
            distinct_opponent_sources: sources.len(),
            opponent_load_calls: loads,
            opponent_cache_hits: 0,
            current_model_reuses: current_reuses,
            decoded_tensor_payload_bytes: payload,
            max_decoded_tensor_bytes,
            worker_stack_reservation_bytes: workers.min(jobs.len()) * WORKER_STACK_BYTES,
            validation_and_planning_seconds: planning,
            opponent_loading_seconds: loading,
            behavior_binding_seconds: binding,
            parallel_replay_seconds: replay,
            preparation_elapsed_seconds: started.elapsed().as_secs_f64(),
            worker_timings,
            deferred_learner_rows,
            timing_scope: if deferred {
                "wall time, not CPU time or utilization; immutable model loads and the other rows' replay only; the learner's rows replay in the verified learner"
            } else {
                "wall time, not CPU time or utilization; immutable model loads and replay only; backward/Adam unchanged"
            },
            memory_scope: "decoded numeric tensor payload bound; excludes parsed input, model storage, vector headers, forward scratch and later learner tapes; at most 32 retained opponent policies and 32 worker stacks",
        },
    })
}

#[cfg(test)]
mod tests;
