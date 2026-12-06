//! Interactive RL session protocol for deck-identified kernel environments.
//!
//! This module owns the reset/step state machine used by both the JSONL
//! process wrapper and the batch rollout recorder, so action validation and
//! terminal classification cannot drift between interactive and offline use.
//! Schema v5 carries ordered physical-seat deck identity on the wire. Every
//! exact canonical id in the runtime deck catalog may be combined in any
//! ordered pair; every other id fails before an active session is created or
//! replaced.

use crate::card_def::KERNEL_CARDDB_HASH;
use crate::engine::{CastMode, CostKind, Decision, OptionalCostChoice};
use crate::flat_action_contract_v2::FLAT_ACTION_CANDIDATE_COMMITMENT_DOMAIN_V2;
use crate::ids::{ObjectId, PlayerId};
use crate::mana::ManaColor;
use crate::phase_profile::{measure_optional, RlPhaseProfileV1, RlPhaseV1};
use crate::policy_surface_v5::{
    FastActorInPlaceApplyErrorV1, LimitedAppendixV1, PolicyActionV5, PolicyDecisionV5,
    PolicySurfaceContextIdsV5, PolicySurfaceV5, POLICY_ENVIRONMENT_HASH_ALGORITHM,
    POLICY_ENVIRONMENT_HASH_ALGORITHM_ENVIRONMENT_V2, POLICY_SURFACE_VERSION,
};
use crate::rl::{
    build_deck_pair_state, core_policy_action_candidates_v5, legal_action_candidates_v5,
    observe_policy_v5, observe_policy_v5_unhashed_for_flat_policy, parse_strict_json_value,
    policy_legal_action_candidates_v5, ActionSemanticV1, CardStableRefV1,
    CorePolicyActionCandidateV1, EpisodeTerminalSummaryV1, LegalActionV5, ObservationV5,
    PlayerSeatV1, PolicyLegalActionCandidateV5, RlContractError, TargetRefV1,
    TerminalClassificationV1, TerminalOutcomeV1, TerminalSafeCodeV2,
};
use crate::runtime_decks::{runtime_deck_by_id, RuntimeDeckDefinition, RUNTIME_DECKS};
use crate::state::{Target, Zone};
use crate::surface_v2::{SuppressionAuditMode, SurfaceDecision, H2_PREDICATE_VERSION};
use crate::KERNEL_VERSION;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fmt;

/// Optional test diagnostics. No world, decision, or operand enters this utility.
/// Inclusive fixture/reference spans overlap their child spans and must not be
/// summed. The policy span includes construction of its deterministic fixture.
#[cfg(test)]
pub(crate) mod test_timing_v1 {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::sync::OnceLock;
    use std::time::Instant;

    pub(crate) enum Phase {
        NativeSurfaceApply,
        NativeSurfaceAdvance,
        PreparedObservePartsInclusive,
        DrakeWorld,
        DrakeWorldCombat,
        DrakeWorldPayment,
        DrakeWorldAcquireRemoval,
        DrakeWorldCheckRemoval,
        DrakeWorldCompletion,
        DrakeWorldEncloseInput,
        DrakeWorldEncloseOutput,
        DrakeWorldValidate,
        DrakeWorldReplayOutput,
        DrakeWorldSerialize,
        DrakeWorldStrip,
        DrakeWorldDeserialize,
        DrakeRestoreWorld,
        DrakeRestoreSerialize,
        DrakeRestoreHydrate,
        DrakeRestoreDeserialize,
        DrakeReplayKeys,
        DrakeActualEnclosingReplay,
        FaebloomValidateState,
        NumericNormalizeInclusive,
        NativeModelForwardInclusive,
        #[cfg(all(
            feature = "limited-fdn-fixtures",
            not(feature = "standard-magezero-fixtures")
        ))]
        Fixture(FixturePhase),
    }

    #[cfg(all(
        feature = "limited-fdn-fixtures",
        not(feature = "standard-magezero-fixtures")
    ))]
    pub(crate) enum FixturePhase {
        ActionsInclusive,
        EncodeInclusive,
        PolicyForward,
        ApplyInclusive,
        ReferenceParityInclusive,
        ReferenceStepInclusive,
        SnapshotInclusive,
        RestoreInclusive,
        ModelApplyInclusive,
    }

    #[cfg(all(
        feature = "limited-fdn-fixtures",
        not(feature = "standard-magezero-fixtures")
    ))]
    impl From<FixturePhase> for Phase {
        fn from(phase: FixturePhase) -> Self {
            Self::Fixture(phase)
        }
    }

    impl Phase {
        fn label(&self) -> &'static str {
            match self {
                Self::NativeSurfaceApply => "native.surface_apply",
                Self::NativeSurfaceAdvance => "native.surface_advance",
                Self::PreparedObservePartsInclusive => "prepared.observe_parts_inclusive",
                Self::DrakeWorld => "drake.world",
                Self::DrakeWorldCombat => "drake.world.caller.combat",
                Self::DrakeWorldPayment => "drake.world.caller.payment",
                Self::DrakeWorldAcquireRemoval => "drake.world.caller.acquire_removal",
                Self::DrakeWorldCheckRemoval => "drake.world.caller.check_removal",
                Self::DrakeWorldCompletion => "drake.world.caller.completion",
                Self::DrakeWorldEncloseInput => "drake.world.caller.enclose_input",
                Self::DrakeWorldEncloseOutput => "drake.world.caller.enclose_output",
                Self::DrakeWorldValidate => "drake.world.caller.validate",
                Self::DrakeWorldReplayOutput => "drake.world.caller.replay_output",
                Self::DrakeWorldSerialize => "drake.world.serialize",
                Self::DrakeWorldStrip => "drake.world.strip_refs",
                Self::DrakeWorldDeserialize => "drake.world.deserialize",
                Self::DrakeRestoreWorld => "drake.restore_world",
                Self::DrakeRestoreSerialize => "drake.restore_world.serialize",
                Self::DrakeRestoreHydrate => "drake.restore_world.hydrate_refs",
                Self::DrakeRestoreDeserialize => "drake.restore_world.deserialize",
                Self::DrakeReplayKeys => "drake.replay_keys",
                Self::DrakeActualEnclosingReplay => "drake.actual_enclosing_replay",
                Self::FaebloomValidateState => "faebloom.validate_state",
                Self::NumericNormalizeInclusive => "numeric.normalize_inclusive",
                Self::NativeModelForwardInclusive => "model.forward_inclusive",
                #[cfg(all(
                    feature = "limited-fdn-fixtures",
                    not(feature = "standard-magezero-fixtures")
                ))]
                Self::Fixture(phase) => match phase {
                    FixturePhase::ActionsInclusive => "fixture.actions_inclusive",
                    FixturePhase::EncodeInclusive => "fixture.encode_inclusive",
                    FixturePhase::PolicyForward => "fixture.policy_forward",
                    FixturePhase::ApplyInclusive => "fixture.apply_inclusive",
                    FixturePhase::ReferenceParityInclusive => "reference.parity_inclusive",
                    FixturePhase::ReferenceStepInclusive => "reference.step_inclusive",
                    FixturePhase::SnapshotInclusive => "fixture.snapshot_inclusive",
                    FixturePhase::RestoreInclusive => "fixture.restore_inclusive",
                    FixturePhase::ModelApplyInclusive => "model.apply_inclusive",
                },
            }
        }
    }

    pub(crate) struct Span {
        phase: Phase,
        started: Instant,
    }

    pub(crate) fn span(phase: impl Into<Phase>) -> Option<Span> {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        if !*ENABLED.get_or_init(|| {
            std::env::var_os("MTG_FDN_TEST_TIMING_V1").is_some_and(|value| value == "1")
        }) {
            return None;
        }
        Some(Span {
            phase: phase.into(),
            started: Instant::now(),
        })
    }

    impl Drop for Span {
        fn drop(&mut self) {
            static AGGREGATE: OnceLock<bool> = OnceLock::new();
            if *AGGREGATE.get_or_init(|| {
                std::env::var_os("MTG_FDN_TEST_TIMING_AGGREGATE_V1")
                    .is_some_and(|value| value == "1")
            }) {
                aggregate(self.phase.label(), self.started.elapsed().as_nanos());
                return;
            }
            eprintln!(
                "fdn_test_timing_v1 phase={} count=1 elapsed_ns={}",
                self.phase.label(),
                self.started.elapsed().as_nanos()
            );
        }
    }

    /// Cumulative per-thread diagnostics, flushed at most once per30s.
    /// A killed/unfinished span contributes nothing; nested totals overlap.
    /// This contains only phase labels, counts and elapsed nanoseconds.
    fn aggregate(phase: &'static str, elapsed_ns: u128) {
        struct Totals {
            last_flush: Instant,
            phases: BTreeMap<&'static str, (u64, u128)>,
        }
        thread_local! {
            static TOTALS: RefCell<Totals> = RefCell::new(Totals {
                last_flush: Instant::now(),
                phases: BTreeMap::new(),
            });
        }
        TOTALS.with(|totals| {
            let mut totals = totals.borrow_mut();
            let row = totals.phases.entry(phase).or_default();
            row.0 = row.0.saturating_add(1);
            row.1 = row.1.saturating_add(elapsed_ns);
            if totals.last_flush.elapsed().as_secs() >= 30 {
                for (phase, (count, elapsed_ns)) in &totals.phases {
                    eprintln!(
                        "fdn_test_timing_aggregate_v1 phase={phase} count={count} elapsed_ns={elapsed_ns}"
                    );
                }
                totals.last_flush = Instant::now();
            }
        });
    }
}

pub(crate) mod ajani_v42;
pub(crate) mod akroma_v40;
pub(crate) mod arahbo_v31;
pub(crate) mod ashroot_v27;
pub(crate) mod authority_v17;
pub(crate) mod banishing_v26;
pub(crate) mod banner_v36;
mod bloom_tender_v24;
pub(crate) mod call_v62;
pub mod census_future_v2;
pub(crate) mod cerberus_v19;
pub(crate) mod conqueror_v49;
pub(crate) mod crystal_v22;
pub(crate) mod divine_v44;
pub(crate) mod eaten_v46;
mod elenda_v52;
pub(crate) mod end_turn_v68;
pub(crate) mod graveyard_return_v61;
pub use call_v62::{CallDecisionV62, CallSessionV62, CallSnapshotV62};
pub use end_turn_v68::{EndTurnDecisionV68, EndTurnSessionV68, EndTurnSnapshotV68};
mod next_five_v59;
pub use graveyard_return_v61::{
    GraveyardReturnDecisionV61, GraveyardReturnSessionV61, GraveyardReturnSnapshotV61,
};
mod prepared_v57;
pub use next_five_v59::{NextFiveDecisionV59, NextFiveSessionV59, NextFiveSnapshotV59};
pub use prepared_v57::{PreparedDecisionV57, PreparedSessionV57, PreparedSnapshotV57};
pub(crate) mod employment_v18;
pub mod extra_turn_v23;
pub(crate) mod faebloom_v43;
pub(crate) mod fake_v50;
pub(crate) mod fiery_v33;
pub(crate) mod fishing_pole_v39;
pub(crate) mod frenzied_v15;
pub(crate) mod game_outcome_v41;
pub(crate) mod garruk_v30;
pub(crate) mod gourmand_v29;
pub(crate) mod hunter_v45;
pub(crate) mod inspiration_v37;
pub(crate) mod krenko_v34;
mod limited_common_v1;
pub(crate) mod panda_v47;
pub(crate) mod ravenous_v51;
pub use elenda_v52::{ElendaDecisionV52, ElendaSessionV52, ElendaSnapshotV52};
pub(crate) mod season_v48;
pub(crate) mod strongbox_v32;
pub(crate) mod twinflame_v38;
pub(crate) mod zul_ashur_v35;

pub(crate) fn prepared_candidates_v57(
    origin: &PolicyDecisionV5,
    state: &crate::state::GameState,
    surface: &PolicySurfaceV5,
) -> Result<Vec<CorePolicyActionCandidateV1>, RlContractError> {
    prepared_v57::actual_candidates(origin, state, surface)
}

pub(crate) fn next_five_candidates_v59(
    origin: &PolicyDecisionV5,
    state: &crate::state::GameState,
    surface: &PolicySurfaceV5,
) -> Result<Vec<CorePolicyActionCandidateV1>, RlContractError> {
    next_five_v59::actual_candidates(origin, state, surface)
}

/// Complete V61 native pairs, shared by source projection and the sealed owner.
pub(crate) fn graveyard_return_candidates_v61(
    origin: &PolicyDecisionV5,
    state: &crate::state::GameState,
    surface: &PolicySurfaceV5,
) -> Result<Vec<CorePolicyActionCandidateV1>, RlContractError> {
    crate::graveyard_return_observation_v61::validate_state(state).map_err(RlContractError)?;
    #[cfg(feature = "limited-fdn-fixtures")]
    if let Some((player, pending, prefix)) = surface
        .hunter_order_parts_v45(state)
        .map_err(RlContractError)?
    {
        return crate::rl::hunter_trigger_order_candidates_v45(player, pending, prefix, state);
    }
    if let Some(candidates) =
        crate::divine_actions_v44::candidates_graveyard_return_v61(origin, state, surface)?
    {
        return Ok(candidates);
    }
    if matches!(
        origin,
        PolicyDecisionV5::Surface(SurfaceDecision::Decision(
            Decision::ChooseEntryColorV36 { .. }
        ))
    ) {
        banner_v36::actual_candidates(origin, state)
    } else if inspiration_v37::is_mill(state) {
        inspiration_v37::actual_candidates(origin, state)
    } else {
        crate::rl::core_policy_action_candidates_graveyard_return_v61(origin, state)
    }
}
pub(crate) fn call_candidates_v62(
    origin: &PolicyDecisionV5,
    state: &crate::state::GameState,
    surface: &PolicySurfaceV5,
) -> Result<Vec<CorePolicyActionCandidateV1>, RlContractError> {
    crate::call_observation_v62::validate_state(state).map_err(RlContractError)?;
    #[cfg(feature = "limited-fdn-fixtures")]
    if let Some((player, pending, prefix)) = surface
        .hunter_order_parts_v45(state)
        .map_err(RlContractError)?
    {
        return crate::rl::hunter_trigger_order_candidates_v45(player, pending, prefix, state);
    }
    if let Some(candidates) =
        crate::divine_actions_v44::candidates_call_v62(origin, state, surface)?
    {
        return Ok(candidates);
    }
    if matches!(
        origin,
        PolicyDecisionV5::Surface(SurfaceDecision::Decision(
            Decision::ChooseEntryColorV36 { .. }
        ))
    ) {
        banner_v36::actual_candidates(origin, state)
    } else if inspiration_v37::is_mill(state) {
        inspiration_v37::actual_candidates(origin, state)
    } else {
        crate::rl::core_policy_action_candidates_call_v62(origin, state)
    }
}
pub(crate) fn end_turn_candidates_v68(
    origin: &PolicyDecisionV5,
    state: &crate::state::GameState,
    surface: &PolicySurfaceV5,
) -> Result<Vec<CorePolicyActionCandidateV1>, RlContractError> {
    crate::end_turn_observation_v68::validate_state(state).map_err(RlContractError)?;
    #[cfg(feature = "limited-fdn-fixtures")]
    if let Some((player, pending, prefix)) = surface
        .hunter_order_parts_v45(state)
        .map_err(RlContractError)?
    {
        return crate::rl::hunter_trigger_order_candidates_v45(player, pending, prefix, state);
    }
    if let Some(candidates) =
        crate::divine_actions_v44::candidates_end_turn_v68(origin, state, surface)?
    {
        return Ok(candidates);
    }
    if matches!(
        origin,
        PolicyDecisionV5::Surface(SurfaceDecision::Decision(
            Decision::ChooseEntryColorV36 { .. }
        ))
    ) {
        banner_v36::actual_candidates(origin, state)
    } else if inspiration_v37::is_mill(state) {
        inspiration_v37::actual_candidates(origin, state)
    } else {
        crate::rl::core_policy_action_candidates_end_turn_v68(origin, state)
    }
}
pub(crate) fn genesis_wave_candidates_v69(
    origin: &PolicyDecisionV5,
    state: &crate::state::GameState,
    surface: &PolicySurfaceV5,
) -> Result<Vec<CorePolicyActionCandidateV1>, RlContractError> {
    crate::genesis_wave_observation_v69::validate_state(state).map_err(RlContractError)?;
    #[cfg(feature = "limited-fdn-fixtures")]
    if let Some((player, pending, prefix)) = surface
        .hunter_order_parts_v45(state)
        .map_err(RlContractError)?
    {
        return crate::rl::hunter_trigger_order_candidates_v45(player, pending, prefix, state);
    }
    if let Some(candidates) =
        crate::divine_actions_v44::candidates_genesis_wave_v69(origin, state, surface)?
    {
        return Ok(candidates);
    }
    if matches!(
        origin,
        PolicyDecisionV5::Surface(SurfaceDecision::Decision(
            Decision::ChooseEntryColorV36 { .. }
        ))
    ) {
        banner_v36::actual_candidates(origin, state)
    } else if inspiration_v37::is_mill(state) {
        inspiration_v37::actual_candidates(origin, state)
    } else {
        crate::rl::core_policy_action_candidates_genesis_wave_v69(origin, state)
    }
}
pub(crate) fn vivien_candidates_v70(
    origin: &PolicyDecisionV5,
    state: &crate::state::GameState,
    surface: &PolicySurfaceV5,
) -> Result<Vec<CorePolicyActionCandidateV1>, RlContractError> {
    crate::vivien_observation_v70::validate_state(state).map_err(RlContractError)?;
    #[cfg(feature = "limited-fdn-fixtures")]
    if let Some((player, pending, prefix)) = surface
        .hunter_order_parts_v45(state)
        .map_err(RlContractError)?
    {
        return crate::rl::hunter_trigger_order_candidates_v45(player, pending, prefix, state);
    }
    if let Some(candidates) =
        crate::divine_actions_v44::candidates_vivien_v70(origin, state, surface)?
    {
        return Ok(candidates);
    }
    if matches!(
        origin,
        PolicyDecisionV5::Surface(SurfaceDecision::Decision(
            Decision::ChooseEntryColorV36 { .. }
        ))
    ) {
        banner_v36::actual_candidates(origin, state)
    } else if inspiration_v37::is_mill(state) {
        inspiration_v37::actual_candidates(origin, state)
    } else {
        crate::rl::core_policy_action_candidates_vivien_v70(origin, state)
    }
}
pub(crate) fn muldrotha_candidates_v71(
    origin: &PolicyDecisionV5,
    state: &crate::state::GameState,
    surface: &PolicySurfaceV5,
) -> Result<Vec<CorePolicyActionCandidateV1>, RlContractError> {
    crate::muldrotha_observation_v71::validate_state(state).map_err(RlContractError)?;
    #[cfg(feature = "limited-fdn-fixtures")]
    if let Some((player, pending, prefix)) = surface
        .hunter_order_parts_v45(state)
        .map_err(RlContractError)?
    {
        return crate::rl::hunter_trigger_order_candidates_v45(player, pending, prefix, state);
    }
    if let Some(candidates) =
        crate::divine_actions_v44::candidates_muldrotha_v71(origin, state, surface)?
    {
        return Ok(candidates);
    }
    if matches!(
        origin,
        PolicyDecisionV5::Surface(SurfaceDecision::Decision(
            Decision::ChooseEntryColorV36 { .. }
        ))
    ) {
        banner_v36::actual_candidates(origin, state)
    } else if inspiration_v37::is_mill(state) {
        inspiration_v37::actual_candidates(origin, state)
    } else {
        crate::rl::core_policy_action_candidates_muldrotha_v71(origin, state)
    }
}
pub(crate) fn tinybones_candidates_v72(
    origin: &PolicyDecisionV5,
    state: &crate::state::GameState,
    surface: &PolicySurfaceV5,
) -> Result<Vec<CorePolicyActionCandidateV1>, RlContractError> {
    crate::tinybones_observation_v72::validate_state(state).map_err(RlContractError)?;
    #[cfg(feature = "limited-fdn-fixtures")]
    if let Some((player, pending, prefix)) = surface
        .hunter_order_parts_v45(state)
        .map_err(RlContractError)?
    {
        return crate::rl::hunter_trigger_order_candidates_v45(player, pending, prefix, state);
    }
    if let Some(candidates) =
        crate::divine_actions_v44::candidates_tinybones_v72(origin, state, surface)?
    {
        return Ok(candidates);
    }
    if matches!(
        origin,
        PolicyDecisionV5::Surface(SurfaceDecision::Decision(
            Decision::ChooseEntryColorV36 { .. }
        ))
    ) {
        banner_v36::actual_candidates(origin, state)
    } else if inspiration_v37::is_mill(state) {
        inspiration_v37::actual_candidates(origin, state)
    } else {
        crate::rl::core_policy_action_candidates_tinybones_v72(origin, state)
    }
}
pub(crate) fn liliana_candidates_v73(
    origin: &PolicyDecisionV5,
    state: &crate::state::GameState,
    surface: &PolicySurfaceV5,
) -> Result<Vec<CorePolicyActionCandidateV1>, RlContractError> {
    crate::liliana_observation_v73::validate_state(state).map_err(RlContractError)?;
    #[cfg(feature = "limited-fdn-fixtures")]
    if let Some((player, pending, prefix)) = surface
        .hunter_order_parts_v45(state)
        .map_err(RlContractError)?
    {
        return crate::rl::hunter_trigger_order_candidates_v45(player, pending, prefix, state);
    }
    if let Some(candidates) =
        crate::divine_actions_v44::candidates_liliana_v73(origin, state, surface)?
    {
        return Ok(candidates);
    }
    if matches!(
        origin,
        PolicyDecisionV5::Surface(SurfaceDecision::Decision(
            Decision::ChooseEntryColorV36 { .. }
        ))
    ) {
        banner_v36::actual_candidates(origin, state)
    } else if inspiration_v37::is_mill(state) {
        inspiration_v37::actual_candidates(origin, state)
    } else {
        crate::rl::core_policy_action_candidates_liliana_v73(origin, state)
    }
}
pub(crate) fn chandra_candidates_v74(
    origin: &PolicyDecisionV5,
    state: &crate::state::GameState,
    surface: &PolicySurfaceV5,
) -> Result<Vec<CorePolicyActionCandidateV1>, RlContractError> {
    crate::chandra_observation_v74::validate_state(state).map_err(RlContractError)?;
    #[cfg(feature = "limited-fdn-fixtures")]
    if let Some((player, pending, prefix)) = surface
        .hunter_order_parts_v45(state)
        .map_err(RlContractError)?
    {
        return crate::rl::hunter_trigger_order_candidates_v45(player, pending, prefix, state);
    }
    if let Some(candidates) =
        crate::divine_actions_v44::candidates_chandra_v74(origin, state, surface)?
    {
        return Ok(candidates);
    }
    if matches!(
        origin,
        PolicyDecisionV5::Surface(SurfaceDecision::Decision(
            Decision::ChooseEntryColorV36 { .. }
        ))
    ) {
        banner_v36::actual_candidates(origin, state)
    } else if inspiration_v37::is_mill(state) {
        inspiration_v37::actual_candidates(origin, state)
    } else {
        crate::rl::core_policy_action_candidates_chandra_v74(origin, state)
    }
}
pub(crate) fn kaito_candidates_v75(
    origin: &PolicyDecisionV5,
    state: &crate::state::GameState,
    surface: &PolicySurfaceV5,
) -> Result<Vec<CorePolicyActionCandidateV1>, RlContractError> {
    let scope = surface.limited_appendix_v1();
    crate::kaito_observation_v75::validate_state_scoped(state, scope).map_err(RlContractError)?;
    if scope.includes(LimitedAppendixV1::ChosenType) {
        if let Some(candidates) = crate::chosen_type_consumer_v1::entry_candidates(state, origin)? {
            return Ok(candidates);
        }
    }
    #[cfg(feature = "limited-fdn-fixtures")]
    if let Some((player, pending, prefix)) = surface
        .hunter_order_parts_v45(state)
        .map_err(RlContractError)?
    {
        return crate::rl::hunter_trigger_order_candidates_v45(player, pending, prefix, state);
    }
    if let Some(candidates) =
        crate::divine_actions_v44::candidates_kaito_v75(origin, state, surface)?
    {
        return Ok(candidates);
    }
    if matches!(
        origin,
        PolicyDecisionV5::Surface(SurfaceDecision::Decision(
            Decision::ChooseEntryColorV36 { .. }
        ))
    ) {
        banner_v36::actual_candidates(origin, state)
    } else if inspiration_v37::is_mill(state) {
        inspiration_v37::actual_candidates(origin, state)
    } else {
        crate::rl::core_policy_action_candidates_kaito_scoped_v75(origin, state, scope)
    }
}

pub(crate) mod human_opening_v1;
pub(crate) mod human_v8;
pub(crate) mod juggernaut_v25;
pub(crate) mod librarian_v20;
pub mod pauper_london_v1;
pub(crate) mod sower_v14;
pub(crate) mod stromkirk_v28;
pub(crate) mod wildwood_v16;

pub const RL_SESSION_SCHEMA_VERSION: u32 = 5;
pub const RL_SESSION_PROTOCOL_VERSION: u32 = 5;
pub const RL_SESSION_PROTOCOL_NAME: &str = "kernel_rl_jsonl";
pub const FAST_ACTOR_CORE_ENVIRONMENT_HASH_ALGORITHM: &str =
    "fnv1a64-serde-json-fast-actor-core-environment-v1";
/// Sibling identity for sessions on environment-v2 randomness states. The
/// legacy constant above is frozen and unchanged.
pub const FAST_ACTOR_CORE_ENVIRONMENT_HASH_ALGORITHM_ENVIRONMENT_V2: &str =
    "fnv1a64-serde-json-fast-actor-core-environment-v2";
pub const CANONICAL_BURN_DECK_ID: &str = "Burn";
pub const CANONICAL_RALLY_DECK_ID: &str = "Rally";

pub type SessionDeckIdsV1 = [String; 2];
pub type SessionDeckHashesV1 = [u64; 2];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RlSessionProvenanceV1 {
    pub protocol: String,
    pub protocol_version: u32,
    pub schema_version: u32,
    pub kernel_version: String,
    pub surface_version: u32,
    pub policy_surface_version: u32,
    pub card_db_hash: u64,
}

impl RlSessionProvenanceV1 {
    pub fn current() -> Self {
        RlSessionProvenanceV1 {
            protocol: RL_SESSION_PROTOCOL_NAME.to_string(),
            protocol_version: RL_SESSION_PROTOCOL_VERSION,
            schema_version: RL_SESSION_SCHEMA_VERSION,
            kernel_version: KERNEL_VERSION.to_string(),
            surface_version: H2_PREDICATE_VERSION,
            policy_surface_version: POLICY_SURFACE_VERSION,
            card_db_hash: KERNEL_CARDDB_HASH,
        }
    }
}

/// V6 wire versions. The frozen V5 constants above stay exactly 5; V6 is a
/// distinct sibling surface, not a replacement.
pub const RL_SESSION_SCHEMA_VERSION_V6: u32 = 6;
pub const RL_SESSION_PROTOCOL_VERSION_V6: u32 = 6;

/// V6 provenance: the exact V1 field order and types with protocol and
/// schema 6. Protocol name, kernel version, surface version, policy-surface
/// version, and card database hash are the same identities V1 reports.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RlSessionProvenanceV6 {
    pub protocol: String,
    pub protocol_version: u32,
    pub schema_version: u32,
    pub kernel_version: String,
    pub surface_version: u32,
    pub policy_surface_version: u32,
    pub card_db_hash: u64,
}

impl RlSessionProvenanceV6 {
    pub fn current() -> Self {
        RlSessionProvenanceV6 {
            protocol: RL_SESSION_PROTOCOL_NAME.to_string(),
            protocol_version: RL_SESSION_PROTOCOL_VERSION_V6,
            schema_version: RL_SESSION_SCHEMA_VERSION_V6,
            kernel_version: KERNEL_VERSION.to_string(),
            surface_version: H2_PREDICATE_VERSION,
            policy_surface_version: POLICY_SURFACE_VERSION,
            card_db_hash: KERNEL_CARDDB_HASH,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RlSessionDecisionV1 {
    pub schema_version: u32,
    pub deck_ids: SessionDeckIdsV1,
    pub deck_hashes: SessionDeckHashesV1,
    pub episode_id: u64,
    pub step: u64,
    pub physical_decision_id: u64,
    pub substep_index: u32,
    pub substep_count: u32,
    pub acting_player: PlayerSeatV1,
    pub observation: Box<ObservationV5>,
    pub legal_actions: Vec<LegalActionV5>,
    pub reward: [i32; 2],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RlSessionTerminalV1 {
    pub schema_version: u32,
    pub deck_ids: SessionDeckIdsV1,
    pub deck_hashes: SessionDeckHashesV1,
    pub episode_id: u64,
    pub terminal_outcome: TerminalOutcomeV1,
    pub terminal_classification: TerminalClassificationV1,
    pub terminal_code: TerminalSafeCodeV2,
    pub winner: Option<PlayerSeatV1>,
    pub terminal_reward: [i32; 2],
    pub terminal_reason: String,
    pub policy_step_count: u64,
    pub physical_decision_count: u64,
}

impl From<RlSessionTerminalV1> for EpisodeTerminalSummaryV1 {
    fn from(value: RlSessionTerminalV1) -> Self {
        EpisodeTerminalSummaryV1 {
            episode_id: value.episode_id,
            outcome: value.terminal_outcome,
            classification: value.terminal_classification,
            winner: value.winner,
            terminal_reward: value.terminal_reward,
            terminal_reason: value.terminal_reason,
            policy_step_count: value.policy_step_count,
            physical_decision_count: value.physical_decision_count,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RlSessionResponseV1 {
    Decision(RlSessionDecisionV1),
    Terminal(RlSessionTerminalV1),
}

/// Allocation-light, in-process decision metadata for actor loops.
///
/// This type deliberately has no serde implementation and is not part of the
/// JSONL protocol. The only action handle exposed to an actor is its dense,
/// ordered index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastActorDecisionKindV1 {
    Surface,
    AttackerInclusion,
    BlockerInclusion,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FastActorDecisionV1 {
    pub episode_id: u64,
    pub step: u64,
    pub environment_revision: u64,
    pub physical_decision_id: u64,
    pub substep_index: u32,
    pub substep_count: u32,
    pub acting_player: PlayerSeatV1,
    pub decision_kind: FastActorDecisionKindV1,
    pub legal_action_count: u32,
}

/// Contract identifier for the deliberately partial action/binding encoder.
///
/// This slice contains no globals, full object state, relations, model input,
/// or scorer claim. It must not be relabeled as `FlatDecisionV1`.
pub const FLAT_ACTION_DECISION_SLICE_VERSION_V1: u32 = 1;
pub const FLAT_ACTION_MAX_TRIGGER_ORDER_REFS_V1: usize = 7;
pub const FLAT_ACTION_REF_ROLE_MAPPING_VERSION_V1: u32 = 1;
pub const FLAT_ACTION_CARD_TOKEN_MAPPING_VERSION_V1: u32 = 1;
pub const FLAT_ACTION_CANDIDATE_COMMITMENT_VERSION_V1: u32 = 1;

/// Explicit successor contract for the complete Python card-token domain.
///
/// V2 keeps the action-kind and reference-role vocabularies unchanged, but
/// widens card tokens from `u16` to `u32`.  The slice and commitment identities
/// therefore advance even though the role mapping itself remains version 1.
pub const FLAT_ACTION_DECISION_SLICE_VERSION_V2: u32 = 2;
pub const FLAT_ACTION_REF_ROLE_MAPPING_VERSION_V2: u32 = FLAT_ACTION_REF_ROLE_MAPPING_VERSION_V1;
pub const FLAT_ACTION_CARD_TOKEN_MAPPING_VERSION_V2: u32 = 2;
pub const FLAT_ACTION_CANDIDATE_COMMITMENT_VERSION_V2: u32 = 2;

/// Schema-v5 action-kind vocabulary used by the scalar mapper. The current
/// executable flat session subset deliberately rejects `ChooseEffectColor`
/// and `ChooseEffectNumber`: schema-v5 reserves those semantic rows, but
/// policy-v5 has no executable `Action` for them yet. Variable spell targets
/// reuse the existing `FinishEffectSelection` engine action behind the
/// reserved `FinishTargetSelection` semantic row.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum FlatActionKindV1 {
    #[default]
    Pass = 0,
    PlayLand = 1,
    CastSpell = 2,
    ActivateManaAbility = 3,
    ActivateAbility = 4,
    PlotSpell = 5,
    ChooseTarget = 6,
    ChooseCostTarget = 7,
    ChooseCastMode = 8,
    ChooseKicker = 9,
    ChooseSpellMode = 10,
    ChooseEffectOption = 11,
    ChooseEffectTarget = 12,
    FinishEffectSelection = 13,
    ChooseEffectColor = 14,
    ChooseEffectNumber = 15,
    ChooseEffectBoolean = 16,
    FinishTargetSelection = 17,
    ChooseOptionalCostUse = 18,
    ChooseOptionalCostWhich = 19,
    ChooseSpellCopyPayment = 20,
    ChooseSpellCopyRetarget = 21,
    ChooseMadnessCast = 22,
    Discard = 23,
    ChooseAttackerInclusion = 24,
    ChooseBlockerInclusion = 25,
    OrderTriggers = 26,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum FlatActionRefRoleV1 {
    #[default]
    Source = 0,
    Candidate = 1,
    Card = 2,
    Attacker = 3,
    Blocker = 4,
    TargetObject = 5,
    Cards = 6,
    PendingSources = 7,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum FlatActionObjectGroupV1 {
    #[default]
    SelfHand = 0,
    KnownOpponentHand = 1,
    SelfBattlefield = 2,
    OpponentBattlefield = 3,
    SelfGraveyard = 4,
    OpponentGraveyard = 5,
    Exile = 6,
    Stack = 7,
    Command = 8,
    KnownSelfLibrary = 9,
    KnownOpponentLibrary = 10,
    DecisionLocalLibrary = 11,
    HistoricalPublicSource = 12,
}

mod flat_action_v3;
#[cfg(feature = "gameplay-decision-trace-v1")]
mod trace_v1;
mod v3_spell_target_adapter_v1;
#[cfg(test)]
pub(crate) use v3_spell_target_adapter_v1::{
    linked_exile_target_fixture_v1, pyroblast_target_fixture_v1,
};
mod flat_action_v4;
mod flat_action_v5;
pub(crate) mod heartfire_history_v1;
pub(crate) mod heartfire_v12;
pub(crate) mod raid_entry_v21;
mod raid_v9;
mod soul_shackled_zombie_v13;
#[cfg(all(test, feature = "eternal-fixtures"))]
mod stack_size_cap_v1_tests;
pub(crate) use soul_shackled_zombie_v13::context_for_akroma_v40 as akroma_zombie_context_v40;
pub mod variable_cast_v1;
#[cfg(test)]
pub(crate) use flat_action_v3::{
    avenging_hunter_hidden_source_with_stack_historical_rows_state_v1,
    avenging_hunter_undercity_arena_choose_targets_state_v1, goaded_attacker_fixture_state_v3,
    move_trigger_source_to_graveyard_v1, move_trigger_source_to_known_library_v1,
    shuffle_trigger_source_into_library_v1,
};
pub use flat_action_v3::{FlatActionDecisionBindingV3, FlatActionDecisionSliceV3};
#[cfg(all(test, feature = "limited-fdn-fixtures"))]
pub(crate) use flat_action_v4::choose_trigger_mode_fixture_state_v1;
pub(crate) use flat_action_v4::future_chance_seed_v3;
#[cfg(test)]
pub(crate) use flat_action_v4::search_library_fixture_v3;
pub(crate) use flat_action_v4::PreparedV4SearchRootV1;
pub(crate) use flat_action_v4::SlotFilterV1;
pub(crate) use flat_action_v4::V4BoundaryEncodingFailureV1;
pub(crate) use flat_action_v4::V4BoundaryScratchV1;
pub(crate) use flat_action_v4::V4SearchActionTokenV1;
pub(crate) use flat_action_v4::V4SearchSampleMode;
pub(crate) use flat_action_v4::V4SearchStateErrorV1;
#[cfg(test)]
pub(crate) use flat_action_v4::{
    ceased_token_order_triggers_shared_source_state_v1,
    hidden_order_triggers_shared_source_state_v1, hidden_order_triggers_state_v1,
};
pub use flat_action_v5::{FlatActionDecisionBindingV5, FlatActionDecisionSliceV5};

pub const FLAT_ACTION_FLAG_PAY_V1: u16 = 1 << 0;
pub const FLAT_ACTION_FLAG_CHANGE_TARGET_V1: u16 = 1 << 1;
pub const FLAT_ACTION_FLAG_USE_COST_V1: u16 = 1 << 2;
pub const FLAT_ACTION_FLAG_CAST_IT_V1: u16 = 1 << 3;
pub const FLAT_ACTION_FLAG_VALUE_V1: u16 = 1 << 4;
pub const FLAT_ACTION_FLAG_INCLUDE_V1: u16 = 1 << 5;

/// Exact fixed-width scalar portion of one ordered policy-v5 action.
///
/// Enum fields use zero for absence and one-based ids for present values.
/// Card/object semantics live in the ragged reference table.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlatActionCoreV1 {
    pub kind: FlatActionKindV1,
    pub flags: u16,
    pub ability_index: u8,
    pub remaining: u8,
    pub mode_index: u8,
    pub mode_count: u8,
    pub option_index: u16,
    pub option_count: u16,
    pub selected_count: u16,
    pub min_targets: u16,
    pub max_targets: u16,
    pub number: i32,
    pub minimum: i32,
    pub maximum: i32,
    pub mana_choice: u8,
    pub color: u8,
    pub cast_mode: u8,
    pub cost_kind: u8,
    pub optional_cost_choice: u8,
    pub target_kind: u8,
    pub target_player: u8,
    pub ref_start: u32,
    pub ref_len: u16,
}

/// Actor-visible object identity used only by the partial action slice.
/// Raw arena ids are deliberately absent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlatActionObjectV1 {
    pub card_token: u16,
    pub group: FlatActionObjectGroupV1,
    pub actor_visible_ordinal: u16,
    pub owner_relative: u8,
    pub controller_relative: u8,
    pub zone: u8,
    pub zone_change_count: u32,
}

impl FlatActionObjectV1 {
    fn canonical_key(self) -> (u8, u16, u32, u16, u8, u8, u8) {
        (
            self.group as u8,
            self.actor_visible_ordinal,
            self.zone_change_count,
            self.card_token,
            self.owner_relative,
            self.controller_relative,
            self.zone,
        )
    }
}

/// V2 actor-visible object identity.  Token zero remains reserved for tensor
/// padding; live rows admit the full inclusive range `1..=65_536`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlatActionObjectV2 {
    pub card_token: u32,
    pub group: FlatActionObjectGroupV1,
    pub actor_visible_ordinal: u16,
    pub owner_relative: u8,
    pub controller_relative: u8,
    pub zone: u8,
    pub zone_change_count: u32,
}

impl FlatActionObjectV2 {
    fn canonical_key(self) -> (u8, u16, u32, u32, u8, u8, u8) {
        (
            self.group as u8,
            self.actor_visible_ordinal,
            self.zone_change_count,
            self.card_token,
            self.owner_relative,
            self.controller_relative,
            self.zone,
        )
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlatActionRefV1 {
    pub action_index: u32,
    pub role: FlatActionRefRoleV1,
    pub order_index: u16,
    pub associated_order: u16,
    pub card_token: u16,
    pub object_index: u16,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlatActionRefV2 {
    pub action_index: u32,
    pub role: FlatActionRefRoleV1,
    pub order_index: u16,
    pub associated_order: u16,
    pub card_token: u32,
    pub object_index: u16,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlatActionDecisionBindingV1 {
    pub slice_version: u32,
    pub ref_role_mapping_version: u32,
    pub card_token_mapping_version: u32,
    pub candidate_commitment_version: u32,
    pub card_db_hash: u64,
    pub episode_id: u64,
    pub environment_revision: u64,
    pub bound_policy_step_count: u64,
    pub physical_decision_id: u64,
    pub bound_physical_decision_count: u64,
    pub substep_index: u32,
    pub substep_count: u32,
    pub acting_player: u8,
    pub decision_kind: u8,
    pub legal_action_count: u32,
    /// First 128 bits of SHA-256 over the versioned ordered compact action,
    /// reference, and referenced-object records. This is a stale-result guard,
    /// not a collision-proof authorization token or artifact digest.
    pub candidate_order_commitment: [u8; 16],
}

/// V2 binding is intentionally a distinct type.  A V1 result cannot be
/// consumed by a V2 path (or vice versa) even when every scalar happens to
/// match, and the versioned commitment bytes use a separate hash domain.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlatActionDecisionBindingV2 {
    pub slice_version: u32,
    pub ref_role_mapping_version: u32,
    pub card_token_mapping_version: u32,
    pub candidate_commitment_version: u32,
    pub card_db_hash: u64,
    pub episode_id: u64,
    pub environment_revision: u64,
    pub bound_policy_step_count: u64,
    pub physical_decision_id: u64,
    pub bound_physical_decision_count: u64,
    pub substep_index: u32,
    pub substep_count: u32,
    pub acting_player: u8,
    pub decision_kind: u8,
    pub legal_action_count: u32,
    pub candidate_order_commitment: [u8; 16],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlatActionDecisionSliceV1 {
    pub binding: FlatActionDecisionBindingV1,
    pub active_action_count: u32,
    pub active_ref_count: u32,
    pub active_object_count: u16,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlatActionDecisionSliceV2 {
    pub binding: FlatActionDecisionBindingV2,
    pub active_action_count: u32,
    pub active_ref_count: u32,
    pub active_object_count: u16,
}

/// Audit-only shape record for a live private flat-action decision.
///
/// This exposes counts, never raw arena ids, private card identities, or cache
/// storage. It is intended for environment-only diagnostics and is not a
/// model-input or artifact contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(any(test, feature = "flat-action-diagnostic"))]
pub struct FlatActionDecisionDiagnosticV1 {
    pub arena_object_count: u32,
    pub action_count: u32,
    pub ref_count: u32,
    pub referenced_object_count: u16,
}

pub struct FlatActionDecisionSliceBuffersV1<'a> {
    pub actions: &'a mut [FlatActionCoreV1],
    pub refs: &'a mut [FlatActionRefV1],
    pub objects: &'a mut [FlatActionObjectV1],
}

pub struct FlatActionDecisionSliceBuffersV2<'a> {
    pub actions: &'a mut [FlatActionCoreV1],
    pub refs: &'a mut [FlatActionRefV2],
    pub objects: &'a mut [FlatActionObjectV2],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlatActionDecisionSliceErrorV1 {
    NoCurrentDecision,
    StaleEpisodeBinding,
    StaleEnvironmentRevision,
    DecisionMetadataMismatch,
    CorruptCurrentBinding,
    ActingPlayerMismatch,
    UnsupportedActionSemantic,
    InvalidTriggerOrder,
    InvalidActionRange,
    InvalidDecisionRelation,
    InvalidActionReference,
    HiddenActionReference,
    CheckedIntegerRange,
    DuplicateCanonicalObject,
    InsufficientActionCapacity { required: usize, available: usize },
    InsufficientRefCapacity { required: usize, available: usize },
    InsufficientObjectCapacity { required: usize, available: usize },
}

/// Non-wire response for [`FastActorSessionV1`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FastActorResponseV1 {
    Decision(FastActorDecisionV1),
    Terminal(RlSessionTerminalV1),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RlSessionErrorCode {
    EpisodeAlreadyTerminal,
    EpisodeIdMismatch,
    ExpectedStepMismatch,
    SelectedIndexOutOfRange,
    SelectedActionIdMismatch,
    SelectedActionIdUnknown,
    StaleEnvironmentBinding,
    UnsupportedDeck,
    EnvironmentRandomization,
    NonNaturalTerminal,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RlSessionError {
    pub code: RlSessionErrorCode,
    pub message: String,
}

impl fmt::Display for RlSessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.code, self.message)
    }
}

impl std::error::Error for RlSessionError {}

impl From<RlSessionError> for RlContractError {
    fn from(value: RlSessionError) -> Self {
        RlContractError(value.to_string())
    }
}

#[derive(Debug, Clone)]
struct CurrentDecisionV1 {
    actor: PlayerId,
    physical_decision_id: u64,
    substep_index: u32,
    substep_count: u32,
    observation: ObservationV5,
    candidates: Vec<PolicyLegalActionCandidateV5>,
    environment_revision: u64,
    bound_policy_step_count: u64,
    bound_physical_decision_count: u64,
}

#[derive(Debug, Clone, PartialEq)]
struct FastActorCurrentDecisionV1 {
    actor: PlayerId,
    decision_kind: FastActorDecisionKindV1,
    /// Exact private decision that produced `candidates`. The flat encoder
    /// validates candidate context against this value without rebuilding the
    /// allocating policy-v5 candidate vector.
    origin_decision: PolicyDecisionV5,
    physical_decision_id: u64,
    substep_index: u32,
    substep_count: u32,
    candidates: Vec<CorePolicyActionCandidateV1>,
    environment_revision: u64,
    bound_policy_step_count: u64,
    bound_physical_decision_count: u64,
    /// V1 cache is populated only for sessions created in V1 contract mode.
    flat_action_cache: Option<FlatActionDecisionCacheV1>,
    flat_action_cache_error: Option<FlatActionDecisionSliceErrorV1>,
    /// V2 cache is populated only for sessions created in V2 contract mode.
    flat_action_cache_v2: Option<FlatActionDecisionCacheV2>,
    flat_action_cache_error_v2: Option<FlatActionDecisionSliceErrorV1>,
    /// Complete immutable projection produced while preparing this exact
    /// Liliana native decision. Replaced on advance, restore and sampling.
    liliana_projection_v73: Option<std::sync::Arc<liliana_v73::PreparedProjectionV73>>,
}

#[cfg(feature = "limited-fdn-fixtures")]
pub(crate) struct LimitedClosedListRootV3<'a> {
    actor: PlayerId,
    courtyard: Option<crate::linked_aura_operation_v1::CourtyardSampleV1<'a>>,
    revealed_discard: Option<crate::effect::revealed_discard_sampling_v1::PreparedV1<'a>>,
    slots: [Vec<ObjectId>; 2],
    knowledge: crate::reveal_meaning_v3::RevealKnowledgeV3,
    known_names: Vec<u16>,
    library_minima: Vec<u16>,
    typed_full_pool: bool,
    sampled_history: crate::sampled_history_v1::CustodyV1,
}

#[cfg(feature = "limited-fdn-fixtures")]
impl LimitedClosedListRootV3<'_> {
    pub(crate) fn rebinds_revealed_discard(&self) -> bool {
        self.revealed_discard.is_some()
    }
}

fn flat_player_id_v1(seat: PlayerSeatV1) -> PlayerId {
    match seat {
        PlayerSeatV1::P0 => PlayerId::P0,
        PlayerSeatV1::P1 => PlayerId::P1,
    }
}

fn flat_relative_seat_v1(
    seat: PlayerSeatV1,
    actor: PlayerSeatV1,
) -> Result<u8, FlatActionDecisionSliceErrorV1> {
    if seat == actor {
        Ok(0)
    } else if seat
        == match actor {
            PlayerSeatV1::P0 => PlayerSeatV1::P1,
            PlayerSeatV1::P1 => PlayerSeatV1::P0,
        }
    {
        Ok(1)
    } else {
        Err(FlatActionDecisionSliceErrorV1::ActingPlayerMismatch)
    }
}

fn flat_mana_color_v1(color: ManaColor) -> u8 {
    match color {
        ManaColor::W => 1,
        ManaColor::U => 2,
        ManaColor::B => 3,
        ManaColor::R => 4,
        ManaColor::G => 5,
        ManaColor::C => 6,
    }
}

fn flat_cast_mode_v1(mode: CastMode) -> u8 {
    match mode {
        CastMode::Normal => 1,
        CastMode::Alternative => 2,
    }
}

fn flat_cost_kind_v1(kind: CostKind) -> u8 {
    match kind {
        CostKind::SacrificeLands => 1,
        CostKind::SacrificePermanents => 2,
        CostKind::SacrificeCreatures => 3,
        CostKind::SacrificeArtifacts => 4,
        CostKind::DiscardCards => 5,
        CostKind::ExileFromGraveyard => 6,
        CostKind::TapPermanents => 7,
        CostKind::ReturnPermanentsToHand => 8,
        CostKind::PayLife => 9,
        CostKind::RemoveCounters => 10,
        CostKind::PutCounters => 11,
        CostKind::ChooseCreatureOrRevealCreature => 12,
        CostKind::ExileCraftMaterial => 13,
        CostKind::ExileFromHandV1 => 14,
    }
}

fn flat_optional_cost_choice_v1(choice: OptionalCostChoice) -> u8 {
    match choice {
        OptionalCostChoice::Decline => 1,
        OptionalCostChoice::Discard => 2,
        OptionalCostChoice::SacrificeLand => 3,
        OptionalCostChoice::ReturnPermanent => 4,
    }
}

fn flat_action_kind_id_v1(kind: FlatActionKindV1) -> u8 {
    match kind {
        FlatActionKindV1::Pass => 0,
        FlatActionKindV1::PlayLand => 1,
        FlatActionKindV1::CastSpell => 2,
        FlatActionKindV1::ActivateManaAbility => 3,
        FlatActionKindV1::ActivateAbility => 4,
        FlatActionKindV1::PlotSpell => 5,
        FlatActionKindV1::ChooseTarget => 6,
        FlatActionKindV1::ChooseCostTarget => 7,
        FlatActionKindV1::ChooseCastMode => 8,
        FlatActionKindV1::ChooseKicker => 9,
        FlatActionKindV1::ChooseSpellMode => 10,
        FlatActionKindV1::ChooseEffectOption => 11,
        FlatActionKindV1::ChooseEffectTarget => 12,
        FlatActionKindV1::FinishEffectSelection => 13,
        FlatActionKindV1::ChooseEffectColor => 14,
        FlatActionKindV1::ChooseEffectNumber => 15,
        FlatActionKindV1::ChooseEffectBoolean => 16,
        FlatActionKindV1::FinishTargetSelection => 17,
        FlatActionKindV1::ChooseOptionalCostUse => 18,
        FlatActionKindV1::ChooseOptionalCostWhich => 19,
        FlatActionKindV1::ChooseSpellCopyPayment => 20,
        FlatActionKindV1::ChooseSpellCopyRetarget => 21,
        FlatActionKindV1::ChooseMadnessCast => 22,
        FlatActionKindV1::Discard => 23,
        FlatActionKindV1::ChooseAttackerInclusion => 24,
        FlatActionKindV1::ChooseBlockerInclusion => 25,
        FlatActionKindV1::OrderTriggers => 26,
    }
}

/// Stable accelerator/reference vocabulary. Callers must bind
/// [`FLAT_ACTION_REF_ROLE_MAPPING_VERSION_V1`] rather than relying on Rust
/// discriminant layout.
fn flat_action_ref_role_id_v1(role: FlatActionRefRoleV1) -> u8 {
    match role {
        FlatActionRefRoleV1::Source => 0,
        FlatActionRefRoleV1::Candidate => 1,
        FlatActionRefRoleV1::Card => 2,
        FlatActionRefRoleV1::Attacker => 3,
        FlatActionRefRoleV1::Blocker => 4,
        FlatActionRefRoleV1::TargetObject => 5,
        FlatActionRefRoleV1::Cards => 6,
        FlatActionRefRoleV1::PendingSources => 7,
    }
}

fn flat_decision_kind_id_v1(kind: FastActorDecisionKindV1) -> u8 {
    match kind {
        FastActorDecisionKindV1::Surface => 0,
        FastActorDecisionKindV1::AttackerInclusion => 1,
        FastActorDecisionKindV1::BlockerInclusion => 2,
    }
}

fn flat_zone_v1(zone: Zone) -> u8 {
    match zone {
        Zone::Library => 0,
        Zone::Hand => 1,
        Zone::Battlefield => 2,
        Zone::Graveyard => 3,
        Zone::Stack => 4,
        Zone::Exile => 5,
        Zone::Command => 6,
    }
}

fn flat_action_core_and_refs_v1<F>(
    semantic: &ActionSemanticV1,
    expected_actor: PlayerSeatV1,
    ref_start: u32,
    mut emit_ref: F,
) -> Result<FlatActionCoreV1, FlatActionDecisionSliceErrorV1>
where
    F: FnMut(
        FlatActionRefRoleV1,
        u16,
        u16,
        &CardStableRefV1,
    ) -> Result<(), FlatActionDecisionSliceErrorV1>,
{
    let mut core = FlatActionCoreV1 {
        ref_start,
        ..FlatActionCoreV1::default()
    };
    let mut ref_count = 0_usize;
    let mut push_ref = |role: FlatActionRefRoleV1,
                        order: usize,
                        associated_order: usize,
                        reference: &CardStableRefV1|
     -> Result<(), FlatActionDecisionSliceErrorV1> {
        let order = u16::try_from(order)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let associated_order = u16::try_from(associated_order)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        emit_ref(role, order, associated_order, reference)?;
        ref_count = ref_count
            .checked_add(1)
            .ok_or(FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        Ok(())
    };
    let check_actor = |actor: PlayerSeatV1| {
        if actor == expected_actor {
            Ok(())
        } else {
            Err(FlatActionDecisionSliceErrorV1::ActingPlayerMismatch)
        }
    };
    match semantic {
        ActionSemanticV1::Pass { actor } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::Pass;
        }
        ActionSemanticV1::PlayLand { actor, source } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::PlayLand;
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
        }
        ActionSemanticV1::CastSpell { actor, source } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::CastSpell;
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
        }
        ActionSemanticV1::ActivateManaAbility {
            actor,
            source,
            mana_choice,
            cost_target,
        } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::ActivateManaAbility;
            core.mana_choice = mana_choice.map(flat_mana_color_v1).unwrap_or(0);
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
            if let Some(cost_target) = cost_target {
                push_ref(FlatActionRefRoleV1::Candidate, 0, 0, cost_target)?;
            }
        }
        ActionSemanticV1::TurnFaceUp { actor, source } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::ActivateAbility;
            core.ability_index = 255;
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
        }
        ActionSemanticV1::ActivateAbility {
            actor,
            source,
            ability_index,
            granted_ability,
        } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::ActivateAbility;
            core.ability_index = *ability_index;
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
            if let Some((donor, local)) = granted_ability.as_ref() {
                core.number = i32::from(*local);
                push_ref(FlatActionRefRoleV1::Card, 0, 0, donor)?;
            }
        }
        ActionSemanticV1::PlotSpell { actor, source } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::PlotSpell;
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
        }
        ActionSemanticV1::ChooseTarget {
            actor,
            source,
            remaining,
            target,
        } => {
            check_actor(*actor)?;
            if *remaining == 0 {
                return Err(FlatActionDecisionSliceErrorV1::InvalidActionRange);
            }
            core.kind = FlatActionKindV1::ChooseTarget;
            core.remaining = *remaining;
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
            match target {
                TargetRefV1::StackItem { .. } => {
                    return Err(FlatActionDecisionSliceErrorV1::InvalidActionRange)
                }
                TargetRefV1::Player { player } => {
                    core.target_kind = 1;
                    core.target_player = flat_relative_seat_v1(*player, expected_actor)? + 1;
                }
                TargetRefV1::Object { object } => {
                    core.target_kind = 2;
                    push_ref(FlatActionRefRoleV1::TargetObject, 0, 0, object)?;
                }
            }
        }
        ActionSemanticV1::ChooseCostTarget {
            actor,
            source,
            cost_kind,
            remaining,
            candidate,
        } => {
            check_actor(*actor)?;
            if *remaining == 0 {
                return Err(FlatActionDecisionSliceErrorV1::InvalidActionRange);
            }
            core.kind = FlatActionKindV1::ChooseCostTarget;
            core.cost_kind = flat_cost_kind_v1(*cost_kind);
            core.remaining = *remaining;
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
            push_ref(FlatActionRefRoleV1::Candidate, 0, 0, candidate)?;
        }
        ActionSemanticV1::ChooseCastMode {
            actor,
            source,
            mode,
        } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::ChooseCastMode;
            core.cast_mode = flat_cast_mode_v1(*mode);
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
        }
        ActionSemanticV1::ChooseKicker { actor, source, pay } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::ChooseKicker;
            if *pay {
                core.flags |= FLAT_ACTION_FLAG_PAY_V1;
            }
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
        }
        ActionSemanticV1::ChooseSpellMode {
            actor,
            source,
            mode_index,
            mode_count,
        } => {
            check_actor(*actor)?;
            if *mode_count == 0 || *mode_index >= *mode_count {
                return Err(FlatActionDecisionSliceErrorV1::InvalidActionRange);
            }
            core.kind = FlatActionKindV1::ChooseSpellMode;
            core.mode_index = *mode_index;
            core.mode_count = *mode_count;
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
        }
        ActionSemanticV1::ChooseEffectOption {
            actor,
            source,
            option_index,
            option_count,
        } => {
            check_actor(*actor)?;
            if *option_count < 2 || *option_index >= *option_count {
                return Err(FlatActionDecisionSliceErrorV1::InvalidActionRange);
            }
            core.kind = FlatActionKindV1::ChooseEffectOption;
            core.option_index = *option_index;
            core.option_count = *option_count;
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
        }
        ActionSemanticV1::ChooseEffectTarget {
            actor,
            source,
            target,
            selected_count,
            min_targets,
            max_targets,
        } => {
            check_actor(*actor)?;
            if *min_targets > *max_targets || *selected_count >= *max_targets {
                return Err(FlatActionDecisionSliceErrorV1::InvalidActionRange);
            }
            core.kind = FlatActionKindV1::ChooseEffectTarget;
            core.selected_count = *selected_count;
            core.min_targets = *min_targets;
            core.max_targets = *max_targets;
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
            match target {
                TargetRefV1::StackItem { .. } => {
                    return Err(FlatActionDecisionSliceErrorV1::InvalidActionRange)
                }
                TargetRefV1::Player { player } => {
                    core.target_kind = 1;
                    core.target_player = flat_relative_seat_v1(*player, expected_actor)? + 1;
                }
                TargetRefV1::Object { object } => {
                    core.target_kind = 2;
                    push_ref(FlatActionRefRoleV1::TargetObject, 0, 0, object)?;
                }
            }
        }
        ActionSemanticV1::FinishEffectSelection {
            actor,
            source,
            selected_count,
        } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::FinishEffectSelection;
            core.selected_count = *selected_count;
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
        }
        ActionSemanticV1::ChooseEffectColor {
            actor,
            source,
            color,
        } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::ChooseEffectColor;
            core.color = flat_mana_color_v1(*color);
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
        }
        ActionSemanticV1::ChooseEffectNumber {
            actor,
            source,
            number,
            minimum,
            maximum,
        } => {
            check_actor(*actor)?;
            if *minimum > *maximum || *number < *minimum || *number > *maximum {
                return Err(FlatActionDecisionSliceErrorV1::InvalidActionRange);
            }
            core.kind = FlatActionKindV1::ChooseEffectNumber;
            core.number = *number;
            core.minimum = *minimum;
            core.maximum = *maximum;
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
        }
        ActionSemanticV1::ChooseEffectBoolean {
            actor,
            source,
            value,
        } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::ChooseEffectBoolean;
            if *value {
                core.flags |= FLAT_ACTION_FLAG_VALUE_V1;
            }
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
        }
        ActionSemanticV1::FinishTargetSelection {
            actor,
            source,
            selected_count,
        } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::FinishTargetSelection;
            core.selected_count = *selected_count;
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
        }
        ActionSemanticV1::ChooseOptionalCostUse { actor, use_cost } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::ChooseOptionalCostUse;
            if *use_cost {
                core.flags |= FLAT_ACTION_FLAG_USE_COST_V1;
            }
        }
        ActionSemanticV1::ChooseOptionalCostWhich { actor, choice } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::ChooseOptionalCostWhich;
            core.optional_cost_choice = flat_optional_cost_choice_v1(*choice);
        }
        ActionSemanticV1::ChooseSpellCopyPayment { actor, source, pay } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::ChooseSpellCopyPayment;
            if *pay {
                core.flags |= FLAT_ACTION_FLAG_PAY_V1;
            }
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
        }
        ActionSemanticV1::ChooseSpellCopyRetarget {
            actor,
            source,
            change_target,
        } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::ChooseSpellCopyRetarget;
            if *change_target {
                core.flags |= FLAT_ACTION_FLAG_CHANGE_TARGET_V1;
            }
            push_ref(FlatActionRefRoleV1::Source, 0, 0, source)?;
        }
        ActionSemanticV1::ChooseMadnessCast {
            actor,
            card,
            cast_it,
        } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::ChooseMadnessCast;
            if *cast_it {
                core.flags |= FLAT_ACTION_FLAG_CAST_IT_V1;
            }
            push_ref(FlatActionRefRoleV1::Card, 0, 0, card)?;
        }
        ActionSemanticV1::Discard { actor, cards } => {
            check_actor(*actor)?;
            if cards.len() != 1 {
                return Err(FlatActionDecisionSliceErrorV1::InvalidActionRange);
            }
            core.kind = FlatActionKindV1::Discard;
            for (index, card) in cards.iter().enumerate() {
                push_ref(FlatActionRefRoleV1::Cards, index, 0, card)?;
            }
        }
        ActionSemanticV1::ChooseAttackerInclusion {
            actor,
            attacker,
            include,
        } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::ChooseAttackerInclusion;
            if *include {
                core.flags |= FLAT_ACTION_FLAG_INCLUDE_V1;
            }
            push_ref(FlatActionRefRoleV1::Attacker, 0, 0, attacker)?;
        }
        ActionSemanticV1::ChooseBlockerInclusion {
            actor,
            attacker,
            blocker,
            include,
        } => {
            check_actor(*actor)?;
            core.kind = FlatActionKindV1::ChooseBlockerInclusion;
            if *include {
                core.flags |= FLAT_ACTION_FLAG_INCLUDE_V1;
            }
            push_ref(FlatActionRefRoleV1::Attacker, 0, 0, attacker)?;
            push_ref(FlatActionRefRoleV1::Blocker, 0, 0, blocker)?;
        }
        ActionSemanticV1::OrderTriggers {
            actor,
            pending_sources,
            order,
        } => {
            check_actor(*actor)?;
            let count = pending_sources.len();
            if count == 0 || count > FLAT_ACTION_MAX_TRIGGER_ORDER_REFS_V1 || order.len() != count {
                return Err(FlatActionDecisionSliceErrorV1::InvalidTriggerOrder);
            }
            let mut seen = 0_u8;
            for &position in order {
                if position >= count {
                    return Err(FlatActionDecisionSliceErrorV1::InvalidTriggerOrder);
                }
                let bit = 1_u8 << position;
                if seen & bit != 0 {
                    return Err(FlatActionDecisionSliceErrorV1::InvalidTriggerOrder);
                }
                seen |= bit;
            }
            if seen != ((1_u16 << count) - 1) as u8 {
                return Err(FlatActionDecisionSliceErrorV1::InvalidTriggerOrder);
            }
            core.kind = FlatActionKindV1::OrderTriggers;
            for (index, source) in pending_sources.iter().enumerate() {
                push_ref(
                    FlatActionRefRoleV1::PendingSources,
                    index,
                    order[index],
                    source,
                )?;
            }
        }
        ActionSemanticV1::DeclareAttackers { .. }
        | ActionSemanticV1::DeclareBlockersForAttacker { .. }
        | ActionSemanticV1::Ambiguous { .. }
        | ActionSemanticV1::ChooseCombatDamageRange { .. } => {
            return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic);
        }
        ActionSemanticV1::ChooseLegendPermanent { .. }
        | ActionSemanticV1::ChooseLondonMulligan { .. }
        | ActionSemanticV1::ChooseLondonBottom { .. }
        | ActionSemanticV1::ChooseAttackTarget { .. }
        | ActionSemanticV1::ChooseEntryColorV36 { .. }
        | ActionSemanticV1::ChooseEntryCreatureTypeV60 { .. }
        | ActionSemanticV1::ChooseDivineKickerV44 { .. }
        | ActionSemanticV1::ChooseDivineTargetV44 { .. }
        | ActionSemanticV1::ChooseFullRangeCastXValueV59 { .. }
        | ActionSemanticV1::ActivateManaAbilityWithTwoCostTargetsV1 { .. }
        | ActionSemanticV1::FinishDivineTargetsV44 { .. }
        | ActionSemanticV1::ChooseMeddlingMageNameV1 { .. }
        | ActionSemanticV1::ChooseTextColorWordV1 { .. } => {
            return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic);
        }
        #[cfg(feature = "limited-fdn-fixtures")]
        ActionSemanticV1::ChooseTriggerOrderNext { .. } => {
            return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic);
        }
    }
    core.ref_len = u16::try_from(ref_count)
        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    Ok(core)
}

fn flat_stack_action_object_ordinal_v1(
    state: &crate::state::GameState,
    object_id: ObjectId,
    controller: PlayerId,
) -> Result<usize, FlatActionDecisionSliceErrorV1> {
    let mut stack_ordinal = None;
    for (ordinal, item) in state.stack.iter().enumerate() {
        if item.source == object_id && stack_ordinal.replace(ordinal).is_some() {
            return Err(FlatActionDecisionSliceErrorV1::InvalidActionReference);
        }
    }

    let mut detached_matches = 0_u8;
    let mut validate_detached =
        |source: ObjectId, player: PlayerId, spell_resume: Option<(ObjectId, Zone)>| {
            let resume_source = spell_resume.map(|(resume_source, _)| resume_source);
            if source != object_id && resume_source != Some(object_id) {
                return Ok(());
            }
            if source != object_id
                || player != controller
                || !matches!(
                    spell_resume,
                    Some((resume_source, Zone::Graveyard | Zone::Exile))
                        if resume_source == object_id
                )
            {
                return Err(FlatActionDecisionSliceErrorV1::InvalidActionReference);
            }
            detached_matches = detached_matches
                .checked_add(1)
                .ok_or(FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
            Ok(())
        };
    if let Some(pending) = &state.engine.pending_optional_cost {
        validate_detached(pending.source, pending.player, pending.spell_resume)?;
    }
    if let Some(pending) = &state.engine.pending_optional_cost_sacrifice {
        validate_detached(pending.source, pending.player, pending.spell_resume)?;
    }

    match (stack_ordinal, detached_matches) {
        (Some(ordinal), 0) => Ok(ordinal),
        // 608.2: a spell whose optional cost suspends its resolution stays
        // on the stack, as its top item, until the deferred zone change.
        (Some(ordinal), 1) if ordinal + 1 == state.stack.len() => Ok(ordinal),
        (None, 1) => {
            let appears_in_an_ordinary_zone =
                [PlayerId::P0, PlayerId::P1].into_iter().any(|player| {
                    let zones = &state.players[player.index()];
                    zones.library.contains(&object_id)
                        || zones.hand.contains(&object_id)
                        || zones.battlefield.contains(&object_id)
                        || zones.graveyard.contains(&object_id)
                }) || state.exile.contains(&object_id)
                    || state.command.contains(&object_id);
            if appears_in_an_ordinary_zone {
                return Err(FlatActionDecisionSliceErrorV1::InvalidActionReference);
            }
            // A resolving spell is popped from the top before its optional
            // cost suspends resolution. Its prior canonical stack ordinal is
            // therefore exactly the remaining stack length.
            Ok(state.stack.len())
        }
        _ => Err(FlatActionDecisionSliceErrorV1::InvalidActionReference),
    }
}

#[derive(Debug, Clone, Copy)]
struct FlatVisibleActionObjectComponentsV1 {
    card_db_id: u16,
    group: FlatActionObjectGroupV1,
    actor_visible_ordinal: usize,
    owner_relative: u8,
    controller_relative: u8,
    zone: u8,
    zone_change_count: u32,
}

/// The next three items mirror `flat_policy_v2.rs`'s
/// `canonical_known_hand_cards` (and the two key helpers it composes,
/// `canonical_json_u16_lexical_key` and
/// `canonical_relative_player_string_order`) exactly, so a
/// `KnownOpponentHand` action ordinal computed here always lands on the
/// same row `register_objects` (`flat_policy_v2.rs`) assigns it. Any
/// change to `canonical_known_hand_cards`'s sort key or tie-breaking in
/// `flat_policy_v2.rs` must be mirrored here too, or this module's
/// ordinals will silently drift from the registry's and reintroduce the
/// `InvalidReference` failure `known_opponent_hand_canonical_ordinal_v1`
/// fixes.
///
/// Same lexical key `canonical_json_u16_lexical_key` (`flat_policy_v2.rs`)
/// uses to sort known-hand rows by `card_db_id` as canonical JSON would
/// compare their decimal strings: a shorter number sorts before a longer
/// one sharing its leading digits, because the unused trailing bytes stay
/// zero (below any ASCII digit).
fn canonical_json_u16_lexical_key_v1(value: u16) -> [u8; 5] {
    let mut reversed = [0_u8; 5];
    let mut value = value;
    let mut length = 0;
    loop {
        reversed[length] = b'0' + u8::try_from(value % 10).expect("one decimal digit fits u8");
        length += 1;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    let mut lexical = [0_u8; 5];
    for index in 0..length {
        lexical[index] = reversed[length - index - 1];
    }
    lexical
}

/// Mirrors `canonical_relative_player_string_order` (`flat_policy_v2.rs`):
/// canonical JSON string order places "opponent" before "self".
fn canonical_relative_seat_order_v1(seat: PlayerId, actor: PlayerId) -> u8 {
    u8::from(seat == actor)
}

/// The known-hand canonical position of `target` (arena id `target`, exact
/// incarnation `target_zone_change_count`) in `owner`'s hand as `actor`
/// knows it. `state.hand_knowledge` entries are kept in ascending
/// `ObjectId` (arena id) order, not reveal order: `state.rs`'s
/// `reveal_hand_card` and `transfer_library_knowledge_to_hand` both push
/// the new entry then `entries.sort_by_key(|entry| entry.object)`.
/// Register_objects (`flat_policy_v2.rs`) does not register each row at
/// that raw arena-id position: it first runs the whole group through
/// `canonical_known_hand_cards`, which sorts by (card_db_id lexical,
/// controller, owner, zone) instead, a key that can diverge from arena-id
/// order whenever a lower-arena-id card happens to have a higher
/// card_db_id than a higher-arena-id one. An action referencing one of
/// these cards must land on that same canonical position, or
/// `validate_cached_tables` (`flat_policy_v2.rs`) cannot find a registry
/// row at the position the action actually reports and fails closed with
/// `InvalidReference` even though the card is genuinely known. Ties
/// (matching keys) keep `hand_knowledge`'s original arena-id order, by a
/// stable sort, exactly as `canonical_known_hand_cards` does over
/// `observation.known_hand_cards`, which preserves that same raw order.
fn known_opponent_hand_canonical_ordinal_v1(
    state: &crate::state::GameState,
    actor: PlayerId,
    owner: PlayerId,
    target: ObjectId,
    target_zone_change_count: u32,
) -> Option<usize> {
    let entries = &state.hand_knowledge[actor.index()][owner.index()];
    let mut keyed: Vec<([u8; 5], u8, u8, u8, ObjectId, u32)> = Vec::with_capacity(entries.len());
    for entry in entries {
        let object = state.objects.try_get(entry.object)?;
        keyed.push((
            canonical_json_u16_lexical_key_v1(object.card_def),
            canonical_relative_seat_order_v1(object.controller, actor),
            canonical_relative_seat_order_v1(object.owner, actor),
            match object.zone {
                Zone::Battlefield => 0,
                Zone::Command => 1,
                Zone::Exile => 2,
                Zone::Graveyard => 3,
                Zone::Hand => 4,
                Zone::Library => 5,
                Zone::Stack => 6,
            },
            entry.object,
            entry.zone_change_count,
        ));
    }
    // Re-sorted from scratch on every call rather than cached per decision
    // build: the cost is O(hand size * log(hand size)) and hand size is a
    // single player's revealed-hand count, so this stays cheap without the
    // extra bookkeeping a per-(actor, owner) cache would add.
    keyed.sort_by_key(|&(a, b, c, d, _, _)| (a, b, c, d));
    keyed
        .iter()
        .position(|&(_, _, _, _, id, zcc)| id == target && zcc == target_zone_change_count)
}

/// Frozen V3 action-object lookup. Permanent fail-closed V3 residuals left
/// untouched per the V3 fork-not-mutate discipline (#674): hidden
/// `OrderTriggers` / `ChooseTriggerMode` sources fail with
/// `HiddenActionReference`, and ceased-token pending-trigger sources fail
/// with `InvalidActionReference` (`pending_trigger_frozen_source_components_v1`
/// only covers hidden library `ChooseTargets` on `pending_triggers[0]`). V4
/// resolves all of those through `flat_action_v4`.
fn flat_visible_action_object_components_v1(
    state: &crate::state::GameState,
    actor: PlayerId,
    reference: &CardStableRefV1,
) -> Result<FlatVisibleActionObjectComponentsV1, FlatActionDecisionSliceErrorV1> {
    let object_id = ObjectId(reference.arena_id);
    let object = state
        .objects
        .try_get(object_id)
        .ok_or(FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
    let owner: PlayerSeatV1 = object.owner.into();
    let controller: PlayerSeatV1 = object.controller.into();
    if crate::rl::projected_card_def(state, object_id, object.zone_change_count)
        != reference.card_db_id
        || owner != reference.owner
        || controller != reference.controller
        || object.zone != reference.zone
        || object.zone_change_count != reference.zone_change_count
    {
        return Err(FlatActionDecisionSliceErrorV1::InvalidActionReference);
    }
    let position = |objects: &[ObjectId]| objects.iter().position(|&id| id == object_id);
    let (group, ordinal) = match object.zone {
        Zone::Hand if object.owner == actor => (
            FlatActionObjectGroupV1::SelfHand,
            position(&state.players[actor.index()].hand)
                .ok_or(FlatActionDecisionSliceErrorV1::InvalidActionReference)?,
        ),
        Zone::Hand => {
            if position(&state.players[object.owner.index()].hand).is_none() {
                return Err(FlatActionDecisionSliceErrorV1::InvalidActionReference);
            }
            let ordinal = known_opponent_hand_canonical_ordinal_v1(
                state,
                actor,
                object.owner,
                object_id,
                object.zone_change_count,
            )
            .ok_or(FlatActionDecisionSliceErrorV1::HiddenActionReference)?;
            (FlatActionObjectGroupV1::KnownOpponentHand, ordinal)
        }
        Zone::Battlefield => {
            let ordinal = position(&state.players[object.controller.index()].battlefield)
                .ok_or(FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
            (
                if object.controller == actor {
                    FlatActionObjectGroupV1::SelfBattlefield
                } else {
                    FlatActionObjectGroupV1::OpponentBattlefield
                },
                ordinal,
            )
        }
        Zone::Graveyard => {
            let ordinal = position(&state.players[object.owner.index()].graveyard)
                .ok_or(FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
            (
                if object.owner == actor {
                    FlatActionObjectGroupV1::SelfGraveyard
                } else {
                    FlatActionObjectGroupV1::OpponentGraveyard
                },
                ordinal,
            )
        }
        Zone::Exile => (
            FlatActionObjectGroupV1::Exile,
            position(&state.exile).ok_or(FlatActionDecisionSliceErrorV1::InvalidActionReference)?,
        ),
        Zone::Stack => (
            FlatActionObjectGroupV1::Stack,
            flat_stack_action_object_ordinal_v1(state, object_id, object.controller)?,
        ),
        Zone::Command => (
            FlatActionObjectGroupV1::Command,
            position(&state.command)
                .ok_or(FlatActionDecisionSliceErrorV1::InvalidActionReference)?,
        ),
        Zone::Library => {
            let knowledge = state.library_knowledge[actor.index()][object.owner.index()]
                .iter()
                .find(|entry| {
                    entry.object == object_id && entry.zone_change_count == object.zone_change_count
                });
            let Some(knowledge) = knowledge else {
                if let Some(components) =
                    pending_trigger_frozen_source_components_v1(state, actor, object_id)?
                {
                    return Ok(components);
                }
                return Err(FlatActionDecisionSliceErrorV1::HiddenActionReference);
            };
            let library_position = usize::try_from(knowledge.position)
                .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
            if state.players[object.owner.index()]
                .library
                .get(library_position)
                != Some(&object_id)
            {
                return Err(FlatActionDecisionSliceErrorV1::InvalidActionReference);
            }
            (
                if object.owner == actor {
                    FlatActionObjectGroupV1::KnownSelfLibrary
                } else {
                    FlatActionObjectGroupV1::KnownOpponentLibrary
                },
                library_position,
            )
        }
    };
    Ok(FlatVisibleActionObjectComponentsV1 {
        card_db_id: object.card_def,
        group,
        actor_visible_ordinal: ordinal,
        owner_relative: flat_relative_seat_v1(owner, actor.into())?,
        controller_relative: flat_relative_seat_v1(controller, actor.into())?,
        zone: flat_zone_v1(object.zone),
        zone_change_count: object.zone_change_count,
    })
}

/// `Zone::Library` fallback for an action reference whose object is a
/// pending trigger's source that has since moved into its owner's library
/// (`EffectOp::ShuffleTriggerSourceIntoOwnersLibrary`, `effect.rs`) without
/// ever being revealed to `actor` -- `library_knowledge` has no entry for
/// it, so the ordinary known-library lookup above cannot place it.
///
/// Rather than raise `HiddenActionReference`, describe the object by the
/// exact public incarnation `PendingTrigger::source_contract` (`trigger.rs`)
/// froze when the trigger was queued, reusing the existing
/// `HistoricalPublicSource` group (never a new discriminant): this is the
/// same "last known public identity" the observation side already reports
/// for this case (`rl.rs`'s `PendingTriggerSemanticV2`, via
/// `visible_card_ref`, reports `source: null` rather than the live hidden
/// position -- this function mirrors that treatment on the action side
/// instead of leaving it unencodable). No live library position or index
/// is ever read here.
///
/// `trigger::pending_trigger_choose_targets_gate_v1` is the single shared
/// gate: it is also consulted, independently, by
/// `flat_policy_v2.rs`'s `append_pending_trigger_frozen_source_authority_v3`
/// (layer B), which registers the matching scoring-registry row this
/// action object reconciles against. Both layers therefore agree on
/// whether the gate is open and on the exact ordinal without either side
/// re-deriving the other's logic.
///
/// Returns `Ok(None)` -- not an error -- when the gate is closed (the
/// current decision is not a `ChooseTargets` for `pending_triggers[0]`) or
/// `object_id` is not that trigger's own source; the caller then keeps the
/// ordinary `HiddenActionReference` outcome.
fn pending_trigger_frozen_source_components_v1(
    state: &crate::state::GameState,
    actor: PlayerId,
    object_id: ObjectId,
) -> Result<Option<FlatVisibleActionObjectComponentsV1>, FlatActionDecisionSliceErrorV1> {
    let Some((source, contract, ordinal)) =
        crate::trigger::pending_trigger_choose_targets_gate_v1(state)
    else {
        return Ok(None);
    };
    if source != object_id {
        return Ok(None);
    }
    Ok(Some(FlatVisibleActionObjectComponentsV1 {
        card_db_id: contract.card_def,
        group: FlatActionObjectGroupV1::HistoricalPublicSource,
        actor_visible_ordinal: usize::try_from(ordinal)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?,
        owner_relative: flat_relative_seat_v1(contract.owner.into(), actor.into())?,
        controller_relative: flat_relative_seat_v1(contract.controller.into(), actor.into())?,
        zone: flat_zone_v1(contract.zone),
        zone_change_count: contract.zone_change_count,
    }))
}

fn flat_card_token_v1(card_db_id: u16) -> Result<u16, FlatActionDecisionSliceErrorV1> {
    card_db_id
        .checked_add(1)
        .ok_or(FlatActionDecisionSliceErrorV1::CheckedIntegerRange)
}

fn flat_card_token_v2(card_db_id: u16) -> u32 {
    u32::from(card_db_id) + 1
}

fn flat_visible_action_object_v1(
    state: &crate::state::GameState,
    actor: PlayerId,
    reference: &CardStableRefV1,
) -> Result<FlatActionObjectV1, FlatActionDecisionSliceErrorV1> {
    let fields = flat_visible_action_object_components_v1(state, actor, reference)?;
    Ok(FlatActionObjectV1 {
        card_token: flat_card_token_v1(fields.card_db_id)?,
        group: fields.group,
        actor_visible_ordinal: u16::try_from(fields.actor_visible_ordinal)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?,
        owner_relative: fields.owner_relative,
        controller_relative: fields.controller_relative,
        zone: fields.zone,
        zone_change_count: fields.zone_change_count,
    })
}

fn flat_visible_action_object_v2(
    state: &crate::state::GameState,
    actor: PlayerId,
    reference: &CardStableRefV1,
) -> Result<FlatActionObjectV2, FlatActionDecisionSliceErrorV1> {
    let fields = flat_visible_action_object_components_v1(state, actor, reference)?;
    Ok(FlatActionObjectV2 {
        card_token: flat_card_token_v2(fields.card_db_id),
        group: fields.group,
        actor_visible_ordinal: u16::try_from(fields.actor_visible_ordinal)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?,
        owner_relative: fields.owner_relative,
        controller_relative: fields.controller_relative,
        zone: fields.zone,
        zone_change_count: fields.zone_change_count,
    })
}

pub(crate) fn flat_pending_hand_action_object_v2(
    source: &CardStableRefV1,
    actor: PlayerSeatV1,
) -> Result<FlatActionObjectV2, FlatActionDecisionSliceErrorV1> {
    Ok(FlatActionObjectV2 {
        card_token: flat_card_token_v2(source.card_db_id),
        group: FlatActionObjectGroupV1::HistoricalPublicSource,
        actor_visible_ordinal: 0,
        owner_relative: flat_relative_seat_v1(source.owner, actor)?,
        controller_relative: flat_relative_seat_v1(source.controller, actor)?,
        zone: flat_zone_v1(source.zone),
        zone_change_count: 0,
    })
}

fn flat_action_object_with_pending_hand_source_v2(
    state: &crate::state::GameState,
    actor: PlayerId,
    role: FlatActionRefRoleV1,
    reference: &CardStableRefV1,
    pending_source: Option<&CardStableRefV1>,
) -> Result<FlatActionObjectV2, FlatActionDecisionSliceErrorV1> {
    if role == FlatActionRefRoleV1::Source {
        if let Some(source) = pending_source.filter(|source| source.arena_id == reference.arena_id)
        {
            return flat_pending_hand_action_object_v2(source, actor.into());
        }
    }
    flat_visible_action_object_v2(state, actor, reference)
}

#[cfg(test)]
fn flat_current_ref_for_object_v1(
    current: &FastActorCurrentDecisionV1,
    state: &crate::state::GameState,
    object_id: ObjectId,
) -> Result<Option<FlatActionObjectV1>, FlatActionDecisionSliceErrorV1> {
    let actor: PlayerSeatV1 = current.actor.into();
    let mut found = None;
    for candidate in &current.candidates {
        flat_action_core_and_refs_v1(&candidate.semantic, actor, 0, |_, _, _, reference| {
            if reference.arena_id == object_id.0 && found.is_none() {
                found = Some(flat_visible_action_object_v1(
                    state,
                    current.actor,
                    reference,
                )?);
            }
            Ok(())
        })?;
        if found.is_some() {
            break;
        }
    }
    Ok(found)
}

fn flat_validate_controller_zone_v1(
    state: &crate::state::GameState,
    acting_player: PlayerId,
    reference: &CardStableRefV1,
    expected_controller: PlayerId,
    expected_zone: Zone,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    flat_visible_action_object_v1(state, acting_player, reference)?;
    let object = state
        .objects
        .try_get(ObjectId(reference.arena_id))
        .ok_or(FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
    if object.controller != expected_controller || object.zone != expected_zone {
        return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation);
    }
    Ok(())
}

fn flat_validate_owner_controller_zone_v1(
    state: &crate::state::GameState,
    acting_player: PlayerId,
    reference: &CardStableRefV1,
    expected_owner: PlayerId,
    expected_controller: PlayerId,
    expected_zone: Zone,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    flat_validate_controller_zone_v1(
        state,
        acting_player,
        reference,
        expected_controller,
        expected_zone,
    )?;
    let object = state
        .objects
        .try_get(ObjectId(reference.arena_id))
        .ok_or(FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
    if object.owner != expected_owner {
        return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation);
    }
    Ok(())
}

fn flat_validate_current_decision_relations_v1(
    current: &FastActorCurrentDecisionV1,
    state: &crate::state::GameState,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    if current.substep_count == 0 || current.substep_index >= current.substep_count {
        return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation);
    }
    let actor: PlayerSeatV1 = current.actor.into();
    if matches!(
        current.origin_decision,
        PolicyDecisionV5::AttackerTarget { .. } | PolicyDecisionV5::BlockerTarget { .. }
    ) {
        // XMage combat: one row per offered option of the current unit (its
        // exact menu is the origin check's); here, whose objects they name.
        return flat_validate_xmage_combat_relations_v1(current, state);
    }
    match current.decision_kind {
        FastActorDecisionKindV1::Surface => {
            if current.substep_index != 0
                || current.substep_count != 1
                || current.candidates.iter().any(|candidate| {
                    matches!(
                        candidate.semantic,
                        ActionSemanticV1::ChooseAttackerInclusion { .. }
                            | ActionSemanticV1::ChooseBlockerInclusion { .. }
                    )
                })
            {
                return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation);
            }
        }
        FastActorDecisionKindV1::AttackerInclusion => {
            let [first, second] = current.candidates.as_slice() else {
                return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation);
            };
            let (
                ActionSemanticV1::ChooseAttackerInclusion {
                    actor: first_actor,
                    attacker: first_attacker,
                    include: false,
                },
                ActionSemanticV1::ChooseAttackerInclusion {
                    actor: second_actor,
                    attacker: second_attacker,
                    include: true,
                },
            ) = (&first.semantic, &second.semantic)
            else {
                return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation);
            };
            if *first_actor != actor || *second_actor != actor || first_attacker != second_attacker
            {
                return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation);
            }
            flat_validate_controller_zone_v1(
                state,
                current.actor,
                first_attacker,
                current.actor,
                Zone::Battlefield,
            )?;
        }
        FastActorDecisionKindV1::BlockerInclusion => {
            let [first, second] = current.candidates.as_slice() else {
                return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation);
            };
            let (
                ActionSemanticV1::ChooseBlockerInclusion {
                    actor: first_actor,
                    attacker: first_attacker,
                    blocker: first_blocker,
                    include: false,
                },
                ActionSemanticV1::ChooseBlockerInclusion {
                    actor: second_actor,
                    attacker: second_attacker,
                    blocker: second_blocker,
                    include: true,
                },
            ) = (&first.semantic, &second.semantic)
            else {
                return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation);
            };
            if *first_actor != actor
                || *second_actor != actor
                || first_attacker != second_attacker
                || first_blocker != second_blocker
            {
                return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation);
            }
            flat_validate_controller_zone_v1(
                state,
                current.actor,
                first_attacker,
                current.actor.opponent(),
                Zone::Battlefield,
            )?;
            flat_validate_controller_zone_v1(
                state,
                current.actor,
                first_blocker,
                current.actor,
                Zone::Battlefield,
            )?;
        }
    }

    for candidate in &current.candidates {
        match &candidate.semantic {
            ActionSemanticV1::ActivateManaAbility {
                source,
                cost_target,
                ..
            } => {
                flat_validate_controller_zone_v1(
                    state,
                    current.actor,
                    source,
                    current.actor,
                    Zone::Battlefield,
                )?;
                if let Some(cost_target) = cost_target {
                    flat_validate_controller_zone_v1(
                        state,
                        current.actor,
                        cost_target,
                        current.actor,
                        Zone::Battlefield,
                    )?;
                }
            }
            ActionSemanticV1::TurnFaceUp { source, .. } => {
                flat_validate_controller_zone_v1(
                    state,
                    current.actor,
                    source,
                    current.actor,
                    Zone::Battlefield,
                )?;
            }
            ActionSemanticV1::ActivateAbility {
                source,
                ability_index,
                ..
            } => {
                let object = state
                    .objects
                    .try_get(ObjectId(source.arena_id))
                    .ok_or(FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
                let definition = crate::card_def::CARD_DEFS
                    .get(object.card_def as usize)
                    .ok_or(FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
                let activation_zone = if let Some(ability) =
                    definition.activated_abilities.get(*ability_index as usize)
                {
                    ability.activation_zone
                } else if let Some(ability) = crate::engine::resolved_activated_ability(
                    object.card_def,
                    *ability_index,
                    state,
                    ObjectId(source.arena_id),
                ) {
                    // Ordinary Equipment and Fishing Pole grants have distinct slots.
                    // Resolve the exact current grant; the origin check below
                    // still requires that actual ordered engine offer.
                    ability.activation_zone
                } else {
                    return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation);
                };
                flat_validate_controller_zone_v1(
                    state,
                    current.actor,
                    source,
                    current.actor,
                    activation_zone,
                )?;
            }
            ActionSemanticV1::PlotSpell { source, .. } => {
                flat_validate_owner_controller_zone_v1(
                    state,
                    current.actor,
                    source,
                    current.actor,
                    current.actor,
                    Zone::Hand,
                )?;
            }
            ActionSemanticV1::Discard { cards, .. } => {
                for card in cards {
                    flat_validate_owner_controller_zone_v1(
                        state,
                        current.actor,
                        card,
                        current.actor,
                        current.actor,
                        Zone::Hand,
                    )?;
                }
            }
            ActionSemanticV1::ChooseMadnessCast { card, .. } => {
                flat_validate_owner_controller_zone_v1(
                    state,
                    current.actor,
                    card,
                    current.actor,
                    current.actor,
                    Zone::Exile,
                )?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// An XMage combat decision's rows name the actor's attacker or blocker on
/// the battlefield, and an opposing attacker or the attacked defender.
fn flat_validate_xmage_combat_relations_v1(
    current: &FastActorCurrentDecisionV1,
    state: &crate::state::GameState,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    let own = |reference| {
        flat_validate_controller_zone_v1(
            state,
            current.actor,
            reference,
            current.actor,
            Zone::Battlefield,
        )
    };
    let opposing = |reference| {
        flat_validate_controller_zone_v1(
            state,
            current.actor,
            reference,
            current.actor.opponent(),
            Zone::Battlefield,
        )
    };
    for candidate in &current.candidates {
        match (&current.decision_kind, &candidate.semantic) {
            (
                FastActorDecisionKindV1::AttackerInclusion,
                ActionSemanticV1::ChooseAttackerInclusion { attacker, .. }
                | ActionSemanticV1::ChooseAttackTarget { attacker, .. },
            ) => own(attacker)?,
            (
                FastActorDecisionKindV1::BlockerInclusion,
                ActionSemanticV1::ChooseBlockerInclusion {
                    attacker,
                    blocker,
                    include,
                    ..
                },
            ) => {
                own(blocker)?;
                // No block names the blocker in the attacker slot.
                if *include {
                    opposing(attacker)?;
                } else if attacker != blocker {
                    return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation);
                }
            }
            _ => return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation),
        }
    }
    Ok(())
}

fn flat_target_matches_v1(reference: &TargetRefV1, target: Target) -> bool {
    match (reference, target) {
        (TargetRefV1::Player { player }, Target::Player(actual)) => {
            flat_player_id_v1(*player) == actual
        }
        (TargetRefV1::Object { object }, Target::Object(actual)) => {
            ObjectId(object.arena_id) == actual
        }
        _ => false,
    }
}

fn flat_ref_matches_object_v1(reference: &CardStableRefV1, object: ObjectId) -> bool {
    ObjectId(reference.arena_id) == object
}

fn flat_trigger_order_rank_v1(order: &[usize]) -> Option<usize> {
    if order.is_empty() || order.len() > FLAT_ACTION_MAX_TRIGGER_ORDER_REFS_V1 {
        return None;
    }
    let mut current = [0_usize; FLAT_ACTION_MAX_TRIGGER_ORDER_REFS_V1];
    for (index, slot) in current[..order.len()].iter_mut().enumerate() {
        *slot = index;
    }
    let mut rank = 0_usize;
    for start in 0..order.len() {
        let branch = current[start..order.len()]
            .iter()
            .position(|value| *value == order[start])?;
        let subtree_size = (1..(order.len() - start)).product::<usize>();
        rank = rank.checked_add(branch.checked_mul(subtree_size)?)?;
        current.swap(start, start + branch);
    }
    Some(rank)
}

/// Validates every candidate field against the exact private decision that
/// produced it. This closes the gap where an executable `Action` omits
/// contextual fields such as source, remaining count, option count, or the
/// Madness card. The check intentionally does not rebuild the allocating
/// policy-v5 candidate vector.
fn flat_validate_origin_decision_v1(
    current: &FastActorCurrentDecisionV1,
    state: &crate::state::GameState,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    flat_validate_origin_decision_akroma_inner(current, state, false)
}
fn flat_validate_origin_decision_akroma_inner(
    current: &FastActorCurrentDecisionV1,
    state: &crate::state::GameState,
    accept_akroma: bool,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    flat_validate_origin_decision_common_scoped_v42(
        current,
        state,
        accept_akroma,
        crate::rl::CommonProjectionScopeV42::ExistingV40,
    )
}
fn flat_validate_origin_decision_common_scoped_v42(
    current: &FastActorCurrentDecisionV1,
    state: &crate::state::GameState,
    accept_akroma: bool,
    scope: crate::rl::CommonProjectionScopeV42,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    use crate::engine::Action;
    use crate::surface::SurfaceAction;

    let invalid = || FlatActionDecisionSliceErrorV1::InvalidDecisionRelation;
    if (if scope == crate::rl::CommonProjectionScopeV42::NextFiveV59 {
        crate::next_five_observation_v59::validate_state(state)
    } else if scope == crate::rl::CommonProjectionScopeV42::PreparedV57 {
        crate::prepared_observation_v57::validate_state(state)
    } else if scope == crate::rl::CommonProjectionScopeV42::RavenousV51 {
        crate::ravenous_observation_v51::validate_state(state)
    } else if scope == crate::rl::CommonProjectionScopeV42::FakeV50 {
        crate::fake_observation_v50::validate_state(state)
    } else if scope == crate::rl::CommonProjectionScopeV42::ConquerorV49 {
        crate::conqueror_observation_v49::validate_state(state)
    } else if scope == crate::rl::CommonProjectionScopeV42::SeasonV48 {
        crate::season_observation_v48::validate_state(state)
    } else if scope == crate::rl::CommonProjectionScopeV42::PandaV47 {
        crate::panda_observation_v47::validate_state(state)
    } else if scope == crate::rl::CommonProjectionScopeV42::EatenV46 {
        crate::eaten_observation_v46::validate_state(state)
    } else if scope == crate::rl::CommonProjectionScopeV42::FullFaebloomV43 {
        crate::faebloom_observation_v43::validate_state(state)
    } else if scope == crate::rl::CommonProjectionScopeV42::HunterV45 {
        crate::hunter_observation_v45::validate_state(state)
    } else if scope == crate::rl::CommonProjectionScopeV42::DivineV44 {
        crate::divine_observation_v44::validate_state(state)
    } else if scope == crate::rl::CommonProjectionScopeV42::FullAjaniV42 {
        crate::ajani_observation_v42::validate_state(state)
    } else if accept_akroma {
        crate::akroma_public_v1::validate_state(state)
    } else {
        crate::controlled_creature_grants_v1::require_legacy_consumer_supported(state).and_then(
            |()| {
                crate::game_outcome_protection_v1::require_legacy_consumer_supported(
                    state,
                    Some(current.actor),
                )
            },
        )
    })
    .is_err()
    {
        return Err(invalid());
    }
    match &current.origin_decision {
        PolicyDecisionV5::AttackerInclusion {
            player,
            attacker,
            candidate_index,
            candidate_count,
        } => {
            if current.decision_kind != FastActorDecisionKindV1::AttackerInclusion
                || current.actor != *player
                || current.substep_index != *candidate_index
                || current.substep_count != *candidate_count
            {
                return Err(invalid());
            }
            for (index, candidate) in current.candidates.iter().enumerate() {
                let include = index == 1;
                if !matches!(
                    (&candidate.semantic, &candidate.policy_action),
                    (
                        ActionSemanticV1::ChooseAttackerInclusion {
                            actor,
                            attacker: semantic_attacker,
                            include: semantic_include,
                        },
                        PolicyActionV5::ChooseAttackerInclusion {
                            actor: action_actor,
                            attacker: action_attacker,
                            include: action_include,
                        }
                    ) if flat_player_id_v1(*actor) == *player
                        && flat_ref_matches_object_v1(semantic_attacker, *attacker)
                        && *semantic_include == include
                        && *action_actor == *player
                        && *action_attacker == *attacker
                        && *action_include == include
                ) {
                    return Err(invalid());
                }
            }
            return Ok(());
        }
        PolicyDecisionV5::BlockerInclusion {
            player,
            attacker,
            blocker,
            candidate_index,
            candidate_count,
        } => {
            if current.decision_kind != FastActorDecisionKindV1::BlockerInclusion
                || current.actor != *player
                || current.substep_index != *candidate_index
                || current.substep_count != *candidate_count
            {
                return Err(invalid());
            }
            for (index, candidate) in current.candidates.iter().enumerate() {
                let include = index == 1;
                if !matches!(
                    (&candidate.semantic, &candidate.policy_action),
                    (
                        ActionSemanticV1::ChooseBlockerInclusion {
                            actor,
                            attacker: semantic_attacker,
                            blocker: semantic_blocker,
                            include: semantic_include,
                        },
                        PolicyActionV5::ChooseBlockerInclusion {
                            actor: action_actor,
                            attacker: action_attacker,
                            blocker: action_blocker,
                            include: action_include,
                        }
                    ) if flat_player_id_v1(*actor) == *player
                        && flat_ref_matches_object_v1(semantic_attacker, *attacker)
                        && flat_ref_matches_object_v1(semantic_blocker, *blocker)
                        && *semantic_include == include
                        && *action_actor == *player
                        && *action_attacker == *attacker
                        && *action_blocker == *blocker
                        && *action_include == include
                ) {
                    return Err(invalid());
                }
            }
            return Ok(());
        }
        PolicyDecisionV5::AttackerTarget {
            player,
            candidate_index,
            candidate_count,
            ..
        }
        | PolicyDecisionV5::BlockerTarget {
            player,
            candidate_index,
            candidate_count,
            ..
        } => {
            let kind = if matches!(
                current.origin_decision,
                PolicyDecisionV5::AttackerTarget { .. }
            ) {
                FastActorDecisionKindV1::AttackerInclusion
            } else {
                FastActorDecisionKindV1::BlockerInclusion
            };
            // The rows are exactly the decision's offered options, in order.
            let expected = core_policy_action_candidates_v5(&current.origin_decision, state)
                .map_err(|_| invalid())?;
            if current.decision_kind != kind
                || current.actor != *player
                || current.substep_index != *candidate_index
                || current.substep_count != *candidate_count
                || expected.len() != current.candidates.len()
                || expected
                    .iter()
                    .zip(&current.candidates)
                    .any(|(e, c)| e.semantic != c.semantic || e.policy_action != c.policy_action)
            {
                return Err(invalid());
            }
            return Ok(());
        }
        PolicyDecisionV5::Surface(_) => {
            if current.decision_kind != FastActorDecisionKindV1::Surface
                || current.substep_index != 0
                || current.substep_count != 1
            {
                return Err(invalid());
            }
        }
    }

    let PolicyDecisionV5::Surface(origin) = &current.origin_decision else {
        unreachable!("inclusion decisions returned above")
    };
    let SurfaceDecision::Decision(origin) = origin else {
        return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic);
    };
    let actor_matches = |actor: PlayerSeatV1, player: PlayerId| flat_player_id_v1(actor) == player;
    let candidates = current.candidates.as_slice();

    match origin {
        Decision::CastSpellOrPass {
            player,
            castable_spells,
            mana_abilities,
            land_drops,
            activatable_abilities,
            plot_actions,
        } => {
            let mut mana_action_count = 0_usize;
            let mut choices = crate::mana::ManaColorSetV1::new();
            for object in mana_abilities {
                if crate::engine::two_object_mana_cost_candidates(state, *player, *object).is_some()
                {
                    return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic);
                }
                crate::engine::available_mana_ability_choices_into(
                    *player,
                    *object,
                    state,
                    &mut choices,
                );
                if choices.is_empty() {
                    return Err(invalid());
                }
                for &choice in choices.as_slice() {
                    let cost_target_count = crate::engine::mana_ability_cost_targets_for_choice(
                        *player, *object, choice, state,
                    )
                    .len()
                    .max(1);
                    mana_action_count = mana_action_count
                        .checked_add(cost_target_count)
                        .ok_or_else(invalid)?;
                }
            }
            let expected_count = castable_spells
                .len()
                .checked_add(mana_action_count)
                .and_then(|count| count.checked_add(land_drops.len()))
                .and_then(|count| count.checked_add(activatable_abilities.len()))
                .and_then(|count| count.checked_add(plot_actions.len()))
                .and_then(|count| count.checked_add(1))
                .ok_or_else(invalid)?;
            if current.actor != *player || candidates.len() != expected_count {
                return Err(invalid());
            }
            let mut cursor = 0_usize;
            for object in castable_spells {
                let candidate = &candidates[cursor];
                if !matches!(
                    (&candidate.semantic, &candidate.policy_action),
                    (
                        ActionSemanticV1::CastSpell { actor, source },
                        PolicyActionV5::Surface(SurfaceAction::Action(Action::CastSpell(action)))
                    ) if actor_matches(*actor, *player)
                        && flat_ref_matches_object_v1(source, *object)
                        && action == object
                ) {
                    return Err(invalid());
                }
                cursor += 1;
            }
            for object in mana_abilities {
                crate::engine::available_mana_ability_choices_into(
                    *player,
                    *object,
                    state,
                    &mut choices,
                );
                if choices.is_empty() {
                    return Err(invalid());
                }
                for &choice in choices.as_slice() {
                    let cost_targets = crate::engine::mana_ability_cost_targets_for_choice(
                        *player, *object, choice, state,
                    );
                    if cost_targets.is_empty() {
                        let candidate = &candidates[cursor];
                        let valid = match (&candidate.semantic, &candidate.policy_action) {
                            (
                                ActionSemanticV1::ActivateManaAbility {
                                    actor,
                                    source,
                                    mana_choice,
                                    cost_target: None,
                                },
                                PolicyActionV5::Surface(SurfaceAction::Action(
                                    Action::ActivateManaAbility(action),
                                )),
                            ) if choices.len() == 1 => {
                                actor_matches(*actor, *player)
                                    && flat_ref_matches_object_v1(source, *object)
                                    && *mana_choice == Some(choice)
                                    && action == object
                            }
                            (
                                ActionSemanticV1::ActivateManaAbility {
                                    actor,
                                    source,
                                    mana_choice,
                                    cost_target: None,
                                },
                                PolicyActionV5::Surface(SurfaceAction::Action(
                                    Action::ActivateManaAbilityChoice(action, action_choice),
                                )),
                            ) if choices.len() > 1 => {
                                actor_matches(*actor, *player)
                                    && flat_ref_matches_object_v1(source, *object)
                                    && *mana_choice == Some(choice)
                                    && action == object
                                    && *action_choice == choice
                            }
                            _ => false,
                        };
                        if !valid {
                            return Err(invalid());
                        }
                        cursor += 1;
                    } else {
                        for cost_target in cost_targets {
                            let candidate = &candidates[cursor];
                            let valid = matches!(
                                (&candidate.semantic, &candidate.policy_action),
                                (
                                    ActionSemanticV1::ActivateManaAbility {
                                        actor,
                                        source,
                                        mana_choice,
                                        cost_target: Some(semantic_cost_target),
                                    },
                                    PolicyActionV5::Surface(SurfaceAction::Action(
                                        Action::ActivateManaAbilityWithCostTarget(
                                            action,
                                            action_choice,
                                            action_cost_target,
                                        ),
                                    )),
                                ) if actor_matches(*actor, *player)
                                    && flat_ref_matches_object_v1(source, *object)
                                    && *mana_choice == Some(choice)
                                    && flat_ref_matches_object_v1(
                                        semantic_cost_target,
                                        cost_target,
                                    )
                                    && action == object
                                    && *action_choice == choice
                                    && *action_cost_target == cost_target
                            );
                            if !valid {
                                return Err(invalid());
                            }
                            cursor += 1;
                        }
                    }
                }
            }
            for object in land_drops {
                let candidate = &candidates[cursor];
                if !matches!(
                    (&candidate.semantic, &candidate.policy_action),
                    (
                        ActionSemanticV1::PlayLand { actor, source },
                        PolicyActionV5::Surface(SurfaceAction::Action(Action::PlayLand(action)))
                    ) if actor_matches(*actor, *player)
                        && flat_ref_matches_object_v1(source, *object)
                        && action == object
                ) {
                    return Err(invalid());
                }
                cursor += 1;
            }
            for (object, expected_ability_index) in activatable_abilities {
                let candidate = &candidates[cursor];
                if *expected_ability_index == 255 {
                    if !matches!((&candidate.semantic,&candidate.policy_action),
                        (ActionSemanticV1::TurnFaceUp{actor,source},PolicyActionV5::Surface(SurfaceAction::Action(Action::ActivateAbility(action,255))))
                        if actor_matches(*actor,*player)&&flat_ref_matches_object_v1(source,*object)&&action==object)
                    {
                        return Err(invalid());
                    }
                    cursor += 1;
                    continue;
                }
                if !matches!(
                    (&candidate.semantic, &candidate.policy_action),
                    (
                        ActionSemanticV1::ActivateAbility {
                            actor,
                            source,
                            ability_index,
                            ..
                        },
                        PolicyActionV5::Surface(SurfaceAction::Action(Action::ActivateAbility(
                            action,
                            action_ability_index,
                        )))
                    ) if actor_matches(*actor, *player)
                        && flat_ref_matches_object_v1(source, *object)
                        && ability_index == expected_ability_index
                        && action == object
                        && action_ability_index == expected_ability_index
                ) {
                    return Err(invalid());
                }
                cursor += 1;
            }
            for object in plot_actions {
                let candidate = &candidates[cursor];
                if !matches!(
                    (&candidate.semantic, &candidate.policy_action),
                    (
                        ActionSemanticV1::PlotSpell { actor, source },
                        PolicyActionV5::Surface(SurfaceAction::Action(Action::PlotSpell(action)))
                    ) if actor_matches(*actor, *player)
                        && flat_ref_matches_object_v1(source, *object)
                        && action == object
                ) {
                    return Err(invalid());
                }
                cursor += 1;
            }
            if !matches!(
                (&candidates[cursor].semantic, &candidates[cursor].policy_action),
                (
                    ActionSemanticV1::Pass { actor },
                    PolicyActionV5::Surface(SurfaceAction::Action(Action::Pass))
                ) if actor_matches(*actor, *player)
            ) {
                return Err(invalid());
            }
        }
        Decision::ChooseTargets {
            player,
            spell,
            remaining,
            legal_targets,
            can_finish,
        } => {
            if current.actor != *player
                || candidates.len() != legal_targets.len() + usize::from(*can_finish)
            {
                return Err(invalid());
            }
            for (candidate, target) in candidates
                .iter()
                .take(legal_targets.len())
                .zip(legal_targets)
            {
                if !matches!(
                    (&candidate.semantic, &candidate.policy_action),
                    (
                        ActionSemanticV1::ChooseTarget {
                            actor,
                            source,
                            remaining: semantic_remaining,
                            target: semantic_target,
                        },
                        PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseTarget(action_target))),
                    ) if actor_matches(*actor, *player)
                        && flat_ref_matches_object_v1(source, *spell)
                        && semantic_remaining == remaining
                        && flat_target_matches_v1(semantic_target, *target)
                        && action_target == target
                ) {
                    return Err(invalid());
                }
            }
            if *can_finish {
                let selected_count = crate::engine::optional_targets_selected_count(state, *spell)
                    .ok_or_else(invalid)?;
                let candidate = candidates.last().ok_or_else(invalid)?;
                if !matches!(
                    (&candidate.semantic, &candidate.policy_action),
                    (
                        ActionSemanticV1::FinishTargetSelection {
                            actor,
                            source,
                            selected_count: semantic_selected_count,
                        },
                        PolicyActionV5::Surface(SurfaceAction::Action(Action::FinishEffectSelection)),
                    ) if actor_matches(*actor, *player)
                        && flat_ref_matches_object_v1(source, *spell)
                        && *semantic_selected_count == selected_count
                ) {
                    return Err(invalid());
                }
            }
        }
        Decision::ChooseCostTargets {
            player,
            source,
            cost_kind,
            remaining,
            candidates: origin_candidates,
        } => {
            if current.actor != *player || candidates.len() != origin_candidates.len() {
                return Err(invalid());
            }
            for (candidate, expected_candidate) in candidates.iter().zip(origin_candidates) {
                if !matches!(
                    &candidate.semantic,
                    ActionSemanticV1::ChooseCostTarget {
                        actor,
                        source: semantic_source,
                        cost_kind: semantic_cost_kind,
                        remaining: semantic_remaining,
                        candidate: semantic_candidate,
                    } if actor_matches(*actor, *player)
                        && flat_ref_matches_object_v1(semantic_source, *source)
                        && semantic_cost_kind == cost_kind
                        && semantic_remaining == remaining
                        && flat_ref_matches_object_v1(semantic_candidate, *expected_candidate)
                ) {
                    return Err(invalid());
                }
            }
        }
        Decision::ChooseCastMode {
            player,
            spell,
            options,
        } => {
            if current.actor != *player || candidates.len() != options.len() {
                return Err(invalid());
            }
            for (candidate, expected_mode) in candidates.iter().zip(options) {
                if !matches!(
                    &candidate.semantic,
                    ActionSemanticV1::ChooseCastMode {
                        actor,
                        source,
                        mode,
                    } if actor_matches(*actor, *player)
                        && flat_ref_matches_object_v1(source, *spell)
                        && mode == expected_mode
                ) {
                    return Err(invalid());
                }
            }
        }
        Decision::ChooseKicker { player, spell } => {
            if current.actor != *player || candidates.len() != 2 {
                return Err(invalid());
            }
            for (index, candidate) in candidates.iter().enumerate() {
                if !matches!(
                    &candidate.semantic,
                    ActionSemanticV1::ChooseKicker { actor, source, pay }
                        if actor_matches(*actor, *player)
                            && flat_ref_matches_object_v1(source, *spell)
                            && *pay == (index == 1)
                ) {
                    return Err(invalid());
                }
            }
        }
        Decision::ChooseSpellMode {
            player,
            spell,
            mode_count,
            legal_modes,
        }
        | Decision::ChooseTriggerMode {
            player,
            source: spell,
            mode_count,
            legal_modes,
        } => {
            if current.actor != *player
                || candidates.len() != legal_modes.len()
                || legal_modes.is_empty()
                || legal_modes.iter().any(|mode| *mode >= *mode_count)
                || !legal_modes.windows(2).all(|pair| pair[0] < pair[1])
            {
                return Err(invalid());
            }
            for (candidate, legal_mode) in candidates.iter().zip(legal_modes) {
                if !matches!(
                    &candidate.semantic,
                    ActionSemanticV1::ChooseSpellMode {
                        actor,
                        source,
                        mode_index,
                        mode_count: semantic_mode_count,
                    } if actor_matches(*actor, *player)
                        && flat_ref_matches_object_v1(source, *spell)
                        && mode_index == legal_mode
                        && semantic_mode_count == mode_count
                ) {
                    return Err(invalid());
                }
            }
        }
        Decision::ChooseFullRangeCastXValueV59 { player, spell } => {
            if !matches!(
                scope,
                crate::rl::CommonProjectionScopeV42::NextFiveV59
                    | crate::rl::CommonProjectionScopeV42::GraveyardReturnV61
                    | crate::rl::CommonProjectionScopeV42::CallV62
                    | crate::rl::CommonProjectionScopeV42::EndTurnV68
                    | crate::rl::CommonProjectionScopeV42::GenesisWaveV69
                    | crate::rl::CommonProjectionScopeV42::VivienV70
                    | crate::rl::CommonProjectionScopeV42::MuldrothaV71
                    | crate::rl::CommonProjectionScopeV42::TinybonesV72
                    | crate::rl::CommonProjectionScopeV42::LilianaV73
                    | crate::rl::CommonProjectionScopeV42::ChandraV74
                    | crate::rl::CommonProjectionScopeV42::KaitoV75
            ) {
                return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic);
            }
            crate::engine::validate_full_range_cast_x_v59(state, *player, *spell)
                .map_err(|_| invalid())?;
            let source = crate::rl::card_ref(state, *spell).map_err(|_| invalid())?;
            if current.actor != *player || candidates.len() != usize::from(u16::MAX) + 1 {
                return Err(invalid());
            }
            for (index, candidate) in candidates.iter().enumerate() {
                if !matches!((&candidate.semantic, &candidate.policy_action),
                    (ActionSemanticV1::ChooseFullRangeCastXValueV59 { actor, source: actual, x_value },
                    PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseEffectOption(chosen))))
                    if actor_matches(*actor, *player) && actual == &source && usize::from(*x_value) == index && chosen == x_value)
                {
                    return Err(invalid());
                }
            }
        }
        Decision::ChooseEffectOption {
            player,
            source,
            option_count,
        } => {
            if current.actor != *player || candidates.len() != usize::from(*option_count) {
                return Err(invalid());
            }
            for (index, candidate) in candidates.iter().enumerate() {
                let matches = match &candidate.semantic {
                    ActionSemanticV1::ChooseEffectOption {
                        actor,
                        source: semantic_source,
                        option_index,
                        option_count: semantic_option_count,
                    } => {
                        actor_matches(*actor, *player)
                            && flat_ref_matches_object_v1(semantic_source, *source)
                            && usize::from(*option_index) == index
                            && semantic_option_count == option_count
                    }
                    // The RL candidate builder relabels a color-valued
                    // option list (Gate lands choosing their excluded
                    // color, Prismatic Strands choosing a color to
                    // prevent) as `ChooseEffectColor` for model
                    // readability; the underlying engine decision is
                    // still `Decision::ChooseEffectOption` and the
                    // executable action is still `Action::
                    // ChooseEffectOption(index)` (see
                    // `flat_validate_semantic_policy_pair_v1`). There is
                    // no `option_index` on this semantic to re-check
                    // against `index` here (it carries a `color` instead);
                    // the stronger whole-candidate-list equality check in
                    // `build_with_extensions` (`original.candidates !=
                    // current.candidates`) against a fresh, independent
                    // `core_policy_action_candidates_v5` re-derivation is
                    // what actually guards index/color correspondence.
                    ActionSemanticV1::ChooseEffectColor {
                        actor,
                        source: semantic_source,
                        ..
                    } => {
                        actor_matches(*actor, *player)
                            && flat_ref_matches_object_v1(semantic_source, *source)
                    }
                    ActionSemanticV1::ChooseEffectNumber {
                        actor,
                        source: semantic_source,
                        number: 0,
                        minimum: 0,
                        maximum: 0,
                    } => {
                        state.engine.spellbench_neutral_v1.choices
                            && *option_count == 1
                            && index == 0
                            && actor_matches(*actor, *player)
                            && flat_ref_matches_object_v1(semantic_source, *source)
                            && state.engine.pending_cast.as_ref().is_some_and(|pending| {
                                pending.controller == *player
                                    && pending.spell == *source
                                    && pending.selected_x_v59().is_none()
                            })
                    }
                    _ => false,
                };
                if !matches {
                    return Err(invalid());
                }
            }
        }
        Decision::ChooseEffectTargets {
            player,
            source,
            selected_count,
            min_targets,
            max_targets,
            legal_targets,
            can_finish,
        } => {
            let expected_count = legal_targets.len() + usize::from(*can_finish);
            if current.actor != *player || candidates.len() != expected_count {
                return Err(invalid());
            }
            for (candidate, expected_target) in
                candidates[..legal_targets.len()].iter().zip(legal_targets)
            {
                if !matches!(
                    &candidate.semantic,
                    ActionSemanticV1::ChooseEffectTarget {
                        actor,
                        source: semantic_source,
                        target,
                        selected_count: semantic_selected_count,
                        min_targets: semantic_min_targets,
                        max_targets: semantic_max_targets,
                    } if actor_matches(*actor, *player)
                        && flat_ref_matches_object_v1(semantic_source, *source)
                        && flat_target_matches_v1(target, *expected_target)
                        && semantic_selected_count == selected_count
                        && semantic_min_targets == min_targets
                        && semantic_max_targets == max_targets
                ) {
                    return Err(invalid());
                }
            }
            if *can_finish
                && !matches!(
                    &candidates[legal_targets.len()].semantic,
                    ActionSemanticV1::FinishEffectSelection {
                        actor,
                        source: semantic_source,
                        selected_count: semantic_selected_count,
                    } if actor_matches(*actor, *player)
                        && flat_ref_matches_object_v1(semantic_source, *source)
                        && semantic_selected_count == selected_count
                )
            {
                return Err(invalid());
            }
        }
        Decision::ChooseEffectBoolean { player, source, .. } => {
            if current.actor != *player || candidates.len() != 2 {
                return Err(invalid());
            }
            for (index, candidate) in candidates.iter().enumerate() {
                if !matches!(
                    &candidate.semantic,
                    ActionSemanticV1::ChooseEffectBoolean {
                        actor,
                        source: semantic_source,
                        value,
                    } if actor_matches(*actor, *player)
                        && flat_ref_matches_object_v1(semantic_source, *source)
                        && *value == (index == 1)
                ) {
                    return Err(invalid());
                }
            }
        }
        Decision::ChooseOptionalCost {
            player,
            discard_payable,
            sacrifice_payable,
            return_permanent_payable,
        } => {
            if current.actor != *player || candidates.len() != 2 {
                return Err(invalid());
            }
            let valid = if *return_permanent_payable {
                // Glint Hawk's return-a-permanent cost (since f013434f):
                // offered directly through the engine's one-shot
                // `Action::ChooseOptionalCost` bypass rather than the
                // Discard/SacrificeLand-only Use/Which stage scheme below,
                // mirroring `flat_validate_semantic_policy_pair_v1`'s
                // `ChooseOptionalCostWhich`/`Action::ChooseOptionalCost`
                // pairing for `Decline`/`ReturnPermanent`.
                matches!(
                    (&candidates[0].semantic, &candidates[1].semantic),
                    (
                        ActionSemanticV1::ChooseOptionalCostWhich {
                            actor: first_actor,
                            choice: OptionalCostChoice::Decline,
                        },
                        ActionSemanticV1::ChooseOptionalCostWhich {
                            actor: second_actor,
                            choice: OptionalCostChoice::ReturnPermanent,
                        }
                    ) if actor_matches(*first_actor, *player)
                        && actor_matches(*second_actor, *player)
                )
            } else {
                match (*discard_payable, *sacrifice_payable) {
                    (false, false) => candidates.iter().enumerate().all(|(index, candidate)| {
                        matches!(
                            candidate.semantic,
                            ActionSemanticV1::ChooseOptionalCostUse { actor, use_cost }
                                if actor_matches(actor, *player) && use_cost == (index == 1)
                        )
                    }),
                    (true, true) => matches!(
                        (&candidates[0].semantic, &candidates[1].semantic),
                        (
                            ActionSemanticV1::ChooseOptionalCostWhich {
                                actor: first_actor,
                                choice: OptionalCostChoice::Discard,
                            },
                            ActionSemanticV1::ChooseOptionalCostWhich {
                                actor: second_actor,
                                choice: OptionalCostChoice::SacrificeLand,
                            }
                        ) if actor_matches(*first_actor, *player)
                            && actor_matches(*second_actor, *player)
                    ),
                    _ => false,
                }
            };
            if !valid {
                return Err(invalid());
            }
        }
        Decision::ChooseSpellCopyPayment { player, spell } => {
            if current.actor != *player || candidates.len() != 2 {
                return Err(invalid());
            }
            for (index, candidate) in candidates.iter().enumerate() {
                if !matches!(
                    &candidate.semantic,
                    ActionSemanticV1::ChooseSpellCopyPayment { actor, source, pay }
                        if actor_matches(*actor, *player)
                            && flat_ref_matches_object_v1(source, *spell)
                            && *pay == (index == 0)
                ) {
                    return Err(invalid());
                }
            }
        }
        Decision::ChooseSpellCopyRetarget { player, copy } => {
            if current.actor != *player || candidates.len() != 2 {
                return Err(invalid());
            }
            for (index, candidate) in candidates.iter().enumerate() {
                if !matches!(
                    &candidate.semantic,
                    ActionSemanticV1::ChooseSpellCopyRetarget {
                        actor,
                        source,
                        change_target,
                    } if actor_matches(*actor, *player)
                        && flat_ref_matches_object_v1(source, *copy)
                        && *change_target == (index == 0)
                ) {
                    return Err(invalid());
                }
            }
        }
        Decision::ChooseMadnessCast { player, card } => {
            if current.actor != *player || candidates.len() != 2 {
                return Err(invalid());
            }
            for (index, candidate) in candidates.iter().enumerate() {
                if !matches!(
                    &candidate.semantic,
                    ActionSemanticV1::ChooseMadnessCast {
                        actor,
                        card: semantic_card,
                        cast_it,
                    } if actor_matches(*actor, *player)
                        && flat_ref_matches_object_v1(semantic_card, *card)
                        && *cast_it == (index == 1)
                ) {
                    return Err(invalid());
                }
            }
        }
        Decision::Discard {
            player,
            count,
            choices,
        } => {
            if current.actor != *player || *count != 1 || candidates.len() != choices.len() {
                return Err(invalid());
            }
            for (candidate, expected_card) in candidates.iter().zip(choices) {
                if !matches!(
                    &candidate.semantic,
                    ActionSemanticV1::Discard { actor, cards }
                        if actor_matches(*actor, *player)
                            && cards.len() == 1
                            && flat_ref_matches_object_v1(&cards[0], *expected_card)
                ) {
                    return Err(invalid());
                }
            }
        }
        Decision::OrderTriggers { player, pending } => {
            let expected_count = (1..=pending.len()).product::<usize>();
            if current.actor != *player
                || pending.is_empty()
                || pending.len() > FLAT_ACTION_MAX_TRIGGER_ORDER_REFS_V1
                || candidates.len() != expected_count
            {
                return Err(invalid());
            }
            for (candidate_index, candidate) in candidates.iter().enumerate() {
                let ActionSemanticV1::OrderTriggers {
                    actor,
                    pending_sources,
                    order,
                } = &candidate.semantic
                else {
                    return Err(invalid());
                };
                if !actor_matches(*actor, *player)
                    || pending_sources.len() != pending.len()
                    || pending_sources
                        .iter()
                        .zip(pending)
                        .any(|(reference, trigger)| {
                            !flat_ref_matches_object_v1(reference, trigger.source)
                        })
                    || flat_trigger_order_rank_v1(order) != Some(candidate_index)
                {
                    return Err(invalid());
                }
            }
        }
        Decision::ChooseVariableCastTargets { .. }
        | Decision::ChooseVariableCastKicker { .. }
        | Decision::ChooseEntryColorV36 { .. }
        | Decision::ChooseEntryCreatureTypeV1 { .. }
        | Decision::ChooseMeddlingMageNameV1 { .. }
        | Decision::ChooseEternalOpeningV1 { .. }
        | Decision::ChooseCombatDamageRange { .. }
        | Decision::ChooseLegendPermanent { .. }
        | Decision::ChooseLondonMulligan { .. }
        | Decision::ChooseLondonBottom { .. }
        | Decision::ChooseAttackTarget { .. }
        | Decision::DeclareAttackers { .. }
        | Decision::DeclareBlockers { .. }
        | Decision::GameOver { .. }
        | Decision::Halted { .. } => {
            return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic);
        }
    }
    Ok(())
}

fn flat_validate_semantic_policy_pair_v1(
    candidate: &CorePolicyActionCandidateV1,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    use crate::engine::Action;
    use crate::surface::SurfaceAction;

    let paired = match (&candidate.semantic, &candidate.policy_action) {
        (
            ActionSemanticV1::Pass { .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::Pass)),
        ) => true,
        (
            ActionSemanticV1::PlayLand { source, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::PlayLand(actual))),
        )
        | (
            ActionSemanticV1::CastSpell { source, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::CastSpell(actual))),
        )
        | (
            ActionSemanticV1::ActivateManaAbility {
                source,
                cost_target: None,
                ..
            },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ActivateManaAbility(actual))),
        )
        | (
            ActionSemanticV1::PlotSpell { source, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::PlotSpell(actual))),
        ) => ObjectId(source.arena_id) == *actual,
        (
            ActionSemanticV1::ActivateManaAbility {
                source,
                mana_choice: Some(expected_choice),
                cost_target: None,
                ..
            },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ActivateManaAbilityChoice(
                actual,
                actual_choice,
            ))),
        ) => ObjectId(source.arena_id) == *actual && expected_choice == actual_choice,
        (
            ActionSemanticV1::ActivateManaAbility {
                source,
                mana_choice: Some(expected_choice),
                cost_target: Some(expected_cost_target),
                ..
            },
            PolicyActionV5::Surface(SurfaceAction::Action(
                Action::ActivateManaAbilityWithCostTarget(
                    actual,
                    actual_choice,
                    actual_cost_target,
                ),
            )),
        ) => {
            ObjectId(source.arena_id) == *actual
                && expected_choice == actual_choice
                && ObjectId(expected_cost_target.arena_id) == *actual_cost_target
        }
        (
            ActionSemanticV1::TurnFaceUp { source, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ActivateAbility(actual, 255))),
        ) => ObjectId(source.arena_id) == *actual,
        (
            ActionSemanticV1::ActivateAbility {
                source,
                ability_index,
                ..
            },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ActivateAbility(
                actual,
                actual_index,
            ))),
        ) => ObjectId(source.arena_id) == *actual && ability_index == actual_index,
        (
            ActionSemanticV1::ChooseTarget { target, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseTarget(actual))),
        ) => flat_target_matches_v1(target, *actual),
        (
            ActionSemanticV1::ChooseCostTarget { candidate, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseCostTarget(actual))),
        ) => ObjectId(candidate.arena_id) == *actual,
        (
            ActionSemanticV1::ChooseCastMode { mode, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseCastMode(actual))),
        ) => mode == actual,
        (
            ActionSemanticV1::ChooseKicker { pay, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseKicker(actual))),
        ) => pay == actual,
        (
            ActionSemanticV1::ChooseSpellMode { mode_index, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(
                Action::ChooseSpellMode(actual) | Action::ChooseTriggerMode(actual),
            )),
        ) => mode_index == actual,
        (
            ActionSemanticV1::ChooseEffectOption { option_index, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseEffectOption(actual))),
        ) => option_index == actual,
        // Same underlying executable action as `ChooseEffectOption` above:
        // the RL candidate builder relabels a color-valued option list as
        // `ChooseEffectColor` (see `flat_validate_origin_decision_v1`'s
        // `Decision::ChooseEffectOption` arm for the matching relabel on
        // the raw-decision side). `ChooseEffectColor` carries a `color`,
        // not the raw option index, so unlike the case above there is no
        // field here to cross-check `actual` against; any `actual` index is
        // accepted for this pairing shape. `core_policy_action_candidates_v5`
        // is the only place that ever pairs a `ChooseEffectColor` semantic
        // with a concrete `policy_action` (both built together from the
        // same offered-color list), so this is a shape check, not a value
        // check.
        (
            ActionSemanticV1::ChooseEffectColor { .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseEffectOption(_))),
        ) => true,
        (
            ActionSemanticV1::ChooseEffectTarget { target, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseEffectTarget(actual))),
        ) => flat_target_matches_v1(target, *actual),
        (
            ActionSemanticV1::FinishEffectSelection { .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::FinishEffectSelection)),
        ) => true,
        (ActionSemanticV1::ChooseCombatDamageRange { .. }, _) => {
            return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic)
        }
        (
            ActionSemanticV1::ChooseLegendPermanent { .. }
            | ActionSemanticV1::ChooseLondonMulligan { .. }
            | ActionSemanticV1::ChooseLondonBottom { .. }
            | ActionSemanticV1::ChooseAttackTarget { .. }
            | ActionSemanticV1::ChooseEntryColorV36 { .. }
            | ActionSemanticV1::ChooseEntryCreatureTypeV60 { .. }
            | ActionSemanticV1::ChooseDivineKickerV44 { .. }
            | ActionSemanticV1::ChooseDivineTargetV44 { .. }
            | ActionSemanticV1::ChooseFullRangeCastXValueV59 { .. }
            | ActionSemanticV1::ActivateManaAbilityWithTwoCostTargetsV1 { .. }
            | ActionSemanticV1::FinishDivineTargetsV44 { .. }
            | ActionSemanticV1::ChooseMeddlingMageNameV1 { .. }
            | ActionSemanticV1::ChooseTextColorWordV1 { .. },
            _,
        ) => return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic),
        (
            ActionSemanticV1::ChooseEffectBoolean { value, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseEffectBoolean(actual))),
        ) => value == actual,
        (
            ActionSemanticV1::ChooseOptionalCostUse { use_cost, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseOptionalCostStage(actual))),
        ) => use_cost == actual,
        (
            ActionSemanticV1::ChooseOptionalCostWhich { choice, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseOptionalCostStage(actual))),
        ) => match choice {
            OptionalCostChoice::Discard => *actual,
            OptionalCostChoice::SacrificeLand => !*actual,
            // Neither reachable through this H2 use-gate/which-gate
            // sentinel scheme (see `Decision::ChooseOptionalCost`'s match
            // in `core_surface_action_candidates_v1`): `Decline` never
            // reaches the "which" stage through the two-stage
            // `ChooseOptionalCostStage` shape, and `ReturnPermanent` is
            // never surfaced through it at all.
            OptionalCostChoice::Decline | OptionalCostChoice::ReturnPermanent => false,
        },
        (
            ActionSemanticV1::ChooseOptionalCostWhich { choice, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseOptionalCost(actual))),
        ) => {
            // `Decline` and `ReturnPermanent` (e.g. Glint Hawk's return-a-
            // permanent cost, since f013434f) are not decomposed into H2's
            // two-stage `Use`/`Which` reshape: `core_surface_action_
            // candidates_v1` presents them as a single candidate answered
            // by the engine's original one-shot `Action::ChooseOptionalCost`
            // (see `surface_v2.rs`'s `OptionalCostReshape` doc comment for
            // why that direct bypass exists). `Discard`/`SacrificeLand`
            // still only pair through the staged arm above.
            matches!(
                choice,
                OptionalCostChoice::Decline | OptionalCostChoice::ReturnPermanent
            ) && choice == actual
        }
        (
            ActionSemanticV1::ChooseSpellCopyPayment { pay, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseSpellCopyPayment(actual))),
        ) => pay == actual,
        (
            ActionSemanticV1::ChooseSpellCopyRetarget { change_target, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseSpellCopyRetarget(actual))),
        ) => change_target == actual,
        (
            ActionSemanticV1::ChooseMadnessCast { cast_it, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseMadnessCast(actual))),
        ) => cast_it == actual,
        (
            ActionSemanticV1::Discard { cards, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::Discard(actual))),
        ) => {
            cards.len() == actual.len()
                && cards
                    .iter()
                    .zip(actual)
                    .all(|(card, actual)| ObjectId(card.arena_id) == *actual)
        }
        (
            ActionSemanticV1::ChooseAttackerInclusion {
                actor,
                attacker,
                include,
            },
            PolicyActionV5::ChooseAttackerInclusion {
                actor: actual_actor,
                attacker: actual_attacker,
                include: actual_include,
            },
        ) => {
            flat_player_id_v1(*actor) == *actual_actor
                && ObjectId(attacker.arena_id) == *actual_attacker
                && include == actual_include
        }
        (
            ActionSemanticV1::ChooseBlockerInclusion {
                actor,
                attacker,
                blocker,
                include,
            },
            PolicyActionV5::ChooseBlockerInclusion {
                actor: actual_actor,
                attacker: actual_attacker,
                blocker: actual_blocker,
                include: actual_include,
            },
        ) => {
            flat_player_id_v1(*actor) == *actual_actor
                && ObjectId(attacker.arena_id) == *actual_attacker
                && ObjectId(blocker.arena_id) == *actual_blocker
                && include == actual_include
        }
        // XMage combat: see `core_policy_action_candidates_v5`.
        (
            ActionSemanticV1::ChooseAttackerInclusion {
                actor,
                attacker,
                include,
            },
            PolicyActionV5::ChooseAttackerTarget {
                actor: actual_actor,
                attacker: actual_attacker,
                defender,
            },
        ) => {
            flat_player_id_v1(*actor) == *actual_actor
                && ObjectId(attacker.arena_id) == *actual_attacker
                && match defender {
                    None => !include,
                    Some(target) => *include && *target == Target::Player(actual_actor.opponent()),
                }
        }
        // An attack on a planeswalker (the attack-target semantic) is refused
        // above, as the engine's own attack-target decision is.
        (
            ActionSemanticV1::ChooseBlockerInclusion {
                actor,
                attacker,
                blocker,
                include,
            },
            PolicyActionV5::ChooseBlockerTarget {
                actor: actual_actor,
                blocker: actual_blocker,
                attacker: actual_attacker,
            },
        ) => {
            flat_player_id_v1(*actor) == *actual_actor
                && ObjectId(blocker.arena_id) == *actual_blocker
                && *include == actual_attacker.is_some()
                && ObjectId(attacker.arena_id) == actual_attacker.unwrap_or(*actual_blocker)
        }
        (
            ActionSemanticV1::OrderTriggers { order, .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::OrderTriggers(actual))),
        ) => order == actual,
        (
            ActionSemanticV1::FinishTargetSelection { .. },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::FinishEffectSelection)),
        ) => true,
        // Only the private, forced X=0 numeric prompt has a concrete option
        // action. Its live pending-cast relation is checked above.
        (
            ActionSemanticV1::ChooseEffectNumber {
                number: 0,
                minimum: 0,
                maximum: 0,
                ..
            },
            PolicyActionV5::Surface(SurfaceAction::Action(Action::ChooseEffectOption(0))),
        ) => true,
        // Other `ChooseEffectNumber` rows have no concrete engine `Action` (unlike the
        // color case above, no `Action::ChooseEffectOption`-style primitive
        // exists for an arbitrary-range numeric choice), so it stays
        // rejected pending a contract-level decision kind for it.
        (ActionSemanticV1::ChooseEffectNumber { .. }, _) => {
            return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic);
        }
        (
            ActionSemanticV1::DeclareAttackers { .. }
            | ActionSemanticV1::DeclareBlockersForAttacker { .. }
            | ActionSemanticV1::Ambiguous { .. },
            _,
        ) => return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic),
        _ => false,
    };
    if paired {
        Ok(())
    } else {
        Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation)
    }
}

#[cfg(test)]
#[derive(Debug, Clone, Copy)]
struct FlatActionPreflightV1 {
    binding: FlatActionDecisionBindingV1,
    action_count: usize,
    ref_count: usize,
    object_count: usize,
}

/// Session-private materialization of the exact public v1 rows and binding.
///
/// This cache is deliberately not exposed as a reusable caller token. It is
/// cloned with snapshots and replaced with every new decision. Encode and
/// consume validate the live session-owned semantics and referenced object
/// meanings against these rows before trusting the cached commitment.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FlatActionDecisionCacheV1 {
    binding: FlatActionDecisionBindingV1,
    actions: Vec<FlatActionCoreV1>,
    refs: Vec<FlatActionRefV1>,
    objects: Vec<FlatActionObjectV1>,
    scratch_unindexed_refs: Vec<FlatUnindexedActionRefV1>,
    scratch_resolved_objects: Vec<FlatResolvedActionObjectV1>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FlatActionDecisionCacheV2 {
    binding: FlatActionDecisionBindingV2,
    actions: Vec<FlatActionCoreV1>,
    refs: Vec<FlatActionRefV2>,
    objects: Vec<FlatActionObjectV2>,
    scratch_unindexed_refs: Vec<FlatUnindexedActionRefV2>,
    scratch_resolved_objects: Vec<FlatResolvedActionObjectV2>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FlatUnindexedActionRefV1 {
    action_index: u32,
    role: FlatActionRefRoleV1,
    order_index: u16,
    associated_order: u16,
    object: FlatActionObjectV1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FlatResolvedActionObjectV1 {
    arena_id: u32,
    object: FlatActionObjectV1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FlatUnindexedActionRefV2 {
    action_index: u32,
    role: FlatActionRefRoleV1,
    order_index: u16,
    associated_order: u16,
    object: FlatActionObjectV2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FlatResolvedActionObjectV2 {
    arena_id: u32,
    object: FlatActionObjectV2,
}

struct FlatActionCommitmentHasherV1(Sha256);

impl FlatActionCommitmentHasherV1 {
    fn new(actor: PlayerSeatV1, action_count: u32, ref_count: u32, object_count: u16) -> Self {
        #[cfg(test)]
        TEST_FLAT_ACTION_COMMITMENT_CONSTRUCTIONS
            .with(|calls| calls.set(calls.get().saturating_add(1)));
        let mut hash = Sha256::new();
        hash.update(b"mtg-kernel-flat-action-candidate-order-v1\0");
        hash.update(FLAT_ACTION_DECISION_SLICE_VERSION_V1.to_le_bytes());
        hash.update(FLAT_ACTION_REF_ROLE_MAPPING_VERSION_V1.to_le_bytes());
        hash.update(FLAT_ACTION_CARD_TOKEN_MAPPING_VERSION_V1.to_le_bytes());
        hash.update(FLAT_ACTION_CANDIDATE_COMMITMENT_VERSION_V1.to_le_bytes());
        hash.update(KERNEL_CARDDB_HASH.to_le_bytes());
        hash.update([match actor {
            PlayerSeatV1::P0 => 0,
            PlayerSeatV1::P1 => 1,
        }]);
        hash.update(action_count.to_le_bytes());
        hash.update(ref_count.to_le_bytes());
        hash.update(object_count.to_le_bytes());
        Self(hash)
    }

    fn update_object(&mut self, object_index: u16, object: FlatActionObjectV1) {
        self.0.update(b"O");
        self.0.update(object_index.to_le_bytes());
        self.0.update(object.card_token.to_le_bytes());
        self.0.update([object.group as u8]);
        self.0.update(object.actor_visible_ordinal.to_le_bytes());
        self.0.update([object.owner_relative]);
        self.0.update([object.controller_relative]);
        self.0.update([object.zone]);
        self.0.update(object.zone_change_count.to_le_bytes());
    }

    fn update_action(&mut self, action_index: u32, action: FlatActionCoreV1) {
        self.0.update(b"A");
        self.0.update(action_index.to_le_bytes());
        self.0.update([flat_action_kind_id_v1(action.kind)]);
        self.0.update(action.flags.to_le_bytes());
        self.0.update([action.ability_index]);
        self.0.update([action.remaining]);
        self.0.update([action.mode_index]);
        self.0.update([action.mode_count]);
        self.0.update(action.option_index.to_le_bytes());
        self.0.update(action.option_count.to_le_bytes());
        self.0.update(action.selected_count.to_le_bytes());
        self.0.update(action.min_targets.to_le_bytes());
        self.0.update(action.max_targets.to_le_bytes());
        self.0.update(action.number.to_le_bytes());
        self.0.update(action.minimum.to_le_bytes());
        self.0.update(action.maximum.to_le_bytes());
        self.0.update([action.mana_choice]);
        self.0.update([action.color]);
        self.0.update([action.cast_mode]);
        self.0.update([action.cost_kind]);
        self.0.update([action.optional_cost_choice]);
        self.0.update([action.target_kind]);
        self.0.update([action.target_player]);
        self.0.update(action.ref_start.to_le_bytes());
        self.0.update(action.ref_len.to_le_bytes());
    }

    fn update_ref(&mut self, reference: FlatActionRefV1, object: FlatActionObjectV1) {
        self.0.update(b"R");
        self.0.update(reference.action_index.to_le_bytes());
        self.0.update([flat_action_ref_role_id_v1(reference.role)]);
        self.0.update(reference.order_index.to_le_bytes());
        self.0.update(reference.associated_order.to_le_bytes());
        self.0.update(reference.card_token.to_le_bytes());
        self.0.update(reference.object_index.to_le_bytes());
        // Bind the meaning of object_index, not only its integer slot.
        self.0.update(object.card_token.to_le_bytes());
        self.0.update([object.group as u8]);
        self.0.update(object.actor_visible_ordinal.to_le_bytes());
        self.0.update([object.owner_relative]);
        self.0.update([object.controller_relative]);
        self.0.update([object.zone]);
        self.0.update(object.zone_change_count.to_le_bytes());
    }

    fn finish(self) -> [u8; 16] {
        let digest = self.0.finalize();
        let mut commitment = [0_u8; 16];
        commitment.copy_from_slice(&digest[..16]);
        commitment
    }
}

struct FlatActionCommitmentHasherV2(Sha256);

impl FlatActionCommitmentHasherV2 {
    fn new(actor: PlayerSeatV1, action_count: u32, ref_count: u32, object_count: u16) -> Self {
        #[cfg(test)]
        TEST_FLAT_ACTION_V2_COMMITMENT_CONSTRUCTIONS
            .with(|calls| calls.set(calls.get().saturating_add(1)));
        let mut hash = Sha256::new();
        hash.update(FLAT_ACTION_CANDIDATE_COMMITMENT_DOMAIN_V2);
        hash.update(FLAT_ACTION_DECISION_SLICE_VERSION_V2.to_le_bytes());
        hash.update(FLAT_ACTION_REF_ROLE_MAPPING_VERSION_V2.to_le_bytes());
        hash.update(FLAT_ACTION_CARD_TOKEN_MAPPING_VERSION_V2.to_le_bytes());
        hash.update(FLAT_ACTION_CANDIDATE_COMMITMENT_VERSION_V2.to_le_bytes());
        hash.update(KERNEL_CARDDB_HASH.to_le_bytes());
        hash.update([match actor {
            PlayerSeatV1::P0 => 0,
            PlayerSeatV1::P1 => 1,
        }]);
        hash.update(action_count.to_le_bytes());
        hash.update(ref_count.to_le_bytes());
        hash.update(object_count.to_le_bytes());
        Self(hash)
    }

    fn update_object(&mut self, object_index: u16, object: FlatActionObjectV2) {
        self.0.update(b"O");
        self.0.update(object_index.to_le_bytes());
        self.0.update(object.card_token.to_le_bytes());
        self.0.update([object.group as u8]);
        self.0.update(object.actor_visible_ordinal.to_le_bytes());
        self.0.update([object.owner_relative]);
        self.0.update([object.controller_relative]);
        self.0.update([object.zone]);
        self.0.update(object.zone_change_count.to_le_bytes());
    }

    fn update_action(&mut self, action_index: u32, action: FlatActionCoreV1) {
        self.0.update(b"A");
        self.0.update(action_index.to_le_bytes());
        self.0.update([flat_action_kind_id_v1(action.kind)]);
        self.0.update(action.flags.to_le_bytes());
        self.0.update([action.ability_index]);
        self.0.update([action.remaining]);
        self.0.update([action.mode_index]);
        self.0.update([action.mode_count]);
        self.0.update(action.option_index.to_le_bytes());
        self.0.update(action.option_count.to_le_bytes());
        self.0.update(action.selected_count.to_le_bytes());
        self.0.update(action.min_targets.to_le_bytes());
        self.0.update(action.max_targets.to_le_bytes());
        self.0.update(action.number.to_le_bytes());
        self.0.update(action.minimum.to_le_bytes());
        self.0.update(action.maximum.to_le_bytes());
        self.0.update([action.mana_choice]);
        self.0.update([action.color]);
        self.0.update([action.cast_mode]);
        self.0.update([action.cost_kind]);
        self.0.update([action.optional_cost_choice]);
        self.0.update([action.target_kind]);
        self.0.update([action.target_player]);
        self.0.update(action.ref_start.to_le_bytes());
        self.0.update(action.ref_len.to_le_bytes());
    }

    fn update_ref(&mut self, reference: FlatActionRefV2, object: FlatActionObjectV2) {
        self.0.update(b"R");
        self.0.update(reference.action_index.to_le_bytes());
        self.0.update([flat_action_ref_role_id_v1(reference.role)]);
        self.0.update(reference.order_index.to_le_bytes());
        self.0.update(reference.associated_order.to_le_bytes());
        self.0.update(reference.card_token.to_le_bytes());
        self.0.update(reference.object_index.to_le_bytes());
        self.0.update(object.card_token.to_le_bytes());
        self.0.update([object.group as u8]);
        self.0.update(object.actor_visible_ordinal.to_le_bytes());
        self.0.update([object.owner_relative]);
        self.0.update([object.controller_relative]);
        self.0.update([object.zone]);
        self.0.update(object.zone_change_count.to_le_bytes());
    }

    fn finish(self) -> [u8; 16] {
        let digest = self.0.finalize();
        let mut commitment = [0_u8; 16];
        commitment.copy_from_slice(&digest[..16]);
        commitment
    }
}

#[cfg(test)]
fn flat_canonical_object_index_v1(
    current: &FastActorCurrentDecisionV1,
    state: &crate::state::GameState,
    object: FlatActionObjectV1,
) -> Result<u16, FlatActionDecisionSliceErrorV1> {
    let key = object.canonical_key();
    let mut lower_count = 0_usize;
    let mut exact_count = 0_usize;
    for (object_id, _) in state.objects.iter() {
        let Some(candidate) = flat_current_ref_for_object_v1(current, state, object_id)? else {
            continue;
        };
        match candidate.canonical_key().cmp(&key) {
            std::cmp::Ordering::Less => {
                lower_count = lower_count
                    .checked_add(1)
                    .ok_or(FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
            }
            std::cmp::Ordering::Equal => {
                exact_count = exact_count
                    .checked_add(1)
                    .ok_or(FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
            }
            std::cmp::Ordering::Greater => {}
        }
    }
    if exact_count != 1 {
        return Err(FlatActionDecisionSliceErrorV1::DuplicateCanonicalObject);
    }
    u16::try_from(lower_count).map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)
}

#[cfg(test)]
fn flat_for_each_canonical_object_v1<F>(
    current: &FastActorCurrentDecisionV1,
    state: &crate::state::GameState,
    object_count: usize,
    mut visit: F,
) -> Result<(), FlatActionDecisionSliceErrorV1>
where
    F: FnMut(u16, FlatActionObjectV1) -> Result<(), FlatActionDecisionSliceErrorV1>,
{
    for expected_index in 0..object_count {
        let mut selected = None;
        for (object_id, _) in state.objects.iter() {
            let Some(candidate) = flat_current_ref_for_object_v1(current, state, object_id)? else {
                continue;
            };
            if usize::from(flat_canonical_object_index_v1(current, state, candidate)?)
                == expected_index
                && selected.replace(candidate).is_some()
            {
                return Err(FlatActionDecisionSliceErrorV1::DuplicateCanonicalObject);
            }
        }
        let selected = selected.ok_or(FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
        visit(
            u16::try_from(expected_index)
                .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?,
            selected,
        )?;
    }
    Ok(())
}

fn flat_validate_current_binding_header_v1(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    flat_validate_current_binding_header_akroma_inner(session, current, false)
}
fn flat_validate_current_binding_header_akroma_inner(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
    accept_akroma: bool,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    if crate::faebloom_trick_v43::requires_successor(&session.state, Some(current.actor))
        && (!accept_akroma
            || !matches!(
                session.flat_action_contract_mode,
                FlatActionContractModeV1::FaebloomV43
                    | FlatActionContractModeV1::DivineV44
                    | FlatActionContractModeV1::HunterV45
                    | FlatActionContractModeV1::EatenV46
                    | FlatActionContractModeV1::PandaV47
                    | FlatActionContractModeV1::SeasonV48
                    | FlatActionContractModeV1::ConquerorV49
                    | FlatActionContractModeV1::FakeV50
                    | FlatActionContractModeV1::RavenousV51
                    | FlatActionContractModeV1::ElendaV52
                    | FlatActionContractModeV1::PreparedV57
                    | FlatActionContractModeV1::NextFiveV59
                    | FlatActionContractModeV1::GraveyardReturnV61
                    | FlatActionContractModeV1::CallV62
                    | FlatActionContractModeV1::EndTurnV68
                    | FlatActionContractModeV1::GenesisWaveV69
                    | FlatActionContractModeV1::VivienV70
                    | FlatActionContractModeV1::MuldrothaV71
                    | FlatActionContractModeV1::TinybonesV72
                    | FlatActionContractModeV1::LilianaV73
                    | FlatActionContractModeV1::ChandraV74
                    | FlatActionContractModeV1::KaitoV75
            ))
    {
        return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic);
    }
    if !accept_akroma
        && crate::game_outcome_protection_v1::requires_successor(
            &session.state,
            Some(current.actor),
        )
    {
        return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic);
    }
    if !accept_akroma && session.is_common_v40() {
        return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic);
    }

    if current.environment_revision != session.environment_revision
        || current.bound_policy_step_count != session.policy_step_count
        || current.bound_physical_decision_count != session.physical_decision_count
    {
        return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
    }
    if current.candidates.is_empty() {
        return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation);
    }
    if accept_akroma
        && matches!(
            session.flat_action_contract_mode,
            FlatActionContractModeV1::HunterV45
                | FlatActionContractModeV1::EatenV46
                | FlatActionContractModeV1::PandaV47
                | FlatActionContractModeV1::SeasonV48
                | FlatActionContractModeV1::ConquerorV49
                | FlatActionContractModeV1::FakeV50
                | FlatActionContractModeV1::RavenousV51
                | FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        )
        && session
            .surface
            .validate_hunter_order_header_v45(
                &session.state,
                session.environment_revision,
                &current.origin_decision,
                (current.substep_index, current.substep_count),
            )
            .map_err(|_| FlatActionDecisionSliceErrorV1::InvalidDecisionRelation)?
    {
        if current.origin_decision.actor(&session.state) != Some(current.actor)
            || current.decision_kind != FastActorDecisionKindV1::Surface
        {
            return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation);
        }
        return Ok(());
    }
    flat_validate_current_decision_relations_v1(current, &session.state)
}

/// The combat scan answers a flat-action V2 session offers: the raw
/// `[include: false, include: true]` pair without any answer the policy
/// surface would refuse (`feasible_scan_answers`, the rule fast-actor
/// prevalidation applies), such as declining a goaded creature that is able
/// to attack. A forced step offers its one answer at index 0. Surface
/// decisions pass through unchanged. V1 keeps the raw pair.
fn flat_scan_menu_v2(
    surface: &PolicySurfaceV5,
    state: &crate::state::GameState,
    origin: &PolicyDecisionV5,
    mut candidates: Vec<CorePolicyActionCandidateV1>,
) -> Result<Vec<CorePolicyActionCandidateV1>, String> {
    // An XMage combat decision offers only its feasible options already.
    if !matches!(
        origin,
        PolicyDecisionV5::AttackerInclusion { .. } | PolicyDecisionV5::BlockerInclusion { .. }
    ) {
        return Ok(candidates);
    }
    let feasible = surface.feasible_scan_answers(state, origin)?;
    candidates.retain(|candidate| match candidate.policy_action {
        PolicyActionV5::ChooseAttackerInclusion { include, .. }
        | PolicyActionV5::ChooseBlockerInclusion { include, .. } => feasible[usize::from(include)],
        _ => true,
    });
    Ok(candidates)
}

/// Whether `current` is a V2-mode combat scan step, whose candidates are
/// [`flat_scan_menu_v2`]'s filtered list rather than the raw origin pair.
fn flat_scan_menu_is_filtered_v2(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
) -> bool {
    session.flat_action_contract_mode == FlatActionContractModeV1::V2
        && !matches!(current.origin_decision, PolicyDecisionV5::Surface(_))
}

/// V2 sibling of [`flat_validate_current_binding_header_v1`]. At a combat
/// scan step the shape and origin checks still run on the raw pair,
/// re-derived from `origin_decision` (the technique
/// `flat_action_v3::build_with_extensions` uses), and the live candidates
/// must equal that pair after [`flat_scan_menu_v2`].
fn flat_validate_current_binding_header_v2(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    if !flat_scan_menu_is_filtered_v2(session, current) {
        return flat_validate_current_binding_header_v1(session, current);
    }
    let invalid = || FlatActionDecisionSliceErrorV1::InvalidDecisionRelation;
    if crate::controlled_creature_grants_v1::require_legacy_consumer_supported(&session.state)
        .is_err()
        || crate::game_outcome_protection_v1::requires_successor(
            &session.state,
            Some(current.actor),
        )
    {
        return Err(invalid());
    }
    let raw = core_policy_action_candidates_v5(&current.origin_decision, &session.state)
        .map_err(|_| invalid())?;
    let original = FastActorCurrentDecisionV1 {
        actor: current.actor,
        decision_kind: current.decision_kind,
        origin_decision: current.origin_decision.clone(),
        physical_decision_id: current.physical_decision_id,
        substep_index: current.substep_index,
        substep_count: current.substep_count,
        candidates: raw,
        environment_revision: current.environment_revision,
        bound_policy_step_count: current.bound_policy_step_count,
        bound_physical_decision_count: current.bound_physical_decision_count,
        flat_action_cache: None,
        flat_action_cache_error: None,
        flat_action_cache_v2: None,
        flat_action_cache_error_v2: None,
        liliana_projection_v73: None,
    };
    flat_validate_current_binding_header_v1(session, &original)?;
    flat_validate_origin_decision_v1(&original, &session.state)?;
    let offered = flat_scan_menu_v2(
        &session.surface,
        &session.state,
        &original.origin_decision,
        original.candidates,
    )
    .map_err(|_| invalid())?;
    if offered.is_empty() || offered != current.candidates {
        return Err(invalid());
    }
    Ok(())
}

/// V2 sibling of [`flat_validate_origin_decision_v1`]: a filtered combat scan
/// step's origin was already proven on its raw pair by
/// [`flat_validate_current_binding_header_v2`].
fn flat_validate_origin_decision_v2(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    if flat_scan_menu_is_filtered_v2(session, current) {
        return Ok(());
    }
    flat_validate_origin_decision_v1(current, &session.state)
}

fn flat_action_binding_v1(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
    legal_action_count: u32,
    candidate_order_commitment: [u8; 16],
) -> FlatActionDecisionBindingV1 {
    FlatActionDecisionBindingV1 {
        slice_version: FLAT_ACTION_DECISION_SLICE_VERSION_V1,
        ref_role_mapping_version: FLAT_ACTION_REF_ROLE_MAPPING_VERSION_V1,
        card_token_mapping_version: FLAT_ACTION_CARD_TOKEN_MAPPING_VERSION_V1,
        candidate_commitment_version: FLAT_ACTION_CANDIDATE_COMMITMENT_VERSION_V1,
        card_db_hash: KERNEL_CARDDB_HASH,
        episode_id: session.episode_id,
        environment_revision: session.environment_revision,
        bound_policy_step_count: current.bound_policy_step_count,
        physical_decision_id: current.physical_decision_id,
        bound_physical_decision_count: current.bound_physical_decision_count,
        substep_index: current.substep_index,
        substep_count: current.substep_count,
        acting_player: current.actor.0,
        decision_kind: flat_decision_kind_id_v1(current.decision_kind),
        legal_action_count,
        candidate_order_commitment,
    }
}

fn flat_action_commitment_from_rows_v1(
    actor: PlayerSeatV1,
    actions: &[FlatActionCoreV1],
    refs: &[FlatActionRefV1],
    objects: &[FlatActionObjectV1],
) -> Result<[u8; 16], FlatActionDecisionSliceErrorV1> {
    let action_count = u32::try_from(actions.len())
        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    let ref_count = u32::try_from(refs.len())
        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    let object_count = u16::try_from(objects.len())
        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    let mut commitment =
        FlatActionCommitmentHasherV1::new(actor, action_count, ref_count, object_count);
    for (object_index, object) in objects.iter().copied().enumerate() {
        commitment.update_object(
            u16::try_from(object_index)
                .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?,
            object,
        );
    }
    for (action_index, action) in actions.iter().copied().enumerate() {
        let ref_start = usize::try_from(action.ref_start)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let ref_end = ref_start
            .checked_add(usize::from(action.ref_len))
            .ok_or(FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let action_refs = refs
            .get(ref_start..ref_end)
            .ok_or(FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
        for reference in action_refs.iter().copied() {
            let object = *objects
                .get(usize::from(reference.object_index))
                .ok_or(FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
            commitment.update_ref(reference, object);
        }
        commitment.update_action(
            u32::try_from(action_index)
                .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?,
            action,
        );
    }
    Ok(commitment.finish())
}

fn flat_action_binding_v2(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
    legal_action_count: u32,
    candidate_order_commitment: [u8; 16],
) -> FlatActionDecisionBindingV2 {
    FlatActionDecisionBindingV2 {
        slice_version: FLAT_ACTION_DECISION_SLICE_VERSION_V2,
        ref_role_mapping_version: FLAT_ACTION_REF_ROLE_MAPPING_VERSION_V2,
        card_token_mapping_version: FLAT_ACTION_CARD_TOKEN_MAPPING_VERSION_V2,
        candidate_commitment_version: FLAT_ACTION_CANDIDATE_COMMITMENT_VERSION_V2,
        card_db_hash: KERNEL_CARDDB_HASH,
        episode_id: session.episode_id,
        environment_revision: session.environment_revision,
        bound_policy_step_count: current.bound_policy_step_count,
        physical_decision_id: current.physical_decision_id,
        bound_physical_decision_count: current.bound_physical_decision_count,
        substep_index: current.substep_index,
        substep_count: current.substep_count,
        acting_player: current.actor.0,
        decision_kind: flat_decision_kind_id_v1(current.decision_kind),
        legal_action_count,
        candidate_order_commitment,
    }
}

fn flat_action_commitment_from_rows_v2(
    actor: PlayerSeatV1,
    actions: &[FlatActionCoreV1],
    refs: &[FlatActionRefV2],
    objects: &[FlatActionObjectV2],
) -> Result<[u8; 16], FlatActionDecisionSliceErrorV1> {
    let action_count = u32::try_from(actions.len())
        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    let ref_count = u32::try_from(refs.len())
        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    let object_count = u16::try_from(objects.len())
        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    let mut commitment =
        FlatActionCommitmentHasherV2::new(actor, action_count, ref_count, object_count);
    for (object_index, object) in objects.iter().copied().enumerate() {
        commitment.update_object(
            u16::try_from(object_index)
                .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?,
            object,
        );
    }
    for (action_index, action) in actions.iter().copied().enumerate() {
        let ref_start = usize::try_from(action.ref_start)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let ref_end = ref_start
            .checked_add(usize::from(action.ref_len))
            .ok_or(FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let action_refs = refs
            .get(ref_start..ref_end)
            .ok_or(FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
        for reference in action_refs.iter().copied() {
            let object = *objects
                .get(usize::from(reference.object_index))
                .ok_or(FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
            commitment.update_ref(reference, object);
        }
        commitment.update_action(
            u32::try_from(action_index)
                .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?,
            action,
        );
    }
    Ok(commitment.finish())
}

/// Builds the exact public v1 compact rows from referenced objects only.
///
/// The prior implementation discovered referenced objects by repeatedly
/// walking every arena object. This resolver instead validates each stable
/// reference directly, deduplicates only those referenced objects, sorts the
/// resulting public rows by the unchanged v1 canonical key, and binds the
/// unchanged v1 SHA-256 commitment once when the private decision is created.
fn flat_build_action_cache_v1(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
    reusable: Option<FlatActionDecisionCacheV1>,
) -> Result<FlatActionDecisionCacheV1, FlatActionDecisionSliceErrorV1> {
    #[cfg(test)]
    TEST_FLAT_ACTION_V1_MATERIALIZATIONS.with(|calls| calls.set(calls.get().saturating_add(1)));
    flat_validate_current_binding_header_v1(session, current)?;

    let action_count_u32 = u32::try_from(current.candidates.len())
        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    let actor: PlayerSeatV1 = current.actor.into();
    let (mut actions, mut refs, mut objects, mut unindexed_refs, mut resolved_objects) =
        if let Some(mut reusable) = reusable {
            reusable.actions.clear();
            reusable.refs.clear();
            reusable.objects.clear();
            reusable.scratch_unindexed_refs.clear();
            reusable.scratch_resolved_objects.clear();
            (
                reusable.actions,
                reusable.refs,
                reusable.objects,
                reusable.scratch_unindexed_refs,
                reusable.scratch_resolved_objects,
            )
        } else {
            (
                Vec::with_capacity(current.candidates.len()),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };
    if actions.capacity() < current.candidates.len() {
        actions.reserve(current.candidates.len());
    }

    for (action_index, candidate) in current.candidates.iter().enumerate() {
        flat_validate_semantic_policy_pair_v1(candidate)?;
        let action_index = u32::try_from(action_index)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let ref_start = u32::try_from(unindexed_refs.len())
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let core = flat_action_core_and_refs_v1(
            &candidate.semantic,
            actor,
            ref_start,
            |role, order_index, associated_order, reference| {
                let object =
                    flat_visible_action_object_v1(&session.state, current.actor, reference)?;
                if let Some(previous) = resolved_objects
                    .iter()
                    .find(|candidate| candidate.arena_id == reference.arena_id)
                {
                    if previous.object != object {
                        return Err(FlatActionDecisionSliceErrorV1::InvalidActionReference);
                    }
                } else {
                    if resolved_objects
                        .iter()
                        .any(|candidate| candidate.object.canonical_key() == object.canonical_key())
                    {
                        return Err(FlatActionDecisionSliceErrorV1::DuplicateCanonicalObject);
                    }
                    resolved_objects.push(FlatResolvedActionObjectV1 {
                        arena_id: reference.arena_id,
                        object,
                    });
                }
                unindexed_refs.push(FlatUnindexedActionRefV1 {
                    action_index,
                    role,
                    order_index,
                    associated_order,
                    object,
                });
                Ok(())
            },
        )?;
        actions.push(core);
    }
    flat_validate_origin_decision_v1(current, &session.state)?;

    resolved_objects.sort_unstable_by_key(|candidate| candidate.object.canonical_key());
    if resolved_objects
        .windows(2)
        .any(|pair| pair[0].object.canonical_key() == pair[1].object.canonical_key())
    {
        return Err(FlatActionDecisionSliceErrorV1::DuplicateCanonicalObject);
    }
    objects.extend(resolved_objects.iter().map(|candidate| candidate.object));

    if refs.capacity() < unindexed_refs.len() {
        refs.reserve(unindexed_refs.len());
    }
    for reference in unindexed_refs.iter().copied() {
        let key = reference.object.canonical_key();
        let object_index = objects
            .binary_search_by_key(&key, |candidate| candidate.canonical_key())
            .map_err(|_| FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
        refs.push(FlatActionRefV1 {
            action_index: reference.action_index,
            role: reference.role,
            order_index: reference.order_index,
            associated_order: reference.associated_order,
            card_token: reference.object.card_token,
            object_index: u16::try_from(object_index)
                .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?,
        });
    }
    let commitment = flat_action_commitment_from_rows_v1(actor, &actions, &refs, &objects)?;
    let binding = flat_action_binding_v1(session, current, action_count_u32, commitment);
    unindexed_refs.clear();
    resolved_objects.clear();
    Ok(FlatActionDecisionCacheV1 {
        binding,
        actions,
        refs,
        objects,
        scratch_unindexed_refs: unindexed_refs,
        scratch_resolved_objects: resolved_objects,
    })
}

/// Authoritative eager builder for every active decision.
fn flat_build_action_cache_v2(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
    reusable: Option<FlatActionDecisionCacheV2>,
) -> Result<FlatActionDecisionCacheV2, FlatActionDecisionSliceErrorV1> {
    flat_validate_current_binding_header_v2(session, current)?;
    let action_count_u32 = u32::try_from(current.candidates.len())
        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    let actor: PlayerSeatV1 = current.actor.into();
    let pending_source =
        crate::rl::public_pending_opponent_hand_source_v2(&session.state, current.actor)
            .map_err(|_| FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
    let (mut actions, mut refs, mut objects, mut unindexed_refs, mut resolved_objects) =
        if let Some(mut reusable) = reusable {
            reusable.actions.clear();
            reusable.refs.clear();
            reusable.objects.clear();
            reusable.scratch_unindexed_refs.clear();
            reusable.scratch_resolved_objects.clear();
            (
                reusable.actions,
                reusable.refs,
                reusable.objects,
                reusable.scratch_unindexed_refs,
                reusable.scratch_resolved_objects,
            )
        } else {
            (
                Vec::with_capacity(current.candidates.len()),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };
    if actions.capacity() < current.candidates.len() {
        actions.reserve(current.candidates.len());
    }

    for (action_index, candidate) in current.candidates.iter().enumerate() {
        flat_validate_semantic_policy_pair_v1(candidate)?;
        let action_index = u32::try_from(action_index)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let ref_start = u32::try_from(unindexed_refs.len())
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let core = flat_action_core_and_refs_v1(
            &candidate.semantic,
            actor,
            ref_start,
            |role, order_index, associated_order, reference| {
                let object = flat_action_object_with_pending_hand_source_v2(
                    &session.state,
                    current.actor,
                    role,
                    reference,
                    pending_source.as_ref(),
                )?;
                if let Some(previous) = resolved_objects
                    .iter()
                    .find(|candidate| candidate.arena_id == reference.arena_id)
                {
                    if previous.object != object {
                        return Err(FlatActionDecisionSliceErrorV1::InvalidActionReference);
                    }
                } else {
                    if resolved_objects
                        .iter()
                        .any(|candidate| candidate.object.canonical_key() == object.canonical_key())
                    {
                        return Err(FlatActionDecisionSliceErrorV1::DuplicateCanonicalObject);
                    }
                    resolved_objects.push(FlatResolvedActionObjectV2 {
                        arena_id: reference.arena_id,
                        object,
                    });
                }
                unindexed_refs.push(FlatUnindexedActionRefV2 {
                    action_index,
                    role,
                    order_index,
                    associated_order,
                    object,
                });
                Ok(())
            },
        )?;
        actions.push(core);
    }
    flat_validate_origin_decision_v2(session, current)?;

    resolved_objects.sort_unstable_by_key(|candidate| candidate.object.canonical_key());
    if resolved_objects
        .windows(2)
        .any(|pair| pair[0].object.canonical_key() == pair[1].object.canonical_key())
    {
        return Err(FlatActionDecisionSliceErrorV1::DuplicateCanonicalObject);
    }
    objects.extend(resolved_objects.iter().map(|candidate| candidate.object));
    if refs.capacity() < unindexed_refs.len() {
        refs.reserve(unindexed_refs.len());
    }
    for reference in unindexed_refs.iter().copied() {
        let key = reference.object.canonical_key();
        let object_index = objects
            .binary_search_by_key(&key, |candidate| candidate.canonical_key())
            .map_err(|_| FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
        refs.push(FlatActionRefV2 {
            action_index: reference.action_index,
            role: reference.role,
            order_index: reference.order_index,
            associated_order: reference.associated_order,
            card_token: reference.object.card_token,
            object_index: u16::try_from(object_index)
                .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?,
        });
    }
    let commitment = flat_action_commitment_from_rows_v2(actor, &actions, &refs, &objects)?;
    let binding = flat_action_binding_v2(session, current, action_count_u32, commitment);
    unindexed_refs.clear();
    resolved_objects.clear();
    Ok(FlatActionDecisionCacheV2 {
        binding,
        actions,
        refs,
        objects,
        scratch_unindexed_refs: unindexed_refs,
        scratch_resolved_objects: resolved_objects,
    })
}

fn flat_install_action_cache_build_result_v1(
    current: &mut FastActorCurrentDecisionV1,
    result: Result<FlatActionDecisionCacheV1, FlatActionDecisionSliceErrorV1>,
) {
    current.flat_action_cache = None;
    current.flat_action_cache_error = None;
    match result {
        Ok(cache) => current.flat_action_cache = Some(cache),
        Err(error) => current.flat_action_cache_error = Some(error),
    }
}

fn flat_install_action_cache_build_result_v2(
    current: &mut FastActorCurrentDecisionV1,
    result: Result<FlatActionDecisionCacheV2, FlatActionDecisionSliceErrorV1>,
) {
    current.flat_action_cache_v2 = None;
    current.flat_action_cache_error_v2 = None;
    match result {
        Ok(cache) => current.flat_action_cache_v2 = Some(cache),
        Err(error) => current.flat_action_cache_error_v2 = Some(error),
    }
}

/// Revalidates the live private decision against its exact cached public rows
/// without rescanning the arena or recomputing SHA-256. This pass is
/// allocation-free and touches only current candidates and their references.
fn flat_validate_action_cache_v1(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
    cache: &FlatActionDecisionCacheV1,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    flat_validate_current_binding_header_v1(session, current)?;
    let actor: PlayerSeatV1 = current.actor.into();
    // Preserve the v1 fail-closed error precedence: first validate every
    // semantic/policy pair and visible reference, then validate the exact
    // origin context, and only then compare compact rows with the cache.
    let mut validated_ref_count = 0_usize;
    for candidate in &current.candidates {
        flat_validate_semantic_policy_pair_v1(candidate)?;
        let ref_start = u32::try_from(validated_ref_count)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let core = flat_action_core_and_refs_v1(
            &candidate.semantic,
            actor,
            ref_start,
            |_, _, _, reference| {
                flat_visible_action_object_v1(&session.state, current.actor, reference)?;
                Ok(())
            },
        )?;
        validated_ref_count = validated_ref_count
            .checked_add(usize::from(core.ref_len))
            .ok_or(FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    }
    flat_validate_origin_decision_v1(current, &session.state)?;

    let mut ref_cursor = 0_usize;
    for (action_index, candidate) in current.candidates.iter().enumerate() {
        let action_index_u32 = u32::try_from(action_index)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let ref_start = u32::try_from(ref_cursor)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let core = flat_action_core_and_refs_v1(
            &candidate.semantic,
            actor,
            ref_start,
            |role, order_index, associated_order, reference| {
                let object =
                    flat_visible_action_object_v1(&session.state, current.actor, reference)?;
                let key = object.canonical_key();
                let object_index = cache
                    .objects
                    .binary_search_by_key(&key, |candidate| candidate.canonical_key())
                    .map_err(|_| FlatActionDecisionSliceErrorV1::CorruptCurrentBinding)?;
                let actual = FlatActionRefV1 {
                    action_index: action_index_u32,
                    role,
                    order_index,
                    associated_order,
                    card_token: object.card_token,
                    object_index: u16::try_from(object_index)
                        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?,
                };
                if cache.refs.get(ref_cursor).copied() != Some(actual) {
                    return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
                }
                ref_cursor = ref_cursor
                    .checked_add(1)
                    .ok_or(FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
                Ok(())
            },
        )?;
        if cache.actions.get(action_index).copied() != Some(core) {
            return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
        }
    }
    if validated_ref_count != ref_cursor
        || ref_cursor != cache.refs.len()
        || current.candidates.len() != cache.actions.len()
        || cache
            .objects
            .windows(2)
            .any(|pair| pair[0].canonical_key() >= pair[1].canonical_key())
    {
        return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
    }
    let legal_action_count = u32::try_from(current.candidates.len())
        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    let expected_binding = flat_action_binding_v1(
        session,
        current,
        legal_action_count,
        cache.binding.candidate_order_commitment,
    );
    if cache.binding != expected_binding {
        return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
    }
    Ok(())
}

/// Consume-side validation of the same private cache. All failures collapse
/// to a stale binding at the public boundary, so this path can compare live
/// rows while it validates them instead of repeating encode's error-precedence
/// pass. It remains refs-only, allocation-free, and SHA-free.
fn flat_validate_action_cache_for_consume_v1(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
    cache: &FlatActionDecisionCacheV1,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    flat_validate_current_binding_header_v1(session, current)?;
    let actor: PlayerSeatV1 = current.actor.into();
    let mut ref_cursor = 0_usize;
    for (action_index, candidate) in current.candidates.iter().enumerate() {
        flat_validate_semantic_policy_pair_v1(candidate)?;
        let action_index_u32 = u32::try_from(action_index)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let ref_start = u32::try_from(ref_cursor)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let core = flat_action_core_and_refs_v1(
            &candidate.semantic,
            actor,
            ref_start,
            |role, order_index, associated_order, reference| {
                let object =
                    flat_visible_action_object_v1(&session.state, current.actor, reference)?;
                let key = object.canonical_key();
                let object_index = cache
                    .objects
                    .binary_search_by_key(&key, |candidate| candidate.canonical_key())
                    .map_err(|_| FlatActionDecisionSliceErrorV1::CorruptCurrentBinding)?;
                let actual = FlatActionRefV1 {
                    action_index: action_index_u32,
                    role,
                    order_index,
                    associated_order,
                    card_token: object.card_token,
                    object_index: u16::try_from(object_index)
                        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?,
                };
                if cache.refs.get(ref_cursor).copied() != Some(actual) {
                    return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
                }
                ref_cursor = ref_cursor
                    .checked_add(1)
                    .ok_or(FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
                Ok(())
            },
        )?;
        if cache.actions.get(action_index).copied() != Some(core) {
            return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
        }
    }
    flat_validate_origin_decision_v1(current, &session.state)?;
    if ref_cursor != cache.refs.len()
        || current.candidates.len() != cache.actions.len()
        || cache
            .objects
            .windows(2)
            .any(|pair| pair[0].canonical_key() >= pair[1].canonical_key())
    {
        return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
    }
    let legal_action_count = u32::try_from(current.candidates.len())
        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    if cache.binding
        != flat_action_binding_v1(
            session,
            current,
            legal_action_count,
            cache.binding.candidate_order_commitment,
        )
    {
        return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
    }
    Ok(())
}

fn flat_validate_action_cache_v2(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
    cache: &FlatActionDecisionCacheV2,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    flat_validate_current_binding_header_v2(session, current)?;
    let actor: PlayerSeatV1 = current.actor.into();
    let pending_source =
        crate::rl::public_pending_opponent_hand_source_v2(&session.state, current.actor)
            .map_err(|_| FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
    let mut validated_ref_count = 0_usize;
    for candidate in &current.candidates {
        flat_validate_semantic_policy_pair_v1(candidate)?;
        let ref_start = u32::try_from(validated_ref_count)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let core = flat_action_core_and_refs_v1(
            &candidate.semantic,
            actor,
            ref_start,
            |role, _, _, reference| {
                flat_action_object_with_pending_hand_source_v2(
                    &session.state,
                    current.actor,
                    role,
                    reference,
                    pending_source.as_ref(),
                )?;
                Ok(())
            },
        )?;
        validated_ref_count = validated_ref_count
            .checked_add(usize::from(core.ref_len))
            .ok_or(FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    }
    flat_validate_origin_decision_v2(session, current)?;

    let mut ref_cursor = 0_usize;
    for (action_index, candidate) in current.candidates.iter().enumerate() {
        let action_index_u32 = u32::try_from(action_index)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let ref_start = u32::try_from(ref_cursor)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let core = flat_action_core_and_refs_v1(
            &candidate.semantic,
            actor,
            ref_start,
            |role, order_index, associated_order, reference| {
                let object = flat_action_object_with_pending_hand_source_v2(
                    &session.state,
                    current.actor,
                    role,
                    reference,
                    pending_source.as_ref(),
                )?;
                let object_index = cache
                    .objects
                    .binary_search_by_key(&object.canonical_key(), |candidate| {
                        candidate.canonical_key()
                    })
                    .map_err(|_| FlatActionDecisionSliceErrorV1::CorruptCurrentBinding)?;
                let actual = FlatActionRefV2 {
                    action_index: action_index_u32,
                    role,
                    order_index,
                    associated_order,
                    card_token: object.card_token,
                    object_index: u16::try_from(object_index)
                        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?,
                };
                if cache.refs.get(ref_cursor).copied() != Some(actual) {
                    return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
                }
                ref_cursor = ref_cursor
                    .checked_add(1)
                    .ok_or(FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
                Ok(())
            },
        )?;
        if cache.actions.get(action_index).copied() != Some(core) {
            return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
        }
    }
    if validated_ref_count != ref_cursor
        || ref_cursor != cache.refs.len()
        || current.candidates.len() != cache.actions.len()
        || cache
            .objects
            .windows(2)
            .any(|pair| pair[0].canonical_key() >= pair[1].canonical_key())
        || cache
            .objects
            .iter()
            .any(|object| !(1..=65_536).contains(&object.card_token))
        || cache.refs.iter().any(|reference| {
            !(1..=65_536).contains(&reference.card_token)
                || cache
                    .objects
                    .get(usize::from(reference.object_index))
                    .is_none_or(|object| object.card_token != reference.card_token)
        })
    {
        return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
    }
    let legal_action_count = u32::try_from(current.candidates.len())
        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    if cache.binding
        != flat_action_binding_v2(
            session,
            current,
            legal_action_count,
            cache.binding.candidate_order_commitment,
        )
    {
        return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
    }
    Ok(())
}

/// Frozen correctness-first reference retained only for parity tests.
///
/// This deliberately repeats whole-arena scans and nested canonical-index
/// scans. Production encode and consume must never call it.
#[cfg(test)]
fn flat_action_reference_preflight_v1(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
) -> Result<FlatActionPreflightV1, FlatActionDecisionSliceErrorV1> {
    if current.environment_revision != session.environment_revision
        || current.bound_policy_step_count != session.policy_step_count
        || current.bound_physical_decision_count != session.physical_decision_count
    {
        return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
    }
    if current.candidates.is_empty() {
        return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation);
    }
    flat_validate_current_decision_relations_v1(current, &session.state)?;

    let action_count = current.candidates.len();
    let action_count_u32 = u32::try_from(action_count)
        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    let actor: PlayerSeatV1 = current.actor.into();
    let mut ref_count = 0_usize;
    for candidate in &current.candidates {
        flat_validate_semantic_policy_pair_v1(candidate)?;
        let ref_start = u32::try_from(ref_count)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let core = flat_action_core_and_refs_v1(
            &candidate.semantic,
            actor,
            ref_start,
            |_, _, _, reference| {
                flat_visible_action_object_v1(&session.state, current.actor, reference)?;
                Ok(())
            },
        )?;
        ref_count = ref_count
            .checked_add(usize::from(core.ref_len))
            .ok_or(FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    }
    flat_validate_origin_decision_v1(current, &session.state)?;
    let ref_count_u32 = u32::try_from(ref_count)
        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;

    let mut object_count = 0_usize;
    for (object_id, _) in session.state.objects.iter() {
        let Some(row) = flat_current_ref_for_object_v1(current, &session.state, object_id)? else {
            continue;
        };
        for (prior_id, _) in session.state.objects.iter() {
            if prior_id >= object_id {
                break;
            }
            if flat_current_ref_for_object_v1(current, &session.state, prior_id)?
                .is_some_and(|prior| prior.canonical_key() == row.canonical_key())
            {
                return Err(FlatActionDecisionSliceErrorV1::DuplicateCanonicalObject);
            }
        }
        object_count = object_count
            .checked_add(1)
            .ok_or(FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    }
    let object_count_u16 = u16::try_from(object_count)
        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;

    let mut commitment =
        FlatActionCommitmentHasherV1::new(actor, action_count_u32, ref_count_u32, object_count_u16);
    flat_for_each_canonical_object_v1(
        current,
        &session.state,
        object_count,
        |object_index, object| {
            commitment.update_object(object_index, object);
            Ok(())
        },
    )?;
    let mut ref_cursor = 0_usize;
    for (action_index, candidate) in current.candidates.iter().enumerate() {
        let action_index_u32 = u32::try_from(action_index)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let ref_start = u32::try_from(ref_cursor)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let core = flat_action_core_and_refs_v1(
            &candidate.semantic,
            actor,
            ref_start,
            |role, order_index, associated_order, reference| {
                let object =
                    flat_visible_action_object_v1(&session.state, current.actor, reference)?;
                let object_index = flat_canonical_object_index_v1(current, &session.state, object)?;
                commitment.update_ref(
                    FlatActionRefV1 {
                        action_index: action_index_u32,
                        role,
                        order_index,
                        associated_order,
                        card_token: object.card_token,
                        object_index,
                    },
                    object,
                );
                ref_cursor = ref_cursor
                    .checked_add(1)
                    .ok_or(FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
                Ok(())
            },
        )?;
        commitment.update_action(action_index_u32, core);
    }
    if ref_cursor != ref_count {
        return Err(FlatActionDecisionSliceErrorV1::InvalidActionReference);
    }

    Ok(FlatActionPreflightV1 {
        binding: FlatActionDecisionBindingV1 {
            slice_version: FLAT_ACTION_DECISION_SLICE_VERSION_V1,
            ref_role_mapping_version: FLAT_ACTION_REF_ROLE_MAPPING_VERSION_V1,
            card_token_mapping_version: FLAT_ACTION_CARD_TOKEN_MAPPING_VERSION_V1,
            candidate_commitment_version: FLAT_ACTION_CANDIDATE_COMMITMENT_VERSION_V1,
            card_db_hash: KERNEL_CARDDB_HASH,
            episode_id: session.episode_id,
            environment_revision: session.environment_revision,
            bound_policy_step_count: current.bound_policy_step_count,
            physical_decision_id: current.physical_decision_id,
            bound_physical_decision_count: current.bound_physical_decision_count,
            substep_index: current.substep_index,
            substep_count: current.substep_count,
            acting_player: current.actor.0,
            decision_kind: flat_decision_kind_id_v1(current.decision_kind),
            legal_action_count: action_count_u32,
            candidate_order_commitment: commitment.finish(),
        },
        action_count,
        ref_count,
        object_count,
    })
}

#[cfg(test)]
fn flat_action_reference_materialization_v1(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
) -> Result<FlatActionDecisionCacheV1, FlatActionDecisionSliceErrorV1> {
    let preflight = flat_action_reference_preflight_v1(session, current)?;
    let actor: PlayerSeatV1 = current.actor.into();
    let mut objects = vec![FlatActionObjectV1::default(); preflight.object_count];
    let mut object_cursor = 0_usize;
    for (object_id, _) in session.state.objects.iter() {
        if let Some(row) = flat_current_ref_for_object_v1(current, &session.state, object_id)? {
            objects[object_cursor] = row;
            object_cursor += 1;
        }
    }
    objects.sort_unstable_by_key(|row| row.canonical_key());

    let mut actions = vec![FlatActionCoreV1::default(); preflight.action_count];
    let mut refs = vec![FlatActionRefV1::default(); preflight.ref_count];
    let mut ref_cursor = 0_usize;
    for (action_index, candidate) in current.candidates.iter().enumerate() {
        let action_index_u32 = u32::try_from(action_index)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let ref_start = u32::try_from(ref_cursor)
            .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
        let core = flat_action_core_and_refs_v1(
            &candidate.semantic,
            actor,
            ref_start,
            |role, order_index, associated_order, reference| {
                let object =
                    flat_visible_action_object_v1(&session.state, current.actor, reference)?;
                let object_index = objects
                    .iter()
                    .position(|candidate| *candidate == object)
                    .ok_or(FlatActionDecisionSliceErrorV1::InvalidActionReference)?;
                refs[ref_cursor] = FlatActionRefV1 {
                    action_index: action_index_u32,
                    role,
                    order_index,
                    associated_order,
                    card_token: object.card_token,
                    object_index: u16::try_from(object_index)
                        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?,
                };
                ref_cursor += 1;
                Ok(())
            },
        )?;
        actions[action_index] = core;
    }
    if object_cursor != preflight.object_count || ref_cursor != preflight.ref_count {
        return Err(FlatActionDecisionSliceErrorV1::InvalidActionReference);
    }
    Ok(FlatActionDecisionCacheV1 {
        binding: preflight.binding,
        actions,
        refs,
        objects,
        scratch_unindexed_refs: Vec::new(),
        scratch_resolved_objects: Vec::new(),
    })
}

fn flat_validate_expected_decision_v1(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
    expected: FastActorDecisionV1,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    flat_validate_expected_decision_akroma_inner(session, current, expected, false)
}
fn flat_validate_expected_decision_akroma_inner(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
    expected: FastActorDecisionV1,
    accept_akroma: bool,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    flat_validate_expected_decision_numeric_domain(session, current, expected, accept_akroma, false)
}

/// V51 carries native counter/damage widths in its exact battlefield rows.
/// Its caller still validates the complete ordered observation and binding.
fn flat_validate_expected_decision_ravenous_v51(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
    expected: FastActorDecisionV1,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    flat_validate_expected_decision_numeric_domain(session, current, expected, true, true)
}

fn flat_validate_expected_decision_numeric_domain(
    session: &FastActorSessionV1,
    current: &FastActorCurrentDecisionV1,
    expected: FastActorDecisionV1,
    accept_akroma: bool,
    exact_battlefield_v51: bool,
) -> Result<(), FlatActionDecisionSliceErrorV1> {
    if !accept_akroma
        && crate::game_outcome_protection_v1::requires_successor(
            &session.state,
            Some(current.actor),
        )
    {
        return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic);
    }
    if !accept_akroma && session.is_common_v40() {
        return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic);
    }

    if expected.episode_id != session.episode_id {
        return Err(FlatActionDecisionSliceErrorV1::StaleEpisodeBinding);
    }
    if expected.environment_revision != session.environment_revision {
        return Err(FlatActionDecisionSliceErrorV1::StaleEnvironmentRevision);
    }
    let legal_action_count = u32::try_from(current.candidates.len())
        .map_err(|_| FlatActionDecisionSliceErrorV1::CheckedIntegerRange)?;
    if expected.step != session.policy_step_count
        || expected.physical_decision_id != current.physical_decision_id
        || expected.substep_index != current.substep_index
        || expected.substep_count != current.substep_count
        || expected.acting_player != PlayerSeatV1::from(current.actor)
        || expected.decision_kind != current.decision_kind
        || expected.legal_action_count != legal_action_count
    {
        return Err(FlatActionDecisionSliceErrorV1::DecisionMetadataMismatch);
    }
    // The frozen flat formats cannot represent these extended mechanics or
    // numeric ranges. Refuse before publishing any incomplete buffers.
    if crate::twinflame_tyrant_v1::requires_successor(&session.state)
        && !matches!(
            session.flat_action_contract_mode,
            FlatActionContractModeV1::TwinflameV38
                | FlatActionContractModeV1::AkromaV40
                | FlatActionContractModeV1::LimitedCommonV1
                | FlatActionContractModeV1::AjaniV42
                | FlatActionContractModeV1::FaebloomV43
                | FlatActionContractModeV1::DivineV44
                | FlatActionContractModeV1::HunterV45
                | FlatActionContractModeV1::EatenV46
                | FlatActionContractModeV1::PandaV47
                | FlatActionContractModeV1::SeasonV48
                | FlatActionContractModeV1::ConquerorV49
                | FlatActionContractModeV1::FakeV50
                | FlatActionContractModeV1::RavenousV51
                | FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        )
    {
        return Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation);
    }
    if crate::text_color_change_v1::requires_successor(&session.state) {
        return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic);
    }
    if (crate::fishing_pole_v39::lifecycle::requires_successor(&session.state) && session.flat_action_contract_mode != FlatActionContractModeV1::FishingPoleV39 && !session.is_common_v40())
        || (crate::inspiration_observation_v1::requires_successor(&session.state) && session.flat_action_contract_mode != FlatActionContractModeV1::InspirationV37 && !session.is_common_v40())
        || (crate::krenko_v1::requires_successor(&session.state)
        && session.flat_action_contract_mode != FlatActionContractModeV1::KrenkoV34 && !session.is_common_v40())
        || (crate::zul_ashur_v1::requires_successor(&session.state) && session.flat_action_contract_mode != FlatActionContractModeV1::ZulAshurV35 && !session.is_common_v40())
        || (crate::heraldic_banner_v1::requires_successor(&session.state)
        && session.flat_action_contract_mode != FlatActionContractModeV1::BannerV36 && !session.is_common_v40())
        || (crate::fiery_annihilation_v1::requires_successor(&session.state)
        && session.flat_action_contract_mode != FlatActionContractModeV1::FieryV33 && !session.is_common_v40())
        || (crate::combat_static_rules_v1::requires_successor(&session.state)
        && session.flat_action_contract_mode != FlatActionContractModeV1::JuggernautV25 && !session.is_common_v40())
        || (!exact_battlefield_v51 && session.state.objects.iter().any(|(_, object)| {
        i16::try_from(object.counters.plus1_plus1).is_err()
            || u16::try_from(object.damage).is_err()
    })) || (session.state.planeswalkers_v1.is_some() && !session.is_common_v40())
        || (session.state.trigger_uses_v1.is_some()
            && !(session.flat_action_contract_mode == FlatActionContractModeV1::KaitoV75
                && session.surface.limited_appendix_v1() == LimitedAppendixV1::FullPool))
        || session.state.engine.active_replacements.iter().any(|replacement| {
            match replacement.kind {
                crate::event::ReplacementEffectKind::PreventCombatDamageToObjectUntilEndOfTurn { .. } => !matches!(session.flat_action_contract_mode,FlatActionContractModeV1::TwinflameV38|FlatActionContractModeV1::AkromaV40|FlatActionContractModeV1::LimitedCommonV1|FlatActionContractModeV1::AjaniV42|FlatActionContractModeV1::FaebloomV43|FlatActionContractModeV1::DivineV44|FlatActionContractModeV1::HunterV45|FlatActionContractModeV1::EatenV46|FlatActionContractModeV1::PandaV47|FlatActionContractModeV1::SeasonV48 | FlatActionContractModeV1::ConquerorV49 | FlatActionContractModeV1::FakeV50
                | FlatActionContractModeV1::RavenousV51
                | FlatActionContractModeV1::ElendaV52 | FlatActionContractModeV1::PreparedV57 | FlatActionContractModeV1::NextFiveV59 | FlatActionContractModeV1::GraveyardReturnV61 | FlatActionContractModeV1::CallV62 | FlatActionContractModeV1::EndTurnV68 | FlatActionContractModeV1::GenesisWaveV69 | FlatActionContractModeV1::VivienV70
| FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72 | FlatActionContractModeV1::LilianaV73 | FlatActionContractModeV1::ChandraV74 | FlatActionContractModeV1::KaitoV75),
                crate::event::ReplacementEffectKind::ExileIfDiesUntilEndOfTurnV1 { .. } => session.flat_action_contract_mode != FlatActionContractModeV1::FieryV33 && !session.is_common_v40(),
                _ => false,
            }
        })
    {
        return Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic);
    }
    Ok(())
}

/// One-use proof that an action came from the private fast actor's exact
/// current candidate vector. Its constructor is private to this module; the
/// policy surface can consume it but no sibling module can forge one from an
/// arbitrary `PolicyActionV5`.
pub(crate) struct FastActorCurrentCandidateProofV1 {
    owner_surface: *const PolicySurfaceV5,
    action: PolicyActionV5,
    current_revision: u64,
    next_revision: u64,
}

impl FastActorCurrentCandidateProofV1 {
    fn from_current(
        surface: &PolicySurfaceV5,
        current: &FastActorCurrentDecisionV1,
        selected_index: usize,
        next_revision: u64,
    ) -> Option<Self> {
        let selected = current.candidates.get(selected_index)?;
        Some(Self {
            owner_surface: std::ptr::from_ref(surface),
            action: selected.policy_action.clone(),
            current_revision: current.environment_revision,
            next_revision,
        })
    }

    pub(crate) fn into_parts(self) -> (*const PolicySurfaceV5, PolicyActionV5, u64, u64) {
        (
            self.owner_surface,
            self.action,
            self.current_revision,
            self.next_revision,
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FastActorApplyPathV1 {
    InPlace,
    #[cfg(test)]
    CloneReference,
}

/// Which answers a session offers at a combat scan step. JSONL sessions keep
/// the original `[include: false, include: true]` pair, which Python's V5
/// encoder (`features.py`) requires; in-process sessions offer only the
/// answers that keep a legal completion of the declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScanMenuV1 {
    OriginalPair,
    LegalAnswersOnly,
}

#[cfg(feature = "limited-fdn-fixtures")]
#[derive(Clone)]
struct LimitedTriggerOrderV1 {
    player: PlayerId,
    pending: Vec<crate::trigger::PendingTrigger>,
    ordered_prefix: Vec<usize>,
}

#[derive(Clone)]
pub struct RlEpisodeSessionV1 {
    deck_ids: SessionDeckIdsV1,
    deck_hashes: SessionDeckHashesV1,
    episode_id: u64,
    max_physical_decisions: u64,
    max_policy_steps: u64,
    max_stack_objects: Option<u32>,
    state: crate::state::GameState,
    surface: PolicySurfaceV5,
    environment_revision: u64,
    policy_step_count: u64,
    physical_decision_count: u64,
    current: Option<CurrentDecisionV1>,
    terminal: Option<RlSessionTerminalV1>,
    scan_menu: ScanMenuV1,
    #[cfg(feature = "limited-fdn-fixtures")]
    limited_incremental_trigger_order: bool,
    #[cfg(feature = "limited-fdn-fixtures")]
    limited_trigger_order: Option<LimitedTriggerOrderV1>,
}

#[derive(Clone)]
pub struct RlEpisodeSessionSnapshotV5(RlEpisodeSessionV1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlatActionContractModeV1 {
    V1,
    V2,
    V3,
    HumanV8,
    V5,
    HeartfireHistoryV1,
    SowerV14,
    HeartfireV12,
    WildwoodV16,
    FrenziedV15,
    AuthorityV17,
    EmploymentV18,
    CerberusV19,
    LibrarianV20,
    RaidEntryV21,
    ExtraTurnV23,
    JuggernautV25,
    AshrootV27,
    BanishingV26,
    StromkirkV28,
    GourmandV29,
    GarrukV30,
    CrystalV22,
    ArahboV31,
    StrongboxV32,
    FieryV33,
    KrenkoV34,
    ZulAshurV35,
    BannerV36,
    InspirationV37,
    AkromaV40,
    FishingPoleV39,
    TwinflameV38,
    LimitedCommonV1,
    AjaniV42,
    FaebloomV43,
    DivineV44,
    HunterV45,
    EatenV46,
    PandaV47,
    SeasonV48,
    ConquerorV49,
    FakeV50,
    RavenousV51,
    ElendaV52,
    PreparedV57,
    NextFiveV59,
    GraveyardReturnV61,
    CallV62,
    EndTurnV68,
    GenesisWaveV69,
    VivienV70,
    MuldrothaV71,
    TinybonesV72,
    LilianaV73,
    ChandraV74,
    KaitoV75,
    /// Rules-only Limited self-play (`rules_only_v1`): no consumer contract.
    RulesOnlyV1,
}

/// In-process actor lane that preserves the v5 policy surface and transition
/// semantics while omitting observations, visible hashes, stable/display
/// strings, and all JSON/Python work.
#[derive(Clone)]
pub struct FastActorSessionV1 {
    deck_ids: SessionDeckIdsV1,
    deck_hashes: SessionDeckHashesV1,
    episode_id: u64,
    max_physical_decisions: u64,
    max_policy_steps: u64,
    max_stack_objects: Option<u32>,
    state: crate::state::GameState,
    surface: PolicySurfaceV5,
    environment_revision: u64,
    policy_step_count: u64,
    physical_decision_count: u64,
    current: Option<FastActorCurrentDecisionV1>,
    flat_action_contract_mode: FlatActionContractModeV1,
    // Only enabled on a private, non-stepping encoding copy by the opt-in adapter.
    v3_spell_target_reference_adapter: bool,
    #[cfg(feature = "gameplay-decision-trace-v1")]
    trace_pending: crate::gameplay_trace_v1::TraceSlot,
    flat_action_cache_spare: Option<FlatActionDecisionCacheV1>,
    flat_action_cache_spare_v2: Option<FlatActionDecisionCacheV2>,
    /// Opt-in Pauper London opening (`pauper_london_v1`). None for every
    /// existing constructor, which keeps every existing transition.
    pauper_london_v1: Option<Box<pauper_london_v1::PauperLondonSessionV1>>,
    terminal: Option<RlSessionTerminalV1>,
}

impl FastActorSessionV1 {
    /// The W1 information-set import (`infoset_v1`): a session around an
    /// exported canonical state. Deck identities, limits and the contract
    /// mode are public and come from `template`; the episode id and the
    /// environment revision are constants, and both decision counters are
    /// the viewer's own decision index (design 6.8).
    #[cfg(test)]
    pub(crate) fn import_infoset_v1(
        template: &FastActorSessionV1,
        state: crate::state::GameState,
        own_decision_index: u64,
    ) -> FastActorSessionV1 {
        Self::import_infoset_with_surface_v1(
            template,
            state,
            own_decision_index,
            template.surface.infoset_context_v1(),
        )
    }

    /// The session surface's carried context (see `SurfaceContextV1`).
    #[cfg(test)]
    pub(crate) fn surface_context_v1(&self) -> Option<crate::policy_surface_v5::SurfaceContextV1> {
        self.surface.infoset_context_v1()
    }

    /// The context a payload carries (amendment 43.1): as
    /// `surface_context_v1`, and during a combat scan with its combat record
    /// renamed through `ids` (native object id to canonical arena index).
    /// None if a combat object has no canonical index.
    pub(crate) fn payload_surface_context_v1(
        &self,
        ids: &std::collections::BTreeMap<u64, u64>,
    ) -> Option<crate::policy_surface_v5::SurfaceContextV1> {
        let mut context = self.surface.infoset_context_with_combat_v1()?;
        if let Some(combat) = &context.combat {
            let renamed = combat.rename(|o| {
                ids.get(&u64::from(o.0))
                    .and_then(|n| u32::try_from(*n).ok())
                    .map(ObjectId)
            })?;
            context.combat = Some(renamed);
        }
        if let Some(discard) = &context.discard {
            let renamed = discard.rename(|o| {
                ids.get(&u64::from(o.0))
                    .and_then(|n| u32::try_from(*n).ok())
                    .map(ObjectId)
            })?;
            context.discard = Some(renamed);
        }
        if let Some(card) = context.madness_reprompt {
            // Only during the madness announcement itself (amendment 43.9).
            if self
                .state
                .engine
                .pending_cast
                .as_ref()
                .is_none_or(|p| p.spell != card)
            {
                return None;
            }
            let renamed = ids
                .get(&u64::from(card.0))
                .and_then(|n| u32::try_from(*n).ok())
                .map(ObjectId)?;
            context.madness_reprompt = Some(renamed);
        }
        Some(context)
    }

    /// Why a payload cannot carry the surface: the R2 subclass the bridge
    /// sends (amendment 43.1 part 2).
    pub(crate) fn payload_refusal_detail_v1(&self, viewer: crate::ids::PlayerId) -> &'static str {
        self.surface.payload_refusal_detail_v1(viewer)
    }

    /// A restored combat scan (amendment 43.1) admits a legal declaration.
    pub(crate) fn validate_restored_combat_scan_v1(&self) -> Result<(), String> {
        self.surface
            .validate_restored_combat_scan_v1(self.game_state())
    }

    /// As `import_infoset_v1`, with the surface context given explicitly
    /// (from a payload).
    pub(crate) fn import_infoset_with_surface_v1(
        template: &FastActorSessionV1,
        state: crate::state::GameState,
        own_decision_index: u64,
        context: Option<crate::policy_surface_v5::SurfaceContextV1>,
    ) -> FastActorSessionV1 {
        let mut surface = PolicySurfaceV5::new_for_session();
        // The template's per-seat priority-window rules are session
        // configuration, like its contract mode: without them the import
        // would pass a window the template's rule hands its seat. Both seats
        // `HarnessV2` (every session without the episode field) changes
        // nothing here.
        surface
            .set_action_window_seats_v1(template.surface.harness_surface().action_window_seats_v1())
            .expect("a fresh session surface accepts any priority-window rules");
        // The combat decision style is session configuration too.
        surface
            .set_combat_decisions_by_player_v1(template.surface.combat_decisions_by_player_v1())
            .expect("a fresh session surface has no combat scan");
        // The decision marks (lead ruling 7 (a)) carry over when the state
        // continues the template's committed stream (a fixture's edited
        // restart); otherwise they start empty.
        if template.state.engine.event_history.len() == state.engine.event_history.len()
            && template.state.observation_journal.notes().len()
                == state.observation_journal.notes().len()
        {
            surface.carry_infoset_marks_v1(&template.surface);
        }
        // A carried combat record (amendment 43.1) is the live surface's
        // object-naming progress: restored before the first decision is
        // presented, so the import presents the live scan point itself.
        if let Some(combat) = context.as_ref().and_then(|c| c.combat.as_ref()) {
            surface.set_combat_context_v1(combat, 0);
        }
        // A carried discard record (amendment 43.1 part 2), likewise; its
        // remaining choices are the imported state's own (the payload's
        // import checked the record against that state first).
        if let Some(discard) = context.as_ref().and_then(|c| c.discard.as_ref()) {
            if let Some((_, _, choices)) = crate::engine::pending_discard_decision_v1(&state) {
                let remaining = choices
                    .into_iter()
                    .filter(|x| !discard.chosen.contains(x))
                    .collect();
                surface.set_discard_context_v1(discard, remaining);
            }
        }
        // Amendment 43.9: a carried optional-cost record and madness
        // exemption, likewise (the payload's import checked both).
        if let Some(o) = context.as_ref().and_then(|c| c.optional_cost.as_ref()) {
            surface.set_optional_cost_reshape_v1(o);
        }
        if let Some(card) = context.as_ref().and_then(|c| c.madness_reprompt) {
            surface.set_madness_reprompt_v1(card);
        }
        let mut session = FastActorSessionV1 {
            deck_ids: template.deck_ids.clone(),
            deck_hashes: template.deck_hashes,
            episode_id: 0,
            max_physical_decisions: template.max_physical_decisions,
            max_policy_steps: template.max_policy_steps,
            max_stack_objects: template.max_stack_objects,
            state,
            surface,
            environment_revision: 0,
            policy_step_count: own_decision_index,
            physical_decision_count: own_decision_index,
            current: None,
            flat_action_contract_mode: template.flat_action_contract_mode,
            v3_spell_target_reference_adapter: false,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_pending: crate::gameplay_trace_v1::TraceSlot::default(),
            flat_action_cache_spare: None,
            flat_action_cache_spare_v2: None,
            pauper_london_v1: None,
            terminal: None,
        };
        session.advance_to_decision_or_terminal();
        // The live surface's context applies from the presented decision on:
        // presenting it again from that context would replay the surface's
        // own bookkeeping for this window.
        if let Some(context) = context {
            session.surface.set_infoset_context_v1(context);
        }
        session
    }

    /// The (event-history length, journal length) of every decision this
    /// session presented to `seat`, oldest first (lead ruling 7 (a)): the
    /// bounds of the batches `seat`'s bot-facing transcript receives.
    pub(crate) fn infoset_marks_v1(&self, seat: crate::ids::PlayerId) -> Vec<(usize, usize)> {
        self.surface.infoset_marks_v1(seat)
    }

    /// The public deck identities of this session, by seat.
    pub(crate) fn deck_ids_v1(&self) -> &SessionDeckIdsV1 {
        &self.deck_ids
    }

    /// The session's (physical decision, policy step) limits.
    pub(crate) fn limits_v1(&self) -> (u64, u64) {
        (self.max_physical_decisions, self.max_policy_steps)
    }
}

#[cfg(test)]
impl RlEpisodeSessionV1 {
    /// AC1 strict view (lead rulings 4 and 5): the bridge's raw session at a
    /// flat-action session's current decision, so the harness can build the
    /// bridge's own wire response there. The state and both counters are the
    /// copy's; the surface is rebuilt from the copy's carried context the way
    /// [`FastActorSessionV1::import_infoset_with_surface_v1`] rebuilds it.
    /// The caller checks that the presented decision matches the copy's.
    pub(crate) fn from_fast_session_for_test(fast: &FastActorSessionV1) -> Self {
        let context = fast.surface.infoset_context_with_combat_v1();
        let mut surface = PolicySurfaceV5::new_for_session();
        if let Some(combat) = context.as_ref().and_then(|c| c.combat.as_ref()) {
            surface.set_combat_context_v1(combat, 0);
        }
        if let Some(discard) = context.as_ref().and_then(|c| c.discard.as_ref()) {
            if let Some((_, _, choices)) = crate::engine::pending_discard_decision_v1(&fast.state) {
                let remaining = choices
                    .into_iter()
                    .filter(|x| !discard.chosen.contains(x))
                    .collect();
                surface.set_discard_context_v1(discard, remaining);
            }
        }
        if let Some(o) = context.as_ref().and_then(|c| c.optional_cost.as_ref()) {
            surface.set_optional_cost_reshape_v1(o);
        }
        if let Some(card) = context.as_ref().and_then(|c| c.madness_reprompt) {
            surface.set_madness_reprompt_v1(card);
        }
        let mut session = RlEpisodeSessionV1 {
            deck_ids: fast.deck_ids.clone(),
            deck_hashes: fast.deck_hashes,
            episode_id: fast.episode_id,
            max_physical_decisions: fast.max_physical_decisions,
            max_policy_steps: fast.max_policy_steps,
            max_stack_objects: fast.max_stack_objects,
            state: fast.state.clone(),
            surface,
            environment_revision: fast.environment_revision,
            policy_step_count: fast.policy_step_count,
            physical_decision_count: fast.physical_decision_count,
            current: None,
            terminal: None,
            scan_menu: ScanMenuV1::LegalAnswersOnly,
            #[cfg(feature = "limited-fdn-fixtures")]
            limited_incremental_trigger_order: false,
            #[cfg(feature = "limited-fdn-fixtures")]
            limited_trigger_order: None,
        };
        session.advance_to_decision_or_terminal();
        if let Some(context) = context {
            session.surface.set_infoset_context_v1(context);
        }
        session
    }
}

#[derive(Clone)]
pub struct FastActorSessionSnapshotV1(FastActorSessionV1);

impl FastActorSessionV1 {
    /// Inherited limits for coordinator continuation diagnostics. Neither
    /// constructing a fork nor querying these values changes the counters.
    pub(crate) fn diagnostic_remaining_headroom_v1(&self) -> [u64; 2] {
        [
            self.max_physical_decisions
                .saturating_sub(self.physical_decision_count),
            self.max_policy_steps.saturating_sub(self.policy_step_count),
        ]
    }

    /// Feature-gated boundary audit of the search opponent (lane
    /// opus-search-opponent): a private copy in which `owner` drew its first
    /// eligible library card instead of its first eligible hand card, so
    /// positions, zones and zone-change counts move together as a real
    /// alternative draw would. Both objects carry no state beyond their card
    /// definition and no knowledge entry of either player refers to them or
    /// to the library slot. None when no such pair exists. Never a live
    /// session mutation.
    #[cfg(feature = "experimental-burn-net8-packed-cuda-v1")]
    pub(crate) fn diagnostic_draw_consistent_swap_clone_v1(&self, owner: PlayerId) -> Option<Self> {
        use crate::state::Zone;
        let s = &self.state;
        let p = owner.index();
        let pristine = |id: ObjectId, zone: Zone| {
            let o = s.objects.get(id);
            o.owner == owner
                && o.controller == owner
                && o.zone == zone
                && o.spell_copy_origin.is_none()
                && o.attachments.is_empty()
                && o.v4.attached_to.is_none()
                && !o.tapped
                && !o.summoning_sick
                && o.damage == 0
                && o.counters == crate::state::Counters::default()
                && o.plotted_turn.is_none()
                && !o.v4.is_token
                && o.v4 == crate::state::ObjectStateV4::from_card_def(o.card_def)
        };
        let referenced = |id: ObjectId, slot: Option<usize>| {
            [PlayerId::P0, PlayerId::P1].iter().any(|observer| {
                s.known_hand_cards(*observer, owner)
                    .iter()
                    .any(|k| k.object == id)
                    || s.known_library_cards(*observer, owner)
                        .iter()
                        .any(|k| k.object == id || Some(k.position as usize) == slot)
            })
        };
        let (hi, hand) = s.players[p]
            .hand
            .iter()
            .copied()
            .enumerate()
            .find(|(_, id)| pristine(*id, Zone::Hand) && !referenced(*id, None))?;
        let definition = s.objects.get(hand).card_def;
        let (li, library) = s.players[p]
            .library
            .iter()
            .copied()
            .enumerate()
            .find(|(i, id)| {
                s.objects.get(*id).card_def != definition
                    && pristine(*id, Zone::Library)
                    && !referenced(*id, Some(*i))
            })?;
        let mut copy = self.clone();
        let state = &mut copy.state;
        let (drawn, undrawn) = (
            state.objects.get(hand).zone_change_count,
            state.objects.get(library).zone_change_count,
        );
        state.players[p].hand[hi] = library;
        state.players[p].library[li] = hand;
        let moved = state.objects.get_mut(library);
        moved.zone = Zone::Hand;
        moved.zone_change_count = drawn;
        let moved = state.objects.get_mut(hand);
        moved.zone = Zone::Library;
        moved.zone_change_count = undrawn;
        Some(copy)
    }

    /// Feature-gated offline invariance perturbation; no live session mutation.
    #[cfg(any(test, feature = "experimental-burn-net8-packed-cuda-v1"))]
    pub(crate) fn diagnostic_certificate_perturbed_clone_v1(
        &self,
        library: Option<usize>,
        rng: bool,
    ) -> Result<Self, String> {
        if library.is_some() == rng {
            return Err("choose exactly one certificate perturbation".into());
        }
        let mut copy = self.clone();
        if let Some(owner) = library {
            if owner > 1
                || (0..2).any(|observer| !self.state.library_knowledge[observer][owner].is_empty())
            {
                return Err("certificate permutation requires unobserved library".into());
            }
            if self.state.players[owner].library.len() < 2 {
                return Err("certificate permutation requires two cards".into());
            }
            copy.state.players[owner].library.reverse();
        } else {
            copy.state = copy.state.diagnostic_certificate_rng_clone_v1();
        }
        if copy.diagnostic_state_hash() == self.diagnostic_state_hash() {
            return Err("certificate perturbation changed no state".into());
        }
        Ok(copy)
    }

    /// Test-only: `owner`'s objects unseen by `observer`, in the V4 search
    /// sampler's slot order (the hand unless `owner` is the observer, then the
    /// library), skipping every object the observer knows.
    #[cfg(test)]
    fn diagnostic_unseen_objects_v1(&self, observer: PlayerId, owner: PlayerId) -> Vec<ObjectId> {
        let state = &self.state;
        let mut unseen = Vec::new();
        if owner != observer {
            for &id in &state.players[owner.index()].hand {
                let generation = state.objects.get(id).zone_change_count;
                if !state
                    .known_hand_cards(observer, owner)
                    .iter()
                    .any(|k| k.object == id && k.zone_change_count == generation)
                {
                    unseen.push(id);
                }
            }
        }
        for (position, &id) in state.players[owner.index()].library.iter().enumerate() {
            let generation = state.objects.get(id).zone_change_count;
            if !state.known_library_cards(observer, owner).iter().any(|k| {
                k.position as usize == position
                    && k.object == id
                    && k.zone_change_count == generation
            }) {
                unseen.push(id);
            }
        }
        unseen
    }

    /// Test-only different-shuffle partner (FABLE-REVIEW-20260927 exit-teacher
    /// change 5c): the card identities of the first two unseen `owner` objects
    /// holding different cards are exchanged. The observer's information set
    /// is unchanged; the (object id, card) assignment is not.
    #[cfg(test)]
    pub(crate) fn diagnostic_exchanged_unseen_cards_clone_v1(
        &self,
        observer: PlayerId,
        owner: PlayerId,
    ) -> Result<Self, String> {
        let unseen = self.diagnostic_unseen_objects_v1(observer, owner);
        let first = *unseen.first().ok_or("no unseen object")?;
        let card = self.state.objects.get(first).card_def;
        let second = *unseen
            .iter()
            .find(|&&id| self.state.objects.get(id).card_def != card)
            .ok_or("every unseen object holds one card")?;
        let mut copy = self.clone();
        for (target, source) in [(first, second), (second, first)] {
            let (card_def, name) = {
                let from = self.state.objects.get(source);
                (from.card_def, from.name.clone())
            };
            let object = copy.state.objects.get_mut(target);
            if object.v4 != crate::state::ObjectStateV4::from_card_def(object.card_def) {
                return Err("unseen object is not pristine".into());
            }
            object.card_def = card_def;
            object.name = name;
            object.v4 = crate::state::ObjectStateV4::from_card_def(card_def);
        }
        Ok(copy)
    }

    /// Test-only power partner: every unseen `owner` object takes the first
    /// one's card, so the owner's hidden card multiset changes.
    #[cfg(test)]
    pub(crate) fn diagnostic_uniform_unseen_cards_clone_v1(
        &self,
        observer: PlayerId,
        owner: PlayerId,
    ) -> Result<Self, String> {
        let unseen = self.diagnostic_unseen_objects_v1(observer, owner);
        let first = *unseen.first().ok_or("no unseen object")?;
        let (card_def, name) = {
            let from = self.state.objects.get(first);
            (from.card_def, from.name.clone())
        };
        let mut copy = self.clone();
        for id in unseen {
            let object = copy.state.objects.get_mut(id);
            object.card_def = card_def;
            object.name = name.clone();
            object.v4 = crate::state::ObjectStateV4::from_card_def(card_def);
        }
        Ok(copy)
    }

    /// Test-only: the card on top of `owner`'s library (the next draw).
    #[cfg(test)]
    pub(crate) fn diagnostic_library_top_card_v1(&self, owner: PlayerId) -> Option<u16> {
        self.state.players[owner.index()]
            .library
            .first()
            .map(|&id| self.state.objects.get(id).card_def)
    }

    /// Summary hook over the exact currently offered actions. Returns only
    /// card identities already known to the acting player in their own hand.
    pub(crate) fn current_offered_hand_cast_ids_v1(&self) -> Vec<u16> {
        self.current.as_ref().map_or_else(Vec::new, |current| {
            current
                .candidates
                .iter()
                .filter_map(|candidate| match &candidate.semantic {
                    ActionSemanticV1::CastSpell { source, .. }
                        if source.zone == crate::state::Zone::Hand =>
                    {
                        Some(source.card_db_id)
                    }
                    _ => None,
                })
                .collect()
        })
    }
}

#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FastActorSemanticBindingAuditV2 {
    pub(crate) binding: FlatActionDecisionBindingV2,
    pub(crate) operational_actions: Vec<FlatActionCoreV1>,
    pub(crate) operational_refs: Vec<FlatActionRefV2>,
    pub(crate) operational_objects: Vec<FlatActionObjectV2>,
}

impl RlEpisodeSessionV1 {
    /// Custom-deck construction for the separate Limited wire interface.
    /// The existing catalog constructors and JSONL V5/V6 remain unchanged.
    /// Callers supply already resolved content identities; the engine still
    /// preflights both arrays before any shuffle or session construction.
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn reset_with_custom_decks_v1(
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        card_ids: [&[u16]; 2],
        priority_mode: crate::surface_v2::PriorityModeV1,
        foundations_combat: bool,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_custom_decks_and_london_v1(
            episode_id,
            env_seed,
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            card_ids,
            priority_mode,
            foundations_combat,
            false,
        )
    }

    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn reset_with_custom_decks_and_london_v1(
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        card_ids: [&[u16]; 2],
        priority_mode: crate::surface_v2::PriorityModeV1,
        foundations_combat: bool,
        london_mulligans: bool,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_custom_decks_companions_and_london_v1(
            episode_id,
            env_seed,
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            card_ids,
            [None, None],
            None,
            priority_mode,
            foundations_combat,
            london_mulligans,
        )
    }

    /// `reset_with_custom_decks_and_london_v1` with each seat's companion,
    /// put face up in exile before the game begins, and each seat's cards
    /// outside the game (`eternal_outside_game_v1`).
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn reset_with_custom_decks_companions_and_london_v1(
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        card_ids: [&[u16]; 2],
        companions: [Option<u16>; 2],
        outside_the_game: Option<[Vec<u16>; 2]>,
        priority_mode: crate::surface_v2::PriorityModeV1,
        foundations_combat: bool,
        london_mulligans: bool,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_custom_decks_companions_london_and_shroud_v1(
            episode_id,
            env_seed,
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            card_ids,
            companions,
            outside_the_game,
            priority_mode,
            foundations_combat,
            london_mulligans,
            false,
        )
    }

    /// `reset_with_custom_decks_companions_and_london_v1`, optionally under
    /// the public shroud contract (Limited schema 5,
    /// `rl::enable_public_shroud_v1`).
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn reset_with_custom_decks_companions_london_and_shroud_v1(
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        card_ids: [&[u16]; 2],
        companions: [Option<u16>; 2],
        outside_the_game: Option<[Vec<u16>; 2]>,
        priority_mode: crate::surface_v2::PriorityModeV1,
        foundations_combat: bool,
        london_mulligans: bool,
        public_shroud: bool,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_custom_decks_companions_london_shroud_and_stack_cap_v1(
            episode_id,
            env_seed,
            max_physical_decisions,
            max_policy_steps,
            None,
            deck_ids,
            card_ids,
            companions,
            outside_the_game,
            priority_mode,
            foundations_combat,
            london_mulligans,
            public_shroud,
        )
    }

    /// `reset_with_custom_decks_companions_london_and_shroud_v1` with an
    /// optional session `max_stack_objects` cap applied from the initial
    /// advance.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reset_with_custom_decks_companions_london_shroud_and_stack_cap_v1(
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        max_stack_objects: Option<u32>,
        deck_ids: SessionDeckIdsV1,
        card_ids: [&[u16]; 2],
        companions: [Option<u16>; 2],
        outside_the_game: Option<[Vec<u16>; 2]>,
        priority_mode: crate::surface_v2::PriorityModeV1,
        foundations_combat: bool,
        london_mulligans: bool,
        public_shroud: bool,
    ) -> Result<Self, RlSessionError> {
        for cards in card_ids {
            crate::card_def::preflight_fully_supported_deck(cards).map_err(|error| {
                session_error(RlSessionErrorCode::UnsupportedDeck, &error.to_string())
            })?;
        }
        if let Some(outside) = &outside_the_game {
            for cards in outside {
                crate::card_def::preflight_outside_the_game(cards).map_err(|error| {
                    session_error(RlSessionErrorCode::UnsupportedDeck, &error.to_string())
                })?;
            }
        }
        for cards in card_ids {
            crate::rl::require_declared_cards_for_scope(
                crate::rl::CommonProjectionScopeV42::ExistingV40,
                cards,
            )
            .map_err(|error| session_error(RlSessionErrorCode::UnsupportedDeck, &error))?;
        }
        let mut state =
            build_deck_pair_state(env_seed, card_ids[0], card_ids[1]).map_err(|error| {
                session_error(RlSessionErrorCode::UnsupportedDeck, &error.to_string())
            })?;
        if foundations_combat {
            crate::combat_damage_v1::enable_foundations_combat_v1(&mut state)
                .map_err(|error| session_error(RlSessionErrorCode::UnsupportedDeck, &error))?;
        }
        if london_mulligans {
            crate::london_mulligan_v1::enable_london_mulligans_v1(&mut state)
                .map_err(|error| session_error(RlSessionErrorCode::UnsupportedDeck, &error))?;
        }
        if public_shroud {
            crate::rl::enable_public_shroud_v1(&mut state);
        }
        // Companions join exile after the opening deal is bound, which
        // requires an empty exile.
        if companions.iter().any(Option::is_some) {
            crate::eternal_lurrus_v1::add_companions(&mut state, companions);
        }
        // None preserves legacy best-of-one snapshots and hashes. An explicit
        // profile stays public even with empty or subsequently depleted lists.
        if let Some(cards) = outside_the_game {
            crate::eternal_outside_game_v1::set_outside_the_game(&mut state, cards);
        }
        let deck_hashes = card_ids
            .map(|cards| fnv1a64(&serde_json::to_vec(cards).expect("card-id arrays serialize")));
        let mut session = Self {
            deck_ids,
            deck_hashes,
            episode_id,
            max_physical_decisions,
            max_policy_steps,
            max_stack_objects,
            state,
            surface: PolicySurfaceV5::new_with_priority_mode_v1(
                priority_mode,
                SuppressionAuditMode::Off,
            ),
            environment_revision: 0,
            policy_step_count: 0,
            physical_decision_count: 0,
            current: None,
            terminal: None,
            scan_menu: ScanMenuV1::LegalAnswersOnly,
            #[cfg(feature = "limited-fdn-fixtures")]
            limited_incremental_trigger_order: foundations_combat,
            #[cfg(feature = "limited-fdn-fixtures")]
            limited_trigger_order: None,
        };
        session.advance_to_decision_or_terminal_profiled(None);
        Ok(session)
    }

    pub fn reset(episode_id: u64, env_seed: u64, max_physical_decisions: u64) -> Self {
        let max_policy_steps = max_physical_decisions.saturating_mul(128).max(1);
        Self::reset_with_limits(
            episode_id,
            env_seed,
            max_physical_decisions,
            max_policy_steps,
        )
    }

    pub fn reset_with_limits(
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
    ) -> Self {
        Self::reset_with_decks_and_limits(
            episode_id,
            env_seed,
            max_physical_decisions,
            max_policy_steps,
            canonical_burn_mirror_deck_ids(),
        )
        .expect("the built-in Burn/Burn deck pair is supported")
    }

    pub fn reset_with_decks(
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        deck_ids: SessionDeckIdsV1,
    ) -> Result<Self, RlSessionError> {
        let max_policy_steps = max_physical_decisions.saturating_mul(128).max(1);
        Self::reset_with_decks_and_limits(
            episode_id,
            env_seed,
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
        )
    }

    pub fn reset_with_decks_and_limits(
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_decks_and_limits_profiled(
            episode_id,
            env_seed,
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            None,
            ScanMenuV1::LegalAnswersOnly,
        )
    }

    fn reset_with_decks_and_limits_profiled(
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        profile: Option<&mut RlPhaseProfileV1>,
        scan_menu: ScanMenuV1,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_decks_and_limits_profiled_in_audit_mode(
            episode_id,
            env_seed,
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            profile,
            SuppressionAuditMode::Off,
            scan_menu,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn reset_with_decks_and_limits_profiled_in_audit_mode(
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        profile: Option<&mut RlPhaseProfileV1>,
        suppression_audit_mode: SuppressionAuditMode,
        scan_menu: ScanMenuV1,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_decks_and_limits_profiled_in_audit_mode_with_randomization(
            episode_id,
            ResetRandomization::Legacy { env_seed },
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            profile,
            suppression_audit_mode,
            scan_menu,
        )
    }

    /// The in-process environment-v2 activation boundary: identical session
    /// construction to the legacy reset, with the game randomness built by
    /// the explicit v2 deck-pair builder from the full-width pair root.
    /// JSONL V5 remains fully legacy; JSONL V6 is the first wire activation
    /// of this constructor (through the profiled sibling below); rollout,
    /// store, trainer, manifest, and audit consumers remain legacy.
    pub fn reset_with_decks_and_limits_environment_v2(
        episode_id: u64,
        pair_environment_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_decks_and_limits_environment_v2_profiled(
            episode_id,
            pair_environment_seed,
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            None,
            ScanMenuV1::LegalAnswersOnly,
        )
    }

    /// Profiled sibling used by the JSONL V6 wire path, keeping state
    /// resolution and construction inside the Reset measurement while
    /// advance stays outside it.
    fn reset_with_decks_and_limits_environment_v2_profiled(
        episode_id: u64,
        pair_environment_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        profile: Option<&mut RlPhaseProfileV1>,
        scan_menu: ScanMenuV1,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_decks_and_limits_profiled_in_audit_mode_with_randomization(
            episode_id,
            ResetRandomization::EnvironmentV2 {
                pair_environment_seed,
            },
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            profile,
            SuppressionAuditMode::Off,
            scan_menu,
        )
    }

    /// Explicit-deck sibling of `reset_with_decks_and_limits_environment_v2`
    /// (design section 2, W1): the harness's deck-injection seam. `deck_ids`
    /// is a caller-supplied label pair for receipts and logs only; it is
    /// never resolved against `RUNTIME_DECKS`. Defaults to P0 starting,
    /// matching `build_deck_pair_state_environment_v2`'s own default.
    pub fn reset_with_explicit_decks_and_limits(
        episode_id: u64,
        pair_environment_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        mainboards: [Vec<u16>; 2],
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_explicit_decks_and_limits_with_randomization(
            episode_id,
            pair_environment_seed,
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            mainboards,
            None,
        )
    }

    /// Starting-player-aware sibling of the constructor above
    /// (`P1-METAMORPHIC-AUDIT-DESIGN-V4.md` Section 1.2's discipline, design
    /// section 2). W6's BO3 ratification stage and W8a's self-play driver
    /// pass `PreparedMatchGameV1::start().starting_player` here, never the
    /// plain constructor.
    pub fn reset_with_explicit_decks_and_limits_with_starting_player_v1(
        episode_id: u64,
        pair_environment_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        mainboards: [Vec<u16>; 2],
        starting_player: PlayerId,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_explicit_decks_and_limits_with_randomization(
            episode_id,
            pair_environment_seed,
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            mainboards,
            Some(starting_player),
        )
    }

    fn reset_with_explicit_decks_and_limits_with_randomization(
        episode_id: u64,
        pair_environment_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        mainboards: [Vec<u16>; 2],
        starting_player: Option<PlayerId>,
    ) -> Result<Self, RlSessionError> {
        let (deck_hashes, state) = build_session_deck_pair_state_from_explicit_decks(
            &mainboards,
            pair_environment_seed,
            starting_player,
            None,
        )?;
        let mut session = RlEpisodeSessionV1 {
            deck_ids,
            deck_hashes,
            episode_id,
            max_physical_decisions,
            max_policy_steps,
            max_stack_objects: None,
            state,
            surface: PolicySurfaceV5::new_for_session(),
            scan_menu: ScanMenuV1::LegalAnswersOnly,
            environment_revision: 0,
            policy_step_count: 0,
            physical_decision_count: 0,
            current: None,
            terminal: None,
            #[cfg(feature = "limited-fdn-fixtures")]
            limited_incremental_trigger_order: false,
            #[cfg(feature = "limited-fdn-fixtures")]
            limited_trigger_order: None,
        };
        session.advance_to_decision_or_terminal_profiled(None);
        Ok(session)
    }

    #[allow(clippy::too_many_arguments)]
    fn reset_with_decks_and_limits_profiled_in_audit_mode_with_randomization(
        episode_id: u64,
        randomization: ResetRandomization,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        mut profile: Option<&mut RlPhaseProfileV1>,
        suppression_audit_mode: SuppressionAuditMode,
        scan_menu: ScanMenuV1,
    ) -> Result<Self, RlSessionError> {
        let mut session = measure_optional(&mut profile, RlPhaseV1::Reset, || {
            // `RlEpisodeSessionV1` does not (yet) expose a starting-player
            // opt-in of its own; `FastActorSessionV1` below is the type the
            // H2H eval path actually resets through.
            let (deck_hashes, state) =
                build_session_deck_pair_state(&deck_ids, randomization, None)?;
            Ok(RlEpisodeSessionV1 {
                deck_ids,
                deck_hashes,
                episode_id,
                max_physical_decisions,
                max_policy_steps,
                max_stack_objects: None,
                state,
                surface: if suppression_audit_mode == SuppressionAuditMode::Off {
                    PolicySurfaceV5::new_for_session()
                } else {
                    PolicySurfaceV5::new_with_suppression_audit_mode(suppression_audit_mode)
                },
                environment_revision: 0,
                policy_step_count: 0,
                physical_decision_count: 0,
                current: None,
                terminal: None,
                scan_menu,
                #[cfg(feature = "limited-fdn-fixtures")]
                limited_incremental_trigger_order: false,
                #[cfg(feature = "limited-fdn-fixtures")]
                limited_trigger_order: None,
            })
        })?;
        session.advance_to_decision_or_terminal_profiled(profile);
        Ok(session)
    }

    pub(crate) fn outside_game_options(
        &self,
        viewer: PlayerSeatV1,
    ) -> Option<Vec<crate::eternal_outside_game_v1::OutsideGameOptionV1>> {
        crate::eternal_outside_game_v1::decision_options(&self.state, viewer)
    }

    pub fn current_response(&self) -> RlSessionResponseV1 {
        if let Some(terminal) = &self.terminal {
            return RlSessionResponseV1::Terminal(terminal.clone());
        }
        let current = self
            .current
            .as_ref()
            .expect("session has either a current decision or terminal");
        RlSessionResponseV1::Decision(RlSessionDecisionV1 {
            schema_version: RL_SESSION_SCHEMA_VERSION,
            deck_ids: self.deck_ids.clone(),
            deck_hashes: self.deck_hashes,
            episode_id: self.episode_id,
            step: self.policy_step_count,
            physical_decision_id: current.physical_decision_id,
            substep_index: current.substep_index,
            substep_count: current.substep_count,
            acting_player: current.actor.into(),
            observation: Box::new(current.observation.clone()),
            legal_actions: current
                .candidates
                .iter()
                .map(|c| c.record.clone())
                .collect(),
            reward: [0, 0],
        })
    }

    pub fn policy_step_count(&self) -> u64 {
        self.policy_step_count
    }

    pub fn physical_decision_count(&self) -> u64 {
        self.physical_decision_count
    }

    /// Returns the number of items currently on the stack.
    pub fn stack_objects(&self) -> u32 {
        u32::try_from(self.state.stack.len()).expect("stack size fits in u32")
    }

    /// Returns the optional stack-size cap configured on this session.
    pub fn max_stack_objects(&self) -> Option<u32> {
        self.max_stack_objects
    }

    /// Configures the optional stack-size cap (`max_stack_objects`).
    /// `None` removes the cap. When `Some(cap)` is given on a live
    /// nonterminal session whose stack already exceeds `cap`, the pending
    /// decision is immediately replaced by `StackSizeCapExceeded` naming the
    /// first item beyond the cap (an existing terminal stands).
    pub fn set_max_stack_objects(&mut self, max_stack_objects: Option<u32>) {
        self.max_stack_objects = max_stack_objects;
        self.enforce_stack_size_cap_on_current();
    }

    /// Builder-style form of [`Self::set_max_stack_objects`].
    pub fn with_max_stack_objects(mut self, max_stack_objects: Option<u32>) -> Self {
        self.set_max_stack_objects(max_stack_objects);
        self
    }

    fn enforce_stack_size_cap_on_current(&mut self) {
        if self.terminal.is_some() {
            return;
        }
        let Some(cap) = self.max_stack_objects else {
            return;
        };
        let Some(item) = self.state.stack.get(cap as usize) else {
            return;
        };
        let source = item.source;
        let mechanic = crate::engine::UnsupportedMechanic::StackSizeCapExceeded;
        self.state.engine.halted = Some((mechanic, source));
        let _ = self.surface.discard_unanswered_scan();
        #[cfg(feature = "limited-fdn-fixtures")]
        {
            self.limited_trigger_order = None;
        }
        self.current = None;
        self.terminal = Some(halted_terminal(
            &self.deck_ids,
            self.deck_hashes,
            self.episode_id,
            format!("engine_halted:{mechanic:?}:source:{}", source.0),
            self.policy_step_count,
            self.physical_decision_count,
        ));
    }

    #[cfg(all(test, feature = "eternal-fixtures"))]
    pub(crate) fn install_fixture_state_preserving_limits_for_test(
        &mut self,
        state: crate::state::GameState,
        priority_mode: crate::surface_v2::PriorityModeV1,
    ) {
        self.state = state;
        self.surface =
            PolicySurfaceV5::new_with_priority_mode_v1(priority_mode, SuppressionAuditMode::Off);
        self.environment_revision = 0;
        self.policy_step_count = 0;
        self.physical_decision_count = 0;
        self.current = None;
        self.terminal = None;
        #[cfg(feature = "limited-fdn-fixtures")]
        {
            self.limited_trigger_order = None;
        }
        self.advance_to_decision_or_terminal();
    }

    pub fn diagnostic_state_hash(&self) -> u64 {
        self.state.diagnostic_state_hash()
    }

    /// Read-only access to the underlying game state, for the `GameSummaryV1`
    /// extractor (design section 3, W3), which needs `state.turn` and
    /// `state.engine.event_history` directly. Deliberately `&GameState`,
    /// never `&mut`: the extractor watches, it does not drive.
    pub fn game_state(&self) -> &crate::state::GameState {
        &self.state
    }

    pub(crate) fn enable_spellbench_neutral_choices(&mut self) {
        assert_eq!(
            self.policy_step_count, 0,
            "neutral choices are a reset-only option"
        );
        self.state.engine.spellbench_neutral_v1.choices = true;
    }

    pub(crate) fn enable_reveal_meaning_v3(&mut self) {
        assert_eq!(self.policy_step_count, 0, "reveal journal starts at reset");
        self.state.reveal_meaning_v3.enable();
    }

    pub fn privileged_environment_hash(&self) -> u64 {
        self.compute_environment_hash(self.current.as_ref())
            .expect("session environment serializes")
    }

    /// Exact audit hash over the shared actor-relevant state, surface, binding,
    /// metadata, and ordered action semantics. Unlike the JSONL environment
    /// hash, this intentionally excludes ObservationV5 and stable action ids.
    pub fn privileged_core_environment_hash(&self) -> u64 {
        let current = self
            .current
            .as_ref()
            .map(|decision| CoreEnvironmentDecisionRefV1 {
                actor: decision.actor,
                physical_decision_id: decision.physical_decision_id,
                substep_index: decision.substep_index,
                substep_count: decision.substep_count,
                environment_revision: decision.environment_revision,
                bound_policy_step_count: decision.bound_policy_step_count,
                bound_physical_decision_count: decision.bound_physical_decision_count,
                legal_action_semantics: decision
                    .candidates
                    .iter()
                    .map(|candidate| &candidate.record.semantic)
                    .collect(),
            });
        compute_core_environment_hash(
            &self.state,
            &self.surface,
            self.environment_revision,
            self.policy_step_count,
            self.physical_decision_count,
            current,
        )
        .expect("session core environment serializes")
    }

    pub fn snapshot_v5(&self) -> RlEpisodeSessionSnapshotV5 {
        RlEpisodeSessionSnapshotV5(self.clone())
    }

    pub fn restore_v5(&mut self, snapshot: &RlEpisodeSessionSnapshotV5) {
        if crate::graveyard_return_public_v61::require_legacy_visible(
            &snapshot.0.state,
            snapshot.0.current.as_ref().map(|c| c.actor),
        )
        .is_err()
        {
            return;
        }
        *self = snapshot.0.clone();
    }

    pub fn step(
        &mut self,
        episode_id: u64,
        expected_step: u64,
        selected_index: u32,
        selected_action_id: &str,
    ) -> Result<RlSessionResponseV1, RlSessionError> {
        self.apply_step_profiled(
            episode_id,
            expected_step,
            selected_index,
            selected_action_id,
            None,
        )?;
        Ok(self.current_response())
    }

    fn apply_step_profiled(
        &mut self,
        episode_id: u64,
        expected_step: u64,
        selected_index: u32,
        selected_action_id: &str,
        mut profile: Option<&mut RlPhaseProfileV1>,
    ) -> Result<(), RlSessionError> {
        measure_optional(&mut profile, RlPhaseV1::StepValidation, || {
            if episode_id != self.episode_id {
                return Err(session_error(
                    RlSessionErrorCode::EpisodeIdMismatch,
                    "step request episode_id does not match the active episode",
                ));
            }
            if expected_step != self.policy_step_count {
                return Err(session_error(
                    RlSessionErrorCode::ExpectedStepMismatch,
                    "step request expected_step does not match the active decision step",
                ));
            }
            if self.terminal.is_some() {
                return Err(session_error(
                    RlSessionErrorCode::EpisodeAlreadyTerminal,
                    "episode is already terminal; reset before stepping again",
                ));
            }
            Ok(())
        })?;
        crate::graveyard_return_public_v61::require_legacy_visible(
            &self.state,
            self.current.as_ref().map(|c| c.actor),
        )
        .map_err(|error| session_error(RlSessionErrorCode::StaleEnvironmentBinding, &error))?;
        let current = self
            .current
            .as_ref()
            .expect("nonterminal session has current decision");
        let next_environment_revision =
            measure_optional(&mut profile, RlPhaseV1::StepIntegrity, || {
                if current.environment_revision != self.environment_revision
                    || current.bound_policy_step_count != self.policy_step_count
                    || current.bound_physical_decision_count != self.physical_decision_count
                {
                    return Err(session_error(
                        RlSessionErrorCode::StaleEnvironmentBinding,
                        "active decision no longer matches its owned environment binding",
                    ));
                }
                self.environment_revision.checked_add(1).ok_or_else(|| {
                    session_error(
                        RlSessionErrorCode::StaleEnvironmentBinding,
                        "owned environment revision exhausted",
                    )
                })
            })?;
        let (policy_action, completes_physical) = measure_optional(
            &mut profile,
            RlPhaseV1::StepSelection,
            || {
                let selected_index_usize = selected_index as usize;
                let Some(selected) = current.candidates.get(selected_index_usize) else {
                    return Err(session_error(
                        RlSessionErrorCode::SelectedIndexOutOfRange,
                        "selected_index is outside the current legal action list",
                    ));
                };
                if selected.record.stable_id != selected_action_id {
                    let code = if current
                        .candidates
                        .iter()
                        .any(|candidate| candidate.record.stable_id == selected_action_id)
                    {
                        RlSessionErrorCode::SelectedActionIdMismatch
                    } else {
                        RlSessionErrorCode::SelectedActionIdUnknown
                    };
                    return Err(session_error(
                        code,
                        "selected_index and selected_action_id do not identify the same current action",
                    ));
                }
                Ok((
                    selected.policy_action.clone(),
                    current.substep_index + 1 == current.substep_count,
                ))
            },
        )?;
        measure_optional(&mut profile, RlPhaseV1::StepApply, || {
            #[cfg(feature = "limited-fdn-fixtures")]
            if self.limited_trigger_order.is_some() {
                return self
                    .apply_limited_trigger_order_action(policy_action, next_environment_revision);
            }
            self.surface.apply_owned(
                &mut self.state,
                policy_action,
                self.environment_revision,
                next_environment_revision,
            )
        })
        .map_err(|refusal| {
            session_error(
                RlSessionErrorCode::StaleEnvironmentBinding,
                &format!(
                    "selected action no longer matches the active policy environment: {refusal}"
                ),
            )
        })?;
        self.current = None;
        self.environment_revision = next_environment_revision;
        self.policy_step_count += 1;
        if completes_physical {
            self.physical_decision_count += 1;
        }
        self.advance_to_decision_or_terminal_profiled(profile);
        Ok(())
    }

    #[cfg(feature = "limited-fdn-fixtures")]
    fn apply_limited_trigger_order_action(
        &mut self,
        policy_action: PolicyActionV5,
        next_environment_revision: u64,
    ) -> Result<(), String> {
        let bound = self.limited_trigger_order.as_ref().unwrap();
        let PolicyActionV5::Surface(crate::surface_v2::SurfaceAction::Action(
            crate::engine::Action::OrderTriggers(order),
        )) = &policy_action
        else {
            return Err("expected the next Limited trigger-order selection".into());
        };
        let group_len = self
            .state
            .engine
            .pending_triggers
            .iter()
            .take_while(|trigger| trigger.controller == bound.player)
            .count();
        if group_len != bound.pending.len()
            || self.state.engine.pending_triggers.get(..group_len) != Some(bound.pending.as_slice())
            || order.len() != bound.ordered_prefix.len() + 1
            || !order.starts_with(&bound.ordered_prefix)
            || order
                .last()
                .is_none_or(|index| *index >= group_len || bound.ordered_prefix.contains(index))
        {
            return Err("stale Limited trigger-order prefix or pending group".into());
        }
        if order.len() < group_len {
            // No engine action, priority, trigger placement or resolution
            // occurs while the policy is still choosing the permutation.
            self.limited_trigger_order.as_mut().unwrap().ordered_prefix = order.clone();
            return Ok(());
        }
        self.surface.apply_owned(
            &mut self.state,
            policy_action,
            self.environment_revision,
            next_environment_revision,
        )?;
        self.limited_trigger_order = None;
        Ok(())
    }

    #[cfg(feature = "limited-fdn-fixtures")]
    fn limited_trigger_order_substeps(
        &mut self,
        surfaced: &PolicyDecisionV5,
    ) -> Result<Option<(u32, u32)>, String> {
        if let PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::OrderTriggers {
            player,
            pending,
        })) = surfaced
        {
            if self.limited_incremental_trigger_order
                && pending.len() > crate::rl::MAX_TRIGGER_ORDER_OBJECTS
            {
                let bound =
                    self.limited_trigger_order
                        .get_or_insert_with(|| LimitedTriggerOrderV1 {
                            player: *player,
                            pending: pending.clone(),
                            ordered_prefix: Vec::new(),
                        });
                if bound.player != *player || bound.pending != *pending {
                    return Err("Limited trigger-order pending group changed".into());
                }
                return Ok(Some((
                    u32::try_from(bound.ordered_prefix.len())
                        .map_err(|_| "trigger-order prefix exceeds u32")?,
                    u32::try_from(pending.len()).map_err(|_| "trigger-order group exceeds u32")?,
                )));
            }
        }
        if self.limited_trigger_order.is_some() {
            return Err("Limited trigger-order decision changed before commitment".into());
        }
        Ok(None)
    }

    #[cfg(test)]
    fn advance_to_decision_or_terminal(&mut self) {
        self.advance_to_decision_or_terminal_profiled(None);
    }

    fn advance_to_decision_or_terminal_profiled(
        &mut self,
        mut profile: Option<&mut RlPhaseProfileV1>,
    ) {
        if let Err(error) =
            crate::graveyard_return_public_v61::require_legacy_visible(&self.state, None)
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                format!("fail_closed:graveyard_return_v61:{error}"),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        // The frozen Episode transport has no original loss-batch facts.
        // Refuse before its policy surface can collect or resolve a real root.
        if crate::bloodthirsty_conqueror_v49::require_legacy_consumer(&self.state).is_err() {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:conqueror_v49_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }

        if crate::doubling_season_v48::require_legacy_visible(
            &self.state,
            self.state.priority_player,
        )
        .is_err()
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:doubling_season_v48_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }

        if crate::fiendish_panda_v1::require_legacy_supported(
            &self.state,
            Some(self.state.priority_player),
        )
        .is_err()
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:fiendish_panda_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if crate::engine::mandatory_cast_cost_v1::require_legacy_supported(
            &self.state,
            Some(self.state.priority_player),
        )
        .is_err()
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:mandatory_additional_cost_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }

        if crate::faebloom_trick_v43::requires_successor(&self.state, None) {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:faebloom_v43_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if crate::ajani_full_v42::lifecycle::requires_successor(&self.state) {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:ajani_v42_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if crate::twinflame_tyrant_v1::requires_successor(&self.state) {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:twinflame_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if crate::controlled_creature_grants_v1::require_legacy_consumer_supported(&self.state)
            .is_err()
            || crate::game_outcome_protection_v1::requires_successor(&self.state, None)
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:controlled_creature_grant_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if crate::fishing_pole_v39::lifecycle::requires_successor(&self.state) {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:fishing_pole_v39_authority_or_transport".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if crate::inspiration_observation_v1::requires_successor(&self.state) {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:inspiration_v37_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }

        if crate::heraldic_banner_v1::validate_state(&self.state).is_err()
            || crate::heraldic_banner_v1::requires_successor(&self.state)
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:banner_v36_authority_or_transport".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }

        self.current = None;
        if crate::krenko_v1::requires_successor(&self.state) {
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:krenko_v34_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if crate::arahbo_v1::requires_successor(&self.state) {
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:arahbo_v31_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }

        if crate::garruks_uprising_v1::requires_successor(&self.state) {
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:garruk_v30_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }

        // The schema 5 public contract reports the turn schedule in its
        // policy observation, so its session follows extra turns.
        if self.state.extra_turn_v1.is_some() && !self.state.public_shroud_v1 {
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:extra turns require V23 owning transport".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        let surfaced = match measure_optional(&mut profile, RlPhaseV1::Advance, || {
            self.surface.next_decision_owned_with_stack_cap(
                &mut self.state,
                self.environment_revision,
                self.max_stack_objects,
            )
        }) {
            Ok(decision) => decision,
            Err(_) => {
                self.terminal = Some(halted_terminal(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    "fail_closed:policy_surface_environment".to_string(),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return;
            }
        };
        if crate::banishing_light_v1::requires_successor(&self.state) {
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:banishing_requires_v26".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        match &surfaced {
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::GameOver { winner })) => {
                self.terminal = Some(terminal_from_winner(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    *winner,
                    "game_over".to_string(),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return;
            }
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::Halted {
                mechanic,
                source,
            })) => {
                self.terminal = Some(halted_terminal(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    format!("engine_halted:{mechanic:?}:source:{}", source.0),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return;
            }
            _ => {}
        }
        #[cfg(feature = "limited-fdn-fixtures")]
        let (substep_index, substep_count) = match self.limited_trigger_order_substeps(&surfaced) {
            Ok(Some(substeps)) => substeps,
            Ok(None) => surfaced.substep(),
            Err(error) => {
                self.terminal = Some(halted_terminal(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    format!("fail_closed:{error}"),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return;
            }
        };
        #[cfg(not(feature = "limited-fdn-fixtures"))]
        let (substep_index, substep_count) = surfaced.substep();
        if substep_index == 0 && self.physical_decision_count >= self.max_physical_decisions {
            let _ = self.surface.discard_unanswered_scan();
            self.terminal = Some(truncated_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                format!(
                    "physical_decision_cap_reached:{}",
                    self.max_physical_decisions
                ),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        let remaining_group_steps = u64::from(substep_count - substep_index);
        if self.policy_step_count.saturating_add(remaining_group_steps) > self.max_policy_steps {
            if substep_index == 0 {
                let _ = self.surface.discard_unanswered_scan();
            }
            self.terminal = Some(truncated_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                format!("policy_step_cap_reached:{}", self.max_policy_steps),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        let Some(actor) = surfaced.actor(&self.state) else {
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:nonterminal decision without acting player".to_string(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        };
        let observation = match measure_optional(&mut profile, RlPhaseV1::Observe, || {
            observe_policy_v5(
                &self.state,
                &self.surface,
                actor,
                self.policy_step_count,
                self.physical_decision_count,
                substep_index,
                substep_count,
            )
        }) {
            Ok(observation) => observation,
            Err(err) => {
                self.terminal = Some(halted_terminal(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    format!("fail_closed:observation:{err}"),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return;
            }
        };
        let candidates = match measure_optional(&mut profile, RlPhaseV1::Actions, || {
            #[cfg(feature = "limited-fdn-fixtures")]
            if let Some(order) = &self.limited_trigger_order {
                return crate::rl::limited_trigger_order_candidates_v1(
                    order.player,
                    &order.pending,
                    &order.ordered_prefix,
                    &self.state,
                );
            }
            match self.scan_menu {
                ScanMenuV1::OriginalPair => legal_action_candidates_v5(&surfaced, &self.state),
                ScanMenuV1::LegalAnswersOnly => {
                    policy_legal_action_candidates_v5(&surfaced, &self.surface, &self.state)
                }
            }
        }) {
            Ok(candidates) => candidates,
            Err(err) => {
                self.terminal = Some(halted_terminal(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    format!("fail_closed:{err}"),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return;
            }
        };
        if candidates.is_empty() {
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:nonterminal decision produced zero legal actions".to_string(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        measure_optional(&mut profile, RlPhaseV1::Postbind, || {
            self.current = Some(CurrentDecisionV1 {
                actor,
                physical_decision_id: self.physical_decision_count,
                substep_index,
                substep_count,
                observation,
                candidates,
                environment_revision: self.environment_revision,
                bound_policy_step_count: self.policy_step_count,
                bound_physical_decision_count: self.physical_decision_count,
            });
        });
    }

    fn compute_environment_hash(&self, current: Option<&CurrentDecisionV1>) -> Result<u64, String> {
        #[cfg(test)]
        TEST_EXACT_ENVIRONMENT_HASH_CALLS.with(|calls| calls.set(calls.get().saturating_add(1)));

        Ok(fnv1a64(&self.environment_envelope_bytes(current)?))
    }

    /// Serialized policy-environment outer-envelope bytes, dispatched on the
    /// state's diagnostic algorithm identity. Exactly one typed envelope is
    /// serialized per state; the matching hash and diagnostic identities are
    /// hardcoded in each branch; any unknown future identity is a typed
    /// error. Private so the production API surface is unchanged while
    /// same-module tests can inspect the serialized schema and identities.
    fn environment_envelope_bytes(
        &self,
        current: Option<&CurrentDecisionV1>,
    ) -> Result<Vec<u8>, String> {
        #[derive(Serialize)]
        struct PolicyEnvironmentEnvelopeV1 {
            schema_version: u32,
            hash_algorithm: &'static str,
            diagnostic_state_hash_algorithm: &'static str,
            diagnostic_state_hash: u64,
            harness_surface_context: crate::surface_v2::HarnessSurfacePublicContextV2,
            policy_surface_context: crate::policy_surface_v5::PolicySurfaceContextIdsV5,
            policy_step_count: u64,
            physical_decision_count: u64,
            current_actor: Option<PlayerId>,
            physical_decision_id: Option<u64>,
            substep_index: Option<u32>,
            substep_count: Option<u32>,
            observation_projection_hash: Option<u64>,
            legal_action_ids: Vec<String>,
            #[cfg(feature = "limited-fdn-fixtures")]
            #[serde(skip_serializing_if = "Option::is_none")]
            limited_trigger_order_prefix: Option<Vec<usize>>,
        }

        #[derive(Serialize)]
        struct PolicyEnvironmentEnvelopeV2 {
            schema_version: u32,
            hash_algorithm: &'static str,
            diagnostic_state_hash_algorithm: &'static str,
            diagnostic_state_hash: u64,
            harness_surface_context: crate::surface_v2::HarnessSurfacePublicContextV2,
            policy_surface_context: crate::policy_surface_v5::PolicySurfaceContextIdsV5,
            policy_step_count: u64,
            physical_decision_count: u64,
            current_actor: Option<PlayerId>,
            physical_decision_id: Option<u64>,
            substep_index: Option<u32>,
            substep_count: Option<u32>,
            observation_projection_hash: Option<u64>,
            legal_action_ids: Vec<String>,
            #[cfg(feature = "limited-fdn-fixtures")]
            #[serde(skip_serializing_if = "Option::is_none")]
            limited_trigger_order_prefix: Option<Vec<usize>>,
        }

        let current_actor = current.map(|decision| decision.actor);
        let physical_decision_id = current.map(|decision| decision.physical_decision_id);
        let substep_index = current.map(|decision| decision.substep_index);
        let substep_count = current.map(|decision| decision.substep_count);
        let observation_projection_hash =
            current.map(|decision| decision.observation.visible_projection_hash);
        let legal_action_ids: Vec<String> = current
            .map(|decision| {
                decision
                    .candidates
                    .iter()
                    .map(|candidate| candidate.record.stable_id.clone())
                    .collect()
            })
            .unwrap_or_default();
        match self.state.diagnostic_state_hash_algorithm() {
            crate::state::DIAGNOSTIC_STATE_HASH_ALGORITHM => {
                serde_json::to_vec(&PolicyEnvironmentEnvelopeV1 {
                    schema_version: 1,
                    hash_algorithm: POLICY_ENVIRONMENT_HASH_ALGORITHM,
                    diagnostic_state_hash_algorithm: crate::state::DIAGNOSTIC_STATE_HASH_ALGORITHM,
                    diagnostic_state_hash: self.state.diagnostic_state_hash(),
                    harness_surface_context: self.surface.harness_public_context(),
                    policy_surface_context: self.surface.privileged_scan_context()?,
                    policy_step_count: self.policy_step_count,
                    physical_decision_count: self.physical_decision_count,
                    current_actor,
                    physical_decision_id,
                    substep_index,
                    substep_count,
                    observation_projection_hash,
                    legal_action_ids,
                    #[cfg(feature = "limited-fdn-fixtures")]
                    limited_trigger_order_prefix: self
                        .limited_trigger_order
                        .as_ref()
                        .map(|order| order.ordered_prefix.clone()),
                })
                .map_err(|err| err.to_string())
            }
            crate::state::DIAGNOSTIC_STATE_HASH_ALGORITHM_ENVIRONMENT_V2 => {
                serde_json::to_vec(&PolicyEnvironmentEnvelopeV2 {
                    schema_version: 2,
                    hash_algorithm: POLICY_ENVIRONMENT_HASH_ALGORITHM_ENVIRONMENT_V2,
                    diagnostic_state_hash_algorithm:
                        crate::state::DIAGNOSTIC_STATE_HASH_ALGORITHM_ENVIRONMENT_V2,
                    diagnostic_state_hash: self.state.diagnostic_state_hash(),
                    harness_surface_context: self.surface.harness_public_context(),
                    policy_surface_context: self.surface.privileged_scan_context()?,
                    policy_step_count: self.policy_step_count,
                    physical_decision_count: self.physical_decision_count,
                    current_actor,
                    physical_decision_id,
                    substep_index,
                    substep_count,
                    observation_projection_hash,
                    legal_action_ids,
                    #[cfg(feature = "limited-fdn-fixtures")]
                    limited_trigger_order_prefix: self
                        .limited_trigger_order
                        .as_ref()
                        .map(|order| order.ordered_prefix.clone()),
                })
                .map_err(|err| err.to_string())
            }
            unknown => Err(format!(
                "unrecognized diagnostic state hash algorithm identity: {unknown}"
            )),
        }
    }
}

impl FastActorSessionV1 {
    pub fn reset(episode_id: u64, env_seed: u64, max_physical_decisions: u64) -> Self {
        let max_policy_steps = max_physical_decisions.saturating_mul(128).max(1);
        Self::reset_with_limits(
            episode_id,
            env_seed,
            max_physical_decisions,
            max_policy_steps,
        )
    }

    pub fn reset_with_limits(
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
    ) -> Self {
        Self::reset_with_decks_and_limits(
            episode_id,
            env_seed,
            max_physical_decisions,
            max_policy_steps,
            canonical_burn_mirror_deck_ids(),
        )
        .expect("the built-in Burn/Burn deck pair is supported")
    }

    pub fn reset_with_decks(
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        deck_ids: SessionDeckIdsV1,
    ) -> Result<Self, RlSessionError> {
        let max_policy_steps = max_physical_decisions.saturating_mul(128).max(1);
        Self::reset_with_decks_and_limits(
            episode_id,
            env_seed,
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
        )
    }

    pub fn reset_with_decks_and_limits(
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_decks_and_limits_in_flat_action_mode(
            episode_id,
            env_seed,
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            FlatActionContractModeV1::V1,
        )
    }

    #[cfg(test)]
    pub(crate) fn from_v2_fixture_state(state: crate::state::GameState) -> Self {
        let mut session = FastActorSessionV1::reset_with_limits(23, 91, 8, 8);
        session.state = state;
        session.surface = PolicySurfaceV5::new();
        session.environment_revision = 0;
        session.policy_step_count = 0;
        session.physical_decision_count = 0;
        session.current = None;
        session.flat_action_cache_spare = None;
        session.flat_action_cache_spare_v2 = None;
        session.terminal = None;
        session.flat_action_contract_mode = FlatActionContractModeV1::V2;
        session.advance_to_decision_or_terminal();
        session
    }

    /// Constructs a session whose one eager action cache is the explicit V2
    /// contract.  V1 APIs fail closed on this session, so the hot path never
    /// constructs, copies, or hashes V1 rows.
    pub fn reset_with_decks_and_limits_flat_action_v2(
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_decks_and_limits_in_flat_action_mode(
            episode_id,
            env_seed,
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            FlatActionContractModeV1::V2,
        )
    }

    /// Combined activation boundary: the explicit flat-action V2 contract on
    /// an environment-v2 randomness state. This is the only constructor that
    /// selects both; flat-action contract mode and randomness mode stay
    /// orthogonal everywhere else.
    pub fn reset_with_decks_and_limits_flat_action_v2_environment_v2(
        episode_id: u64,
        pair_environment_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_decks_and_limits_in_flat_action_mode_with_randomization(
            episode_id,
            ResetRandomization::EnvironmentV2 {
                pair_environment_seed,
            },
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            FlatActionContractModeV1::V2,
            None,
        )
    }

    /// Opt-in sibling of [`FastActorSessionV1::reset_with_decks_and_limits_flat_action_v2`]
    /// (legacy randomness) taking an explicit starting player
    /// (`P1-METAMORPHIC-AUDIT-DESIGN-V4.md` Section 1.2).
    pub fn reset_with_decks_and_limits_flat_action_v2_with_starting_player_v1(
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        starting_player: PlayerId,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_decks_and_limits_in_flat_action_mode_with_randomization(
            episode_id,
            ResetRandomization::Legacy { env_seed },
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            FlatActionContractModeV1::V2,
            Some(starting_player),
        )
    }

    /// Opt-in sibling of [`FastActorSessionV1::reset_with_decks_and_limits_flat_action_v2_environment_v2`]
    /// taking an explicit starting player
    /// (`P1-METAMORPHIC-AUDIT-DESIGN-V4.md` Section 1.2). This is the
    /// constructor the H2H eval path (`ladder_head_to_head_eval_v1`'s
    /// `H2H_STARTING_PLAYER` binding, via `FlatScoredFamilyV2::reset_session`)
    /// resolves to when the starting-player authority is set.
    pub fn reset_with_decks_and_limits_flat_action_v2_environment_v2_with_starting_player_v1(
        episode_id: u64,
        pair_environment_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        starting_player: PlayerId,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_decks_and_limits_in_flat_action_mode_with_randomization(
            episode_id,
            ResetRandomization::EnvironmentV2 {
                pair_environment_seed,
            },
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            FlatActionContractModeV1::V2,
            Some(starting_player),
        )
    }

    /// Explicit-deck sibling of
    /// `reset_with_decks_and_limits_flat_action_v2_environment_v2` (W1).
    /// Always `FlatActionContractModeV1::V2`: every explicit-deck consumer
    /// (the paired estimator, the search driver) drives this session type
    /// for speed and has no reason to select the legacy flat-action
    /// contract.
    pub fn reset_with_explicit_decks_and_limits_flat_action_v2_environment_v2(
        episode_id: u64,
        pair_environment_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        mainboards: [Vec<u16>; 2],
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_explicit_decks_and_limits_flat_action_v2_environment_v2_with_randomization(
            episode_id,
            pair_environment_seed,
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            mainboards,
            None,
        )
    }

    pub fn reset_with_explicit_decks_and_limits_flat_action_v2_environment_v2_with_starting_player_v1(
        episode_id: u64,
        pair_environment_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        mainboards: [Vec<u16>; 2],
        starting_player: PlayerId,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_explicit_decks_and_limits_flat_action_v2_environment_v2_with_starting_player_and_windows_v1(
            episode_id,
            pair_environment_seed,
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            mainboards,
            starting_player,
            [crate::priority_action_windows_v1::SeatPriorityWindowsV1::HarnessV2; 2],
        )
    }

    /// `..._with_starting_player_v1` with each seat's priority-window rule
    /// (`HarnessSurfaceV2::set_action_window_seats_v1`), set before the first
    /// advance. Both `HarnessV2` is that reset exactly.
    #[allow(clippy::too_many_arguments)]
    pub fn reset_with_explicit_decks_and_limits_flat_action_v2_environment_v2_with_starting_player_and_windows_v1(
        episode_id: u64,
        pair_environment_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        mainboards: [Vec<u16>; 2],
        starting_player: PlayerId,
        windows: [crate::priority_action_windows_v1::SeatPriorityWindowsV1; 2],
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_explicit_decks_and_limits_flat_action_v2_environment_v2_with_randomization_and_windows(
            episode_id,
            pair_environment_seed,
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            mainboards,
            Some(starting_player),
            windows,
            None,
        )
    }

    fn reset_with_explicit_decks_and_limits_flat_action_v2_environment_v2_with_randomization(
        episode_id: u64,
        pair_environment_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        mainboards: [Vec<u16>; 2],
        starting_player: Option<PlayerId>,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_explicit_decks_and_limits_flat_action_v2_environment_v2_with_randomization_and_windows(
            episode_id,
            pair_environment_seed,
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            mainboards,
            starting_player,
            [crate::priority_action_windows_v1::SeatPriorityWindowsV1::HarnessV2; 2],
            None,
        )
    }

    /// `deck_format` is the explicit decks' size rule only
    /// (`resolve_explicit_decks`); None is the exact 60-card reset.
    #[allow(clippy::too_many_arguments)]
    fn reset_with_explicit_decks_and_limits_flat_action_v2_environment_v2_with_randomization_and_windows(
        episode_id: u64,
        pair_environment_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        mainboards: [Vec<u16>; 2],
        starting_player: Option<PlayerId>,
        windows: [crate::priority_action_windows_v1::SeatPriorityWindowsV1; 2],
        deck_format: Option<crate::sideboard::DeckFormatV1>,
    ) -> Result<Self, RlSessionError> {
        let (deck_hashes, state) = build_session_deck_pair_state_from_explicit_decks(
            &mainboards,
            pair_environment_seed,
            starting_player,
            deck_format,
        )?;
        let mut surface = PolicySurfaceV5::new_for_session();
        surface
            .set_action_window_seats_v1(windows)
            .map_err(|error| session_error(RlSessionErrorCode::UnsupportedDeck, &error))?;
        let mut session = FastActorSessionV1 {
            deck_ids,
            deck_hashes,
            episode_id,
            max_physical_decisions,
            max_policy_steps,
            max_stack_objects: None,
            state,
            surface,
            environment_revision: 0,
            policy_step_count: 0,
            physical_decision_count: 0,
            current: None,
            flat_action_contract_mode: FlatActionContractModeV1::V2,
            v3_spell_target_reference_adapter: false,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_pending: crate::gameplay_trace_v1::TraceSlot::default(),
            flat_action_cache_spare: None,
            flat_action_cache_spare_v2: None,
            pauper_london_v1: None,
            terminal: None,
        };
        session.advance_to_decision_or_terminal();
        Ok(session)
    }

    /// Tests: each seat's priority-window rule on this session's surface.
    #[cfg(test)]
    pub(crate) fn priority_windows_for_test_v1(
        &self,
    ) -> [crate::priority_action_windows_v1::SeatPriorityWindowsV1; 2] {
        self.surface.harness_surface().action_window_seats_v1()
    }

    /// Tests: why `HarnessV2` would have passed the pending decision for its
    /// seat, when it is a priority window the seat's rule handed it instead.
    #[cfg(test)]
    pub(crate) fn added_priority_window_for_test_v1(
        &self,
    ) -> Option<crate::surface::SuppressionReason> {
        self.surface.engine_window_v1()
    }

    fn reset_with_decks_and_limits_in_flat_action_mode(
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        flat_action_contract_mode: FlatActionContractModeV1,
    ) -> Result<Self, RlSessionError> {
        Self::reset_with_decks_and_limits_in_flat_action_mode_with_randomization(
            episode_id,
            ResetRandomization::Legacy { env_seed },
            max_physical_decisions,
            max_policy_steps,
            deck_ids,
            flat_action_contract_mode,
            None,
        )
    }

    /// `starting_player`: the opt-in starting-player authority. `None`
    /// reproduces every existing caller's exact path (structurally, via
    /// `build_session_deck_pair_state`'s own `None` arm); `Some` is reached
    /// only through the two `_with_starting_player_v1` siblings above.
    fn reset_with_decks_and_limits_in_flat_action_mode_with_randomization(
        episode_id: u64,
        randomization: ResetRandomization,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        deck_ids: SessionDeckIdsV1,
        flat_action_contract_mode: FlatActionContractModeV1,
        starting_player: Option<PlayerId>,
    ) -> Result<Self, RlSessionError> {
        let (deck_hashes, state) =
            build_session_deck_pair_state(&deck_ids, randomization, starting_player)?;
        let mut session = FastActorSessionV1 {
            deck_ids,
            deck_hashes,
            episode_id,
            max_physical_decisions,
            max_policy_steps,
            max_stack_objects: None,
            state,
            surface: PolicySurfaceV5::new_for_session(),
            environment_revision: 0,
            policy_step_count: 0,
            physical_decision_count: 0,
            current: None,
            flat_action_contract_mode,
            v3_spell_target_reference_adapter: false,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_pending: crate::gameplay_trace_v1::TraceSlot::default(),
            flat_action_cache_spare: None,
            flat_action_cache_spare_v2: None,
            pauper_london_v1: None,
            terminal: None,
        };
        session.advance_to_decision_or_terminal();
        Ok(session)
    }

    pub fn current_response(&self) -> FastActorResponseV1 {
        if let Some(terminal) = &self.terminal {
            return FastActorResponseV1::Terminal(terminal.clone());
        }
        let current = self
            .current
            .as_ref()
            .expect("session has either a current decision or terminal");
        FastActorResponseV1::Decision(FastActorDecisionV1 {
            episode_id: self.episode_id,
            step: self.policy_step_count,
            environment_revision: self.environment_revision,
            physical_decision_id: current.physical_decision_id,
            substep_index: current.substep_index,
            substep_count: current.substep_count,
            acting_player: current.actor.into(),
            decision_kind: current.decision_kind,
            legal_action_count: u32::try_from(current.candidates.len())
                .expect("fast actor candidate count was checked when bound"),
        })
    }

    /// Returns the number of items currently on the stack.
    pub fn stack_objects(&self) -> u32 {
        u32::try_from(self.state.stack.len()).expect("stack size fits in u32")
    }

    /// Returns the optional stack-size cap configured on this session.
    pub fn max_stack_objects(&self) -> Option<u32> {
        self.max_stack_objects
    }

    /// Configures the optional stack-size cap (`max_stack_objects`).
    /// `None` removes the cap. When `Some(cap)` is given on a live
    /// nonterminal session whose stack already exceeds `cap`, the pending
    /// decision is immediately replaced by `StackSizeCapExceeded` naming the
    /// first item beyond the cap (an existing terminal stands).
    pub fn set_max_stack_objects(&mut self, max_stack_objects: Option<u32>) {
        self.max_stack_objects = max_stack_objects;
        self.enforce_stack_size_cap_on_current();
    }

    /// Builder-style form of [`Self::set_max_stack_objects`].
    pub fn with_max_stack_objects(mut self, max_stack_objects: Option<u32>) -> Self {
        self.set_max_stack_objects(max_stack_objects);
        self
    }

    fn enforce_stack_size_cap_on_current(&mut self) {
        if self.terminal.is_some() {
            return;
        }
        let Some(cap) = self.max_stack_objects else {
            return;
        };
        let Some(item) = self.state.stack.get(cap as usize) else {
            return;
        };
        let source = item.source;
        let mechanic = crate::engine::UnsupportedMechanic::StackSizeCapExceeded;
        self.state.engine.halted = Some((mechanic, source));
        let _ = self.surface.discard_unanswered_scan();
        self.flat_action_cache_spare = None;
        self.flat_action_cache_spare_v2 = None;
        self.current = None;
        self.terminal = Some(halted_terminal(
            &self.deck_ids,
            self.deck_hashes,
            self.episode_id,
            format!("engine_halted:{mechanic:?}:source:{}", source.0),
            self.policy_step_count,
            self.physical_decision_count,
        ));
    }

    /// Crate-private immutable provenance needed to seed the native full-
    /// episode trajectory accumulator. These hashes were resolved and checked
    /// when this session was constructed; callers cannot replace them.
    pub(crate) fn native_full_trajectory_deck_hashes_v1(&self) -> SessionDeckHashesV1 {
        self.deck_hashes
    }

    /// Audit-only counts for the live flat-action cache and backing arena.
    #[cfg(any(test, feature = "flat-action-diagnostic"))]
    pub fn diagnostic_current_flat_action_shape_v1(
        &self,
    ) -> Option<FlatActionDecisionDiagnosticV1> {
        let current = self.current.as_ref()?;
        let cache = current.flat_action_cache.as_ref()?;
        Some(FlatActionDecisionDiagnosticV1 {
            arena_object_count: u32::try_from(self.state.objects.iter().count()).ok()?,
            action_count: u32::try_from(cache.actions.len()).ok()?,
            ref_count: u32::try_from(cache.refs.len()).ok()?,
            referenced_object_count: u16::try_from(cache.objects.len()).ok()?,
        })
    }

    /// Audit-only access to the already-constructed binding for timing the
    /// consume path independently of public-row copying. Production actors
    /// obtain this binding from [`Self::encode_current_flat_action_slice_v1`].
    #[cfg(any(test, feature = "flat-action-diagnostic"))]
    pub fn diagnostic_current_flat_action_binding_v1(&self) -> Option<FlatActionDecisionBindingV1> {
        self.current
            .as_ref()?
            .flat_action_cache
            .as_ref()
            .map(|cache| cache.binding)
    }

    /// Audit-only hash-cost probe over already-materialized private rows.
    ///
    /// Normal encode and consume never call this method. It exists so a
    /// diagnostic can quantify the once-per-new-decision v1 SHA cost without
    /// conflating it with reference resolution or environment transitions.
    #[cfg(any(test, feature = "flat-action-diagnostic"))]
    pub fn diagnostic_recompute_flat_action_commitment_v1(
        &self,
    ) -> Result<[u8; 16], FlatActionDecisionSliceErrorV1> {
        let current = self
            .current
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::NoCurrentDecision)?;
        if let Some(error) = current.flat_action_cache_error {
            return Err(error);
        }
        let cache = current
            .flat_action_cache
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding)?;
        flat_action_commitment_from_rows_v1(
            current.actor.into(),
            &cache.actions,
            &cache.refs,
            &cache.objects,
        )
    }

    /// Audit-only reconstruction of the current private cache using its own
    /// retained vector capacities. A successful rebuild leaves the public
    /// binding and rows unchanged and exists solely to attribute steady-state
    /// cache allocation and construction cost separately from environment
    /// transitions.
    #[cfg(any(test, feature = "flat-action-diagnostic"))]
    pub fn diagnostic_rebuild_current_flat_action_cache_v1(
        &mut self,
    ) -> Result<[u8; 16], FlatActionDecisionSliceErrorV1> {
        if self.flat_action_contract_mode != FlatActionContractModeV1::V1 {
            return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
        }
        let mut current = self
            .current
            .take()
            .ok_or(FlatActionDecisionSliceErrorV1::NoCurrentDecision)?;
        let reusable = current.flat_action_cache.take();
        let rebuilt = flat_build_action_cache_v1(self, &current, reusable);
        match rebuilt {
            Ok(cache) => {
                let commitment = cache.binding.candidate_order_commitment;
                flat_install_action_cache_build_result_v1(&mut current, Ok(cache));
                self.current = Some(current);
                Ok(commitment)
            }
            Err(error) => {
                flat_install_action_cache_build_result_v1(&mut current, Err(error));
                self.current = Some(current);
                Err(error)
            }
        }
    }

    /// Encodes only the exact current executable action binding and ordered
    /// action semantics. Full state globals, object features, relations, and
    /// scorer inputs are deliberately outside this partial contract. The
    /// schema-only `ChooseEffectColor` and `ChooseEffectNumber` rows fail
    /// closed until policy-v5 has matching executable actions.
    pub fn encode_current_flat_action_slice_v1(
        &self,
        expected: FastActorDecisionV1,
        buffers: &mut FlatActionDecisionSliceBuffersV1<'_>,
    ) -> Result<FlatActionDecisionSliceV1, FlatActionDecisionSliceErrorV1> {
        let current = self
            .current
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::NoCurrentDecision)?;
        flat_validate_expected_decision_v1(self, current, expected)?;
        if self.flat_action_contract_mode != FlatActionContractModeV1::V1 {
            return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
        }
        if let Some(error) = current.flat_action_cache_error {
            return Err(error);
        }
        let cache = current
            .flat_action_cache
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding)?;
        // Pass one validates the live private semantics, decision context,
        // actor-visible references, and their exact cached rows without
        // rescanning unrelated arena objects or recomputing SHA-256.
        flat_validate_action_cache_v1(self, current, cache)?;
        let action_count = cache.actions.len();
        let ref_count = cache.refs.len();
        let object_count = cache.objects.len();

        if buffers.actions.len() < action_count {
            return Err(FlatActionDecisionSliceErrorV1::InsufficientActionCapacity {
                required: action_count,
                available: buffers.actions.len(),
            });
        }
        if buffers.refs.len() < ref_count {
            return Err(FlatActionDecisionSliceErrorV1::InsufficientRefCapacity {
                required: ref_count,
                available: buffers.refs.len(),
            });
        }
        if buffers.objects.len() < object_count {
            return Err(FlatActionDecisionSliceErrorV1::InsufficientObjectCapacity {
                required: object_count,
                available: buffers.objects.len(),
            });
        }

        // Pass two copies only the active prefixes from the validated private
        // cache. Caller-owned tails remain byte-for-byte untouched.
        buffers.actions[..action_count].copy_from_slice(&cache.actions);
        buffers.refs[..ref_count].copy_from_slice(&cache.refs);
        buffers.objects[..object_count].copy_from_slice(&cache.objects);

        Ok(FlatActionDecisionSliceV1 {
            binding: cache.binding,
            active_action_count: cache.binding.legal_action_count,
            active_ref_count: u32::try_from(ref_count)
                .expect("flat reference count passed u32 cache construction"),
            active_object_count: u16::try_from(object_count)
                .expect("flat object count passed u16 cache construction"),
        })
    }

    /// Encodes the explicit V2 action contract.  V2 admits card token 65,536
    /// and serializes every token as little-endian `u32`; it never reuses a V1
    /// binding or commitment as consume authority.
    pub fn encode_current_flat_action_slice_v2(
        &self,
        expected: FastActorDecisionV1,
        buffers: &mut FlatActionDecisionSliceBuffersV2<'_>,
    ) -> Result<FlatActionDecisionSliceV2, FlatActionDecisionSliceErrorV1> {
        let current = self
            .current
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::NoCurrentDecision)?;
        flat_validate_expected_decision_v1(self, current, expected)?;
        if self.flat_action_contract_mode != FlatActionContractModeV1::V2 {
            return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
        }
        if let Some(error) = current.flat_action_cache_error_v2 {
            return Err(error);
        }
        let cache = current
            .flat_action_cache_v2
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding)?;
        flat_validate_action_cache_v2(self, current, cache)?;
        let action_count = cache.actions.len();
        let ref_count = cache.refs.len();
        let object_count = cache.objects.len();

        if buffers.actions.len() < action_count {
            return Err(FlatActionDecisionSliceErrorV1::InsufficientActionCapacity {
                required: action_count,
                available: buffers.actions.len(),
            });
        }
        if buffers.refs.len() < ref_count {
            return Err(FlatActionDecisionSliceErrorV1::InsufficientRefCapacity {
                required: ref_count,
                available: buffers.refs.len(),
            });
        }
        if buffers.objects.len() < object_count {
            return Err(FlatActionDecisionSliceErrorV1::InsufficientObjectCapacity {
                required: object_count,
                available: buffers.objects.len(),
            });
        }
        buffers.actions[..action_count].copy_from_slice(&cache.actions);
        buffers.refs[..ref_count].copy_from_slice(&cache.refs);
        buffers.objects[..object_count].copy_from_slice(&cache.objects);
        Ok(FlatActionDecisionSliceV2 {
            binding: cache.binding,
            active_action_count: cache.binding.legal_action_count,
            active_ref_count: u32::try_from(ref_count)
                .expect("flat V2 reference count passed u32 cache construction"),
            active_object_count: u16::try_from(object_count)
                .expect("flat V2 object count passed u16 cache construction"),
        })
    }

    /// Builds the authoritative schema-v5 actor observation for the complete
    /// typed flat-policy producer after validating the exact fast-actor
    /// decision binding. This crate-private bridge deliberately returns the
    /// typed observation, not JSON, elides only model-forbidden human-readable
    /// text, and does not expose session state or surface authority to sibling
    /// modules.
    pub(crate) fn flat_policy_observation_v1(
        &self,
        expected: FastActorDecisionV1,
    ) -> Result<ObservationV5, FlatActionDecisionSliceErrorV1> {
        let current = self
            .current
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::NoCurrentDecision)?;
        flat_validate_expected_decision_v1(self, current, expected)?;
        if self.flat_action_contract_mode != FlatActionContractModeV1::V1 {
            return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
        }
        if let Some(error) = current.flat_action_cache_error {
            return Err(error);
        }
        let cache = current
            .flat_action_cache
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding)?;
        flat_validate_action_cache_v1(self, current, cache)?;
        observe_policy_v5_unhashed_for_flat_policy(
            &self.state,
            &self.surface,
            current.actor,
            self.policy_step_count,
            current.physical_decision_id,
            current.substep_index,
            current.substep_count,
        )
        .map_err(|_| FlatActionDecisionSliceErrorV1::CorruptCurrentBinding)
    }

    pub(crate) fn flat_policy_observation_v2(
        &self,
        expected: FastActorDecisionV1,
    ) -> Result<ObservationV5, FlatActionDecisionSliceErrorV1> {
        let current = self
            .current
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::NoCurrentDecision)?;
        flat_validate_expected_decision_v1(self, current, expected)?;
        if self.flat_action_contract_mode != FlatActionContractModeV1::V2 {
            return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
        }
        if let Some(error) = current.flat_action_cache_error_v2 {
            return Err(error);
        }
        let cache = current
            .flat_action_cache_v2
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding)?;
        flat_validate_action_cache_v2(self, current, cache)?;
        observe_policy_v5_unhashed_for_flat_policy(
            &self.state,
            &self.surface,
            current.actor,
            self.policy_step_count,
            current.physical_decision_id,
            current.substep_index,
            current.substep_count,
        )
        .map_err(|_| FlatActionDecisionSliceErrorV1::CorruptCurrentBinding)
    }

    /// Revalidates a memoized full-policy encoder cache without rebuilding an
    /// allocating observation.  Equality with the session-owned action
    /// binding is necessary but does not grant consume authority.
    pub(crate) fn flat_policy_validate_cached_binding_v1(
        &self,
        expected: FastActorDecisionV1,
        binding: FlatActionDecisionBindingV1,
    ) -> Result<(), FlatActionDecisionSliceErrorV1> {
        let current = self
            .current
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::NoCurrentDecision)?;
        flat_validate_expected_decision_v1(self, current, expected)?;
        if self.flat_action_contract_mode != FlatActionContractModeV1::V1 {
            return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
        }
        if let Some(error) = current.flat_action_cache_error {
            return Err(error);
        }
        let cache = current
            .flat_action_cache
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding)?;
        flat_validate_action_cache_v1(self, current, cache)?;
        if cache.binding != binding {
            return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
        }
        Ok(())
    }

    pub(crate) fn flat_policy_validate_cached_binding_v2(
        &self,
        expected: FastActorDecisionV1,
        binding: FlatActionDecisionBindingV2,
    ) -> Result<(), FlatActionDecisionSliceErrorV1> {
        let current = self
            .current
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::NoCurrentDecision)?;
        flat_validate_expected_decision_v1(self, current, expected)?;
        if self.flat_action_contract_mode != FlatActionContractModeV1::V2 {
            return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
        }
        if let Some(error) = current.flat_action_cache_error_v2 {
            return Err(error);
        }
        let cache = current
            .flat_action_cache_v2
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding)?;
        flat_validate_action_cache_v2(self, current, cache)?;
        if cache.binding != binding {
            return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
        }
        Ok(())
    }

    /// Returns the already-constructed V2 binding only after revalidating the
    /// current private cache against the live decision. The native uniform
    /// opponent uses this to commit the exact candidate ordering before the
    /// accepted action advances and recycles that cache.
    pub(crate) fn native_full_trajectory_current_binding_v2(
        &self,
        expected: FastActorDecisionV1,
    ) -> Result<FlatActionDecisionBindingV2, FlatActionDecisionSliceErrorV1> {
        let current = self
            .current
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::NoCurrentDecision)?;
        flat_validate_expected_decision_v1(self, current, expected)?;
        if self.flat_action_contract_mode != FlatActionContractModeV1::V2 {
            return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
        }
        if let Some(error) = current.flat_action_cache_error_v2 {
            return Err(error);
        }
        let cache = current
            .flat_action_cache_v2
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding)?;
        flat_validate_action_cache_v2(self, current, cache)?;
        Ok(cache.binding)
    }

    /// Applies an index only if the complete flat action binding, including
    /// the ordered 128-bit compact-candidate commitment, still matches this
    /// session's private current decision. Live semantics and referenced
    /// object meanings are revalidated against the private cache, but the
    /// whole-arena preflight and SHA-256 commitment are not recomputed.
    pub fn consume_current_flat_action_slice_v1(
        &mut self,
        binding: FlatActionDecisionBindingV1,
        selected_index: u32,
    ) -> Result<FastActorResponseV1, RlSessionError> {
        let cached_binding = {
            let current = self.current.as_ref().ok_or_else(|| {
                session_error(
                    RlSessionErrorCode::StaleEnvironmentBinding,
                    "flat action result has no active decision to consume",
                )
            })?;
            if self.flat_action_contract_mode != FlatActionContractModeV1::V1 {
                return Err(session_error(
                    RlSessionErrorCode::StaleEnvironmentBinding,
                    "flat V1 action result cannot consume a V2-mode session",
                ));
            }
            let cache = current.flat_action_cache.as_ref().ok_or_else(|| {
                session_error(
                    RlSessionErrorCode::StaleEnvironmentBinding,
                    "active decision has no private flat action cache",
                )
            })?;
            flat_validate_action_cache_for_consume_v1(self, current, cache).map_err(|_| {
                session_error(
                    RlSessionErrorCode::StaleEnvironmentBinding,
                    "active decision cannot reproduce its private flat action rows",
                )
            })?;
            cache.binding
        };
        if binding != cached_binding {
            return Err(session_error(
                RlSessionErrorCode::StaleEnvironmentBinding,
                "flat action result does not match the complete active decision binding",
            ));
        }
        self.step(
            binding.episode_id,
            binding.bound_policy_step_count,
            selected_index,
        )
    }

    pub fn consume_current_flat_action_slice_v2(
        &mut self,
        binding: FlatActionDecisionBindingV2,
        selected_index: u32,
    ) -> Result<FastActorResponseV1, RlSessionError> {
        let cached_binding = {
            let current = self.current.as_ref().ok_or_else(|| {
                session_error(
                    RlSessionErrorCode::StaleEnvironmentBinding,
                    "flat V2 action result has no active decision to consume",
                )
            })?;
            if self.flat_action_contract_mode != FlatActionContractModeV1::V2 {
                return Err(session_error(
                    RlSessionErrorCode::StaleEnvironmentBinding,
                    "flat V2 action result cannot consume a V1-mode session",
                ));
            }
            let cache = current.flat_action_cache_v2.as_ref().ok_or_else(|| {
                session_error(
                    RlSessionErrorCode::StaleEnvironmentBinding,
                    "active decision has no private flat V2 action cache",
                )
            })?;
            flat_validate_action_cache_v2(self, current, cache).map_err(|_| {
                session_error(
                    RlSessionErrorCode::StaleEnvironmentBinding,
                    "active decision cannot reproduce its private flat V2 action rows",
                )
            })?;
            cache.binding
        };
        if binding != cached_binding {
            return Err(session_error(
                RlSessionErrorCode::StaleEnvironmentBinding,
                "flat V2 action result does not match the complete active decision binding",
            ));
        }
        self.step(
            binding.episode_id,
            binding.bound_policy_step_count,
            selected_index,
        )
    }

    pub fn policy_step_count(&self) -> u64 {
        self.policy_step_count
    }

    pub fn physical_decision_count(&self) -> u64 {
        self.physical_decision_count
    }

    pub fn diagnostic_state_hash(&self) -> u64 {
        self.state.diagnostic_state_hash()
    }

    /// Read-only access to the underlying game state, for the `GameSummaryV1`
    /// extractor (design section 3, W3), which needs `state.turn` and
    /// `state.engine.event_history` directly. Deliberately `&GameState`,
    /// never `&mut`: the extractor watches, it does not drive.
    pub fn game_state(&self) -> &crate::state::GameState {
        &self.state
    }

    /// The current decision as MageZero's XMage graph (`xmage_graph_v1`):
    /// its candidates follow the legal actions' order. None at a terminal.
    pub fn xmage_graph_v1(&self, debug_names: bool) -> Option<crate::xmage_graph_v1::XmageGraphV1> {
        let current = self.current.as_ref()?;
        Some(crate::xmage_graph_v1::encode_decision_v1(
            &self.state,
            &self.surface,
            current.actor,
            &current.origin_decision,
            &current.candidates,
            debug_names,
        ))
    }

    /// The current decision's encoder inputs, for the encoder's equivalence test.
    #[cfg(test)]
    pub(crate) fn xmage_graph_inputs_for_test_v1(
        &self,
    ) -> (
        &crate::state::GameState,
        &PolicySurfaceV5,
        crate::ids::PlayerId,
        &PolicyDecisionV5,
        &[CorePolicyActionCandidateV1],
    ) {
        let current = self.current.as_ref().expect("a current decision");
        (
            &self.state,
            &self.surface,
            current.actor,
            &current.origin_decision,
            &current.candidates,
        )
    }

    pub(crate) fn enable_spellbench_neutral_choices(&mut self) {
        assert_eq!(
            self.policy_step_count, 0,
            "neutral choices are a reset-only option"
        );
        self.state.engine.spellbench_neutral_v1.choices = true;
    }

    /// Opts this game into name-level hand departures (issue #531, see
    /// `GameState::hand_departures_by_name_v1`): known-hand rows never tell
    /// which copy of a name left a hand. Changes what observations show, so
    /// it is a new runtime identity, refused after the first policy step.
    pub fn enable_hand_departures_by_name_v1(&mut self) -> Result<(), String> {
        if self.policy_step_count != 0 {
            return Err("name-level hand departures are a reset-only option".into());
        }
        self.state.enable_hand_departures_by_name_v1();
        Ok(())
    }

    /// Opts a new game into name-level reveals and departures (issue #567).
    /// Enable this before the first policy step and record it as part of the
    /// runtime identity for any resulting policy or evaluation.
    pub fn enable_hand_knowledge_by_name_v2(&mut self) -> Result<(), String> {
        if self.policy_step_count != 0 {
            return Err("name-level hand knowledge is a reset-only option".into());
        }
        self.state.enable_hand_knowledge_by_name_v2();
        if self.flat_action_contract_mode == FlatActionContractModeV1::V2
            && self.state.engine.pending_effect.is_some()
        {
            if let Some(mut current) = self.current.take() {
                let reusable = current.flat_action_cache_v2.take();
                let cache = flat_build_action_cache_v2(self, &current, reusable);
                flat_install_action_cache_build_result_v2(&mut current, cache);
                self.current = Some(current);
            }
        }
        Ok(())
    }

    /// Audit-only counterpart to
    /// [`RlEpisodeSessionV1::privileged_core_environment_hash`]. It is never
    /// computed by reset/step and therefore does not tax the actor loop.
    pub fn privileged_core_environment_hash(&self) -> u64 {
        let current = self
            .current
            .as_ref()
            .map(|decision| CoreEnvironmentDecisionRefV1 {
                actor: decision.actor,
                physical_decision_id: decision.physical_decision_id,
                substep_index: decision.substep_index,
                substep_count: decision.substep_count,
                environment_revision: decision.environment_revision,
                bound_policy_step_count: decision.bound_policy_step_count,
                bound_physical_decision_count: decision.bound_physical_decision_count,
                legal_action_semantics: decision
                    .candidates
                    .iter()
                    .map(|candidate| &candidate.semantic)
                    .collect(),
            });
        compute_core_environment_hash(
            &self.state,
            &self.surface,
            self.environment_revision,
            self.policy_step_count,
            self.physical_decision_count,
            current,
        )
        .expect("fast actor core environment serializes")
    }

    /// Opt into a runtime rules profile from this point of the game on (see
    /// `engine::RuntimeRulesV1`). It changes which choices later effects
    /// expose, never the current decision, so a caller can replay a
    /// historical game to a root and continue under the new profile.
    /// Refused when the profile would remove a choice some card in the game
    /// can read. This is a session-level check across both decks.
    pub fn set_runtime_rules_v1(
        &mut self,
        rules: crate::engine::RuntimeRulesV1,
    ) -> Result<(), String> {
        if rules.order_graveyard_batches_v1
            || self.state.engine.runtime_rules.order_graveyard_batches_v1
        {
            return Err("native graveyard ordering requires its own session consumer".into());
        }
        if rules.auto_unobservable_graveyard_order
            && crate::engine::graveyard_order_readers_present(&self.state)
        {
            return Err(
                "resolution-boundary profile refused: a card in this game reads graveyard order"
                    .into(),
            );
        }
        self.state.engine.runtime_rules = rules;
        Ok(())
    }

    /// Selects how this session's policy surface asks combat declarations
    /// (`CombatDecisionsV1`). Set when the game is built, before any combat;
    /// refused during a combat scan.
    pub fn set_combat_decisions_v1(
        &mut self,
        mode: crate::policy_surface_v5::CombatDecisionsV1,
    ) -> Result<(), String> {
        self.surface.set_combat_decisions_v1(mode)
    }

    /// Per player (by `PlayerId` index): each declaration is asked in the
    /// style of the player answering it (`set_combat_decisions_by_player_v1`
    /// on the surface).
    pub fn set_combat_decisions_by_player_v1(
        &mut self,
        modes: [crate::policy_surface_v5::CombatDecisionsV1; 2],
    ) -> Result<(), String> {
        self.surface.set_combat_decisions_by_player_v1(modes)
    }

    /// Audit-only copy of the current canonical semantic action order.
    ///
    /// The fast actor deliberately omits semantic records from its hot
    /// response. Benchmarks that need to prove full-v5 parity may call this
    /// outside their timed loop; reset and step never invoke it.
    pub fn diagnostic_current_action_semantics(&self) -> Option<Vec<ActionSemanticV1>> {
        self.current.as_ref().map(|decision| {
            decision
                .candidates
                .iter()
                .map(|candidate| candidate.semantic.clone())
                .collect()
        })
    }

    /// Private state view used only by the kernel-native search core's static
    /// evaluator. The searcher receives `&FastActorSessionV1`, clones before
    /// every simulation, and never obtains mutable access to the authoritative
    /// episode through this boundary.
    pub(crate) fn kernel_search_state_v1(&self) -> &crate::state::GameState {
        &self.state
    }

    /// Disposable V4 search view. V2 executable candidates can exist even when
    /// their flat cache rejects an undisclosed library reference. Never read
    /// that cache here. Map canonical search actions back to the live menu.
    pub(crate) fn kernel_search_v4_root_clone_v3(
        &self,
        expected: FastActorDecisionV1,
    ) -> Result<(Self, Vec<u32>), crate::kernel_native_search_opponent_v1::KernelNativeSearchErrorV1>
    {
        use crate::kernel_native_search_opponent_v1::KernelNativeSearchErrorV1 as Error;
        if self.current_response() != FastActorResponseV1::Decision(expected) {
            return Err(Error::InvalidDecision);
        }
        if !matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::V2 | FlatActionContractModeV1::V3
        ) {
            return Err(Error::UnsupportedFlatActionContract);
        }
        let original = &self
            .current
            .as_ref()
            .ok_or(Error::InvalidDecision)?
            .candidates;
        let mut copy = self.clone();
        copy.flat_action_contract_mode = FlatActionContractModeV1::V3;
        let mut current = copy.current.take().ok_or(Error::InvalidDecision)?;
        current.flat_action_cache = None;
        current.flat_action_cache_error = None;
        current.flat_action_cache_v2 = None;
        current.flat_action_cache_error_v2 = None;
        // V3 normalization supplies ordering; V4 derives fresh rows even when
        // the V3 cache rejects a frozen hidden trigger source.
        let cache = flat_action_v3::prepare_and_build_v3(&copy, &mut current);
        flat_install_action_cache_build_result_v2(&mut current, cache);
        if current.candidates.len() != original.len() {
            return Err(Error::HiddenStateContract);
        }
        let mut used = vec![false; original.len()];
        let mut indices = Vec::with_capacity(original.len());
        // PolicyActionV5 contains the complete executable command, including
        // physical object handles. FastActorCurrentCandidateProofV1 copies
        // exactly this command into the mutation path. Equal commands therefore
        // have equal engine behavior even if visible semantic normalization
        // differs. The used-index mask keeps any equal commands bijective.
        for candidate in &current.candidates {
            let index = original
                .iter()
                .enumerate()
                .position(|(index, before)| {
                    !used[index] && before.policy_action == candidate.policy_action
                })
                .ok_or(Error::HiddenStateContract)?;
            used[index] = true;
            indices.push(u32::try_from(index).map_err(|_| Error::CorruptTree)?);
        }
        copy.flat_action_cache_spare = None;
        copy.flat_action_cache_spare_v2 = None;
        copy.current = Some(current);
        copy.kernel_search_action_token_v4(expected)?;
        Ok((copy, indices))
    }

    #[cfg(test)]
    pub(crate) fn kernel_search_state_mut_for_test_v1(&mut self) -> &mut crate::state::GameState {
        &mut self.state
    }

    #[cfg(test)]
    pub(crate) fn from_v2_search_fixture_state_v3(state: crate::state::GameState) -> Self {
        let mut session = Self::from_v3_fixture_state(state);
        session.flat_action_contract_mode = FlatActionContractModeV1::V2;
        let mut current = session.current.take().unwrap();
        current.candidates = flat_scan_menu_v2(
            &session.surface,
            &session.state,
            &current.origin_decision,
            core_policy_action_candidates_v5(&current.origin_decision, &session.state).unwrap(),
        )
        .unwrap();
        let cache = flat_build_action_cache_v2(&session, &current, None);
        flat_install_action_cache_build_result_v2(&mut current, cache);
        session.current = Some(current);
        session
    }

    pub(crate) fn kernel_search_private_diagnostic_identity_v1(&self) -> &str {
        self.state.diagnostic_state_hash_algorithm()
    }

    /// Produces one transactionally admitted determinization of the current
    /// actor's represented information set. Unknown identities are sampled in
    /// the clone, then the exact root observation, ordered action semantics,
    /// and complete V2 flat binding are regenerated and compared with the
    /// authoritative root. A mismatch returns no sampled session.
    pub(crate) fn kernel_search_redeterminized_clone_v1(
        &self,
        simulation_seed: u64,
    ) -> Result<
        FastActorSessionV1,
        crate::kernel_native_search_opponent_v1::KernelNativeSearchErrorV1,
    > {
        self.kernel_search_redeterminized_clone_core_v1(simulation_seed, |_state, _actor| {})
    }

    /// Test-only entry to the same boundary as
    /// [`Self::kernel_search_redeterminized_clone_v1`]. `corruption` runs
    /// once, after the honest hidden-zone resample and before the
    /// rebuild-and-compare admission check, so it can manufacture a genuine
    /// post-redetermination mismatch for adversarial tests of that check.
    /// This function does not exist outside `cfg(test)`; no production call
    /// site can construct a corrupting closure, so no production path can
    /// reach it.
    #[cfg(test)]
    pub(crate) fn kernel_search_redeterminized_clone_for_test_v1(
        &self,
        simulation_seed: u64,
        corruption: impl FnOnce(&mut crate::state::GameState, PlayerId),
    ) -> Result<
        FastActorSessionV1,
        crate::kernel_native_search_opponent_v1::KernelNativeSearchErrorV1,
    > {
        self.kernel_search_redeterminized_clone_core_v1(simulation_seed, corruption)
    }

    /// Shared implementation behind
    /// [`Self::kernel_search_redeterminized_clone_v1`] and its test-only
    /// sibling above. `post_redetermination_hook` is called once, after
    /// `redeterminize_hidden_zones_v1` and before the rebuild that produces
    /// `after_observation` / `after_semantics` / `after_binding`. The
    /// production wrapper always passes a no-op closure, so this is
    /// byte-for-byte the same admission logic production runs.
    fn kernel_search_redeterminized_clone_core_v1(
        &self,
        simulation_seed: u64,
        post_redetermination_hook: impl FnOnce(&mut crate::state::GameState, PlayerId),
    ) -> Result<
        FastActorSessionV1,
        crate::kernel_native_search_opponent_v1::KernelNativeSearchErrorV1,
    > {
        use crate::kernel_native_search_opponent_v1::KernelNativeSearchErrorV1;

        if self.flat_action_contract_mode != FlatActionContractModeV1::V2 {
            return Err(KernelNativeSearchErrorV1::UnsupportedFlatActionContract);
        }
        let current = self
            .current
            .as_ref()
            .ok_or(KernelNativeSearchErrorV1::InvalidDecision)?;
        let FastActorResponseV1::Decision(expected) = self.current_response() else {
            return Err(KernelNativeSearchErrorV1::InvalidDecision);
        };
        let actor = current.actor;
        crate::fiendish_panda_v1::require_legacy_supported(&self.state, Some(actor))
            .map_err(|_| KernelNativeSearchErrorV1::HiddenStateContract)?;
        let before_observation = self.flat_policy_observation_v2(expected)?;
        let before_semantics = self
            .diagnostic_current_action_semantics()
            .ok_or(KernelNativeSearchErrorV1::InvalidDecision)?;
        let before_binding = self.native_full_trajectory_current_binding_v2(expected)?;

        let mut sampled = self.clone();
        crate::kernel_native_search_opponent_v1::redeterminize_hidden_zones_v1(
            &mut sampled.state,
            actor,
            simulation_seed,
        )?;
        post_redetermination_hook(&mut sampled.state, actor);

        let mut refreshed = sampled
            .current
            .take()
            .ok_or(KernelNativeSearchErrorV1::InvalidDecision)?;
        let candidates =
            core_policy_action_candidates_v5(&refreshed.origin_decision, &sampled.state)
                .and_then(|raw| {
                    flat_scan_menu_v2(
                        &sampled.surface,
                        &sampled.state,
                        &refreshed.origin_decision,
                        raw,
                    )
                    .map_err(RlContractError)
                })
                .map_err(|_| KernelNativeSearchErrorV1::HiddenStateContract)?;
        let after_semantics: Vec<ActionSemanticV1> = candidates
            .iter()
            .map(|candidate| candidate.semantic.clone())
            .collect();
        if after_semantics != before_semantics {
            return Err(KernelNativeSearchErrorV1::HiddenStateContract);
        }
        refreshed.candidates = candidates;
        refreshed.flat_action_cache = None;
        refreshed.flat_action_cache_error = None;
        refreshed.flat_action_cache_v2 = None;
        refreshed.flat_action_cache_error_v2 = None;
        let cache = flat_build_action_cache_v2(&sampled, &refreshed, None)
            .map_err(|_| KernelNativeSearchErrorV1::HiddenStateContract)?;
        flat_install_action_cache_build_result_v2(&mut refreshed, Ok(cache));
        sampled.flat_action_cache_spare = None;
        sampled.flat_action_cache_spare_v2 = None;
        sampled.current = Some(refreshed);

        let after_observation = sampled.flat_policy_observation_v2(expected)?;
        let after_binding = sampled.native_full_trajectory_current_binding_v2(expected)?;
        if after_observation != before_observation || after_binding != before_binding {
            return Err(KernelNativeSearchErrorV1::HiddenStateContract);
        }
        Ok(sampled)
    }

    /// Test-only semantic-to-flat audit bridge.
    ///
    /// The caller must supply the retained ordered semantic rows. Equality is
    /// checked against the live private candidates before the production V2
    /// cache validator regenerates every core/reference row through
    /// `flat_action_core_and_refs_v1`. Only that validated cache is copied into
    /// the returned typed commitment.
    #[cfg(test)]
    pub(crate) fn diagnostic_bind_retained_action_semantics_v2(
        &self,
        retained: &[ActionSemanticV1],
    ) -> Result<FastActorSemanticBindingAuditV2, FlatActionDecisionSliceErrorV1> {
        let current = self
            .current
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::NoCurrentDecision)?;
        if self.flat_action_contract_mode != FlatActionContractModeV1::V2
            || current.candidates.len() != retained.len()
            || current
                .candidates
                .iter()
                .zip(retained)
                .any(|(candidate, retained)| candidate.semantic != *retained)
        {
            return Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
        }
        if let Some(error) = current.flat_action_cache_error_v2 {
            return Err(error);
        }
        let cache = current
            .flat_action_cache_v2
            .as_ref()
            .ok_or(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding)?;
        flat_validate_action_cache_v2(self, current, cache)?;
        Ok(FastActorSemanticBindingAuditV2 {
            binding: cache.binding,
            operational_actions: cache.actions.clone(),
            operational_refs: cache.refs.clone(),
            operational_objects: cache.objects.clone(),
        })
    }

    /// Regret census: one determinization of the current actor's information
    /// set. Unknown hand/library identities are resampled in the clone; the
    /// current decision's cached candidates are kept, so the caller applies a
    /// root action before any hidden identity can be observed.
    ///
    /// Cards that the actor's own pending effect selection offers (every card
    /// a library search can find) are known to the actor and keep their
    /// identities. Resampling them would break the engine's stored candidate
    /// set, so every cached candidate of a library-search decision would fail
    /// in place.
    pub(crate) fn census_redeterminized_clone_v1(&self, seed: u64) -> Result<Self, String> {
        use crate::kernel_native_search_opponent_v1::{
            pending_selection_hidden_objects_v1, redeterminize_hidden_zones_pinned_v1,
        };
        self.refuse_curator_sampling_v1()?;
        let actor = self.current.as_ref().ok_or("no current decision")?.actor;
        let pinned = pending_selection_hidden_objects_v1(&self.state, actor);
        let mut sampled = self.clone();
        redeterminize_hidden_zones_pinned_v1(&mut sampled.state, actor, seed, &pinned)
            .map_err(|error| error.to_string())?;
        // Reject provenance linked to relabeled hidden sources. Do not pin a
        // hidden source to its real slot, or keep redrawing until it survives.
        let changed: Vec<_> = self
            .state
            .objects
            .iter()
            .filter_map(|(id, before)| {
                let after = sampled.state.objects.get(id);
                (matches!(before.zone, Zone::Hand | Zone::Library)
                    && before.card_def != after.card_def)
                    .then_some(id)
            })
            .collect();
        if flat_action_v4::census_hidden_source_conflicts_v1(&self.state, &changed) {
            return Err("hidden-source provenance conflict".to_string());
        }
        Ok(sampled)
    }

    pub(crate) fn refuse_curator_sampling_v1(&self) -> Result<(), String> {
        if self.state.curator_unordered_reveal_v1 {
            return Err("Curator profile has no unordered-pile sampler".into());
        }
        Ok(())
    }

    /// Limited match search (issue #110 milestone 6): the census world with a
    /// caller rewrite of the actor's unknown slots. Unlike the census clone,
    /// every unknown slot of both owners counts as changed, whether or not its
    /// identity moved, so a rejection depends only on public structure and
    /// never on which hidden card sat in a slot.
    #[cfg(feature = "limited-fdn-fixtures")]
    pub(crate) fn limited_belief_clone_v1(
        &self,
        seed: u64,
        rewrite: impl FnOnce(&mut crate::state::GameState, PlayerId, &[ObjectId]) -> Result<(), String>,
    ) -> Result<Self, String> {
        use crate::kernel_native_search_opponent_v1::{
            pending_selection_hidden_objects_v1, redeterminize_hidden_zones_pinned_v1,
        };
        self.refuse_sampled_kinship_checkpoint_v1()?;
        let actor = self.current.as_ref().ok_or("no current decision")?.actor;
        let pinned = pending_selection_hidden_objects_v1(&self.state, actor);
        let slots: Vec<_> = [PlayerId::P0, PlayerId::P1]
            .into_iter()
            .flat_map(|owner| {
                crate::limited_match_v1::unknown_slots_v1(&self.state, actor, owner, &pinned)
            })
            .collect();
        if flat_action_v4::census_hidden_source_conflicts_v1(&self.state, &slots) {
            return Err("hidden-source provenance conflict".to_string());
        }
        let mut sampled = self.clone();
        redeterminize_hidden_zones_pinned_v1(&mut sampled.state, actor, seed, &pinned)
            .map_err(|error| error.to_string())?;
        rewrite(&mut sampled.state, actor, &pinned)?;
        Ok(sampled)
    }

    /// Closed-list v2 installs an independent future RNG and never draws
    /// from the opponent's native unknown identities. The disposable clone
    /// keeps the original root binding for applying the selected index.
    #[cfg(feature = "limited-fdn-fixtures")]
    pub(crate) fn limited_closed_list_clone_v2(
        &self,
        seed: u64,
        belief: &crate::limited_match_v1::LimitedBeliefV1,
    ) -> Result<Self, String> {
        use crate::kernel_native_search_opponent_v1::pending_selection_hidden_objects_v1;
        use crate::limited_match_v1::closed_list_v2;

        if self.flat_action_contract_mode != FlatActionContractModeV1::RulesOnlyV1
            || !self.state.hand_knowledge_by_name_v2
        {
            return Err("closedlist-v2 requires rules-only play with name-level hand facts".into());
        }
        self.refuse_sampled_kinship_checkpoint_v1()?;
        let actor = self.current.as_ref().ok_or("no current decision")?.actor;
        let pinned = pending_selection_hidden_objects_v1(&self.state, actor);
        if pinned.iter().any(|id| {
            self.state.players[actor.opponent().index()]
                .hand
                .contains(id)
        }) {
            return Err("opponent hand selection binds physical copies".into());
        }
        if self.state.objects.iter().any(|(_, card)| {
            card.v4
                .face_down_v1
                .is_some_and(|face| face.lookers & (1 << actor.index()) == 0)
        }) {
            return Err("unknown face-down identity".into());
        }
        let slots = closed_list_v2::resampled_slots(&self.state, actor, &pinned);
        let changed: Vec<_> = slots.iter().flatten().copied().collect();
        if flat_action_v4::census_hidden_source_conflicts_v1(&self.state, &changed) {
            return Err("hidden-source provenance conflict".into());
        }
        let mut sampled = self.clone();
        closed_list_v2::rewrite(&mut sampled.state, actor, slots, belief, seed)?;
        sampled.state.resample_future_randomness_for_search_v3(seed);
        Ok(sampled)
    }

    /// Enable the public reveal journal for a fresh rules-only Limited game.
    #[cfg(feature = "limited-fdn-fixtures")]
    pub(crate) fn enable_limited_reveals_v3(&mut self) -> Result<(), String> {
        if self.flat_action_contract_mode != FlatActionContractModeV1::RulesOnlyV1
            || self.policy_step_count != 0
        {
            return Err("closedlist-v3 requires a fresh rules-only session".into());
        }
        self.state.reveal_meaning_v3.enable();
        Ok(())
    }

    #[cfg(feature = "limited-fdn-fixtures")]
    pub(crate) fn limited_closed_list_root_v3(
        &self,
    ) -> Result<LimitedClosedListRootV3<'_>, String> {
        use crate::kernel_native_search_opponent_v1::pending_selection_hidden_objects_v1;
        use crate::limited_match_v1::closed_list_v2;
        use crate::reveal_meaning_v3::RevealReducerV3;

        let typed_full_pool = self.flat_action_contract_mode == FlatActionContractModeV1::KaitoV75
            && self.surface.limited_appendix_v1()
                == crate::policy_surface_v5::LimitedAppendixV1::FullPool;
        if self.flat_action_contract_mode != FlatActionContractModeV1::RulesOnlyV1
            && !typed_full_pool
        {
            return Err("closedlist-v3 requires a rules-only or full-pool owning session".into());
        }
        let actor = self.current.as_ref().ok_or("no current decision")?.actor;
        let courtyard =
            crate::linked_aura_operation_v1::CourtyardSampleV1::from_live(&self.state, actor)?;
        let sampling_state = match &courtyard {
            Some(checkpoint) => checkpoint.original(&self.state)?,
            None => &self.state,
        };
        let opponent = actor.opponent();
        let knowledge = if typed_full_pool {
            self.state
                .reveal_knowledge_v4
                .as_ref()
                .ok_or("full-pool sampling requires public reveal minima")?[actor.index()]
            .clone()
        } else {
            let transcript = self
                .state
                .reveal_meaning_v3
                .transcript(actor)
                .ok_or("closedlist-v3 needs the viewer's public reveal stream")?;
            let mut reducer = RevealReducerV3::default();
            reducer.absorb(&transcript)?;
            reducer.opponent_knowledge(actor)
        };
        let hand_len = sampling_state.players[opponent.index()].hand.len();
        let mut known_names = Vec::new();
        for (def, count) in knowledge.hand(opponent) {
            if count > hand_len - known_names.len() {
                return Err("public reveal minima exceed the hand size".into());
            }
            known_names.extend(std::iter::repeat_n(def, count));
        }
        if sampling_state.objects.iter().any(|(_, card)| {
            card.v4
                .face_down_v1
                .is_some_and(|face| face.lookers & (1 << actor.index()) == 0)
        }) {
            return Err("unknown face-down identity".into());
        }
        let sampled_history = if typed_full_pool {
            crate::sampled_history_v1::capture(sampling_state)?
        } else {
            Default::default()
        };
        let revealed_discard = if typed_full_pool && courtyard.is_none() {
            crate::effect::revealed_discard_sampling_v1::PreparedV1::capture(
                sampling_state,
                actor,
                &known_names,
            )?
        } else {
            None
        };
        let mut pinned = pending_selection_hidden_objects_v1(sampling_state, actor);
        if let Some(discard) = &revealed_discard {
            // Only the proved menu operands can change aliases. Independent
            // retained-source pins are collected separately below.
            pinned.retain(|id| !discard.releases_selection_pin(*id));
        }
        pinned.extend(flat_action_v4::limited_public_source_pins_v3(
            sampling_state,
            actor,
            &sampled_history,
        )?);
        if pinned
            .iter()
            .any(|id| sampling_state.players[opponent.index()].hand.contains(id))
        {
            return Err("opponent hand selection binds physical copies".into());
        }
        let slots = closed_list_v2::resampled_slots(sampling_state, actor, &pinned);
        let library_minima = if typed_full_pool {
            crate::limited_match_v1::library_minima_v1::minimum_names(sampling_state, opponent)
        } else {
            Vec::new()
        };
        Ok(LimitedClosedListRootV3 {
            actor,
            courtyard,
            revealed_discard,
            slots,
            knowledge,
            known_names,
            library_minima,
            typed_full_pool,
            sampled_history,
        })
    }

    /// Sample only the prepared viewer's public root. Rebuild the rules-only
    /// menu in the sample, then order its fresh bindings by the live semantics.
    #[cfg(feature = "limited-fdn-fixtures")]
    pub(crate) fn limited_closed_list_clone_v3(
        &self,
        root: &LimitedClosedListRootV3<'_>,
        seed: u64,
        belief: &crate::limited_match_v1::LimitedBeliefV1,
    ) -> Result<Self, String> {
        use crate::limited_match_v1::closed_list_v2;

        let live = self.current.as_ref().ok_or("no current decision")?;
        let typed_full_pool = self.flat_action_contract_mode == FlatActionContractModeV1::KaitoV75
            && self.surface.limited_appendix_v1()
                == crate::policy_surface_v5::LimitedAppendixV1::FullPool;
        if root.actor != live.actor || root.typed_full_pool != typed_full_pool {
            return Err("sampled root actor or owning profile differs".into());
        }
        let mut sampled = self.clone();
        if let Some(checkpoint) = &root.courtyard {
            sampled.state = checkpoint.original(&self.state)?.clone();
        } else if crate::linked_aura_operation_v1::has_pending(&self.state) {
            return Err("linked operation checkpoint requires sampled replay".into());
        }
        sampled.state.sampled_history_v1 = root.sampled_history.clone();
        let opening = crate::leyline_axe_v1::sampling::prepare(&mut sampled.state, root.actor)?;
        if typed_full_pool {
            let hand_names = root.revealed_discard.as_ref().map_or_else(
                || root.known_names.clone(),
                |discard| discard.names().to_vec(),
            );
            crate::limited_match_v1::curator_sampling_v1::rewrite(
                &mut sampled.state,
                root.actor,
                root.slots.clone(),
                belief,
                seed,
                hand_names,
                &root.library_minima,
            )?;
        } else {
            closed_list_v2::rewrite_names(
                &mut sampled.state,
                root.actor,
                root.slots.clone(),
                belief,
                seed,
                root.known_names.clone(),
            )?;
        }
        if let Some(future) = opening {
            future.rebind(&mut sampled.state)?;
        }
        let mut viewers = [Default::default(), Default::default()];
        viewers[root.actor.index()] = root.knowledge.clone();
        sampled.state.reveal_knowledge_v4 = Some(viewers);
        if root.rebinds_revealed_discard() {
            // Exact prompt names constrained the sample. Only the prior
            // conservative ledger survives the choice.
            sampled
                .state
                .bind_reveal_names_v4(root.actor, root.actor.opponent());
        }
        sampled.state.reveal_meaning_v3 = Default::default();
        sampled.state.hand_departures_by_name_v1 = false;
        sampled.state.hand_knowledge_by_name_v2 = false;
        sampled.state.resample_future_randomness_for_search_v3(seed);
        if let Some(checkpoint) = &root.courtyard {
            sampled.state = checkpoint.replay(&sampled.state)?;
        }

        if typed_full_pool {
            // Rebind the exact native root without advancing it again. A
            // repeated advance can append genuine enclosing-operation rows.
            let mut current = sampled
                .current
                .take()
                .ok_or("sampled full-pool root absent")?;
            if let Some(revealed_discard) = &root.revealed_discard {
                current.origin_decision = PolicyDecisionV5::Surface(SurfaceDecision::Decision(
                    revealed_discard.rebind(&mut sampled.state)?,
                ));
            }
            kaito_v75::prepare_current(&sampled, &mut current)
                .map_err(|e| format!("sampled full-pool binding: {e:?}"))?;
            sampled.flat_action_cache_spare = None;
            sampled.flat_action_cache_spare_v2 = None;
            sampled.current = Some(current);
        } else {
            sampled.advance_rules_only_v1();
        }
        let rebuilt = sampled
            .current
            .as_mut()
            .ok_or("sampled root menu unavailable")?;
        if rebuilt.actor != live.actor
            || rebuilt.decision_kind != live.decision_kind
            || rebuilt.substep_index != live.substep_index
            || rebuilt.substep_count != live.substep_count
            || rebuilt.candidates.len() != live.candidates.len()
        {
            return Err("sampled root menu differs".into());
        }
        if root.rebinds_revealed_discard() {
            // The sample owns a fresh native menu. Its public name ordinals
            // are compared by the sealed numeric owner after this rebinding.
            return Ok(sampled);
        }
        let mut by_semantic = std::collections::HashMap::with_capacity(rebuilt.candidates.len());
        for candidate in std::mem::take(&mut rebuilt.candidates) {
            if by_semantic
                .insert(candidate.semantic.clone(), candidate)
                .is_some()
            {
                return Err("sampled root action is ambiguous".into());
            }
        }
        for expected in &live.candidates {
            let candidate = by_semantic
                .remove(&expected.semantic)
                .ok_or("sampled root action differs")?;
            if candidate.policy_action != expected.policy_action {
                return Err("sampled root binding differs".into());
            }
            rebuilt.candidates.push(candidate);
        }
        Ok(sampled)
    }

    /// Limited self-play and search rollouts (issue #364): a Prepared V57 step
    /// without the pre-step contract re-check. The advance that built the
    /// current decision already validated this state and menu, and only
    /// `step`/`restore` change them, so the re-check repeats that work. Callers
    /// must not use it on a session whose state was edited after its last
    /// advance (a redeterminized world): those take the full `step`.
    #[cfg(feature = "limited-fdn-fixtures")]
    pub(crate) fn limited_trusted_step_v1(
        &mut self,
        episode_id: u64,
        expected_step: u64,
        selected_index: u32,
    ) -> Result<FastActorResponseV1, RlSessionError> {
        if self.flat_action_contract_mode != FlatActionContractModeV1::PreparedV57 {
            return self.step(episode_id, expected_step, selected_index);
        }
        self.apply_prechecked_step_v1(
            episode_id,
            expected_step,
            selected_index,
            FastActorApplyPathV1::InPlace,
        )
    }

    /// Diagnostic only: a clone whose game state is edited by `edit`. The
    /// current decision's cached candidates are kept, so edits must not
    /// change the legal action set.
    pub(crate) fn census_edited_clone_v1(
        &self,
        edit: impl FnOnce(&mut crate::state::GameState),
    ) -> Self {
        let mut edited = self.clone();
        edit(&mut edited.state);
        edited
    }

    pub fn snapshot_v1(&self) -> FastActorSessionSnapshotV1 {
        FastActorSessionSnapshotV1(self.clone())
    }

    pub fn restore_v1(&mut self, snapshot: &FastActorSessionSnapshotV1) {
        if !matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) && crate::graveyard_return_public_v61::require_call_legacy_visible_v62(
            &snapshot.0.state,
            snapshot.0.current.as_ref().map(|c| c.actor),
        )
        .is_err()
        {
            return;
        }
        if !matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) && crate::graveyard_return_public_v61::require_legacy_visible(
            &snapshot.0.state,
            snapshot.0.current.as_ref().map(|c| c.actor),
        )
        .is_err()
        {
            return;
        }
        if self.flat_action_contract_mode == FlatActionContractModeV1::KaitoV75 {
            let _ = self.kaito_restore_v75(snapshot);
            return;
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::ChandraV74 {
            let _ = self.chandra_restore_v74(snapshot);
            return;
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::LilianaV73 {
            let _ = self.liliana_restore_v73(snapshot);
            return;
        }
        if self.flat_action_contract_mode == FlatActionContractModeV1::TinybonesV72 {
            let _ = self.tinybones_restore_v72(snapshot);
            return;
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::MuldrothaV71 {
            let _ = self.muldrotha_restore_v71(snapshot);
            return;
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::VivienV70 {
            let _ = self.vivien_restore_v70(snapshot);
            return;
        }
        if self.flat_action_contract_mode == FlatActionContractModeV1::GenesisWaveV69 {
            let _ = self.genesis_wave_restore_v69(snapshot);
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::EndTurnV68 {
            let _ = self.end_turn_restore_v68(snapshot);
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::CallV62 {
            let _ = self.call_restore_v62(snapshot);
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::GraveyardReturnV61 {
            let _ = self.graveyard_return_restore_v61(snapshot);
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::NextFiveV59 {
            let _ = self.next_five_restore_v59(snapshot);
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::PreparedV57 {
            let _ = self.prepared_restore_v57(snapshot);
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::ElendaV52 {
            let _ = self.elenda_restore_v52(snapshot);
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::RavenousV51 {
            let _ = self.ravenous_restore_v51(snapshot);
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::FakeV50 {
            // Keep the frozen void signature. Invalid ownership refuses
            // without mutation; typed V50 callers can inspect the error.
            let _ = self.fake_restore_v50(snapshot);
        } else if !matches!(
            snapshot.0.flat_action_contract_mode,
            FlatActionContractModeV1::FakeV50
                | FlatActionContractModeV1::RavenousV51
                | FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            *self = snapshot.0.clone();
        }
    }

    pub fn step(
        &mut self,
        episode_id: u64,
        expected_step: u64,
        selected_index: u32,
    ) -> Result<FastActorResponseV1, RlSessionError> {
        #[cfg(feature = "gameplay-decision-trace-v1")]
        let pending = self
            .trace_pending
            .0
            .lock()
            .ok()
            .and_then(|mut slot| slot.take());
        let result = self.step_with_apply_path(
            episode_id,
            expected_step,
            selected_index,
            FastActorApplyPathV1::InPlace,
        );
        #[cfg(feature = "gameplay-decision-trace-v1")]
        if let Some(pending) = pending {
            self.finish_gameplay_trace_v1(
                pending,
                episode_id,
                expected_step,
                selected_index,
                &result,
            );
        }
        result
    }

    #[cfg(test)]
    fn step_clone_reference(
        &mut self,
        episode_id: u64,
        expected_step: u64,
        selected_index: u32,
    ) -> Result<FastActorResponseV1, RlSessionError> {
        self.step_with_apply_path(
            episode_id,
            expected_step,
            selected_index,
            FastActorApplyPathV1::CloneReference,
        )
    }

    fn step_with_apply_path(
        &mut self,
        episode_id: u64,
        expected_step: u64,
        selected_index: u32,
        apply_path: FastActorApplyPathV1,
    ) -> Result<FastActorResponseV1, RlSessionError> {
        // Rules-only sessions have no consumer contract to re-check.
        if self.flat_action_contract_mode == FlatActionContractModeV1::RulesOnlyV1 {
            return self.apply_prechecked_step_v1(
                episode_id,
                expected_step,
                selected_index,
                apply_path,
            );
        }
        if !matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            crate::graveyard_return_public_v61::require_call_legacy_visible_v62(
                &self.state,
                self.current.as_ref().map(|c| c.actor),
            )
            .map_err(|e| session_error(RlSessionErrorCode::StaleEnvironmentBinding, &e))?;
        }
        if !matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            crate::graveyard_return_public_v61::require_legacy_visible(
                &self.state,
                self.current.as_ref().map(|c| c.actor),
            )
            .map_err(|error| session_error(RlSessionErrorCode::StaleEnvironmentBinding, &error))?;
        }
        if !matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            crate::next_five_public_v59::require_legacy_visible(
                &self.state,
                self.current.as_ref().map(|c| c.actor),
            )
            .map_err(|e| session_error(RlSessionErrorCode::StaleEnvironmentBinding, &e))?;
        }

        if !matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            let actor = self.current.as_ref().map(|current| current.actor);
            crate::elenda_public_v52::require_legacy_visible(&self.state, actor).map_err(
                |error| session_error(RlSessionErrorCode::StaleEnvironmentBinding, &error),
            )?;
        }
        let ravenous_guard = if matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::RavenousV51
                | FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            if self.flat_action_contract_mode == FlatActionContractModeV1::KaitoV75 {
                self.validate_kaito_state_v75()
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::ChandraV74 {
                crate::chandra_observation_v74::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::LilianaV73 {
                crate::liliana_observation_v73::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::TinybonesV72 {
                crate::tinybones_observation_v72::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::MuldrothaV71 {
                crate::muldrotha_observation_v71::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::VivienV70 {
                crate::vivien_observation_v70::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GenesisWaveV69 {
                crate::genesis_wave_observation_v69::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::EndTurnV68 {
                crate::end_turn_observation_v68::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::CallV62 {
                crate::call_observation_v62::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GraveyardReturnV61
            {
                crate::graveyard_return_observation_v61::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::NextFiveV59 {
                crate::next_five_observation_v59::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::PreparedV57 {
                crate::prepared_observation_v57::validate_state(&self.state)
            } else {
                crate::ravenous_observation_v51::validate_state(&self.state)
            }
        } else {
            crate::ravenous_amulet_v1::require_legacy_consumer(
                &self.state,
                Some(
                    self.current
                        .as_ref()
                        .map_or(self.state.priority_player, |current| current.actor),
                ),
            )
        };
        ravenous_guard
            .map_err(|error| session_error(RlSessionErrorCode::StaleEnvironmentBinding, &error))?;
        let fake_guard = if matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::RavenousV51
                | FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            if self.flat_action_contract_mode == FlatActionContractModeV1::KaitoV75 {
                self.validate_kaito_state_v75()
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::ChandraV74 {
                crate::chandra_observation_v74::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::LilianaV73 {
                // The ravenous guard validated this exact immutable state.
                // No session field changed before this second family guard.
                Ok(())
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::TinybonesV72 {
                crate::tinybones_observation_v72::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::MuldrothaV71 {
                crate::muldrotha_observation_v71::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::VivienV70 {
                crate::vivien_observation_v70::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GenesisWaveV69 {
                crate::genesis_wave_observation_v69::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::EndTurnV68 {
                crate::end_turn_observation_v68::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::CallV62 {
                crate::call_observation_v62::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GraveyardReturnV61
            {
                crate::graveyard_return_observation_v61::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::NextFiveV59 {
                crate::next_five_observation_v59::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::PreparedV57 {
                // The first guard already validated this same immutable state;
                // no world, surface, current decision or counter changed.
                Ok(())
            } else {
                crate::ravenous_observation_v51::validate_state(&self.state)
            }
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::FakeV50 {
            crate::fake_observation_v50::validate_state(&self.state)
        } else {
            crate::fake_your_own_death_v50::public_v50::require_legacy_visible(
                &self.state,
                Some(
                    self.current
                        .as_ref()
                        .map_or(self.state.priority_player, |current| current.actor),
                ),
            )
            .map_err(|e| e.0)
        };
        fake_guard
            .map_err(|error| session_error(RlSessionErrorCode::StaleEnvironmentBinding, &error))?;

        if matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::RavenousV51
                | FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            if self.flat_action_contract_mode == FlatActionContractModeV1::KaitoV75 {
                self.validate_kaito_state_v75()
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::ChandraV74 {
                crate::chandra_observation_v74::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::LilianaV73 {
                // Reuse the successful first guard before any mutation.
                Ok(())
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::TinybonesV72 {
                crate::tinybones_observation_v72::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::MuldrothaV71 {
                crate::muldrotha_observation_v71::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::VivienV70 {
                crate::vivien_observation_v70::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GenesisWaveV69 {
                crate::genesis_wave_observation_v69::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::EndTurnV68 {
                crate::end_turn_observation_v68::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::CallV62 {
                crate::call_observation_v62::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GraveyardReturnV61
            {
                crate::graveyard_return_observation_v61::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::NextFiveV59 {
                crate::next_five_observation_v59::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::PreparedV57 {
                // Reuse that successful first guard before any mutation.
                Ok(())
            } else {
                crate::ravenous_observation_v51::validate_state(&self.state)
            }
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::FakeV50 {
            crate::fake_observation_v50::validate_state(&self.state)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::ConquerorV49 {
            crate::conqueror_observation_v49::validate_state(&self.state)
        } else {
            crate::bloodthirsty_conqueror_v49::require_legacy_consumer(&self.state)
        }
        .map_err(|error| session_error(RlSessionErrorCode::StaleEnvironmentBinding, &error))?;

        if !matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::SeasonV48
                | FlatActionContractModeV1::ConquerorV49
                | FlatActionContractModeV1::FakeV50
                | FlatActionContractModeV1::RavenousV51
                | FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            crate::doubling_season_v48::require_legacy_visible(
                &self.state,
                self.current
                    .as_ref()
                    .map_or(self.state.priority_player, |current| current.actor),
            )
            .map_err(|error| session_error(RlSessionErrorCode::StaleEnvironmentBinding, &error))?;
        }

        if !self.is_common_v40()
            && crate::game_outcome_protection_v1::requires_successor(
                &self.state,
                self.current.as_ref().map(|current| current.actor),
            )
        {
            return Err(session_error(
                RlSessionErrorCode::StaleEnvironmentBinding,
                "unrepresented game-outcome protection requires common successor",
            ));
        }
        if self.is_common_v40() {
            let current = self.current.as_ref().ok_or_else(|| {
                session_error(
                    RlSessionErrorCode::StaleEnvironmentBinding,
                    "missing Akroma current decision",
                )
            })?;
            let mut rederived = current.clone();
            if matches!(
                self.flat_action_contract_mode,
                FlatActionContractModeV1::RavenousV51
                    | FlatActionContractModeV1::ElendaV52
                    | FlatActionContractModeV1::PreparedV57
                    | FlatActionContractModeV1::NextFiveV59
                    | FlatActionContractModeV1::GraveyardReturnV61
                    | FlatActionContractModeV1::CallV62
                    | FlatActionContractModeV1::EndTurnV68
                    | FlatActionContractModeV1::GenesisWaveV69
                    | FlatActionContractModeV1::VivienV70
                    | FlatActionContractModeV1::MuldrothaV71
                    | FlatActionContractModeV1::TinybonesV72
                    | FlatActionContractModeV1::LilianaV73
                    | FlatActionContractModeV1::ChandraV74
                    | FlatActionContractModeV1::KaitoV75
            ) {
                ravenous_v51::prepare_current(self, &mut rederived)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::FakeV50 {
                fake_v50::prepare_current(self, &mut rederived)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::ConquerorV49 {
                conqueror_v49::prepare_current(self, &mut rederived)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::SeasonV48 {
                season_v48::prepare_current(self, &mut rederived)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::PandaV47 {
                panda_v47::prepare_current(self, &mut rederived)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::EatenV46 {
                eaten_v46::prepare_current(self, &mut rederived)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::HunterV45 {
                hunter_v45::prepare_current(self, &mut rederived)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::DivineV44 {
                divine_v44::prepare_current(self, &mut rederived)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::FaebloomV43 {
                faebloom_v43::prepare_current(self, &mut rederived)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::AjaniV42 {
                ajani_v42::prepare_current(self, &mut rederived)
            } else {
                akroma_v40::prepare_current(self, &mut rederived)
            }
            .map_err(|_| {
                session_error(
                    RlSessionErrorCode::StaleEnvironmentBinding,
                    "invalid Akroma complete binding",
                )
            })?;
            if rederived.candidates != current.candidates {
                return Err(session_error(
                    RlSessionErrorCode::StaleEnvironmentBinding,
                    "changed Akroma complete menu",
                ));
            }
        }
        if self.state.extra_turn_v1.is_some()
            && self.flat_action_contract_mode != FlatActionContractModeV1::ExtraTurnV23
            && !self.is_common_v40()
        {
            return Err(session_error(
                RlSessionErrorCode::StaleEnvironmentBinding,
                "extra turns require V23 owning transport",
            ));
        }
        self.apply_prechecked_step_v1(episode_id, expected_step, selected_index, apply_path)
    }

    /// The binding checks, apply and advance of a step whose contract checks
    /// above already passed (or, for the trusted Limited step, whose state is
    /// unchanged since the advance that validated it).
    fn apply_prechecked_step_v1(
        &mut self,
        episode_id: u64,
        expected_step: u64,
        selected_index: u32,
        apply_path: FastActorApplyPathV1,
    ) -> Result<FastActorResponseV1, RlSessionError> {
        if episode_id != self.episode_id {
            return Err(session_error(
                RlSessionErrorCode::EpisodeIdMismatch,
                "step request episode_id does not match the active episode",
            ));
        }
        if expected_step != self.policy_step_count {
            return Err(session_error(
                RlSessionErrorCode::ExpectedStepMismatch,
                "step request expected_step does not match the active decision step",
            ));
        }
        if self.terminal.is_some() {
            return Err(session_error(
                RlSessionErrorCode::EpisodeAlreadyTerminal,
                "episode is already terminal; reset before stepping again",
            ));
        }

        let current = self
            .current
            .as_ref()
            .expect("nonterminal session has current decision");
        if current.environment_revision != self.environment_revision
            || current.bound_policy_step_count != self.policy_step_count
            || current.bound_physical_decision_count != self.physical_decision_count
        {
            return Err(session_error(
                RlSessionErrorCode::StaleEnvironmentBinding,
                "active decision no longer matches its owned environment binding",
            ));
        }
        let next_environment_revision =
            self.environment_revision.checked_add(1).ok_or_else(|| {
                session_error(
                    RlSessionErrorCode::StaleEnvironmentBinding,
                    "owned environment revision exhausted",
                )
            })?;
        let next_policy_step_count = self.policy_step_count.checked_add(1).ok_or_else(|| {
            session_error(
                RlSessionErrorCode::StaleEnvironmentBinding,
                "owned policy step counter exhausted",
            )
        })?;
        let completes_physical =
            current.substep_index.checked_add(1) == Some(current.substep_count);
        let next_physical_decision_count = if completes_physical {
            self.physical_decision_count.checked_add(1).ok_or_else(|| {
                session_error(
                    RlSessionErrorCode::StaleEnvironmentBinding,
                    "owned physical decision counter exhausted",
                )
            })?
        } else {
            self.physical_decision_count
        };
        let selected_index = selected_index as usize;
        if current.candidates.get(selected_index).is_none() {
            return Err(session_error(
                RlSessionErrorCode::SelectedIndexOutOfRange,
                "selected_index is outside the current legal action list",
            ));
        }

        let apply_result = match apply_path {
            FastActorApplyPathV1::InPlace => {
                let proof = FastActorCurrentCandidateProofV1::from_current(
                    &self.surface,
                    current,
                    selected_index,
                    next_environment_revision,
                )
                .expect("selected candidate was checked above");
                {
                    #[cfg(test)]
                    let _timing = test_timing_v1::span(test_timing_v1::Phase::NativeSurfaceApply);
                    self.surface
                        .apply_fast_actor_current_candidate_in_place(&mut self.state, proof)
                }
            }
            #[cfg(test)]
            FastActorApplyPathV1::CloneReference => self
                .surface
                .apply_owned(
                    &mut self.state,
                    current.candidates[selected_index].policy_action.clone(),
                    self.environment_revision,
                    next_environment_revision,
                )
                .map_err(|_| FastActorInPlaceApplyErrorV1::RejectedBeforeMutation),
        };
        if let Err(error) = apply_result {
            if error == FastActorInPlaceApplyErrorV1::InternalApplyFailure
                && apply_path == FastActorApplyPathV1::InPlace
            {
                // A bound action can fail here only if an internal invariant
                // changed after prevalidation. Do not expose a retryable
                // decision from a potentially partially mutated environment.
                self.current = None;
                self.terminal = Some(halted_terminal(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    "fail_closed:fast_actor_in_place_apply".to_string(),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return Err(session_error(
                    RlSessionErrorCode::StaleEnvironmentBinding,
                    "prevalidated fast actor action failed internally; episode halted",
                ));
            }
            return Err(session_error(
                RlSessionErrorCode::StaleEnvironmentBinding,
                "selected action no longer matches the active policy environment",
            ));
        }
        let mut completed = self
            .current
            .take()
            .expect("successful fast actor apply retains the consumed decision");
        self.flat_action_cache_spare = completed.flat_action_cache.take();
        self.flat_action_cache_spare_v2 = completed.flat_action_cache_v2.take();
        self.environment_revision = next_environment_revision;
        self.policy_step_count = next_policy_step_count;
        self.physical_decision_count = next_physical_decision_count;
        self.advance_to_decision_or_terminal();
        Ok(self.current_response())
    }

    fn advance_to_decision_or_terminal(&mut self) {
        #[cfg(feature = "limited-fdn-fixtures")]
        if self.flat_action_contract_mode == FlatActionContractModeV1::RulesOnlyV1 {
            return self.advance_rules_only_v1();
        }
        // The session-owned London boundary (`pauper_london_v1`), before any
        // engine advance. Absent for every other session.
        if self.pauper_london_v1.is_some() {
            if let Err(error) = self.drive_pauper_london_v1() {
                self.current = None;
                self.terminal = Some(halted_terminal(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    format!("fail_closed:pauper_london_v1:{error}"),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return;
            }
        }
        if !matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            if let Err(error) = crate::graveyard_return_public_v61::require_call_legacy_visible_v62(
                &self.state,
                None,
            ) {
                self.current = None;
                self.terminal = Some(halted_terminal(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    format!("fail_closed:call_v62:{error}"),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return;
            }
        }
        if !matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            if let Err(error) =
                crate::graveyard_return_public_v61::require_legacy_visible(&self.state, None)
            {
                self.current = None;
                self.terminal = Some(halted_terminal(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    format!("fail_closed:graveyard_return_v61:{error}"),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return;
            }
        }
        if !matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            if let Err(error) =
                crate::next_five_public_v59::require_legacy_visible(&self.state, None)
            {
                self.current = None;
                self.terminal = Some(halted_terminal(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    format!("fail_closed:next_five_v59:{error}"),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return;
            }
        }

        if !matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            // Before advancement the priority player need not be the actual
            // chooser (for example a foreign-owned Aura's host choice). Only
            // public board identities may select this prework refusal. The
            // actor-aware knowledge check runs below after actual publication.
            if let Err(error) = crate::elenda_public_v52::require_legacy_visible(&self.state, None)
            {
                self.current = None;
                self.terminal = Some(halted_terminal(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    format!("fail_closed:elenda_v52_required:{error}"),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return;
            }
        }
        let ravenous_guard = if matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::RavenousV51
                | FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            if self.flat_action_contract_mode == FlatActionContractModeV1::KaitoV75 {
                self.validate_kaito_state_v75()
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::ChandraV74 {
                crate::chandra_observation_v74::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::LilianaV73 {
                crate::liliana_observation_v73::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::TinybonesV72 {
                crate::tinybones_observation_v72::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::MuldrothaV71 {
                crate::muldrotha_observation_v71::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::VivienV70 {
                crate::vivien_observation_v70::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GenesisWaveV69 {
                crate::genesis_wave_observation_v69::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::EndTurnV68 {
                crate::end_turn_observation_v68::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::CallV62 {
                crate::call_observation_v62::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GraveyardReturnV61
            {
                crate::graveyard_return_observation_v61::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::NextFiveV59 {
                crate::next_five_observation_v59::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::PreparedV57 {
                crate::prepared_observation_v57::validate_state(&self.state)
            } else {
                crate::ravenous_observation_v51::validate_state(&self.state)
            }
        } else {
            crate::ravenous_amulet_v1::require_legacy_consumer(
                &self.state,
                Some(
                    self.current
                        .as_ref()
                        .map_or(self.state.priority_player, |current| current.actor),
                ),
            )
        };
        if let Err(error) = ravenous_guard {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                format!("fail_closed:ravenous_v51_required:{error}"),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        let fake_guard = if matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::RavenousV51
                | FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            if self.flat_action_contract_mode == FlatActionContractModeV1::KaitoV75 {
                self.validate_kaito_state_v75()
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::ChandraV74 {
                crate::chandra_observation_v74::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::LilianaV73 {
                crate::liliana_observation_v73::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::TinybonesV72 {
                crate::tinybones_observation_v72::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::MuldrothaV71 {
                crate::muldrotha_observation_v71::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::VivienV70 {
                crate::vivien_observation_v70::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GenesisWaveV69 {
                crate::genesis_wave_observation_v69::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::EndTurnV68 {
                crate::end_turn_observation_v68::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::CallV62 {
                crate::call_observation_v62::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GraveyardReturnV61
            {
                crate::graveyard_return_observation_v61::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::NextFiveV59 {
                crate::next_five_observation_v59::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::PreparedV57 {
                crate::prepared_observation_v57::validate_state(&self.state)
            } else {
                crate::ravenous_observation_v51::validate_state(&self.state)
            }
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::FakeV50 {
            crate::fake_observation_v50::validate_state(&self.state)
        } else {
            crate::fake_your_own_death_v50::public_v50::require_legacy_visible(
                &self.state,
                Some(
                    self.current
                        .as_ref()
                        .map_or(self.state.priority_player, |current| current.actor),
                ),
            )
            .map_err(|e| e.0)
        };
        if let Err(error) = fake_guard {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                format!("fail_closed:fake_v50_required:{error}"),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }

        if (if matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::RavenousV51
                | FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            if self.flat_action_contract_mode == FlatActionContractModeV1::KaitoV75 {
                self.validate_kaito_state_v75()
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::ChandraV74 {
                crate::chandra_observation_v74::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::LilianaV73 {
                crate::liliana_observation_v73::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::TinybonesV72 {
                crate::tinybones_observation_v72::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::MuldrothaV71 {
                crate::muldrotha_observation_v71::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::VivienV70 {
                crate::vivien_observation_v70::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GenesisWaveV69 {
                crate::genesis_wave_observation_v69::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::EndTurnV68 {
                crate::end_turn_observation_v68::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::CallV62 {
                crate::call_observation_v62::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GraveyardReturnV61
            {
                crate::graveyard_return_observation_v61::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::NextFiveV59 {
                crate::next_five_observation_v59::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::PreparedV57 {
                crate::prepared_observation_v57::validate_state(&self.state)
            } else {
                crate::ravenous_observation_v51::validate_state(&self.state)
            }
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::FakeV50 {
            crate::fake_observation_v50::validate_state(&self.state)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::ConquerorV49 {
            crate::conqueror_observation_v49::validate_state(&self.state)
        } else {
            crate::bloodthirsty_conqueror_v49::require_legacy_consumer(&self.state)
        })
        .is_err()
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:conqueror_v49_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }

        if !matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::SeasonV48
                | FlatActionContractModeV1::ConquerorV49
                | FlatActionContractModeV1::FakeV50
                | FlatActionContractModeV1::RavenousV51
                | FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) && crate::doubling_season_v48::require_legacy_visible(
            &self.state,
            self.state.priority_player,
        )
        .is_err()
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:doubling_season_v48_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if (if matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::RavenousV51
                | FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            if self.flat_action_contract_mode == FlatActionContractModeV1::KaitoV75 {
                self.validate_kaito_state_v75()
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::ChandraV74 {
                crate::chandra_observation_v74::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::LilianaV73 {
                crate::liliana_observation_v73::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::TinybonesV72 {
                crate::tinybones_observation_v72::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::MuldrothaV71 {
                crate::muldrotha_observation_v71::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::VivienV70 {
                crate::vivien_observation_v70::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GenesisWaveV69 {
                crate::genesis_wave_observation_v69::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::EndTurnV68 {
                crate::end_turn_observation_v68::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::CallV62 {
                crate::call_observation_v62::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GraveyardReturnV61
            {
                crate::graveyard_return_observation_v61::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::NextFiveV59 {
                crate::next_five_observation_v59::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::PreparedV57 {
                crate::prepared_observation_v57::validate_state(&self.state)
            } else {
                crate::ravenous_observation_v51::validate_state(&self.state)
            }
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::FakeV50 {
            crate::fake_observation_v50::validate_state(&self.state)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::ConquerorV49 {
            crate::conqueror_observation_v49::validate_state(&self.state)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::SeasonV48 {
            crate::season_observation_v48::validate_state(&self.state)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::PandaV47 {
            crate::panda_observation_v47::validate_state(&self.state)
        } else {
            crate::fiendish_panda_v1::require_legacy_supported(
                &self.state,
                Some(self.state.priority_player),
            )
        })
        .is_err()
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:fiendish_panda_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if (if matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::RavenousV51
                | FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            if self.flat_action_contract_mode == FlatActionContractModeV1::KaitoV75 {
                self.validate_kaito_state_v75()
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::ChandraV74 {
                crate::chandra_observation_v74::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::LilianaV73 {
                crate::liliana_observation_v73::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::TinybonesV72 {
                crate::tinybones_observation_v72::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::MuldrothaV71 {
                crate::muldrotha_observation_v71::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::VivienV70 {
                crate::vivien_observation_v70::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GenesisWaveV69 {
                crate::genesis_wave_observation_v69::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::EndTurnV68 {
                crate::end_turn_observation_v68::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::CallV62 {
                crate::call_observation_v62::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GraveyardReturnV61
            {
                crate::graveyard_return_observation_v61::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::NextFiveV59 {
                crate::next_five_observation_v59::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::PreparedV57 {
                crate::prepared_observation_v57::validate_state(&self.state)
            } else {
                crate::ravenous_observation_v51::validate_state(&self.state)
            }
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::FakeV50 {
            crate::fake_observation_v50::validate_state(&self.state)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::ConquerorV49 {
            crate::conqueror_observation_v49::validate_state(&self.state)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::SeasonV48 {
            crate::season_observation_v48::validate_state(&self.state)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::PandaV47 {
            crate::panda_observation_v47::validate_state(&self.state)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::EatenV46 {
            crate::eaten_observation_v46::validate_state(&self.state)
        } else {
            crate::engine::mandatory_cast_cost_v1::require_legacy_supported(
                &self.state,
                Some(self.state.priority_player),
            )
        })
        .is_err()
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:mandatory_additional_cost_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }

        if crate::text_color_change_v1::requires_successor(&self.state) {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:text_color_change_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if (crate::faebloom_trick_v43::requires_successor(&self.state, None)
            && !matches!(
                self.flat_action_contract_mode,
                FlatActionContractModeV1::FaebloomV43
                    | FlatActionContractModeV1::DivineV44
                    | FlatActionContractModeV1::HunterV45
                    | FlatActionContractModeV1::EatenV46
                    | FlatActionContractModeV1::PandaV47
                    | FlatActionContractModeV1::SeasonV48
                    | FlatActionContractModeV1::ConquerorV49
                    | FlatActionContractModeV1::FakeV50
                    | FlatActionContractModeV1::RavenousV51
                    | FlatActionContractModeV1::ElendaV52
                    | FlatActionContractModeV1::PreparedV57
                    | FlatActionContractModeV1::NextFiveV59
                    | FlatActionContractModeV1::GraveyardReturnV61
                    | FlatActionContractModeV1::CallV62
                    | FlatActionContractModeV1::EndTurnV68
                    | FlatActionContractModeV1::GenesisWaveV69
                    | FlatActionContractModeV1::VivienV70
                    | FlatActionContractModeV1::MuldrothaV71
                    | FlatActionContractModeV1::TinybonesV72
                    | FlatActionContractModeV1::LilianaV73
                    | FlatActionContractModeV1::ChandraV74
                    | FlatActionContractModeV1::KaitoV75
            ))
            || (self.flat_action_contract_mode == FlatActionContractModeV1::FaebloomV43
                && crate::faebloom_observation_v43::validate_state(&self.state).is_err())
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:faebloom_v43_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if (crate::ajani_full_v42::lifecycle::requires_successor(&self.state)
            && !matches!(
                self.flat_action_contract_mode,
                FlatActionContractModeV1::AjaniV42
                    | FlatActionContractModeV1::FaebloomV43
                    | FlatActionContractModeV1::DivineV44
                    | FlatActionContractModeV1::HunterV45
                    | FlatActionContractModeV1::EatenV46
                    | FlatActionContractModeV1::PandaV47
                    | FlatActionContractModeV1::SeasonV48
                    | FlatActionContractModeV1::ConquerorV49
                    | FlatActionContractModeV1::FakeV50
                    | FlatActionContractModeV1::RavenousV51
                    | FlatActionContractModeV1::ElendaV52
                    | FlatActionContractModeV1::PreparedV57
                    | FlatActionContractModeV1::NextFiveV59
                    | FlatActionContractModeV1::GraveyardReturnV61
                    | FlatActionContractModeV1::CallV62
                    | FlatActionContractModeV1::EndTurnV68
                    | FlatActionContractModeV1::GenesisWaveV69
                    | FlatActionContractModeV1::VivienV70
                    | FlatActionContractModeV1::MuldrothaV71
                    | FlatActionContractModeV1::TinybonesV72
                    | FlatActionContractModeV1::LilianaV73
                    | FlatActionContractModeV1::ChandraV74
                    | FlatActionContractModeV1::KaitoV75
            ))
            || (self.flat_action_contract_mode == FlatActionContractModeV1::AjaniV42
                && crate::ajani_observation_v42::validate_state(&self.state).is_err())
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:ajani_v42_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if (crate::twinflame_tyrant_v1::requires_successor(&self.state)
            && !matches!(
                self.flat_action_contract_mode,
                FlatActionContractModeV1::TwinflameV38
                    | FlatActionContractModeV1::AkromaV40
                    | FlatActionContractModeV1::LimitedCommonV1
                    | FlatActionContractModeV1::AjaniV42
                    | FlatActionContractModeV1::FaebloomV43
                    | FlatActionContractModeV1::DivineV44
                    | FlatActionContractModeV1::HunterV45
                    | FlatActionContractModeV1::EatenV46
                    | FlatActionContractModeV1::PandaV47
                    | FlatActionContractModeV1::SeasonV48
                    | FlatActionContractModeV1::ConquerorV49
                    | FlatActionContractModeV1::FakeV50
                    | FlatActionContractModeV1::RavenousV51
                    | FlatActionContractModeV1::ElendaV52
                    | FlatActionContractModeV1::PreparedV57
                    | FlatActionContractModeV1::NextFiveV59
                    | FlatActionContractModeV1::GraveyardReturnV61
                    | FlatActionContractModeV1::CallV62
                    | FlatActionContractModeV1::EndTurnV68
                    | FlatActionContractModeV1::GenesisWaveV69
                    | FlatActionContractModeV1::VivienV70
                    | FlatActionContractModeV1::MuldrothaV71
                    | FlatActionContractModeV1::TinybonesV72
                    | FlatActionContractModeV1::LilianaV73
                    | FlatActionContractModeV1::ChandraV74
                    | FlatActionContractModeV1::KaitoV75
            ))
            || (self.flat_action_contract_mode == FlatActionContractModeV1::TwinflameV38
                && crate::twinflame_observation_v1::validate_projection_authority(&self.state)
                    .is_err())
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:twinflame_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if !self.is_common_v40()
            && crate::game_outcome_protection_v1::requires_successor(&self.state, None)
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:game_outcome_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if (if self.is_common_v40() {
            if matches!(
                self.flat_action_contract_mode,
                FlatActionContractModeV1::RavenousV51
                    | FlatActionContractModeV1::ElendaV52
                    | FlatActionContractModeV1::PreparedV57
                    | FlatActionContractModeV1::NextFiveV59
                    | FlatActionContractModeV1::GraveyardReturnV61
                    | FlatActionContractModeV1::CallV62
                    | FlatActionContractModeV1::EndTurnV68
                    | FlatActionContractModeV1::GenesisWaveV69
                    | FlatActionContractModeV1::VivienV70
                    | FlatActionContractModeV1::MuldrothaV71
                    | FlatActionContractModeV1::TinybonesV72
                    | FlatActionContractModeV1::LilianaV73
                    | FlatActionContractModeV1::ChandraV74
                    | FlatActionContractModeV1::KaitoV75
            ) {
                if self.flat_action_contract_mode == FlatActionContractModeV1::KaitoV75 {
                    self.validate_kaito_state_v75()
                } else if self.flat_action_contract_mode == FlatActionContractModeV1::ChandraV74 {
                    crate::chandra_observation_v74::validate_state(&self.state)
                } else if self.flat_action_contract_mode == FlatActionContractModeV1::LilianaV73 {
                    crate::liliana_observation_v73::validate_state(&self.state)
                } else if self.flat_action_contract_mode == FlatActionContractModeV1::TinybonesV72 {
                    crate::tinybones_observation_v72::validate_state(&self.state)
                } else if self.flat_action_contract_mode == FlatActionContractModeV1::MuldrothaV71 {
                    crate::muldrotha_observation_v71::validate_state(&self.state)
                } else if self.flat_action_contract_mode == FlatActionContractModeV1::VivienV70 {
                    crate::vivien_observation_v70::validate_state(&self.state)
                } else if self.flat_action_contract_mode == FlatActionContractModeV1::GenesisWaveV69
                {
                    crate::genesis_wave_observation_v69::validate_state(&self.state)
                } else if self.flat_action_contract_mode == FlatActionContractModeV1::EndTurnV68 {
                    crate::end_turn_observation_v68::validate_state(&self.state)
                } else if self.flat_action_contract_mode == FlatActionContractModeV1::CallV62 {
                    crate::call_observation_v62::validate_state(&self.state)
                } else if self.flat_action_contract_mode
                    == FlatActionContractModeV1::GraveyardReturnV61
                {
                    crate::graveyard_return_observation_v61::validate_state(&self.state)
                } else if self.flat_action_contract_mode == FlatActionContractModeV1::NextFiveV59 {
                    crate::next_five_observation_v59::validate_state(&self.state)
                } else if self.flat_action_contract_mode == FlatActionContractModeV1::PreparedV57 {
                    crate::prepared_observation_v57::validate_state(&self.state)
                } else {
                    crate::ravenous_observation_v51::validate_state(&self.state)
                }
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::FakeV50 {
                crate::fake_observation_v50::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::ConquerorV49 {
                crate::conqueror_observation_v49::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::SeasonV48 {
                crate::season_observation_v48::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::PandaV47 {
                crate::panda_observation_v47::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::EatenV46 {
                crate::eaten_observation_v46::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::HunterV45 {
                crate::hunter_observation_v45::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::DivineV44 {
                crate::divine_observation_v44::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::FaebloomV43 {
                crate::faebloom_observation_v43::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::AjaniV42 {
                crate::ajani_observation_v42::validate_state(&self.state)
            } else {
                crate::akroma_public_v1::validate_state(&self.state)
            }
        } else {
            crate::controlled_creature_grants_v1::require_legacy_consumer_supported(&self.state)
        })
        .is_err()
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:controlled_creature_grant_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if (crate::fishing_pole_v39::lifecycle::requires_successor(&self.state)
            && self.flat_action_contract_mode != FlatActionContractModeV1::FishingPoleV39
            && !self.is_common_v40())
            || (self.flat_action_contract_mode == FlatActionContractModeV1::FishingPoleV39
                && crate::fishing_pole_observation_v39::validate_projection_authority(&self.state)
                    .is_err())
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:fishing_pole_v39_authority_or_transport".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if (crate::inspiration_observation_v1::requires_successor(&self.state)
            && self.flat_action_contract_mode != FlatActionContractModeV1::InspirationV37
            && !self.is_common_v40())
            || (self.flat_action_contract_mode == FlatActionContractModeV1::InspirationV37
                && crate::inspiration_observation_v1::validate_projection_authority(&self.state)
                    .is_err())
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:inspiration_v37_authority_or_transport".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }

        if crate::heraldic_banner_v1::validate_state(&self.state).is_err()
            || (self.flat_action_contract_mode == FlatActionContractModeV1::BannerV36
                && crate::banner_observation_v1::validate_projection_authority(&self.state)
                    .is_err())
            || (crate::heraldic_banner_v1::requires_successor(&self.state)
                && self.flat_action_contract_mode != FlatActionContractModeV1::BannerV36
                && !self.is_common_v40())
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:banner_v36_authority_or_transport".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }

        if crate::krenko_v1::requires_successor(&self.state)
            && self.flat_action_contract_mode != FlatActionContractModeV1::KrenkoV34
            && !self.is_common_v40()
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:krenko_v34_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if crate::arahbo_v1::requires_successor(&self.state)
            && self.flat_action_contract_mode != FlatActionContractModeV1::ArahboV31
            && !self.is_common_v40()
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:arahbo_v31_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if crate::garruks_uprising_v1::requires_successor(&self.state)
            && !matches!(
                self.flat_action_contract_mode,
                FlatActionContractModeV1::GarrukV30
                    | FlatActionContractModeV1::ArahboV31
                    | FlatActionContractModeV1::AkromaV40
                    | FlatActionContractModeV1::LimitedCommonV1
                    | FlatActionContractModeV1::AjaniV42
                    | FlatActionContractModeV1::FaebloomV43
                    | FlatActionContractModeV1::DivineV44
                    | FlatActionContractModeV1::HunterV45
                    | FlatActionContractModeV1::EatenV46
                    | FlatActionContractModeV1::PandaV47
                    | FlatActionContractModeV1::SeasonV48
                    | FlatActionContractModeV1::ConquerorV49
                    | FlatActionContractModeV1::FakeV50
                    | FlatActionContractModeV1::RavenousV51
                    | FlatActionContractModeV1::ElendaV52
                    | FlatActionContractModeV1::PreparedV57
                    | FlatActionContractModeV1::NextFiveV59
                    | FlatActionContractModeV1::GraveyardReturnV61
                    | FlatActionContractModeV1::CallV62
                    | FlatActionContractModeV1::EndTurnV68
                    | FlatActionContractModeV1::GenesisWaveV69
                    | FlatActionContractModeV1::VivienV70
                    | FlatActionContractModeV1::MuldrothaV71
                    | FlatActionContractModeV1::TinybonesV72
                    | FlatActionContractModeV1::LilianaV73
                    | FlatActionContractModeV1::ChandraV74
                    | FlatActionContractModeV1::KaitoV75
            )
        {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:garruk_v30_successor_required".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        self.current = None;
        if self.state.extra_turn_v1.is_some()
            && self.flat_action_contract_mode != FlatActionContractModeV1::ExtraTurnV23
            && !self.is_common_v40()
        {
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:extra turns require V23 owning transport".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        let surface_result = {
            #[cfg(test)]
            let _timing = test_timing_v1::span(test_timing_v1::Phase::NativeSurfaceAdvance);
            self.surface.next_decision_owned_with_stack_cap(
                &mut self.state,
                self.environment_revision,
                self.max_stack_objects,
            )
        };
        let surfaced = match surface_result {
            Ok(decision) => decision,
            Err(_) => {
                self.terminal = Some(halted_terminal(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    "fail_closed:policy_surface_environment".to_string(),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return;
            }
        };
        if crate::banishing_light_v1::requires_successor(&self.state)
            && !matches!(
                self.flat_action_contract_mode,
                FlatActionContractModeV1::BanishingV26
                    | FlatActionContractModeV1::GarrukV30
                    | FlatActionContractModeV1::ArahboV31
                    | FlatActionContractModeV1::AkromaV40
                    | FlatActionContractModeV1::LimitedCommonV1
                    | FlatActionContractModeV1::AjaniV42
                    | FlatActionContractModeV1::FaebloomV43
                    | FlatActionContractModeV1::DivineV44
                    | FlatActionContractModeV1::HunterV45
                    | FlatActionContractModeV1::EatenV46
                    | FlatActionContractModeV1::PandaV47
                    | FlatActionContractModeV1::SeasonV48
                    | FlatActionContractModeV1::ConquerorV49
                    | FlatActionContractModeV1::FakeV50
                    | FlatActionContractModeV1::RavenousV51
                    | FlatActionContractModeV1::ElendaV52
                    | FlatActionContractModeV1::PreparedV57
                    | FlatActionContractModeV1::NextFiveV59
                    | FlatActionContractModeV1::GraveyardReturnV61
                    | FlatActionContractModeV1::CallV62
                    | FlatActionContractModeV1::EndTurnV68
                    | FlatActionContractModeV1::GenesisWaveV69
                    | FlatActionContractModeV1::VivienV70
                    | FlatActionContractModeV1::MuldrothaV71
                    | FlatActionContractModeV1::TinybonesV72
                    | FlatActionContractModeV1::LilianaV73
                    | FlatActionContractModeV1::ChandraV74
                    | FlatActionContractModeV1::KaitoV75
            )
        {
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:banishing_requires_v26".into(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        match &surfaced {
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::GameOver { winner })) => {
                self.terminal = Some(terminal_from_winner(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    *winner,
                    "game_over".to_string(),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return;
            }
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::Halted {
                mechanic,
                source,
            })) => {
                self.terminal = Some(halted_terminal(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    format!("engine_halted:{mechanic:?}:source:{}", source.0),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return;
            }
            _ => {}
        }
        let (substep_index, substep_count) =
            match self.surface.hunter_order_substeps_v45(&self.state) {
                Ok(Some(substeps))
                    if matches!(
                        self.flat_action_contract_mode,
                        FlatActionContractModeV1::HunterV45
                            | FlatActionContractModeV1::EatenV46
                            | FlatActionContractModeV1::PandaV47
                            | FlatActionContractModeV1::SeasonV48
                            | FlatActionContractModeV1::ConquerorV49
                            | FlatActionContractModeV1::FakeV50
                            | FlatActionContractModeV1::RavenousV51
                            | FlatActionContractModeV1::ElendaV52
                            | FlatActionContractModeV1::PreparedV57
                            | FlatActionContractModeV1::NextFiveV59
                            | FlatActionContractModeV1::GraveyardReturnV61
                            | FlatActionContractModeV1::CallV62
                            | FlatActionContractModeV1::EndTurnV68
                            | FlatActionContractModeV1::GenesisWaveV69
                            | FlatActionContractModeV1::VivienV70
                            | FlatActionContractModeV1::MuldrothaV71
                            | FlatActionContractModeV1::TinybonesV72
                            | FlatActionContractModeV1::LilianaV73
                            | FlatActionContractModeV1::ChandraV74
                            | FlatActionContractModeV1::KaitoV75
                    ) =>
                {
                    substeps
                }
                Ok(None) => surfaced.substep(),
                _ => {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        "fail_closed:Hunter trigger ordering".into(),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            };
        if substep_index == 0 && self.physical_decision_count >= self.max_physical_decisions {
            let _ = self.surface.discard_unanswered_scan();
            self.terminal = Some(truncated_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                format!(
                    "physical_decision_cap_reached:{}",
                    self.max_physical_decisions
                ),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        let remaining_group_steps = u64::from(substep_count - substep_index);
        if self.policy_step_count.saturating_add(remaining_group_steps) > self.max_policy_steps {
            if substep_index == 0 {
                let _ = self.surface.discard_unanswered_scan();
            }
            self.terminal = Some(truncated_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                format!("policy_step_cap_reached:{}", self.max_policy_steps),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        let Some(actor) = surfaced.actor(&self.state) else {
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:nonterminal decision without acting player".to_string(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        };
        // Advancement can draw a formerly hidden printing or change the actor.
        // Check the actual publication view as well as the pre-advance state.
        if !matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            if let Err(error) =
                crate::elenda_public_v52::require_legacy_visible(&self.state, Some(actor))
            {
                self.current = None;
                self.terminal = Some(halted_terminal(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    format!("fail_closed:elenda_v52_required:{error}"),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return;
            }
        }
        let ravenous_publication = if matches!(
            self.flat_action_contract_mode,
            FlatActionContractModeV1::RavenousV51
                | FlatActionContractModeV1::ElendaV52
                | FlatActionContractModeV1::PreparedV57
                | FlatActionContractModeV1::NextFiveV59
                | FlatActionContractModeV1::GraveyardReturnV61
                | FlatActionContractModeV1::CallV62
                | FlatActionContractModeV1::EndTurnV68
                | FlatActionContractModeV1::GenesisWaveV69
                | FlatActionContractModeV1::VivienV70
                | FlatActionContractModeV1::MuldrothaV71
                | FlatActionContractModeV1::TinybonesV72
                | FlatActionContractModeV1::LilianaV73
                | FlatActionContractModeV1::ChandraV74
                | FlatActionContractModeV1::KaitoV75
        ) {
            if self.flat_action_contract_mode == FlatActionContractModeV1::KaitoV75 {
                self.validate_kaito_state_v75()
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::ChandraV74 {
                crate::chandra_observation_v74::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::LilianaV73 {
                crate::liliana_observation_v73::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::TinybonesV72 {
                crate::tinybones_observation_v72::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::MuldrothaV71 {
                crate::muldrotha_observation_v71::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::VivienV70 {
                crate::vivien_observation_v70::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GenesisWaveV69 {
                crate::genesis_wave_observation_v69::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::EndTurnV68 {
                crate::end_turn_observation_v68::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::CallV62 {
                crate::call_observation_v62::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::GraveyardReturnV61
            {
                crate::graveyard_return_observation_v61::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::NextFiveV59 {
                crate::next_five_observation_v59::validate_state(&self.state)
            } else if self.flat_action_contract_mode == FlatActionContractModeV1::PreparedV57 {
                crate::prepared_observation_v57::validate_state(&self.state)
            } else {
                crate::ravenous_observation_v51::validate_state(&self.state)
            }
        } else {
            crate::ravenous_amulet_v1::require_legacy_consumer(&self.state, Some(actor))
        };
        if let Err(error) = ravenous_publication {
            self.current = None;
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                format!("fail_closed:ravenous_v51_required:{error}"),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        let raw = if self.flat_action_contract_mode == FlatActionContractModeV1::KaitoV75 {
            kaito_candidates_v75(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::ChandraV74 {
            chandra_candidates_v74(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::LilianaV73 {
            liliana_candidates_v73(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::TinybonesV72 {
            tinybones_candidates_v72(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::MuldrothaV71 {
            muldrotha_candidates_v71(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::VivienV70 {
            vivien_candidates_v70(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::GenesisWaveV69 {
            genesis_wave_candidates_v69(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::EndTurnV68 {
            end_turn_candidates_v68(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::CallV62 {
            call_candidates_v62(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::GraveyardReturnV61 {
            graveyard_return_candidates_v61(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::NextFiveV59 {
            next_five_v59::actual_candidates(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::PreparedV57 {
            prepared_v57::actual_candidates(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::ElendaV52 {
            elenda_v52::actual_candidates(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::RavenousV51 {
            ravenous_v51::actual_candidates(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::FakeV50 {
            fake_v50::actual_candidates(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::ConquerorV49 {
            conqueror_v49::actual_candidates(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::SeasonV48 {
            season_v48::actual_candidates(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::PandaV47 {
            panda_v47::actual_candidates(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::EatenV46 {
            eaten_v46::actual_candidates(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::HunterV45 {
            hunter_v45::actual_candidates(&surfaced, &self.state, &self.surface)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::DivineV44 {
            divine_v44::actual_candidates(&surfaced, &self.state, &self.surface)
        } else if self.is_common_v40() {
            akroma_v40::actual_candidates(&surfaced, &self.state)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::InspirationV37 {
            inspiration_v37::actual_candidates(&surfaced, &self.state)
        } else if self.flat_action_contract_mode == FlatActionContractModeV1::BannerV36 {
            banner_v36::actual_candidates(&surfaced, &self.state)
        } else {
            core_policy_action_candidates_v5(&surfaced, &self.state)
        };
        let candidates = raw.and_then(|raw| {
            if self.flat_action_contract_mode == FlatActionContractModeV1::V2 {
                flat_scan_menu_v2(&self.surface, &self.state, &surfaced, raw)
                    .map_err(RlContractError)
            } else {
                Ok(raw)
            }
        });
        let candidates = match candidates {
            Ok(candidates) => candidates,
            Err(err) => {
                self.terminal = Some(halted_terminal(
                    &self.deck_ids,
                    self.deck_hashes,
                    self.episode_id,
                    format!("fail_closed:{err}"),
                    self.policy_step_count,
                    self.physical_decision_count,
                ));
                return;
            }
        };
        if candidates.is_empty() {
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:nonterminal decision produced zero legal actions".to_string(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        if u32::try_from(candidates.len()).is_err() {
            self.terminal = Some(halted_terminal(
                &self.deck_ids,
                self.deck_hashes,
                self.episode_id,
                "fail_closed:policy action index exceeds u32".to_string(),
                self.policy_step_count,
                self.physical_decision_count,
            ));
            return;
        }
        let decision_kind = match &surfaced {
            PolicyDecisionV5::Surface(_) => FastActorDecisionKindV1::Surface,
            PolicyDecisionV5::AttackerInclusion { .. }
            | PolicyDecisionV5::AttackerTarget { .. } => FastActorDecisionKindV1::AttackerInclusion,
            PolicyDecisionV5::BlockerInclusion { .. } | PolicyDecisionV5::BlockerTarget { .. } => {
                FastActorDecisionKindV1::BlockerInclusion
            }
        };
        let mut current = FastActorCurrentDecisionV1 {
            actor,
            decision_kind,
            origin_decision: surfaced,
            physical_decision_id: self.physical_decision_count,
            substep_index,
            substep_count,
            candidates,
            environment_revision: self.environment_revision,
            bound_policy_step_count: self.policy_step_count,
            bound_physical_decision_count: self.physical_decision_count,
            flat_action_cache: None,
            flat_action_cache_error: None,
            flat_action_cache_v2: None,
            flat_action_cache_error_v2: None,
            liliana_projection_v73: None,
        };
        match self.flat_action_contract_mode {
            FlatActionContractModeV1::V1 => {
                let reusable_cache = self.flat_action_cache_spare.take();
                let cache_result = flat_build_action_cache_v1(self, &current, reusable_cache);
                flat_install_action_cache_build_result_v1(&mut current, cache_result);
            }
            FlatActionContractModeV1::V2 => {
                let reusable_cache = self.flat_action_cache_spare_v2.take();
                let cache_result = flat_build_action_cache_v2(self, &current, reusable_cache);
                flat_install_action_cache_build_result_v2(&mut current, cache_result);
            }
            FlatActionContractModeV1::V3 => {
                self.flat_action_cache_spare_v2 = None;
                // The V3 cache refuses a London pregame decision without
                // touching its engine-ordered menu (`pauper_london_v1`).
                let cache_result = if self.pauper_london_pending_v1() {
                    Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic)
                } else {
                    flat_action_v3::prepare_and_build_v3(self, &mut current)
                };
                flat_install_action_cache_build_result_v2(&mut current, cache_result);
            }
            FlatActionContractModeV1::AshrootV27 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = ashroot_v27::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:ashroot_v27:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::HumanV8 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = human_v8::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:human_v8:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::RaidEntryV21 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = raid_entry_v21::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:raid_entry_v21:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::HeartfireV12 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = heartfire_v12::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:heartfire_v12:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::SowerV14 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = sower_v14::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:sower_v14:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::WildwoodV16 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = wildwood_v16::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:wildwood_v16:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::FrenziedV15 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = frenzied_v15::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:frenzied_v15:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::GourmandV29 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = gourmand_v29::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:gourmand_v29:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::StrongboxV32 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = strongbox_v32::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:strongbox_v32:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::TwinflameV38 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = twinflame_v38::prepare_current(self, &mut current) {
                    self.current = None;
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:twinflame_v38:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::AjaniV42 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = ajani_v42::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:ajani_v42:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::FaebloomV43 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = faebloom_v43::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:faebloom_v43:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::HunterV45 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = hunter_v45::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:hunter_v45:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::RavenousV51
            | FlatActionContractModeV1::ElendaV52
            | FlatActionContractModeV1::PreparedV57
            | FlatActionContractModeV1::NextFiveV59
            | FlatActionContractModeV1::GraveyardReturnV61
            | FlatActionContractModeV1::CallV62
            | FlatActionContractModeV1::EndTurnV68
            | FlatActionContractModeV1::GenesisWaveV69
            | FlatActionContractModeV1::VivienV70
            | FlatActionContractModeV1::MuldrothaV71
            | FlatActionContractModeV1::TinybonesV72
            | FlatActionContractModeV1::LilianaV73
            | FlatActionContractModeV1::ChandraV74
            | FlatActionContractModeV1::KaitoV75 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = ravenous_v51::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:ravenous_v51:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::FakeV50 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = fake_v50::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:fake_v50:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::ConquerorV49 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = conqueror_v49::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:conqueror_v49:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::SeasonV48 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = season_v48::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:season_v48:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::PandaV47 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = panda_v47::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:panda_v47:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::EatenV46 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = eaten_v46::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:eaten_v46:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::DivineV44 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = divine_v44::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:divine_v44:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::AkromaV40 | FlatActionContractModeV1::LimitedCommonV1 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = akroma_v40::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:akroma_v40:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::InspirationV37 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = inspiration_v37::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:inspiration_v37:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::BannerV36 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = banner_v36::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:banner_v36:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::FieryV33 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = fiery_v33::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:fiery_v33:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::KrenkoV34 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = krenko_v34::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:krenko_v34:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::FishingPoleV39 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = fishing_pole_v39::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:fishing_pole_v39:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::ZulAshurV35 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = zul_ashur_v35::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:zul_ashur_v35:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::AuthorityV17 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = authority_v17::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:authority_v17:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::GarrukV30 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = garruk_v30::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:garruk_v30:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::ArahboV31 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = arahbo_v31::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:arahbo_v31:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::EmploymentV18 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = employment_v18::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:employment_v18:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::CrystalV22 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = crystal_v22::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:crystal_v22:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::StromkirkV28 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = stromkirk_v28::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:stromkirk_v28:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::CerberusV19 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = cerberus_v19::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:cerberus_v19:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::LibrarianV20 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = librarian_v20::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:librarian_v20:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::ExtraTurnV23 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = extra_turn_v23::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:extra_turn_v23:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::JuggernautV25 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = juggernaut_v25::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:juggernaut_v25:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::BanishingV26 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = banishing_v26::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:banishing_v26:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::HeartfireHistoryV1 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = heartfire_history_v1::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:heartfire_history_v1:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            FlatActionContractModeV1::V5 => {
                self.flat_action_cache_spare = None;
                self.flat_action_cache_spare_v2 = None;
                if let Err(error) = flat_action_v5::prepare_current(self, &mut current) {
                    self.terminal = Some(halted_terminal(
                        &self.deck_ids,
                        self.deck_hashes,
                        self.episode_id,
                        format!("fail_closed:flat_v5:{error:?}"),
                        self.policy_step_count,
                        self.physical_decision_count,
                    ));
                    return;
                }
            }
            // Advanced by `advance_rules_only_v1`; never reaches this match.
            FlatActionContractModeV1::RulesOnlyV1 => {}
        }
        // W1 producer (lead ruling 7 (a)): where this presented decision
        // falls in the committed stream, per seat.
        self.surface.push_infoset_mark_v1(
            current.actor,
            self.state.engine.event_history.len(),
            self.state.observation_journal.notes().len(),
        );
        self.current = Some(current);
    }
}

#[derive(Serialize)]
struct CoreEnvironmentDecisionRefV1<'a> {
    actor: PlayerId,
    physical_decision_id: u64,
    substep_index: u32,
    substep_count: u32,
    environment_revision: u64,
    bound_policy_step_count: u64,
    bound_physical_decision_count: u64,
    legal_action_semantics: Vec<&'a ActionSemanticV1>,
}

fn compute_core_environment_hash(
    state: &crate::state::GameState,
    surface: &PolicySurfaceV5,
    environment_revision: u64,
    policy_step_count: u64,
    physical_decision_count: u64,
    current: Option<CoreEnvironmentDecisionRefV1<'_>>,
) -> Result<u64, String> {
    Ok(fnv1a64(&core_environment_envelope_bytes(
        state,
        surface,
        environment_revision,
        policy_step_count,
        physical_decision_count,
        current,
    )?))
}

/// Serialized core-environment outer-envelope bytes, dispatched on the
/// state's diagnostic algorithm identity. Exactly one typed envelope is
/// serialized per state; the matching hash and diagnostic identities are
/// hardcoded in each branch; any unknown future identity is a typed error.
/// Private so the production API surface is unchanged while same-module
/// tests can inspect the serialized schema and identities.
fn core_environment_envelope_bytes(
    state: &crate::state::GameState,
    surface: &PolicySurfaceV5,
    environment_revision: u64,
    policy_step_count: u64,
    physical_decision_count: u64,
    current: Option<CoreEnvironmentDecisionRefV1<'_>>,
) -> Result<Vec<u8>, String> {
    #[derive(Serialize)]
    struct CoreEnvironmentEnvelopeV1<'a> {
        schema_version: u32,
        hash_algorithm: &'static str,
        diagnostic_state_hash_algorithm: &'static str,
        diagnostic_state_hash: u64,
        harness_surface_context: crate::surface_v2::HarnessSurfacePublicContextV2,
        policy_surface_context: PolicySurfaceContextIdsV5,
        environment_revision: u64,
        policy_step_count: u64,
        physical_decision_count: u64,
        current: Option<CoreEnvironmentDecisionRefV1<'a>>,
    }

    #[derive(Serialize)]
    struct CoreEnvironmentEnvelopeV2<'a> {
        schema_version: u32,
        hash_algorithm: &'static str,
        diagnostic_state_hash_algorithm: &'static str,
        diagnostic_state_hash: u64,
        harness_surface_context: crate::surface_v2::HarnessSurfacePublicContextV2,
        policy_surface_context: PolicySurfaceContextIdsV5,
        environment_revision: u64,
        policy_step_count: u64,
        physical_decision_count: u64,
        current: Option<CoreEnvironmentDecisionRefV1<'a>>,
    }

    match state.diagnostic_state_hash_algorithm() {
        crate::state::DIAGNOSTIC_STATE_HASH_ALGORITHM => {
            serde_json::to_vec(&CoreEnvironmentEnvelopeV1 {
                schema_version: 1,
                hash_algorithm: FAST_ACTOR_CORE_ENVIRONMENT_HASH_ALGORITHM,
                diagnostic_state_hash_algorithm: crate::state::DIAGNOSTIC_STATE_HASH_ALGORITHM,
                diagnostic_state_hash: state.diagnostic_state_hash(),
                harness_surface_context: surface.harness_public_context(),
                policy_surface_context: surface.privileged_scan_context()?,
                environment_revision,
                policy_step_count,
                physical_decision_count,
                current,
            })
            .map_err(|err| err.to_string())
        }
        crate::state::DIAGNOSTIC_STATE_HASH_ALGORITHM_ENVIRONMENT_V2 => {
            serde_json::to_vec(&CoreEnvironmentEnvelopeV2 {
                schema_version: 2,
                hash_algorithm: FAST_ACTOR_CORE_ENVIRONMENT_HASH_ALGORITHM_ENVIRONMENT_V2,
                diagnostic_state_hash_algorithm:
                    crate::state::DIAGNOSTIC_STATE_HASH_ALGORITHM_ENVIRONMENT_V2,
                diagnostic_state_hash: state.diagnostic_state_hash(),
                harness_surface_context: surface.harness_public_context(),
                policy_surface_context: surface.privileged_scan_context()?,
                environment_revision,
                policy_step_count,
                physical_decision_count,
                current,
            })
            .map_err(|err| err.to_string())
        }
        unknown => Err(format!(
            "unrecognized diagnostic state hash algorithm identity: {unknown}"
        )),
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[cfg(test)]
thread_local! {
    static TEST_EXACT_ENVIRONMENT_HASH_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TEST_FLAT_ACTION_COMMITMENT_CONSTRUCTIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TEST_FLAT_ACTION_V2_COMMITMENT_CONSTRUCTIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TEST_FLAT_ACTION_V1_MATERIALIZATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn reset_test_exact_environment_hash_calls() {
    TEST_EXACT_ENVIRONMENT_HASH_CALLS.with(|calls| calls.set(0));
}

#[cfg(test)]
fn test_exact_environment_hash_calls() -> u64 {
    TEST_EXACT_ENVIRONMENT_HASH_CALLS.with(std::cell::Cell::get)
}

#[cfg(test)]
fn reset_test_flat_action_commitment_constructions() {
    TEST_FLAT_ACTION_COMMITMENT_CONSTRUCTIONS.with(|calls| calls.set(0));
}

#[cfg(test)]
fn test_flat_action_commitment_constructions() -> u64 {
    TEST_FLAT_ACTION_COMMITMENT_CONSTRUCTIONS.with(std::cell::Cell::get)
}

#[cfg(test)]
fn reset_test_flat_action_v2_commitment_constructions() {
    TEST_FLAT_ACTION_V2_COMMITMENT_CONSTRUCTIONS.with(|calls| calls.set(0));
}

#[cfg(test)]
fn test_flat_action_v2_commitment_constructions() -> u64 {
    TEST_FLAT_ACTION_V2_COMMITMENT_CONSTRUCTIONS.with(std::cell::Cell::get)
}

#[cfg(test)]
fn reset_test_flat_action_v1_materializations() {
    TEST_FLAT_ACTION_V1_MATERIALIZATIONS.with(|calls| calls.set(0));
}

#[cfg(test)]
fn test_flat_action_v1_materializations() -> u64 {
    TEST_FLAT_ACTION_V1_MATERIALIZATIONS.with(std::cell::Cell::get)
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "request_type", rename_all = "snake_case", deny_unknown_fields)]
pub enum KernelRlRequestV1 {
    Reset {
        schema_version: u32,
        request_id: String,
        deck_ids: SessionDeckIdsV1,
        episode_id: u64,
        env_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
    },
    Step {
        schema_version: u32,
        request_id: String,
        episode_id: u64,
        expected_step: u64,
        selected_index: u32,
        selected_action_id: String,
    },
}

impl KernelRlRequestV1 {
    fn request_id(&self) -> &str {
        match self {
            KernelRlRequestV1::Reset { request_id, .. }
            | KernelRlRequestV1::Step { request_id, .. } => request_id,
        }
    }

    fn schema_version(&self) -> u32 {
        match self {
            KernelRlRequestV1::Reset { schema_version, .. }
            | KernelRlRequestV1::Step { schema_version, .. } => *schema_version,
        }
    }
}

/// The distinct V6 request surface. V6 Reset takes exactly
/// `pair_environment_seed`; there is no `env_seed`, alias, mode field,
/// flattening, or typed fallback.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "request_type", rename_all = "snake_case", deny_unknown_fields)]
pub enum KernelRlRequestV6 {
    Reset {
        schema_version: u32,
        request_id: String,
        deck_ids: SessionDeckIdsV1,
        episode_id: u64,
        pair_environment_seed: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
    },
    Step {
        schema_version: u32,
        request_id: String,
        episode_id: u64,
        expected_step: u64,
        selected_index: u32,
        selected_action_id: String,
    },
}

impl KernelRlRequestV6 {
    fn request_id(&self) -> &str {
        match self {
            KernelRlRequestV6::Reset { request_id, .. }
            | KernelRlRequestV6::Step { request_id, .. } => request_id,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelRlErrorV1 {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "response_type", rename_all = "snake_case")]
pub enum KernelRlResponseV1 {
    Decision {
        schema_version: u32,
        request_id: String,
        provenance: RlSessionProvenanceV1,
        deck_ids: SessionDeckIdsV1,
        deck_hashes: SessionDeckHashesV1,
        episode_id: u64,
        step: u64,
        physical_decision_id: u64,
        substep_index: u32,
        substep_count: u32,
        acting_player: PlayerSeatV1,
        observation: Box<ObservationV5>,
        legal_actions: Vec<LegalActionV5>,
        reward: [i32; 2],
    },
    Terminal {
        schema_version: u32,
        request_id: String,
        provenance: RlSessionProvenanceV1,
        deck_ids: SessionDeckIdsV1,
        deck_hashes: SessionDeckHashesV1,
        episode_id: u64,
        terminal_outcome: TerminalOutcomeV1,
        terminal_classification: TerminalClassificationV1,
        terminal_code: TerminalSafeCodeV2,
        winner: Option<PlayerSeatV1>,
        terminal_reward: [i32; 2],
        terminal_reason: String,
        policy_step_count: u64,
        physical_decision_count: u64,
    },
    Error {
        schema_version: u32,
        request_id: Option<String>,
        error: KernelRlErrorV1,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelRlErrorV6 {
    pub code: String,
    pub message: String,
}

/// The distinct V6 response surface: the exact V5 variant field order with
/// outer schema hardcoded to 6, `RlSessionProvenanceV6` provenance, and
/// `KernelRlErrorV6` errors. Nested observation, legal actions, terminal
/// types, and deck aliases are the unchanged V5/V1 types.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "response_type", rename_all = "snake_case")]
pub enum KernelRlResponseV6 {
    Decision {
        schema_version: u32,
        request_id: String,
        provenance: RlSessionProvenanceV6,
        deck_ids: SessionDeckIdsV1,
        deck_hashes: SessionDeckHashesV1,
        episode_id: u64,
        step: u64,
        physical_decision_id: u64,
        substep_index: u32,
        substep_count: u32,
        acting_player: PlayerSeatV1,
        observation: Box<ObservationV5>,
        legal_actions: Vec<LegalActionV5>,
        reward: [i32; 2],
    },
    Terminal {
        schema_version: u32,
        request_id: String,
        provenance: RlSessionProvenanceV6,
        deck_ids: SessionDeckIdsV1,
        deck_hashes: SessionDeckHashesV1,
        episode_id: u64,
        terminal_outcome: TerminalOutcomeV1,
        terminal_classification: TerminalClassificationV1,
        terminal_code: TerminalSafeCodeV2,
        winner: Option<PlayerSeatV1>,
        terminal_reward: [i32; 2],
        terminal_reason: String,
        policy_step_count: u64,
        physical_decision_count: u64,
    },
    Error {
        schema_version: u32,
        request_id: Option<String>,
        error: KernelRlErrorV6,
    },
}

/// Private supported wire versions of the JSONL server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KernelRlWireVersionV1 {
    V5,
    V6,
}

/// Private typed union of the supported request surfaces. Wire version plus
/// every typed payload field is retry identity.
#[derive(Debug, Clone, PartialEq, Eq)]
enum VersionedKernelRlRequestV1 {
    V5(KernelRlRequestV1),
    V6(KernelRlRequestV6),
}

impl VersionedKernelRlRequestV1 {
    fn request_id(&self) -> &str {
        match self {
            VersionedKernelRlRequestV1::V5(request) => request.request_id(),
            VersionedKernelRlRequestV1::V6(request) => request.request_id(),
        }
    }

    fn is_reset(&self) -> bool {
        matches!(
            self,
            VersionedKernelRlRequestV1::V5(KernelRlRequestV1::Reset { .. })
                | VersionedKernelRlRequestV1::V6(KernelRlRequestV6::Reset { .. })
        )
    }
}

/// Private decode disposition: a supported typed request, or a valid frozen
/// V5 shape carrying an unsupported numeric schema version (kept decodable
/// for the frozen unsupported-version error path).
#[derive(Debug, Clone, PartialEq, Eq)]
enum DecodedKernelRlRequestV1 {
    Supported(VersionedKernelRlRequestV1),
    UnsupportedV5Shape(KernelRlRequestV1),
}

impl DecodedKernelRlRequestV1 {
    fn request_id(&self) -> &str {
        match self {
            DecodedKernelRlRequestV1::Supported(request) => request.request_id(),
            DecodedKernelRlRequestV1::UnsupportedV5Shape(request) => request.request_id(),
        }
    }

    fn is_reset(&self) -> bool {
        match self {
            DecodedKernelRlRequestV1::Supported(request) => request.is_reset(),
            DecodedKernelRlRequestV1::UnsupportedV5Shape(request) => {
                matches!(request, KernelRlRequestV1::Reset { .. })
            }
        }
    }
}

/// Private typed decode failure classification. Recognized numeric schemas
/// use their versioned malformed envelope; everything else is the exact
/// frozen V5 envelope with a null request ID.
enum VersionedDecodeFailureV1 {
    MalformedV5,
    MalformedV6,
    Unclassifiable,
}

/// Private response union. Deliberately not Serialize: every response line
/// is produced by exactly one concrete versioned serializer.
enum VersionedKernelRlResponseV1 {
    V5(KernelRlResponseV1),
    V6(KernelRlResponseV6),
}

/// The active session and the wire version that created it. GameState
/// remains the sole randomness identity; the wire version only gates which
/// protocol surface may speak to this session.
struct ActiveKernelRlSessionV1 {
    wire_version: KernelRlWireVersionV1,
    session: RlEpisodeSessionV1,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CachedProtocolExchangeV1 {
    // Request ids are process-unique except for one immediate identical retry.
    // The cache is deliberately one entry so stale-step safety comes from the
    // episode_id/expected_step preconditions, not an unbounded replay table.
    request_id: String,
    request: VersionedKernelRlRequestV1,
    response_line: String,
}

enum RetryDispositionV1 {
    Cached,
    ReuseMismatch(Box<VersionedKernelRlResponseV1>),
}

#[derive(Default)]
pub struct KernelRlJsonlServerV1 {
    active: Option<ActiveKernelRlSessionV1>,
    last_exchange: Option<CachedProtocolExchangeV1>,
}

impl KernelRlJsonlServerV1 {
    pub fn new() -> Self {
        KernelRlJsonlServerV1::default()
    }

    pub fn handle_line(&mut self, line: &str) -> String {
        self.handle_line_impl(line, None)
    }

    pub fn handle_line_profiled(&mut self, line: &str, profile: &mut RlPhaseProfileV1) -> String {
        self.handle_line_impl(line, Some(profile))
    }

    fn handle_line_impl(
        &mut self,
        line: &str,
        mut profile: Option<&mut RlPhaseProfileV1>,
    ) -> String {
        if let Some(profile) = profile.as_deref_mut() {
            profile.request_lines = profile.request_lines.saturating_add(1);
        }
        let value = match measure_optional(&mut profile, RlPhaseV1::Parse, || {
            parse_strict_json_value(line)
        }) {
            Ok(value) => value,
            Err(_) => {
                if serde_json::from_str::<serde::de::IgnoredAny>(line).is_ok() {
                    return serialize_response_profiled(
                        error_response(
                            None,
                            "malformed_request",
                            "request does not match the v5 protocol schema",
                        ),
                        &mut profile,
                    );
                }
                return serialize_response_profiled(
                    error_response(None, "malformed_json", "request line is not valid JSON"),
                    &mut profile,
                );
            }
        };
        let request_id = request_id_from_value(&value);
        let decoded = match measure_optional(&mut profile, RlPhaseV1::Decode, || {
            decode_versioned_request(value)
        }) {
            Ok(decoded) => decoded,
            Err(VersionedDecodeFailureV1::MalformedV5) => {
                return serialize_response_profiled(
                    error_response(
                        request_id,
                        "malformed_request",
                        "request does not match the v5 protocol schema",
                    ),
                    &mut profile,
                );
            }
            Err(VersionedDecodeFailureV1::MalformedV6) => {
                return serialize_response_v6_profiled(
                    error_response_v6(
                        request_id,
                        "malformed_request",
                        "request does not match the v6 protocol schema",
                    ),
                    &mut profile,
                );
            }
            Err(VersionedDecodeFailureV1::Unclassifiable) => {
                return serialize_response_profiled(
                    error_response(
                        None,
                        "malformed_request",
                        "request does not match the v5 protocol schema",
                    ),
                    &mut profile,
                );
            }
        };
        if let Some(profile) = profile.as_deref_mut() {
            if decoded.is_reset() {
                profile.reset_requests = profile.reset_requests.saturating_add(1)
            } else {
                profile.step_requests = profile.step_requests.saturating_add(1)
            }
        }
        let retry = measure_optional(&mut profile, RlPhaseV1::Retry, || {
            self.last_exchange.as_ref().and_then(|cached| {
                if cached.request_id != decoded.request_id() {
                    return None;
                }
                let matches_cache = match &decoded {
                    DecodedKernelRlRequestV1::Supported(request) => cached.request == *request,
                    DecodedKernelRlRequestV1::UnsupportedV5Shape(_) => false,
                };
                if matches_cache {
                    Some(RetryDispositionV1::Cached)
                } else {
                    let reuse_id = Some(decoded.request_id().to_string());
                    let response = match &decoded {
                        DecodedKernelRlRequestV1::Supported(VersionedKernelRlRequestV1::V6(_)) => {
                            VersionedKernelRlResponseV1::V6(error_response_v6(
                                reuse_id,
                                "request_id_reuse_mismatch",
                                "request_id was reused for a different immediate request payload",
                            ))
                        }
                        _ => VersionedKernelRlResponseV1::V5(error_response(
                            reuse_id,
                            "request_id_reuse_mismatch",
                            "request_id was reused for a different immediate request payload",
                        )),
                    };
                    Some(RetryDispositionV1::ReuseMismatch(Box::new(response)))
                }
            })
        });
        if let Some(retry) = retry {
            return match retry {
                RetryDispositionV1::Cached => {
                    measure_optional(&mut profile, RlPhaseV1::Response, || ());
                    let response_line =
                        measure_optional(&mut profile, RlPhaseV1::Serialize, || {
                            self.last_exchange
                                .as_ref()
                                .expect("cached retry has an exchange")
                                .response_line
                                .clone()
                        });
                    if let Some(profile) = profile.as_deref_mut() {
                        profile.response_lines = profile.response_lines.saturating_add(1);
                    }
                    response_line
                }
                RetryDispositionV1::ReuseMismatch(response) => {
                    let response =
                        measure_optional(&mut profile, RlPhaseV1::Response, || *response);
                    serialize_versioned_response_profiled(response, &mut profile)
                }
            };
        }
        match decoded {
            DecodedKernelRlRequestV1::UnsupportedV5Shape(request) => {
                // The frozen unsupported-version path: handled and serialized
                // as V5, never cached, never mutating.
                let response = self.handle_request_profiled(request, profile.as_deref_mut());
                serialize_response_profiled(response, &mut profile)
            }
            DecodedKernelRlRequestV1::Supported(request) => {
                let request_for_cache = request.clone();
                let response = match request {
                    VersionedKernelRlRequestV1::V5(request) => VersionedKernelRlResponseV1::V5(
                        self.handle_request_profiled(request, profile.as_deref_mut()),
                    ),
                    VersionedKernelRlRequestV1::V6(request) => VersionedKernelRlResponseV1::V6(
                        self.handle_request_v6_profiled(request, profile.as_deref_mut()),
                    ),
                };
                let response_line = serialize_versioned_response_profiled(response, &mut profile);
                self.last_exchange = Some(CachedProtocolExchangeV1 {
                    request_id: request_for_cache.request_id().to_string(),
                    request: request_for_cache,
                    response_line: response_line.clone(),
                });
                response_line
            }
        }
    }

    fn handle_request_profiled(
        &mut self,
        request: KernelRlRequestV1,
        mut profile: Option<&mut RlPhaseProfileV1>,
    ) -> KernelRlResponseV1 {
        match request {
            KernelRlRequestV1::Reset {
                schema_version,
                request_id,
                deck_ids,
                episode_id,
                env_seed,
                max_physical_decisions,
                max_policy_steps,
            } => {
                if schema_version != RL_SESSION_SCHEMA_VERSION {
                    return measure_optional(&mut profile, RlPhaseV1::Response, || {
                        error_response(
                            Some(request_id),
                            "schema_version_mismatch",
                            "unsupported request schema_version",
                        )
                    });
                }
                let session = match RlEpisodeSessionV1::reset_with_decks_and_limits_profiled(
                    episode_id,
                    env_seed,
                    max_physical_decisions,
                    max_policy_steps,
                    deck_ids,
                    profile.as_deref_mut(),
                    ScanMenuV1::OriginalPair,
                ) {
                    Ok(session) => session,
                    Err(err) => {
                        return measure_optional(&mut profile, RlPhaseV1::Response, || {
                            error_response(
                                Some(request_id),
                                session_error_code(&err.code),
                                &err.message,
                            )
                        });
                    }
                };
                let response = measure_optional(&mut profile, RlPhaseV1::Response, || {
                    session_response_to_protocol(request_id, session.current_response())
                });
                self.active = Some(ActiveKernelRlSessionV1 {
                    wire_version: KernelRlWireVersionV1::V5,
                    session,
                });
                response
            }
            KernelRlRequestV1::Step {
                schema_version,
                request_id,
                episode_id,
                expected_step,
                selected_index,
                selected_action_id,
            } => {
                if schema_version != RL_SESSION_SCHEMA_VERSION {
                    return measure_optional(&mut profile, RlPhaseV1::Response, || {
                        error_response(
                            Some(request_id),
                            "schema_version_mismatch",
                            "unsupported request schema_version",
                        )
                    });
                }
                let Some(active) = self.active.as_mut() else {
                    return measure_optional(&mut profile, RlPhaseV1::Response, || {
                        error_response(
                            Some(request_id),
                            "step_before_reset",
                            "step request received before reset",
                        )
                    });
                };
                if active.wire_version != KernelRlWireVersionV1::V5 {
                    return measure_optional(&mut profile, RlPhaseV1::Response, || {
                        error_response(
                            Some(request_id),
                            "schema_version_mismatch",
                            "step request schema_version does not match the active session \
                             schema_version",
                        )
                    });
                }
                let session = &mut active.session;
                match session.apply_step_profiled(
                    episode_id,
                    expected_step,
                    selected_index,
                    &selected_action_id,
                    profile.as_deref_mut(),
                ) {
                    Ok(()) => measure_optional(&mut profile, RlPhaseV1::Response, || {
                        session_response_to_protocol(request_id, session.current_response())
                    }),
                    Err(err) => measure_optional(&mut profile, RlPhaseV1::Response, || {
                        error_response(
                            Some(request_id),
                            session_error_code(&err.code),
                            &err.message,
                        )
                    }),
                }
            }
        }
    }
    fn handle_request_v6_profiled(
        &mut self,
        request: KernelRlRequestV6,
        mut profile: Option<&mut RlPhaseProfileV1>,
    ) -> KernelRlResponseV6 {
        match request {
            KernelRlRequestV6::Reset {
                schema_version: _,
                request_id,
                deck_ids,
                episode_id,
                pair_environment_seed,
                max_physical_decisions,
                max_policy_steps,
            } => {
                let session =
                    match RlEpisodeSessionV1::reset_with_decks_and_limits_environment_v2_profiled(
                        episode_id,
                        pair_environment_seed,
                        max_physical_decisions,
                        max_policy_steps,
                        deck_ids,
                        profile.as_deref_mut(),
                        ScanMenuV1::OriginalPair,
                    ) {
                        Ok(session) => session,
                        Err(err) => {
                            return measure_optional(&mut profile, RlPhaseV1::Response, || {
                                error_response_v6(
                                    Some(request_id),
                                    session_error_code(&err.code),
                                    &err.message,
                                )
                            });
                        }
                    };
                let response = measure_optional(&mut profile, RlPhaseV1::Response, || {
                    session_response_to_protocol_v6(request_id, session.current_response())
                });
                self.active = Some(ActiveKernelRlSessionV1 {
                    wire_version: KernelRlWireVersionV1::V6,
                    session,
                });
                response
            }
            KernelRlRequestV6::Step {
                schema_version: _,
                request_id,
                episode_id,
                expected_step,
                selected_index,
                selected_action_id,
            } => {
                let Some(active) = self.active.as_mut() else {
                    return measure_optional(&mut profile, RlPhaseV1::Response, || {
                        error_response_v6(
                            Some(request_id),
                            "step_before_reset",
                            "step request received before reset",
                        )
                    });
                };
                if active.wire_version != KernelRlWireVersionV1::V6 {
                    return measure_optional(&mut profile, RlPhaseV1::Response, || {
                        error_response_v6(
                            Some(request_id),
                            "schema_version_mismatch",
                            "step request schema_version does not match the active session \
                             schema_version",
                        )
                    });
                }
                let session = &mut active.session;
                match session.apply_step_profiled(
                    episode_id,
                    expected_step,
                    selected_index,
                    &selected_action_id,
                    profile.as_deref_mut(),
                ) {
                    Ok(()) => measure_optional(&mut profile, RlPhaseV1::Response, || {
                        session_response_to_protocol_v6(request_id, session.current_response())
                    }),
                    Err(err) => measure_optional(&mut profile, RlPhaseV1::Response, || {
                        error_response_v6(
                            Some(request_id),
                            session_error_code(&err.code),
                            &err.message,
                        )
                    }),
                }
            }
        }
    }
}

/// Typed schema dispatch after strict parsing. The raw `schema_version` is
/// inspected with a checked u32 conversion: exact 5 decodes only the frozen
/// V5 request, exact 6 decodes only the V6 request, any other valid u32
/// decodes the frozen V5 shape as `UnsupportedV5Shape`, and a missing,
/// wrong-type, fractional, or out-of-range version is unclassifiable. There
/// is no untagged union and no cross-version typed retry.
fn decode_versioned_request(
    value: Value,
) -> std::result::Result<DecodedKernelRlRequestV1, VersionedDecodeFailureV1> {
    let raw_version = value
        .get("schema_version")
        .and_then(Value::as_u64)
        .and_then(|raw| u32::try_from(raw).ok());
    match raw_version {
        Some(version) if version == RL_SESSION_SCHEMA_VERSION => serde_json::from_value::<
            KernelRlRequestV1,
        >(value)
        .map(|request| DecodedKernelRlRequestV1::Supported(VersionedKernelRlRequestV1::V5(request)))
        .map_err(|_| VersionedDecodeFailureV1::MalformedV5),
        Some(version) if version == RL_SESSION_SCHEMA_VERSION_V6 => serde_json::from_value::<
            KernelRlRequestV6,
        >(value)
        .map(|request| DecodedKernelRlRequestV1::Supported(VersionedKernelRlRequestV1::V6(request)))
        .map_err(|_| VersionedDecodeFailureV1::MalformedV6),
        Some(_) => serde_json::from_value::<KernelRlRequestV1>(value)
            .map(|request| {
                debug_assert_ne!(request.schema_version(), RL_SESSION_SCHEMA_VERSION);
                DecodedKernelRlRequestV1::UnsupportedV5Shape(request)
            })
            .map_err(|_| VersionedDecodeFailureV1::MalformedV5),
        None => Err(VersionedDecodeFailureV1::Unclassifiable),
    }
}

fn session_response_to_protocol(
    request_id: String,
    response: RlSessionResponseV1,
) -> KernelRlResponseV1 {
    match response {
        RlSessionResponseV1::Decision(decision) => KernelRlResponseV1::Decision {
            schema_version: RL_SESSION_SCHEMA_VERSION,
            request_id,
            provenance: RlSessionProvenanceV1::current(),
            deck_ids: decision.deck_ids,
            deck_hashes: decision.deck_hashes,
            episode_id: decision.episode_id,
            step: decision.step,
            physical_decision_id: decision.physical_decision_id,
            substep_index: decision.substep_index,
            substep_count: decision.substep_count,
            acting_player: decision.acting_player,
            observation: decision.observation,
            legal_actions: decision.legal_actions,
            reward: decision.reward,
        },
        RlSessionResponseV1::Terminal(terminal) => KernelRlResponseV1::Terminal {
            schema_version: RL_SESSION_SCHEMA_VERSION,
            request_id,
            provenance: RlSessionProvenanceV1::current(),
            deck_ids: terminal.deck_ids,
            deck_hashes: terminal.deck_hashes,
            episode_id: terminal.episode_id,
            terminal_outcome: terminal.terminal_outcome,
            terminal_classification: terminal.terminal_classification,
            terminal_code: terminal.terminal_code,
            winner: terminal.winner,
            terminal_reward: terminal.terminal_reward,
            terminal_reason: terminal.terminal_reason,
            policy_step_count: terminal.policy_step_count,
            physical_decision_count: terminal.physical_decision_count,
        },
    }
}

fn serialize_response(response: KernelRlResponseV1) -> String {
    serde_json::to_string(&response).expect("protocol response serializes")
}

fn serialize_response_profiled(
    response: KernelRlResponseV1,
    profile: &mut Option<&mut RlPhaseProfileV1>,
) -> String {
    let line = measure_optional(profile, RlPhaseV1::Serialize, || {
        serialize_response(response)
    });
    if let Some(profile) = profile.as_deref_mut() {
        profile.response_lines = profile.response_lines.saturating_add(1);
    }
    line
}

/// V6 sibling of `session_response_to_protocol`. Outer schema and provenance
/// are 6; nested observation, legal actions, and the internal
/// `RlSessionDecisionV1`/`RlSessionTerminalV1` schema values intentionally
/// remain 5 and are never copied into the outer version.
fn session_response_to_protocol_v6(
    request_id: String,
    response: RlSessionResponseV1,
) -> KernelRlResponseV6 {
    match response {
        RlSessionResponseV1::Decision(decision) => KernelRlResponseV6::Decision {
            schema_version: RL_SESSION_SCHEMA_VERSION_V6,
            request_id,
            provenance: RlSessionProvenanceV6::current(),
            deck_ids: decision.deck_ids,
            deck_hashes: decision.deck_hashes,
            episode_id: decision.episode_id,
            step: decision.step,
            physical_decision_id: decision.physical_decision_id,
            substep_index: decision.substep_index,
            substep_count: decision.substep_count,
            acting_player: decision.acting_player,
            observation: decision.observation,
            legal_actions: decision.legal_actions,
            reward: decision.reward,
        },
        RlSessionResponseV1::Terminal(terminal) => KernelRlResponseV6::Terminal {
            schema_version: RL_SESSION_SCHEMA_VERSION_V6,
            request_id,
            provenance: RlSessionProvenanceV6::current(),
            deck_ids: terminal.deck_ids,
            deck_hashes: terminal.deck_hashes,
            episode_id: terminal.episode_id,
            terminal_outcome: terminal.terminal_outcome,
            terminal_classification: terminal.terminal_classification,
            terminal_code: terminal.terminal_code,
            winner: terminal.winner,
            terminal_reward: terminal.terminal_reward,
            terminal_reason: terminal.terminal_reason,
            policy_step_count: terminal.policy_step_count,
            physical_decision_count: terminal.physical_decision_count,
        },
    }
}

fn serialize_response_v6(response: KernelRlResponseV6) -> String {
    serde_json::to_string(&response).expect("v6 protocol response serializes")
}

fn serialize_response_v6_profiled(
    response: KernelRlResponseV6,
    profile: &mut Option<&mut RlPhaseProfileV1>,
) -> String {
    let line = measure_optional(profile, RlPhaseV1::Serialize, || {
        serialize_response_v6(response)
    });
    if let Some(profile) = profile.as_deref_mut() {
        profile.response_lines = profile.response_lines.saturating_add(1);
    }
    line
}

/// Serializes the private response union through exactly one concrete
/// versioned serializer. The union itself is never serialized.
fn serialize_versioned_response_profiled(
    response: VersionedKernelRlResponseV1,
    profile: &mut Option<&mut RlPhaseProfileV1>,
) -> String {
    match response {
        VersionedKernelRlResponseV1::V5(response) => serialize_response_profiled(response, profile),
        VersionedKernelRlResponseV1::V6(response) => {
            serialize_response_v6_profiled(response, profile)
        }
    }
}

fn error_response_v6(request_id: Option<String>, code: &str, message: &str) -> KernelRlResponseV6 {
    KernelRlResponseV6::Error {
        schema_version: RL_SESSION_SCHEMA_VERSION_V6,
        request_id,
        error: KernelRlErrorV6 {
            code: code.to_string(),
            message: message.to_string(),
        },
    }
}

fn request_id_from_value(value: &Value) -> Option<String> {
    value
        .get("request_id")
        .and_then(Value::as_str)
        .map(str::to_string)
}

fn error_response(request_id: Option<String>, code: &str, message: &str) -> KernelRlResponseV1 {
    KernelRlResponseV1::Error {
        schema_version: RL_SESSION_SCHEMA_VERSION,
        request_id,
        error: KernelRlErrorV1 {
            code: code.to_string(),
            message: message.to_string(),
        },
    }
}

fn session_error(code: RlSessionErrorCode, message: &str) -> RlSessionError {
    RlSessionError {
        code,
        message: message.to_string(),
    }
}

fn session_error_code(code: &RlSessionErrorCode) -> &'static str {
    match code {
        RlSessionErrorCode::EpisodeAlreadyTerminal => "episode_already_terminal",
        RlSessionErrorCode::EpisodeIdMismatch => "episode_id_mismatch",
        RlSessionErrorCode::ExpectedStepMismatch => "expected_step_mismatch",
        RlSessionErrorCode::SelectedIndexOutOfRange => "selected_index_out_of_range",
        RlSessionErrorCode::SelectedActionIdMismatch => "selected_action_id_mismatch",
        RlSessionErrorCode::SelectedActionIdUnknown => "selected_action_id_unknown",
        RlSessionErrorCode::StaleEnvironmentBinding => "stale_environment_binding",
        RlSessionErrorCode::UnsupportedDeck => "unsupported_deck",
        RlSessionErrorCode::EnvironmentRandomization => "environment_randomization",
        RlSessionErrorCode::NonNaturalTerminal => "non_natural_terminal",
    }
}

fn canonical_burn_mirror_deck_ids() -> SessionDeckIdsV1 {
    [
        CANONICAL_BURN_DECK_ID.to_string(),
        CANONICAL_BURN_DECK_ID.to_string(),
    ]
}

/// Private randomness selector for session reset. Deliberately no serde and
/// no Default: the caller always chooses explicitly, and `GameState` remains
/// the sole persisted randomness and diagnostic identity.
#[derive(Clone, Copy)]
enum ResetRandomization {
    Legacy { env_seed: u64 },
    EnvironmentV2 { pair_environment_seed: u64 },
}

/// Shared state construction for both session types: resolves both runtime
/// decks, obtains both catalog deck hashes, and dispatches to the exact
/// legacy or environment-v2 deck-pair builder. Returns only after all deck
/// resolution, preflight, and KDF work has succeeded, so no surface or
/// session is constructed for a failing reset.
/// `starting_player`: the opt-in starting-player authority
/// (`P1-METAMORPHIC-AUDIT-DESIGN-V4.md` Section 1.2). `None` dispatches to
/// the exact pre-existing calls (`build_deck_pair_state`/
/// `build_deck_pair_state_environment_v2`), unchanged; `Some` dispatches to
/// their starting-player-aware siblings instead.
fn build_session_deck_pair_state(
    deck_ids: &SessionDeckIdsV1,
    randomization: ResetRandomization,
    starting_player: Option<PlayerId>,
) -> Result<(SessionDeckHashesV1, crate::state::GameState), RlSessionError> {
    let resolved_decks = resolve_runtime_decks(deck_ids)?;
    let deck_hashes = resolved_decks.map(|deck| deck.runtime_deck_hash);
    preflight_declared_mainboards_for_scope(
        crate::rl::CommonProjectionScopeV42::ExistingV40,
        resolved_decks.map(|deck| deck.card_ids),
    )?;
    let state = match (randomization, starting_player) {
        (ResetRandomization::Legacy { env_seed }, None) => build_deck_pair_state(
            env_seed,
            resolved_decks[0].card_ids,
            resolved_decks[1].card_ids,
        )
        .map_err(|_| {
            session_error(
                RlSessionErrorCode::UnsupportedDeck,
                "runtime deck catalog failed full-support preflight",
            )
        })?,
        (ResetRandomization::Legacy { env_seed }, Some(starting_player)) => {
            crate::rl::build_deck_pair_state_with_starting_player_v1(
                env_seed,
                resolved_decks[0].card_ids,
                resolved_decks[1].card_ids,
                starting_player,
            )
            .map_err(|_| {
                session_error(
                    RlSessionErrorCode::UnsupportedDeck,
                    "runtime deck catalog failed full-support preflight",
                )
            })?
        }
        (
            ResetRandomization::EnvironmentV2 {
                pair_environment_seed,
            },
            None,
        ) => crate::rl::build_deck_pair_state_environment_v2(
            pair_environment_seed,
            resolved_decks[0].card_ids,
            resolved_decks[1].card_ids,
        )
        .map_err(map_deck_pair_build_error_v2)?,
        (
            ResetRandomization::EnvironmentV2 {
                pair_environment_seed,
            },
            Some(starting_player),
        ) => crate::rl::build_deck_pair_state_environment_v2_with_starting_player_v1(
            pair_environment_seed,
            resolved_decks[0].card_ids,
            resolved_decks[1].card_ids,
            starting_player,
        )
        .map_err(map_deck_pair_build_error_v2)?,
    };
    Ok((deck_hashes, state))
}

// Full capability is checked first; scope classification grants no permission.
fn preflight_declared_mainboards_for_scope(
    scope: crate::rl::CommonProjectionScopeV42,
    mainboards: [&[u16]; 2],
) -> Result<(), RlSessionError> {
    for cards in mainboards {
        crate::card_def::preflight_fully_supported_deck(cards).map_err(|error| {
            map_deck_pair_build_error_v2(crate::rl::DeckPairBuildErrorV2::DeckPreflight(error))
        })?;
    }
    for cards in mainboards {
        crate::rl::require_declared_cards_for_scope(scope, cards)
            .map_err(|error| session_error(RlSessionErrorCode::UnsupportedDeck, &error))?;
    }
    Ok(())
}

/// Exhaustive typed mapping of the v2 deck-pair builder failure vocabulary
/// into session errors, shared by both new constructors. Deck admission
/// failures keep the exact catalog-derived message; sealed KDF failures keep
/// the builder error's complete Display text under the distinct
/// EnvironmentRandomization code.
fn map_deck_pair_build_error_v2(error: crate::rl::DeckPairBuildErrorV2) -> RlSessionError {
    match &error {
        crate::rl::DeckPairBuildErrorV2::DeckPreflight(_) => session_error(
            RlSessionErrorCode::UnsupportedDeck,
            "runtime deck catalog failed full-support preflight",
        ),
        crate::rl::DeckPairBuildErrorV2::EnvironmentRandomization(_) => session_error(
            RlSessionErrorCode::EnvironmentRandomization,
            &error.to_string(),
        ),
    }
}

fn resolve_runtime_decks(
    deck_ids: &SessionDeckIdsV1,
) -> Result<[&'static RuntimeDeckDefinition; 2], RlSessionError> {
    let mut resolved = [None, None];
    for (seat, deck_id) in deck_ids.iter().enumerate() {
        let Some(deck) = runtime_deck_by_id(deck_id) else {
            return Err(session_error(
                RlSessionErrorCode::UnsupportedDeck,
                &format!(
                    "unsupported deck_id for seat {seat}; supported exact canonical ids are {}",
                    supported_runtime_deck_ids()
                ),
            ));
        };
        resolved[seat] = Some(deck);
    }
    Ok([
        resolved[0].expect("both deck seats resolve"),
        resolved[1].expect("both deck seats resolve"),
    ])
}

fn supported_runtime_deck_ids() -> String {
    RUNTIME_DECKS
        .iter()
        .map(|deck| format!("{:?}", deck.id))
        .collect::<Vec<_>>()
        .join(", ")
}

/// `deck_format` is the size rule (`sideboard::mainboard_size_error_v1`):
/// None is exactly 60 cards; every other check is the same for every format.
fn resolve_explicit_decks(
    mainboards: &[Vec<u16>; 2],
    deck_format: Option<crate::sideboard::DeckFormatV1>,
) -> Result<[Vec<u16>; 2], RlSessionError> {
    for (seat, mainboard) in mainboards.iter().enumerate() {
        if let Some(rule) = crate::sideboard::mainboard_size_error_v1(deck_format, mainboard.len())
        {
            return Err(session_error(
                RlSessionErrorCode::UnsupportedDeck,
                &format!("explicit deck for seat {seat} {rule}"),
            ));
        }
        crate::card_def::preflight_fully_supported_deck(mainboard).map_err(|error| {
            session_error(
                RlSessionErrorCode::UnsupportedDeck,
                &format!("seat {seat} explicit deck failed full-support preflight: {error}"),
            )
        })?;
    }
    for cards in mainboards {
        crate::rl::require_declared_cards_for_scope(
            crate::rl::CommonProjectionScopeV42::ExistingV40,
            cards,
        )
        .map_err(|error| session_error(RlSessionErrorCode::UnsupportedDeck, &error))?;
    }
    Ok([mainboards[0].clone(), mainboards[1].clone()])
}

/// The `sorted-explicit` hash convention (design section 2): sort the
/// mainboard, serialize as a JSON u16 array, FNV-1a it with the same
/// algorithm and constant `build.rs` uses for the catalog's
/// `fnv1a64-serde-json-u16-array/v1` convention. Deliberately does not
/// reuse `RuntimeDeckDefinition::runtime_deck_hash`: that hash is over the
/// unsorted `materialized_mainboard` walk order, a different convention.
pub(crate) fn explicit_deck_hash_v1(mainboard: &[u16]) -> u64 {
    let mut sorted = mainboard.to_vec();
    sorted.sort_unstable();
    let serialized = serde_json::to_vec(&sorted).expect("a u16 vector always serializes as JSON");
    fnv1a64(&serialized)
}

/// Explicit-deck sibling of `build_session_deck_pair_state`: identical
/// dispatch to the environment-v2 deck-pair builders, sourced from two
/// caller-supplied 60-card mainboards instead of a `RUNTIME_DECKS` lookup.
/// Always dispatches to the EnvironmentV2 deck-pair builders directly (no
/// `ResetRandomization` value is constructed); there is no legacy
/// explicit-deck path because every consumer of this seam (the paired
/// estimator, the search driver) needs the paired-seed mechanism.
fn build_session_deck_pair_state_from_explicit_decks(
    mainboards: &[Vec<u16>; 2],
    pair_environment_seed: u64,
    starting_player: Option<PlayerId>,
    deck_format: Option<crate::sideboard::DeckFormatV1>,
) -> Result<(SessionDeckHashesV1, crate::state::GameState), RlSessionError> {
    let resolved = resolve_explicit_decks(mainboards, deck_format)?;
    let deck_hashes = [
        explicit_deck_hash_v1(&resolved[0]),
        explicit_deck_hash_v1(&resolved[1]),
    ];
    let state = match starting_player {
        None => crate::rl::build_deck_pair_state_environment_v2(
            pair_environment_seed,
            &resolved[0],
            &resolved[1],
        )
        .map_err(map_deck_pair_build_error_v2)?,
        Some(starting_player) => {
            crate::rl::build_deck_pair_state_environment_v2_with_starting_player_v1(
                pair_environment_seed,
                &resolved[0],
                &resolved[1],
                starting_player,
            )
            .map_err(map_deck_pair_build_error_v2)?
        }
    };
    Ok((deck_hashes, state))
}

fn terminal_from_winner(
    deck_ids: &SessionDeckIdsV1,
    deck_hashes: SessionDeckHashesV1,
    episode_id: u64,
    winner: Option<PlayerId>,
    terminal_reason: String,
    policy_step_count: u64,
    physical_decision_count: u64,
) -> RlSessionTerminalV1 {
    let (terminal_outcome, terminal_reward) = match winner {
        Some(PlayerId::P0) => (TerminalOutcomeV1::P0Win, [1, -1]),
        Some(PlayerId::P1) => (TerminalOutcomeV1::P1Win, [-1, 1]),
        None => (TerminalOutcomeV1::Draw, [0, 0]),
        Some(other) => panic!("unsupported winner player id {}", other.0),
    };
    RlSessionTerminalV1 {
        schema_version: RL_SESSION_SCHEMA_VERSION,
        deck_ids: deck_ids.clone(),
        deck_hashes,
        episode_id,
        terminal_outcome,
        terminal_classification: TerminalClassificationV1::Natural,
        terminal_code: TerminalSafeCodeV2::NaturalGameOver,
        winner: winner.map(Into::into),
        terminal_reward,
        terminal_reason,
        policy_step_count,
        physical_decision_count,
    }
}

fn halted_terminal(
    deck_ids: &SessionDeckIdsV1,
    deck_hashes: SessionDeckHashesV1,
    episode_id: u64,
    terminal_reason: String,
    policy_step_count: u64,
    physical_decision_count: u64,
) -> RlSessionTerminalV1 {
    RlSessionTerminalV1 {
        schema_version: RL_SESSION_SCHEMA_VERSION,
        deck_ids: deck_ids.clone(),
        deck_hashes,
        episode_id,
        terminal_outcome: TerminalOutcomeV1::Halted,
        terminal_classification: TerminalClassificationV1::Halted,
        terminal_code: TerminalSafeCodeV2::FailClosed,
        winner: None,
        terminal_reward: [0, 0],
        terminal_reason,
        policy_step_count,
        physical_decision_count,
    }
}

fn truncated_terminal(
    deck_ids: &SessionDeckIdsV1,
    deck_hashes: SessionDeckHashesV1,
    episode_id: u64,
    terminal_reason: String,
    policy_step_count: u64,
    physical_decision_count: u64,
) -> RlSessionTerminalV1 {
    RlSessionTerminalV1 {
        schema_version: RL_SESSION_SCHEMA_VERSION,
        deck_ids: deck_ids.clone(),
        deck_hashes,
        episode_id,
        terminal_outcome: TerminalOutcomeV1::Truncated,
        terminal_classification: TerminalClassificationV1::Truncated,
        terminal_code: TerminalSafeCodeV2::DecisionCap,
        winner: None,
        terminal_reward: [0, 0],
        terminal_reason,
        policy_step_count,
        physical_decision_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card_def::card_id_by_name;
    use crate::effect::EffectOp;
    use crate::engine::PendingOptionalCost;
    use crate::policy_surface_v5::{
        reset_test_exact_surface_hash_calls, test_exact_surface_hash_calls,
    };
    use crate::rl::{
        card_name, make_legal_action_v5, reset_test_policy_v5_materialization_calls,
        test_policy_v5_materialization_calls, validate_core_policy_action_candidates_v5,
        ActionSemanticV1, CardStableRefV1,
    };
    use crate::state::{Counters, GameObject, GameState, ObjectStateV4, SplitMix64, Step, Zone};
    use std::collections::HashSet;

    #[test]
    fn choose_optional_cost_which_pairs_with_the_direct_action_for_decline_and_return_permanent() {
        use crate::engine::Action;
        use crate::surface::SurfaceAction;

        for choice in [
            OptionalCostChoice::Decline,
            OptionalCostChoice::ReturnPermanent,
        ] {
            let candidate = CorePolicyActionCandidateV1 {
                semantic: ActionSemanticV1::ChooseOptionalCostWhich {
                    actor: PlayerSeatV1::P0,
                    choice,
                },
                policy_action: PolicyActionV5::Surface(SurfaceAction::Action(
                    Action::ChooseOptionalCost(choice),
                )),
            };
            assert_eq!(
                flat_validate_semantic_policy_pair_v1(&candidate),
                Ok(()),
                "{choice:?} should pair with the direct ChooseOptionalCost action"
            );
        }

        // A mismatched direct-action choice must still fail closed.
        let mismatched = CorePolicyActionCandidateV1 {
            semantic: ActionSemanticV1::ChooseOptionalCostWhich {
                actor: PlayerSeatV1::P0,
                choice: OptionalCostChoice::Decline,
            },
            policy_action: PolicyActionV5::Surface(SurfaceAction::Action(
                Action::ChooseOptionalCost(OptionalCostChoice::ReturnPermanent),
            )),
        };
        assert_eq!(
            flat_validate_semantic_policy_pair_v1(&mismatched),
            Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation)
        );

        // Discard/SacrificeLand still only pair through the staged action,
        // never through the direct one-shot bypass.
        for choice in [
            OptionalCostChoice::Discard,
            OptionalCostChoice::SacrificeLand,
        ] {
            let staged_only = CorePolicyActionCandidateV1 {
                semantic: ActionSemanticV1::ChooseOptionalCostWhich {
                    actor: PlayerSeatV1::P0,
                    choice,
                },
                policy_action: PolicyActionV5::Surface(SurfaceAction::Action(
                    Action::ChooseOptionalCost(choice),
                )),
            };
            assert_eq!(
                flat_validate_semantic_policy_pair_v1(&staged_only),
                Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation)
            );
        }
    }

    // Final-review fix round item 1 (Critical): Glint Hawk's ETB (Task 7)
    // produces a real `Decision::ChooseOptionalCost` with
    // `return_permanent_payable: true` and the other two flags false. Task
    // 12 taught `flat_validate_semantic_policy_pair_v1` (the test just
    // above) to accept the resulting `ChooseOptionalCostWhich` candidates,
    // but the sibling `flat_validate_origin_decision_v1` was not updated:
    // its `ChooseOptionalCost` arm still required `ChooseOptionalCostUse`
    // whenever `(discard_payable, sacrifice_payable) == (false, false)`,
    // which is also what Glint Hawk's ETB reports. AffinityV2 registers
    // three Glint Hawks, so this decision must flat-encode on the live
    // `flat_build_action_cache_v2` path (contract mode V2, the mode this
    // wave's own deck/search harnesses always use) or a registered deck has
    // a decision the training serializer cannot represent.
    #[test]
    fn glint_hawk_return_permanent_optional_cost_encodes_in_flat_action_contract_v2() {
        let mut state = GameState::new_from_libraries(&[], &[], card_name, 82_122);
        let source_card = card_id_by_name("Glint Hawk").unwrap();
        let source = state.objects.push(GameObject {
            card_def: source_card,
            name: "Glint Hawk".to_string(),
            owner: PlayerId::P0,
            controller: PlayerId::P0,
            zone: Zone::Battlefield,
            tapped: false,
            summoning_sick: false,
            damage: 0,
            counters: Counters::default(),
            attachments: Vec::new(),
            v4: ObjectStateV4::from_card_def(source_card),
            spell_copy_origin: None,
            plotted_turn: None,
            zone_change_count: 0,
        });
        state.players[PlayerId::P0.index()].battlefield.push(source);
        // The artifact Glint Hawk can return, exactly as the Task 7
        // integration test sets up before the ETB decision (see
        // `glint_hawk_is_sacrificed_unless_an_artifact_is_returned` in
        // mtg-kernel/tests/pauper_meta_w1_creatures.rs).
        add_battlefield_object(&mut state, PlayerId::P0, "Ichor Wellspring");
        state.engine.pending_optional_cost = Some(PendingOptionalCost {
            player: PlayerId::P0,
            source,
            discard: 0,
            sacrifice_lands: 0,
            return_permanent_filter: Some(crate::card_def::PermanentFilterDef::Artifact),
            discard_payable: false,
            sacrifice_payable: false,
            return_permanent_payable: true,
            then: EffectOp::Sequence(Vec::new()),
            otherwise: Some(EffectOp::Sacrifice {
                object: crate::effect::ObjectRef::ThisSource,
            }),
            spell_resume: None,
        });
        assert!(state.stack.is_empty());

        let mut session = FastActorSessionV1::reset_with_limits(82_122, 41_122, 256, 32_768);
        session.state = state;
        session.surface = PolicySurfaceV5::new();
        session.environment_revision = 0;
        session.policy_step_count = 0;
        session.physical_decision_count = 0;
        session.current = None;
        session.flat_action_cache_spare = None;
        session.flat_action_cache_spare_v2 = None;
        session.terminal = None;
        session.flat_action_contract_mode = FlatActionContractModeV1::V2;
        session.advance_to_decision_or_terminal();

        let current = session.current.as_ref().expect(
            "Glint Hawk's return-permanent ChooseOptionalCost must surface as a live \
             decision, not a terminal",
        );
        assert!(
            matches!(
                &current.origin_decision,
                PolicyDecisionV5::Surface(SurfaceDecision::Decision(
                    Decision::ChooseOptionalCost {
                        return_permanent_payable: true,
                        ..
                    }
                ))
            ),
            "expected Glint Hawk's return-permanent ChooseOptionalCost, got {:?}",
            current.origin_decision
        );
        assert_eq!(
            current.flat_action_cache_error_v2, None,
            "flat_build_action_cache_v2 (contract mode V2) must accept Glint Hawk's \
             return-permanent optional-cost decision"
        );
        let cache = current
            .flat_action_cache_v2
            .as_ref()
            .expect("the V2 action cache must be built for the return and decline actions");
        assert_eq!(cache.actions.len(), 2, "Decline and ReturnPermanent");
        assert!(
            cache
                .actions
                .iter()
                .all(|action| action.kind == FlatActionKindV1::ChooseOptionalCostWhich),
            "both actions must encode as the direct ChooseOptionalCostWhich kind"
        );
    }

    /// Records a real unsupported state, not successful frozen-policy support.
    /// The Map ability is legal after its token ceases to exist, but the V2
    /// action source contract requires a live zone member at this boundary.
    #[test]
    fn flat_v2_rejects_valid_map_explore_after_source_token_ceases() {
        let nonland = card_id_by_name("Fanatical Offering").unwrap();
        let mut state = GameState::new_from_libraries(&[nonland], &[], card_name, 82_147);
        state.step = Step::Main1;
        state.active_player = PlayerId::P0;
        state.priority_player = PlayerId::P0;
        let map = add_battlefield_object(&mut state, PlayerId::P0, "Map Token");
        let creature = add_battlefield_object(&mut state, PlayerId::P0, "Voldaren Epicure");
        state.players[0].mana_pool[crate::mana::ManaColor::B.pool_index()] = 1;
        crate::engine::step(&mut state, crate::engine::Action::ActivateAbility(map, 0)).unwrap();
        assert!(matches!(
            crate::engine::advance_until_decision(&mut state),
            Decision::ChooseTargets { .. }
        ));
        crate::engine::step(
            &mut state,
            crate::engine::Action::ChooseTarget(crate::state::Target::Object(creature)),
        )
        .unwrap();
        let mut reached_choice = false;
        for _ in 0..16 {
            match crate::engine::advance_until_decision(&mut state) {
                Decision::CastSpellOrPass { .. } => {
                    crate::engine::step(&mut state, crate::engine::Action::Pass).unwrap();
                }
                Decision::ChooseEffectOption {
                    player,
                    source,
                    option_count: 2,
                    ..
                } => {
                    assert_eq!(player, PlayerId::P0);
                    assert_eq!(source, map);
                    reached_choice = true;
                    break;
                }
                _ => panic!("Map must reach the nonland Explore choice"),
            }
        }
        assert!(reached_choice);
        let pending = state.engine.pending_effect.as_ref().unwrap();
        assert!(matches!(
            pending.choice,
            Some(crate::effect::PendingEffectChoice::ChooseOption {
                purpose: crate::effect::EffectOptionChoicePurpose::ExploreNonlandTop { .. },
                ..
            })
        ));
        assert_eq!(state.objects.get(map).card_def, 147);
        assert!(state.objects.get(map).v4.is_token);
        assert_eq!(state.objects.get(map).zone, Zone::Graveyard);
        assert!(!state.players[0].graveyard.contains(&map));
        assert_eq!(state.objects.get(creature).counters.plus1_plus1, 1);

        // The rules engine can apply both legal choices. Flat inference must
        // continue rejecting the unsupported source instead of inventing a row.
        for option in 0..2 {
            let mut engine_only = state.clone();
            crate::engine::step(
                &mut engine_only,
                crate::engine::Action::ChooseEffectOption(option),
            )
            .unwrap();
        }
        let mut session = FastActorSessionV1::reset_with_decks_and_limits_flat_action_v2(
            82_147,
            82_147,
            256,
            32_768,
            ["Affinity".into(), "Affinity".into()],
        )
        .unwrap();
        session.state = state;
        session.surface = PolicySurfaceV5::new();
        session.environment_revision = 0;
        session.policy_step_count = 0;
        session.physical_decision_count = 0;
        session.current = None;
        session.flat_action_cache_spare_v2 = None;
        session.terminal = None;
        session.advance_to_decision_or_terminal();
        let decision = flat_current_decision(&session);
        assert_eq!(decision.legal_action_count, 2);
        let mut actions = [FlatActionCoreV1::default(); 2];
        let mut refs = [FlatActionRefV2::default(); 2];
        let mut objects = [FlatActionObjectV2::default(); 1];
        assert_eq!(
            session.encode_current_flat_action_slice_v2(
                decision,
                &mut FlatActionDecisionSliceBuffersV2 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            ),
            Err(FlatActionDecisionSliceErrorV1::InvalidActionReference)
        );
    }

    fn attacker_state(count: usize) -> GameState {
        let mut state = GameState::new_from_libraries(&[], &[], card_name, 91);
        state.step = Step::DeclareAttackers;
        state.active_player = PlayerId::P0;
        state.priority_player = PlayerId::P0;
        state.engine.combat.attackers_declared = false;
        let card_def = card_id_by_name("Voldaren Epicure").unwrap();
        for _ in 0..count {
            let id = state.objects.push(GameObject {
                card_def,
                name: "Voldaren Epicure".to_string(),
                owner: PlayerId::P0,
                controller: PlayerId::P0,
                zone: Zone::Battlefield,
                tapped: false,
                summoning_sick: false,
                damage: 0,
                counters: Counters::default(),
                attachments: Vec::new(),
                v4: ObjectStateV4::from_card_def(card_def),
                spell_copy_origin: None,
                plotted_turn: None,
                zone_change_count: 0,
            });
            state.players[0].battlefield.push(id);
        }
        state
    }

    /// Sources of this game's committed combat damage to a player, in
    /// commit order. The combat record is cleared as the end of combat step
    /// ends (511.3), so a test whose commit auto-advanced past combat reads
    /// what its declarations did from the permanent event history instead.
    fn combat_damage_to_player_sources(state: &GameState) -> Vec<crate::ids::ObjectId> {
        state
            .engine
            .event_history
            .iter()
            .filter_map(|event| match event {
                crate::event::CommittedEvent::CombatDamageToPlayer { source, .. } => Some(*source),
                _ => None,
            })
            .collect()
    }

    /// Sources of the committed damage dealt to one creature, in commit
    /// order (in these combat-only fixtures, exactly its combat opponents).
    fn damage_sources_to(
        state: &GameState,
        target: crate::ids::ObjectId,
    ) -> Vec<crate::ids::ObjectId> {
        state
            .engine
            .event_history
            .iter()
            .filter_map(|event| match event {
                crate::event::CommittedEvent::Damage {
                    source,
                    target: crate::state::Target::Object(id),
                    amount,
                } if *id == target && *amount > 0 => Some(*source),
                _ => None,
            })
            .collect()
    }

    fn blocker_state(count: usize) -> GameState {
        let mut state = attacker_state(1);
        let attacker = state.players[0].battlefield[0];
        state.step = Step::DeclareBlockers;
        state.priority_player = PlayerId::P1;
        state.engine.combat.attackers_declared = true;
        state.engine.combat.attackers = vec![attacker];
        state.engine.combat.blockers_declared = false;
        let card_def = card_id_by_name("Voldaren Epicure").unwrap();
        for _ in 0..count {
            let id = state.objects.push(GameObject {
                card_def,
                name: "Voldaren Epicure".to_string(),
                owner: PlayerId::P1,
                controller: PlayerId::P1,
                zone: Zone::Battlefield,
                tapped: false,
                summoning_sick: false,
                damage: 0,
                counters: Counters::default(),
                attachments: Vec::new(),
                v4: ObjectStateV4::from_card_def(card_def),
                spell_copy_origin: None,
                plotted_turn: None,
                zone_change_count: 0,
            });
            state.players[1].battlefield.push(id);
        }
        state
    }

    fn add_battlefield_object(
        state: &mut GameState,
        player: PlayerId,
        name: &str,
    ) -> crate::ids::ObjectId {
        let card_def = card_id_by_name(name).unwrap();
        let id = state.objects.push(GameObject {
            card_def,
            name: name.to_string(),
            owner: player,
            controller: player,
            zone: Zone::Battlefield,
            tapped: false,
            summoning_sick: false,
            damage: 0,
            counters: Counters::default(),
            attachments: Vec::new(),
            v4: ObjectStateV4::from_card_def(card_def),
            spell_copy_origin: None,
            plotted_turn: None,
            zone_change_count: 0,
        });
        state.players[player.index()].battlefield.push(id);
        id
    }

    fn attacker_session(
        count: usize,
        max_physical_decisions: u64,
        max_policy_steps: u64,
    ) -> RlEpisodeSessionV1 {
        let mut session =
            RlEpisodeSessionV1::reset_with_limits(23, 91, max_physical_decisions, max_policy_steps);
        session.state = attacker_state(count);
        session.surface = PolicySurfaceV5::new();
        session.environment_revision = 0;
        session.policy_step_count = 0;
        session.physical_decision_count = 0;
        session.current = None;
        session.terminal = None;
        session.advance_to_decision_or_terminal();
        session
    }

    fn fast_attacker_session(
        count: usize,
        max_physical_decisions: u64,
        max_policy_steps: u64,
    ) -> FastActorSessionV1 {
        let mut session =
            FastActorSessionV1::reset_with_limits(23, 91, max_physical_decisions, max_policy_steps);
        session.state = attacker_state(count);
        session.surface = PolicySurfaceV5::new();
        session.environment_revision = 0;
        session.policy_step_count = 0;
        session.physical_decision_count = 0;
        session.current = None;
        session.terminal = None;
        session.advance_to_decision_or_terminal();
        session
    }

    fn fast_blocker_session(
        count: usize,
        max_physical_decisions: u64,
        max_policy_steps: u64,
    ) -> FastActorSessionV1 {
        let mut session =
            FastActorSessionV1::reset_with_limits(23, 91, max_physical_decisions, max_policy_steps);
        session.state = blocker_state(count);
        session.surface = PolicySurfaceV5::new();
        session.environment_revision = 0;
        session.policy_step_count = 0;
        session.physical_decision_count = 0;
        session.current = None;
        session.terminal = None;
        session.advance_to_decision_or_terminal();
        session
    }

    fn fast_actor_audit_bytes(session: &FastActorSessionV1) -> Vec<u8> {
        serde_json::to_vec(&(
            (
                &session.deck_ids,
                session.deck_hashes,
                session.episode_id,
                session.max_physical_decisions,
                session.max_policy_steps,
            ),
            (
                &session.state,
                session.surface.harness_public_context(),
                session.surface.privileged_scan_context().unwrap(),
            ),
            (
                session.environment_revision,
                session.policy_step_count,
                session.physical_decision_count,
                session.privileged_core_environment_hash(),
                format!("{:?}", session.current_response()),
                format!(
                    "{:?}",
                    session
                        .current
                        .as_ref()
                        .map(|decision| &decision.candidates)
                ),
                &session.terminal,
            ),
        ))
        .unwrap()
    }

    fn assert_fast_actor_rejection_is_byte_atomic(
        session: &mut FastActorSessionV1,
        expected_code: RlSessionErrorCode,
        request: impl FnOnce(&mut FastActorSessionV1) -> Result<FastActorResponseV1, RlSessionError>,
    ) {
        let before = fast_actor_audit_bytes(session);
        let error = request(session).unwrap_err();
        assert_eq!(error.code, expected_code);
        assert_eq!(
            fast_actor_audit_bytes(session),
            before,
            "rejected fast-actor input mutated the audit snapshot"
        );
    }

    fn action_at(response: &RlSessionResponseV1, action_index: usize) -> (u64, u32, String) {
        let RlSessionResponseV1::Decision(decision) = response else {
            panic!("expected decision");
        };
        let action = &decision.legal_actions[action_index];
        (
            decision.step,
            action.selected_index,
            action.stable_id.clone(),
        )
    }

    fn first_action(response: &RlSessionResponseV1) -> (u64, u32, String) {
        action_at(response, 0)
    }

    #[test]
    fn policy_cap_preflights_the_whole_combat_group_and_exact_fit_admits_it() {
        let below_group = attacker_session(3, 8, 2);
        assert_eq!(below_group.policy_step_count(), 0);
        assert_eq!(below_group.physical_decision_count(), 0);
        assert!(below_group.current.is_none());
        assert!(!below_group.surface.scan_active());
        let RlSessionResponseV1::Terminal(terminal) = below_group.current_response() else {
            panic!("policy cap below the group must truncate before exposing it");
        };
        assert_eq!(terminal.policy_step_count, 0);
        assert_eq!(terminal.physical_decision_count, 0);
        assert_eq!(terminal.terminal_code, TerminalSafeCodeV2::DecisionCap);
        assert_eq!(terminal.terminal_reason, "policy_step_cap_reached:2");

        let mut exact_fit = attacker_session(3, 8, 3);
        assert!(exact_fit.surface.scan_active());
        for expected_substep in 0..3 {
            let revision_before = exact_fit.environment_revision;
            let response = exact_fit.current_response();
            let RlSessionResponseV1::Decision(decision) = &response else {
                panic!("exact-fit cap must admit every combat substep");
            };
            assert_eq!(decision.step, u64::from(expected_substep));
            assert_eq!(decision.physical_decision_id, 0);
            assert_eq!(decision.substep_index, expected_substep);
            assert_eq!(decision.substep_count, 3);
            assert_eq!(decision.legal_actions.len(), 2);
            let (step, index, id) = first_action(&response);
            exact_fit.step(23, step, index, &id).unwrap();
            assert_eq!(
                exact_fit.environment_revision,
                revision_before + 1,
                "every successful policy step advances exactly one owned revision"
            );
            if let Some(current) = &exact_fit.current {
                assert_eq!(current.environment_revision, exact_fit.environment_revision);
                assert_eq!(current.bound_policy_step_count, exact_fit.policy_step_count);
                assert_eq!(
                    current.bound_physical_decision_count,
                    exact_fit.physical_decision_count
                );
            }
        }
        assert_eq!(exact_fit.policy_step_count(), 3);
        assert_eq!(exact_fit.physical_decision_count(), 1);
        assert!(!exact_fit.surface.scan_active());
        let RlSessionResponseV1::Terminal(terminal) = exact_fit.current_response() else {
            panic!("the empty-library combat fixture must terminate after the admitted group");
        };
        assert_eq!(terminal.policy_step_count, 3);
        assert_eq!(terminal.physical_decision_count, 1);
        assert_eq!(terminal.terminal_code, TerminalSafeCodeV2::NaturalGameOver);
        assert_eq!(terminal.terminal_reason, "game_over");
    }

    #[test]
    fn mid_combat_snapshot_restores_binding_response_and_next_group_transition() {
        let mut session = attacker_session(3, 8, 8);
        let start = session.current_response();
        let RlSessionResponseV1::Decision(start_decision) = &start else {
            panic!("expected first attacker inclusion");
        };
        assert_eq!(start_decision.physical_decision_id, 0);
        assert_eq!(start_decision.substep_index, 0);
        assert_eq!(start_decision.substep_count, 3);
        let (step, index, id) = action_at(&start, 1);
        session.step(23, step, index, &id).unwrap();

        let snapshot = session.snapshot_v5();
        let revision_before = session.environment_revision;
        let response_before = serde_json::to_vec(&session.current_response()).unwrap();
        let environment_before = session.privileged_environment_hash();
        assert_eq!(session.policy_step_count(), 1);
        assert_eq!(session.physical_decision_count(), 0);
        let RlSessionResponseV1::Decision(mid_decision) = session.current_response() else {
            panic!("snapshot must be mid-combat");
        };
        assert_eq!(mid_decision.step, 1);
        assert_eq!(mid_decision.physical_decision_id, 0);
        assert_eq!(mid_decision.substep_index, 1);
        assert_eq!(mid_decision.substep_count, 3);
        let (step, index, id) = first_action(&RlSessionResponseV1::Decision(mid_decision));

        let advanced = session.step(23, step, index, &id).unwrap();
        let advanced_bytes = serde_json::to_vec(&advanced).unwrap();
        let advanced_environment = session.privileged_environment_hash();
        assert_eq!(session.environment_revision, revision_before + 1);
        let RlSessionResponseV1::Decision(advanced_decision) = &advanced else {
            panic!("second answer must advance within the same combat group");
        };
        assert_eq!(advanced_decision.step, 2);
        assert_eq!(advanced_decision.physical_decision_id, 0);
        assert_eq!(advanced_decision.substep_index, 2);
        assert_eq!(advanced_decision.substep_count, 3);
        assert_ne!(advanced_environment, environment_before);

        session.restore_v5(&snapshot);
        assert_eq!(session.environment_revision, revision_before);
        assert_eq!(
            serde_json::to_vec(&session.current_response()).unwrap(),
            response_before
        );
        assert_eq!(session.privileged_environment_hash(), environment_before);
        assert_eq!(session.policy_step_count(), 1);
        assert_eq!(session.physical_decision_count(), 0);
        assert!(session.surface.scan_active());

        let replayed = session.step(23, step, index, &id).unwrap();
        assert_eq!(serde_json::to_vec(&replayed).unwrap(), advanced_bytes);
        assert_eq!(session.privileged_environment_hash(), advanced_environment);
    }

    #[test]
    fn session_snapshot_restore_reproduces_response_hash_and_next_transition() {
        let mut session = RlEpisodeSessionV1::reset(17, 991, 64);
        let snapshot = session.snapshot_v5();
        let response_before = serde_json::to_vec(&session.current_response()).unwrap();
        let environment_before = session.privileged_environment_hash();
        let (step, index, id) = first_action(&session.current_response());

        let first_result =
            serde_json::to_vec(&session.step(17, step, index, &id).unwrap()).unwrap();
        assert_ne!(session.privileged_environment_hash(), environment_before);

        session.restore_v5(&snapshot);
        assert_eq!(
            serde_json::to_vec(&session.current_response()).unwrap(),
            response_before
        );
        assert_eq!(session.privileged_environment_hash(), environment_before);
        assert_eq!(
            serde_json::to_vec(&session.step(17, step, index, &id).unwrap()).unwrap(),
            first_result
        );
    }

    #[test]
    fn privileged_exact_audit_detects_private_state_surface_and_counter_drift_then_restores() {
        let mut session = RlEpisodeSessionV1::reset(5, 1234, 64);
        let snapshot = session.snapshot_v5();
        let exact = session.privileged_environment_hash();

        session.state.players[0].life -= 1;
        assert_ne!(session.privileged_environment_hash(), exact);

        session.restore_v5(&snapshot);
        session.policy_step_count += 1;
        assert_ne!(session.privileged_environment_hash(), exact);

        session.restore_v5(&snapshot);
        session.surface.reset_harness_context_for_test();
        assert_ne!(session.privileged_environment_hash(), exact);

        session.restore_v5(&snapshot);
        assert_eq!(session.privileged_environment_hash(), exact);
    }

    #[test]
    fn owned_revision_and_counter_poisoning_precede_invalid_selection_then_restore() {
        let mut session = RlEpisodeSessionV1::reset(5, 1234, 64);
        let snapshot = session.snapshot_v5();
        let (step, index, id) = first_action(&session.current_response());

        session.current.as_mut().unwrap().environment_revision += 1;
        let err = session
            .step(5, step, u32::MAX, "unknown-action")
            .unwrap_err();
        assert_eq!(err.code, RlSessionErrorCode::StaleEnvironmentBinding);
        assert_eq!(
            err.message,
            "active decision no longer matches its owned environment binding"
        );
        assert!(!err.message.contains("0x"));

        session.restore_v5(&snapshot);
        session.policy_step_count += 1;
        let err = session
            .step(5, step + 1, u32::MAX, "unknown-action")
            .unwrap_err();
        assert_eq!(err.code, RlSessionErrorCode::StaleEnvironmentBinding);

        session.restore_v5(&snapshot);
        session.physical_decision_count += 1;
        let err = session
            .step(5, step, u32::MAX, "unknown-action")
            .unwrap_err();
        assert_eq!(err.code, RlSessionErrorCode::StaleEnvironmentBinding);

        session.restore_v5(&snapshot);
        assert!(session.step(5, step, index, &id).is_ok());
    }

    #[test]
    fn owned_revision_overflow_fails_before_selection_and_is_nonmutating() {
        let mut session = RlEpisodeSessionV1::reset(5, 1234, 64);
        session.environment_revision = u64::MAX;
        session.current.as_mut().unwrap().environment_revision = u64::MAX;
        let response_before = serde_json::to_vec(&session.current_response()).unwrap();
        let state_before = session.state.clone();
        let harness_before = session.surface.harness_public_context();
        let scan_before = session.surface.privileged_scan_context().unwrap();

        let err = session
            .step(5, session.policy_step_count, u32::MAX, "unknown-action")
            .unwrap_err();
        assert_eq!(err.code, RlSessionErrorCode::StaleEnvironmentBinding);
        assert_eq!(err.message, "owned environment revision exhausted");
        assert_eq!(session.environment_revision, u64::MAX);
        assert_eq!(session.policy_step_count, 0);
        assert_eq!(session.physical_decision_count, 0);
        assert_eq!(session.state, state_before);
        assert_eq!(session.surface.harness_public_context(), harness_before);
        assert_eq!(
            session.surface.privileged_scan_context().unwrap(),
            scan_before
        );
        assert_eq!(
            serde_json::to_vec(&session.current_response()).unwrap(),
            response_before
        );
    }

    #[test]
    fn owned_reset_and_combat_steps_compute_no_exact_hashes_but_audit_remains_available() {
        reset_test_exact_environment_hash_calls();
        reset_test_exact_surface_hash_calls();

        let mut session = attacker_session(3, 8, 8);
        assert_eq!(test_exact_environment_hash_calls(), 0);
        assert_eq!(test_exact_surface_hash_calls(), 0);

        for _ in 0..3 {
            let response = session.current_response();
            let (step, index, id) = first_action(&response);
            session.step(23, step, index, &id).unwrap();
        }
        assert_eq!(test_exact_environment_hash_calls(), 0);
        assert_eq!(
            test_exact_surface_hash_calls(),
            0,
            "owned combat scans must never enter the standalone exact-hash path"
        );

        let _ = session.privileged_environment_hash();
        assert_eq!(test_exact_environment_hash_calls(), 1);
        assert_eq!(test_exact_surface_hash_calls(), 0);
    }

    #[test]
    fn failed_final_owned_combat_commit_does_not_advance_revision_or_counters() {
        let mut session = attacker_session(1, 8, 8);
        let snapshot = session.snapshot_v5();
        let response = session.current_response();
        let (step, include_index, include_id) = action_at(&response, 1);

        session.state.players[0].battlefield.clear();
        let tampered_state = session.state.clone();
        let response_before = serde_json::to_vec(&session.current_response()).unwrap();
        let revision_before = session.environment_revision;
        let error = session
            .step(23, step, include_index, &include_id)
            .unwrap_err();
        assert_eq!(error.code, RlSessionErrorCode::StaleEnvironmentBinding);
        assert_eq!(session.environment_revision, revision_before);
        assert_eq!(session.policy_step_count, 0);
        assert_eq!(session.physical_decision_count, 0);
        assert_eq!(session.state, tampered_state);
        assert_eq!(
            serde_json::to_vec(&session.current_response()).unwrap(),
            response_before
        );

        session.restore_v5(&snapshot);
        assert!(session.step(23, step, include_index, &include_id).is_ok());
    }

    /// The session error for a refused apply names the refusal instead of
    /// only the fixed binding text.
    #[test]
    fn refused_apply_carries_the_surface_refusal_text() {
        let mut session = attacker_session(1, 8, 8);
        let response = session.current_response();
        let (step, include_index, include_id) = action_at(&response, 1);
        session.state.players[0].battlefield.clear();
        let error = session
            .step(23, step, include_index, &include_id)
            .unwrap_err();
        assert_eq!(error.code, RlSessionErrorCode::StaleEnvironmentBinding);
        assert_eq!(
            error.message,
            "selected action no longer matches the active policy environment: \
             one or more declared attackers is not an eligible attacker"
        );
    }

    fn session_from_state(state: GameState) -> RlEpisodeSessionV1 {
        let mut session = RlEpisodeSessionV1::reset_with_limits(23, 91, 8, 8);
        session.state = state;
        session.surface = PolicySurfaceV5::new();
        session.environment_revision = 0;
        session.policy_step_count = 0;
        session.physical_decision_count = 0;
        session.current = None;
        session.terminal = None;
        session.advance_to_decision_or_terminal();
        session
    }

    #[cfg(feature = "eternal-fixtures")]
    #[test]
    fn limited_cast_mode_accepts_finished_optional_targets() {
        use crate::engine::CastMode;
        use crate::event::{propose_and_commit, ProposedEvent};
        use crate::mana::ManaColor;
        use crate::surface_v2::PriorityModeV1;

        fn choose(
            session: &mut RlEpisodeSessionV1,
            matches_action: impl Fn(&ActionSemanticV1) -> bool,
        ) {
            let RlSessionResponseV1::Decision(decision) = session.current_response() else {
                panic!("expected a Limited decision");
            };
            let action = decision
                .legal_actions
                .iter()
                .find(|action| matches_action(&action.semantic))
                .expect("expected action in the Limited menu");
            session
                .step(
                    decision.episode_id,
                    decision.step,
                    action.selected_index,
                    &action.stable_id,
                )
                .unwrap();
        }

        let forest = card_id_by_name("Forest").unwrap();
        let force = card_id_by_name("Force of Vigor").unwrap();
        let elves = card_id_by_name("Llanowar Elves").unwrap();
        let mut deck = [forest; 40];
        deck[..2].copy_from_slice(&[force, elves]);
        let mut session = RlEpisodeSessionV1::reset_with_custom_decks_v1(
            7,
            123,
            8192,
            16384,
            ["custom-test-p0".into(), "custom-test-p1".into()],
            [&deck, &[forest; 40]],
            PriorityModeV1::EngineWindowsV1,
            true,
        )
        .unwrap();
        session.state.step = Step::Main1;
        session.state.active_player = PlayerId::P1;
        session.state.priority_player = PlayerId::P0;
        session.state.players[0].mana_pool[ManaColor::G.pool_index()] = 4;
        let [spell, pitch] = [force, elves].map(|card_def| {
            let player = &session.state.players[0];
            let object = player
                .hand
                .iter()
                .chain(&player.library)
                .copied()
                .find(|&id| session.state.objects.get(id).card_def == card_def)
                .unwrap();
            if session.state.objects.get(object).zone != Zone::Hand {
                propose_and_commit(
                    &mut session.state,
                    ProposedEvent::zone_change(object, Zone::Hand),
                );
            }
            object
        });
        let ring = add_battlefield_object(&mut session.state, PlayerId::P1, "Sol Ring");
        add_battlefield_object(&mut session.state, PlayerId::P1, "Choke");
        session.current = None;
        session.terminal = None;
        session.advance_to_decision_or_terminal();
        choose(&mut session, |action| {
            matches!(action, ActionSemanticV1::CastSpell { source, .. }
                if flat_ref_matches_object_v1(source, spell))
        });

        let targeting = session.snapshot_v5();
        for selected_count in [0, 1] {
            session.restore_v5(&targeting);
            let mut targets = Vec::new();
            if selected_count == 1 {
                targets.push(Target::Object(ring));
                choose(&mut session, |action| {
                    matches!(action, ActionSemanticV1::ChooseTarget { target, .. }
                        if flat_target_matches_v1(target, Target::Object(ring)))
                });
            }
            choose(&mut session, |action| {
                matches!(action, ActionSemanticV1::FinishTargetSelection { selected_count: count, .. }
                    if *count == selected_count)
            });
            let payment = session.snapshot_v5();
            for mode in [CastMode::Normal, CastMode::Alternative] {
                session.restore_v5(&payment);
                choose(&mut session, |action| {
                    matches!(action, ActionSemanticV1::ChooseCastMode { mode: offered, .. }
                        if *offered == mode)
                });
                if mode == CastMode::Alternative {
                    assert_eq!(session.state.objects.get(pitch).zone, Zone::Exile);
                    assert_eq!(
                        session.state.players[0].mana_pool[ManaColor::G.pool_index()],
                        4
                    );
                } else {
                    assert_eq!(session.state.players[0].mana_pool, [0; 6]);
                    assert_eq!(session.state.objects.get(pitch).zone, Zone::Hand);
                }
                assert_eq!(session.state.objects.get(spell).zone, Zone::Stack);
                assert_eq!(session.state.stack.last().unwrap().targets, targets);
            }
        }
    }

    #[cfg(feature = "eternal-fixtures")]
    #[test]
    fn limited_miracle_reveal_suspends_a_resolving_draw_then_discard() {
        fn choose(
            session: &mut RlEpisodeSessionV1,
            accept: impl Fn(&ActionSemanticV1) -> bool,
        ) -> RlSessionResponseV1 {
            let RlSessionResponseV1::Decision(decision) = session.current_response() else {
                panic!("expected a Limited decision");
            };
            let action = decision
                .legal_actions
                .iter()
                .find(|action| accept(&action.semantic))
                .unwrap_or_else(|| {
                    panic!(
                        "test action missing from step {}: {:?}",
                        decision.step, decision.legal_actions
                    )
                });
            session
                .step(
                    decision.episode_id,
                    decision.step,
                    action.selected_index,
                    &action.stable_id,
                )
                .unwrap()
        }

        let island = card_id_by_name("Island").unwrap();
        let mut session = RlEpisodeSessionV1::reset_with_custom_decks_v1(
            7,
            123,
            100,
            100,
            ["miracle-p0".into(), "miracle-p1".into()],
            [&[island; 40], &[island; 40]],
            crate::surface_v2::PriorityModeV1::EngineWindowsV1,
            true,
        )
        .unwrap();
        let state = &mut session.state;
        state.step = Step::Main1;
        state.active_player = PlayerId::P0;
        state.priority_player = PlayerId::P0;
        state.players[1].draws_this_turn = 0;
        state.players[1].mana_pool[crate::mana::ManaColor::B.pool_index()] = 2;
        let dack = add_battlefield_object(state, PlayerId::P0, "Dack Fayden");
        crate::planeswalker_v1::after_zone_change(state, dack, None);
        let second = state.players[1].library[0];
        let miracle = add_battlefield_object(state, PlayerId::P1, "Metamorphosis Fanatic");
        assert_eq!(state.players[1].battlefield.pop(), Some(miracle));
        state.objects.get_mut(miracle).zone = Zone::Library;
        state.players[1].library.insert(0, miracle);
        session.current = None;
        session.advance_to_decision_or_terminal();

        choose(&mut session, |action| {
            matches!(action, ActionSemanticV1::ActivateAbility { source, ability_index: 0, .. }
                if source.arena_id == dack.0)
        });
        choose(&mut session, |action| {
            matches!(
                action,
                ActionSemanticV1::ChooseTarget {
                    target: crate::rl::TargetRefV1::Player {
                        player: crate::rl::PlayerSeatV1::P1
                    },
                    ..
                }
            )
        });
        for _ in 0..2 {
            choose(&mut session, |action| {
                matches!(action, ActionSemanticV1::Pass { .. })
            });
        }

        let decision = session.current_response();
        let mut snapshot = session.snapshot_v5();
        let state_bytes = serde_json::to_vec(&session.state).unwrap();
        snapshot.0.state = serde_json::from_slice(&state_bytes).unwrap();
        let before_second_draw = session.state.players[1].library.first() == Some(&second);
        assert!(before_second_draw);
        assert!(session.state.engine.pending_discard.is_none());
        assert_eq!(session.state.players[1].draws_this_turn, 1);
        let mut refused = snapshot.0.state.clone();
        assert_eq!(
            crate::engine::step(&mut refused, crate::engine::Action::Pass).unwrap_err(),
            "only the active miracle reveal may be answered",
        );
        assert_eq!(serde_json::to_vec(&refused).unwrap(), state_bytes);

        let mut forged = snapshot.0.state.clone();
        let frames = &mut forged.engine.pending_effect.as_mut().unwrap().frames;
        let Some(crate::effect::EffectFrame::MiracleDrawRemainderV1 { path, .. }) =
            frames.last_mut()
        else {
            panic!("expected a bound first-draw remainder");
        };
        path[0] = 1; // Dack's discard leaf cannot authenticate a draw.
        assert!(crate::effect::validate_pending_effect_choice(&forged).is_err());
        assert!(matches!(
            crate::engine::advance_until_decision(&mut forged),
            crate::engine::Decision::Halted { .. }
        ));

        let mut forged_offer = snapshot.0.state.clone();
        let ordinary = forged_offer.players[1]
            .hand
            .iter()
            .copied()
            .find(|&card| card != miracle)
            .unwrap();
        forged_offer.eternal_v1.as_mut().unwrap().e5b.miracle_offers[0] =
            crate::state::ObjectLinkV4 {
                object: ordinary,
                zone_change_count: forged_offer.objects.get(ordinary).zone_change_count,
            };
        assert_eq!(
            crate::engine::step(
                &mut forged_offer.clone(),
                crate::engine::Action::ChooseEffectOption(0)
            )
            .unwrap_err(),
            "miracle offer lost its first-draw receipt",
        );
        assert!(matches!(
            crate::engine::advance_until_decision(&mut forged_offer),
            crate::engine::Decision::Halted { .. }
        ));

        // The same frame for a first draw this resolution did not stop at,
        // such as a declined draw-step miracle: its history has no marker.
        let is_marker = |event: &crate::event::CommittedEvent| {
            matches!(
                event,
                crate::event::CommittedEvent::MiracleDrawSuspendedV1 { .. }
            )
        };
        let mut earlier_draw = snapshot.0.state.clone();
        assert_eq!(
            earlier_draw
                .engine
                .event_history
                .iter()
                .filter(|event| is_marker(event))
                .count(),
            1
        );
        let unmarked: Vec<_> = earlier_draw
            .engine
            .event_history
            .iter()
            .filter(|event| !is_marker(event))
            .cloned()
            .collect();
        earlier_draw.engine.event_history = unmarked.into();
        assert!(crate::effect::validate_pending_effect_choice(&earlier_draw).is_err());
        assert!(matches!(
            crate::engine::advance_until_decision(&mut earlier_draw),
            crate::engine::Decision::Halted { .. }
        ));
        // A marker of another stack item does not bind this resolution.
        let mut other_item = snapshot.0.state.clone();
        let remarked: Vec<_> = other_item
            .engine
            .event_history
            .iter()
            .cloned()
            .map(|mut event| {
                if let crate::event::CommittedEvent::MiracleDrawSuspendedV1 {
                    stack_item_id, ..
                } = &mut event
                {
                    *stack_item_id = crate::ids::StackItemId(stack_item_id.0 + 1000);
                }
                event
            })
            .collect();
        other_item.engine.event_history = remarked.into();
        assert!(crate::effect::validate_pending_effect_choice(&other_item).is_err());

        let mut wrong_zone = snapshot.0.state.clone();
        let Some(crate::effect::EffectFrame::MiracleDrawRemainderV1 { drawn, .. }) = wrong_zone
            .engine
            .pending_effect
            .as_mut()
            .unwrap()
            .frames
            .last_mut()
        else {
            unreachable!()
        };
        drawn.expected_zone = Zone::Graveyard;
        assert!(crate::effect::validate_pending_effect_choice(&wrong_zone).is_err());

        let mut wrong_draw_count = snapshot.0.state.clone();
        wrong_draw_count.players[1].draws_this_turn = 2;
        assert!(crate::effect::validate_pending_effect_choice(&wrong_draw_count).is_err());

        let mut wrong_card = snapshot.0.state.clone();
        let Some(crate::effect::EffectFrame::MiracleDrawRemainderV1 { drawn, .. }) = wrong_card
            .engine
            .pending_effect
            .as_mut()
            .unwrap()
            .frames
            .last_mut()
        else {
            unreachable!()
        };
        drawn.object = ordinary;
        drawn.expected_zone_change_count = wrong_card.objects.get(ordinary).zone_change_count;
        assert!(crate::effect::validate_pending_effect_choice(&wrong_card).is_err());

        let mut wrong_tail = snapshot.0.state.clone();
        wrong_tail
            .engine
            .pending_effect
            .as_mut()
            .unwrap()
            .frames
            .remove(0);
        assert!(crate::effect::validate_pending_effect_choice(&wrong_tail).is_err());

        let mut overlapping_choice = snapshot.0.state.clone();
        overlapping_choice
            .engine
            .pending_effect
            .as_mut()
            .unwrap()
            .choice = Some(crate::effect::PendingEffectChoice::ChooseOption {
            player: PlayerId::P1,
            path: Vec::new(),
            options: Vec::new(),
            purpose: crate::effect::EffectOptionChoicePurpose::Generic,
        });
        assert!(crate::effect::validate_pending_effect_choice(&overlapping_choice).is_err());

        let mut overlapping_discard = snapshot.0.state.clone();
        overlapping_discard.engine.pending_discard = Some(crate::engine::PendingDiscard {
            player: PlayerId::P1,
            count: 1,
            resume: crate::engine::DiscardResume::None,
        });
        assert!(crate::effect::validate_pending_effect_choice(&overlapping_discard).is_err());

        // `step` refuses what `advance` refuses: a later live offer that is
        // not a first draw, even while the first offer is.
        let mut second_offer = snapshot.0.state.clone();
        second_offer
            .eternal_v1
            .as_mut()
            .unwrap()
            .e5b
            .miracle_offers
            .push(crate::state::ObjectLinkV4 {
                object: ordinary,
                zone_change_count: second_offer.objects.get(ordinary).zone_change_count,
            });
        assert_eq!(
            crate::engine::step(
                &mut second_offer.clone(),
                crate::engine::Action::ChooseEffectOption(0)
            )
            .unwrap_err(),
            "miracle offer lost its first-draw receipt",
        );
        assert!(matches!(
            crate::engine::advance_until_decision(&mut second_offer),
            crate::engine::Decision::Halted { .. }
        ));

        // A restored terminal discard this resolution never reached: Dack's
        // discard staged at the reveal, its second draw skipped, while the
        // draw's captures defer. Only the interpreter's receipt proves the
        // discard was reached.
        let mut skipped_draw = snapshot.0.state.clone();
        let original_hand: Vec<_> = skipped_draw.players[1]
            .hand
            .iter()
            .map(|&object| crate::effect::EffectObjectBinding {
                object,
                expected_zone: Zone::Hand,
                expected_zone_change_count: skipped_draw.objects.get(object).zone_change_count,
            })
            .collect();
        let pending = skipped_draw.engine.pending_effect.as_mut().unwrap();
        assert!(matches!(
            pending.frames.pop(),
            Some(crate::effect::EffectFrame::MiracleDrawRemainderV1 { .. })
        ));
        let Some(crate::effect::EffectFrame::Program {
            op: crate::effect::EffectOp::DiscardCards { count, .. },
            path,
        }) = pending.frames.last()
        else {
            panic!("Dack's discard leaf follows its draw");
        };
        let skipped_discard = crate::engine::PendingDiscard {
            player: PlayerId::P1,
            count: *count,
            resume: crate::engine::DiscardResume::FinishEffectContinuation {
                stack_item_id: pending.resolving_item.v4.stack_item_id,
                path: path.clone(),
                original_hand,
            },
        };
        skipped_draw.engine.pending_discard = Some(skipped_discard.clone());
        assert!(crate::eternal_vintage_e7b_v1::dredge::deferring_captures(
            &skipped_draw
        ));
        assert!(
            crate::effect::validate_resumable_discard(&skipped_draw, &skipped_discard).is_err()
        );

        // A spent remainder cannot be replayed. Narset, Parter of Veils
        // prevents the second draw, so P1 still has drawn only the miracle
        // card; the resumption marker records that the stop was spent.
        let mut prevented = snapshot.0.state.clone();
        let narset =
            add_battlefield_object(&mut prevented, PlayerId::P0, "Narset, Parter of Veils");
        crate::planeswalker_v1::after_zone_change(&mut prevented, narset, None);
        let stopped = prevented
            .engine
            .pending_effect
            .as_ref()
            .unwrap()
            .frames
            .clone();
        crate::engine::step(&mut prevented, crate::engine::Action::ChooseEffectOption(0)).unwrap();
        assert!(matches!(
            crate::engine::advance_until_decision(&mut prevented),
            crate::engine::Decision::Discard { .. }
        ));
        assert_eq!(prevented.players[1].draws_this_turn, 1);
        assert_eq!(prevented.players[1].library.first(), Some(&second));
        let mut replayed = prevented.clone();
        replayed.engine.pending_discard = None;
        replayed.engine.pending_effect.as_mut().unwrap().frames = stopped;
        assert!(crate::effect::validate_pending_effect_choice(&replayed).is_err());

        for option in [0, 1] {
            session.restore_v5(&snapshot);
            assert_eq!(session.current_response(), decision);
            choose(&mut session, |action| {
                matches!(action, ActionSemanticV1::ChooseEffectOption { source, option_index, .. }
                    if source.arena_id == miracle.0 && *option_index == option)
            });
            assert!(session.state.players[1].hand.contains(&second));
            assert_eq!(session.state.players[1].draws_this_turn, 2);
            assert_eq!(
                session
                    .state
                    .known_hand_cards(PlayerId::P0, PlayerId::P1)
                    .iter()
                    .any(|entry| entry.object == miracle),
                option == 1,
            );
            assert_eq!(session.state.stack.len(), 1);
            assert_eq!(session.state.stack[0].source, dack);
            // Dack's discard is its last instruction: it waits inside the
            // resolution only while the draw's captures are deferred.
            let mut terminal_without_capture = session.state.clone();
            let discard = terminal_without_capture
                .engine
                .pending_discard
                .clone()
                .expect("Dack's terminal discard waits inside its resolution");
            assert!(
                crate::effect::validate_resumable_discard(&terminal_without_capture, &discard)
                    .is_ok()
            );
            crate::eternal_vintage_e7b_v1::dredge::stop_deferring(&mut terminal_without_capture);
            assert!(
                crate::effect::validate_resumable_discard(&terminal_without_capture, &discard)
                    .is_err()
            );
            choose(&mut session, |action| {
                matches!(action, ActionSemanticV1::Discard { cards, .. }
                    if cards.iter().any(|card| card.arena_id == miracle.0))
            });
            assert_eq!(session.state.objects.get(miracle).zone, Zone::Hand);
            choose(&mut session, |action| {
                matches!(action, ActionSemanticV1::Discard { .. })
            });
            assert_eq!(session.state.objects.get(miracle).zone, Zone::Graveyard);
            assert_eq!(session.state.stack.len(), usize::from(option == 1));
            if option == 1 {
                assert_eq!(session.state.stack[0].source, miracle);
                for _ in 0..2 {
                    choose(&mut session, |action| {
                        matches!(action, ActionSemanticV1::Pass { .. })
                    });
                }
                let RlSessionResponseV1::Decision(after) = session.current_response() else {
                    panic!("expected priority after the miracle trigger");
                };
                assert!(after.legal_actions.iter().all(|action| {
                    !matches!(&action.semantic, ActionSemanticV1::ChooseEffectOption { source, .. }
                        if source.arena_id == miracle.0)
                }));
                assert_eq!(session.state.objects.get(miracle).zone, Zone::Graveyard);
            }
        }
    }

    #[cfg(feature = "limited-fdn-fixtures")]
    mod limited_trigger_order_tests {
        use super::*;
        use crate::event::{propose_and_commit, ProposedEvent};

        fn large_group(same_source: bool, max_policy_steps: u64) -> RlEpisodeSessionV1 {
            let island = card_id_by_name("Island").unwrap();
            let mut session = RlEpisodeSessionV1::reset_with_custom_decks_v1(
                7,
                123,
                8192,
                max_policy_steps,
                ["custom-test-p0".into(), "custom-test-p1".into()],
                [&[island; 40], &[island; 40]],
                crate::surface_v2::PriorityModeV1::EngineWindowsV1,
                true,
            )
            .unwrap();
            session.state.step = Step::Main1;
            session.state.active_player = PlayerId::P0;
            session.state.priority_player = PlayerId::P0;
            if same_source {
                add_battlefield_object(&mut session.state, PlayerId::P0, "Beast-Kin Ranger");
                let token = card_id_by_name("Faerie Token").unwrap();
                for _ in 0..9 {
                    propose_and_commit(
                        &mut session.state,
                        ProposedEvent::create_token(token, PlayerId::P0),
                    );
                }
            } else {
                for _ in 0..9 {
                    add_battlefield_object(&mut session.state, PlayerId::P0, "Homunculus Horde");
                }
                session.state.players[0].draws_this_turn = 0;
                for _ in 0..2 {
                    propose_and_commit(&mut session.state, ProposedEvent::draw(PlayerId::P0));
                }
            }
            let triggers = crate::trigger::collect_and_process(&mut session.state);
            assert_eq!(triggers.len(), 9);
            session.state.engine.pending_triggers.extend(triggers);
            session.surface = PolicySurfaceV5::new_with_priority_mode_v1(
                crate::surface_v2::PriorityModeV1::EngineWindowsV1,
                SuppressionAuditMode::Off,
            );
            session.current = None;
            session.terminal = None;
            session.advance_to_decision_or_terminal();
            session
        }

        fn choose(session: &mut RlEpisodeSessionV1, trigger_index: usize) {
            let RlSessionResponseV1::Decision(decision) = session.current_response() else {
                panic!("expected incremental trigger ordering");
            };
            let action = decision
                .legal_actions
                .iter()
                .find(|action| {
                    matches!(
                        action.semantic,
                        ActionSemanticV1::ChooseTriggerOrderNext { trigger_index: index, .. }
                            if index == trigger_index
                    )
                })
                .unwrap();
            session
                .step(
                    decision.episode_id,
                    decision.step,
                    action.selected_index,
                    &action.stable_id,
                )
                .unwrap();
        }

        #[test]
        fn limited_trigger_order_nine_choices_commit_once_in_selected_stack_order() {
            let mut session = large_group(false, 16384);
            let state_before = session.state.clone();
            let sources: Vec<_> = session
                .state
                .engine
                .pending_triggers
                .iter()
                .rev()
                .map(|trigger| trigger.source)
                .collect();
            for (position, index) in (0..9).rev().enumerate() {
                let RlSessionResponseV1::Decision(decision) = session.current_response() else {
                    panic!("expected trigger choice");
                };
                assert_eq!(decision.substep_index as usize, position);
                assert_eq!(decision.substep_count, 9);
                assert_eq!(decision.physical_decision_id, 0);
                assert_eq!(decision.legal_actions.len(), 9 - position);
                choose(&mut session, index);
                if position < 8 {
                    assert_eq!(session.state, state_before);
                    assert_eq!(session.physical_decision_count(), 0);
                }
            }
            assert_eq!(session.policy_step_count(), 9);
            assert_eq!(session.physical_decision_count(), 1);
            assert_eq!(
                session
                    .state
                    .stack
                    .iter()
                    .map(|item| item.source)
                    .collect::<Vec<_>>(),
                sources
            );
            assert!(session.state.engine.pending_triggers.is_empty());
        }

        #[test]
        fn limited_trigger_order_prefix_restores_and_stale_answers_do_not_mutate() {
            let mut session = large_group(false, 16384);
            let old = session.current_response();
            choose(&mut session, 8);
            let before = session.current_response();
            let hash_before = session.privileged_environment_hash();
            let core_before = session.privileged_core_environment_hash();
            let snapshot = session.snapshot_v5();
            let RlSessionResponseV1::Decision(old_decision) = old else {
                unreachable!()
            };
            let stale = &old_decision.legal_actions[0];
            assert!(session.step(7, 1, 0, &stale.stable_id).is_err());
            assert_eq!(session.current_response(), before);
            assert_eq!(session.privileged_environment_hash(), hash_before);
            choose(&mut session, 3);
            let after = session.current_response();
            let hash_after = session.privileged_environment_hash();
            session.restore_v5(&snapshot);
            assert_eq!(session.current_response(), before);
            assert_eq!(session.privileged_environment_hash(), hash_before);
            assert_eq!(session.privileged_core_environment_hash(), core_before);
            choose(&mut session, 3);
            assert_eq!(session.current_response(), after);
            assert_eq!(session.privileged_environment_hash(), hash_after);
            assert_eq!(
                session
                    .limited_trigger_order
                    .as_ref()
                    .unwrap()
                    .ordered_prefix,
                vec![8, 3]
            );
        }

        #[test]
        fn limited_trigger_order_same_source_instances_keep_distinct_choices() {
            let mut session = large_group(true, 16384);
            let RlSessionResponseV1::Decision(decision) = session.current_response() else {
                panic!("expected trigger choice");
            };
            let ids: HashSet<_> = decision
                .legal_actions
                .iter()
                .map(|action| &action.stable_id)
                .collect();
            assert_eq!(ids.len(), 9);
            let source = session.state.engine.pending_triggers[0].source;
            assert!(session
                .state
                .engine
                .pending_triggers
                .iter()
                .all(|trigger| trigger.source == source));
            for index in 0..9 {
                choose(&mut session, index);
            }
            assert_eq!(session.state.stack.len(), 9);
            assert_eq!(session.physical_decision_count(), 1);
        }

        #[test]
        fn limited_trigger_order_reserves_the_whole_group_before_placement() {
            let session = large_group(false, 8);
            let RlSessionResponseV1::Terminal(terminal) = session.current_response() else {
                panic!("expected policy cap truncation");
            };
            assert_eq!(
                terminal.terminal_classification,
                TerminalClassificationV1::Truncated
            );
            assert_eq!(session.policy_step_count(), 0);
            assert_eq!(session.physical_decision_count(), 0);
            assert!(session.state.stack.is_empty());
            assert_eq!(session.state.engine.pending_triggers.len(), 9);
        }

        #[cfg(feature = "eternal-fixtures")]
        #[test]
        fn limited_trigger_batch_waits_for_both_original_targets_and_restores() {
            use crate::engine::{self, Action};

            let island = card_id_by_name("Island").unwrap();
            let mut session = RlEpisodeSessionV1::reset_with_custom_decks_v1(
                7,
                123,
                8192,
                16384,
                ["custom-test-p0".into(), "custom-test-p1".into()],
                [&[island; 40], &[island; 40]],
                crate::surface_v2::PriorityModeV1::EngineWindowsV1,
                true,
            )
            .unwrap();
            let state = &mut session.state;
            state.step = Step::Main1;
            state.active_player = PlayerId::P0;
            state.priority_player = PlayerId::P0;
            add_battlefield_object(state, PlayerId::P0, "Nadu, Winged Wisdom");
            let first = add_battlefield_object(state, PlayerId::P0, "Scythecat Cub");
            let second = add_battlefield_object(state, PlayerId::P0, "Scythecat Cub");
            let land = state.players[0].hand[0];
            propose_and_commit(state, ProposedEvent::zone_change(land, Zone::Battlefield));
            let triggers = crate::trigger::collect_and_process(state);
            assert_eq!(triggers.len(), 2);
            assert_eq!(triggers[0].source, first);
            assert_eq!(triggers[1].source, second);
            state.engine.pending_triggers.extend(triggers);
            session.surface = PolicySurfaceV5::new_with_priority_mode_v1(
                crate::surface_v2::PriorityModeV1::EngineWindowsV1,
                SuppressionAuditMode::Off,
            );
            session.current = None;
            session.terminal = None;
            session.advance_to_decision_or_terminal();

            let answer = |session: &mut RlEpisodeSessionV1,
                          matches: &dyn Fn(&ActionSemanticV1) -> bool| {
                let RlSessionResponseV1::Decision(decision) = session.current_response() else {
                    panic!("expected a Limited decision");
                };
                let action = decision
                    .legal_actions
                    .iter()
                    .find(|action| matches(&action.semantic))
                    .unwrap_or_else(|| {
                        panic!("unexpected Limited menu: {:?}", decision.legal_actions)
                    });
                session
                    .step(
                        decision.episode_id,
                        decision.step,
                        action.selected_index,
                        &action.stable_id,
                    )
                    .unwrap();
            };
            let in_order = |action: &ActionSemanticV1| match action {
                ActionSemanticV1::OrderTriggers { order, .. } => order.as_slice() == [0, 1],
                _ => false,
            };
            let target =
                |action: &ActionSemanticV1| matches!(action, ActionSemanticV1::ChooseTarget { .. });
            answer(&mut session, &in_order);
            answer(&mut session, &target);
            assert_eq!(session.state.stack.len(), 1);
            assert_eq!(session.state.stack[0].source, first);

            let snapshot = session.snapshot_v5();
            let serialized = serde_json::to_vec(&session.state).unwrap();
            let before_second_target = session.current_response();
            let mut forged = session.state.clone();
            assert!(engine::step(&mut forged, Action::OrderTriggers(vec![0, 1])).is_err());
            answer(&mut session, &target);
            assert_eq!(session.state.stack.len(), 2);
            assert_eq!(session.state.stack[1].source, second);
            let mut forged = session.state.clone();
            assert!(engine::step(&mut forged, Action::Pass).is_err());
            let next_batch = session.current_response();
            let placed = session.state.clone();
            session.restore_v5(&snapshot);
            assert_eq!(session.current_response(), before_second_target);
            let restored: GameState = serde_json::from_slice(&serialized).unwrap();
            assert_eq!(restored, session.state);
            session.state = restored;
            answer(&mut session, &target);
            assert_eq!(session.current_response(), next_batch);
            assert_eq!(session.state, placed);

            answer(&mut session, &in_order);
            assert_eq!(session.state.stack.len(), 4);
            let stack = &session.state.stack;
            assert_eq!(stack[0].targets, [Target::Object(stack[2].source)]);
            assert_eq!(stack[1].targets, [Target::Object(stack[3].source)]);
            assert!(session.state.engine.pending_triggers.is_empty());
        }

        /// P0's two Scythecat Cub landfall triggers and Nadu, at the order
        /// decision for the Cubs.
        #[cfg(feature = "eternal-fixtures")]
        fn nadu_cub_batch_session() -> (RlEpisodeSessionV1, ObjectId, ObjectId) {
            let island = card_id_by_name("Island").unwrap();
            let mut session = RlEpisodeSessionV1::reset_with_custom_decks_v1(
                7,
                123,
                8192,
                16384,
                ["custom-test-p0".into(), "custom-test-p1".into()],
                [&[island; 40], &[island; 40]],
                crate::surface_v2::PriorityModeV1::EngineWindowsV1,
                true,
            )
            .unwrap();
            let state = &mut session.state;
            state.step = Step::Main1;
            state.active_player = PlayerId::P0;
            state.priority_player = PlayerId::P0;
            add_battlefield_object(state, PlayerId::P0, "Nadu, Winged Wisdom");
            let first = add_battlefield_object(state, PlayerId::P0, "Scythecat Cub");
            let second = add_battlefield_object(state, PlayerId::P0, "Scythecat Cub");
            let land = state.players[0].hand[0];
            propose_and_commit(state, ProposedEvent::zone_change(land, Zone::Battlefield));
            let triggers = crate::trigger::collect_and_process(state);
            state.engine.pending_triggers.extend(triggers);
            session.surface = PolicySurfaceV5::new_with_priority_mode_v1(
                crate::surface_v2::PriorityModeV1::EngineWindowsV1,
                SuppressionAuditMode::Off,
            );
            session.current = None;
            session.terminal = None;
            session.advance_to_decision_or_terminal();
            (session, first, second)
        }

        #[cfg(feature = "eternal-fixtures")]
        fn answer_limited(
            session: &mut RlEpisodeSessionV1,
            matches: fn(&ActionSemanticV1) -> bool,
        ) {
            let RlSessionResponseV1::Decision(decision) = session.current_response() else {
                panic!("expected a Limited decision");
            };
            let action = decision
                .legal_actions
                .iter()
                .find(|action| matches(&action.semantic))
                .unwrap_or_else(|| panic!("unexpected Limited menu: {:?}", decision.legal_actions));
            session
                .step(
                    decision.episode_id,
                    decision.step,
                    action.selected_index,
                    &action.stable_id,
                )
                .unwrap();
        }

        /// A named edit that forges a restored state.
        #[cfg(feature = "eternal-fixtures")]
        type Forgery<'a> = (&'a str, fn(&mut GameState));

        /// Each forgery must be refused by `step` with the state untouched,
        /// including after a JSON restore, and halt `advance_until_decision`.
        #[cfg(feature = "eternal-fixtures")]
        fn assert_forgeries_refused(
            legit: &GameState,
            action: &crate::engine::Action,
            forgeries: &[Forgery<'_>],
        ) {
            use crate::engine::{self, Decision};
            for (name, forge) in forgeries {
                let mut forged = legit.clone();
                forge(&mut forged);
                assert_ne!(&forged, legit, "{name}");
                let restored: GameState =
                    serde_json::from_slice(&serde_json::to_vec(&forged).unwrap()).unwrap();
                assert_eq!(restored, forged, "{name}");
                let mut stepped = restored.clone();
                assert!(
                    engine::step(&mut stepped, action.clone()).is_err(),
                    "{name}: {action:?} must be refused"
                );
                assert_eq!(stepped, restored, "{name}: refused before any mutation");
                let mut advanced = restored.clone();
                let decision = engine::advance_until_decision(&mut advanced);
                assert!(
                    matches!(decision, Decision::Halted { .. }),
                    "{name}: got {decision:?}"
                );
            }
        }

        #[cfg(feature = "eternal-fixtures")]
        #[test]
        fn forged_waiting_placement_captures_are_refused() {
            use crate::engine::{self, Action, Decision};

            let (mut session, _, second) = nadu_cub_batch_session();
            answer_limited(&mut session, |action: &ActionSemanticV1| match action {
                ActionSemanticV1::OrderTriggers { order, .. } => order.as_slice() == [0, 1],
                _ => false,
            });
            answer_limited(&mut session, |action: &ActionSemanticV1| {
                matches!(action, ActionSemanticV1::ChooseTarget { .. })
            });
            // Mid-batch: the first Cub is on the stack, the Nadu capture its
            // target made waits, and the second Cub chooses its target.
            let mut legit = session.state.clone();
            assert_eq!(legit.stack.len(), 1);
            assert_eq!(
                engine::waiting_placement_triggers_for_test(&mut legit).len(),
                1
            );
            let Decision::ChooseTargets {
                spell,
                legal_targets,
                ..
            } = engine::advance_until_decision(&mut legit)
            else {
                panic!("the second Cub chooses its target");
            };
            assert_eq!(spell, second);
            let choose = Action::ChooseTarget(legal_targets[0]);
            // The state placement made is accepted.
            engine::step(&mut legit.clone(), choose.clone()).unwrap();

            assert_forgeries_refused(
                &legit,
                &choose,
                &[
                    ("ordered capture", |state: &mut GameState| {
                        let queue = engine::waiting_placement_triggers_for_test(state);
                        queue[0].placement_ordered = true;
                    }),
                    ("targeted capture", |state: &mut GameState| {
                        let queue = engine::waiting_placement_triggers_for_test(state);
                        let player = PlayerId::P1;
                        queue[0].targets.push(Target::Player(player));
                        queue[0]
                            .target_contracts
                            .push(crate::state::StackTargetContractV4::Player(player));
                    }),
                    ("fabricated source", |state: &mut GameState| {
                        let queue = engine::waiting_placement_triggers_for_test(state);
                        queue[0].source = ObjectId(u32::MAX);
                    }),
                    ("no placed trigger", |state: &mut GameState| {
                        state.stack.clear();
                    }),
                ],
            );

            // The batch's last trigger placed with its capture still waiting:
            // the next checkpoint has offered nothing, so nothing answers it.
            let mut placed = legit.clone();
            placed.engine.pending_triggers.clear();
            for action in [Action::Pass, choose] {
                let mut stepped = placed.clone();
                assert!(
                    engine::step(&mut stepped, action.clone()).is_err(),
                    "{action:?}"
                );
                assert_eq!(stepped, placed);
            }
        }

        #[cfg(feature = "eternal-fixtures")]
        #[test]
        fn forged_trigger_placement_marks_are_refused() {
            use crate::engine::{self, Action};

            let (session, first, second) = nadu_cub_batch_session();
            let legit = session.state.clone();
            let pending = &legit.engine.pending_triggers;
            assert_eq!(
                pending
                    .iter()
                    .map(|trigger| trigger.source)
                    .collect::<Vec<_>>(),
                [first, second]
            );
            assert!(pending.iter().all(|trigger| !trigger.placement_ordered));
            let reorder = Action::OrderTriggers(vec![1, 0]);
            engine::step(&mut legit.clone(), reorder.clone()).unwrap();

            assert_forgeries_refused(
                &legit,
                &reorder,
                &[
                    ("partly ordered group", |state: &mut GameState| {
                        state.engine.pending_triggers[0].placement_ordered = true;
                    }),
                    (
                        "unordered trigger with a target",
                        |state: &mut GameState| {
                            let target = Target::Object(state.engine.pending_triggers[0].source);
                            let contract =
                                crate::state::StackTargetContractV4::capture(state, target);
                            let pending = &mut state.engine.pending_triggers[1];
                            pending.targets.push(target);
                            pending.target_contracts.push(contract);
                        },
                    ),
                ],
            );
        }

        /// After both Cubs are ordered, only the first, being placed, may
        /// carry targets: the second chooses its own once it leads.
        #[cfg(feature = "eternal-fixtures")]
        #[test]
        fn forged_targets_on_a_later_ordered_trigger_are_refused() {
            use crate::engine::{self, Action, Decision};

            let (mut session, first, second) = nadu_cub_batch_session();
            answer_limited(&mut session, |action: &ActionSemanticV1| match action {
                ActionSemanticV1::OrderTriggers { order, .. } => order.as_slice() == [0, 1],
                _ => false,
            });
            let mut legit = session.state.clone();
            let marks = legit
                .engine
                .pending_triggers
                .iter()
                .map(|trigger| {
                    (
                        trigger.source,
                        trigger.placement_ordered,
                        trigger.targets.len(),
                    )
                })
                .collect::<Vec<_>>();
            assert_eq!(marks, [(first, true, 0), (second, true, 0)]);
            let Decision::ChooseTargets {
                spell,
                legal_targets,
                ..
            } = engine::advance_until_decision(&mut legit)
            else {
                panic!("the first Cub chooses its target");
            };
            assert_eq!(spell, first);
            let choose = Action::ChooseTarget(legal_targets[0]);
            engine::step(&mut legit.clone(), choose.clone()).unwrap();

            assert_forgeries_refused(
                &legit,
                &choose,
                &[(
                    "later ordered trigger with a target",
                    |state: &mut GameState| {
                        let target = Target::Object(state.engine.pending_triggers[0].source);
                        let contract = crate::state::StackTargetContractV4::capture(state, target);
                        let pending = &mut state.engine.pending_triggers[1];
                        pending.targets.push(target);
                        pending.target_contracts.push(contract);
                    },
                )],
            );
        }
    }

    fn goad(state: &mut GameState, attacker: crate::ids::ObjectId) {
        let expires_at_turn = state.turn + 1;
        state.objects.get_mut(attacker).v4.goaded_by = vec![crate::state::GoadStateV4 {
            player: PlayerId::P1,
            expires_at_turn,
        }];
    }

    fn offered_includes(response: &RlSessionResponseV1) -> Vec<bool> {
        let RlSessionResponseV1::Decision(decision) = response else {
            panic!("expected decision");
        };
        decision
            .legal_actions
            .iter()
            .enumerate()
            .map(|(index, action)| {
                assert_eq!(action.selected_index as usize, index);
                match &action.semantic {
                    ActionSemanticV1::ChooseAttackerInclusion { include, .. }
                    | ActionSemanticV1::ChooseBlockerInclusion { include, .. } => *include,
                    other => panic!("expected a combat scan answer, got {other:?}"),
                }
            })
            .collect()
    }

    fn step_include(session: &mut RlEpisodeSessionV1, include: bool) -> RlSessionResponseV1 {
        let response = session.current_response();
        let index = offered_includes(&response)
            .iter()
            .position(|offered| *offered == include)
            .expect("answer is offered");
        let (step, selected_index, id) = action_at(&response, index);
        session.step(23, step, selected_index, &id).unwrap()
    }

    /// Spellbench launch-benchmark reproduction (Elves, Undercity Arena
    /// goad): the session offered `include: false` for a goaded attacker,
    /// which left no legal declaration.
    #[test]
    fn session_offers_only_the_inclusion_of_a_goaded_attacker() {
        let mut state = attacker_state(2);
        let goaded = state.players[0].battlefield[0];
        goad(&mut state, goaded);
        let mut session = session_from_state(state);
        let response = session.current_response();
        let RlSessionResponseV1::Decision(decision) = &response else {
            panic!("expected the goaded attacker's scan step");
        };
        assert_eq!((decision.substep_index, decision.substep_count), (0, 2));
        assert!(matches!(
            &decision.legal_actions[0].semantic,
            ActionSemanticV1::ChooseAttackerInclusion { attacker, .. } if attacker.arena_id == goaded.0
        ));
        assert_eq!(offered_includes(&response), vec![true]);

        let response = step_include(&mut session, true);
        assert_eq!(offered_includes(&response), vec![false, true]);
        step_include(&mut session, false);
        // Combat has ended (511.3 cleared its record): only the goaded
        // creature attacked.
        assert_eq!(
            combat_damage_to_player_sources(&session.state),
            vec![goaded]
        );
    }

    /// A minimum-two attacker: after one blocker is included the last answer
    /// must include, and after it is declined the last answer must decline.
    #[test]
    fn session_offers_only_blocker_answers_that_keep_a_legal_block() {
        let mut state = blocker_state(2);
        let attacker = state.engine.combat.attackers[0];
        state.objects.get_mut(attacker).v4.minimum_blockers_override = Some(2);

        let mut include_first = session_from_state(state.clone());
        assert_eq!(
            offered_includes(&include_first.current_response()),
            vec![false, true]
        );
        let response = step_include(&mut include_first, true);
        assert_eq!(offered_includes(&response), vec![true]);
        step_include(&mut include_first, true);
        // Combat has ended (511.3 cleared its record): both blockers
        // blocked the attacker, which dealt no damage to the player.
        assert_eq!(
            damage_sources_to(&include_first.state, attacker),
            state.players[1].battlefield
        );
        assert!(combat_damage_to_player_sources(&include_first.state).is_empty());

        let mut decline_first = session_from_state(state);
        let response = step_include(&mut decline_first, false);
        assert_eq!(offered_includes(&response), vec![false]);
        step_include(&mut decline_first, false);
        assert!(damage_sources_to(&decline_first.state, attacker).is_empty());
        assert_eq!(
            combat_damage_to_player_sources(&decline_first.state),
            vec![attacker]
        );
    }

    /// Takes every offered answer of every combat scan step: the offer must be
    /// exactly the answers with a legal completion (brute force over the
    /// engine's aggregate validators) and each offered answer is accepted.
    fn assert_session_offers_exactly_the_completable_answers(
        session: &RlEpisodeSessionV1,
        label: &str,
    ) {
        if !session.surface.scan_active() {
            return;
        }
        let response = session.current_response();
        let offered = offered_includes(&response);
        let completable: Vec<bool> = [false, true]
            .into_iter()
            .filter(|include| {
                crate::policy_surface_v5::scan_answer_has_legal_completion_for_test(
                    &session.surface,
                    &session.state,
                    *include,
                )
            })
            .collect();
        assert_eq!(offered, completable, "{label}");
        for index in 0..offered.len() {
            let mut next = session.clone();
            let (step, selected_index, id) = action_at(&response, index);
            next.step(23, step, selected_index, &id)
                .unwrap_or_else(|error| panic!("{label}: offered answer refused: {error}"));
            assert_session_offers_exactly_the_completable_answers(&next, label);
        }
    }

    #[test]
    fn session_offers_exactly_the_scan_answers_that_keep_a_legal_completion() {
        for count in 1..=3 {
            for goad_mask in 0..(1usize << count) {
                let mut state = attacker_state(count);
                for index in 0..count {
                    if goad_mask & (1 << index) != 0 {
                        let id = state.players[0].battlefield[index];
                        goad(&mut state, id);
                    }
                }
                assert_session_offers_exactly_the_completable_answers(
                    &session_from_state(state),
                    &format!("attackers count={count} goad_mask={goad_mask:#05b}"),
                );
            }
        }
        for count in 1..=3 {
            for minimum in 1..=3u8 {
                let mut state = blocker_state(count);
                let attacker = state.engine.combat.attackers[0];
                state.objects.get_mut(attacker).v4.minimum_blockers_override = Some(minimum);
                assert_session_offers_exactly_the_completable_answers(
                    &session_from_state(state),
                    &format!("blockers count={count} minimum={minimum}"),
                );
            }
        }
        // H2 removes blockers already assigned to an earlier attacker.
        for minimum in 1..=3u8 {
            let mut state = blocker_state(3);
            let first_attacker = state.engine.combat.attackers[0];
            let mut second = state.objects.get(first_attacker).clone();
            second.v4 = ObjectStateV4::from_card_def(second.card_def);
            second.v4.minimum_blockers_override = Some(minimum);
            let second_attacker = state.objects.push(second);
            state.players[0].battlefield.push(second_attacker);
            state.engine.combat.attackers.push(second_attacker);
            assert_session_offers_exactly_the_completable_answers(
                &session_from_state(state),
                &format!("two attackers, second minimum={minimum}"),
            );
        }
    }

    /// Python's V5 encoder (`features.py`) requires both answers at every
    /// combat scan step, so sessions reset through the JSONL wire keep the
    /// original pair even where one answer would strand the scan. The surface
    /// still refuses that answer, with the engine's text, if it is picked.
    #[test]
    fn jsonl_sessions_keep_the_original_scan_pair_for_the_python_v5_encoder() {
        for reset in [v5_reset_line("r5", 91, 8), v6_reset_line("r6", 91, 8)] {
            let mut server = KernelRlJsonlServerV1::new();
            server.handle_line(&reset);
            let session = &mut server.active.as_mut().expect("active session").session;
            let mut state = attacker_state(2);
            let goaded = state.players[0].battlefield[0];
            goad(&mut state, goaded);
            session.state = state;
            session.surface = PolicySurfaceV5::new_for_session();
            session.environment_revision = 0;
            session.policy_step_count = 0;
            session.physical_decision_count = 0;
            session.current = None;
            session.terminal = None;
            session.advance_to_decision_or_terminal();

            let response = session.current_response();
            assert_eq!(offered_includes(&response), vec![false, true]);
            let (step, index, id) = action_at(&response, 0);
            let error = session.step(1, step, index, &id).unwrap_err();
            assert_eq!(
                error.message,
                "selected action no longer matches the active policy environment: \
                 one or more goaded creatures able to attack was omitted"
            );
            let (step, index, id) = action_at(&response, 1);
            session.step(1, step, index, &id).unwrap();
        }
    }

    /// A flat-action V1 fast actor still offers the original pair. Declining a goaded
    /// attacker is rejected before mutation by the same rule the policy
    /// session filters with, and stays retryable instead of halting the
    /// episode as an internal apply failure.
    #[test]
    fn fast_actor_rejects_declining_a_goaded_attacker_before_mutation() {
        let mut state = attacker_state(2);
        let goaded = state.players[0].battlefield[0];
        goad(&mut state, goaded);
        let mut session = FastActorSessionV1::reset_with_limits(23, 91, 8, 8);
        session.state = state;
        session.surface = PolicySurfaceV5::new();
        session.environment_revision = 0;
        session.policy_step_count = 0;
        session.physical_decision_count = 0;
        session.current = None;
        session.terminal = None;
        session.advance_to_decision_or_terminal();
        assert_eq!(session.current.as_ref().unwrap().candidates.len(), 2);

        assert_fast_actor_rejection_is_byte_atomic(
            &mut session,
            RlSessionErrorCode::StaleEnvironmentBinding,
            |session| session.step(23, 0, 0),
        );
        assert!(session.terminal.is_none());
        session.step(23, 0, 1).unwrap();
        session.step(23, 1, 0).unwrap();
        // Combat has ended (511.3 cleared its record): only the goaded
        // creature attacked.
        assert_eq!(
            combat_damage_to_player_sources(&session.state),
            vec![goaded]
        );
    }

    fn fast_offered_includes(session: &FastActorSessionV1) -> Vec<bool> {
        session
            .current
            .as_ref()
            .expect("live decision")
            .candidates
            .iter()
            .map(|candidate| match candidate.policy_action {
                PolicyActionV5::ChooseAttackerInclusion { include, .. }
                | PolicyActionV5::ChooseBlockerInclusion { include, .. } => include,
                ref other => panic!("expected a combat scan answer, got {other:?}"),
            })
            .collect()
    }

    /// Flat-action V2 counterpart of
    /// `assert_session_offers_exactly_the_completable_answers`: each scan
    /// step offers exactly the answers with a legal completion, its V2 cache
    /// validates, and each offered answer is accepted.
    fn assert_flat_v2_offers_exactly_the_completable_answers(
        session: &FastActorSessionV1,
        label: &str,
    ) {
        if !session.surface.scan_active() {
            return;
        }
        let offered = fast_offered_includes(session);
        let completable: Vec<bool> = [false, true]
            .into_iter()
            .filter(|include| {
                crate::policy_surface_v5::scan_answer_has_legal_completion_for_test(
                    &session.surface,
                    &session.state,
                    *include,
                )
            })
            .collect();
        assert_eq!(offered, completable, "{label}");
        let FastActorResponseV1::Decision(expected) = session.current_response() else {
            panic!("{label}: expected a decision");
        };
        session
            .native_full_trajectory_current_binding_v2(expected)
            .unwrap_or_else(|error| panic!("{label}: V2 cache refused: {error:?}"));
        for index in 0..offered.len() {
            let mut next = session.clone();
            next.step(23, session.policy_step_count, index as u32)
                .unwrap_or_else(|error| panic!("{label}: offered answer refused: {error:?}"));
            assert_flat_v2_offers_exactly_the_completable_answers(&next, label);
        }
    }

    /// Issue #433: a flat-action V2 session (as training uses) whose next
    /// advance finishes Highway Robbery's sacrifice branch, drawing two from
    /// P0's empty library. P0 keeps an untapped Mountain and a Lightning
    /// Bolt, so a priority decision after the loss is a real choice.
    fn highway_robbery_loss_session(rules: crate::engine::RuntimeRulesV1) -> FastActorSessionV1 {
        use crate::engine::{advance_until_decision, step, Action, Decision, OptionalCostChoice};
        let mut state = GameState::new_from_libraries(&[], &[], card_name, 91);
        state.step = Step::Main1;
        state.active_player = PlayerId::P0;
        state.priority_player = PlayerId::P0;
        state.engine.runtime_rules = rules;
        for _ in 0..3 {
            add_battlefield_object(&mut state, PlayerId::P0, "Mountain");
        }
        let mut hand = Vec::new();
        for name in ["Highway Robbery", "Lightning Bolt"] {
            let card_def = card_id_by_name(name).unwrap();
            let id = state.objects.push(GameObject {
                card_def,
                name: name.to_string(),
                owner: PlayerId::P0,
                controller: PlayerId::P0,
                zone: Zone::Hand,
                tapped: false,
                summoning_sick: false,
                damage: 0,
                counters: Counters::default(),
                attachments: Vec::new(),
                v4: ObjectStateV4::from_card_def(card_def),
                spell_copy_origin: None,
                plotted_turn: None,
                zone_change_count: 0,
            });
            state.players[0].hand.push(id);
            hand.push(id);
        }
        step(&mut state, Action::CastSpell(hand[0])).unwrap();
        loop {
            let action = match advance_until_decision(&mut state) {
                Decision::CastSpellOrPass { .. } if !state.stack.is_empty() => Action::Pass,
                Decision::ChooseOptionalCost {
                    sacrifice_payable: true,
                    ..
                } => Action::ChooseOptionalCost(OptionalCostChoice::SacrificeLand),
                Decision::ChooseCostTargets { candidates, .. } => {
                    let land = candidates
                        .into_iter()
                        .find(|&land| state.objects.get(land).tapped)
                        .expect("a Mountain tapped to cast Highway Robbery");
                    step(&mut state, Action::ChooseCostTarget(land)).unwrap();
                    assert!(!state.players[0].has_lost, "the draw has not happened yet");
                    return FastActorSessionV1::from_v2_fixture_state(state);
                }
                other => panic!("unexpected decision before the loss: {other:?}"),
            };
            step(&mut state, action).unwrap();
        }
    }

    #[test]
    fn flat_v2_session_asks_a_lost_player_to_act_under_default_rules() {
        // The historical transition, pinned so default rules stay unchanged:
        // the published decision belongs to P0, who has already lost.
        let session = highway_robbery_loss_session(crate::engine::RuntimeRulesV1::default());
        assert!(session.state.players[0].has_lost);
        let FastActorResponseV1::Decision(decision) = session.current_response() else {
            panic!("expected the historical decision");
        };
        assert_eq!(decision.acting_player, PlayerSeatV1::P0);
        assert!(
            decision.legal_action_count > 1,
            "a real choice (Lightning Bolt)"
        );
    }

    #[test]
    fn flat_v2_session_with_loss_terminal_v1_ends_instead_of_asking_a_lost_player() {
        let session = highway_robbery_loss_session(crate::engine::RuntimeRulesV1::LOSS_TERMINAL_V1);
        assert!(session.state.players[0].has_lost);
        let FastActorResponseV1::Terminal(terminal) = session.current_response() else {
            panic!("expected the game to be over, not a decision for a lost player");
        };
        assert_eq!(terminal.winner, Some(PlayerSeatV1::P1));
        assert_eq!(terminal.terminal_code, TerminalSafeCodeV2::NaturalGameOver);
        assert_eq!(terminal.terminal_reason, "game_over");
        assert_eq!(
            (terminal.policy_step_count, terminal.physical_decision_count),
            (0, 0),
            "no decision was published or counted"
        );
    }

    /// Issue #186 (Affinity vs Elves, goad): flat-action V2 sessions, which
    /// training uses, offered declining a goaded attacker, which
    /// prevalidation then refused. V2 now offers only the inclusion, while
    /// its cache still proves the raw origin pair.
    #[test]
    fn flat_v2_offers_only_the_inclusion_of_a_goaded_attacker() {
        let mut state = attacker_state(2);
        let goaded = state.players[0].battlefield[0];
        goad(&mut state, goaded);
        let mut session = FastActorSessionV1::from_v2_fixture_state(state);
        assert_eq!(fast_offered_includes(&session), vec![true]);
        let FastActorResponseV1::Decision(expected) = session.current_response() else {
            panic!("expected the goaded attacker's scan step");
        };
        assert_eq!((expected.substep_index, expected.substep_count), (0, 2));
        assert_eq!(expected.legal_action_count, 1);
        let binding = session
            .native_full_trajectory_current_binding_v2(expected)
            .unwrap();

        // The unfiltered pair no longer matches the V2 contract.
        let mut tampered = session.clone();
        let current = tampered.current.as_mut().unwrap();
        current.candidates =
            core_policy_action_candidates_v5(&current.origin_decision, &tampered.state).unwrap();
        let current = tampered.current.as_ref().unwrap();
        assert_eq!(
            flat_validate_action_cache_v2(
                &tampered,
                current,
                current.flat_action_cache_v2.as_ref().unwrap()
            ),
            Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation)
        );

        session
            .consume_current_flat_action_slice_v2(binding, 0)
            .unwrap();
        assert_eq!(fast_offered_includes(&session), vec![false, true]);
        session.step(23, 1, 0).unwrap();
        // Combat has ended (511.3 cleared its record): only the goaded
        // creature attacked.
        assert_eq!(
            combat_damage_to_player_sources(&session.state),
            vec![goaded]
        );
    }

    #[test]
    fn flat_v2_offers_exactly_the_scan_answers_that_keep_a_legal_completion() {
        for count in 1..=3 {
            for goad_mask in 0..(1usize << count) {
                let mut state = attacker_state(count);
                for index in 0..count {
                    if goad_mask & (1 << index) != 0 {
                        let id = state.players[0].battlefield[index];
                        goad(&mut state, id);
                    }
                }
                assert_flat_v2_offers_exactly_the_completable_answers(
                    &FastActorSessionV1::from_v2_fixture_state(state),
                    &format!("attackers count={count} goad_mask={goad_mask:#05b}"),
                );
            }
        }
        for count in 1..=3 {
            for minimum in 1..=3u8 {
                let mut state = blocker_state(count);
                let attacker = state.engine.combat.attackers[0];
                state.objects.get_mut(attacker).v4.minimum_blockers_override = Some(minimum);
                assert_flat_v2_offers_exactly_the_completable_answers(
                    &FastActorSessionV1::from_v2_fixture_state(state),
                    &format!("blockers count={count} minimum={minimum}"),
                );
            }
        }
    }

    #[test]
    fn fast_actor_cap_snapshot_retry_overflow_and_final_commit_are_fail_closed() {
        let full_below = attacker_session(3, 8, 2);
        let fast_below = fast_attacker_session(3, 8, 2);
        let RlSessionResponseV1::Terminal(full_terminal) = full_below.current_response() else {
            panic!("full cap fixture must terminate");
        };
        let FastActorResponseV1::Terminal(fast_terminal) = fast_below.current_response() else {
            panic!("fast cap fixture must terminate");
        };
        assert_eq!(fast_terminal, full_terminal);
        assert!(!fast_below.surface.scan_active());

        let mut session = fast_attacker_session(3, 8, 3);
        let response_before = session.current_response();
        let state_before = session.state.clone();
        let surface_before = session.surface.clone();
        let binding_before = session.privileged_core_environment_hash();
        let error = session.step(23, 0, u32::MAX).unwrap_err();
        assert_eq!(error.code, RlSessionErrorCode::SelectedIndexOutOfRange);
        assert_eq!(session.current_response(), response_before);
        assert_eq!(session.state, state_before);
        assert_eq!(
            session.surface.harness_public_context(),
            surface_before.harness_public_context()
        );
        assert_eq!(session.privileged_core_environment_hash(), binding_before);

        let snapshot = session.snapshot_v1();
        session.current.as_mut().unwrap().environment_revision += 1;
        let error = session.step(23, 0, u32::MAX).unwrap_err();
        assert_eq!(error.code, RlSessionErrorCode::StaleEnvironmentBinding);
        session.restore_v1(&snapshot);
        let advanced = session.step(23, 0, 1).unwrap();
        let FastActorResponseV1::Decision(advanced) = advanced else {
            panic!("first combat answer must expose the second substep");
        };
        assert_eq!(advanced.step, 1);
        assert_eq!(advanced.physical_decision_id, 0);
        assert_eq!(advanced.substep_index, 1);
        let advanced_hash = session.privileged_core_environment_hash();
        session.restore_v1(&snapshot);
        assert_eq!(
            session.step(23, 0, 1).unwrap(),
            FastActorResponseV1::Decision(advanced)
        );
        assert_eq!(session.privileged_core_environment_hash(), advanced_hash);

        session.restore_v1(&snapshot);
        session.environment_revision = u64::MAX;
        session.current.as_mut().unwrap().environment_revision = u64::MAX;
        let overflow_before = session.privileged_core_environment_hash();
        let error = session.step(23, 0, u32::MAX).unwrap_err();
        assert_eq!(error.code, RlSessionErrorCode::StaleEnvironmentBinding);
        assert_eq!(error.message, "owned environment revision exhausted");
        assert_eq!(session.privileged_core_environment_hash(), overflow_before);

        let mut final_commit = fast_attacker_session(1, 8, 8);
        let final_snapshot = final_commit.snapshot_v1();
        final_commit.state.players[0].battlefield.clear();
        let tampered_state = final_commit.state.clone();
        let response_before = final_commit.current_response();
        let audit_before = fast_actor_audit_bytes(&final_commit);
        let revision_before = final_commit.environment_revision;
        let error = final_commit.step(23, 0, 1).unwrap_err();
        assert_eq!(error.code, RlSessionErrorCode::StaleEnvironmentBinding);
        assert_eq!(final_commit.environment_revision, revision_before);
        assert_eq!(final_commit.policy_step_count, 0);
        assert_eq!(final_commit.physical_decision_count, 0);
        assert_eq!(final_commit.state, tampered_state);
        assert_eq!(final_commit.current_response(), response_before);
        assert_eq!(fast_actor_audit_bytes(&final_commit), audit_before);
        final_commit.restore_v1(&final_snapshot);
        assert!(final_commit.step(23, 0, 1).is_ok());
    }

    #[test]
    fn fast_actor_final_blocker_tamper_is_nonpanicking_and_byte_atomic() {
        let mut session = fast_blocker_session(1, 8, 8);
        let snapshot = session.snapshot_v1();
        let blocker = session.state.players[1].battlefield[0];
        session.state.players[1].battlefield.clear();
        session.state.objects.get_mut(blocker).zone = Zone::Graveyard;
        let response_before = session.current_response();
        let audit_before = fast_actor_audit_bytes(&session);

        let caught =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| session.step(23, 0, 1)));
        assert!(
            caught.is_ok(),
            "stale final blocker aggregate must not panic"
        );
        let error = caught.unwrap().unwrap_err();
        assert_eq!(error.code, RlSessionErrorCode::StaleEnvironmentBinding);
        assert_eq!(session.current_response(), response_before);
        assert_eq!(fast_actor_audit_bytes(&session), audit_before);

        session.restore_v1(&snapshot);
        assert!(session.step(23, 0, 1).is_ok());
    }

    #[test]
    fn fast_actor_rejected_inputs_are_byte_atomic_before_in_place_apply() {
        let mut session = fast_attacker_session(3, 8, 8);
        let mut candidate_payload_tamper = session.clone();
        let payload_before = fast_actor_audit_bytes(&candidate_payload_tamper);
        candidate_payload_tamper
            .current
            .as_mut()
            .unwrap()
            .candidates[0]
            .policy_action = PolicyActionV5::Surface(crate::surface_v2::SurfaceAction::Action(
            crate::engine::Action::Pass,
        ));
        assert_ne!(
            fast_actor_audit_bytes(&candidate_payload_tamper),
            payload_before,
            "audit bytes must bind the full executable candidate payload"
        );
        assert_fast_actor_rejection_is_byte_atomic(
            &mut candidate_payload_tamper,
            RlSessionErrorCode::StaleEnvironmentBinding,
            |candidate_payload_tamper| candidate_payload_tamper.step(23, 0, 0),
        );

        assert_fast_actor_rejection_is_byte_atomic(
            &mut session,
            RlSessionErrorCode::EpisodeIdMismatch,
            |session| session.step(24, 0, 0),
        );
        assert_fast_actor_rejection_is_byte_atomic(
            &mut session,
            RlSessionErrorCode::ExpectedStepMismatch,
            |session| session.step(23, 1, 0),
        );
        assert_fast_actor_rejection_is_byte_atomic(
            &mut session,
            RlSessionErrorCode::SelectedIndexOutOfRange,
            |session| session.step(23, 0, u32::MAX),
        );

        let mut stale = session.clone();
        stale.current.as_mut().unwrap().environment_revision += 1;
        assert_fast_actor_rejection_is_byte_atomic(
            &mut stale,
            RlSessionErrorCode::StaleEnvironmentBinding,
            |stale| stale.step(23, 0, u32::MAX),
        );

        let mut revision_overflow = session.clone();
        revision_overflow.environment_revision = u64::MAX;
        revision_overflow
            .current
            .as_mut()
            .unwrap()
            .environment_revision = u64::MAX;
        assert_fast_actor_rejection_is_byte_atomic(
            &mut revision_overflow,
            RlSessionErrorCode::StaleEnvironmentBinding,
            |revision_overflow| revision_overflow.step(23, 0, u32::MAX),
        );

        let mut policy_overflow = session.clone();
        policy_overflow.policy_step_count = u64::MAX;
        policy_overflow
            .current
            .as_mut()
            .unwrap()
            .bound_policy_step_count = u64::MAX;
        assert_fast_actor_rejection_is_byte_atomic(
            &mut policy_overflow,
            RlSessionErrorCode::StaleEnvironmentBinding,
            |policy_overflow| policy_overflow.step(23, u64::MAX, u32::MAX),
        );

        let mut physical_overflow = fast_attacker_session(1, u64::MAX, 8);
        physical_overflow.physical_decision_count = u64::MAX;
        physical_overflow
            .current
            .as_mut()
            .unwrap()
            .bound_physical_decision_count = u64::MAX;
        assert_fast_actor_rejection_is_byte_atomic(
            &mut physical_overflow,
            RlSessionErrorCode::StaleEnvironmentBinding,
            |physical_overflow| physical_overflow.step(23, 0, u32::MAX),
        );

        session.step(23, 0, 1).unwrap();
        assert_fast_actor_rejection_is_byte_atomic(
            &mut session,
            RlSessionErrorCode::ExpectedStepMismatch,
            |session| session.step(23, 0, 1),
        );

        let mut capped = fast_attacker_session(3, 0, 8);
        assert_fast_actor_rejection_is_byte_atomic(
            &mut capped,
            RlSessionErrorCode::EpisodeAlreadyTerminal,
            |capped| capped.step(23, 0, 0),
        );
    }

    #[test]
    fn fast_actor_candidate_proof_cannot_cross_same_revision_surfaces() {
        let source = fast_attacker_session(3, 8, 8);
        let current = source.current.as_ref().unwrap();
        let proof = FastActorCurrentCandidateProofV1::from_current(
            &source.surface,
            current,
            1,
            source.environment_revision + 1,
        )
        .unwrap();
        let mut other = source.clone();
        let before = fast_actor_audit_bytes(&other);

        let error = other
            .surface
            .apply_fast_actor_current_candidate_in_place(&mut other.state, proof)
            .unwrap_err();
        assert_eq!(error, FastActorInPlaceApplyErrorV1::RejectedBeforeMutation);
        assert_eq!(fast_actor_audit_bytes(&other), before);
    }

    #[test]
    fn fast_actor_reset_and_steps_materialize_zero_observations_or_stable_ids() {
        reset_test_policy_v5_materialization_calls();
        let mut fast = fast_attacker_session(3, 8, 8);
        assert_eq!(test_policy_v5_materialization_calls(), (0, 0));
        for step in 0..3 {
            fast.step(23, step, 1).unwrap();
        }
        assert_eq!(test_policy_v5_materialization_calls(), (0, 0));

        let _full = attacker_session(3, 8, 8);
        let (observations, stable_actions) = test_policy_v5_materialization_calls();
        assert!(observations > 0);
        assert!(stable_actions > 0);
    }

    #[test]
    fn flat_policy_session_bridge_builds_typed_state_without_artifact_hashing() {
        crate::rl::reset_test_visible_projection_hash_calls();
        let session = FastActorSessionV1::reset_with_decks_and_limits(
            82_110,
            41_110,
            256,
            32_768,
            [
                CANONICAL_RALLY_DECK_ID.to_string(),
                CANONICAL_RALLY_DECK_ID.to_string(),
            ],
        )
        .unwrap();
        let decision = flat_current_decision(&session);
        let observation = session.flat_policy_observation_v1(decision).unwrap();
        assert_eq!(observation.visible_projection_hash, 0);
        assert!(observation.kernel_version.is_empty());
        assert!(observation
            .own_hand
            .iter()
            .all(|card| card.card_name.is_empty()));
        assert_eq!(crate::rl::test_visible_projection_hash_calls(), (0, 0));
    }

    #[test]
    fn matched_rally_priority_menu_preserves_each_physical_mana_and_blood_source() {
        let mut state = GameState::new_from_libraries(&[], &[], card_name, 91);
        let mountain_a = add_battlefield_object(&mut state, PlayerId::P0, "Mountain");
        let mountain_b = add_battlefield_object(&mut state, PlayerId::P0, "Mountain");
        let furnace = add_battlefield_object(&mut state, PlayerId::P0, "Great Furnace");
        let blood_a = add_battlefield_object(&mut state, PlayerId::P0, "Blood Token");
        let blood_b = add_battlefield_object(&mut state, PlayerId::P0, "Blood Token");
        let decision =
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::CastSpellOrPass {
                player: PlayerId::P0,
                castable_spells: Vec::new(),
                mana_abilities: vec![mountain_a, mountain_b, furnace],
                land_drops: Vec::new(),
                activatable_abilities: vec![(blood_a, 0), (blood_b, 0)],
                plot_actions: Vec::new(),
            }));
        let candidates = core_policy_action_candidates_v5(&decision, &state).unwrap();
        let mana_sources: Vec<_> = candidates
            .iter()
            .filter_map(|candidate| match &candidate.semantic {
                ActionSemanticV1::ActivateManaAbility { source, .. } => Some(source.arena_id),
                _ => None,
            })
            .collect();
        let blood_sources: Vec<_> = candidates
            .iter()
            .filter_map(|candidate| match &candidate.semantic {
                ActionSemanticV1::ActivateAbility { source, .. } => Some(source.arena_id),
                _ => None,
            })
            .collect();
        assert_eq!(
            mana_sources,
            vec![mountain_a.0, mountain_b.0, furnace.0],
            "two Mountains and Great Furnace must remain separate canonical actions"
        );
        assert_eq!(
            blood_sources,
            vec![blood_a.0, blood_b.0],
            "each Blood token must remain a separate canonical source action"
        );
        assert_eq!(
            candidates
                .iter()
                .map(|candidate| &candidate.semantic)
                .collect::<HashSet<_>>()
                .len(),
            candidates.len(),
            "source-distinct actions must not collapse semantically"
        );
    }

    fn nonbattlefield_activation_session_v2(
        name: &str,
        zone: Zone,
    ) -> (FastActorSessionV1, ObjectId, usize) {
        let mut state = GameState::new_from_libraries(&[], &[], card_name, 93);
        state.step = Step::Main1;
        state.active_player = PlayerId::P0;
        state.priority_player = PlayerId::P0;
        add_battlefield_object(&mut state, PlayerId::P0, "Idyllic Beachfront");
        let source = add_battlefield_object(&mut state, PlayerId::P0, name);
        state.players[0].battlefield.retain(|id| *id != source);
        state.objects.get_mut(source).zone = zone;
        match zone {
            Zone::Hand => state.players[0].hand.push(source),
            Zone::Graveyard => state.players[0].graveyard.push(source),
            _ => panic!("nonbattlefield ability fixture zone"),
        }

        let mut session = FastActorSessionV1::reset_with_limits(25, 93, 64, 512);
        session.state = state;
        session.surface = PolicySurfaceV5::new();
        session.environment_revision = 0;
        session.policy_step_count = 0;
        session.physical_decision_count = 0;
        session.current = None;
        session.terminal = None;
        session.flat_action_cache_spare = None;
        session.flat_action_cache_spare_v2 = None;
        session.flat_action_contract_mode = FlatActionContractModeV1::V2;
        session.advance_to_decision_or_terminal();
        let index = session
            .current
            .as_ref()
            .expect("live ability offer")
            .candidates
            .iter()
            .position(|candidate| {
                matches!(
                    &candidate.semantic,
                    ActionSemanticV1::ActivateAbility { source: reference, ability_index: 0, .. }
                        if reference.arena_id == source.0
                )
            })
            .expect("engine must actually offer the nonbattlefield ability");
        (session, source, index)
    }

    #[test]
    fn flat_v2_encodes_hand_and_graveyard_activated_abilities() {
        for (name, zone, paid_zone) in [
            ("Lorien Revealed", Zone::Hand, Zone::Graveyard),
            ("Generous Ent", Zone::Hand, Zone::Graveyard),
            ("Sacred Cat", Zone::Graveyard, Zone::Exile),
        ] {
            let (mut session, source, index) = nonbattlefield_activation_session_v2(name, zone);
            let current = session.current.as_ref().unwrap();
            assert_eq!(current.flat_action_cache_error_v2, None, "{name}");
            assert!(current.flat_action_cache_v2.is_some(), "{name}");
            flat_validate_origin_decision_v1(current, &session.state)
                .expect("activation matches the actual engine offer");
            let decision = flat_current_decision(&session);
            session
                .flat_policy_observation_v2(decision)
                .expect("the neural observation represents the legal activation offer");
            session
                .step(decision.episode_id, decision.step, index as u32)
                .expect("the admitted action executes through the normal session");
            assert_eq!(session.state.objects.get(source).zone, paid_zone, "{name}");
        }
    }

    #[test]
    fn flat_v2_rejects_activated_ability_wrong_zone_and_index() {
        let (session, source, index) =
            nonbattlefield_activation_session_v2("Lorien Revealed", Zone::Hand);
        let mut wrong_zone = session.clone();
        wrong_zone.state.players[0].hand.retain(|id| *id != source);
        wrong_zone.state.players[0].battlefield.push(source);
        wrong_zone.state.objects.get_mut(source).zone = Zone::Battlefield;
        let current = wrong_zone.current.as_mut().unwrap();
        let ActionSemanticV1::ActivateAbility {
            source: reference, ..
        } = &mut current.candidates[index].semantic
        else {
            unreachable!()
        };
        // Keep the reference itself visible and current: the activation-zone
        // relation, rather than a stale reference, must reject this action.
        reference.zone = Zone::Battlefield;
        assert_eq!(
            flat_validate_current_decision_relations_v1(current, &wrong_zone.state),
            Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation)
        );

        let mut wrong_index = session.clone();
        let current = wrong_index.current.as_mut().unwrap();
        let ActionSemanticV1::ActivateAbility { ability_index, .. } =
            &mut current.candidates[index].semantic
        else {
            unreachable!()
        };
        *ability_index = u8::MAX;
        assert_eq!(
            flat_validate_current_decision_relations_v1(current, &wrong_index.state),
            Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation)
        );
        assert_eq!(
            flat_validate_origin_decision_v1(current, &wrong_index.state),
            Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation)
        );
    }

    #[test]
    fn flat_origin_validation_uses_live_state_dependent_mana_choices() {
        let mut state = GameState::new_from_libraries(&[], &[], card_name, 92);
        state.step = Step::Main1;
        state.active_player = PlayerId::P0;
        state.priority_player = PlayerId::P0;
        let citadel = add_battlefield_object(&mut state, PlayerId::P0, "Citadel Gate");
        state.objects.get_mut(citadel).v4.chosen_color = Some(ManaColor::G);
        let heap = add_battlefield_object(&mut state, PlayerId::P0, "Heap Gate");
        let mountain = add_battlefield_object(&mut state, PlayerId::P0, "Mountain");

        let mut session = FastActorSessionV1::reset_with_limits(24, 92, 8, 8);
        session.state = state;
        session.surface = PolicySurfaceV5::new();
        session.environment_revision = 0;
        session.policy_step_count = 0;
        session.physical_decision_count = 0;
        session.current = None;
        session.terminal = None;
        session.advance_to_decision_or_terminal();

        let current = session.current.as_ref().expect("priority decision");
        flat_validate_origin_decision_v1(current, &session.state)
            .expect("flat validation shares the live mana-choice contract");
        let mana_actions = current
            .candidates
            .iter()
            .filter_map(
                |candidate| match (&candidate.semantic, &candidate.policy_action) {
                    (
                        ActionSemanticV1::ActivateManaAbility {
                            source,
                            mana_choice: Some(color),
                            cost_target: None,
                            ..
                        },
                        PolicyActionV5::Surface(action),
                    ) => Some((ObjectId(source.arena_id), *color, action)),
                    _ => None,
                },
            )
            .collect::<Vec<_>>();
        assert_eq!(
            mana_actions
                .iter()
                .map(|(source, color, _)| (*source, *color))
                .collect::<Vec<_>>(),
            vec![
                (citadel, ManaColor::W),
                (citadel, ManaColor::G),
                (heap, ManaColor::C),
                (heap, ManaColor::W),
                (heap, ManaColor::U),
                (heap, ManaColor::B),
                (heap, ManaColor::R),
                (heap, ManaColor::G),
                (mountain, ManaColor::R),
            ]
        );
        assert!(matches!(
            mana_actions.last().map(|(_, _, action)| *action),
            Some(crate::surface::SurfaceAction::Action(
                crate::engine::Action::ActivateManaAbility(source)
            )) if *source == mountain
        ));
    }

    /// Pauper meta wave 2 Task 3, brief Step 4: Barrels of Blasting Jelly's
    /// `{1}: Add one mana of any color` has no tap symbol
    /// (`ManaAbilityCostDef::None`) and offers five colors from one source,
    /// so `legal_action_candidates_v1`'s surface must offer it as
    /// `Action::ActivateManaAbilityChoice`, not the single-choice
    /// `Action::ActivateManaAbility` (which Heap Gate's own free ability
    /// above never reaches either, for the same one-choice-vs-many reason).
    #[test]
    fn barrels_of_blasting_jelly_tapless_ability_is_an_activate_mana_ability_choice_candidate() {
        let mut state = GameState::new_from_libraries(&[], &[], card_name, 94);
        state.step = Step::Main1;
        state.active_player = PlayerId::P0;
        state.priority_player = PlayerId::P0;
        let barrels = add_battlefield_object(&mut state, PlayerId::P0, "Barrels of Blasting Jelly");
        state.players[0].mana_pool[ManaColor::C.pool_index()] = 1;

        let mut session = FastActorSessionV1::reset_with_limits(24, 94, 8, 8);
        session.state = state;
        session.surface = PolicySurfaceV5::new();
        session.environment_revision = 0;
        session.policy_step_count = 0;
        session.physical_decision_count = 0;
        session.current = None;
        session.terminal = None;
        session.advance_to_decision_or_terminal();

        let current = session.current.as_ref().expect("priority decision");
        flat_validate_origin_decision_v1(current, &session.state)
            .expect("flat validation shares the live mana-choice contract");

        let mana_actions = current
            .candidates
            .iter()
            .filter_map(
                |candidate| match (&candidate.semantic, &candidate.policy_action) {
                    (
                        ActionSemanticV1::ActivateManaAbility {
                            source,
                            mana_choice: Some(color),
                            cost_target: None,
                            ..
                        },
                        PolicyActionV5::Surface(action),
                    ) if source.arena_id == barrels.0 => Some((*color, action)),
                    _ => None,
                },
            )
            .collect::<Vec<_>>();
        assert_eq!(
            mana_actions
                .iter()
                .map(|(color, _)| *color)
                .collect::<Vec<_>>(),
            vec![
                ManaColor::W,
                ManaColor::U,
                ManaColor::B,
                ManaColor::R,
                ManaColor::G,
            ],
            "the tapless ability offers all five colors from one source"
        );
        assert!(
            mana_actions.iter().all(|(_, action)| matches!(
                action,
                crate::surface::SurfaceAction::Action(
                    crate::engine::Action::ActivateManaAbilityChoice(source, _)
                ) if *source == barrels
            )),
            "a multi-color source surfaces as ActivateManaAbilityChoice, not ActivateManaAbility"
        );
    }

    #[test]
    fn shared_core_and_full_v5_fail_identically_on_forbidden_or_duplicate_semantics() {
        reset_test_policy_v5_materialization_calls();
        let state = attacker_state(1);
        let object = state.players[0].battlefield[0];

        let legacy =
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::DeclareAttackers {
                player: PlayerId::P0,
                eligible: vec![object],
            }));
        let fast_legacy = core_policy_action_candidates_v5(&legacy, &state).unwrap_err();
        assert_eq!(test_policy_v5_materialization_calls(), (0, 0));
        let full_legacy = legal_action_candidates_v5(&legacy, &state).unwrap_err();
        assert_eq!(fast_legacy, full_legacy);
        assert_eq!(
            fast_legacy.0,
            "legacy aggregate combat semantic is forbidden on policy surface v5"
        );
        assert_eq!(test_policy_v5_materialization_calls(), (0, 0));

        let duplicate =
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::CastSpellOrPass {
                player: PlayerId::P0,
                castable_spells: vec![object, object],
                mana_abilities: Vec::new(),
                land_drops: Vec::new(),
                activatable_abilities: Vec::new(),
                plot_actions: Vec::new(),
            }));
        let fast_duplicate = core_policy_action_candidates_v5(&duplicate, &state).unwrap_err();
        assert_eq!(test_policy_v5_materialization_calls(), (0, 0));
        let full_duplicate = legal_action_candidates_v5(&duplicate, &state).unwrap_err();
        assert_eq!(fast_duplicate, full_duplicate);
        assert_eq!(
            fast_duplicate.0,
            "duplicate policy action semantic within one decision"
        );
        assert_eq!(test_policy_v5_materialization_calls(), (0, 0));

        let ambiguous_semantic = ActionSemanticV1::Ambiguous {
            reason: "audit_fixture".to_string(),
        };
        let ambiguous_core = [CorePolicyActionCandidateV1 {
            semantic: ambiguous_semantic.clone(),
            policy_action: crate::policy_surface_v5::PolicyActionV5::Surface(
                crate::surface_v2::SurfaceAction::Action(crate::engine::Action::Pass),
            ),
        }];
        let fast_ambiguous =
            validate_core_policy_action_candidates_v5(&ambiguous_core).unwrap_err();
        assert_eq!(test_policy_v5_materialization_calls(), (0, 0));
        let full_ambiguous = make_legal_action_v5(0, ambiguous_semantic, None).unwrap_err();
        assert_eq!(fast_ambiguous, full_ambiguous);
        assert_eq!(
            fast_ambiguous.0,
            "ambiguous legal action representation refused: audit_fixture"
        );
        assert_eq!(test_policy_v5_materialization_calls(), (0, 1));
    }

    /// Full and fast sessions offer equal candidates only where no combat scan
    /// answer is filtered: the in-process full session drops answers without a
    /// legal completion (goad, blocker minimums), the fast actor keeps the
    /// original pair. Burn and Rally have neither.
    fn prove_fast_actor_parity(deck_id: &str, seed: u64) {
        let episode_id = seed ^ 0xFA57_AC70_0000_0001;
        let deck_ids = [deck_id.to_string(), deck_id.to_string()];
        let mut full = RlEpisodeSessionV1::reset_with_decks_and_limits(
            episode_id,
            seed,
            4_096,
            524_288,
            deck_ids.clone(),
        )
        .unwrap();
        // FastActorResponseV1 deliberately has no serde/wire materialization.
        // JSONL bytes are therefore stabilized by an independent full-v5
        // replay, while the fast lane is compared below at exact core state,
        // candidate payload/order, counters, and terminal outcome.
        let mut full_jsonl_replay = RlEpisodeSessionV1::reset_with_decks_and_limits(
            episode_id,
            seed,
            4_096,
            524_288,
            deck_ids.clone(),
        )
        .unwrap();
        let mut fast = FastActorSessionV1::reset_with_decks_and_limits(
            episode_id, seed, 4_096, 524_288, deck_ids,
        )
        .unwrap();
        let mut clone_reference = fast.clone();
        let mut policy_rng = SplitMix64::seed(seed ^ 0xA66A_E6A7_E000_0005);
        let mut saw_attacker_inclusion = false;
        let mut saw_blocker_inclusion = false;

        for _ in 0..524_289 {
            let full_response = full.current_response();
            assert_eq!(
                serde_json::to_vec(&full_jsonl_replay.current_response()).unwrap(),
                serde_json::to_vec(&full_response).unwrap(),
                "{deck_id} independent full-v5 JSONL replay diverged before selection"
            );
            assert_eq!(
                fast.current_response(),
                clone_reference.current_response(),
                "{deck_id} in-place response diverged from clone reference"
            );
            assert_eq!(
                fast.state, clone_reference.state,
                "{deck_id} in-place state diverged from clone reference"
            );
            assert_eq!(
                fast.surface.harness_public_context(),
                clone_reference.surface.harness_public_context(),
                "{deck_id} in-place H2 context diverged from clone reference"
            );
            assert_eq!(
                fast.surface.privileged_scan_context().unwrap(),
                clone_reference.surface.privileged_scan_context().unwrap(),
                "{deck_id} in-place scan context diverged from clone reference"
            );
            assert_eq!(
                fast.privileged_core_environment_hash(),
                clone_reference.privileged_core_environment_hash(),
                "{deck_id} in-place core hash diverged from clone reference"
            );
            assert_eq!(full.state, fast.state, "{deck_id} state diverged");
            assert_eq!(
                full.surface.harness_public_context(),
                fast.surface.harness_public_context(),
                "{deck_id} public surface context diverged"
            );
            assert_eq!(
                full.surface.privileged_scan_context().unwrap(),
                fast.surface.privileged_scan_context().unwrap(),
                "{deck_id} private scan context diverged"
            );
            assert_eq!(full.environment_revision, fast.environment_revision);
            assert_eq!(full.policy_step_count, fast.policy_step_count);
            assert_eq!(full.physical_decision_count, fast.physical_decision_count);
            assert_eq!(full.diagnostic_state_hash(), fast.diagnostic_state_hash());
            assert_eq!(
                full.privileged_core_environment_hash(),
                fast.privileged_core_environment_hash(),
                "{deck_id} shared core environment hash diverged"
            );

            match (full_response, fast.current_response()) {
                (
                    RlSessionResponseV1::Terminal(full_terminal),
                    FastActorResponseV1::Terminal(fast_terminal),
                ) => {
                    assert_eq!(fast_terminal, full_terminal);
                    if deck_id == CANONICAL_RALLY_DECK_ID {
                        assert!(
                            saw_attacker_inclusion,
                            "Rally parity trace must exercise attacker decomposition"
                        );
                        assert!(
                            saw_blocker_inclusion,
                            "Rally parity trace must exercise blocker decomposition"
                        );
                    }
                    return;
                }
                (
                    RlSessionResponseV1::Decision(full_decision),
                    FastActorResponseV1::Decision(fast_decision),
                ) => {
                    assert_eq!(fast_decision.episode_id, full_decision.episode_id);
                    assert_eq!(fast_decision.step, full_decision.step);
                    assert_eq!(
                        fast_decision.physical_decision_id,
                        full_decision.physical_decision_id
                    );
                    assert_eq!(fast_decision.substep_index, full_decision.substep_index);
                    assert_eq!(fast_decision.substep_count, full_decision.substep_count);
                    assert_eq!(fast_decision.acting_player, full_decision.acting_player);
                    assert_eq!(
                        usize::try_from(fast_decision.legal_action_count).unwrap(),
                        full_decision.legal_actions.len()
                    );

                    let full_current = full.current.as_ref().unwrap();
                    let fast_current = fast.current.as_ref().unwrap();
                    assert_eq!(full_current.candidates.len(), fast_current.candidates.len());
                    for (wire, core) in full_current.candidates.iter().zip(&fast_current.candidates)
                    {
                        assert_eq!(wire.record.semantic, core.semantic);
                        assert_eq!(wire.policy_action, core.policy_action);
                    }
                    saw_attacker_inclusion |= fast_current.candidates.iter().any(|candidate| {
                        matches!(
                            candidate.semantic,
                            ActionSemanticV1::ChooseAttackerInclusion { .. }
                        )
                    });
                    saw_blocker_inclusion |= fast_current.candidates.iter().any(|candidate| {
                        matches!(
                            candidate.semantic,
                            ActionSemanticV1::ChooseBlockerInclusion { .. }
                        )
                    });
                    let selected_index = if matches!(
                        fast_current
                            .candidates
                            .get(1)
                            .map(|candidate| &candidate.semantic),
                        Some(
                            ActionSemanticV1::ChooseAttackerInclusion { include: true, .. }
                                | ActionSemanticV1::ChooseBlockerInclusion { include: true, .. }
                        )
                    ) {
                        1usize
                    } else {
                        (policy_rng.next_u64() % fast_current.candidates.len() as u64) as usize
                    };
                    let selected = &full_decision.legal_actions[selected_index];
                    let full_next = full
                        .step(
                            episode_id,
                            full_decision.step,
                            selected.selected_index,
                            &selected.stable_id,
                        )
                        .unwrap();
                    let replay_next = full_jsonl_replay
                        .step(
                            episode_id,
                            full_decision.step,
                            selected.selected_index,
                            &selected.stable_id,
                        )
                        .unwrap();
                    assert_eq!(
                        serde_json::to_vec(&replay_next).unwrap(),
                        serde_json::to_vec(&full_next).unwrap(),
                        "{deck_id} independent full-v5 JSONL replay diverged after selection"
                    );
                    let fast_next = fast
                        .step(
                            episode_id,
                            fast_decision.step,
                            u32::try_from(selected_index).unwrap(),
                        )
                        .unwrap();
                    let reference_next = clone_reference
                        .step_clone_reference(
                            episode_id,
                            fast_decision.step,
                            u32::try_from(selected_index).unwrap(),
                        )
                        .unwrap();
                    assert_eq!(
                        fast_next, reference_next,
                        "{deck_id} in-place next response diverged from clone reference"
                    );
                }
                _ => panic!("{deck_id} full and fast terminal states diverged"),
            }
        }
        panic!("{deck_id} fast actor parity trace exceeded its policy-step bound");
    }

    #[test]
    fn fast_actor_matches_full_v5_core_and_full_replay_jsonl_is_stable() {
        prove_fast_actor_parity(CANONICAL_BURN_DECK_ID, 81_701);
        prove_fast_actor_parity(CANONICAL_RALLY_DECK_ID, 81_702);
    }

    fn reset_in_suppression_audit_mode(
        episode_id: u64,
        env_seed: u64,
        deck_id: &str,
        mode: SuppressionAuditMode,
    ) -> RlEpisodeSessionV1 {
        RlEpisodeSessionV1::reset_with_decks_and_limits_profiled_in_audit_mode(
            episode_id,
            env_seed,
            4_096,
            524_288,
            [deck_id.to_string(), deck_id.to_string()],
            None,
            mode,
            ScanMenuV1::LegalAnswersOnly,
        )
        .unwrap()
    }

    fn prove_suppression_audit_mode_equivalence(deck_id: &str, seed: u64) {
        let episode_id = seed ^ 0xA11D_1700_0000_0001;
        let mut sessions = [
            reset_in_suppression_audit_mode(episode_id, seed, deck_id, SuppressionAuditMode::Full),
            reset_in_suppression_audit_mode(
                episode_id,
                seed,
                deck_id,
                SuppressionAuditMode::CountOnly,
            ),
            reset_in_suppression_audit_mode(episode_id, seed, deck_id, SuppressionAuditMode::Off),
        ];
        let mut policy_rng = SplitMix64::seed(seed ^ 0x50A1_CE00_0000_0005);
        let mut reached_terminal = false;
        let mut policy_steps_seen = 0u64;
        let mut midrun_hash_checkpoint_seen = false;

        for _ in 0..524_289 {
            let reference = sessions[0].current_response();
            let reference_bytes = serde_json::to_vec(&reference).unwrap();
            let reference_context = sessions[0].surface.harness_public_context();
            let compare_privileged_hashes = policy_steps_seen == 0
                || policy_steps_seen == 32
                || matches!(&reference, RlSessionResponseV1::Terminal(_));
            let reference_hashes = compare_privileged_hashes.then(|| {
                (
                    sessions[0].diagnostic_state_hash(),
                    sessions[0].privileged_environment_hash(),
                )
            });
            midrun_hash_checkpoint_seen |= policy_steps_seen == 32;

            for (index, session) in sessions.iter().enumerate().skip(1) {
                assert_eq!(
                    serde_json::to_vec(&session.current_response()).unwrap(),
                    reference_bytes,
                    "{deck_id} profile-off session response bytes diverged in audit mode {index}"
                );
                assert_eq!(
                    session.surface.harness_public_context(),
                    reference_context,
                    "{deck_id} public H2 context diverged in audit mode {index}"
                );
                if let Some((reference_state_hash, reference_environment_hash)) = reference_hashes {
                    assert_eq!(
                        session.diagnostic_state_hash(),
                        reference_state_hash,
                        "{deck_id} diagnostic state hash diverged in audit mode {index}"
                    );
                    assert_eq!(
                        session.privileged_environment_hash(),
                        reference_environment_hash,
                        "{deck_id} stable action/environment binding diverged in audit mode {index}"
                    );
                }
            }

            let RlSessionResponseV1::Decision(decision) = reference else {
                reached_terminal = true;
                break;
            };
            assert!(!decision.legal_actions.is_empty());
            let selected_index =
                (policy_rng.next_u64() % decision.legal_actions.len() as u64) as usize;
            let selected = &decision.legal_actions[selected_index];
            let expected_next = sessions[0]
                .step(
                    episode_id,
                    decision.step,
                    selected.selected_index,
                    &selected.stable_id,
                )
                .unwrap();
            let expected_next_bytes = serde_json::to_vec(&expected_next).unwrap();
            for (index, session) in sessions.iter_mut().enumerate().skip(1) {
                let next = session
                    .step(
                        episode_id,
                        decision.step,
                        selected.selected_index,
                        &selected.stable_id,
                    )
                    .unwrap();
                assert_eq!(
                    serde_json::to_vec(&next).unwrap(),
                    expected_next_bytes,
                    "{deck_id} decisions, actions, or stable ids diverged in audit mode {index}"
                );
            }
            policy_steps_seen = policy_steps_seen.saturating_add(1);
        }
        assert!(
            reached_terminal,
            "{deck_id} fixture did not reach a terminal response"
        );
        assert!(
            midrun_hash_checkpoint_seen,
            "{deck_id} fixture did not reach its privileged mid-run hash checkpoint"
        );

        let full_surface = sessions[0].surface.harness_surface();
        let count_surface = sessions[1].surface.harness_surface();
        let off_surface = sessions[2].surface.harness_surface();
        assert_eq!(
            count_surface.suppression_counts(),
            full_surface.suppression_counts(),
            "{deck_id} CountOnly reason counts must exactly match Full records"
        );
        assert_eq!(
            full_surface.suppression_counts().total(),
            full_surface.suppressions().len() as u64
        );
        assert!(
            !full_surface.suppressions().is_empty(),
            "{deck_id} fixture must exercise at least one suppression"
        );
        assert!(count_surface.suppressions().is_empty());
        assert_eq!(off_surface.suppression_counts().total(), 0);
        assert!(off_surface.suppressions().is_empty());
        assert_eq!(
            sessions[1].diagnostic_state_hash(),
            sessions[0].diagnostic_state_hash(),
            "{deck_id} terminal state hash differs for CountOnly"
        );
        assert_eq!(
            sessions[2].diagnostic_state_hash(),
            sessions[0].diagnostic_state_hash(),
            "{deck_id} terminal state hash differs for Off"
        );
    }

    #[test]
    fn suppression_audit_modes_are_byte_and_semantics_inert_for_burn_and_rally() {
        prove_suppression_audit_mode_equivalence(CANONICAL_BURN_DECK_ID, 71_501);
        prove_suppression_audit_mode_equivalence(CANONICAL_RALLY_DECK_ID, 71_502);
    }

    #[test]
    fn suppression_audit_mode_does_not_change_integrity_error_precedence() {
        for mode in [
            SuppressionAuditMode::Full,
            SuppressionAuditMode::CountOnly,
            SuppressionAuditMode::Off,
        ] {
            let episode_id = 71_503;
            let mut session =
                reset_in_suppression_audit_mode(episode_id, 19_991, CANONICAL_RALLY_DECK_ID, mode);
            let RlSessionResponseV1::Decision(decision) = session.current_response() else {
                panic!("Rally fixture must begin with a decision");
            };
            session.current.as_mut().unwrap().environment_revision += 1;
            let error = session
                .step(episode_id, decision.step, u32::MAX, "unknown-action")
                .unwrap_err();
            assert_eq!(error.code, RlSessionErrorCode::StaleEnvironmentBinding);
        }
    }

    fn flat_test_ref(state: &GameState, id: ObjectId) -> CardStableRefV1 {
        let object = state.objects.get(id);
        CardStableRefV1 {
            arena_id: id.0,
            card_db_id: object.card_def,
            owner: object.owner.into(),
            controller: object.controller.into(),
            zone: object.zone,
            zone_change_count: object.zone_change_count,
        }
    }

    fn flat_current_decision(session: &FastActorSessionV1) -> FastActorDecisionV1 {
        match session.current_response() {
            FastActorResponseV1::Decision(decision) => decision,
            FastActorResponseV1::Terminal(_) => {
                panic!("flat action fixture unexpectedly terminated")
            }
        }
    }

    fn flat_install_origin_decision(
        session: &mut FastActorSessionV1,
        origin_decision: PolicyDecisionV5,
    ) {
        let actor = origin_decision
            .actor(&session.state)
            .expect("flat origin fixture must be nonterminal");
        let (substep_index, substep_count) = origin_decision.substep();
        let decision_kind = match &origin_decision {
            PolicyDecisionV5::Surface(_) => FastActorDecisionKindV1::Surface,
            PolicyDecisionV5::AttackerInclusion { .. }
            | PolicyDecisionV5::AttackerTarget { .. } => FastActorDecisionKindV1::AttackerInclusion,
            PolicyDecisionV5::BlockerInclusion { .. } | PolicyDecisionV5::BlockerTarget { .. } => {
                FastActorDecisionKindV1::BlockerInclusion
            }
        };
        let candidates = core_policy_action_candidates_v5(&origin_decision, &session.state)
            .expect("flat origin fixture must produce canonical candidates");
        let current = session.current.as_mut().expect("flat fixture is active");
        current.actor = actor;
        current.decision_kind = decision_kind;
        current.origin_decision = origin_decision;
        current.substep_index = substep_index;
        current.substep_count = substep_count;
        current.candidates = candidates;
        flat_refresh_action_cache_fixture(session);
    }

    fn flat_refresh_action_cache_fixture(session: &mut FastActorSessionV1) {
        let mut current = session.current.take().expect("flat fixture is active");
        let reusable_cache = current.flat_action_cache.take();
        let cache = flat_build_action_cache_v1(session, &current, reusable_cache)
            .expect("flat fixture must produce a valid private cache");
        current.flat_action_cache = Some(cache);
        current.flat_action_cache_error = None;
        session.current = Some(current);
    }

    fn flat_publish_action_cache_error_fixture(
        session: &mut FastActorSessionV1,
        error: FlatActionDecisionSliceErrorV1,
    ) {
        let mut current = session.current.take().expect("flat fixture is active");
        assert!(current.flat_action_cache_error.is_none());
        assert!(session.flat_action_cache_spare.is_none());

        // Faithfully model the publication boundary after a prior decision's
        // successful cache was offered for vector-capacity reuse. A failed
        // build consumes and drops that reusable cache; it cannot become the
        // new decision's cache or return to the spare slot.
        session.flat_action_cache_spare = current.flat_action_cache.take();
        let consumed_reusable = session
            .flat_action_cache_spare
            .take()
            .expect("fixture begins with a successful reusable cache");
        drop(consumed_reusable);
        flat_install_action_cache_build_result_v1(&mut current, Err(error));
        session.current = Some(current);
    }

    #[test]
    fn flat_action_cached_build_error_preserves_fast_actor_and_snapshot_contract() {
        let mut session = fast_attacker_session(1, 16, 2_048);
        let decision = flat_current_decision(&session);
        let prior_binding = session
            .current
            .as_ref()
            .unwrap()
            .flat_action_cache
            .as_ref()
            .unwrap()
            .binding;
        let cached_error = FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic;
        flat_publish_action_cache_error_fixture(&mut session, cached_error);

        let current = session.current.as_ref().unwrap();
        assert!(current.flat_action_cache.is_none());
        assert_eq!(current.flat_action_cache_error, Some(cached_error));
        assert!(session.flat_action_cache_spare.is_none());

        let mut actions = [poison_flat_action(); 4];
        let mut refs = [poison_flat_ref(); 4];
        let mut objects = [poison_flat_object(); 4];
        let original_actions = actions;
        let original_refs = refs;
        let original_objects = objects;
        let mut stale = decision;
        stale.episode_id = stale.episode_id.wrapping_add(1);
        let stale_error = session
            .encode_current_flat_action_slice_v1(
                stale,
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            )
            .unwrap_err();
        assert_eq!(
            stale_error,
            FlatActionDecisionSliceErrorV1::StaleEpisodeBinding
        );
        assert_eq!(actions, original_actions);
        assert_eq!(refs, original_refs);
        assert_eq!(objects, original_objects);

        let mut stale = decision;
        stale.environment_revision = stale.environment_revision.wrapping_add(1);
        let stale_error = session
            .encode_current_flat_action_slice_v1(
                stale,
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            )
            .unwrap_err();
        assert_eq!(
            stale_error,
            FlatActionDecisionSliceErrorV1::StaleEnvironmentRevision
        );
        assert_eq!(actions, original_actions);
        assert_eq!(refs, original_refs);
        assert_eq!(objects, original_objects);

        let mut stale = decision;
        stale.step = stale.step.wrapping_add(1);
        let stale_error = session
            .encode_current_flat_action_slice_v1(
                stale,
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            )
            .unwrap_err();
        assert_eq!(
            stale_error,
            FlatActionDecisionSliceErrorV1::DecisionMetadataMismatch
        );
        assert_eq!(actions, original_actions);
        assert_eq!(refs, original_refs);
        assert_eq!(objects, original_objects);

        let encode_error = session
            .encode_current_flat_action_slice_v1(
                decision,
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            )
            .unwrap_err();
        assert_eq!(encode_error, cached_error);
        assert_eq!(actions, original_actions);
        assert_eq!(refs, original_refs);
        assert_eq!(objects, original_objects);

        let cloned = session.clone();
        assert_eq!(cloned.current, session.current);
        assert!(cloned.flat_action_cache_spare.is_none());
        assert_eq!(
            cloned
                .encode_current_flat_action_slice_v1(
                    decision,
                    &mut FlatActionDecisionSliceBuffersV1 {
                        actions: &mut actions,
                        refs: &mut refs,
                        objects: &mut objects,
                    },
                )
                .unwrap_err(),
            cached_error
        );
        assert_eq!(actions, original_actions);
        assert_eq!(refs, original_refs);
        assert_eq!(objects, original_objects);

        let snapshot = session.snapshot_v1();
        let before_state = session.state.clone();
        let before_current = session.current.clone();
        let before_response = session.current_response();
        let before_environment_revision = session.environment_revision;
        let before_policy_steps = session.policy_step_count;
        let before_physical_decisions = session.physical_decision_count;
        let consume_error = session
            .consume_current_flat_action_slice_v1(prior_binding, 0)
            .unwrap_err();
        assert_eq!(
            consume_error.code,
            RlSessionErrorCode::StaleEnvironmentBinding
        );
        assert_eq!(session.state, before_state);
        assert_eq!(session.current, before_current);
        assert_eq!(session.current_response(), before_response);
        assert_eq!(session.environment_revision, before_environment_revision);
        assert_eq!(session.policy_step_count, before_policy_steps);
        assert_eq!(session.physical_decision_count, before_physical_decisions);
        assert!(session.flat_action_cache_spare.is_none());

        session
            .step(decision.episode_id, decision.step, 1)
            .expect("generic FastActor step remains usable after a flat-cache failure");
        assert_eq!(session.policy_step_count, before_policy_steps + 1);
        assert!(session.flat_action_cache_spare.is_none());

        session.restore_v1(&snapshot);
        assert_eq!(session.state, before_state);
        assert_eq!(session.current, before_current);
        assert!(session.flat_action_cache_spare.is_none());
        assert_eq!(
            session
                .encode_current_flat_action_slice_v1(
                    decision,
                    &mut FlatActionDecisionSliceBuffersV1 {
                        actions: &mut actions,
                        refs: &mut refs,
                        objects: &mut objects,
                    },
                )
                .unwrap_err(),
            cached_error
        );
        assert_eq!(actions, original_actions);
        assert_eq!(refs, original_refs);
        assert_eq!(objects, original_objects);
        let restored_policy_steps = session.policy_step_count;
        session
            .step(decision.episode_id, decision.step, 1)
            .expect("restored generic FastActor step remains usable");
        assert_eq!(session.policy_step_count, restored_policy_steps + 1);
        assert!(session.flat_action_cache_spare.is_none());
    }

    #[test]
    fn flat_action_slice_encodes_and_consumes_detached_highway_robbery_cost_target() {
        use crate::engine::{self, Action};

        let forest = card_id_by_name("Forest").unwrap();
        let mut state =
            GameState::new_from_libraries(&[forest; 4], &[forest; 4], card_name, 82_120);
        state.step = Step::Main1;
        let source_card = card_id_by_name("Highway Robbery").unwrap();
        let source = state.objects.push(GameObject {
            card_def: source_card,
            name: "Highway Robbery".to_string(),
            owner: PlayerId::P0,
            controller: PlayerId::P0,
            zone: Zone::Hand,
            tapped: false,
            summoning_sick: false,
            damage: 0,
            counters: Counters::default(),
            attachments: Vec::new(),
            v4: ObjectStateV4::from_card_def(source_card),
            spell_copy_origin: None,
            plotted_turn: None,
            zone_change_count: 0,
        });
        state.players[0].hand.push(source);
        let first_land = add_battlefield_object(&mut state, PlayerId::P0, "Mountain");
        let second_land = add_battlefield_object(&mut state, PlayerId::P0, "Mountain");
        // Pay and resolve the actual registered {1}{R} spell through its
        // printed optional-cost program. Do not invent a stack origin, empty
        // consequence or selected spell form for the detached-source fixture.
        assert!(matches!(
            engine::advance_until_decision(&mut state),
            Decision::CastSpellOrPass {
                player: PlayerId::P0,
                ..
            }
        ));
        for land in [first_land, second_land] {
            engine::step(&mut state, Action::ActivateManaAbility(land)).unwrap();
        }
        engine::step(&mut state, Action::CastSpell(source)).unwrap();
        let mut offered = false;
        for _ in 0..16 {
            match engine::advance_until_decision(&mut state) {
                Decision::CastSpellOrPass { .. } => engine::step(&mut state, Action::Pass).unwrap(),
                Decision::ChooseOptionalCost {
                    player: PlayerId::P0,
                    sacrifice_payable: true,
                    ..
                } => {
                    offered = true;
                    break;
                }
                other => panic!("expected genuine Highway Robbery payment, got {other:?}"),
            }
        }
        assert!(offered);
        assert_eq!(state.players[0].mana_pool, [0; 6]);
        assert!(state.objects.get(first_land).tapped && state.objects.get(second_land).tapped);
        assert!(state.engine.event_history.iter().any(|event| matches!(event,
            crate::event::CommittedEvent::SpellCast { spell, controller: PlayerId::P0 } if *spell == source)));
        engine::step(
            &mut state,
            Action::ChooseOptionalCost(OptionalCostChoice::SacrificeLand),
        )
        .unwrap();
        assert!(matches!(engine::advance_until_decision(&mut state),
            Decision::ChooseCostTargets { source: actual, remaining: 1, candidates, .. }
            if actual == source && candidates == vec![first_land, second_land]));
        let payment = state
            .engine
            .pending_optional_cost_sacrifice
            .as_ref()
            .unwrap();
        assert_eq!(payment.spell_resume, Some((source, Zone::Graveyard)));
        assert_eq!(
            payment.then,
            EffectOp::DrawCards {
                player: crate::effect::PlayerRef::Controller,
                count: 2
            }
        );
        let selected_types = crate::source_type_hexproof_v1::current_types(&state, source).unwrap();
        assert_eq!(
            selected_types.card_types(),
            vec![crate::card_def::CardType::Sorcery]
        );
        // Explicit legacy-layout support primitive: detach only the genuine
        // resolving row. Its paid finalized origin and native continuation
        // remain unchanged, so departure still has selected-form authority.
        let detached = state.stack.pop().expect("actual resolving spell row");
        assert_eq!(detached.source, source);
        assert!(detached.v4.source_contract.is_some());
        assert!(state.stack.is_empty());
        assert_eq!(
            crate::source_type_hexproof_v1::current_types(&state, source).unwrap(),
            selected_types
        );
        let mut missing_form = state.clone();
        missing_form
            .objects
            .get_mut(source)
            .v4
            .spell_cast_origin
            .as_mut()
            .unwrap()
            .finalized_method = None;
        assert!(crate::source_type_hexproof_v1::current_types(&missing_form, source).is_err());

        let mut session = FastActorSessionV1::reset_with_limits(82_120, 41_120, 256, 32_768);
        session.state = state;
        session.surface = PolicySurfaceV5::new();
        session.environment_revision = 0;
        session.policy_step_count = 0;
        session.physical_decision_count = 0;
        session.current = None;
        session.flat_action_cache_spare = None;
        session.terminal = None;
        session.advance_to_decision_or_terminal();

        let decision = flat_current_decision(&session);
        assert_eq!(decision.legal_action_count, 2);
        let current = session.current.as_ref().unwrap();
        assert_eq!(current.flat_action_cache_error, None);
        let cache = current
            .flat_action_cache
            .as_ref()
            .expect("detached resolving source must be representable");
        assert_eq!(
            cache,
            &flat_action_reference_materialization_v1(&session, current)
                .expect("frozen on-demand materialization must admit the same rows")
        );

        let mut actions = [FlatActionCoreV1::default(); 4];
        let mut refs = [FlatActionRefV1::default(); 8];
        let mut objects = [FlatActionObjectV1::default(); 4];
        let encoded = session
            .encode_current_flat_action_slice_v1(
                decision,
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            )
            .unwrap();
        assert_eq!(encoded.active_action_count, 2);
        assert_eq!(encoded.active_ref_count, 4);
        assert_eq!(encoded.active_object_count, 3);
        assert!(actions[..2]
            .iter()
            .all(|action| action.kind == FlatActionKindV1::ChooseCostTarget));
        let source_rows: Vec<_> = refs[..4]
            .iter()
            .filter(|reference| reference.role == FlatActionRefRoleV1::Source)
            .map(|reference| objects[usize::from(reference.object_index)])
            .collect();
        assert_eq!(source_rows.len(), 2);
        assert!(source_rows.iter().all(|object| {
            object.group == FlatActionObjectGroupV1::Stack
                && object.actor_visible_ordinal == 0
                && object.zone == flat_zone_v1(Zone::Stack)
        }));

        let mut mismatched = session.clone();
        mismatched
            .state
            .engine
            .pending_optional_cost_sacrifice
            .as_mut()
            .unwrap()
            .spell_resume = None;
        let before_state = mismatched.state.clone();
        let before_response = mismatched.current_response();
        let encode_error = mismatched
            .encode_current_flat_action_slice_v1(
                decision,
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            )
            .unwrap_err();
        assert_eq!(
            encode_error,
            FlatActionDecisionSliceErrorV1::InvalidActionReference
        );
        let error = mismatched
            .consume_current_flat_action_slice_v1(encoded.binding, 0)
            .unwrap_err();
        assert_eq!(error.code, RlSessionErrorCode::StaleEnvironmentBinding);
        assert_eq!(mismatched.state, before_state);
        assert_eq!(mismatched.current_response(), before_response);

        session
            .consume_current_flat_action_slice_v1(encoded.binding, 0)
            .unwrap();
        assert_eq!(
            session.state.players[0].hand.len(),
            2,
            "the actual paid consequence draws two"
        );
        assert_eq!(session.state.objects.get(source).zone, Zone::Graveyard);
        assert!(session.state.players[0].graveyard.contains(&source));
        assert!(
            !session.state.players[0].battlefield.contains(&first_land)
                ^ !session.state.players[0].battlefield.contains(&second_land)
        );
    }

    #[test]
    fn flat_action_refs_only_cache_matches_frozen_arena_scan_reference() {
        let mut checked = 0_usize;
        let mut adversarial_fixture = None;
        for episode_offset in 0..8_u64 {
            let mut session = FastActorSessionV1::reset_with_decks_and_limits(
                82_100 + episode_offset,
                41_000 + episode_offset,
                256,
                32_768,
                [
                    CANONICAL_RALLY_DECK_ID.to_string(),
                    CANONICAL_RALLY_DECK_ID.to_string(),
                ],
            )
            .unwrap();
            for decision_index in 0..128_u64 {
                let FastActorResponseV1::Decision(decision) = session.current_response() else {
                    break;
                };
                let current = session.current.as_ref().unwrap();
                let reference = flat_action_reference_materialization_v1(&session, current)
                    .expect("frozen whole-arena reference must admit the live decision");
                let cached = current
                    .flat_action_cache
                    .as_ref()
                    .expect("live decision owns its private cache");
                assert_eq!(cached, &reference, "decision {checked}");
                flat_validate_action_cache_v1(&session, current, cached)
                    .expect("refs-only validation must admit the reference-equivalent cache");
                if adversarial_fixture.is_none() && !cached.refs.is_empty() {
                    adversarial_fixture = Some(session.clone());
                }
                let binding = cached.binding;
                checked += 1;
                let selected = u32::try_from(
                    (episode_offset * 131 + decision_index * 17)
                        % u64::from(decision.legal_action_count),
                )
                .unwrap();
                if matches!(
                    session
                        .consume_current_flat_action_slice_v1(binding, selected)
                        .unwrap(),
                    FastActorResponseV1::Terminal(_)
                ) {
                    break;
                }
            }
        }
        assert!(
            checked >= 128,
            "insufficient live Rally parity coverage: {checked}"
        );

        let mut corrupted = adversarial_fixture.expect("Rally parity walk must reach a reference");
        let referenced_id = {
            let current = corrupted.current.as_ref().unwrap();
            let actor: PlayerSeatV1 = current.actor.into();
            let mut referenced_id = None;
            for candidate in &current.candidates {
                flat_action_core_and_refs_v1(
                    &candidate.semantic,
                    actor,
                    0,
                    |_, _, _, reference| {
                        referenced_id.get_or_insert(ObjectId(reference.arena_id));
                        Ok(())
                    },
                )
                .unwrap();
            }
            referenced_id.expect("selected fixture has at least one reference")
        };
        let corrupted_card = corrupted
            .state
            .objects
            .get(referenced_id)
            .card_def
            .wrapping_add(1);
        corrupted.state.objects.get_mut(referenced_id).card_def = corrupted_card;
        let current = corrupted.current.as_ref().unwrap();
        let reference_error = flat_action_reference_preflight_v1(&corrupted, current).unwrap_err();
        let cached_error = flat_validate_action_cache_v1(
            &corrupted,
            current,
            current.flat_action_cache.as_ref().unwrap(),
        )
        .unwrap_err();
        assert_eq!(cached_error, reference_error);
        assert_eq!(
            cached_error,
            FlatActionDecisionSliceErrorV1::InvalidActionReference
        );
    }

    #[test]
    fn flat_action_encode_and_consume_do_not_rehash_the_current_decision() {
        let mut session = FastActorSessionV1::reset_with_decks_and_limits(
            82_109,
            41_109,
            256,
            32_768,
            [
                CANONICAL_RALLY_DECK_ID.to_string(),
                CANONICAL_RALLY_DECK_ID.to_string(),
            ],
        )
        .unwrap();
        let decision = flat_current_decision(&session);
        let mut actions = [FlatActionCoreV1::default(); 64];
        let mut refs = [FlatActionRefV1::default(); 256];
        let mut objects = [FlatActionObjectV1::default(); 128];

        reset_test_flat_action_commitment_constructions();
        let mut encoded = None;
        for _ in 0..16 {
            encoded = Some(
                session
                    .encode_current_flat_action_slice_v1(
                        decision,
                        &mut FlatActionDecisionSliceBuffersV1 {
                            actions: &mut actions,
                            refs: &mut refs,
                            objects: &mut objects,
                        },
                    )
                    .unwrap(),
            );
        }
        assert_eq!(test_flat_action_commitment_constructions(), 0);

        let probed = session
            .diagnostic_recompute_flat_action_commitment_v1()
            .unwrap();
        assert_eq!(probed, encoded.unwrap().binding.candidate_order_commitment);
        assert_eq!(test_flat_action_commitment_constructions(), 1);

        reset_test_flat_action_commitment_constructions();
        let binding = encoded.unwrap().binding;
        let response = session
            .consume_current_flat_action_slice_v1(
                binding,
                binding.legal_action_count.saturating_sub(1),
            )
            .unwrap();
        assert!(matches!(response, FastActorResponseV1::Decision(_)));
        // One hash constructs the newly published next decision. The consumed
        // decision's cached v1 commitment was not recomputed.
        assert_eq!(test_flat_action_commitment_constructions(), 1);
    }

    fn flat_test_core(
        semantic: &ActionSemanticV1,
        actor: PlayerSeatV1,
    ) -> Result<FlatActionCoreV1, FlatActionDecisionSliceErrorV1> {
        flat_action_core_and_refs_v1(semantic, actor, 0, |_, _, _, _| Ok(()))
    }

    fn poison_flat_action() -> FlatActionCoreV1 {
        FlatActionCoreV1 {
            kind: FlatActionKindV1::OrderTriggers,
            flags: u16::MAX,
            ability_index: u8::MAX,
            remaining: u8::MAX,
            mode_index: u8::MAX,
            mode_count: u8::MAX,
            option_index: u16::MAX,
            option_count: u16::MAX,
            selected_count: u16::MAX,
            min_targets: u16::MAX,
            max_targets: u16::MAX,
            number: i32::MIN,
            minimum: i32::MIN,
            maximum: i32::MAX,
            mana_choice: u8::MAX,
            color: u8::MAX,
            cast_mode: u8::MAX,
            cost_kind: u8::MAX,
            optional_cost_choice: u8::MAX,
            target_kind: u8::MAX,
            target_player: u8::MAX,
            ref_start: u32::MAX,
            ref_len: u16::MAX,
        }
    }

    fn poison_flat_ref() -> FlatActionRefV1 {
        FlatActionRefV1 {
            action_index: u32::MAX,
            role: FlatActionRefRoleV1::PendingSources,
            order_index: u16::MAX,
            associated_order: u16::MAX,
            card_token: u16::MAX,
            object_index: u16::MAX,
        }
    }

    fn poison_flat_object() -> FlatActionObjectV1 {
        FlatActionObjectV1 {
            card_token: u16::MAX,
            group: FlatActionObjectGroupV1::Command,
            actor_visible_ordinal: u16::MAX,
            owner_relative: u8::MAX,
            controller_relative: u8::MAX,
            zone: u8::MAX,
            zone_change_count: u32::MAX,
        }
    }

    #[test]
    fn flat_action_slice_preflights_capacity_and_preserves_poisoned_tails() {
        let session = FastActorSessionV1::reset_with_limits(81_001, 91, 128, 16_384);
        let decision = flat_current_decision(&session);
        let mut actions = vec![poison_flat_action(); 64];
        let mut refs = vec![poison_flat_ref(); 256];
        let mut objects = vec![poison_flat_object(); 128];
        let action_before = actions.clone();
        let refs_before = refs.clone();
        let objects_before = objects.clone();
        let mut buffers = FlatActionDecisionSliceBuffersV1 {
            actions: &mut actions,
            refs: &mut refs,
            objects: &mut objects,
        };
        let mut stale_episode = decision;
        stale_episode.episode_id -= 1;
        assert_eq!(
            session.encode_current_flat_action_slice_v1(stale_episode, &mut buffers),
            Err(FlatActionDecisionSliceErrorV1::StaleEpisodeBinding)
        );
        assert_eq!(actions, action_before);
        assert_eq!(refs, refs_before);
        assert_eq!(objects, objects_before);

        let mut wrong_step = decision;
        wrong_step.step += 1;
        let mut wrong_physical_id = decision;
        wrong_physical_id.physical_decision_id += 1;
        let mut wrong_substep_index = decision;
        wrong_substep_index.substep_index += 1;
        let mut wrong_substep_count = decision;
        wrong_substep_count.substep_count += 1;
        let mut wrong_actor = decision;
        wrong_actor.acting_player = match wrong_actor.acting_player {
            PlayerSeatV1::P0 => PlayerSeatV1::P1,
            PlayerSeatV1::P1 => PlayerSeatV1::P0,
        };
        let mut wrong_kind = decision;
        wrong_kind.decision_kind = FastActorDecisionKindV1::AttackerInclusion;
        let mut wrong_legal_count = decision;
        wrong_legal_count.legal_action_count += 1;
        for mismatch in [
            wrong_step,
            wrong_physical_id,
            wrong_substep_index,
            wrong_substep_count,
            wrong_actor,
            wrong_kind,
            wrong_legal_count,
        ] {
            assert_eq!(
                session.encode_current_flat_action_slice_v1(
                    mismatch,
                    &mut FlatActionDecisionSliceBuffersV1 {
                        actions: &mut actions,
                        refs: &mut refs,
                        objects: &mut objects,
                    },
                ),
                Err(FlatActionDecisionSliceErrorV1::DecisionMetadataMismatch)
            );
            assert_eq!(actions, action_before);
            assert_eq!(refs, refs_before);
            assert_eq!(objects, objects_before);
        }

        let mut buffers = FlatActionDecisionSliceBuffersV1 {
            actions: &mut actions,
            refs: &mut refs,
            objects: &mut objects,
        };
        let mut stale_revision = decision;
        stale_revision.environment_revision += 1;
        assert_eq!(
            session.encode_current_flat_action_slice_v1(stale_revision, &mut buffers),
            Err(FlatActionDecisionSliceErrorV1::StaleEnvironmentRevision)
        );
        assert_eq!(actions, action_before);
        assert_eq!(refs, refs_before);
        assert_eq!(objects, objects_before);

        let mut buffers = FlatActionDecisionSliceBuffersV1 {
            actions: &mut actions,
            refs: &mut refs,
            objects: &mut objects,
        };
        let encoded = session
            .encode_current_flat_action_slice_v1(decision, &mut buffers)
            .unwrap();
        assert!(encoded.active_action_count > 0);
        assert!(encoded.active_ref_count > 0);
        assert!(encoded.active_object_count > 0);
        assert_eq!(
            &actions[encoded.active_action_count as usize..],
            &action_before[encoded.active_action_count as usize..]
        );
        assert_eq!(
            &refs[encoded.active_ref_count as usize..],
            &refs_before[encoded.active_ref_count as usize..]
        );
        assert_eq!(
            &objects[usize::from(encoded.active_object_count)..],
            &objects_before[usize::from(encoded.active_object_count)..]
        );

        let action_required = encoded.active_action_count as usize;
        let ref_required = encoded.active_ref_count as usize;
        let object_required = usize::from(encoded.active_object_count);
        for missing in 0..3 {
            let mut short_actions = vec![poison_flat_action(); action_required];
            let mut short_refs = vec![poison_flat_ref(); ref_required];
            let mut short_objects = vec![poison_flat_object(); object_required];
            match missing {
                0 => {
                    short_actions.pop();
                }
                1 => {
                    short_refs.pop();
                }
                2 => {
                    short_objects.pop();
                }
                _ => unreachable!(),
            };
            let actions_before = short_actions.clone();
            let refs_before = short_refs.clone();
            let objects_before = short_objects.clone();
            let mut buffers = FlatActionDecisionSliceBuffersV1 {
                actions: &mut short_actions,
                refs: &mut short_refs,
                objects: &mut short_objects,
            };
            let error = session
                .encode_current_flat_action_slice_v1(decision, &mut buffers)
                .unwrap_err();
            assert!(matches!(
                (missing, error),
                (
                    0,
                    FlatActionDecisionSliceErrorV1::InsufficientActionCapacity { .. }
                ) | (
                    1,
                    FlatActionDecisionSliceErrorV1::InsufficientRefCapacity { .. }
                ) | (
                    2,
                    FlatActionDecisionSliceErrorV1::InsufficientObjectCapacity { .. }
                )
            ));
            assert_eq!(short_actions, actions_before);
            assert_eq!(short_refs, refs_before);
            assert_eq!(short_objects, objects_before);
        }
    }

    #[test]
    fn flat_action_slice_consume_binds_every_field_and_snapshot_revision() {
        let mut session = FastActorSessionV1::reset_with_limits(81_029, 129, 128, 16_384);
        let decision_a = flat_current_decision(&session);
        let mut actions = [FlatActionCoreV1::default(); 64];
        let mut refs = [FlatActionRefV1::default(); 256];
        let mut objects = [FlatActionObjectV1::default(); 128];
        let encoded_a = session
            .encode_current_flat_action_slice_v1(
                decision_a,
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            )
            .unwrap();
        let binding_a = encoded_a.binding;
        let response_before = session.current_response();
        let state_hash_before = session.diagnostic_state_hash();
        let environment_hash_before = session.privileged_core_environment_hash();

        let mut corruptions = Vec::new();
        macro_rules! corrupt_binding {
            ($field:ident) => {{
                let mut binding = binding_a;
                binding.$field = binding.$field.wrapping_add(1);
                corruptions.push(binding);
            }};
        }
        corrupt_binding!(slice_version);
        corrupt_binding!(ref_role_mapping_version);
        corrupt_binding!(card_token_mapping_version);
        corrupt_binding!(candidate_commitment_version);
        corrupt_binding!(card_db_hash);
        corrupt_binding!(episode_id);
        corrupt_binding!(environment_revision);
        corrupt_binding!(bound_policy_step_count);
        corrupt_binding!(physical_decision_id);
        corrupt_binding!(bound_physical_decision_count);
        corrupt_binding!(substep_index);
        corrupt_binding!(substep_count);
        corrupt_binding!(acting_player);
        corrupt_binding!(decision_kind);
        corrupt_binding!(legal_action_count);
        let mut corrupt_commitment = binding_a;
        corrupt_commitment.candidate_order_commitment[7] ^= 0x80;
        corruptions.push(corrupt_commitment);

        for binding in corruptions {
            let error = session
                .consume_current_flat_action_slice_v1(binding, 0)
                .unwrap_err();
            assert_eq!(error.code, RlSessionErrorCode::StaleEnvironmentBinding);
            assert_eq!(session.current_response(), response_before);
            assert_eq!(session.diagnostic_state_hash(), state_hash_before);
            assert_eq!(
                session.privileged_core_environment_hash(),
                environment_hash_before
            );
        }

        let error = session
            .consume_current_flat_action_slice_v1(binding_a, binding_a.legal_action_count)
            .unwrap_err();
        assert_eq!(error.code, RlSessionErrorCode::SelectedIndexOutOfRange);
        assert_eq!(session.current_response(), response_before);
        assert_eq!(session.diagnostic_state_hash(), state_hash_before);

        let snapshot_a = session.snapshot_v1();
        let selected_pass = binding_a.legal_action_count - 1;
        let expected_after_a = session
            .consume_current_flat_action_slice_v1(binding_a, selected_pass)
            .unwrap();
        let FastActorResponseV1::Decision(decision_b) = session.current_response() else {
            panic!("pass fixture unexpectedly terminated")
        };
        let encoded_b = session
            .encode_current_flat_action_slice_v1(
                decision_b,
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            )
            .unwrap();
        assert_ne!(encoded_b.binding, binding_a);

        session.restore_v1(&snapshot_a);
        let restored_hash = session.privileged_core_environment_hash();
        let error = session
            .consume_current_flat_action_slice_v1(encoded_b.binding, 0)
            .unwrap_err();
        assert_eq!(error.code, RlSessionErrorCode::StaleEnvironmentBinding);
        assert_eq!(session.privileged_core_environment_hash(), restored_hash);
        assert_eq!(
            session
                .consume_current_flat_action_slice_v1(binding_a, selected_pass)
                .unwrap(),
            expected_after_a
        );
    }

    #[test]
    fn flat_action_slice_rejects_origin_context_drift_before_publish() {
        use crate::effect::EffectOp;
        use crate::trigger::PendingTrigger;

        let assert_rejected = |session: &FastActorSessionV1| {
            let mut actions = [poison_flat_action(); 16];
            let mut refs = [poison_flat_ref(); 32];
            let mut objects = [poison_flat_object(); 16];
            let actions_before = actions;
            let refs_before = refs;
            let objects_before = objects;
            assert_eq!(
                session.encode_current_flat_action_slice_v1(
                    flat_current_decision(session),
                    &mut FlatActionDecisionSliceBuffersV1 {
                        actions: &mut actions,
                        refs: &mut refs,
                        objects: &mut objects,
                    },
                ),
                Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation)
            );
            assert_eq!(actions, actions_before);
            assert_eq!(refs, refs_before);
            assert_eq!(objects, objects_before);
        };

        let mut target_base = FastActorSessionV1::reset_with_limits(81_030, 130, 128, 16_384);
        let actor_id = target_base.current.as_ref().unwrap().actor;
        let opponent = actor_id.opponent();
        let hand = target_base.state.players[actor_id.index()].hand.clone();
        flat_install_origin_decision(
            &mut target_base,
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::ChooseTargets {
                player: actor_id,
                spell: hand[0],
                remaining: 1,
                legal_targets: vec![Target::Player(opponent)],
                can_finish: false,
            })),
        );
        let mut wrong_target_source = target_base.clone();
        let wrong_source = flat_test_ref(&wrong_target_source.state, hand[1]);
        let ActionSemanticV1::ChooseTarget { source, .. } =
            &mut wrong_target_source.current.as_mut().unwrap().candidates[0].semantic
        else {
            unreachable!()
        };
        *source = wrong_source;
        assert_rejected(&wrong_target_source);

        let mut wrong_remaining = target_base;
        let ActionSemanticV1::ChooseTarget { remaining, .. } =
            &mut wrong_remaining.current.as_mut().unwrap().candidates[0].semantic
        else {
            unreachable!()
        };
        *remaining = 2;
        assert_rejected(&wrong_remaining);

        let mut effect_base = FastActorSessionV1::reset_with_limits(81_031, 131, 128, 16_384);
        let actor_id = effect_base.current.as_ref().unwrap().actor;
        let hand = effect_base.state.players[actor_id.index()].hand.clone();
        flat_install_origin_decision(
            &mut effect_base,
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::ChooseEffectTargets {
                player: actor_id,
                source: hand[0],
                selected_count: 0,
                min_targets: 1,
                max_targets: 2,
                legal_targets: vec![Target::Player(actor_id)],
                can_finish: false,
            })),
        );
        let mut wrong_effect_counts = effect_base.clone();
        let ActionSemanticV1::ChooseEffectTarget {
            selected_count,
            max_targets,
            ..
        } = &mut wrong_effect_counts.current.as_mut().unwrap().candidates[0].semantic
        else {
            unreachable!()
        };
        *selected_count = 1;
        *max_targets = 3;
        assert_rejected(&wrong_effect_counts);

        let mut wrong_effect_source = effect_base;
        let replacement = flat_test_ref(&wrong_effect_source.state, hand[1]);
        let ActionSemanticV1::ChooseEffectTarget { source, .. } =
            &mut wrong_effect_source.current.as_mut().unwrap().candidates[0].semantic
        else {
            unreachable!()
        };
        *source = replacement;
        assert_rejected(&wrong_effect_source);

        for (episode_id, retarget) in [(81_032, false), (81_033, true)] {
            let mut copy = FastActorSessionV1::reset_with_limits(episode_id, 132, 128, 16_384);
            let actor_id = copy.current.as_ref().unwrap().actor;
            let hand = copy.state.players[actor_id.index()].hand.clone();
            let origin = if retarget {
                Decision::ChooseSpellCopyRetarget {
                    player: actor_id,
                    copy: hand[0],
                }
            } else {
                Decision::ChooseSpellCopyPayment {
                    player: actor_id,
                    spell: hand[0],
                }
            };
            flat_install_origin_decision(
                &mut copy,
                PolicyDecisionV5::Surface(SurfaceDecision::Decision(origin)),
            );
            let replacement = flat_test_ref(&copy.state, hand[1]);
            match &mut copy.current.as_mut().unwrap().candidates[0].semantic {
                ActionSemanticV1::ChooseSpellCopyPayment { source, .. }
                | ActionSemanticV1::ChooseSpellCopyRetarget { source, .. } => {
                    *source = replacement;
                }
                _ => unreachable!(),
            }
            assert_rejected(&copy);
        }

        let mut madness = FastActorSessionV1::reset_with_limits(81_034, 134, 128, 16_384);
        let actor_id = madness.current.as_ref().unwrap().actor;
        let exiled = madness.state.players[actor_id.index()].hand[..2].to_vec();
        for object_id in &exiled {
            madness.state.players[actor_id.index()]
                .hand
                .retain(|candidate| candidate != object_id);
            madness.state.exile.push(*object_id);
            let object = madness.state.objects.get_mut(*object_id);
            object.zone = Zone::Exile;
            object.zone_change_count += 1;
        }
        flat_install_origin_decision(
            &mut madness,
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::ChooseMadnessCast {
                player: actor_id,
                card: exiled[0],
            })),
        );
        let replacement = flat_test_ref(&madness.state, exiled[1]);
        for candidate in &mut madness.current.as_mut().unwrap().candidates {
            let ActionSemanticV1::ChooseMadnessCast { card, .. } = &mut candidate.semantic else {
                unreachable!()
            };
            *card = replacement.clone();
        }
        assert_rejected(&madness);

        let mut triggers = FastActorSessionV1::reset_with_limits(81_035, 135, 128, 16_384);
        let actor_id = triggers.current.as_ref().unwrap().actor;
        let hand = triggers.state.players[actor_id.index()].hand.clone();
        let pending = hand[..3]
            .iter()
            .map(|source| PendingTrigger {
                controller: actor_id,
                source: *source,
                granted_by: None,
                effect: EffectOp::Sequence(Vec::new()),
                is_madness_offer: false,
                kicked: false,
                target_spec: crate::card_def::TargetSpec::None,
                targets: Vec::new(),
                target_contracts: Vec::new(),
                placement_ordered: false,
                source_contract: None,
                optional_additional_cost_paid: None,
                paid_cost_refs: Vec::new(),
            })
            .collect();
        flat_install_origin_decision(
            &mut triggers,
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::OrderTriggers {
                player: actor_id,
                pending,
            })),
        );
        let replacement = flat_test_ref(&triggers.state, hand[3]);
        let ActionSemanticV1::OrderTriggers {
            pending_sources, ..
        } = &mut triggers.current.as_mut().unwrap().candidates[5].semantic
        else {
            unreachable!()
        };
        *pending_sources.first_mut().unwrap() = replacement;
        assert_eq!(
            flat_trigger_order_rank_v1(&[2, 0, 1]),
            Some(5),
            "fixture must exercise a non-self-inverse permutation"
        );
        assert_rejected(&triggers);
    }

    #[test]
    fn flat_action_slice_failure_preserves_a_prior_successful_encoding() {
        use crate::engine::Action;
        use crate::surface::SurfaceAction;

        let mut session = FastActorSessionV1::reset_with_limits(81_036, 136, 128, 16_384);
        let actor = session.current.as_ref().unwrap().actor;
        let spell = session.state.players[actor.index()].hand[0];
        flat_install_origin_decision(
            &mut session,
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::ChooseSpellMode {
                player: actor,
                spell,
                mode_count: 2,
                legal_modes: vec![0, 1],
            })),
        );
        let mut actions = [poison_flat_action(); 8];
        let mut refs = [poison_flat_ref(); 8];
        let mut objects = [poison_flat_object(); 8];
        session
            .encode_current_flat_action_slice_v1(
                flat_current_decision(&session),
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            )
            .unwrap();
        let actions_after_success = actions;
        let refs_after_success = refs;
        let objects_after_success = objects;

        let mut malformed_range = session.clone();
        let ActionSemanticV1::ChooseSpellMode { mode_count, .. } =
            &mut malformed_range.current.as_mut().unwrap().candidates[0].semantic
        else {
            unreachable!()
        };
        *mode_count = 0;
        assert_eq!(
            malformed_range.encode_current_flat_action_slice_v1(
                flat_current_decision(&malformed_range),
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            ),
            Err(FlatActionDecisionSliceErrorV1::InvalidActionRange)
        );
        assert_eq!(actions, actions_after_success);
        assert_eq!(refs, refs_after_success);
        assert_eq!(objects, objects_after_success);

        let mut mismatched_pair = session;
        mismatched_pair.current.as_mut().unwrap().candidates[0].policy_action =
            PolicyActionV5::Surface(SurfaceAction::Action(Action::Pass));
        assert_eq!(
            mismatched_pair.encode_current_flat_action_slice_v1(
                flat_current_decision(&mismatched_pair),
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            ),
            Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation)
        );
        assert_eq!(actions, actions_after_success);
        assert_eq!(refs, refs_after_success);
        assert_eq!(objects, objects_after_success);
    }

    #[test]
    fn flat_action_slice_reuses_long_buffers_across_actor_and_episode_without_tail_leakage() {
        let mut long = FastActorSessionV1::reset_with_limits(81_037, 137, 128, 16_384);
        let long_actor = long.current.as_ref().unwrap().actor;
        let hand = long.state.players[long_actor.index()].hand.clone();
        flat_install_origin_decision(
            &mut long,
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::ChooseEffectTargets {
                player: long_actor,
                source: hand[0],
                selected_count: 0,
                min_targets: 1,
                max_targets: 5,
                legal_targets: hand[1..5].iter().copied().map(Target::Object).collect(),
                can_finish: false,
            })),
        );
        let mut actions = [poison_flat_action(); 16];
        let mut refs = [poison_flat_ref(); 32];
        let mut objects = [poison_flat_object(); 16];
        let encoded_long = long
            .encode_current_flat_action_slice_v1(
                flat_current_decision(&long),
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            )
            .unwrap();
        assert_eq!(encoded_long.active_action_count, 4);
        assert_eq!(encoded_long.active_ref_count, 8);
        assert_eq!(encoded_long.active_object_count, 5);
        let actions_after_long = actions;
        let refs_after_long = refs;
        let objects_after_long = objects;

        let mut short = FastActorSessionV1::reset_with_limits(81_038, 138, 128, 16_384);
        let short_actor = long_actor.opponent();
        flat_install_origin_decision(
            &mut short,
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::CastSpellOrPass {
                player: short_actor,
                castable_spells: Vec::new(),
                mana_abilities: Vec::new(),
                land_drops: Vec::new(),
                activatable_abilities: Vec::new(),
                plot_actions: Vec::new(),
            })),
        );
        let encoded_short = short
            .encode_current_flat_action_slice_v1(
                flat_current_decision(&short),
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            )
            .unwrap();
        assert_eq!(encoded_short.active_action_count, 1);
        assert_eq!(encoded_short.active_ref_count, 0);
        assert_eq!(encoded_short.active_object_count, 0);
        assert_ne!(
            encoded_short.binding.episode_id,
            encoded_long.binding.episode_id
        );
        assert_ne!(
            encoded_short.binding.acting_player,
            encoded_long.binding.acting_player
        );
        assert_eq!(&actions[1..], &actions_after_long[1..]);
        assert_eq!(refs, refs_after_long);
        assert_eq!(objects, objects_after_long);

        let mut fresh_actions = [FlatActionCoreV1::default(); 16];
        let mut fresh_refs = [FlatActionRefV1::default(); 32];
        let mut fresh_objects = [FlatActionObjectV1::default(); 16];
        let fresh = short
            .encode_current_flat_action_slice_v1(
                flat_current_decision(&short),
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut fresh_actions,
                    refs: &mut fresh_refs,
                    objects: &mut fresh_objects,
                },
            )
            .unwrap();
        assert_eq!(fresh, encoded_short);
        assert_eq!(fresh_actions[0], actions[0]);
    }

    #[test]
    fn flat_action_slice_rejects_hidden_reference_before_publish() {
        use crate::engine::Action;
        use crate::surface::SurfaceAction;

        let mut session = FastActorSessionV1::reset_with_limits(81_005, 95, 128, 16_384);
        let actor_id = session.current.as_ref().unwrap().actor;
        let actor: PlayerSeatV1 = actor_id.into();
        let hidden_id = session.state.players[actor_id.opponent().index()].library[0];
        let hidden = flat_test_ref(&session.state, hidden_id);
        session.current.as_mut().unwrap().candidates = vec![CorePolicyActionCandidateV1 {
            semantic: ActionSemanticV1::CastSpell {
                actor,
                source: hidden,
            },
            policy_action: PolicyActionV5::Surface(SurfaceAction::Action(Action::CastSpell(
                hidden_id,
            ))),
        }];
        let decision = flat_current_decision(&session);

        let mut actions = [poison_flat_action(); 2];
        let mut refs = [poison_flat_ref(); 2];
        let mut objects = [poison_flat_object(); 2];
        let actions_before = actions;
        let refs_before = refs;
        let objects_before = objects;
        let error = session
            .encode_current_flat_action_slice_v1(
                decision,
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            )
            .unwrap_err();
        assert_eq!(error, FlatActionDecisionSliceErrorV1::HiddenActionReference);
        assert_eq!(actions, actions_before);
        assert_eq!(refs, refs_before);
        assert_eq!(objects, objects_before);
    }

    #[test]
    fn flat_action_slice_rejects_every_stable_ref_identity_mismatch_before_publish() {
        use crate::engine::Action;
        use crate::surface::SurfaceAction;

        let base_session = FastActorSessionV1::reset_with_limits(81_010, 104, 128, 16_384);
        let actor_id = base_session.current.as_ref().unwrap().actor;
        let actor: PlayerSeatV1 = actor_id.into();
        let object_id = base_session.state.players[actor_id.index()].hand[0];
        let base = flat_test_ref(&base_session.state, object_id);
        let mut bad_arena = base.clone();
        bad_arena.arena_id = u32::MAX;
        let mut bad_card = base.clone();
        bad_card.card_db_id = bad_card.card_db_id.wrapping_add(1);
        let mut bad_owner = base.clone();
        bad_owner.owner = actor_id.opponent().into();
        let mut bad_controller = base.clone();
        bad_controller.controller = actor_id.opponent().into();
        let mut bad_zone = base.clone();
        bad_zone.zone = Zone::Battlefield;
        let mut bad_incarnation = base;
        bad_incarnation.zone_change_count += 1;

        for reference in [
            bad_arena,
            bad_card,
            bad_owner,
            bad_controller,
            bad_zone,
            bad_incarnation,
        ] {
            let mut session = base_session.clone();
            session.current.as_mut().unwrap().candidates = vec![CorePolicyActionCandidateV1 {
                semantic: ActionSemanticV1::CastSpell {
                    actor,
                    source: reference.clone(),
                },
                policy_action: PolicyActionV5::Surface(SurfaceAction::Action(Action::CastSpell(
                    ObjectId(reference.arena_id),
                ))),
            }];
            let mut actions = [poison_flat_action(); 2];
            let mut refs = [poison_flat_ref(); 2];
            let mut objects = [poison_flat_object(); 2];
            let actions_before = actions;
            let refs_before = refs;
            let objects_before = objects;
            assert_eq!(
                session.encode_current_flat_action_slice_v1(
                    flat_current_decision(&session),
                    &mut FlatActionDecisionSliceBuffersV1 {
                        actions: &mut actions,
                        refs: &mut refs,
                        objects: &mut objects,
                    },
                ),
                Err(FlatActionDecisionSliceErrorV1::InvalidActionReference)
            );
            assert_eq!(actions, actions_before);
            assert_eq!(refs, refs_before);
            assert_eq!(objects, objects_before);
        }
    }

    #[test]
    fn flat_action_slice_preserves_candidate_order_and_canonical_object_order() {
        use crate::engine::Action;
        use crate::surface::SurfaceAction;

        let mut session = FastActorSessionV1::reset_with_limits(81_006, 96, 128, 16_384);
        let actor_id = session.current.as_ref().unwrap().actor;
        let actor: PlayerSeatV1 = actor_id.into();
        let hand = &session.state.players[actor_id.index()].hand;
        let first = flat_test_ref(&session.state, hand[0]);
        let second = flat_test_ref(&session.state, hand[1]);
        session.current.as_mut().unwrap().candidates = vec![
            CorePolicyActionCandidateV1 {
                semantic: ActionSemanticV1::CastSpell {
                    actor,
                    source: first,
                },
                policy_action: PolicyActionV5::Surface(SurfaceAction::Action(Action::CastSpell(
                    hand[0],
                ))),
            },
            CorePolicyActionCandidateV1 {
                semantic: ActionSemanticV1::CastSpell {
                    actor,
                    source: second,
                },
                policy_action: PolicyActionV5::Surface(SurfaceAction::Action(Action::CastSpell(
                    hand[1],
                ))),
            },
            CorePolicyActionCandidateV1 {
                semantic: ActionSemanticV1::Pass { actor },
                policy_action: PolicyActionV5::Surface(SurfaceAction::Action(Action::Pass)),
            },
        ];
        session.current.as_mut().unwrap().origin_decision =
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::CastSpellOrPass {
                player: actor_id,
                castable_spells: vec![hand[0], hand[1]],
                mana_abilities: Vec::new(),
                land_drops: Vec::new(),
                activatable_abilities: Vec::new(),
                plot_actions: Vec::new(),
            }));
        flat_refresh_action_cache_fixture(&mut session);
        let mut reordered = session.clone();
        reordered.current.as_mut().unwrap().candidates.swap(0, 1);
        let PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::CastSpellOrPass {
            castable_spells,
            ..
        })) = &mut reordered.current.as_mut().unwrap().origin_decision
        else {
            unreachable!()
        };
        castable_spells.swap(0, 1);
        flat_refresh_action_cache_fixture(&mut reordered);
        let decision = flat_current_decision(&session);
        let reordered_decision = flat_current_decision(&reordered);

        let mut actions_a = [FlatActionCoreV1::default(); 3];
        let mut refs_a = [FlatActionRefV1::default(); 2];
        let mut objects_a = [FlatActionObjectV1::default(); 2];
        let mut actions_b = actions_a;
        let mut refs_b = refs_a;
        let mut objects_b = objects_a;
        let encoded_a = session
            .encode_current_flat_action_slice_v1(
                decision,
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions_a,
                    refs: &mut refs_a,
                    objects: &mut objects_a,
                },
            )
            .unwrap();
        let encoded_b = reordered
            .encode_current_flat_action_slice_v1(
                reordered_decision,
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions_b,
                    refs: &mut refs_b,
                    objects: &mut objects_b,
                },
            )
            .unwrap();

        assert_ne!(
            encoded_a.binding.candidate_order_commitment,
            encoded_b.binding.candidate_order_commitment
        );
        let mut binding_a = encoded_a.binding;
        let mut binding_b = encoded_b.binding;
        binding_a.candidate_order_commitment = [0; 16];
        binding_b.candidate_order_commitment = [0; 16];
        assert_eq!(binding_a, binding_b);
        assert_eq!(encoded_a.active_action_count, encoded_b.active_action_count);
        assert_eq!(encoded_a.active_ref_count, encoded_b.active_ref_count);
        assert_eq!(encoded_a.active_object_count, encoded_b.active_object_count);
        assert_eq!(objects_a, objects_b);
        assert_eq!(
            [actions_a[0].kind, actions_a[1].kind, actions_a[2].kind],
            [
                FlatActionKindV1::CastSpell,
                FlatActionKindV1::CastSpell,
                FlatActionKindV1::Pass
            ]
        );
        assert_eq!(
            [actions_b[0].kind, actions_b[1].kind, actions_b[2].kind],
            [
                FlatActionKindV1::CastSpell,
                FlatActionKindV1::CastSpell,
                FlatActionKindV1::Pass
            ]
        );
        assert_eq!([refs_a[0].object_index, refs_a[1].object_index], [0, 1]);
        assert_eq!([refs_b[0].object_index, refs_b[1].object_index], [1, 0]);
        assert_eq!([refs_a[0].action_index, refs_a[1].action_index], [0, 1]);
        assert_eq!([refs_b[0].action_index, refs_b[1].action_index], [0, 1]);

        let state_hash_before = session.diagnostic_state_hash();
        let environment_hash_before = session.privileged_core_environment_hash();
        let error = session
            .consume_current_flat_action_slice_v1(encoded_b.binding, 0)
            .unwrap_err();
        assert_eq!(error.code, RlSessionErrorCode::StaleEnvironmentBinding);
        assert_eq!(session.diagnostic_state_hash(), state_hash_before);
        assert_eq!(
            session.privileged_core_environment_hash(),
            environment_hash_before
        );
    }

    #[test]
    fn flat_action_slice_is_inert_to_unknown_opponent_library_identity() {
        let session = FastActorSessionV1::reset_with_decks_and_limits(
            81_002,
            92,
            128,
            16_384,
            [
                CANONICAL_RALLY_DECK_ID.to_string(),
                CANONICAL_RALLY_DECK_ID.to_string(),
            ],
        )
        .unwrap();
        let actor = session.current.as_ref().unwrap().actor;
        let opponent = actor.opponent();
        assert!(
            session.state.library_knowledge[actor.index()][opponent.index()].is_empty(),
            "reset fixture unexpectedly knows opponent library identities"
        );
        let mut mutated = session.clone();
        let first = mutated.state.players[opponent.index()].library[0];
        let second = mutated.state.players[opponent.index()].library[1];
        let first_card = mutated.state.objects.get(first).card_def;
        let second_card = mutated.state.objects.get(second).card_def;
        mutated.state.objects.get_mut(first).card_def = second_card;
        mutated.state.objects.get_mut(second).card_def = first_card;

        let mut actions_a = vec![FlatActionCoreV1::default(); 64];
        let mut refs_a = vec![FlatActionRefV1::default(); 256];
        let mut objects_a = vec![FlatActionObjectV1::default(); 128];
        let mut actions_b = actions_a.clone();
        let mut refs_b = refs_a.clone();
        let mut objects_b = objects_a.clone();
        let decision_a = flat_current_decision(&session);
        let decision_b = flat_current_decision(&mutated);
        let encoded_a = session
            .encode_current_flat_action_slice_v1(
                decision_a,
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions_a,
                    refs: &mut refs_a,
                    objects: &mut objects_a,
                },
            )
            .unwrap();
        let encoded_b = mutated
            .encode_current_flat_action_slice_v1(
                decision_b,
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions_b,
                    refs: &mut refs_b,
                    objects: &mut objects_b,
                },
            )
            .unwrap();
        assert_eq!(encoded_a, encoded_b);
        assert_eq!(
            &actions_a[..encoded_a.active_action_count as usize],
            &actions_b[..encoded_b.active_action_count as usize]
        );
        assert_eq!(
            &refs_a[..encoded_a.active_ref_count as usize],
            &refs_b[..encoded_b.active_ref_count as usize]
        );
        assert_eq!(
            &objects_a[..usize::from(encoded_a.active_object_count)],
            &objects_b[..usize::from(encoded_b.active_object_count)]
        );
    }

    #[test]
    fn flat_action_slice_is_inert_to_unknown_opponent_hand_identity() {
        let session = FastActorSessionV1::reset_with_limits(81_008, 102, 128, 16_384);
        let actor = session.current.as_ref().unwrap().actor;
        let opponent = actor.opponent();
        assert!(session.state.hand_knowledge[actor.index()][opponent.index()].is_empty());
        let mut mutated = session.clone();
        let first = mutated.state.players[opponent.index()].hand[0];
        let second = mutated.state.players[opponent.index()].hand[1];
        let first_card = mutated.state.objects.get(first).card_def;
        let second_card = mutated.state.objects.get(second).card_def;
        mutated.state.objects.get_mut(first).card_def = second_card;
        mutated.state.objects.get_mut(second).card_def = first_card;

        let mut actions_a = [FlatActionCoreV1::default(); 64];
        let mut refs_a = [FlatActionRefV1::default(); 256];
        let mut objects_a = [FlatActionObjectV1::default(); 128];
        let mut actions_b = actions_a;
        let mut refs_b = refs_a;
        let mut objects_b = objects_a;
        let encoded_a = session
            .encode_current_flat_action_slice_v1(
                flat_current_decision(&session),
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions_a,
                    refs: &mut refs_a,
                    objects: &mut objects_a,
                },
            )
            .unwrap();
        let encoded_b = mutated
            .encode_current_flat_action_slice_v1(
                flat_current_decision(&mutated),
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions_b,
                    refs: &mut refs_b,
                    objects: &mut objects_b,
                },
            )
            .unwrap();
        assert_eq!(encoded_a, encoded_b);
        assert_eq!(
            &actions_a[..encoded_a.active_action_count as usize],
            &actions_b[..encoded_b.active_action_count as usize]
        );
        assert_eq!(
            &refs_a[..encoded_a.active_ref_count as usize],
            &refs_b[..encoded_b.active_ref_count as usize]
        );
        assert_eq!(
            &objects_a[..usize::from(encoded_a.active_object_count)],
            &objects_b[..usize::from(encoded_b.active_object_count)]
        );
    }

    #[test]
    fn flat_action_slice_admits_only_actor_known_hand_and_library_refs() {
        use crate::engine::Action;
        use crate::surface::SurfaceAction;

        let mut session = FastActorSessionV1::reset_with_limits(81_009, 103, 128, 16_384);
        let actor_id = session.current.as_ref().unwrap().actor;
        let opponent = actor_id.opponent();
        let actor: PlayerSeatV1 = actor_id.into();
        let source_id = session.state.players[actor_id.index()].hand[0];
        let known_hand_id = session.state.players[opponent.index()].hand[0];
        let known_opponent_library_id = session.state.players[opponent.index()].library[0];
        let known_self_library_id = session.state.players[actor_id.index()].library[0];
        session
            .state
            .reveal_hand_card(actor_id, opponent, known_hand_id)
            .unwrap();
        session.state.reveal_library_top(actor_id, opponent, 1);
        session.state.reveal_library_top(actor_id, actor_id, 1);
        let source = flat_test_ref(&session.state, source_id);
        let known_hand = flat_test_ref(&session.state, known_hand_id);
        let known_opponent_library = flat_test_ref(&session.state, known_opponent_library_id);
        let known_self_library = flat_test_ref(&session.state, known_self_library_id);
        session.current.as_mut().unwrap().candidates = vec![
            CorePolicyActionCandidateV1 {
                semantic: ActionSemanticV1::ChooseEffectTarget {
                    actor,
                    source: source.clone(),
                    target: TargetRefV1::Object { object: known_hand },
                    selected_count: 0,
                    min_targets: 1,
                    max_targets: 4,
                },
                policy_action: PolicyActionV5::Surface(SurfaceAction::Action(
                    Action::ChooseEffectTarget(Target::Object(known_hand_id)),
                )),
            },
            CorePolicyActionCandidateV1 {
                semantic: ActionSemanticV1::ChooseEffectTarget {
                    actor,
                    source: source.clone(),
                    target: TargetRefV1::Object {
                        object: known_self_library,
                    },
                    selected_count: 0,
                    min_targets: 1,
                    max_targets: 4,
                },
                policy_action: PolicyActionV5::Surface(SurfaceAction::Action(
                    Action::ChooseEffectTarget(Target::Object(known_self_library_id)),
                )),
            },
            CorePolicyActionCandidateV1 {
                semantic: ActionSemanticV1::ChooseEffectTarget {
                    actor,
                    source,
                    target: TargetRefV1::Object {
                        object: known_opponent_library,
                    },
                    selected_count: 0,
                    min_targets: 1,
                    max_targets: 4,
                },
                policy_action: PolicyActionV5::Surface(SurfaceAction::Action(
                    Action::ChooseEffectTarget(Target::Object(known_opponent_library_id)),
                )),
            },
        ];
        session.current.as_mut().unwrap().origin_decision =
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::ChooseEffectTargets {
                player: actor_id,
                source: source_id,
                selected_count: 0,
                min_targets: 1,
                max_targets: 4,
                legal_targets: vec![
                    Target::Object(known_hand_id),
                    Target::Object(known_self_library_id),
                    Target::Object(known_opponent_library_id),
                ],
                can_finish: false,
            }));
        flat_refresh_action_cache_fixture(&mut session);
        let mut actions = [FlatActionCoreV1::default(); 3];
        let mut refs = [FlatActionRefV1::default(); 6];
        let mut objects = [FlatActionObjectV1::default(); 4];
        let encoded = session
            .encode_current_flat_action_slice_v1(
                flat_current_decision(&session),
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            )
            .unwrap();
        assert_eq!(encoded.active_ref_count, 6);
        assert_eq!(encoded.active_object_count, 4);
        assert_eq!(
            objects.map(|object| object.group),
            [
                FlatActionObjectGroupV1::SelfHand,
                FlatActionObjectGroupV1::KnownOpponentHand,
                FlatActionObjectGroupV1::KnownSelfLibrary,
                FlatActionObjectGroupV1::KnownOpponentLibrary,
            ]
        );
        assert!(objects
            .iter()
            .all(|object| object.actor_visible_ordinal == 0));
        assert_eq!(encoded.binding.card_db_hash, KERNEL_CARDDB_HASH);
        assert_eq!(
            encoded.binding.card_token_mapping_version,
            FLAT_ACTION_CARD_TOKEN_MAPPING_VERSION_V1
        );
    }

    /// Regression test for the second panel-stopping crash: a formal
    /// five-deck BO3 evaluator run (and two later engineering crash-sweep
    /// hits) failed `StaleEnvironmentBinding: frozen sideboard play policy:
    /// V3 actor-visible encoding: InvalidReference` on a decision that
    /// legally targeted a card the acting player had already seen revealed
    /// in the opponent's hand -- a plainly *known* reference, unlike the
    /// combat-residue bug's hidden-zone one.
    ///
    /// `state.hand_knowledge` entries are kept in ascending `ObjectId`
    /// (arena id) order, not reveal order (`state.rs`'s `reveal_hand_card`
    /// and `transfer_library_knowledge_to_hand` both `sort_by_key(|entry|
    /// entry.object)` after inserting). `register_objects`
    /// (`flat_policy_v2.rs`) does not register each `KnownOpponentHand` row
    /// at that raw arena-id position: it runs the whole group through
    /// `canonical_known_hand_cards` first, which sorts by (card_db_id
    /// lexical, controller, owner, zone) instead, so the model row order is
    /// independent of incidental arena-id assignment. This function's
    /// `Zone::Hand` (non-owner) arm used to report the raw arena-id
    /// position instead of that same canonical position, so whenever two
    /// known-hand cards have a card_db_id whose canonical order differs
    /// from their arena-id order, the action's reported ordinal could
    /// never match the registered row: the same error class as the
    /// combat-residue bug (a projection using a laxer or differently-keyed
    /// rule than the V3 registry), from a different projection.
    /// `known_opponent_hand_canonical_ordinal_v1` now mirrors
    /// `canonical_known_hand_cards`'s exact ordering, keyed by object
    /// identity plus incarnation rather than by array position, so it
    /// lands on the same row `register_objects` does.
    #[test]
    fn known_opponent_hand_arena_order_mismatch_does_not_break_v3_action_encoding() {
        use crate::flat_policy_v2::FlatScoringOwnedBuffersV2;
        use crate::flat_policy_v3::FlatDecisionEncoderV3;

        let mut session = FastActorSessionV1::reset_with_limits(81_050, 141, 128, 16_384);
        session.flat_action_contract_mode = FlatActionContractModeV1::V3;
        let actor_id = session.current.as_ref().unwrap().actor;
        let opponent = actor_id.opponent();

        // Force two distinct incarnations in the opponent's hand: `higher`
        // gets a larger card_db_id than `lower`. `higher` is
        // `opponent_hand[0]` and `lower` is `opponent_hand[1]`; opening
        // hands are dealt by `draw_card` popping the front of a
        // post-shuffle library (arena ids assigned contiguously in that
        // same library order, per `GameState::new_from_libraries_with_
        // starting_player_v1`) and pushing onto hand, so `higher` has the
        // smaller ObjectId (arena id) than `lower` by construction --
        // regardless of which order they are revealed in below.
        // `state.hand_knowledge`'s raw order is always ascending arena id
        // ([higher, lower] here), while canonical order (by card_db_id) is
        // [lower, higher] -- the exact mismatch the crashing matches hit.
        let opponent_hand = session.state.players[opponent.index()].hand.clone();
        assert!(opponent_hand.len() >= 2, "fixture hand must hold two cards");
        let higher = opponent_hand[0];
        let lower = opponent_hand[1];
        session.state.objects.get_mut(higher).card_def = 100;
        session.state.objects.get_mut(lower).card_def = 1;
        session
            .state
            .reveal_hand_card(actor_id, opponent, higher)
            .unwrap();
        session
            .state
            .reveal_hand_card(actor_id, opponent, lower)
            .unwrap();
        assert_eq!(
            session.state.hand_knowledge[actor_id.index()][opponent.index()]
                .iter()
                .map(|entry| entry.object)
                .collect::<Vec<_>>(),
            vec![higher, lower],
            "raw hand_knowledge order is always ascending arena id (higher before \
             lower), regardless of reveal call order"
        );

        let own_source = session.state.players[actor_id.index()].hand[0];
        let origin_decision =
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::ChooseEffectTargets {
                player: actor_id,
                source: own_source,
                selected_count: 0,
                min_targets: 1,
                max_targets: 1,
                legal_targets: vec![Target::Object(lower)],
                can_finish: false,
            }));
        let (substep_index, substep_count) = origin_decision.substep();
        let candidates =
            core_policy_action_candidates_v5(&origin_decision, &session.state).unwrap();
        {
            let current = session.current.as_mut().unwrap();
            current.actor = actor_id;
            current.decision_kind = FastActorDecisionKindV1::Surface;
            current.origin_decision = origin_decision;
            current.substep_index = substep_index;
            current.substep_count = substep_count;
            current.candidates = candidates;
        }
        let mut current = session.current.take().unwrap();
        let result = flat_action_v3::prepare_and_build_v3(&session, &mut current);
        flat_install_action_cache_build_result_v2(&mut current, result);
        session.current = Some(current);

        let FastActorResponseV1::Decision(expected) = session.current_response() else {
            panic!("fixture must present a live decision");
        };
        let mut objects = Vec::new();
        let mut relations = Vec::new();
        let mut object_subtypes = Vec::new();
        let mut ability_uses = Vec::new();
        let mut goads = Vec::new();
        let mut completed_dungeons = Vec::new();
        let mut effect_subtype_changes = Vec::new();
        let mut context_path_elements = Vec::new();
        let mut actions = Vec::new();
        let mut action_refs = Vec::new();
        session
            .encode_current_flat_scoring_decision_owned_v3(
                expected,
                &mut FlatDecisionEncoderV3::default(),
                &mut FlatScoringOwnedBuffersV2 {
                    objects: &mut objects,
                    relations: &mut relations,
                    object_subtypes: &mut object_subtypes,
                    ability_uses: &mut ability_uses,
                    goads: &mut goads,
                    completed_dungeons: &mut completed_dungeons,
                    effect_subtype_changes: &mut effect_subtype_changes,
                    context_path_elements: &mut context_path_elements,
                    actions: &mut actions,
                    action_refs: &mut action_refs,
                },
            )
            .expect(
                "a legal target on a known, arena-order-mismatched opponent hand card \
                 must encode",
            );
    }

    /// Regression test for adversarial-review finding 6a on the arena-order
    /// fix above: two known opponent-hand cards can share a `card_db_id`,
    /// tying their `canonical_json_u16_lexical_key_v1` key (and their
    /// `canonical_relative_seat_order_v1` and zone keys too, since both are
    /// the opponent's own cards sitting in `Zone::Hand`).
    /// `known_opponent_hand_canonical_ordinal_v1`'s `keyed.sort_by_key` is a
    /// stable sort, so tied entries must keep `hand_knowledge`'s raw
    /// (ascending arena-id) relative order, exactly as
    /// `canonical_known_hand_cards` (`flat_policy_v2.rs`) preserves that
    /// same raw order for its own ties.
    #[test]
    fn known_opponent_hand_duplicate_card_db_ids_keep_stable_order() {
        use crate::flat_policy_v2::FlatScoringOwnedBuffersV2;
        use crate::flat_policy_v3::FlatDecisionEncoderV3;

        let mut session = FastActorSessionV1::reset_with_limits(81_060, 141, 128, 16_384);
        session.flat_action_contract_mode = FlatActionContractModeV1::V3;
        let actor_id = session.current.as_ref().unwrap().actor;
        let opponent = actor_id.opponent();

        let opponent_hand = session.state.players[opponent.index()].hand.clone();
        assert!(
            opponent_hand.len() >= 3,
            "fixture hand must hold three cards"
        );
        // `first` and `second` share a card_db_id, tying every canonical
        // sort key; `third` gets a strictly smaller card_db_id so it
        // canonically sorts ahead of the tied pair. `first` is
        // opponent_hand[0] and `second` is opponent_hand[1], so `first` has
        // the smaller arena id by construction (see the arena-order test
        // above), which is the raw order the stable sort must preserve for
        // the tie.
        let first = opponent_hand[0];
        let second = opponent_hand[1];
        let third = opponent_hand[2];
        session.state.objects.get_mut(first).card_def = 7;
        session.state.objects.get_mut(second).card_def = 7;
        session.state.objects.get_mut(third).card_def = 2;
        // Reveal out of arena-id order to reconfirm (as the arena-order
        // test does) that raw hand_knowledge order never depends on reveal
        // call order.
        session
            .state
            .reveal_hand_card(actor_id, opponent, third)
            .unwrap();
        session
            .state
            .reveal_hand_card(actor_id, opponent, second)
            .unwrap();
        session
            .state
            .reveal_hand_card(actor_id, opponent, first)
            .unwrap();
        assert_eq!(
            session.state.hand_knowledge[actor_id.index()][opponent.index()]
                .iter()
                .map(|entry| entry.object)
                .collect::<Vec<_>>(),
            vec![first, second, third],
            "raw hand_knowledge order is always ascending arena id"
        );

        // Canonical order: third (card_db_id 2) sorts first; first and
        // second are tied (card_db_id 7) and must keep their raw relative
        // order (first before second).
        {
            let state = &session.state;
            assert_eq!(
                known_opponent_hand_canonical_ordinal_v1(
                    state,
                    actor_id,
                    opponent,
                    third,
                    state.objects.get(third).zone_change_count,
                ),
                Some(0),
                "the strictly smaller card_db_id sorts first"
            );
            assert_eq!(
                known_opponent_hand_canonical_ordinal_v1(
                    state,
                    actor_id,
                    opponent,
                    first,
                    state.objects.get(first).zone_change_count,
                ),
                Some(1),
                "tied with second, first keeps its raw arena-id order"
            );
            assert_eq!(
                known_opponent_hand_canonical_ordinal_v1(
                    state,
                    actor_id,
                    opponent,
                    second,
                    state.objects.get(second).zone_change_count,
                ),
                Some(2),
                "tied with first, second keeps its raw arena-id order"
            );
        }

        // Cross-check through the public entry point the fixed match arm
        // calls: `flat_visible_action_object_components_v1` must report the
        // same tie-broken ordinal for `second`.
        let second_object = session.state.objects.get(second);
        let second_reference = CardStableRefV1 {
            arena_id: second.0,
            card_db_id: second_object.card_def,
            owner: second_object.owner.into(),
            controller: second_object.controller.into(),
            zone: second_object.zone,
            zone_change_count: second_object.zone_change_count,
        };
        let components =
            flat_visible_action_object_components_v1(&session.state, actor_id, &second_reference)
                .expect("second is a known, live opponent hand card");
        assert_eq!(components.group, FlatActionObjectGroupV1::KnownOpponentHand);
        assert_eq!(components.actor_visible_ordinal, 2);

        // Drive the real production path against the tied card.
        let own_source = session.state.players[actor_id.index()].hand[0];
        let origin_decision =
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::ChooseEffectTargets {
                player: actor_id,
                source: own_source,
                selected_count: 0,
                min_targets: 1,
                max_targets: 1,
                legal_targets: vec![Target::Object(second)],
                can_finish: false,
            }));
        let (substep_index, substep_count) = origin_decision.substep();
        let candidates =
            core_policy_action_candidates_v5(&origin_decision, &session.state).unwrap();
        {
            let current = session.current.as_mut().unwrap();
            current.actor = actor_id;
            current.decision_kind = FastActorDecisionKindV1::Surface;
            current.origin_decision = origin_decision;
            current.substep_index = substep_index;
            current.substep_count = substep_count;
            current.candidates = candidates;
        }
        let mut current = session.current.take().unwrap();
        let result = flat_action_v3::prepare_and_build_v3(&session, &mut current);
        flat_install_action_cache_build_result_v2(&mut current, result);
        session.current = Some(current);

        let FastActorResponseV1::Decision(expected) = session.current_response() else {
            panic!("fixture must present a live decision");
        };
        let mut objects = Vec::new();
        let mut relations = Vec::new();
        let mut object_subtypes = Vec::new();
        let mut ability_uses = Vec::new();
        let mut goads = Vec::new();
        let mut completed_dungeons = Vec::new();
        let mut effect_subtype_changes = Vec::new();
        let mut context_path_elements = Vec::new();
        let mut actions = Vec::new();
        let mut action_refs = Vec::new();
        session
            .encode_current_flat_scoring_decision_owned_v3(
                expected,
                &mut FlatDecisionEncoderV3::default(),
                &mut FlatScoringOwnedBuffersV2 {
                    objects: &mut objects,
                    relations: &mut relations,
                    object_subtypes: &mut object_subtypes,
                    ability_uses: &mut ability_uses,
                    goads: &mut goads,
                    completed_dungeons: &mut completed_dungeons,
                    effect_subtype_changes: &mut effect_subtype_changes,
                    context_path_elements: &mut context_path_elements,
                    actions: &mut actions,
                    action_refs: &mut action_refs,
                },
            )
            .expect("a legal target on a tied-card_db_id opponent hand card must encode");
    }

    /// Regression test for adversarial-review finding 6b on the arena-order
    /// fix above: a revealed opponent-hand card can leave the hand (cast,
    /// discarded, put onto the battlefield, ...) after being revealed.
    /// `state.forget_hand_object` (called by every hand-leaving transition,
    /// e.g. `move_hand_to_battlefield`) purges that object's
    /// `hand_knowledge` entries for every observer, so
    /// `known_opponent_hand_canonical_ordinal_v1` must recompute the
    /// remaining cards' canonical ordinals over the smaller surviving set on
    /// every call (it is never cached) rather than reporting a position
    /// left over from while the departed card was still present.
    #[test]
    fn known_opponent_hand_ordinals_survive_a_card_leaving_hand() {
        use crate::flat_policy_v2::FlatScoringOwnedBuffersV2;
        use crate::flat_policy_v3::FlatDecisionEncoderV3;

        let mut session = FastActorSessionV1::reset_with_limits(81_070, 141, 128, 16_384);
        session.flat_action_contract_mode = FlatActionContractModeV1::V3;
        let actor_id = session.current.as_ref().unwrap().actor;
        let opponent = actor_id.opponent();

        let opponent_hand = session.state.players[opponent.index()].hand.clone();
        assert!(
            opponent_hand.len() >= 3,
            "fixture hand must hold three cards"
        );
        // Ascending arena id by construction: departing < remaining_low <
        // remaining_high.
        let departing = opponent_hand[0];
        let remaining_low = opponent_hand[1];
        let remaining_high = opponent_hand[2];
        session.state.objects.get_mut(departing).card_def = 30;
        session.state.objects.get_mut(remaining_low).card_def = 10;
        session.state.objects.get_mut(remaining_high).card_def = 50;
        for &card in &[departing, remaining_low, remaining_high] {
            session
                .state
                .reveal_hand_card(actor_id, opponent, card)
                .unwrap();
        }

        // Before `departing` leaves: canonical order by card_db_id is
        // remaining_low(10) < departing(30) < remaining_high(50), so
        // remaining_high starts in the last slot.
        {
            let state = &session.state;
            assert_eq!(
                known_opponent_hand_canonical_ordinal_v1(
                    state,
                    actor_id,
                    opponent,
                    remaining_high,
                    state.objects.get(remaining_high).zone_change_count,
                ),
                Some(2),
                "remaining_high starts in the last canonical slot"
            );
        }

        // `departing` leaves the hand through a real production zone-change
        // path; its hand_knowledge entries are purged for every observer.
        assert!(session.state.move_hand_to_battlefield(opponent, departing));
        assert!(
            !session.state.hand_knowledge[actor_id.index()][opponent.index()]
                .iter()
                .any(|entry| entry.object == departing),
            "a departed card must not linger in hand_knowledge"
        );

        // After `departing` leaves: only remaining_low(10) and
        // remaining_high(50) are left, so remaining_high's canonical
        // position must shift down from 2 to 1, not stay stale at 2 or
        // point past the end of the shrunk set.
        {
            let state = &session.state;
            assert_eq!(
                known_opponent_hand_canonical_ordinal_v1(
                    state,
                    actor_id,
                    opponent,
                    remaining_low,
                    state.objects.get(remaining_low).zone_change_count,
                ),
                Some(0),
            );
            assert_eq!(
                known_opponent_hand_canonical_ordinal_v1(
                    state,
                    actor_id,
                    opponent,
                    remaining_high,
                    state.objects.get(remaining_high).zone_change_count,
                ),
                Some(1),
                "remaining_high's canonical position must shift down after departing \
                 leaves, not stay stale"
            );
        }

        // Drive the real production path against one of the surviving
        // cards.
        let own_source = session.state.players[actor_id.index()].hand[0];
        let origin_decision =
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::ChooseEffectTargets {
                player: actor_id,
                source: own_source,
                selected_count: 0,
                min_targets: 1,
                max_targets: 1,
                legal_targets: vec![Target::Object(remaining_high)],
                can_finish: false,
            }));
        let (substep_index, substep_count) = origin_decision.substep();
        let candidates =
            core_policy_action_candidates_v5(&origin_decision, &session.state).unwrap();
        {
            let current = session.current.as_mut().unwrap();
            current.actor = actor_id;
            current.decision_kind = FastActorDecisionKindV1::Surface;
            current.origin_decision = origin_decision;
            current.substep_index = substep_index;
            current.substep_count = substep_count;
            current.candidates = candidates;
        }
        let mut current = session.current.take().unwrap();
        let result = flat_action_v3::prepare_and_build_v3(&session, &mut current);
        flat_install_action_cache_build_result_v2(&mut current, result);
        session.current = Some(current);

        let FastActorResponseV1::Decision(expected) = session.current_response() else {
            panic!("fixture must present a live decision");
        };
        let mut objects = Vec::new();
        let mut relations = Vec::new();
        let mut object_subtypes = Vec::new();
        let mut ability_uses = Vec::new();
        let mut goads = Vec::new();
        let mut completed_dungeons = Vec::new();
        let mut effect_subtype_changes = Vec::new();
        let mut context_path_elements = Vec::new();
        let mut actions = Vec::new();
        let mut action_refs = Vec::new();
        session
            .encode_current_flat_scoring_decision_owned_v3(
                expected,
                &mut FlatDecisionEncoderV3::default(),
                &mut FlatScoringOwnedBuffersV2 {
                    objects: &mut objects,
                    relations: &mut relations,
                    object_subtypes: &mut object_subtypes,
                    ability_uses: &mut ability_uses,
                    goads: &mut goads,
                    completed_dungeons: &mut completed_dungeons,
                    effect_subtype_changes: &mut effect_subtype_changes,
                    context_path_elements: &mut context_path_elements,
                    actions: &mut actions,
                    action_refs: &mut action_refs,
                },
            )
            .expect(
                "a legal target on a surviving known opponent hand card must encode \
                 after another revealed card left the hand",
            );
    }

    // Adversarial-review finding 6c on the arena-order fix above asked for a
    // regression test covering an in-place incarnation bump
    // (`zone_change_count` increment) of a *known* (revealed) hand card
    // that stays in `Zone::Hand` throughout. This case is skipped for lack
    // of a reachable path to exercise:
    //   - Every `object.zone_change_count += 1` outside test-only code
    //     (`state.rs`'s `draw_card` and `move_hand_to_battlefield`;
    //     `engine.rs`'s `begin_cast`'s zone-finalizer and `move_to_stack`)
    //     sits in the same block as an `object.zone = <different zone>`
    //     assignment, i.e. it accompanies a real zone change away from
    //     `Hand`, never an in-place bump while the card stays put.
    //   - `event.rs`'s generic `commit_zone_change` (every `MoveObject`
    //     effect leaf) is not itself zone-guarded against `from_zone ==
    //     to_zone == Hand`, but no card program in this pool ever issues a
    //     same-zone-to-hand move, and `commit_zone_change` unconditionally
    //     calls `state.forget_hand_object(id)` before the move regardless
    //     of `to_zone`, so even a hypothetical same-zone move would forget
    //     the object's `hand_knowledge` entries rather than carry a bumped
    //     incarnation forward as still-known. Only `reveal_hand_card` and
    //     the draw-time `transfer_library_knowledge_to_hand` (re)populate
    //     `hand_knowledge`, and neither runs from `commit_zone_change`.
    // `known_opponent_hand_ordinals_survive_a_card_leaving_hand` above
    // already covers the adjacent "hand_knowledge shrinks out from under a
    // computed ordinal" risk for the zone-changing case.

    /// Regression test for adversarial-review finding 6d on the arena-order
    /// fix above: the fix must hold in both `hand_knowledge` directions, not
    /// just the direction the original crash-derived fixture happened to
    /// exercise (every seed `FastActorSessionV1::reset_with_limits` can
    /// build starts with P0 to act, so the arena-order test above only ever
    /// exercises P0 observing P1). This drives the identical mismatch with
    /// the seats swapped: P1 is the acting player observing P0's hand.
    #[test]
    fn known_opponent_hand_ordinals_hold_for_p1_observing_p0() {
        use crate::flat_policy_v2::FlatScoringOwnedBuffersV2;
        use crate::flat_policy_v3::FlatDecisionEncoderV3;

        let mut session = FastActorSessionV1::reset_with_limits(81_080, 141, 128, 16_384);
        session.flat_action_contract_mode = FlatActionContractModeV1::V3;
        let actor_id = PlayerId::P1;
        let opponent = PlayerId::P0;

        let opponent_hand = session.state.players[opponent.index()].hand.clone();
        assert!(opponent_hand.len() >= 2, "fixture hand must hold two cards");
        let higher = opponent_hand[0];
        let lower = opponent_hand[1];
        session.state.objects.get_mut(higher).card_def = 100;
        session.state.objects.get_mut(lower).card_def = 1;
        session
            .state
            .reveal_hand_card(actor_id, opponent, higher)
            .unwrap();
        session
            .state
            .reveal_hand_card(actor_id, opponent, lower)
            .unwrap();
        assert_eq!(
            session.state.hand_knowledge[actor_id.index()][opponent.index()]
                .iter()
                .map(|entry| entry.object)
                .collect::<Vec<_>>(),
            vec![higher, lower],
            "raw hand_knowledge order is always ascending arena id (higher before \
             lower), regardless of reveal call order"
        );

        {
            let state = &session.state;
            assert_eq!(
                known_opponent_hand_canonical_ordinal_v1(
                    state,
                    actor_id,
                    opponent,
                    lower,
                    state.objects.get(lower).zone_change_count,
                ),
                Some(0),
                "P1 observing P0: lower's smaller card_db_id sorts first canonically"
            );
            assert_eq!(
                known_opponent_hand_canonical_ordinal_v1(
                    state,
                    actor_id,
                    opponent,
                    higher,
                    state.objects.get(higher).zone_change_count,
                ),
                Some(1),
            );
        }

        let own_source = session.state.players[actor_id.index()].hand[0];
        let origin_decision =
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::ChooseEffectTargets {
                player: actor_id,
                source: own_source,
                selected_count: 0,
                min_targets: 1,
                max_targets: 1,
                legal_targets: vec![Target::Object(lower)],
                can_finish: false,
            }));
        let (substep_index, substep_count) = origin_decision.substep();
        let candidates =
            core_policy_action_candidates_v5(&origin_decision, &session.state).unwrap();
        {
            let current = session.current.as_mut().unwrap();
            current.actor = actor_id;
            current.decision_kind = FastActorDecisionKindV1::Surface;
            current.origin_decision = origin_decision;
            current.substep_index = substep_index;
            current.substep_count = substep_count;
            current.candidates = candidates;
        }
        let mut current = session.current.take().unwrap();
        let result = flat_action_v3::prepare_and_build_v3(&session, &mut current);
        flat_install_action_cache_build_result_v2(&mut current, result);
        session.current = Some(current);

        let FastActorResponseV1::Decision(expected) = session.current_response() else {
            panic!("fixture must present a live decision");
        };
        let mut objects = Vec::new();
        let mut relations = Vec::new();
        let mut object_subtypes = Vec::new();
        let mut ability_uses = Vec::new();
        let mut goads = Vec::new();
        let mut completed_dungeons = Vec::new();
        let mut effect_subtype_changes = Vec::new();
        let mut context_path_elements = Vec::new();
        let mut actions = Vec::new();
        let mut action_refs = Vec::new();
        session
            .encode_current_flat_scoring_decision_owned_v3(
                expected,
                &mut FlatDecisionEncoderV3::default(),
                &mut FlatScoringOwnedBuffersV2 {
                    objects: &mut objects,
                    relations: &mut relations,
                    object_subtypes: &mut object_subtypes,
                    ability_uses: &mut ability_uses,
                    goads: &mut goads,
                    completed_dungeons: &mut completed_dungeons,
                    effect_subtype_changes: &mut effect_subtype_changes,
                    context_path_elements: &mut context_path_elements,
                    actions: &mut actions,
                    action_refs: &mut action_refs,
                },
            )
            .expect(
                "a legal target on a known, arena-order-mismatched P0 hand card seen \
                 by P1 must encode",
            );
    }

    #[test]
    fn flat_action_slice_supports_every_order_trigger_length_one_through_seven() {
        for count in 1..=7 {
            let session =
                FastActorSessionV1::reset_with_limits(81_003 + count as u64, 93, 128, 16_384);
            let actor_id = session.current.as_ref().unwrap().actor;
            let actor: PlayerSeatV1 = actor_id.into();
            let pending_sources: Vec<_> = session.state.players[actor_id.index()].hand[..count]
                .iter()
                .map(|&id| flat_test_ref(&session.state, id))
                .collect();
            let order: Vec<_> = if count == 3 {
                vec![2, 0, 1]
            } else {
                (0..count).rev().collect()
            };
            let expected_order = order.clone();
            let semantic = ActionSemanticV1::OrderTriggers {
                actor,
                pending_sources: pending_sources.clone(),
                order,
            };
            let mut refs = Vec::new();
            let core = flat_action_core_and_refs_v1(
                &semantic,
                actor,
                0,
                |role, order_index, associated_order, reference| {
                    refs.push((role, order_index, associated_order, reference.clone()));
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(core.kind, FlatActionKindV1::OrderTriggers);
            assert_eq!(core.ref_len, count as u16);
            for (index, (role, order_index, associated_order, reference)) in refs.iter().enumerate()
            {
                assert_eq!(*role, FlatActionRefRoleV1::PendingSources);
                assert_eq!(*order_index, index as u16);
                // `associated_order` is the raw permutation entry aligned to
                // this pending-source index, not the inverse placement.
                assert_eq!(*associated_order, expected_order[index] as u16);
                assert_eq!(reference, &pending_sources[index]);
            }
            assert!(flat_trigger_order_rank_v1(&expected_order).is_some());
        }
        assert_eq!(flat_trigger_order_rank_v1(&[2, 0, 1]), Some(5));
    }

    #[test]
    fn flat_action_slice_rejects_every_malformed_trigger_order_before_publish() {
        use crate::engine::Action;
        use crate::surface::SurfaceAction;

        let cases = [
            (0_usize, Vec::new()),
            (1, Vec::new()),
            (3, vec![0, 0, 2]),
            (3, vec![0, 1, 3]),
            (8, (0..8).collect()),
        ];
        for (case_index, (pending_count, order)) in cases.into_iter().enumerate() {
            let mut session =
                FastActorSessionV1::reset_with_limits(81_020 + case_index as u64, 98, 128, 16_384);
            let actor_id = session.current.as_ref().unwrap().actor;
            let actor: PlayerSeatV1 = actor_id.into();
            let hand = &session.state.players[actor_id.index()].hand;
            let pending_sources = (0..pending_count)
                .map(|index| flat_test_ref(&session.state, hand[index % hand.len()]))
                .collect();
            session.current.as_mut().unwrap().candidates = vec![CorePolicyActionCandidateV1 {
                semantic: ActionSemanticV1::OrderTriggers {
                    actor,
                    pending_sources,
                    order: order.clone(),
                },
                policy_action: PolicyActionV5::Surface(SurfaceAction::Action(
                    Action::OrderTriggers(order),
                )),
            }];
            let decision = flat_current_decision(&session);
            let mut actions = [poison_flat_action(); 2];
            let mut refs = [poison_flat_ref(); 8];
            let mut objects = [poison_flat_object(); 8];
            let actions_before = actions;
            let refs_before = refs;
            let objects_before = objects;
            assert_eq!(
                session.encode_current_flat_action_slice_v1(
                    decision,
                    &mut FlatActionDecisionSliceBuffersV1 {
                        actions: &mut actions,
                        refs: &mut refs,
                        objects: &mut objects,
                    },
                ),
                Err(FlatActionDecisionSliceErrorV1::InvalidTriggerOrder)
            );
            assert_eq!(actions, actions_before);
            assert_eq!(refs, refs_before);
            assert_eq!(objects, objects_before);
        }
    }

    #[test]
    fn flat_action_slice_encodes_policy_v5_inclusion_actions() {
        for (session, expected_kind, expected_ref_len) in [
            (
                fast_attacker_session(3, 8, 8),
                FlatActionKindV1::ChooseAttackerInclusion,
                1,
            ),
            (
                fast_blocker_session(2, 8, 8),
                FlatActionKindV1::ChooseBlockerInclusion,
                2,
            ),
        ] {
            let response = session.current_response();
            let FastActorResponseV1::Decision(decision) = response else {
                panic!("inclusion fixture unexpectedly terminated");
            };
            let mut actions = [FlatActionCoreV1::default(); 2];
            let mut refs = [FlatActionRefV1::default(); 4];
            let mut objects = [FlatActionObjectV1::default(); 4];
            let encoded = session
                .encode_current_flat_action_slice_v1(
                    decision,
                    &mut FlatActionDecisionSliceBuffersV1 {
                        actions: &mut actions,
                        refs: &mut refs,
                        objects: &mut objects,
                    },
                )
                .unwrap();
            assert_eq!(encoded.active_action_count, 2);
            assert_eq!(actions[0].kind, expected_kind);
            assert_eq!(actions[1].kind, expected_kind);
            assert_eq!(actions[0].ref_len, expected_ref_len);
            assert_eq!(actions[1].ref_len, expected_ref_len);
            assert_eq!(actions[0].flags & FLAT_ACTION_FLAG_INCLUDE_V1, 0);
            assert_eq!(
                actions[1].flags & FLAT_ACTION_FLAG_INCLUDE_V1,
                FLAT_ACTION_FLAG_INCLUDE_V1
            );
        }
    }

    #[test]
    fn flat_action_core_matches_hand_authored_all_kind_golden() {
        let session = FastActorSessionV1::reset_with_limits(81_004, 94, 128, 16_384);
        let actor_id = session.current.as_ref().unwrap().actor;
        let actor: PlayerSeatV1 = actor_id.into();
        let hand = &session.state.players[actor_id.index()].hand;
        let a = flat_test_ref(&session.state, hand[0]);
        let b = flat_test_ref(&session.state, hand[1]);
        let semantics = vec![
            ActionSemanticV1::Pass { actor },
            ActionSemanticV1::PlayLand {
                actor,
                source: a.clone(),
            },
            ActionSemanticV1::CastSpell {
                actor,
                source: a.clone(),
            },
            ActionSemanticV1::ActivateManaAbility {
                actor,
                source: a.clone(),
                mana_choice: Some(ManaColor::R),
                cost_target: None,
            },
            ActionSemanticV1::ActivateAbility {
                actor,
                source: a.clone(),
                ability_index: 7,
                granted_ability: Default::default(),
            },
            ActionSemanticV1::PlotSpell {
                actor,
                source: a.clone(),
            },
            ActionSemanticV1::ChooseTarget {
                actor,
                source: a.clone(),
                remaining: 2,
                target: TargetRefV1::Player { player: actor },
            },
            ActionSemanticV1::ChooseCostTarget {
                actor,
                source: a.clone(),
                cost_kind: CostKind::SacrificeLands,
                remaining: 3,
                candidate: b.clone(),
            },
            ActionSemanticV1::ChooseCastMode {
                actor,
                source: a.clone(),
                mode: CastMode::Alternative,
            },
            ActionSemanticV1::ChooseKicker {
                actor,
                source: a.clone(),
                pay: true,
            },
            ActionSemanticV1::ChooseSpellMode {
                actor,
                source: a.clone(),
                mode_index: 1,
                mode_count: 2,
            },
            ActionSemanticV1::ChooseEffectOption {
                actor,
                source: a.clone(),
                option_index: 3,
                option_count: 5,
            },
            ActionSemanticV1::ChooseEffectTarget {
                actor,
                source: a.clone(),
                target: TargetRefV1::Object { object: b.clone() },
                selected_count: 1,
                min_targets: 1,
                max_targets: 3,
            },
            ActionSemanticV1::FinishEffectSelection {
                actor,
                source: a.clone(),
                selected_count: 2,
            },
            ActionSemanticV1::ChooseEffectColor {
                actor,
                source: a.clone(),
                color: ManaColor::G,
            },
            ActionSemanticV1::ChooseEffectNumber {
                actor,
                source: a.clone(),
                number: 5,
                minimum: -2,
                maximum: 9,
            },
            ActionSemanticV1::ChooseEffectBoolean {
                actor,
                source: a.clone(),
                value: true,
            },
            ActionSemanticV1::FinishTargetSelection {
                actor,
                source: a.clone(),
                selected_count: 4,
            },
            ActionSemanticV1::ChooseOptionalCostUse {
                actor,
                use_cost: true,
            },
            ActionSemanticV1::ChooseOptionalCostWhich {
                actor,
                choice: OptionalCostChoice::SacrificeLand,
            },
            ActionSemanticV1::ChooseSpellCopyPayment {
                actor,
                source: a.clone(),
                pay: true,
            },
            ActionSemanticV1::ChooseSpellCopyRetarget {
                actor,
                source: a.clone(),
                change_target: true,
            },
            ActionSemanticV1::ChooseMadnessCast {
                actor,
                card: a.clone(),
                cast_it: true,
            },
            ActionSemanticV1::Discard {
                actor,
                cards: vec![a.clone()],
            },
            ActionSemanticV1::ChooseAttackerInclusion {
                actor,
                attacker: a.clone(),
                include: true,
            },
            ActionSemanticV1::ChooseBlockerInclusion {
                actor,
                attacker: a.clone(),
                blocker: b.clone(),
                include: true,
            },
            ActionSemanticV1::OrderTriggers {
                actor,
                pending_sources: vec![a.clone(), b.clone()],
                order: vec![1, 0],
            },
        ];
        let mut actual_actions = Vec::new();
        let mut actual_refs = Vec::new();
        let mut ref_start = 0_u32;
        for semantic in &semantics {
            let core = flat_action_core_and_refs_v1(
                semantic,
                actor,
                ref_start,
                |role, order_index, associated_order, reference| {
                    actual_refs.push((role, order_index, associated_order, reference.clone()));
                    Ok(())
                },
            )
            .unwrap();
            ref_start += u32::from(core.ref_len);
            actual_actions.push(core);
        }

        let expected_actions = vec![
            FlatActionCoreV1 {
                kind: FlatActionKindV1::Pass,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::PlayLand,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::CastSpell,
                ref_start: 1,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ActivateManaAbility,
                mana_choice: 4,
                ref_start: 2,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ActivateAbility,
                ability_index: 7,
                ref_start: 3,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::PlotSpell,
                ref_start: 4,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseTarget,
                remaining: 2,
                target_kind: 1,
                target_player: 1,
                ref_start: 5,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseCostTarget,
                remaining: 3,
                cost_kind: 1,
                ref_start: 6,
                ref_len: 2,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseCastMode,
                cast_mode: 2,
                ref_start: 8,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseKicker,
                flags: 1,
                ref_start: 9,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseSpellMode,
                mode_index: 1,
                mode_count: 2,
                ref_start: 10,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseEffectOption,
                option_index: 3,
                option_count: 5,
                ref_start: 11,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseEffectTarget,
                selected_count: 1,
                min_targets: 1,
                max_targets: 3,
                target_kind: 2,
                ref_start: 12,
                ref_len: 2,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::FinishEffectSelection,
                selected_count: 2,
                ref_start: 14,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseEffectColor,
                color: 5,
                ref_start: 15,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseEffectNumber,
                number: 5,
                minimum: -2,
                maximum: 9,
                ref_start: 16,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseEffectBoolean,
                flags: 16,
                ref_start: 17,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::FinishTargetSelection,
                selected_count: 4,
                ref_start: 18,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseOptionalCostUse,
                flags: 4,
                ref_start: 19,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseOptionalCostWhich,
                optional_cost_choice: 3,
                ref_start: 19,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseSpellCopyPayment,
                flags: 1,
                ref_start: 19,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseSpellCopyRetarget,
                flags: 2,
                ref_start: 20,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseMadnessCast,
                flags: 8,
                ref_start: 21,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::Discard,
                ref_start: 22,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseAttackerInclusion,
                flags: 32,
                ref_start: 23,
                ref_len: 1,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::ChooseBlockerInclusion,
                flags: 32,
                ref_start: 24,
                ref_len: 2,
                ..FlatActionCoreV1::default()
            },
            FlatActionCoreV1 {
                kind: FlatActionKindV1::OrderTriggers,
                ref_start: 26,
                ref_len: 2,
                ..FlatActionCoreV1::default()
            },
        ];
        assert_eq!(actual_actions, expected_actions);

        let expected_refs = vec![
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Candidate, 0, 0, b.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::TargetObject, 0, 0, b.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Source, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Card, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Cards, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Attacker, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Attacker, 0, 0, a.clone()),
            (FlatActionRefRoleV1::Blocker, 0, 0, b.clone()),
            (FlatActionRefRoleV1::PendingSources, 0, 1, a),
            (FlatActionRefRoleV1::PendingSources, 1, 0, b),
        ];
        assert_eq!(actual_refs, expected_refs);
    }

    #[test]
    fn flat_action_enum_optional_and_false_encodings_match_fixed_ids() {
        let session = FastActorSessionV1::reset_with_limits(81_007, 97, 128, 16_384);
        let actor_id = session.current.as_ref().unwrap().actor;
        let actor: PlayerSeatV1 = actor_id.into();
        let hand = &session.state.players[actor_id.index()].hand;
        let a = flat_test_ref(&session.state, hand[0]);
        let b = flat_test_ref(&session.state, hand[1]);

        let kinds = [
            FlatActionKindV1::Pass,
            FlatActionKindV1::PlayLand,
            FlatActionKindV1::CastSpell,
            FlatActionKindV1::ActivateManaAbility,
            FlatActionKindV1::ActivateAbility,
            FlatActionKindV1::PlotSpell,
            FlatActionKindV1::ChooseTarget,
            FlatActionKindV1::ChooseCostTarget,
            FlatActionKindV1::ChooseCastMode,
            FlatActionKindV1::ChooseKicker,
            FlatActionKindV1::ChooseSpellMode,
            FlatActionKindV1::ChooseEffectOption,
            FlatActionKindV1::ChooseEffectTarget,
            FlatActionKindV1::FinishEffectSelection,
            FlatActionKindV1::ChooseEffectColor,
            FlatActionKindV1::ChooseEffectNumber,
            FlatActionKindV1::ChooseEffectBoolean,
            FlatActionKindV1::FinishTargetSelection,
            FlatActionKindV1::ChooseOptionalCostUse,
            FlatActionKindV1::ChooseOptionalCostWhich,
            FlatActionKindV1::ChooseSpellCopyPayment,
            FlatActionKindV1::ChooseSpellCopyRetarget,
            FlatActionKindV1::ChooseMadnessCast,
            FlatActionKindV1::Discard,
            FlatActionKindV1::ChooseAttackerInclusion,
            FlatActionKindV1::ChooseBlockerInclusion,
            FlatActionKindV1::OrderTriggers,
        ];
        assert_eq!(
            kinds.map(flat_action_kind_id_v1),
            std::array::from_fn::<_, 27, _>(|index| index as u8)
        );
        let roles = [
            FlatActionRefRoleV1::Source,
            FlatActionRefRoleV1::Candidate,
            FlatActionRefRoleV1::Card,
            FlatActionRefRoleV1::Attacker,
            FlatActionRefRoleV1::Blocker,
            FlatActionRefRoleV1::TargetObject,
            FlatActionRefRoleV1::Cards,
            FlatActionRefRoleV1::PendingSources,
        ];
        assert_eq!(
            roles.map(flat_action_ref_role_id_v1),
            [0, 1, 2, 3, 4, 5, 6, 7]
        );

        for (choice, expected) in [
            (None, 0),
            (Some(ManaColor::W), 1),
            (Some(ManaColor::U), 2),
            (Some(ManaColor::B), 3),
            (Some(ManaColor::R), 4),
            (Some(ManaColor::G), 5),
            (Some(ManaColor::C), 6),
        ] {
            let core = flat_test_core(
                &ActionSemanticV1::ActivateManaAbility {
                    actor,
                    source: a.clone(),
                    mana_choice: choice,
                    cost_target: None,
                },
                actor,
            )
            .unwrap();
            assert_eq!(core.mana_choice, expected);
        }
        for (color, expected) in [
            (ManaColor::W, 1),
            (ManaColor::U, 2),
            (ManaColor::B, 3),
            (ManaColor::R, 4),
            (ManaColor::G, 5),
            (ManaColor::C, 6),
        ] {
            let core = flat_test_core(
                &ActionSemanticV1::ChooseEffectColor {
                    actor,
                    source: a.clone(),
                    color,
                },
                actor,
            )
            .unwrap();
            assert_eq!(core.color, expected);
        }
        for (mode, expected) in [(CastMode::Normal, 1), (CastMode::Alternative, 2)] {
            let core = flat_test_core(
                &ActionSemanticV1::ChooseCastMode {
                    actor,
                    source: a.clone(),
                    mode,
                },
                actor,
            )
            .unwrap();
            assert_eq!(core.cast_mode, expected);
        }
        for (kind, expected) in [
            (CostKind::SacrificeLands, 1),
            (CostKind::SacrificePermanents, 2),
            (CostKind::SacrificeCreatures, 3),
            (CostKind::SacrificeArtifacts, 4),
            (CostKind::DiscardCards, 5),
            (CostKind::ExileFromGraveyard, 6),
            (CostKind::TapPermanents, 7),
            (CostKind::ReturnPermanentsToHand, 8),
            (CostKind::PayLife, 9),
            (CostKind::RemoveCounters, 10),
            (CostKind::PutCounters, 11),
            (CostKind::ChooseCreatureOrRevealCreature, 12),
        ] {
            let core = flat_test_core(
                &ActionSemanticV1::ChooseCostTarget {
                    actor,
                    source: a.clone(),
                    cost_kind: kind,
                    remaining: 1,
                    candidate: b.clone(),
                },
                actor,
            )
            .unwrap();
            assert_eq!(core.cost_kind, expected);
        }
        for (choice, expected) in [
            (OptionalCostChoice::Decline, 1),
            (OptionalCostChoice::Discard, 2),
            (OptionalCostChoice::SacrificeLand, 3),
        ] {
            let core = flat_test_core(
                &ActionSemanticV1::ChooseOptionalCostWhich { actor, choice },
                actor,
            )
            .unwrap();
            assert_eq!(core.optional_cost_choice, expected);
        }
        let opponent: PlayerSeatV1 = actor_id.opponent().into();
        let opponent_target = flat_test_core(
            &ActionSemanticV1::ChooseTarget {
                actor,
                source: a.clone(),
                remaining: 1,
                target: TargetRefV1::Player { player: opponent },
            },
            actor,
        )
        .unwrap();
        assert_eq!(
            (opponent_target.target_kind, opponent_target.target_player),
            (1, 2)
        );

        let false_semantics = [
            ActionSemanticV1::ChooseKicker {
                actor,
                source: a.clone(),
                pay: false,
            },
            ActionSemanticV1::ChooseEffectBoolean {
                actor,
                source: a.clone(),
                value: false,
            },
            ActionSemanticV1::ChooseOptionalCostUse {
                actor,
                use_cost: false,
            },
            ActionSemanticV1::ChooseSpellCopyPayment {
                actor,
                source: a.clone(),
                pay: false,
            },
            ActionSemanticV1::ChooseSpellCopyRetarget {
                actor,
                source: a.clone(),
                change_target: false,
            },
            ActionSemanticV1::ChooseMadnessCast {
                actor,
                card: a.clone(),
                cast_it: false,
            },
            ActionSemanticV1::ChooseAttackerInclusion {
                actor,
                attacker: a.clone(),
                include: false,
            },
            ActionSemanticV1::ChooseBlockerInclusion {
                actor,
                attacker: a,
                blocker: b,
                include: false,
            },
        ];
        for semantic in false_semantics {
            assert_eq!(flat_test_core(&semantic, actor).unwrap().flags, 0);
        }
    }

    #[test]
    fn flat_action_slice_rejects_schema_only_unexecutable_kinds_before_publish() {
        use crate::engine::Action;
        use crate::surface::SurfaceAction;

        let base = FastActorSessionV1::reset_with_limits(81_039, 139, 128, 16_384);
        let actor_id = base.current.as_ref().unwrap().actor;
        let actor: PlayerSeatV1 = actor_id.into();
        let source = flat_test_ref(&base.state, base.state.players[actor_id.index()].hand[0]);
        // `ChooseEffectColor` is deliberately NOT in this list: it has a
        // real executable form (`Action::ChooseEffectOption`, the same
        // primitive Gate lands and Prismatic Strands already use) and is
        // covered instead by
        // `flat_action_slice_rejects_a_mismatched_choose_effect_color_pairing`
        // below (plus the real self-play regression
        // `expanded_deck_training_v1::tests::caw_gates_choose_effect_color_v3_regression`
        // for the accepting case). `ChooseEffectNumber` has no concrete
        // engine `Action` at all and remains genuinely
        // schema-only/unexecutable, as does `ChooseLegendPermanent` on the
        // flat action slice.
        let semantics = [
            ActionSemanticV1::ChooseEffectNumber {
                actor,
                source: source.clone(),
                number: 2,
                minimum: 1,
                maximum: 3,
            },
            ActionSemanticV1::ChooseLegendPermanent {
                actor,
                keep: source.clone(),
                candidates: vec![source],
            },
        ];
        for semantic in semantics {
            let mut session = base.clone();
            session.current.as_mut().unwrap().candidates = vec![CorePolicyActionCandidateV1 {
                semantic,
                policy_action: PolicyActionV5::Surface(SurfaceAction::Action(Action::Pass)),
            }];
            let mut actions = [poison_flat_action(); 2];
            let mut refs = [poison_flat_ref(); 2];
            let mut objects = [poison_flat_object(); 2];
            let actions_before = actions;
            let refs_before = refs;
            let objects_before = objects;
            assert_eq!(
                session.encode_current_flat_action_slice_v1(
                    flat_current_decision(&session),
                    &mut FlatActionDecisionSliceBuffersV1 {
                        actions: &mut actions,
                        refs: &mut refs,
                        objects: &mut objects,
                    },
                ),
                Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic)
            );
            assert_eq!(actions, actions_before);
            assert_eq!(refs, refs_before);
            assert_eq!(objects, objects_before);
        }
    }

    /// `ChooseEffectColor` (DECK-GAPS-001, CawGates) is executable now: it
    /// reuses `Action::ChooseEffectOption` (the same primitive Gate lands
    /// and Prismatic Strands already step through; proved end to end by the
    /// real self-play regression
    /// `expanded_deck_training_v1::tests::caw_gates_choose_effect_color_v3_regression`).
    /// A candidate still paired with an unrelated action (the shape the
    /// removed `UnsupportedActionSemantic` case above used to catch,
    /// indirectly, for every pairing regardless of what it actually was)
    /// now falls through to the general mismatched-pairing check instead,
    /// which is `InvalidDecisionRelation`, not `UnsupportedActionSemantic`.
    #[test]
    fn flat_action_slice_rejects_a_mismatched_choose_effect_color_pairing() {
        use crate::engine::Action;
        use crate::surface::SurfaceAction;

        let mismatched = FastActorSessionV1::reset_with_limits(81_039, 139, 128, 16_384);
        let actor_id = mismatched.current.as_ref().unwrap().actor;
        let actor: PlayerSeatV1 = actor_id.into();
        let source = flat_test_ref(
            &mismatched.state,
            mismatched.state.players[actor_id.index()].hand[0],
        );
        let semantic = ActionSemanticV1::ChooseEffectColor {
            actor,
            source,
            color: ManaColor::R,
        };
        let mut mismatched = mismatched;
        mismatched.current.as_mut().unwrap().candidates = vec![CorePolicyActionCandidateV1 {
            semantic,
            policy_action: PolicyActionV5::Surface(SurfaceAction::Action(Action::Pass)),
        }];
        let mut actions = [poison_flat_action(); 2];
        let mut refs = [poison_flat_ref(); 2];
        let mut objects = [poison_flat_object(); 2];
        let actions_before = actions;
        let refs_before = refs;
        let objects_before = objects;
        assert_eq!(
            mismatched.encode_current_flat_action_slice_v1(
                flat_current_decision(&mismatched),
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            ),
            Err(FlatActionDecisionSliceErrorV1::InvalidDecisionRelation)
        );
        assert_eq!(actions, actions_before);
        assert_eq!(refs, refs_before);
        assert_eq!(objects, objects_before);
    }

    #[test]
    #[cfg(feature = "limited-fdn-fixtures")]
    fn flat_action_slice_refuses_loyalty_and_combat_prevention_before_publish() {
        let base = FastActorSessionV1::reset_with_limits(81_039, 139, 128, 16_384);
        for semantic in 0..5 {
            let mut session = base.clone();
            let object = session.state.players[0].hand[0];
            let name = if semantic == 1 {
                "Ajani, Caller of the Pride"
            } else if semantic == 4 {
                "Exemplar of Light"
            } else {
                "Llanowar Elves"
            };
            let card = crate::card_def::card_id_by_name(name).unwrap();
            let live = session.state.objects.get_mut(object);
            live.card_def = card;
            live.name = name.into();
            live.v4 = crate::state::ObjectStateV4::from_card_def(card);
            crate::event::propose_and_commit(
                &mut session.state,
                crate::event::ProposedEvent::zone_change(object, crate::state::Zone::Battlefield),
            );
            if semantic == 0 {
                crate::event::install_combat_damage_prevention(&mut session.state, object, object);
            }
            if semantic == 2 {
                session.state.objects.get_mut(object).counters.plus1_plus1 = 65_536;
            }
            if semantic == 3 {
                session.state.objects.get_mut(object).damage = 65_536;
            }
            if semantic == 4 {
                crate::event::add_plus_one_counters(&mut session.state, object, PlayerId::P0, 1)
                    .unwrap();
                crate::trigger::collect_and_process(&mut session.state);
                assert!(session.state.trigger_uses_v1.is_some());
            }
            let mut actions = [poison_flat_action(); 2];
            let mut refs = [poison_flat_ref(); 2];
            let mut objects = [poison_flat_object(); 2];
            let before = (actions, refs, objects);
            assert_eq!(
                session.encode_current_flat_action_slice_v1(
                    flat_current_decision(&session),
                    &mut FlatActionDecisionSliceBuffersV1 {
                        actions: &mut actions,
                        refs: &mut refs,
                        objects: &mut objects
                    }
                ),
                Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic)
            );
            assert_eq!((actions, refs, objects), before);
        }
    }

    // This golden is pinned to the default CardDB, without the optional FDN catalog.
    #[cfg(not(feature = "limited-fdn-fixtures"))]
    #[test]
    fn flat_action_candidate_commitment_matches_independent_pass_vector() {
        let mut session = FastActorSessionV1::reset_with_limits(81_040, 140, 128, 16_384);
        flat_install_origin_decision(
            &mut session,
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::CastSpellOrPass {
                player: PlayerId::P0,
                castable_spells: Vec::new(),
                mana_abilities: Vec::new(),
                land_drops: Vec::new(),
                activatable_abilities: Vec::new(),
                plot_actions: Vec::new(),
            })),
        );
        let mut actions = [FlatActionCoreV1::default(); 1];
        let mut refs = [];
        let mut objects = [];
        let encoded = session
            .encode_current_flat_action_slice_v1(
                flat_current_decision(&session),
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            )
            .unwrap();
        assert_eq!(actions, [FlatActionCoreV1::default()]);
        // Independently generated with Python hashlib/struct over the
        // documented little-endian v1 byte stream and frozen CardDB hash.
        //
        // Re-pinned for the pauper-meta-cards-v1 card lane's wave 1 (Task
        // 13, identity finalisation): `FlatActionCommitmentHasherV1::new`
        // mixes `KERNEL_CARDDB_HASH` directly into the commitment's SHA-256
        // domain separator, so the wave's 21 new cards move this value. Old
        // bytes: [0x70, 0x7d, 0xb3, 0x2c, 0x7c, 0x2d, 0x3e, 0x2b, 0xfe, 0x9f,
        // 0x19, 0x65, 0xbc, 0xdb, 0x6d, 0xce].
        //
        // Re-pinned again for the Phase 1 card lane merge (2026-09):
        // merging lead/pauper-meta-cards-v1 (wave 1 + wave 2/Urzatron) into
        // the Phase 1 branch moved KERNEL_CARDDB_HASH again (from
        // 0xde59_c501_e943_f3fd to 0x064a_..._ab3c (catalog v34)), same root cause
        // as above. Old (wave-1) bytes: [0x45, 0x8c, 0xce, 0x40, 0xb7, 0x14,
        // 0x6d, 0x98, 0x81, 0x18, 0xc5, 0x49, 0x46, 0xeb, 0x92, 0x40]. New
        // value is this test's own live-computed commitment, read directly
        // from a failing run (never hand-typed).
        assert_eq!(
            encoded.binding.candidate_order_commitment,
            [
                0xeb, 0xa8, 0xdf, 0xae, 0x9d, 0xa5, 0x50, 0x42, 0xd1, 0xe9, 0xd3, 0x10, 0xb8, 0x56,
                0x59, 0xbb,
            ]
        );
    }

    // This golden is pinned to the default CardDB, without the optional FDN catalog.
    #[cfg(not(feature = "limited-fdn-fixtures"))]
    #[test]
    fn flat_action_v2_token_domain_and_commitment_goldens_are_independent() {
        assert_eq!(flat_card_token_v1(u16::MAX - 1), Ok(u16::MAX));
        assert_eq!(
            flat_card_token_v1(u16::MAX),
            Err(FlatActionDecisionSliceErrorV1::CheckedIntegerRange)
        );
        assert_eq!(flat_card_token_v2(u16::MAX - 1), u32::from(u16::MAX));
        assert_eq!(flat_card_token_v2(u16::MAX), 65_536);

        let actions = [FlatActionCoreV1 {
            ref_len: 1,
            ..FlatActionCoreV1::default()
        }];
        let object_v1 = FlatActionObjectV1 {
            card_token: u16::MAX,
            group: FlatActionObjectGroupV1::Exile,
            actor_visible_ordinal: 7,
            owner_relative: 0,
            controller_relative: 1,
            zone: 5,
            zone_change_count: 9,
        };
        let reference_v1 = FlatActionRefV1 {
            action_index: 0,
            role: FlatActionRefRoleV1::Card,
            order_index: 3,
            associated_order: 4,
            card_token: u16::MAX,
            object_index: 0,
        };
        let v1 = flat_action_commitment_from_rows_v1(
            PlayerSeatV1::P0,
            &actions,
            &[reference_v1],
            &[object_v1],
        )
        .unwrap();
        // Re-pinned for the pauper-meta-cards-v1 card lane's wave 1 (Task
        // 13, identity finalisation): `FlatActionCommitmentHasherV1::new`
        // (like its V2 sibling below) mixes `KERNEL_CARDDB_HASH` into the
        // commitment's SHA-256 domain separator, so the wave's 21 new cards
        // move every commitment in this test. Old v1 bytes: [0x38, 0x90,
        // 0x05, 0xe8, 0xc1, 0x91, 0x00, 0x27, 0xc4, 0x5f, 0x04, 0x3f, 0x40,
        // 0xe7, 0x7c, 0xd1].
        //
        // Re-pinned again for the Phase 1 card lane merge (2026-09): merging
        // lead/pauper-meta-cards-v1 (wave 1 + wave 2/Urzatron) into the
        // Phase 1 branch moved KERNEL_CARDDB_HASH again (from
        // 0xde59_c501_e943_f3fd to 0x064a_..._ab3c (catalog v34)). Old (wave-1) v1
        // bytes: [0xc3, 0xa8, 0x8d, 0xde, 0xbc, 0xbc, 0xc3, 0xf3, 0xcb, 0xac,
        // 0x00, 0x74, 0xda, 0xcd, 0x75, 0x5f]. New value is this test's own
        // live-computed commitment, read directly from a failing run (never
        // hand-typed).
        assert_eq!(
            v1,
            [
                0x70, 0xb7, 0x70, 0x60, 0xf3, 0x7b, 0x13, 0xab, 0xf8, 0x13, 0xa9, 0x46, 0xdd, 0xd4,
                0x66, 0x5f,
            ]
        );

        let commitment_v2 = |card_token| {
            let object = FlatActionObjectV2 {
                card_token,
                group: FlatActionObjectGroupV1::Exile,
                actor_visible_ordinal: 7,
                owner_relative: 0,
                controller_relative: 1,
                zone: 5,
                zone_change_count: 9,
            };
            let reference = FlatActionRefV2 {
                action_index: 0,
                role: FlatActionRefRoleV1::Card,
                order_index: 3,
                associated_order: 4,
                card_token,
                object_index: 0,
            };
            flat_action_commitment_from_rows_v2(PlayerSeatV1::P0, &actions, &[reference], &[object])
                .unwrap()
        };
        let common_v2 = commitment_v2(u32::from(u16::MAX));
        // Re-pinned for the pauper-meta-cards-v1 card lane's wave 1 (Task
        // 13, identity finalisation): `FlatActionCommitmentHasherV2::new`
        // also mixes `KERNEL_CARDDB_HASH` into its SHA-256 domain separator
        // (see the V1 re-pin note on `v1` above). Old bytes: [0x9f, 0xfa,
        // 0xca, 0xd5, 0x74, 0x47, 0x33, 0xb5, 0x10, 0x7a, 0xea, 0x33, 0x20,
        // 0x25, 0xe3, 0x13].
        //
        // Re-pinned again for the Phase 1 card lane merge (2026-09): merging
        // lead/pauper-meta-cards-v1 (wave 1 + wave 2/Urzatron) into the
        // Phase 1 branch moved KERNEL_CARDDB_HASH again (from
        // 0xde59_c501_e943_f3fd to 0x064a_..._ab3c (catalog v34)). Old (wave-1)
        // bytes: [0xf4, 0x6a, 0x56, 0x15, 0x52, 0x37, 0x5e, 0xcf, 0xaa, 0x0b,
        // 0x8a, 0xbc, 0x76, 0xa4, 0xcd, 0x05]. New value is this test's own
        // live-computed commitment, read directly from a failing run (never
        // hand-typed).
        assert_eq!(
            common_v2,
            [
                0xad, 0x01, 0x7b, 0x22, 0x10, 0x6f, 0x50, 0xc8, 0x58, 0x35, 0xae, 0x50, 0xc6, 0xf6,
                0xd8, 0x78,
            ]
        );
        assert_ne!(common_v2, v1);
        // Re-pinned for the pauper-meta-cards-v1 card lane's wave 1 (Task
        // 13, identity finalisation): same root cause as `common_v2` above.
        // Old bytes: [0xb8, 0x28, 0x15, 0xe9, 0x0f, 0xa5, 0xb2, 0xbc, 0x04,
        // 0xcb, 0xd3, 0x4d, 0x55, 0xad, 0xc6, 0x06].
        //
        // Re-pinned again for the Phase 1 card lane merge (2026-09): same
        // root cause as `common_v2` above. Old (wave-1) bytes: [0x1f, 0x17,
        // 0x3b, 0x7e, 0x1d, 0xa5, 0x8e, 0x0e, 0xd3, 0xc6, 0xb9, 0xb3, 0x21,
        // 0x78, 0xd1, 0xa0]. New value is this test's own live-computed
        // commitment, read directly from a failing run (never hand-typed).
        assert_eq!(
            commitment_v2(65_536),
            [
                0x37, 0x02, 0x81, 0xa7, 0xe3, 0xe0, 0x64, 0x2a, 0x89, 0xd0, 0xa4, 0x6b, 0x3d, 0xc6,
                0x69, 0xbb,
            ]
        );
    }

    #[test]
    fn flat_action_v2_named_contract_layouts_are_exhaustive_and_exactly_typed() {
        fn exact_u8(_: u8) {}
        fn exact_u32(_: u32) {}
        fn exact_u64(_: u64) {}
        fn exact_commitment(_: [u8; 16]) {}

        let binding = FlatActionDecisionBindingV2 {
            slice_version: 1,
            ref_role_mapping_version: 2,
            card_token_mapping_version: 3,
            candidate_commitment_version: 4,
            card_db_hash: 5,
            episode_id: 6,
            environment_revision: 7,
            bound_policy_step_count: 8,
            physical_decision_id: 9,
            bound_physical_decision_count: 10,
            substep_index: 11,
            substep_count: 12,
            acting_player: 13,
            decision_kind: 14,
            legal_action_count: 15,
            candidate_order_commitment: [16; 16],
        };
        let FlatActionDecisionBindingV2 {
            slice_version,
            ref_role_mapping_version,
            card_token_mapping_version,
            candidate_commitment_version,
            card_db_hash,
            episode_id,
            environment_revision,
            bound_policy_step_count,
            physical_decision_id,
            bound_physical_decision_count,
            substep_index,
            substep_count,
            acting_player,
            decision_kind,
            legal_action_count,
            candidate_order_commitment,
        } = binding;
        exact_u32(slice_version);
        exact_u32(ref_role_mapping_version);
        exact_u32(card_token_mapping_version);
        exact_u32(candidate_commitment_version);
        exact_u64(card_db_hash);
        exact_u64(episode_id);
        exact_u64(environment_revision);
        exact_u64(bound_policy_step_count);
        exact_u64(physical_decision_id);
        exact_u64(bound_physical_decision_count);
        exact_u32(substep_index);
        exact_u32(substep_count);
        exact_u8(acting_player);
        exact_u8(decision_kind);
        exact_u32(legal_action_count);
        exact_commitment(candidate_order_commitment);

        let slice = FlatActionDecisionSliceV2 {
            binding,
            active_action_count: 17,
            active_ref_count: 18,
            active_object_count: 19,
        };
        let FlatActionDecisionSliceV2 {
            binding: slice_binding,
            active_action_count,
            active_ref_count,
            active_object_count,
        } = slice;
        let _: (FlatActionDecisionBindingV2, u32, u32, u16) = (
            slice_binding,
            active_action_count,
            active_ref_count,
            active_object_count,
        );

        let mut actions = [FlatActionCoreV1::default(); 1];
        let mut refs = [FlatActionRefV2::default(); 1];
        let mut objects = [FlatActionObjectV2::default(); 1];
        let buffers = FlatActionDecisionSliceBuffersV2 {
            actions: &mut actions,
            refs: &mut refs,
            objects: &mut objects,
        };
        let FlatActionDecisionSliceBuffersV2 {
            actions: action_buffer,
            refs: ref_buffer,
            objects: object_buffer,
        } = buffers;
        let _: (
            &mut [FlatActionCoreV1],
            &mut [FlatActionRefV2],
            &mut [FlatActionObjectV2],
        ) = (action_buffer, ref_buffer, object_buffer);
    }

    // This golden is pinned to the default CardDB, without the optional FDN catalog.
    #[cfg(not(feature = "limited-fdn-fixtures"))]
    #[test]
    fn flat_action_v2_serializer_and_production_semantic_commitments_match_python_authority() {
        fn unsigned(row: &serde_json::Value, field: &str) -> u64 {
            row[field]
                .as_u64()
                .unwrap_or_else(|| panic!("{field} must be an unsigned golden field"))
        }
        fn signed(row: &serde_json::Value, field: &str) -> i64 {
            row[field]
                .as_i64()
                .unwrap_or_else(|| panic!("{field} must be a signed golden field"))
        }
        fn hex_bytes(value: &str) -> Vec<u8> {
            assert_eq!(value.len() % 2, 0);
            value
                .as_bytes()
                .chunks_exact(2)
                .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
                .collect()
        }

        let golden: serde_json::Value =
            serde_json::from_str(include_str!("../../data/flat_policy_v2/goldens_v2.json"))
                .unwrap();
        let stress = &golden["action_commitment"]["serializer_stress_v2"];
        assert_eq!(
            stress["claim_scope"].as_str(),
            Some(
                "raw serializer field-order stress only; rows are intentionally not production-semantic"
            )
        );
        assert_eq!(stress["card_db_hash"].as_u64(), Some(KERNEL_CARDDB_HASH));
        assert_eq!(stress["actor_seat"].as_u64(), Some(1));
        let object_rows = stress["objects"].as_array().unwrap();
        let action_rows = stress["actions"].as_array().unwrap();
        let reference_rows = stress["references"].as_array().unwrap();
        assert_eq!(object_rows.len(), 2);
        assert_eq!(action_rows.len(), 3);
        assert_eq!(reference_rows.len(), 4);
        assert_eq!(stress["action_count"].as_u64(), Some(3));
        assert_eq!(stress["ref_count"].as_u64(), Some(4));
        assert_eq!(stress["object_count"].as_u64(), Some(2));

        let object = |row: &serde_json::Value| FlatActionObjectV2 {
            card_token: u32::try_from(unsigned(row, "card_token")).unwrap(),
            group: match unsigned(row, "group") {
                2 => FlatActionObjectGroupV1::SelfBattlefield,
                3 => FlatActionObjectGroupV1::OpponentBattlefield,
                6 => FlatActionObjectGroupV1::Exile,
                7 => FlatActionObjectGroupV1::Stack,
                8 => FlatActionObjectGroupV1::Command,
                value => panic!("unexpected golden object group {value}"),
            },
            actor_visible_ordinal: u16::try_from(unsigned(row, "actor_visible_ordinal")).unwrap(),
            owner_relative: u8::try_from(unsigned(row, "owner_relative")).unwrap(),
            controller_relative: u8::try_from(unsigned(row, "controller_relative")).unwrap(),
            zone: u8::try_from(unsigned(row, "zone")).unwrap(),
            zone_change_count: u32::try_from(unsigned(row, "zone_change_count")).unwrap(),
        };
        let action = |row: &serde_json::Value| FlatActionCoreV1 {
            kind: match unsigned(row, "kind") {
                1 => FlatActionKindV1::PlayLand,
                4 => FlatActionKindV1::ActivateAbility,
                18 => FlatActionKindV1::ChooseOptionalCostUse,
                26 => FlatActionKindV1::OrderTriggers,
                value => panic!("unexpected golden action kind {value}"),
            },
            flags: u16::try_from(unsigned(row, "flags")).unwrap(),
            ability_index: u8::try_from(unsigned(row, "ability_index")).unwrap(),
            remaining: u8::try_from(unsigned(row, "remaining")).unwrap(),
            mode_index: u8::try_from(unsigned(row, "mode_index")).unwrap(),
            mode_count: u8::try_from(unsigned(row, "mode_count")).unwrap(),
            option_index: u16::try_from(unsigned(row, "option_index")).unwrap(),
            option_count: u16::try_from(unsigned(row, "option_count")).unwrap(),
            selected_count: u16::try_from(unsigned(row, "selected_count")).unwrap(),
            min_targets: u16::try_from(unsigned(row, "min_targets")).unwrap(),
            max_targets: u16::try_from(unsigned(row, "max_targets")).unwrap(),
            number: i32::try_from(signed(row, "number")).unwrap(),
            minimum: i32::try_from(signed(row, "minimum")).unwrap(),
            maximum: i32::try_from(signed(row, "maximum")).unwrap(),
            mana_choice: u8::try_from(unsigned(row, "mana_choice")).unwrap(),
            color: u8::try_from(unsigned(row, "color")).unwrap(),
            cast_mode: u8::try_from(unsigned(row, "cast_mode")).unwrap(),
            cost_kind: u8::try_from(unsigned(row, "cost_kind")).unwrap(),
            optional_cost_choice: u8::try_from(unsigned(row, "optional_cost_choice")).unwrap(),
            target_kind: u8::try_from(unsigned(row, "target_kind")).unwrap(),
            target_player: u8::try_from(unsigned(row, "target_player")).unwrap(),
            ref_start: u32::try_from(unsigned(row, "ref_start")).unwrap(),
            ref_len: u16::try_from(unsigned(row, "ref_len")).unwrap(),
        };
        let reference = |row: &serde_json::Value| FlatActionRefV2 {
            action_index: u32::try_from(unsigned(row, "action_index")).unwrap(),
            role: match unsigned(row, "role") {
                0 => FlatActionRefRoleV1::Source,
                2 => FlatActionRefRoleV1::Card,
                7 => FlatActionRefRoleV1::PendingSources,
                value => panic!("unexpected golden reference role {value}"),
            },
            order_index: u16::try_from(unsigned(row, "order_index")).unwrap(),
            associated_order: u16::try_from(unsigned(row, "associated_order")).unwrap(),
            card_token: u32::try_from(unsigned(row, "card_token")).unwrap(),
            object_index: u16::try_from(unsigned(row, "object_index")).unwrap(),
        };
        let objects = object_rows.iter().map(object).collect::<Vec<_>>();
        let actions = action_rows.iter().map(action).collect::<Vec<_>>();
        let references = reference_rows.iter().map(reference).collect::<Vec<_>>();
        assert_eq!(
            actions
                .iter()
                .map(|row| (row.ref_start, row.ref_len))
                .collect::<Vec<_>>(),
            [(0, 0), (0, 3), (3, 1)]
        );
        assert_eq!(
            objects.iter().map(|row| row.card_token).collect::<Vec<_>>(),
            [65_535, 65_536]
        );

        let expected = hex_bytes(stress["commitment_hex"].as_str().unwrap());
        assert_eq!(expected.len(), 16);
        assert_eq!(
            flat_action_commitment_from_rows_v2(PlayerSeatV1::P1, &actions, &references, &objects,)
                .unwrap()
                .as_slice(),
            expected
        );
        let stream = hex_bytes(stress["stream_hex"].as_str().unwrap());
        assert_eq!(
            format!("{:x}", Sha256::digest(stream)),
            stress["sha256_hex"].as_str().unwrap()
        );

        let semantic = &golden["action_commitment"]["production_semantic_ragged_v2"];
        assert_eq!(
            semantic["claim_scope"].as_str(),
            Some(
                "synthetic concatenation of individually production-derived rows; not one reachable FastActor decision"
            )
        );
        assert_eq!(semantic["card_db_hash"].as_u64(), Some(KERNEL_CARDDB_HASH));
        assert_eq!(semantic["actor_seat"].as_u64(), Some(1));
        let semantic_objects = semantic["objects"]
            .as_array()
            .unwrap()
            .iter()
            .map(object)
            .collect::<Vec<_>>();
        let semantic_actions = semantic["actions"]
            .as_array()
            .unwrap()
            .iter()
            .map(action)
            .collect::<Vec<_>>();
        let semantic_references = semantic["references"]
            .as_array()
            .unwrap()
            .iter()
            .map(reference)
            .collect::<Vec<_>>();
        assert_eq!(semantic_actions.len(), 3);
        assert_eq!(semantic_references.len(), 4);
        assert_eq!(semantic_objects.len(), 2);
        assert_eq!(
            semantic_actions
                .iter()
                .map(|row| (row.ref_start, row.ref_len))
                .collect::<Vec<_>>(),
            [(0, 0), (0, 3), (3, 1)]
        );
        assert_eq!(
            semantic_objects,
            [
                FlatActionObjectV2 {
                    card_token: 65_535,
                    group: FlatActionObjectGroupV1::Stack,
                    actor_visible_ordinal: 0,
                    owner_relative: 0,
                    controller_relative: 0,
                    zone: flat_zone_v1(Zone::Stack),
                    zone_change_count: 0x12345678,
                },
                FlatActionObjectV2 {
                    card_token: 65_536,
                    group: FlatActionObjectGroupV1::SelfBattlefield,
                    actor_visible_ordinal: 1,
                    owner_relative: 0,
                    controller_relative: 0,
                    zone: flat_zone_v1(Zone::Battlefield),
                    zone_change_count: 0x89abcdef,
                },
            ]
        );

        let stack_source = CardStableRefV1 {
            arena_id: 1_001,
            card_db_id: 65_534,
            owner: PlayerSeatV1::P1,
            controller: PlayerSeatV1::P1,
            zone: Zone::Stack,
            zone_change_count: 0x12345678,
        };
        let battlefield_source = CardStableRefV1 {
            arena_id: 1_002,
            card_db_id: 65_535,
            owner: PlayerSeatV1::P1,
            controller: PlayerSeatV1::P1,
            zone: Zone::Battlefield,
            zone_change_count: 0x89abcdef,
        };
        let semantics = [
            ActionSemanticV1::ChooseOptionalCostUse {
                actor: PlayerSeatV1::P1,
                use_cost: true,
            },
            ActionSemanticV1::OrderTriggers {
                actor: PlayerSeatV1::P1,
                pending_sources: vec![
                    stack_source.clone(),
                    battlefield_source.clone(),
                    stack_source.clone(),
                ],
                order: vec![2, 0, 1],
            },
            ActionSemanticV1::ActivateAbility {
                actor: PlayerSeatV1::P1,
                source: battlefield_source.clone(),
                ability_index: 3,
                granted_ability: Default::default(),
            },
        ];
        let mut derived_actions = Vec::new();
        let mut derived_references = Vec::new();
        for (action_index, semantic_row) in semantics.iter().enumerate() {
            let ref_start = u32::try_from(derived_references.len()).unwrap();
            let core = flat_action_core_and_refs_v1(
                semantic_row,
                PlayerSeatV1::P1,
                ref_start,
                |role, order_index, associated_order, stable| {
                    let object_index = if stable == &stack_source {
                        0
                    } else if stable == &battlefield_source {
                        1
                    } else {
                        panic!("production semantic emitted an unknown stable reference")
                    };
                    derived_references.push(FlatActionRefV2 {
                        action_index: u32::try_from(action_index).unwrap(),
                        role,
                        order_index,
                        associated_order,
                        card_token: u32::from(stable.card_db_id) + 1,
                        object_index,
                    });
                    Ok(())
                },
            )
            .unwrap();
            derived_actions.push(core);
        }
        assert_eq!(derived_actions, semantic_actions);
        assert_eq!(derived_references, semantic_references);

        let semantic_expected = hex_bytes(semantic["commitment_hex"].as_str().unwrap());
        assert_eq!(semantic_expected.len(), 16);
        assert_eq!(
            flat_action_commitment_from_rows_v2(
                PlayerSeatV1::P1,
                &derived_actions,
                &derived_references,
                &semantic_objects,
            )
            .unwrap()
            .as_slice(),
            semantic_expected
        );
        let semantic_stream = hex_bytes(semantic["stream_hex"].as_str().unwrap());
        assert_eq!(
            format!("{:x}", Sha256::digest(semantic_stream)),
            semantic["sha256_hex"].as_str().unwrap()
        );
        assert_eq!(
            golden["action_commitment"]["frozen_v1_comparison"]["commitment_hex"].as_str(),
            Some("208df409eb3dff44ce1980611250948f")
        );
        assert_eq!(
            golden["action_commitment"]["same_representable_rows_v2"]["commitment_hex"].as_str(),
            Some("dc0bf1ed6b5d073eeae97fe268536a5e")
        );
    }

    #[test]
    fn flat_action_v2_mode_isolated_hot_path_and_cross_version_rejection() {
        reset_test_flat_action_commitment_constructions();
        reset_test_flat_action_v2_commitment_constructions();
        reset_test_flat_action_v1_materializations();
        let mut session = FastActorSessionV1::reset_with_decks_and_limits_flat_action_v2(
            81_041,
            141,
            128,
            16_384,
            canonical_burn_mirror_deck_ids(),
        )
        .unwrap();
        assert_eq!(test_flat_action_v1_materializations(), 0);
        assert_eq!(test_flat_action_commitment_constructions(), 0);
        assert_eq!(test_flat_action_v2_commitment_constructions(), 1);
        let decision = flat_current_decision(&session);

        let mut v1_actions = [poison_flat_action(); 64];
        let mut v1_refs = [poison_flat_ref(); 256];
        let mut v1_objects = [poison_flat_object(); 128];
        let v1_actions_before = v1_actions;
        let v1_refs_before = v1_refs;
        let v1_objects_before = v1_objects;
        assert_eq!(
            session.encode_current_flat_action_slice_v1(
                decision,
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut v1_actions,
                    refs: &mut v1_refs,
                    objects: &mut v1_objects,
                },
            ),
            Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding)
        );
        assert_eq!(v1_actions, v1_actions_before);
        assert_eq!(v1_refs, v1_refs_before);
        assert_eq!(v1_objects, v1_objects_before);
        assert_eq!(test_flat_action_v1_materializations(), 0);
        assert_eq!(test_flat_action_commitment_constructions(), 0);

        let poison_ref = FlatActionRefV2 {
            action_index: u32::MAX,
            role: FlatActionRefRoleV1::PendingSources,
            order_index: u16::MAX,
            associated_order: u16::MAX,
            card_token: u32::MAX,
            object_index: u16::MAX,
        };
        let poison_object = FlatActionObjectV2 {
            card_token: u32::MAX,
            group: FlatActionObjectGroupV1::Command,
            actor_visible_ordinal: u16::MAX,
            owner_relative: u8::MAX,
            controller_relative: u8::MAX,
            zone: u8::MAX,
            zone_change_count: u32::MAX,
        };
        let mut actions = [poison_flat_action(); 64];
        let mut refs = [poison_ref; 256];
        let mut objects = [poison_object; 128];
        let actions_before = actions;
        let refs_before = refs;
        let objects_before = objects;
        let mut encoded = None;
        for _ in 0..16 {
            encoded = Some(
                session
                    .encode_current_flat_action_slice_v2(
                        decision,
                        &mut FlatActionDecisionSliceBuffersV2 {
                            actions: &mut actions,
                            refs: &mut refs,
                            objects: &mut objects,
                        },
                    )
                    .unwrap(),
            );
        }
        let encoded = encoded.unwrap();
        assert_eq!(
            encoded.binding.slice_version,
            FLAT_ACTION_DECISION_SLICE_VERSION_V2
        );
        assert_eq!(
            encoded.binding.card_token_mapping_version,
            FLAT_ACTION_CARD_TOKEN_MAPPING_VERSION_V2
        );
        assert_eq!(
            encoded.binding.candidate_commitment_version,
            FLAT_ACTION_CANDIDATE_COMMITMENT_VERSION_V2
        );
        assert_eq!(
            &actions[encoded.active_action_count as usize..],
            &actions_before[encoded.active_action_count as usize..]
        );
        assert_eq!(
            &refs[encoded.active_ref_count as usize..],
            &refs_before[encoded.active_ref_count as usize..]
        );
        assert_eq!(
            &objects[usize::from(encoded.active_object_count)..],
            &objects_before[usize::from(encoded.active_object_count)..]
        );
        assert!(refs[..encoded.active_ref_count as usize]
            .iter()
            .all(|row| (1..=65_536).contains(&row.card_token)));
        assert!(objects[..usize::from(encoded.active_object_count)]
            .iter()
            .all(|row| (1..=65_536).contains(&row.card_token)));
        assert_eq!(test_flat_action_v1_materializations(), 0);
        assert_eq!(test_flat_action_commitment_constructions(), 0);
        assert_eq!(test_flat_action_v2_commitment_constructions(), 1);

        let response_before = session.current_response();
        let state_before = session.diagnostic_state_hash();
        let mut corruptions = Vec::new();
        let mut wrong_slice = encoded.binding;
        wrong_slice.slice_version = FLAT_ACTION_DECISION_SLICE_VERSION_V1;
        corruptions.push(wrong_slice);
        let mut wrong_token = encoded.binding;
        wrong_token.card_token_mapping_version = FLAT_ACTION_CARD_TOKEN_MAPPING_VERSION_V1;
        corruptions.push(wrong_token);
        let mut wrong_commitment_version = encoded.binding;
        wrong_commitment_version.candidate_commitment_version =
            FLAT_ACTION_CANDIDATE_COMMITMENT_VERSION_V1;
        corruptions.push(wrong_commitment_version);
        let mut wrong_commitment = encoded.binding;
        wrong_commitment.candidate_order_commitment[0] ^= 0x80;
        corruptions.push(wrong_commitment);
        for binding in corruptions {
            let error = session
                .consume_current_flat_action_slice_v2(binding, 0)
                .unwrap_err();
            assert_eq!(error.code, RlSessionErrorCode::StaleEnvironmentBinding);
            assert_eq!(session.current_response(), response_before);
            assert_eq!(session.diagnostic_state_hash(), state_before);
        }

        let snapshot = session.snapshot_v1();
        let selected = encoded.binding.legal_action_count.saturating_sub(1);
        let expected_response = session
            .consume_current_flat_action_slice_v2(encoded.binding, selected)
            .unwrap();
        assert_eq!(test_flat_action_v1_materializations(), 0);
        assert_eq!(test_flat_action_commitment_constructions(), 0);
        session.restore_v1(&snapshot);
        assert_eq!(
            session
                .consume_current_flat_action_slice_v2(encoded.binding, selected)
                .unwrap(),
            expected_response
        );
        assert_eq!(test_flat_action_v1_materializations(), 0);
        assert_eq!(test_flat_action_commitment_constructions(), 0);

        let v1_session = FastActorSessionV1::reset_with_limits(81_042, 142, 128, 16_384);
        let v1_decision = flat_current_decision(&v1_session);
        let mut v2_actions = [poison_flat_action(); 64];
        let mut v2_refs = [poison_ref; 256];
        let mut v2_objects = [poison_object; 128];
        let before = (v2_actions, v2_refs, v2_objects);
        assert_eq!(
            v1_session.encode_current_flat_action_slice_v2(
                v1_decision,
                &mut FlatActionDecisionSliceBuffersV2 {
                    actions: &mut v2_actions,
                    refs: &mut v2_refs,
                    objects: &mut v2_objects,
                },
            ),
            Err(FlatActionDecisionSliceErrorV1::CorruptCurrentBinding)
        );
        assert_eq!((v2_actions, v2_refs, v2_objects), before);
    }

    fn v2_session_state(env_seed: u64) -> crate::state::GameState {
        let burn = crate::rl::burn_deck_ids();
        crate::rl::build_deck_pair_state_environment_v2(env_seed, &burn, &burn)
            .expect("the v2 Burn/Burn deck pair builds")
    }

    /// Test-only environment-v2 session: the state is replaced directly,
    /// then surface, current decision, and every counter are reset and the
    /// session advances normally, so no legacy-derived decision remains.
    fn full_session_on_environment_v2(env_seed: u64) -> RlEpisodeSessionV1 {
        let mut session = RlEpisodeSessionV1::reset(1, env_seed, 8);
        session.state = v2_session_state(env_seed);
        session.surface = PolicySurfaceV5::new_for_session();
        session.environment_revision = 0;
        session.policy_step_count = 0;
        session.physical_decision_count = 0;
        session.current = None;
        session.terminal = None;
        session.advance_to_decision_or_terminal();
        assert!(
            session.terminal.is_none(),
            "the v2 session reaches a live decision"
        );
        session
    }

    fn fast_session_on_environment_v2(env_seed: u64) -> FastActorSessionV1 {
        let mut session = FastActorSessionV1::reset(1, env_seed, 8);
        session.state = v2_session_state(env_seed);
        session.surface = PolicySurfaceV5::new_for_session();
        session.environment_revision = 0;
        session.policy_step_count = 0;
        session.physical_decision_count = 0;
        session.current = None;
        session.flat_action_cache_spare = None;
        session.flat_action_cache_spare_v2 = None;
        session.terminal = None;
        session.advance_to_decision_or_terminal();
        assert!(
            session.terminal.is_none(),
            "the v2 fast session reaches a live decision"
        );
        session
    }

    // This golden is pinned to the default CardDB, without the optional FDN catalog.
    #[cfg(not(feature = "limited-fdn-fixtures"))]
    #[test]
    fn environment_hashes_are_diagnostic_dispatched_with_exact_goldens() {
        // Pre-edit captured legacy goldens (episode 1, env seed 99, max 8),
        // recorded from the untouched parent before any production edit.
        //
        // Re-pinned for the pauper-meta-cards-v1 card lane's wave 1 (Task
        // 13, identity finalisation): the wave's 21 new cards moved
        // KERNEL_CARDDB_HASH, which `RlEpisodeSessionV1::reset`/
        // `full_session_on_environment_v2`'s real Burn/Rally-pool state
        // (and everything the surface/binding hasher derives from it)
        // embeds. All four constants below are reused verbatim by
        // `v2_reset_preexisting_entry_points_remain_legacy_randomness` and
        // `v2_reset_reuses_pre_constructor_pins_and_is_root_sensitive`
        // (updated identically, same underlying computation); every new
        // value is this test's own live-computed hash, read directly from a
        // failing run (never hand-typed):
        //   final-pool-v8 legacy policy environment: 0xfca3_b546_61ec_28c6 -> 0x6908_0ca5_c012_7e2b
        //   final-pool-v8 legacy full-session core:  0x9a93_e402_6f8e_ad86 -> 0x3c6d_b17f_22d6_0e43
        //   final-pool-v9 environment-v2 policy:      0x9ed7_895c_1f47_82ca -> 0xda58_b63d_08f6_6b99
        //   final-pool-v9 environment-v2 core:        0xf69d_f52f_fdd0_564e -> 0xa1c5_ca41_1ee8_1a2d
        //
        // Re-pinned again for the Phase 1 card lane merge (2026-09):
        // merging lead/pauper-meta-cards-v1 (wave 1 + wave 2/Urzatron) into
        // the Phase 1 branch moved KERNEL_CARDDB_HASH again (from
        // 0xde59_c501_e943_f3fd to 0x064a_..._ab3c (catalog v34)). Per the cause key
        // above this table, only the two cause-A (policy) constants embed
        // KERNEL_CARDDB_HASH and move again; the two cause-B (core)
        // constants are `GameState::monarch`-shaped (wave 1 Task 11,
        // already resolved before this merge) and do not depend on card
        // content at all, so they are confirmed UNCHANGED by this merge (a
        // live run with the old core literals still in place passed
        // clean -- not assumed, verified). New policy values are each
        // test's own live-computed hash, read directly from a failing run
        // (never hand-typed); the two sibling tests reuse all four values
        // verbatim, updated/confirmed identically:
        //   final-pool-v8 legacy policy environment: 0x6908_0ca5_c012_7e2b -> 0x2ad8_a53b_ecdc_221f (cause A)
        //   final-pool-v8 legacy full-session core:  0x3c6d_b17f_22d6_0e43 -> unchanged (cause B, confirmed)
        //   final-pool-v9 environment-v2 policy:      0xda58_b63d_08f6_6b99 -> 0x3901_7f97_042a_d80a (cause A)
        //   final-pool-v9 environment-v2 core:        0xa1c5_ca41_1ee8_1a2d -> unchanged (cause B, confirmed)
        let legacy_full = RlEpisodeSessionV1::reset(1, 99, 8);
        let legacy_fast = FastActorSessionV1::reset(1, 99, 8);
        let v2_full = full_session_on_environment_v2(99);
        let v2_fast = fast_session_on_environment_v2(99);
        let v2_policy = v2_full.privileged_environment_hash();
        let v2_full_core = v2_full.privileged_core_environment_hash();
        let v2_fast_core = v2_fast.privileged_core_environment_hash();
        eprintln!("current environment-v2 policy/core goldens: {v2_policy:#018x} {v2_full_core:#018x} {v2_fast_core:#018x}");
        assert_eq!(
            legacy_full.privileged_environment_hash(),
            0x2c09_127a_331b_5299,
            "final-pool-v8 legacy policy environment golden"
        );
        assert_eq!(
            legacy_full.privileged_core_environment_hash(),
            0x3c6d_b17f_22d6_0e43,
            "final-pool-v8 legacy full-session core golden"
        );
        assert_eq!(
            legacy_fast.privileged_core_environment_hash(),
            0x3c6d_b17f_22d6_0e43,
            "captured legacy fast-session core golden equals the full one"
        );

        // Re-baselined for the end-of-combat clear (CR 511.3 rules fix):
        // at this first decision (P1's turn 1 main phase) P0's finished
        // combat no longer leaves attackers_declared set (the only state
        // difference), which both the policy and the core hash cover.
        // Current merged-rule values observed in CI run 36812673206
        // (Linux job 110211057207); full and fast core paths agree exactly.
        assert_eq!(
            v2_policy, 0x0c88_9c3d_6e6f_0b25,
            "final-pool-v9 environment-v2 policy environment golden"
        );
        assert_eq!(
            v2_full_core, 0x8d0b_adfb_fe88_c092,
            "final-pool-v9 environment-v2 core environment golden"
        );
        assert_eq!(
            v2_fast_core, v2_full_core,
            "full and fast environment-v2 core hashes are equal"
        );
        assert_ne!(v2_policy, 0x6908_0ca5_c012_7e2b);
        assert_ne!(v2_full_core, 0x3c6d_b17f_22d6_0e43);
    }

    #[test]
    fn environment_envelopes_map_schema_and_identities_exactly() {
        assert_eq!(
            POLICY_ENVIRONMENT_HASH_ALGORITHM,
            "fnv1a64-serde-json-policy-environment-envelope-v1"
        );
        assert_eq!(
            POLICY_ENVIRONMENT_HASH_ALGORITHM_ENVIRONMENT_V2,
            "fnv1a64-serde-json-policy-environment-envelope-v2"
        );
        assert_eq!(
            FAST_ACTOR_CORE_ENVIRONMENT_HASH_ALGORITHM,
            "fnv1a64-serde-json-fast-actor-core-environment-v1"
        );
        assert_eq!(
            FAST_ACTOR_CORE_ENVIRONMENT_HASH_ALGORITHM_ENVIRONMENT_V2,
            "fnv1a64-serde-json-fast-actor-core-environment-v2"
        );

        let legacy = RlEpisodeSessionV1::reset(1, 99, 8);
        let bytes = legacy
            .environment_envelope_bytes(legacy.current.as_ref())
            .expect("legacy policy envelope bytes");
        assert!(bytes.starts_with(br#"{"schema_version":1,"hash_algorithm":"#));
        let value: serde_json::Value = serde_json::from_slice(&bytes).expect("parses");
        assert_eq!(value["schema_version"], 1);
        assert_eq!(value["hash_algorithm"], POLICY_ENVIRONMENT_HASH_ALGORITHM);
        assert_eq!(
            value["diagnostic_state_hash_algorithm"],
            crate::state::DIAGNOSTIC_STATE_HASH_ALGORITHM
        );

        let v2 = full_session_on_environment_v2(99);
        let bytes = v2
            .environment_envelope_bytes(v2.current.as_ref())
            .expect("v2 policy envelope bytes");
        assert!(bytes.starts_with(br#"{"schema_version":2,"hash_algorithm":"#));
        let value: serde_json::Value = serde_json::from_slice(&bytes).expect("parses");
        assert_eq!(value["schema_version"], 2);
        assert_eq!(
            value["hash_algorithm"],
            POLICY_ENVIRONMENT_HASH_ALGORITHM_ENVIRONMENT_V2
        );
        assert_eq!(
            value["diagnostic_state_hash_algorithm"],
            crate::state::DIAGNOSTIC_STATE_HASH_ALGORITHM_ENVIRONMENT_V2
        );

        let fast_legacy = FastActorSessionV1::reset(1, 99, 8);
        let bytes = core_environment_envelope_bytes(
            &fast_legacy.state,
            &fast_legacy.surface,
            0,
            0,
            0,
            None,
        )
        .expect("legacy core envelope bytes");
        let value: serde_json::Value = serde_json::from_slice(&bytes).expect("parses");
        assert_eq!(value["schema_version"], 1);
        assert_eq!(
            value["hash_algorithm"],
            FAST_ACTOR_CORE_ENVIRONMENT_HASH_ALGORITHM
        );
        assert_eq!(
            value["diagnostic_state_hash_algorithm"],
            crate::state::DIAGNOSTIC_STATE_HASH_ALGORITHM
        );

        let fast_v2 = fast_session_on_environment_v2(99);
        let bytes =
            core_environment_envelope_bytes(&fast_v2.state, &fast_v2.surface, 0, 0, 0, None)
                .expect("v2 core envelope bytes");
        let value: serde_json::Value = serde_json::from_slice(&bytes).expect("parses");
        assert_eq!(value["schema_version"], 2);
        assert_eq!(
            value["hash_algorithm"],
            FAST_ACTOR_CORE_ENVIRONMENT_HASH_ALGORITHM_ENVIRONMENT_V2
        );
        assert_eq!(
            value["diagnostic_state_hash_algorithm"],
            crate::state::DIAGNOSTIC_STATE_HASH_ALGORITHM_ENVIRONMENT_V2
        );
    }

    /// Injected flat-action-V2 environment-v2 oracle (pre-constructor): the
    /// legacy flat-action-V2 constructor's state is replaced by the explicit
    /// v2 deck builder, then surface, terminal, current, revision, both
    /// counters, and both spare caches are cleared before one normal
    /// advance. Deliberately calls neither new reset API.
    fn fast_flat_v2_session_on_environment_v2(root: u64) -> FastActorSessionV1 {
        let mut session = FastActorSessionV1::reset_with_decks_and_limits_flat_action_v2(
            1,
            root,
            8,
            1024,
            canonical_burn_mirror_deck_ids(),
        )
        .expect("the legacy flat-action-V2 reset succeeds");
        session.state = v2_session_state(root);
        session.surface = PolicySurfaceV5::new_for_session();
        session.environment_revision = 0;
        session.policy_step_count = 0;
        session.physical_decision_count = 0;
        session.current = None;
        session.flat_action_cache_spare = None;
        session.flat_action_cache_spare_v2 = None;
        session.terminal = None;
        session.advance_to_decision_or_terminal();
        assert!(session.terminal.is_none());
        session
    }

    fn canonical_v2_full_reset(root: u64) -> RlEpisodeSessionV1 {
        RlEpisodeSessionV1::reset_with_decks_and_limits_environment_v2(
            1,
            root,
            8,
            1024,
            canonical_burn_mirror_deck_ids(),
        )
        .expect("the full environment-v2 reset succeeds")
    }

    fn canonical_v2_fast_reset(root: u64) -> FastActorSessionV1 {
        FastActorSessionV1::reset_with_decks_and_limits_flat_action_v2_environment_v2(
            1,
            root,
            8,
            1024,
            canonical_burn_mirror_deck_ids(),
        )
        .expect("the combined fast environment-v2 reset succeeds")
    }

    fn definition_order(state: &crate::state::GameState, player: PlayerId) -> Vec<u16> {
        state.players[player.index()]
            .hand
            .iter()
            .chain(&state.players[player.index()].library)
            .map(|&object| state.objects.get(object).card_def)
            .collect()
    }

    fn burn_and_rally_explicit_mainboards() -> [Vec<u16>; 2] {
        [
            runtime_deck_by_id("Burn")
                .expect("Burn is catalog-registered")
                .card_ids
                .to_vec(),
            runtime_deck_by_id("Rally")
                .expect("Rally is catalog-registered")
                .card_ids
                .to_vec(),
        ]
    }

    #[test]
    fn explicit_deck_hash_uses_the_sorted_convention_and_differs_from_the_catalog_hash() {
        let mainboards = burn_and_rally_explicit_mainboards();
        let burn_catalog_hash = runtime_deck_by_id("Burn").unwrap().runtime_deck_hash;
        let rally_catalog_hash = runtime_deck_by_id("Rally").unwrap().runtime_deck_hash;
        let burn_explicit_hash = explicit_deck_hash_v1(&mainboards[0]);
        let rally_explicit_hash = explicit_deck_hash_v1(&mainboards[1]);
        // Measured empirically (cargo test ... -- --nocapture) once
        // explicit_deck_hash_v1 existed; pinned here per the Step 5
        // calibration discipline (measure first, hardcode only the
        // measured value).
        assert_eq!(burn_catalog_hash, 0x5fdb7b92986b6fc1);
        assert_eq!(rally_catalog_hash, 0xc9f01c2544412bf);
        assert_eq!(burn_explicit_hash, 0x9fa377dc966c3b11);
        assert_eq!(rally_explicit_hash, 0xbb9ab5160fd8ba3f);
        assert_ne!(
            burn_explicit_hash, burn_catalog_hash,
            "sorted-explicit and catalog-materialized hashes must not silently coincide"
        );
        assert_ne!(rally_explicit_hash, rally_catalog_hash);
        // Order-insensitivity: a permuted view of the same multiset hashes the same.
        let mut reversed = mainboards[0].clone();
        reversed.reverse();
        assert_eq!(explicit_deck_hash_v1(&reversed), burn_explicit_hash);
    }

    #[test]
    fn resolve_explicit_decks_rejects_the_wrong_mainboard_size() {
        let mut mainboards = burn_and_rally_explicit_mainboards();
        mainboards[1].pop();
        let error =
            resolve_explicit_decks(&mainboards, None).expect_err("59 cards must be rejected");
        assert_eq!(error.code, RlSessionErrorCode::UnsupportedDeck);
        assert!(
            error.message.contains("seat 1") && error.message.contains("59"),
            "message identifies the failing seat and actual count: {}",
            error.message
        );
    }

    /// `deck_format` (`sideboard::DeckFormatV1`) changes the explicit decks'
    /// size rule only: without it 40 cards are refused exactly as before;
    /// with it 40 or more are admitted and 39 still refused; every other
    /// check is unchanged.
    #[test]
    fn resolve_explicit_decks_deck_format_limited40_admits_forty_cards_only_with_the_format() {
        let limited = Some(crate::sideboard::DeckFormatV1::Limited40V1);
        let full = burn_and_rally_explicit_mainboards();
        let forty = full.clone().map(|mut deck| {
            deck.truncate(40);
            deck
        });
        let error = resolve_explicit_decks(&forty, None).expect_err("40 cards without the format");
        assert_eq!(error.code, RlSessionErrorCode::UnsupportedDeck);
        assert!(
            error
                .message
                .contains("explicit deck for seat 0 must contain exactly 60 cards, got 40"),
            "{}",
            error.message
        );
        assert_eq!(resolve_explicit_decks(&forty, limited).unwrap(), forty);
        assert_eq!(resolve_explicit_decks(&full, limited).unwrap(), full);
        assert_eq!(resolve_explicit_decks(&full, None).unwrap(), full);

        let mut short = forty.clone();
        short[1].pop();
        let error = resolve_explicit_decks(&short, limited).expect_err("39 cards with the format");
        assert_eq!(error.code, RlSessionErrorCode::UnsupportedDeck);
        assert!(
            error.message.contains("seat 1") && error.message.contains("got 39"),
            "{}",
            error.message
        );

        let mut unknown = forty.clone();
        unknown[0][0] = u16::MAX;
        let error = resolve_explicit_decks(&unknown, limited).expect_err("unknown id");
        assert!(
            error.message.contains("full-support preflight"),
            "{}",
            error.message
        );
    }

    /// The fast session's two deck-format resets (the trainer's plain and
    /// London resets): 40-card decks are refused without the format and
    /// reach a first decision with it; the pre-format entry points reach the
    /// same session as the absent format. Those entry points now delegate to
    /// the deck-format resets, so this checks their wiring at this head, not
    /// the parent's behaviour (the node receipt compares with the parent).
    #[test]
    fn fast_session_deck_format_resets_admit_forty_card_decks_only_with_the_format() {
        use crate::priority_action_windows_v1::SeatPriorityWindowsV1::HarnessV2;
        use crate::rl_session::pauper_london_v1::PauperMulliganModeV1::Learned;
        let limited = Some(crate::sideboard::DeckFormatV1::Limited40V1);
        let ids = || ["ExplicitBurn".to_owned(), "ExplicitRally".to_owned()];
        // 40 cards spread evenly over each 60, so lands keep their share.
        let forty = burn_and_rally_explicit_mainboards().map(|deck| {
            (0..40)
                .map(|i| deck[i * deck.len() / 40])
                .collect::<Vec<u16>>()
        });
        let plain = |mainboards: [Vec<u16>; 2], format| {
            FastActorSessionV1::reset_with_explicit_decks_and_limits_flat_action_v3_environment_v2_with_starting_player_windows_and_deck_format_v1(
                1, 0x40_40, 10_000, 100_000, ids(), mainboards, PlayerId::P1, [HarnessV2; 2], format,
            )
        };
        let london = |mainboards: [Vec<u16>; 2], format| {
            FastActorSessionV1::reset_pauper_london_windows_deck_format_v1(
                1,
                0x40_40,
                10_000,
                100_000,
                ids(),
                mainboards,
                PlayerId::P1,
                [Learned; 2],
                [HarnessV2; 2],
                format,
            )
        };
        for result in [plain(forty.clone(), None), london(forty.clone(), None)] {
            let error = result.err().expect("40 cards without the format");
            assert!(
                error
                    .message
                    .contains("must contain exactly 60 cards, got 40"),
                "{}",
                error.message
            );
        }
        for session in [
            plain(forty.clone(), limited).unwrap(),
            london(forty.clone(), limited).unwrap(),
        ] {
            assert!(matches!(
                session.current_response(),
                FastActorResponseV1::Decision(_)
            ));
            assert_eq!(
                session.deck_hashes,
                [
                    explicit_deck_hash_v1(&forty[0]),
                    explicit_deck_hash_v1(&forty[1])
                ]
            );
        }
        let mut short = forty.clone();
        short[0].pop();
        assert!(plain(short.clone(), limited).is_err());
        assert!(london(short, limited).is_err());

        // The pre-format entry point and the absent format: the same session
        // (both run this head's implementation).
        let full = burn_and_rally_explicit_mainboards();
        let before =
            FastActorSessionV1::reset_with_explicit_decks_and_limits_flat_action_v3_environment_v2_with_starting_player_and_windows_v1(
                1, 0x40_40, 10_000, 100_000, ids(), full.clone(), PlayerId::P1, [HarnessV2; 2],
            )
            .unwrap();
        let absent = plain(full.clone(), None).unwrap();
        assert_eq!(absent.current_response(), before.current_response());
        assert_eq!(absent.game_state(), before.game_state());
        let before_london = FastActorSessionV1::reset_pauper_london_windows_v1(
            1,
            0x40_40,
            10_000,
            100_000,
            ids(),
            full.clone(),
            PlayerId::P1,
            [Learned; 2],
            [HarnessV2; 2],
        )
        .unwrap();
        let absent_london = london(full, None).unwrap();
        assert_eq!(
            absent_london.current_response(),
            before_london.current_response()
        );
        assert_eq!(absent_london.game_state(), before_london.game_state());
    }

    #[test]
    fn resolve_explicit_decks_rejects_an_unsupported_card_id() {
        let mut mainboards = burn_and_rally_explicit_mainboards();
        mainboards[0][0] = u16::MAX;
        let error = resolve_explicit_decks(&mainboards, None)
            .expect_err("out-of-range card id must fail preflight");
        assert_eq!(error.code, RlSessionErrorCode::UnsupportedDeck);
        assert!(error.message.contains("seat 0"), "{}", error.message);
    }

    #[test]
    fn explicit_deck_reset_full_episode_completes_with_paired_seed_and_both_starting_players() {
        let mainboards = burn_and_rally_explicit_mainboards();
        let deck_ids = ["ExplicitBurn".to_owned(), "ExplicitRally".to_owned()];
        let root = 0x51de_51de_51de_51de;

        let p0_starts =
            RlEpisodeSessionV1::reset_with_explicit_decks_and_limits_with_starting_player_v1(
                1,
                root,
                2000,
                200_000,
                deck_ids.clone(),
                mainboards.clone(),
                PlayerId::P0,
            )
            .expect("P0-starting explicit-deck reset succeeds");
        assert_eq!(p0_starts.state.active_player, PlayerId::P0);
        let p1_starts =
            RlEpisodeSessionV1::reset_with_explicit_decks_and_limits_with_starting_player_v1(
                1,
                root,
                2000,
                200_000,
                deck_ids.clone(),
                mainboards.clone(),
                PlayerId::P1,
            )
            .expect("P1-starting explicit-deck reset succeeds");
        assert_eq!(p1_starts.state.active_player, PlayerId::P1);
        let plain = RlEpisodeSessionV1::reset_with_explicit_decks_and_limits(
            1, root, 2000, 200_000, deck_ids, mainboards,
        )
        .expect("plain explicit-deck reset succeeds");
        assert_eq!(
            plain.state.active_player, PlayerId::P0,
            "the plain constructor defaults to P0, matching build_deck_pair_state_environment_v2's own default"
        );

        for mut session in [p0_starts, p1_starts] {
            let mut policy_rng = crate::state::SplitMix64::seed(0x9a9a_9a9a_9a9a_9a9a);
            let mut steps = 0u32;
            loop {
                match session.current_response() {
                    RlSessionResponseV1::Terminal(terminal) => {
                        assert!(
                            matches!(
                                terminal.terminal_outcome,
                                TerminalOutcomeV1::P0Win
                                    | TerminalOutcomeV1::P1Win
                                    | TerminalOutcomeV1::Draw
                            ),
                            "episode reaches a well-formed terminal, not a halt"
                        );
                        break;
                    }
                    RlSessionResponseV1::Decision(decision) => {
                        assert!(
                            steps < 200_000,
                            "episode must terminate inside the policy-step cap"
                        );
                        steps += 1;
                        let selected_index =
                            (policy_rng.next_u64() as usize) % decision.legal_actions.len();
                        let selected_action_id =
                            decision.legal_actions[selected_index].stable_id.clone();
                        session
                            .step(
                                decision.episode_id,
                                decision.step,
                                selected_index as u32,
                                &selected_action_id,
                            )
                            .expect("random-policy step succeeds");
                    }
                }
            }
        }
    }

    #[test]
    fn explicit_deck_reset_shares_the_identical_shuffle_for_a_fixed_pair_environment_seed() {
        let mainboards = burn_and_rally_explicit_mainboards();
        let deck_ids = ["ExplicitBurn".to_owned(), "ExplicitRally".to_owned()];
        let a = RlEpisodeSessionV1::reset_with_explicit_decks_and_limits(
            1,
            0x1234_5678_9abc_def0,
            8,
            1024,
            deck_ids.clone(),
            mainboards.clone(),
        )
        .unwrap();
        let b = RlEpisodeSessionV1::reset_with_explicit_decks_and_limits(
            1,
            0x1234_5678_9abc_def0,
            8,
            1024,
            deck_ids.clone(),
            mainboards.clone(),
        )
        .unwrap();
        assert_eq!(
            definition_order(&a.state, PlayerId::P0),
            definition_order(&b.state, PlayerId::P0)
        );
        assert_eq!(
            definition_order(&a.state, PlayerId::P1),
            definition_order(&b.state, PlayerId::P1)
        );
        let c = RlEpisodeSessionV1::reset_with_explicit_decks_and_limits(
            1,
            0x1234_5678_9abc_def1,
            8,
            1024,
            deck_ids,
            mainboards,
        )
        .unwrap();
        assert_ne!(
            definition_order(&a.state, PlayerId::P0),
            definition_order(&c.state, PlayerId::P0),
            "a different pair_environment_seed must not coincidentally reproduce the same shuffle"
        );
    }

    // This golden is pinned to the default CardDB, without the optional FDN catalog.
    #[cfg(not(feature = "limited-fdn-fixtures"))]
    #[test]
    fn v2_reset_preexisting_entry_points_remain_legacy_randomness() {
        let canonical = RlEpisodeSessionV1::reset_with_decks_and_limits(
            1,
            99,
            8,
            1024,
            canonical_burn_mirror_deck_ids(),
        )
        .unwrap();
        for session in [
            RlEpisodeSessionV1::reset(1, 99, 8),
            RlEpisodeSessionV1::reset_with_limits(1, 99, 8, 1024),
            RlEpisodeSessionV1::reset_with_decks(1, 99, 8, canonical_burn_mirror_deck_ids())
                .unwrap(),
        ] {
            assert!(session.state.legacy_rng().is_some());
            assert!(session.state.environment_randomization_v2().is_none());
            assert_eq!(
                session.state.diagnostic_state_hash_algorithm(),
                "fnv1a64-serde-json-game-state-envelope-v8"
            );
            assert_eq!(session.state, canonical.state);
            assert_eq!(
                serde_json::to_vec(&session.current_response()).unwrap(),
                serde_json::to_vec(&canonical.current_response()).unwrap()
            );
        }
        let fast_canonical = FastActorSessionV1::reset_with_decks_and_limits(
            1,
            99,
            8,
            1024,
            canonical_burn_mirror_deck_ids(),
        )
        .unwrap();
        for fast in [
            FastActorSessionV1::reset(1, 99, 8),
            FastActorSessionV1::reset_with_limits(1, 99, 8, 1024),
            FastActorSessionV1::reset_with_decks(1, 99, 8, canonical_burn_mirror_deck_ids())
                .unwrap(),
        ] {
            assert!(fast.state.legacy_rng().is_some());
            assert!(fast.state.environment_randomization_v2().is_none());
            assert_eq!(
                fast.state.diagnostic_state_hash_algorithm(),
                "fnv1a64-serde-json-game-state-envelope-v8"
            );
            assert_eq!(fast.state, fast_canonical.state);
            assert_eq!(fast.current, fast_canonical.current);
        }
        assert_eq!(fast_canonical.state, canonical.state);

        // The existing flat-action-V2 reset stays legacy randomness while
        // constructing only its V2 action cache.
        let flat_v2_legacy = FastActorSessionV1::reset_with_decks_and_limits_flat_action_v2(
            1,
            99,
            8,
            1024,
            canonical_burn_mirror_deck_ids(),
        )
        .unwrap();
        assert!(flat_v2_legacy.state.legacy_rng().is_some());
        assert!(flat_v2_legacy
            .state
            .environment_randomization_v2()
            .is_none());
        assert_eq!(flat_v2_legacy.state, canonical.state);
        let current = flat_v2_legacy.current.as_ref().unwrap();
        assert!(current.flat_action_cache.is_none());
        assert!(current.flat_action_cache_error.is_none());
        assert!(current.flat_action_cache_v2.is_some());
        assert!(current.flat_action_cache_error_v2.is_none());

        // Captured legacy pins are preserved bit-exact. Re-pinned again for
        // the Phase 1 card lane merge (2026-09), same root cause and same
        // four shared values as
        // `environment_hashes_are_diagnostic_dispatched_with_exact_goldens`'s
        // own re-pin comment.
        assert_eq!(
            canonical.privileged_environment_hash(),
            0x2c09_127a_331b_5299
        );
        assert_eq!(
            canonical.privileged_core_environment_hash(),
            0x3c6d_b17f_22d6_0e43
        );
        assert_eq!(
            fast_canonical.privileged_core_environment_hash(),
            0x3c6d_b17f_22d6_0e43
        );
    }

    #[test]
    fn v2_reset_full_and_fast_match_their_injected_oracles_exactly() {
        use crate::environment_randomization_v2::PhysicalOwnerV2;
        let full = canonical_v2_full_reset(99);
        let oracle = full_session_on_environment_v2(99);
        assert_eq!(full.deck_ids, oracle.deck_ids);
        assert_eq!(full.deck_hashes, oracle.deck_hashes);
        assert_eq!(full.episode_id, oracle.episode_id);
        assert_eq!(full.max_physical_decisions, oracle.max_physical_decisions);
        assert_eq!(full.max_policy_steps, oracle.max_policy_steps);
        assert_eq!(full.state, oracle.state);
        assert_eq!(
            full.surface.harness_public_context(),
            oracle.surface.harness_public_context()
        );
        assert_eq!(
            full.surface.privileged_scan_context().unwrap(),
            oracle.surface.privileged_scan_context().unwrap()
        );
        assert_eq!(full.environment_revision, 0);
        assert_eq!(full.policy_step_count, 0);
        assert_eq!(full.physical_decision_count, 0);
        assert!(full.terminal.is_none());
        assert_eq!(
            serde_json::to_vec(&full.current_response()).unwrap(),
            serde_json::to_vec(&oracle.current_response()).unwrap()
        );

        assert!(full.state.legacy_rng().is_none());
        let v2 = full
            .state
            .environment_randomization_v2()
            .expect("v2 randomness");
        assert_eq!(v2.pair_environment_seed(), 99);
        assert_eq!(v2.next_live_shuffle_ordinal(PhysicalOwnerV2::P0), 0);
        assert_eq!(v2.next_live_shuffle_ordinal(PhysicalOwnerV2::P1), 0);
        assert_eq!(
            full.state.diagnostic_state_hash_algorithm(),
            "fnv1a64-serde-json-game-state-envelope-v9"
        );
        let serialized = serde_json::to_value(&full.state).unwrap();
        assert!(serialized.get("environment_randomization_v2").is_some());
        assert!(serialized.get("rng").is_none());

        let current = full.current.as_ref().expect("current decision exists");
        assert_eq!(current.physical_decision_id, 0);
        assert_eq!(current.environment_revision, 0);
        assert_eq!(current.bound_policy_step_count, 0);
        assert_eq!(current.bound_physical_decision_count, 0);

        let fast = canonical_v2_fast_reset(99);
        let fast_oracle = fast_flat_v2_session_on_environment_v2(99);
        assert_eq!(fast.deck_ids, fast_oracle.deck_ids);
        assert_eq!(fast.deck_hashes, fast_oracle.deck_hashes);
        assert_eq!(fast.episode_id, fast_oracle.episode_id);
        assert_eq!(
            fast.max_physical_decisions,
            fast_oracle.max_physical_decisions
        );
        assert_eq!(fast.max_policy_steps, fast_oracle.max_policy_steps);
        assert_eq!(fast.state, fast_oracle.state);
        assert_eq!(
            fast.surface.harness_public_context(),
            fast_oracle.surface.harness_public_context()
        );
        assert_eq!(
            fast.surface.privileged_scan_context().unwrap(),
            fast_oracle.surface.privileged_scan_context().unwrap()
        );
        assert_eq!(fast.environment_revision, 0);
        assert_eq!(fast.policy_step_count, 0);
        assert_eq!(fast.physical_decision_count, 0);
        assert!(fast.terminal.is_none());
        assert_eq!(fast.current, fast_oracle.current);
        assert!(fast.flat_action_cache_spare.is_none());
        assert!(fast.flat_action_cache_spare_v2.is_none());

        // Full and fast views of the same v2 decision agree.
        assert_eq!(fast.state, full.state);
        let fast_current = fast.current.as_ref().expect("fast current exists");
        assert_eq!(current.actor, fast_current.actor);
        assert_eq!(
            current.physical_decision_id,
            fast_current.physical_decision_id
        );
        assert_eq!(current.substep_index, fast_current.substep_index);
        assert_eq!(current.substep_count, fast_current.substep_count);
        assert_eq!(current.candidates.len(), fast_current.candidates.len());
        for (full_candidate, fast_candidate) in
            current.candidates.iter().zip(&fast_current.candidates)
        {
            assert_eq!(full_candidate.record.semantic, fast_candidate.semantic);
            assert_eq!(full_candidate.policy_action, fast_candidate.policy_action);
        }
    }

    #[test]
    fn v2_reset_combined_fast_constructor_populates_only_the_v2_cache() {
        reset_test_flat_action_commitment_constructions();
        reset_test_flat_action_v2_commitment_constructions();
        reset_test_flat_action_v1_materializations();
        let fast = canonical_v2_fast_reset(99);
        assert_eq!(
            test_flat_action_v2_commitment_constructions(),
            1,
            "exactly one V2 commitment"
        );
        assert_eq!(
            test_flat_action_commitment_constructions(),
            0,
            "zero V1 commitments"
        );
        assert_eq!(
            test_flat_action_v1_materializations(),
            0,
            "zero V1 materializations"
        );
        assert_eq!(fast.flat_action_contract_mode, FlatActionContractModeV1::V2);
        assert!(fast.flat_action_cache_spare.is_none());
        assert!(fast.flat_action_cache_spare_v2.is_none());
        let current = fast.current.as_ref().expect("current decision exists");
        assert!(current.flat_action_cache.is_none());
        assert!(current.flat_action_cache_error.is_none());
        assert!(current.flat_action_cache_v2.is_some());
        assert!(current.flat_action_cache_error_v2.is_none());

        let oracle = fast_flat_v2_session_on_environment_v2(99);
        assert_eq!(
            current.flat_action_cache_v2,
            oracle.current.as_ref().unwrap().flat_action_cache_v2,
            "binding and rows equal the injected flat-action-V2 oracle"
        );

        // V1 encoding rejects the V2-contract session without materializing.
        let decision = match fast.current_response() {
            FastActorResponseV1::Decision(decision) => decision,
            FastActorResponseV1::Terminal(_) => panic!("session is live"),
        };
        let mut actions = [poison_flat_action(); 4];
        let mut refs = [poison_flat_ref(); 4];
        let mut objects = [poison_flat_object(); 4];
        let original_actions = actions;
        let original_refs = refs;
        let original_objects = objects;
        let error = fast
            .encode_current_flat_action_slice_v1(
                decision,
                &mut FlatActionDecisionSliceBuffersV1 {
                    actions: &mut actions,
                    refs: &mut refs,
                    objects: &mut objects,
                },
            )
            .unwrap_err();
        assert_eq!(error, FlatActionDecisionSliceErrorV1::CorruptCurrentBinding);
        assert_eq!(actions, original_actions);
        assert_eq!(refs, original_refs);
        assert_eq!(objects, original_objects);
        assert_eq!(
            test_flat_action_v1_materializations(),
            0,
            "V1 rejection must not materialize"
        );
    }

    // This golden is pinned to the default CardDB, without the optional FDN catalog.
    #[cfg(not(feature = "limited-fdn-fixtures"))]
    #[test]
    fn v2_reset_reuses_pre_constructor_pins_and_is_root_sensitive() {
        use crate::environment_randomization_v2::PhysicalOwnerV2;
        let full = canonical_v2_full_reset(99);
        let fast = canonical_v2_fast_reset(99);
        // Re-baselined with `environment_hashes_are_diagnostic_dispatched_with_exact_goldens`
        // for the end-of-combat clear (CR 511.3 rules fix).
        assert_eq!(
            full.privileged_environment_hash(),
            0x0c88_9c3d_6e6f_0b25,
            "pre-constructor policy pin is reused, not minted"
        );
        assert_eq!(
            full.privileged_core_environment_hash(),
            0x8d0b_adfb_fe88_c092,
            "pre-constructor core pin is reused, not minted"
        );
        assert_eq!(
            fast.privileged_core_environment_hash(),
            0x8d0b_adfb_fe88_c092,
            "full and fast v2 core hashes are equal and equal the pin"
        );

        // Same-root construction is byte-deterministic.
        let full_again = canonical_v2_full_reset(99);
        assert_eq!(
            serde_json::to_vec(&full.state).unwrap(),
            serde_json::to_vec(&full_again.state).unwrap()
        );
        assert_eq!(
            serde_json::to_vec(&full.current_response()).unwrap(),
            serde_json::to_vec(&full_again.current_response()).unwrap()
        );

        // Root 100 is retained exactly and moves every derived quantity.
        let full_100 = canonical_v2_full_reset(100);
        assert_eq!(
            full_100
                .state
                .environment_randomization_v2()
                .expect("v2 randomness")
                .pair_environment_seed(),
            100
        );
        assert!(
            definition_order(&full.state, PlayerId::P0)
                != definition_order(&full_100.state, PlayerId::P0)
                || definition_order(&full.state, PlayerId::P1)
                    != definition_order(&full_100.state, PlayerId::P1),
            "root 100 changes at least one owner's complete definition order"
        );
        assert_ne!(
            full.state.diagnostic_state_hash(),
            full_100.state.diagnostic_state_hash()
        );
        assert_ne!(
            full_100.privileged_environment_hash(),
            0x0c88_9c3d_6e6f_0b25
        );
        assert_ne!(
            full_100.privileged_core_environment_hash(),
            0x8d0b_adfb_fe88_c092
        );

        // Root u64::MAX succeeds and stays exact full-width in both.
        let full_max = canonical_v2_full_reset(u64::MAX);
        let fast_max = canonical_v2_fast_reset(u64::MAX);
        for state in [&full_max.state, &fast_max.state] {
            assert!(state.legacy_rng().is_none());
            let v2 = state.environment_randomization_v2().expect("v2 randomness");
            assert_eq!(v2.pair_environment_seed(), u64::MAX);
            assert_eq!(v2.next_live_shuffle_ordinal(PhysicalOwnerV2::P0), 0);
            assert_eq!(v2.next_live_shuffle_ordinal(PhysicalOwnerV2::P1), 0);
            assert_eq!(
                state.diagnostic_state_hash_algorithm(),
                "fnv1a64-serde-json-game-state-envelope-v9"
            );
        }
        assert_eq!(
            full_max.state, fast_max.state,
            "full/fast state parity at max root"
        );
        assert_eq!(
            full_max.privileged_core_environment_hash(),
            fast_max.privileged_core_environment_hash(),
            "full/fast core parity at max root"
        );
    }

    #[test]
    fn v2_reset_error_boundaries_are_typed_and_seat_exact() {
        const SEAT_0_MESSAGE: &str =
            "unsupported deck_id for seat 0; supported exact canonical ids are \"Wildfire\", \"Rally\", \"Affinity\", \"Elves\", \"Spy\", \"Burn\", \"Terror\", \"CawGates\", \"Faeries\"";
        const SEAT_1_MESSAGE: &str =
            "unsupported deck_id for seat 1; supported exact canonical ids are \"Wildfire\", \"Rally\", \"Affinity\", \"Elves\", \"Spy\", \"Burn\", \"Terror\", \"CawGates\", \"Faeries\"";
        let both_bad: SessionDeckIdsV1 = ["NotADeck".to_string(), "AlsoNotADeck".to_string()];
        let error = match RlEpisodeSessionV1::reset_with_decks_and_limits_environment_v2(
            1,
            99,
            8,
            1024,
            both_bad.clone(),
        ) {
            Err(error) => error,
            Ok(_) => panic!("both-bad deck ids must fail on the full API"),
        };
        assert_eq!(error.code, RlSessionErrorCode::UnsupportedDeck);
        assert_eq!(
            error.message, SEAT_0_MESSAGE,
            "bad-P0 precedence on the full API"
        );
        let error =
            match FastActorSessionV1::reset_with_decks_and_limits_flat_action_v2_environment_v2(
                1, 99, 8, 1024, both_bad,
            ) {
                Err(error) => error,
                Ok(_) => panic!("both-bad deck ids must fail on the fast API"),
            };
        assert_eq!(error.code, RlSessionErrorCode::UnsupportedDeck);
        assert_eq!(
            error.message, SEAT_0_MESSAGE,
            "bad-P0 precedence on the fast API"
        );
        let p1_bad: SessionDeckIdsV1 = [CANONICAL_BURN_DECK_ID.to_string(), "NotADeck".to_string()];
        let error =
            match FastActorSessionV1::reset_with_decks_and_limits_flat_action_v2_environment_v2(
                1,
                99,
                8,
                1024,
                p1_bad.clone(),
            ) {
                Err(error) => error,
                Ok(_) => panic!("a bad P1 deck id must fail on the fast API"),
            };
        assert_eq!(error.code, RlSessionErrorCode::UnsupportedDeck);
        assert_eq!(
            error.message, SEAT_1_MESSAGE,
            "exact seat-1 reporting on the fast API"
        );
        let error = match RlEpisodeSessionV1::reset_with_decks_and_limits_environment_v2(
            1, 99, 8, 1024, p1_bad,
        ) {
            Err(error) => error,
            Ok(_) => panic!("a bad P1 deck id must fail on the full API too"),
        };
        assert_eq!(error.code, RlSessionErrorCode::UnsupportedDeck);
        assert_eq!(
            error.message, SEAT_1_MESSAGE,
            "exact seat-1 reporting on the full API"
        );

        // The shared private mapper, unit-tested directly.
        let deck_error =
            map_deck_pair_build_error_v2(crate::rl::DeckPairBuildErrorV2::DeckPreflight(
                crate::card_def::DeckPreflightError::UnknownCardDefinition {
                    index: 0,
                    card_def: 60_000,
                },
            ));
        assert_eq!(deck_error.code, RlSessionErrorCode::UnsupportedDeck);
        assert_eq!(
            deck_error.message,
            "runtime deck catalog failed full-support preflight"
        );
        let kdf_error = map_deck_pair_build_error_v2(
            crate::rl::DeckPairBuildErrorV2::EnvironmentRandomization(
                crate::environment_randomization_v2::EnvironmentRandomizationErrorV2::OrdinalOverflow,
            ),
        );
        assert_eq!(kdf_error.code, RlSessionErrorCode::EnvironmentRandomization);
        assert_eq!(
            kdf_error.message, "v2 deck-pair build seed derivation failed: OrdinalOverflow",
            "the complete KDF Display text is retained"
        );
        assert_ne!(deck_error.code, kdf_error.code, "distinct typed codes");
        assert_eq!(
            session_error_code(&kdf_error.code),
            "environment_randomization"
        );
        assert_eq!(
            serde_json::to_string(&kdf_error.code).unwrap(),
            "\"environment_randomization\"",
            "serde name matches"
        );
    }

    #[test]
    fn v2_reset_failure_is_stateless_and_hash_paths_stay_quiet() {
        reset_test_flat_action_commitment_constructions();
        reset_test_flat_action_v2_commitment_constructions();
        reset_test_flat_action_v1_materializations();
        let bad: SessionDeckIdsV1 = ["NotADeck".to_string(), "AlsoNotADeck".to_string()];
        assert!(
            FastActorSessionV1::reset_with_decks_and_limits_flat_action_v2_environment_v2(
                1, 99, 8, 1024, bad,
            )
            .is_err()
        );
        assert_eq!(
            test_flat_action_v2_commitment_constructions(),
            0,
            "a failed reset constructs no flat-action cache"
        );
        assert_eq!(
            test_flat_action_commitment_constructions(),
            0,
            "a failed reset constructs no V1 commitments either"
        );
        assert_eq!(
            test_flat_action_v1_materializations(),
            0,
            "a failed reset materializes no V1 rows"
        );
        let recovered = canonical_v2_fast_reset(99);
        assert_eq!(
            test_flat_action_v2_commitment_constructions(),
            1,
            "the subsequent valid reset constructs exactly one V2 commitment"
        );
        let pristine = canonical_v2_fast_reset(99);
        assert_eq!(
            serde_json::to_vec(&recovered.state).unwrap(),
            serde_json::to_vec(&pristine.state).unwrap(),
            "recovery is byte-equivalent to a pristine reset"
        );
        assert_eq!(recovered.current, pristine.current);

        reset_test_exact_environment_hash_calls();
        reset_test_exact_surface_hash_calls();
        let mut full = canonical_v2_full_reset(99);
        let mut fast = canonical_v2_fast_reset(99);
        let _ = full.current_response();
        let _ = fast.current_response();
        let response = full.current_response();
        let (step, index, id) = first_action(&response);
        full.step(1, step, index, &id).unwrap();
        fast.step(1, 0, 0).unwrap();
        assert_eq!(
            test_exact_environment_hash_calls(),
            0,
            "v2 resets, reads, and accepted steps compute no policy-environment hashes"
        );
        assert_eq!(
            test_exact_surface_hash_calls(),
            0,
            "owned v2 session resets compute no exact standalone surface hashes"
        );
        let _ = full.privileged_environment_hash();
        assert_eq!(test_exact_environment_hash_calls(), 1);
        assert_eq!(test_exact_surface_hash_calls(), 0);
        let _ = full.privileged_core_environment_hash();
        let _ = fast.privileged_core_environment_hash();
        assert_eq!(
            test_exact_environment_hash_calls(),
            1,
            "core audit calls do not raise the policy-environment count"
        );
        assert_eq!(test_exact_surface_hash_calls(), 0);
    }

    #[test]
    fn v2_reset_zero_physical_limit_reaches_the_decision_cap_terminal() {
        use crate::environment_randomization_v2::PhysicalOwnerV2;
        let legacy_zero = RlEpisodeSessionV1::reset_with_decks_and_limits(
            1,
            99,
            0,
            1024,
            canonical_burn_mirror_deck_ids(),
        )
        .unwrap();
        let legacy_terminal = legacy_zero.terminal.as_ref().expect("legacy cap terminal");

        let full = RlEpisodeSessionV1::reset_with_decks_and_limits_environment_v2(
            1,
            99,
            0,
            1024,
            canonical_burn_mirror_deck_ids(),
        )
        .expect("zero-limit v2 reset succeeds");
        let fast = FastActorSessionV1::reset_with_decks_and_limits_flat_action_v2_environment_v2(
            1,
            99,
            0,
            1024,
            canonical_burn_mirror_deck_ids(),
        )
        .expect("zero-limit fast v2 reset succeeds");
        for (terminal, current_none, revision, policy_count, physical_count) in [
            (
                full.terminal.as_ref(),
                full.current.is_none(),
                full.environment_revision,
                full.policy_step_count,
                full.physical_decision_count,
            ),
            (
                fast.terminal.as_ref(),
                fast.current.is_none(),
                fast.environment_revision,
                fast.policy_step_count,
                fast.physical_decision_count,
            ),
        ] {
            let terminal = terminal.expect("decision-cap terminal exists");
            assert_eq!(
                terminal, legacy_terminal,
                "the complete terminal equals the legacy zero-limit terminal, \
                 which also proves full/fast parity"
            );
            assert!(current_none, "no current decision at the cap");
            assert_eq!(revision, 0);
            assert_eq!(policy_count, 0);
            assert_eq!(physical_count, 0);
        }
        assert!(fast.flat_action_cache_spare.is_none());
        assert!(fast.flat_action_cache_spare_v2.is_none());
        for state in [&full.state, &fast.state] {
            assert!(state.legacy_rng().is_none());
            let v2 = state.environment_randomization_v2().expect("v2 randomness");
            assert_eq!(v2.pair_environment_seed(), 99);
            assert_eq!(v2.next_live_shuffle_ordinal(PhysicalOwnerV2::P0), 0);
            assert_eq!(v2.next_live_shuffle_ordinal(PhysicalOwnerV2::P1), 0);
        }
    }

    #[cfg(not(feature = "limited-fdn-fixtures"))]
    const V5_TRANSCRIPT_INPUTS: [&str; 5] = [
        "{\"request_type\":\"step\",\"schema_version\":5,\"request_id\":\"v5-transcript-1\",\"episode_id\":1,\"expected_step\":0,\"selected_index\":0,\"selected_action_id\":\"none\"}",
        "{\"request_type\":\"reset\",\"schema_version\":5,\"request_id\":\"v5-transcript-2\",\"deck_ids\":[\"Burn\",\"Burn\"],\"episode_id\":1,\"env_seed\":99,\"max_physical_decisions\":8,\"max_policy_steps\":1024}",
        "{\"request_type\":\"reset\",\"schema_version\":5,\"request_id\":\"v5-transcript-2\",\"deck_ids\":[\"Burn\",\"Burn\"],\"episode_id\":1,\"env_seed\":99,\"max_physical_decisions\":8,\"max_policy_steps\":1024}",
        "{\"request_type\":\"step\",\"schema_version\":5,\"request_id\":\"v5-transcript-4\",\"episode_id\":1,\"expected_step\":0,\"selected_index\":0,\"selected_action_id\":\"legal-action-v5:c7876642d50fe9e6\"}",
        "{\"request_type\":\"reset\",\"schema_version\":5,\"request_id\":\"v5-transcript-5\",\"deck_ids\":[\"Burn\",\"Burn\"],\"episode_id\":1,\"env_seed\":99,\"max_physical_decisions\":0,\"max_policy_steps\":1024}",
    ];
    /// Recaptured at the exact final-card head after its CardDB identity
    /// changed. The V5 schema, protocol, and response layout stay unchanged.
    /// Re-captured again for the pauper-meta-cards-v1 card lane's wave 1
    /// (Task 13, identity finalisation): the wave's 21 new cards moved
    /// KERNEL_CARDDB_HASH, embedded in the real Burn-deck decision transcript
    /// above. Old value:
    /// "a583c2309a25d79371ffa729c8eedcfb830b2887c794ee283bbb6b0a2e2541e2".
    ///
    /// Re-captured again for the Phase 1 card lane merge (2026-09): merging
    /// lead/pauper-meta-cards-v1 (wave 1 + wave 2/Urzatron) into the Phase 1
    /// branch moved KERNEL_CARDDB_HASH again (from 0xde59_c501_e943_f3fd to
    /// 0x064a_..._ab3c (catalog v34)), embedded in the same transcript. Old
    /// (wave-1) value:
    /// "d0494851dbd7d944dab4cbca34e443ceedaf6a7269a0125cd1a7533c7b38f110". New
    /// value is this test's own live-computed digest, read directly from a
    /// failing run (never hand-typed).
    #[cfg(not(feature = "limited-fdn-fixtures"))]
    const V5_TRANSCRIPT_SHA256: &str =
        "0fc9037c84941caed781c812749852d74186ae29adfaa6d7181cd701653fa2b2";

    fn v6_reset_line(request_id: &str, root: u64, max_physical_decisions: u64) -> String {
        format!(
            "{{\"request_type\":\"reset\",\"schema_version\":6,\"request_id\":\"{request_id}\",\"deck_ids\":[\"Burn\",\"Burn\"],\"episode_id\":1,\"pair_environment_seed\":{root},\"max_physical_decisions\":{max_physical_decisions},\"max_policy_steps\":1024}}"
        )
    }

    fn v5_reset_line(request_id: &str, env_seed: u64, max_physical_decisions: u64) -> String {
        format!(
            "{{\"request_type\":\"reset\",\"schema_version\":5,\"request_id\":\"{request_id}\",\"deck_ids\":[\"Burn\",\"Burn\"],\"episode_id\":1,\"env_seed\":{env_seed},\"max_physical_decisions\":{max_physical_decisions},\"max_policy_steps\":1024}}"
        )
    }

    fn step_line(
        schema_version: u32,
        request_id: &str,
        expected_step: u64,
        action_id: &str,
    ) -> String {
        format!(
            "{{\"request_type\":\"step\",\"schema_version\":{schema_version},\"request_id\":\"{request_id}\",\"episode_id\":1,\"expected_step\":{expected_step},\"selected_index\":0,\"selected_action_id\":\"{action_id}\"}}"
        )
    }

    fn parse_line(line: &str) -> serde_json::Value {
        serde_json::from_str(line).expect("response line parses")
    }

    /// Explicit expected V6 provenance, constructed from the same identity
    /// constants V1 reports, without touching either V6 helper.
    fn expected_v6_provenance() -> serde_json::Value {
        serde_json::json!({
            "protocol": RL_SESSION_PROTOCOL_NAME,
            "protocol_version": 6,
            "schema_version": 6,
            "kernel_version": KERNEL_VERSION,
            "surface_version": H2_PREDICATE_VERSION,
            "policy_surface_version": POLICY_SURFACE_VERSION,
            "card_db_hash": KERNEL_CARDDB_HASH,
        })
    }

    fn first_action_of(response: &serde_json::Value) -> (u64, String) {
        (
            response["step"].as_u64().expect("step"),
            response["legal_actions"][0]["stable_id"]
                .as_str()
                .expect("stable id")
                .to_string(),
        )
    }

    /// Test-only mirror of every private `CurrentDecisionV1` field with
    /// comparable types: observation, the full ordered candidate records
    /// plus executable policy-action bindings, revision, and bound counters.
    #[derive(Debug, Clone, PartialEq)]
    struct CurrentDecisionFingerprintV1 {
        actor: PlayerId,
        physical_decision_id: u64,
        substep_index: u32,
        substep_count: u32,
        observation: ObservationV5,
        candidates: Vec<crate::rl::PolicyLegalActionCandidateV5>,
        environment_revision: u64,
        bound_policy_step_count: u64,
        bound_physical_decision_count: u64,
    }

    /// Genuinely complete private-session fingerprint for nonmutation
    /// proofs: wire version, deck identity, limits, byte-complete state,
    /// both surface contexts, revision, counters, the complete private
    /// current decision, the complete terminal, and the serialized current
    /// response.
    #[derive(Debug, Clone, PartialEq)]
    struct ActiveSessionFingerprintV1 {
        wire_version_is_v6: bool,
        deck_ids: SessionDeckIdsV1,
        deck_hashes: SessionDeckHashesV1,
        episode_id: u64,
        max_physical_decisions: u64,
        max_policy_steps: u64,
        state_bytes: String,
        harness_context: crate::surface_v2::HarnessSurfacePublicContextV2,
        scan_context: PolicySurfaceContextIdsV5,
        environment_revision: u64,
        policy_step_count: u64,
        physical_decision_count: u64,
        current: Option<CurrentDecisionFingerprintV1>,
        terminal: Option<RlSessionTerminalV1>,
        current_response_bytes: Vec<u8>,
    }

    fn active_fingerprint(server: &KernelRlJsonlServerV1) -> ActiveSessionFingerprintV1 {
        let active = server.active.as_ref().expect("an active session exists");
        let session = &active.session;
        ActiveSessionFingerprintV1 {
            wire_version_is_v6: active.wire_version == KernelRlWireVersionV1::V6,
            deck_ids: session.deck_ids.clone(),
            deck_hashes: session.deck_hashes,
            episode_id: session.episode_id,
            max_physical_decisions: session.max_physical_decisions,
            max_policy_steps: session.max_policy_steps,
            state_bytes: serde_json::to_string(&session.state).expect("state serializes"),
            harness_context: session.surface.harness_public_context(),
            scan_context: session
                .surface
                .privileged_scan_context()
                .expect("scan context"),
            environment_revision: session.environment_revision,
            policy_step_count: session.policy_step_count,
            physical_decision_count: session.physical_decision_count,
            current: session
                .current
                .as_ref()
                .map(|current| CurrentDecisionFingerprintV1 {
                    actor: current.actor,
                    physical_decision_id: current.physical_decision_id,
                    substep_index: current.substep_index,
                    substep_count: current.substep_count,
                    observation: current.observation.clone(),
                    candidates: current.candidates.clone(),
                    environment_revision: current.environment_revision,
                    bound_policy_step_count: current.bound_policy_step_count,
                    bound_physical_decision_count: current.bound_physical_decision_count,
                }),
            terminal: session.terminal.clone(),
            current_response_bytes: serde_json::to_vec(&session.current_response())
                .expect("response serializes"),
        }
    }

    fn assert_no_secret_fields(value: &serde_json::Value, path: &str) {
        match value {
            serde_json::Value::Object(map) => {
                for (key, nested) in map {
                    let normalized = key.to_ascii_lowercase();
                    for forbidden in [
                        "seed",
                        "rng",
                        "random",
                        "diagnostic",
                        "state_hash",
                        "environment_hash",
                    ] {
                        assert!(
                            !normalized.contains(forbidden),
                            "response leaks field {key} (contains {forbidden}) at {path}"
                        );
                    }
                    assert_no_secret_fields(nested, &format!("{path}.{key}"));
                }
            }
            serde_json::Value::Array(items) => {
                for (index, nested) in items.iter().enumerate() {
                    assert_no_secret_fields(nested, &format!("{path}[{index}]"));
                }
            }
            _ => {}
        }
    }

    // This golden is pinned to the default CardDB, without the optional FDN catalog.
    #[cfg(not(feature = "limited-fdn-fixtures"))]
    #[test]
    fn jsonl_v6_frozen_v5_bytes_and_api() {
        use sha2::Digest as _;
        assert_eq!(RL_SESSION_SCHEMA_VERSION, 5);
        assert_eq!(RL_SESSION_PROTOCOL_VERSION, 5);
        let provenance = RlSessionProvenanceV1::current();
        assert_eq!(provenance.protocol_version, 5);
        assert_eq!(provenance.schema_version, 5);
        assert_eq!(provenance.protocol, RL_SESSION_PROTOCOL_NAME);

        let mut server = KernelRlJsonlServerV1::new();
        let outputs: Vec<String> = V5_TRANSCRIPT_INPUTS
            .iter()
            .map(|line| server.handle_line(line))
            .collect();
        assert_eq!(
            outputs[1], outputs[2],
            "the identical immediate retry is byte-identical"
        );
        let mut transcript = String::new();
        for output in &outputs {
            transcript.push_str(output);
            transcript.push('\n');
        }
        let mut hasher = sha2::Sha256::new();
        hasher.update(transcript.as_bytes());
        let observed = hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        assert_eq!(
            observed, V5_TRANSCRIPT_SHA256,
            "the parent-captured V5 transcript bytes are frozen"
        );
        // The concrete V5 response surface stays independently round-trippable.
        for output in &outputs {
            let response: KernelRlResponseV1 =
                serde_json::from_str(output).expect("V5 response deserializes");
            assert_eq!(&serialize_response(response), output);
        }
    }

    #[test]
    fn jsonl_v6_response_vocabulary_and_real_activation() {
        let mut server = KernelRlJsonlServerV1::new();
        let reset_response_line = server.handle_line(&v6_reset_line("a1", 99, 8));
        let reset_response = parse_line(&reset_response_line);
        assert_eq!(reset_response["response_type"], "decision");
        assert_eq!(reset_response["schema_version"], 6);
        assert_eq!(reset_response["provenance"]["protocol_version"], 6);
        assert_eq!(reset_response["provenance"]["schema_version"], 6);
        assert_eq!(reset_response["observation"]["schema_version"], 5);
        for action in reset_response["legal_actions"].as_array().expect("actions") {
            assert_eq!(action["schema_version"], 5);
        }

        {
            let active = server.active.as_ref().expect("active session");
            assert_eq!(active.wire_version, KernelRlWireVersionV1::V6);
            assert!(active.session.state.legacy_rng().is_none());
            let v2 = active
                .session
                .state
                .environment_randomization_v2()
                .expect("environment-v2 randomness");
            assert_eq!(v2.pair_environment_seed(), 99);
            assert_eq!(
                active.session.state.diagnostic_state_hash_algorithm(),
                "fnv1a64-serde-json-game-state-envelope-v9"
            );
        }

        // Independent non-circular oracle: destructure the accepted direct
        // v2 reset and explicitly construct every expected wire field. No
        // V6 conversion or serialization helper participates.
        let direct = canonical_v2_full_reset(99);
        let RlSessionResponseV1::Decision(direct_decision) = direct.current_response() else {
            panic!("the direct v2 reset yields a decision");
        };
        let expected_decision = serde_json::json!({
            "response_type": "decision",
            "schema_version": 6,
            "request_id": "a1",
            "provenance": expected_v6_provenance(),
            "deck_ids": direct_decision.deck_ids,
            "deck_hashes": direct_decision.deck_hashes,
            "episode_id": direct_decision.episode_id,
            "step": direct_decision.step,
            "physical_decision_id": direct_decision.physical_decision_id,
            "substep_index": direct_decision.substep_index,
            "substep_count": direct_decision.substep_count,
            "acting_player": direct_decision.acting_player,
            "observation": direct_decision.observation,
            "legal_actions": direct_decision.legal_actions,
            "reward": direct_decision.reward,
        });
        assert_eq!(
            reset_response, expected_decision,
            "every wire decision field equals the direct environment-v2 reset"
        );

        // One successful Step keeps outer/provenance 6 and nested 5.
        let (step, action_id) = first_action_of(&reset_response);
        let step_response_line = server.handle_line(&step_line(6, "a2", step, &action_id));
        let step_response = parse_line(&step_response_line);
        assert_eq!(step_response["response_type"], "decision");
        assert_eq!(step_response["schema_version"], 6);
        assert_eq!(step_response["provenance"]["protocol_version"], 6);
        assert_eq!(step_response["provenance"]["schema_version"], 6);
        assert_eq!(step_response["observation"]["schema_version"], 5);
        for action in step_response["legal_actions"].as_array().expect("actions") {
            assert_eq!(action["schema_version"], 5);
        }

        // Zero-limit V6 Reset: complete field-by-field terminal equality
        // with the direct v2 zero-limit session, outer/provenance 6.
        let terminal_line = server.handle_line(&v6_reset_line("a3", 99, 0));
        let terminal_response = parse_line(&terminal_line);
        assert_eq!(terminal_response["response_type"], "terminal");
        assert_eq!(terminal_response["schema_version"], 6);
        assert_eq!(terminal_response["provenance"]["schema_version"], 6);
        assert_eq!(terminal_response["provenance"]["protocol_version"], 6);
        let direct_zero = RlEpisodeSessionV1::reset_with_decks_and_limits_environment_v2(
            1,
            99,
            0,
            1024,
            canonical_burn_mirror_deck_ids(),
        )
        .expect("zero-limit direct reset");
        let RlSessionResponseV1::Terminal(direct_terminal) = direct_zero.current_response() else {
            panic!("the zero-limit direct reset is terminal");
        };
        let expected_terminal = serde_json::json!({
            "response_type": "terminal",
            "schema_version": 6,
            "request_id": "a3",
            "provenance": expected_v6_provenance(),
            "deck_ids": direct_terminal.deck_ids,
            "deck_hashes": direct_terminal.deck_hashes,
            "episode_id": direct_terminal.episode_id,
            "terminal_outcome": direct_terminal.terminal_outcome,
            "terminal_classification": direct_terminal.terminal_classification,
            "terminal_code": direct_terminal.terminal_code,
            "winner": direct_terminal.winner,
            "terminal_reward": direct_terminal.terminal_reward,
            "terminal_reason": direct_terminal.terminal_reason,
            "policy_step_count": direct_terminal.policy_step_count,
            "physical_decision_count": direct_terminal.physical_decision_count,
        });
        assert_eq!(
            terminal_response, expected_terminal,
            "every wire terminal field equals the direct environment-v2 terminal"
        );

        // Concrete public V6 round trip for all three wire lines.
        for line in [&reset_response_line, &step_response_line, &terminal_line] {
            let response: KernelRlResponseV6 =
                serde_json::from_str(line).expect("V6 response deserializes");
            assert_eq!(
                &serde_json::to_string(&response).expect("V6 response reserializes"),
                line,
                "public KernelRlResponseV6 round-trips exactly"
            );
        }

        for line in [&reset_response, &step_response, &terminal_response] {
            assert_no_secret_fields(line, "$");
        }
    }

    #[test]
    fn jsonl_v6_strict_dispatch_and_smuggling_resistance() {
        let mut server = KernelRlJsonlServerV1::new();
        let anchor_line = v6_reset_line("s1", 99, 8);
        let anchor_response = server.handle_line(&anchor_line);
        assert_eq!(parse_line(&anchor_response)["response_type"], "decision");
        let fingerprint = active_fingerprint(&server);
        let anchor_exchange = server.last_exchange.clone();
        assert!(anchor_exchange.is_some(), "the anchor reset is cached");

        let cases: [(&str, String, u32, &str, Option<&str>); 10] = [
            (
                "schema 6 with only env_seed",
                "{\"request_type\":\"reset\",\"schema_version\":6,\"request_id\":\"smug1\",\"deck_ids\":[\"Burn\",\"Burn\"],\"episode_id\":1,\"env_seed\":99,\"max_physical_decisions\":8,\"max_policy_steps\":1024}".to_string(),
                6,
                "request does not match the v6 protocol schema",
                Some("smug1"),
            ),
            (
                "schema 6 with both seed fields",
                "{\"request_type\":\"reset\",\"schema_version\":6,\"request_id\":\"smug2\",\"deck_ids\":[\"Burn\",\"Burn\"],\"episode_id\":1,\"pair_environment_seed\":99,\"env_seed\":99,\"max_physical_decisions\":8,\"max_policy_steps\":1024}".to_string(),
                6,
                "request does not match the v6 protocol schema",
                Some("smug2"),
            ),
            (
                "schema 5 with only pair_environment_seed",
                "{\"request_type\":\"reset\",\"schema_version\":5,\"request_id\":\"smug3\",\"deck_ids\":[\"Burn\",\"Burn\"],\"episode_id\":1,\"pair_environment_seed\":99,\"max_physical_decisions\":8,\"max_policy_steps\":1024}".to_string(),
                5,
                "request does not match the v5 protocol schema",
                Some("smug3"),
            ),
            (
                "duplicate root schema_version 5 then 6",
                "{\"request_type\":\"reset\",\"schema_version\":5,\"schema_version\":6,\"request_id\":\"SECRET-DUP\",\"deck_ids\":[\"Burn\",\"Burn\"],\"episode_id\":1,\"env_seed\":99,\"max_physical_decisions\":8,\"max_policy_steps\":1024}".to_string(),
                5,
                "request does not match the v5 protocol schema",
                None,
            ),
            (
                "duplicate root schema_version 6 then 5",
                "{\"request_type\":\"reset\",\"schema_version\":6,\"schema_version\":5,\"request_id\":\"SECRET-DUP2\",\"deck_ids\":[\"Burn\",\"Burn\"],\"episode_id\":1,\"pair_environment_seed\":99,\"max_physical_decisions\":8,\"max_policy_steps\":1024}".to_string(),
                5,
                "request does not match the v5 protocol schema",
                None,
            ),
            (
                "nested duplicate keys",
                "{\"request_type\":\"step\",\"schema_version\":6,\"request_id\":\"SECRET-NEST\",\"episode_id\":1,\"expected_step\":0,\"selected_index\":0,\"selected_action_id\":\"x\",\"extra\":{\"a\":1,\"a\":2}}".to_string(),
                5,
                "request does not match the v5 protocol schema",
                None,
            ),
            (
                "missing version with a secret ID",
                "{\"request_type\":\"reset\",\"request_id\":\"SECRET-MISSING\",\"deck_ids\":[\"Burn\",\"Burn\"],\"episode_id\":1,\"env_seed\":99,\"max_physical_decisions\":8,\"max_policy_steps\":1024}".to_string(),
                5,
                "request does not match the v5 protocol schema",
                None,
            ),
            (
                "string version with a secret ID",
                "{\"request_type\":\"reset\",\"schema_version\":\"6\",\"request_id\":\"SECRET-STRING\",\"deck_ids\":[\"Burn\",\"Burn\"],\"episode_id\":1,\"pair_environment_seed\":99,\"max_physical_decisions\":8,\"max_policy_steps\":1024}".to_string(),
                5,
                "request does not match the v5 protocol schema",
                None,
            ),
            (
                "fractional version",
                "{\"request_type\":\"reset\",\"schema_version\":5.5,\"request_id\":\"SECRET-FRAC\",\"deck_ids\":[\"Burn\",\"Burn\"],\"episode_id\":1,\"env_seed\":99,\"max_physical_decisions\":8,\"max_policy_steps\":1024}".to_string(),
                5,
                "request does not match the v5 protocol schema",
                None,
            ),
            (
                "out-of-range version",
                "{\"request_type\":\"reset\",\"schema_version\":4294967296,\"request_id\":\"SECRET-RANGE\",\"deck_ids\":[\"Burn\",\"Burn\"],\"episode_id\":1,\"env_seed\":99,\"max_physical_decisions\":8,\"max_policy_steps\":1024}".to_string(),
                5,
                "request does not match the v5 protocol schema",
                None,
            ),
        ];
        for (label, line, expected_schema, expected_message, expected_id) in cases {
            let response_line = server.handle_line(&line);
            let response = parse_line(&response_line);
            assert_eq!(
                response["schema_version"],
                u64::from(expected_schema),
                "{label}: envelope version"
            );
            assert_eq!(
                response["error"]["code"], "malformed_request",
                "{label}: code"
            );
            assert_eq!(
                response["error"]["message"], expected_message,
                "{label}: message"
            );
            match expected_id {
                Some(id) => assert_eq!(response["request_id"], id, "{label}: id"),
                None => {
                    assert!(response["request_id"].is_null(), "{label}: null id");
                    assert!(
                        !response_line.contains("SECRET"),
                        "{label}: no secret reflection"
                    );
                }
            }
            assert_eq!(
                active_fingerprint(&server),
                fingerprint,
                "{label}: active session unchanged"
            );
            assert_eq!(
                server.last_exchange, anchor_exchange,
                "{label}: the private cached exchange is untouched"
            );
            assert_eq!(
                server.handle_line(&anchor_line),
                anchor_response,
                "{label}: cached anchor bytes unchanged"
            );
            assert_eq!(
                server.last_exchange, anchor_exchange,
                "{label}: a cache hit does not replace the cached exchange"
            );
        }

        // Unsupported V5-shaped numeric version: frozen V5 error with ID.
        let unsupported = "{\"request_type\":\"reset\",\"schema_version\":3,\"request_id\":\"u1\",\"deck_ids\":[\"Burn\",\"Burn\"],\"episode_id\":1,\"env_seed\":99,\"max_physical_decisions\":8,\"max_policy_steps\":1024}";
        let response = parse_line(&server.handle_line(unsupported));
        assert_eq!(response["schema_version"], 5);
        assert_eq!(response["request_id"], "u1");
        assert_eq!(response["error"]["code"], "schema_version_mismatch");
        assert_eq!(
            response["error"]["message"],
            "unsupported request schema_version"
        );
        assert_eq!(active_fingerprint(&server), fingerprint);
        assert_eq!(
            server.last_exchange, anchor_exchange,
            "an unsupported schema never replaces the cached exchange"
        );
        assert_eq!(
            server.handle_line(&anchor_line),
            anchor_response,
            "unsupported schema is never cached"
        );
    }

    #[test]
    fn jsonl_v6_semantic_retry_and_profiling() {
        let mut profile = RlPhaseProfileV1::default();
        let mut server = KernelRlJsonlServerV1::new();
        let request_a = v6_reset_line("r1", 99, 8);
        // The same typed payload with different key order and whitespace.
        let request_a_reordered = "{ \"schema_version\":6,\"request_id\":\"r1\",\"request_type\":\"reset\",\"episode_id\":1,\"deck_ids\":[\"Burn\",\"Burn\"],\"max_policy_steps\":1024,\"max_physical_decisions\":8,\"pair_environment_seed\":99 }";
        let request_changed_root = v6_reset_line("r1", 100, 8);

        let response1 = server.handle_line_profiled(&request_a, &mut profile);
        let fingerprint = active_fingerprint(&server);
        let response2 = server.handle_line_profiled(request_a_reordered, &mut profile);
        assert_eq!(
            active_fingerprint(&server),
            fingerprint,
            "the reordered cache hit leaves the complete session untouched"
        );
        let response3 = server.handle_line_profiled(&request_changed_root, &mut profile);
        assert_eq!(
            active_fingerprint(&server),
            fingerprint,
            "the changed-root reuse mismatch leaves the complete session untouched"
        );
        let response4 = server.handle_line_profiled(&request_a, &mut profile);
        assert_eq!(
            active_fingerprint(&server),
            fingerprint,
            "the final retry leaves the complete session untouched"
        );

        assert_eq!(response1, response2, "typed retry ignores formatting");
        assert_eq!(response1, response4);
        let mismatch = parse_line(&response3);
        assert_eq!(mismatch["schema_version"], 6);
        assert_eq!(mismatch["error"]["code"], "request_id_reuse_mismatch");
        assert_eq!(
            mismatch["error"]["message"],
            "request_id was reused for a different immediate request payload"
        );
        let active = server.active.as_ref().expect("active session");
        assert_eq!(
            active
                .session
                .state
                .environment_randomization_v2()
                .expect("v2")
                .pair_environment_seed(),
            99,
            "the active state remains request A"
        );

        assert_eq!(profile.request_lines, 4);
        assert_eq!(profile.response_lines, 4);
        assert_eq!(profile.reset_requests, 4);
        assert_eq!(profile.step_requests, 0);
        assert_eq!(profile.phases.parse.count, 4);
        assert_eq!(profile.phases.decode.count, 4);
        assert_eq!(profile.phases.retry.count, 4);
        assert_eq!(profile.phases.response.count, 4);
        assert_eq!(profile.phases.serialize.count, 4);
        assert_eq!(profile.phases.reset.count, 1);
        assert_eq!(profile.phases.advance.count, 1);
        assert_eq!(profile.phases.observe.count, 1);
        assert_eq!(profile.phases.actions.count, 1);
        assert_eq!(profile.phases.postbind.count, 1);
        assert_eq!(profile.phases.step_validation.count, 0);
        assert_eq!(profile.phases.step_integrity.count, 0);
        assert_eq!(profile.phases.step_selection.count, 0);
        assert_eq!(profile.phases.step_apply.count, 0);

        let mut unprofiled = KernelRlJsonlServerV1::new();
        assert_eq!(
            unprofiled.handle_line(&request_a),
            response1,
            "profiling never changes response bytes"
        );
    }

    #[test]
    fn jsonl_v6_wire_version_in_retry_identity() {
        let mut server = KernelRlJsonlServerV1::new();
        let reset_response = parse_line(&server.handle_line(&v6_reset_line("w0", 99, 8)));
        let (step, action_id) = first_action_of(&reset_response);
        let v6_step_line = step_line(6, "X", step, &action_id);
        let v6_step_response = server.handle_line(&v6_step_line);
        assert_eq!(parse_line(&v6_step_response)["response_type"], "decision");
        let fingerprint = active_fingerprint(&server);

        // The otherwise identical Step resent as schema 5 under the same ID.
        let v5_step_line = step_line(5, "X", step, &action_id);
        let mismatch = parse_line(&server.handle_line(&v5_step_line));
        assert_eq!(
            mismatch["schema_version"], 5,
            "the reuse-mismatch envelope follows the incoming wire version"
        );
        assert_eq!(mismatch["error"]["code"], "request_id_reuse_mismatch");
        assert_eq!(
            mismatch["error"]["message"],
            "request_id was reused for a different immediate request payload"
        );
        assert_eq!(active_fingerprint(&server), fingerprint, "no state change");
        assert_eq!(
            server.handle_line(&v6_step_line),
            v6_step_response,
            "the original V6 request still returns exact cached bytes"
        );
        let (next_step, next_action) = first_action_of(&parse_line(&v6_step_response));
        let next_response =
            parse_line(&server.handle_line(&step_line(6, "X2", next_step, &next_action)));
        assert_eq!(next_response["response_type"], "decision");
        assert_eq!(next_response["schema_version"], 6);
    }

    #[test]
    fn jsonl_v6_cross_version_step_prevalidation_and_atomicity() {
        // Scenario A: active V5 session, poisoned V6 Step.
        let mut server = KernelRlJsonlServerV1::new();
        let v5_reset_response = parse_line(&server.handle_line(&v5_reset_line("c1", 99, 8)));
        let (v5_step, v5_action) = first_action_of(&v5_reset_response);
        let fingerprint = active_fingerprint(&server);
        let poisoned_v6 = "{\"request_type\":\"step\",\"schema_version\":6,\"request_id\":\"c2\",\"episode_id\":7,\"expected_step\":42,\"selected_index\":999,\"selected_action_id\":\"nope\"}";
        let mut poison_profile = RlPhaseProfileV1::default();
        let mismatch = parse_line(&server.handle_line_profiled(poisoned_v6, &mut poison_profile));
        assert_eq!(mismatch["schema_version"], 6, "incoming response version");
        assert_eq!(mismatch["error"]["code"], "schema_version_mismatch");
        assert_eq!(
            mismatch["error"]["message"],
            "step request schema_version does not match the active session schema_version"
        );
        assert_eq!(active_fingerprint(&server), fingerprint);
        assert_eq!(poison_profile.phases.step_validation.count, 0);
        assert_eq!(poison_profile.phases.step_integrity.count, 0);
        assert_eq!(poison_profile.phases.step_selection.count, 0);
        assert_eq!(poison_profile.phases.step_apply.count, 0);
        assert_eq!(poison_profile.phases.advance.count, 0);
        assert_eq!(poison_profile.phases.observe.count, 0);
        assert_eq!(poison_profile.phases.actions.count, 0);
        assert_eq!(poison_profile.phases.postbind.count, 0);
        let stepped = parse_line(&server.handle_line(&step_line(5, "c3", v5_step, &v5_action)));
        assert_eq!(stepped["response_type"], "decision");
        assert_eq!(stepped["schema_version"], 5);

        // Scenario B: active V6 session, poisoned V5 Step.
        let mut server = KernelRlJsonlServerV1::new();
        let v6_reset_response = parse_line(&server.handle_line(&v6_reset_line("d1", 99, 8)));
        let (v6_step, v6_action) = first_action_of(&v6_reset_response);
        let fingerprint = active_fingerprint(&server);
        let poisoned_v5 = "{\"request_type\":\"step\",\"schema_version\":5,\"request_id\":\"d2\",\"episode_id\":7,\"expected_step\":42,\"selected_index\":999,\"selected_action_id\":\"nope\"}";
        let mut poison_profile = RlPhaseProfileV1::default();
        let mismatch = parse_line(&server.handle_line_profiled(poisoned_v5, &mut poison_profile));
        assert_eq!(mismatch["schema_version"], 5, "incoming response version");
        assert_eq!(mismatch["error"]["code"], "schema_version_mismatch");
        assert_eq!(
            mismatch["error"]["message"],
            "step request schema_version does not match the active session schema_version"
        );
        assert_eq!(active_fingerprint(&server), fingerprint);
        assert_eq!(poison_profile.phases.step_validation.count, 0);
        assert_eq!(poison_profile.phases.step_integrity.count, 0);
        assert_eq!(poison_profile.phases.step_selection.count, 0);
        assert_eq!(poison_profile.phases.step_apply.count, 0);
        assert_eq!(poison_profile.phases.advance.count, 0);
        assert_eq!(poison_profile.phases.observe.count, 0);
        assert_eq!(poison_profile.phases.actions.count, 0);
        assert_eq!(poison_profile.phases.postbind.count, 0);
        let stepped = parse_line(&server.handle_line(&step_line(6, "d3", v6_step, &v6_action)));
        assert_eq!(stepped["response_type"], "decision");
        assert_eq!(stepped["schema_version"], 6);
    }

    #[test]
    fn jsonl_v6_failed_reset_preserves_state_and_version() {
        const SEAT_0_DECK_MESSAGE: &str =
            "unsupported deck_id for seat 0; supported exact canonical ids are \"Wildfire\", \"Rally\", \"Affinity\", \"Elves\", \"Spy\", \"Burn\", \"Terror\", \"CawGates\", \"Faeries\"";
        let failing_v6 = "{\"request_type\":\"reset\",\"schema_version\":6,\"request_id\":\"f1\",\"deck_ids\":[\"NotADeck\",\"Burn\"],\"episode_id\":1,\"pair_environment_seed\":99,\"max_physical_decisions\":8,\"max_policy_steps\":1024}";
        let failing_v5 = "{\"request_type\":\"reset\",\"schema_version\":5,\"request_id\":\"f2\",\"deck_ids\":[\"NotADeck\",\"Burn\"],\"episode_id\":1,\"env_seed\":99,\"max_physical_decisions\":8,\"max_policy_steps\":1024}";

        // Active V5, failing V6 Reset.
        let mut server = KernelRlJsonlServerV1::new();
        let reset_response = parse_line(&server.handle_line(&v5_reset_line("e1", 99, 8)));
        let (step, action) = first_action_of(&reset_response);
        let fingerprint = active_fingerprint(&server);
        let old_exchange = server
            .last_exchange
            .clone()
            .expect("the successful reset is cached");
        let failure_line = server.handle_line(failing_v6);
        let failure = parse_line(&failure_line);
        assert_eq!(failure["schema_version"], 6);
        assert_eq!(failure["error"]["code"], "unsupported_deck");
        assert_eq!(failure["error"]["message"], SEAT_0_DECK_MESSAGE);
        assert_eq!(active_fingerprint(&server), fingerprint);
        // Direct cache-replacement proof: the new cached exchange differs
        // from the anchor, holds the failing supported V6 request and its
        // exact error response, and is value-identical across the retry.
        let failed_exchange = server
            .last_exchange
            .clone()
            .expect("the failed supported Reset is cached");
        assert_ne!(failed_exchange, old_exchange);
        assert_eq!(failed_exchange.request_id, "f1");
        assert!(matches!(
            &failed_exchange.request,
            VersionedKernelRlRequestV1::V6(KernelRlRequestV6::Reset { deck_ids, .. })
                if deck_ids[0] == "NotADeck"
        ));
        assert_eq!(failed_exchange.response_line, failure_line);
        assert_eq!(
            server.handle_line(failing_v6),
            failure_line,
            "a failed supported Reset replaces the retry cache with its error"
        );
        assert_eq!(
            server.last_exchange.as_ref(),
            Some(&failed_exchange),
            "the cached failure is value-identical across the immediate retry"
        );
        let stepped = parse_line(&server.handle_line(&step_line(5, "e2", step, &action)));
        assert_eq!(stepped["response_type"], "decision");
        assert_eq!(stepped["schema_version"], 5);

        // Active V6, failing V5 Reset.
        let mut server = KernelRlJsonlServerV1::new();
        let reset_response = parse_line(&server.handle_line(&v6_reset_line("g1", 99, 8)));
        let (step, action) = first_action_of(&reset_response);
        let fingerprint = active_fingerprint(&server);
        let failure = parse_line(&server.handle_line(failing_v5));
        assert_eq!(failure["schema_version"], 5);
        assert_eq!(failure["error"]["code"], "unsupported_deck");
        assert_eq!(failure["error"]["message"], SEAT_0_DECK_MESSAGE);
        assert_eq!(active_fingerprint(&server), fingerprint);
        let stepped = parse_line(&server.handle_line(&step_line(6, "g2", step, &action)));
        assert_eq!(stepped["response_type"], "decision");
        assert_eq!(stepped["schema_version"], 6);

        // Active V6, failing V6 Reset.
        let mut server = KernelRlJsonlServerV1::new();
        let reset_response = parse_line(&server.handle_line(&v6_reset_line("h1", 99, 8)));
        let (step, action) = first_action_of(&reset_response);
        let fingerprint = active_fingerprint(&server);
        let failure = parse_line(&server.handle_line(failing_v6));
        assert_eq!(failure["schema_version"], 6);
        assert_eq!(failure["error"]["code"], "unsupported_deck");
        assert_eq!(failure["error"]["message"], SEAT_0_DECK_MESSAGE);
        assert_eq!(active_fingerprint(&server), fingerprint);
        let stepped = parse_line(&server.handle_line(&step_line(6, "h2", step, &action)));
        assert_eq!(stepped["response_type"], "decision");
        assert_eq!(stepped["schema_version"], 6);

        // Profiled failing V6 Reset plus its retry: Reset measured exactly
        // once overall, so the retried failure is a genuine cache hit and
        // not a second deterministic execution; no advance work either way.
        let mut server = KernelRlJsonlServerV1::new();
        let mut profile = RlPhaseProfileV1::default();
        let first_failure_line = server.handle_line_profiled(failing_v6, &mut profile);
        let failure = parse_line(&first_failure_line);
        assert_eq!(failure["error"]["code"], "unsupported_deck");
        let cached_failure = server
            .last_exchange
            .clone()
            .expect("the failed supported Reset is cached");
        let retried_failure_line = server.handle_line_profiled(failing_v6, &mut profile);
        assert_eq!(retried_failure_line, first_failure_line);
        assert_eq!(
            server.last_exchange.as_ref(),
            Some(&cached_failure),
            "the retry leaves the cached failure value-identical"
        );
        assert_eq!(
            profile.phases.reset.count, 1,
            "the retried failure never re-executes Reset"
        );
        assert_eq!(profile.phases.retry.count, 2);
        assert_eq!(profile.phases.advance.count, 0);
        assert_eq!(profile.phases.observe.count, 0);
        assert_eq!(profile.phases.actions.count, 0);
        assert_eq!(profile.phases.postbind.count, 0);
    }

    /// Regression: a census determinization of a pending library search
    /// resampled the searcher's library identities. The engine revalidates
    /// the stored candidate set against those identities, so every cached
    /// candidate (the Forest and the zero-card finish) failed in place with
    /// "prevalidated fast actor action failed internally".
    #[test]
    fn census_redeterminized_library_search_keeps_every_candidate_steppable() {
        use crate::engine::{Action, Decision};
        use crate::policy_observation_v6::tests::{put, ready_state};

        let actor = PlayerId::P0;
        let mut state = ready_state();
        let ent = put(&mut state, actor, "Generous Ent", Zone::Hand);
        let mut library = Vec::new();
        for name in [
            "Lightning Bolt",
            "Island",
            "Forest",
            "Counterspell",
            "Swamp",
            "Mountain",
            "Island",
            "Brainstorm",
        ] {
            library.push(put(&mut state, actor, name, Zone::Library));
        }
        let forest = library[2];
        for name in ["Forest", "Island", "Lightning Bolt"] {
            put(&mut state, actor.opponent(), name, Zone::Library);
        }
        state.players[actor.index()].mana_pool[crate::mana::ManaColor::G.pool_index()] = 1;
        // Forestcycling: search for a Forest card.
        crate::engine::step(&mut state, Action::ActivateAbility(ent, 0)).unwrap();
        loop {
            match crate::engine::advance_until_decision(&mut state) {
                Decision::CastSpellOrPass { .. } => {
                    crate::engine::step(&mut state, Action::Pass).unwrap();
                }
                Decision::ChooseEffectTargets { .. } => break,
                other => panic!("unexpected decision {other:?}"),
            }
        }
        let session = FastActorSessionV1::from_v3_fixture_state(state);
        let FastActorResponseV1::Decision(d) = session.current_response() else {
            panic!("missing library-search decision");
        };
        assert_eq!(d.legal_action_count, 2, "one findable Forest plus finish");
        let card = |s: &FastActorSessionV1, id: ObjectId| s.state.objects.get(id).card_def;
        let regenerate = |s: &FastActorSessionV1| {
            let current = s.current.as_ref().unwrap();
            core_policy_action_candidates_v5(&current.origin_decision, &s.state)
                .unwrap()
                .into_iter()
                .map(|candidate| candidate.semantic)
                .collect::<Vec<_>>()
        };
        let root_semantics = regenerate(&session);

        let mut resampled = false;
        for det in 0..32u64 {
            let sampled = session.census_redeterminized_clone_v1(det).unwrap();
            for index in 0..d.legal_action_count {
                let mut stepped = sampled.clone();
                stepped
                    .step(d.episode_id, d.step, index)
                    .unwrap_or_else(|error| panic!("det {det} candidate {index}: {error:?}"));
                assert!(stepped.state.engine.halted.is_none());
            }
            // The determinization stays consistent with what the searcher
            // sees: the Forest keeps its identity and the sampled state
            // regenerates the root's candidates.
            assert_eq!(card(&sampled, forest), card(&session, forest));
            assert_eq!(regenerate(&sampled), root_semantics);
            resampled |= library
                .iter()
                .any(|&id| card(&sampled, id) != card(&session, id));
        }
        assert!(resampled, "the rest of the library is still resampled");
    }

    #[test]
    fn fast_actor_session_refuses_text_color_changes_state() {
        let mut session = FastActorSessionV1::reset_with_limits(46_001, 46_001, 128, 16_384);
        let FastActorResponseV1::Decision(decision) = session.current_response() else {
            panic!("expected initial decision");
        };
        let island_def = crate::card_def::card_id_by_name("Island").unwrap();
        let perm = session.state.objects.push(crate::state::GameObject {
            card_def: island_def,
            name: crate::card_def::CARD_DEFS[island_def as usize]
                .object_name
                .into(),
            owner: PlayerId::P0,
            controller: PlayerId::P0,
            zone: crate::state::Zone::Battlefield,
            tapped: false,
            summoning_sick: false,
            damage: 0,
            counters: Default::default(),
            attachments: Vec::new(),
            v4: crate::state::ObjectStateV4::from_card_def(island_def),
            spell_copy_origin: None,
            plotted_turn: None,
            zone_change_count: 0,
        });
        session.state.players[0].battlefield.push(perm);
        assert!(crate::text_color_change_v1::apply_change(
            &mut session.state,
            perm,
            perm,
            crate::mana::ManaColor::U,
            crate::mana::ManaColor::G,
        ));
        assert_eq!(
            session.flat_policy_observation_v1(decision),
            Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic)
        );
        assert_eq!(
            session.flat_policy_observation_v2(decision),
            Err(FlatActionDecisionSliceErrorV1::UnsupportedActionSemantic)
        );
        assert!(session
            .kernel_search_redeterminized_clone_v4(46_002)
            .is_err());
        session.current = None;
        session.terminal = None;
        session.advance_to_decision_or_terminal();
        match session.current_response() {
            FastActorResponseV1::Terminal(terminal) => {
                assert_eq!(
                    terminal.terminal_reason,
                    "fail_closed:text_color_change_successor_required"
                );
            }
            other => panic!("expected fail-closed terminal, got {other:?}"),
        }
    }
}

pub(crate) mod genesis_wave_v69;
pub use genesis_wave_v69::{GenesisWaveDecisionV69, GenesisWaveSessionV69, GenesisWaveSnapshotV69};

pub(crate) mod vivien_v70;
pub use vivien_v70::{VivienDecisionV70, VivienSessionV70, VivienSnapshotV70};

pub(crate) mod muldrotha_v71;
pub use muldrotha_v71::{MuldrothaDecisionV71, MuldrothaSessionV71, MuldrothaSnapshotV71};
pub(crate) mod tinybones_v72;
pub use tinybones_v72::{TinybonesDecisionV72, TinybonesSessionV72, TinybonesSnapshotV72};

pub(crate) mod liliana_v73;
pub use liliana_v73::{LilianaDecisionV73, LilianaSessionV73, LilianaSnapshotV73};

pub(crate) mod chandra_v74;
pub use chandra_v74::{ChandraDecisionV74, ChandraSessionV74, ChandraSnapshotV74};

mod eternal_actor_v1;
pub(crate) mod kaito_v75;
mod limited_return_v1;
// Birchlore Rangers is in the eternal catalog only.
#[cfg(all(test, feature = "eternal-fixtures"))]
mod priority_windows_two_object_tests;
pub use eternal_actor_v1::{EternalActorDecisionV1, EternalActorSessionV1, EternalActorSnapshotV1};
#[cfg(feature = "limited-fdn-fixtures")]
mod rules_only_v1;
pub use kaito_v75::{KaitoDecisionV75, KaitoSessionV75, KaitoSnapshotV75};
