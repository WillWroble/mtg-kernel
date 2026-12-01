#![cfg_attr(test, recursion_limit = "512")]

//! Experimental, deterministic, resumable game core for registered card pools.
//!
//! Scope: the pinned nine-deck Pauper pool (150 unique roster names,
//! all fully supported, plus 12 required token definitions), and the opt-in
//! FDN fixture definitions. The full FDN pool remains incomplete. The
//! Java XMage engine remains the reference implementation and claim surface.
//! This kernel is intended to reduce rules-engine cost in training and search
//! workloads; an end-to-end training speedup over XMage has not yet been
//! established. Behavior is validated by golden-trace replay equivalence and
//! branch differential testing against the reference. Unsupported mechanics
//! FAIL CLOSED (a deck that needs them cannot be simulated here and must run on
//! the reference engine).
//!
//! Architectural invariants (Sol #84):
//! - Deterministic transitions; no unordered-map iteration anywhere.
//! - Stable arena ids for all game objects; canonical identity across snapshots.
//! - Versioned snapshot/restore boundary; v1 snapshots are full-state clones,
//!   not O(1).
//! - Strict single-session JSONL reset/step boundary; parallelism and batching
//!   are orchestrated outside the Rust process.

/// The global allocator binaries in this crate install with
/// [`fast_global_allocator!`]. It changes cost, not results: no result depends
/// on where an allocation lands. Work bounded by time rather than by a fixed
/// amount of work (a CPU-second search budget, as in the allocation
/// experiment) is timing-dependent, as it is under host load, so a faster
/// allocator can fit more into it. Provenance hashes over source files change
/// with this commit as with any other.
pub use mimalloc::MiMalloc as FastAllocatorV1;

/// Installs [`FastAllocatorV1`] as the binary's global allocator. Call it
/// once at the top level of each binary's main file. Not installed in: the
/// limited env servers v3, v4 and v5, whose own source is part of the
/// `producer_sha256` they report; `viewer_capture_v1`, whose output depends on
/// how much fits in a wall-clock limit; and examples and tests that count
/// allocations with their own allocator.
#[macro_export]
macro_rules! fast_global_allocator {
    () => {
        #[global_allocator]
        static GLOBAL_ALLOCATOR: $crate::FastAllocatorV1 = $crate::FastAllocatorV1;
    };
}

/// mimalloc's `mi_option_purge_delay` in the vendored v3 `mimalloc.h`
/// (libmimalloc-sys 0.1.49, mimalloc 3.3.2), which the bindings do not name.
const MI_OPTION_PURGE_DELAY_V1: std::ffi::c_int = 15;

unsafe extern "C" {
    fn mi_option_get(option: std::ffi::c_int) -> std::ffi::c_long;
    fn mi_option_set(option: std::ffi::c_int, value: std::ffi::c_long);
}

/// Makes [`FastAllocatorV1`] keep freed memory for reuse instead of returning
/// it to the system (purge delay -1), unless the environment names a purge
/// delay (`MIMALLOC_PURGE_DELAY` or its legacy alias `MIMALLOC_RESET_DELAY`,
/// in any letter case, as mimalloc reads them), in which case mimalloc's own
/// reading stands. Like the allocator itself it changes cost, not results. A
/// training process otherwise faults its large per-update buffers back in
/// from zeroed pages on every reuse; it holds its peak memory instead (about
/// 140 MB more per process measured for an 18-update ordinary segment; there
/// is no byte cap).
///
/// # Safety
///
/// mimalloc's option fields are plain, unsynchronized memory that every
/// allocating thread reads. Call this first in `main`, before the process
/// starts any other thread, and never again.
pub unsafe fn retain_freed_memory_v1() {
    let named = std::env::vars_os().any(|(name, _)| {
        name.to_str().is_some_and(|name| {
            name.eq_ignore_ascii_case("MIMALLOC_PURGE_DELAY")
                || name.eq_ignore_ascii_case("MIMALLOC_RESET_DELAY")
        })
    });
    if !named {
        // SAFETY: the caller guarantees no other thread exists yet.
        unsafe { mi_option_set(MI_OPTION_PURGE_DELAY_V1, -1) };
    }
}

/// mimalloc's current purge delay in milliseconds (-1: never purge).
pub fn purge_delay_ms_v1() -> std::ffi::c_long {
    // SAFETY: a read of the option; the only writer in this crate,
    // `retain_freed_memory_v1`, runs before any other thread exists.
    unsafe { mi_option_get(MI_OPTION_PURGE_DELAY_V1) }
}

/// Opts this process out of Windows power throttling (EcoQoS): execution
/// speed controlled and off, so the scheduler may run its threads on any core
/// its affinity allows. Started through a host reservation, compute processes
/// are otherwise throttled at normal priority too, and on a hybrid CPU Windows
/// keeps them on the efficiency cores (measured 2026-10-25 on an i7-13700K:
/// panel requests 2.4x and 8 training runs 1.6x faster opted out, with every
/// match hash and per-update state hash identical). A scheduling hint: it
/// changes no priority or affinity, and a run that does a fixed amount of work
/// gives the same results. Work bounded by time instead (the census's
/// CPU-second search profile, the searched-target packet timeout) is
/// timing-dependent, as it is under host load, so faster cores can fit more
/// into it; timing fields in receipts differ as they always do. The setting is
/// not inherited by child processes. Returns whether the system accepted it;
/// elsewhere than Windows it does nothing.
pub fn opt_out_of_power_throttling_v1() -> bool {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessPowerThrottlingStateV1 {
            version: u32,
            control_mask: u32,
            state_mask: u32,
        }
        const PROCESS_POWER_THROTTLING_INFORMATION_CLASS_V1: i32 = 4;
        const PROCESS_POWER_THROTTLING_CURRENT_VERSION_V1: u32 = 1;
        const PROCESS_POWER_THROTTLING_EXECUTION_SPEED_V1: u32 = 0x1;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn SetProcessInformation(
                process: *mut std::ffi::c_void,
                class: i32,
                information: *const std::ffi::c_void,
                size: u32,
            ) -> i32;
        }
        let state = ProcessPowerThrottlingStateV1 {
            version: PROCESS_POWER_THROTTLING_CURRENT_VERSION_V1,
            control_mask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED_V1,
            state_mask: 0,
        };
        // SAFETY: the pseudo handle of this process and a correctly sized,
        // live `PROCESS_POWER_THROTTLING_STATE`; the call keeps no pointer.
        unsafe {
            SetProcessInformation(
                GetCurrentProcess(),
                PROCESS_POWER_THROTTLING_INFORMATION_CLASS_V1,
                (&raw const state).cast(),
                std::mem::size_of::<ProcessPowerThrottlingStateV1>() as u32,
            ) != 0
        }
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Settles the platform vector `tanh8` proof once for this process, reading or
/// writing the proof witness under `MTG_KERNEL_VECTOR_TANH_DIR` / cache home.
/// Computed float bits are identical with or without calling this upfront.
pub fn settle_vector_tanh_v1() {
    vector_tanh_v1::prepare_v1();
}

/// Sets the process-default per-thread tensorizer digest memo budget in MiB
/// when `MTG_KERNEL_TENSORIZE_DIGEST_MEMO_MIB` is unset. Must be called before
/// the first tensorizer fill. Computed tensor bits are identical on or off.
pub fn set_default_digest_memo_mib_v1(mib: usize) {
    native_flat_tensorizer_v2::set_default_digest_memo_mib_v1(mib);
}

#[cfg(all(
    feature = "native-training-store-v2-production",
    target_os = "windows",
    not(all(
        target_env = "msvc",
        any(target_arch = "x86_64", target_arch = "aarch64"),
        not(debug_assertions)
    ))
))]
compile_error!(
    "native-training-store-v2-production requires Windows MSVC x86_64/aarch64 release without debug assertions"
);

pub mod eaten_observation_v46;
pub mod eaten_public_v46;

// Spellbench `spellbench/v1` environment-role bridge (spec authority:
// SPELLBENCH_PROTOCOL_V1.md; adapter contract: docs/contracts/AGENT_BRIDGE_V1.md).
// In-process server over RlEpisodeSessionV1 plus the strict NDJSON stdio
// framing used by src/bin/agent_bridge_v1.rs. Purely additive surface; no
// kernel_rl_jsonl v5/v6 behavior changes.
pub(crate) mod agent_bridge_flat_v4;
pub(crate) mod agent_bridge_infoset_v1;
pub mod agent_bridge_v1;
pub mod async_flat_scored_rollout_v1;
pub mod async_flat_scored_rollout_v2;
pub mod async_rollout;
pub mod async_rollout_v2;
pub mod attack_target_v1;
pub mod banishing_light_v1;
pub mod banner_observation_v1;
pub mod banner_of_kinship_v1;
pub mod bloodthirsty_conqueror_v49;
pub mod bo3_match;
pub mod bo3_session;
pub(crate) mod borrow_memo_v1;
pub mod bounded_staleness_async_harness_v1;
pub mod bounded_staleness_async_production_v1;
pub mod bounded_staleness_async_v1;
pub mod card_def;
pub mod combat_damage_v1;
pub(crate) mod continuous_characteristics_v1;
pub(crate) mod continuous_source_frame_v1;
mod creature_death_capture_v1;
mod creature_stats_lki_v1;
pub mod creature_types_v60;
#[cfg(feature = "eternal-fixtures")]
pub mod cube_b_census_v1;
#[cfg(feature = "eternal-fixtures")]
pub mod cube_deck_signal_v1;
#[cfg(feature = "eternal-fixtures")]
pub mod cube_draft_build_v1;
#[cfg(feature = "eternal-fixtures")]
pub mod cube_draft_v1;
#[cfg(feature = "eternal-fixtures")]
pub mod cube_learned_seat_v1;
#[cfg(feature = "eternal-fixtures")]
pub mod cube_owner_view_v1;
#[cfg(feature = "eternal-fixtures")]
pub mod cube_pod_runner_v1;
#[cfg(feature = "eternal-fixtures")]
pub mod cube_read_plan_v1;
#[cfg(feature = "eternal-fixtures")]
pub mod cube_seat_v1;
#[cfg(feature = "eternal-fixtures")]
pub mod cube_training_driver_v1;
#[cfg(feature = "eternal-fixtures")]
pub mod cube_worker_liveness_v1;
pub mod elenda_observation_v52;
pub mod elenda_public_v52;
pub mod embercleave_consumer_v1;
pub mod embercleave_public_v65;
pub mod fake_your_own_death_v50;
pub mod fiendish_panda_v1;
pub mod game_outcome_observation_v41;
pub mod game_outcome_protection_public_v1;
pub mod game_outcome_protection_v1;
pub mod heraldic_banner_v1;
pub mod inspiration_observation_v1;
pub(crate) mod krenko_v1;
pub mod legend_rule_v1;
mod librarian_activation_v1;
pub mod librarian_public_v1;
pub mod linked_aura_operation_v1;
pub mod linked_aura_return_v1;
mod linked_exile_v4;
pub mod mild_mannered_librarian_v1;
pub mod native_search_collection_v3;
pub mod native_search_trajectory_v3;
pub mod niv_mizzet_public_v63;
#[cfg(all(
    test,
    feature = "limited-fdn-fixtures",
    not(feature = "standard-magezero-fixtures")
))]
mod niv_mizzet_visionary_v1;
pub mod panda_observation_v47;
pub mod panda_public_v47;
pub mod phoenix_public_v56;
pub mod planeswalker_v1;
pub(crate) mod progenitus_v1;
pub(crate) mod retained_world_parse_v1;
pub mod reveal_meaning_v3;
pub mod rules_meaning_elenda_v52;
pub mod rules_meaning_embercleave_v65;
pub mod rules_meaning_fake_your_own_death_v50;
pub mod rules_meaning_fiendish_panda_v1;
pub mod rules_meaning_game_outcome_protection_v1;
pub mod rules_meaning_heraldic_banner_v1;
pub mod rules_meaning_librarian_v1;
pub mod rules_meaning_niv_mizzet_v63;
pub mod rules_meaning_phoenix_v56;
mod soul_shackled_zombie_v1;
pub mod source_type_hexproof_v1;
pub mod spinner_of_souls_v1;
pub mod standard_cards_v1;
pub mod standard_creature_choices_v1;
pub mod standard_creatures_v1;
#[cfg(feature = "standard-magezero-fixtures")]
pub mod standard_keywords_v1;
#[cfg(feature = "standard-magezero-fixtures")]
pub(crate) mod standard_statics_v1;
pub mod starting_life_statics_v1;
// Fail-closed canonical JSON codec shared by the native training store's
// records. Schema validation remains a separate layer.
pub mod canonical_json_v1;
// Schema-neutral, no-overwrite filesystem publication building blocks for the
// future native trainer store. This module does not define record identities,
// CLI behavior, or latest-pointer semantics.
pub mod durable_publication_v1;
pub mod environment_randomization_v2;
// Schema-neutral move-only publication building blocks. Immutable files use a
// no-replace move; replaceable pointer files use a distinct receipt type.
pub mod durable_move_publication_v2;
// Strict Python-authoritative initial-model snapshot loader for matched trials.
mod authority_public_capture_v1;
pub mod authority_public_v1;
#[allow(dead_code)]
pub(crate) mod common_model_snapshot_v1;
mod copy_entry_v1;
pub mod crystal_public_v1;
mod divine_actions_v44;
pub mod divine_observation_v44;
pub mod divine_public_v44;
mod drakuseth_damage_source_v76;
pub mod effect;
pub mod employment_public_v1;
pub mod engine;
pub mod engine_identity_v1;
mod equipment_damage_source_v4;
/// Eternal best-of-three: format-aware 75-card registrations, a
/// companion-aware game builder and a seeded random sideboarding policy.
pub mod eternal_bo3_v1;
/// Pauper, Legacy and Vintage catalog card programs (`eternal-fixtures`).
pub mod eternal_cards_v1;
/// A choice between two additional costs, carried as a spell's two modes
/// (Bone Shards, Demand Answers).
pub mod eternal_cost_choice_v1;
/// Vintage Cube card programs of the eternal catalog (wave C1a).
pub mod eternal_cube_c1a_v1;
/// Vintage Cube card programs of the eternal catalog (wave C1b).
pub mod eternal_cube_c1b_v1;
/// Vintage Cube card programs of the eternal catalog (wave C1c).
pub mod eternal_cube_c1c_v1;
/// Vintage Cube card programs of the eternal catalog (wave C2a).
pub mod eternal_cube_c2a_v1;
/// Vintage Cube card programs of the eternal catalog (wave C2b).
pub mod eternal_cube_c2b_v1;
/// Vintage Cube card programs of the eternal catalog (wave C2c).
pub mod eternal_cube_c2c_v1;
/// Vintage Cube card programs of the eternal catalog (wave C3a).
pub mod eternal_cube_c3a_v1;
/// Vintage Cube card programs of the eternal catalog (wave C3b).
pub mod eternal_cube_c3b_v1;
/// Vintage Cube card programs of the eternal catalog (wave C3c).
pub mod eternal_cube_c3c_v1;
/// Vintage Cube card programs of the eternal catalog (wave C4a).
pub mod eternal_cube_c4a_v1;
/// Vintage Cube card programs of the eternal catalog (wave C4b).
pub mod eternal_cube_c4b_v1;
/// Vintage Cube card programs of the eternal catalog (wave C4c).
pub mod eternal_cube_c4c_v1;
/// Vintage Cube card programs of the eternal catalog (wave C5a).
pub mod eternal_cube_c5a_v1;
/// Vintage Cube card programs of the eternal catalog (wave C5b).
pub mod eternal_cube_c5b_v1;
/// Vintage Cube card programs of the eternal catalog (wave C5c).
pub mod eternal_cube_c5c_v1;
/// Vintage Cube card programs of the eternal catalog (wave C5d).
pub mod eternal_cube_c5d_v1;
/// Vintage Cube card programs of the eternal catalog (wave C6a).
pub mod eternal_cube_c6a_v1;
/// Vintage Cube card programs of the eternal catalog (wave C6b).
pub mod eternal_cube_c6b_v1;
/// Vintage Cube card programs of the eternal catalog (wave C6c).
pub mod eternal_cube_c6c_v1;
/// Vintage Cube card programs of the eternal catalog (wave C7a).
pub mod eternal_cube_c7a_v1;
/// Vintage Cube card programs of the eternal catalog (wave C7b).
pub mod eternal_cube_c7b_v1;
/// Vintage Cube card programs of the eternal catalog (wave C7c).
pub mod eternal_cube_c7c_v1;
/// Vintage Cube card programs of the eternal catalog (wave C8a).
pub mod eternal_cube_c8a_v1;
/// Vintage Cube card programs of the eternal catalog (wave C8b).
pub mod eternal_cube_c8b_v1;
/// Vintage Cube card programs of the eternal catalog (wave C8c).
pub mod eternal_cube_c8c_v1;
/// Vintage Cube card programs of the eternal catalog (wave C9a).
pub mod eternal_cube_c9a_v1;
/// Vintage Cube card programs of the eternal catalog (wave C9b).
pub mod eternal_cube_c9b_v1;
/// Vintage Cube card programs of the eternal catalog (wave C9c).
pub mod eternal_cube_c9c_v1;
/// Wave E5a card programs of the eternal catalog (Vintage Raker Shops, Oath
/// of Druids, Paradoxical Outcome, Blue Tinker and Beseech Storm, Legacy
/// Mystic Forge).
pub mod eternal_e5a_v1;
/// Pauper and Vintage long-tail card programs of the eternal catalog (wave
/// E9b).
pub mod eternal_e9b_v1;
/// Legacy aggro, Eldrazi and control card programs of the eternal catalog
/// (wave E5b).
pub mod eternal_legacy_e5b_v1;
/// Legacy Lands, Reanimator, Storm and artifact card programs of the
/// eternal catalog (wave E7a).
pub mod eternal_legacy_e7a_v1;
/// Legacy Death and Taxes, Hogaak, control and storm card programs of the
/// eternal catalog (wave E8a).
pub mod eternal_legacy_e8a_v1;
/// Legacy long-tail card programs of the eternal catalog (wave E9a).
pub mod eternal_legacy_e9a_v1;
/// Vintage Lurrus card programs and companions of the eternal catalog (wave
/// E4b).
pub mod eternal_lurrus_v1;
pub mod eternal_opening_v1;
/// The eternal catalog's outside-the-game zone: each player's sideboard cards,
/// private to their owner, and the wish and learn effects that read them.
pub mod eternal_outside_game_v1;
/// Pauper Affinity, Tron and Ephemerate card programs of the eternal
/// catalog (wave E6a).
pub mod eternal_pauper_e6a_v1;
/// Pauper Bogles, white aggro, Rakdos Madness and Gates card programs of
/// the eternal catalog (wave E6b).
pub mod eternal_pauper_e6b_v1;
/// Pauper Ruby Storm, Golgari Gardens, Familiars and Jeskai Ephemerate card
/// programs of the eternal catalog (wave E8b).
pub mod eternal_pauper_e8b_v1;
/// Pauper field card programs of the eternal catalog (wave Pf1a).
pub mod eternal_pauper_pf1a_v1;
/// Pauper field card programs of the eternal catalog (wave Pf1b).
pub mod eternal_pauper_pf1b_v1;
/// Pauper field card programs of the eternal catalog (wave Pf1c).
pub mod eternal_pauper_pf1c_v1;
/// Pauper field card programs of the eternal catalog (wave Pf2a).
pub mod eternal_pauper_pf2a_v1;
/// Pauper field card programs of the eternal catalog (wave Pf2b).
pub mod eternal_pauper_pf2b_v1;
/// Pauper field card programs of the eternal catalog (wave Pf2c).
pub mod eternal_pauper_pf2c_v1;
/// Premodern card programs of the eternal catalog (wave P1a).
pub mod eternal_premodern_p1a_v1;
/// Premodern Enchantress, Replenish, Oath, Landstill, Psychatog and Grow
/// card programs of the eternal catalog (wave P1b).
pub mod eternal_premodern_p1b_v1;
/// Premodern The Rock, Mono-Black Control, BW Control, Stasis and Other
/// Control card programs of the eternal catalog (wave P2a).
pub mod eternal_premodern_p2a_v1;
/// Premodern Survival and Madness Threshold card programs of the eternal
/// catalog (wave P2b).
pub mod eternal_premodern_p2b_v1;
/// Premodern Reanimator and Full English Breakfast card programs of the
/// eternal catalog (wave P2c).
pub mod eternal_premodern_p2c_v1;
/// Premodern White Weenie and Mono-Red Control card programs of the eternal
/// catalog (wave P2d).
pub mod eternal_premodern_p2d_v1;
/// Premodern sideboard card programs of the eternal catalog (wave P3a).
pub mod eternal_premodern_p3a_v1;
/// Premodern sideboard card programs of the eternal catalog (wave P3b).
pub mod eternal_premodern_p3b_v1;
/// Premodern sideboard card programs of the eternal catalog (wave P3c).
pub mod eternal_premodern_p3c_v1;
/// Premodern sideboard card programs of the eternal catalog (wave P3d).
pub mod eternal_premodern_p3d_v1;
/// Premodern sideboard card programs of the eternal catalog (wave P3e).
pub mod eternal_premodern_p3e_v1;
/// Premodern sideboard card programs of the eternal catalog (wave P3f).
pub mod eternal_premodern_p3f_v1;
/// Premodern sideboard card programs of the eternal catalog (wave P3g).
pub mod eternal_premodern_p3g_v1;
/// Premodern sideboard card programs of the eternal catalog (wave P3h).
pub mod eternal_premodern_p3h_v1;
/// Premodern sideboard card program of the eternal catalog (wave P3i: Alter
/// Reality).
pub mod eternal_premodern_p3i_v1;
pub(crate) mod eternal_prevention_order_v1;
/// Legacy sideboard card programs of the eternal catalog (wave S1a).
pub mod eternal_sideboard_s1a_v1;
/// Legacy sideboard card programs of the eternal catalog, part 2 (wave S1b).
pub mod eternal_sideboard_s1b_v1;
/// Vintage-only sideboard card programs of the eternal catalog (wave S1c).
pub mod eternal_sideboard_s1c_v1;
/// Pauper sideboard card programs of the eternal catalog (wave S1d).
pub mod eternal_sideboard_s1d_v1;
/// Vintage sideboard card programs of the eternal catalog (wave S1e).
pub mod eternal_sideboard_s1e_v1;
/// Vintage sideboard card programs of the eternal catalog (wave S1f).
pub mod eternal_sideboard_s1f_v1;
/// Legacy sideboard card programs of the eternal catalog, part 3 (wave S1g).
pub mod eternal_sideboard_s1g_v1;
/// Vintage sideboard card hooks of the eternal catalog (wave S1j): Archon
/// of Absolution's cost to attack.
pub mod eternal_sideboard_s1j_v1;
/// Legacy sideboard card programs of the eternal catalog (wave S1l):
/// Triumph of Saint Katherine.
pub mod eternal_sideboard_s1l_v1;
pub mod eternal_sideboard_s1m_v1;
pub mod eternal_sideboard_s1n_v1;
/// Legacy sideboard card programs of the eternal catalog (wave S1o):
/// Stronghold Gambit, Eowyn, Fearless Knight, Unlicensed Hearse and Outland
/// Liberator.
pub mod eternal_sideboard_s1o_v1;
/// Legacy Tron's sideboard card programs of the eternal catalog (wave S1q):
/// Cityscape Leveler, Invasion Submersible, Summon: Bahamut and the Powerstone
/// token.
pub mod eternal_sideboard_s1q_v1;
/// Vintage graveyard and tempo card programs of the eternal catalog (wave
/// E7b).
pub mod eternal_vintage_e7b_v1;
/// Vintage card programs of the eternal catalog (wave E4).
pub mod eternal_vintage_v1;
pub mod event;
pub mod event_history_v1;
pub mod expanded_deck_training_v1;
#[cfg(feature = "experimental-burn-net8-packed-cuda-v1")]
mod experimental_burn_net8_packed_v1;
pub mod extra_turn_v1;
mod fdn_raid_v1;
mod fixed_source_damage_v3;
pub mod frenzied_public_v1;
// Unregistered layer-3 source preparation; no card or schema admission.
pub mod full_text_v1;
pub mod garruk_public_v1;
mod gorehorn_damage_v1;
mod graveyard_order_v1;
/// Public ordered-graveyard and full-text facts for the opt-in Premodern profile.
pub mod premodern_ordered_public_v1;
pub mod rules_meaning_divine_v44;
pub mod rules_meaning_zul_ashur_v1;
mod sampled_history_v1;
/// Layer-3 color-word text replacement for Alter Reality (issue #460).
pub mod text_color_change_v1;
pub mod zul_ashur_observation_v1;
pub mod zul_ashur_public_v1;
mod zul_ashur_v1;

pub mod gourmand_public_v1;

mod fiery_annihilation_v1;
pub mod fiery_public_v1;
pub(crate) mod high_society_hunter_custody_v45;
pub mod high_society_hunter_public_v45;
pub(crate) mod high_society_hunter_v1;
pub mod human_opening_v1;
pub mod hunter_observation_v45;
pub mod native_expanded_training_run_v1;
mod raid_entry_custody_v1;
mod raid_entry_v1;
pub mod rules_meaning_bloodthirsty_conqueror_v49;
pub mod rules_meaning_crystal_ordering_v1;
pub mod rules_meaning_fiery_v1;
pub mod rules_meaning_gourmand_v1;
pub mod rules_meaning_high_society_hunter_v1;
mod source_power_activation_v1;
pub mod sower_of_chaos_v1;
pub mod sower_public_v1;
mod sower_restriction_capture_v1;
pub(crate) mod vampire_gourmand_dispatch_v2;
mod vampire_gourmand_v1;
#[cfg(feature = "viewer-recording-v1")]
pub mod viewer_capture_v1;
pub mod wildwood_public_v1;
#[cfg(feature = "experimental-burn-net8-packed-cuda-v1")]
pub use experimental_burn_net8_packed_v1::run_public_entropy_gradient_probe_v1;
pub(crate) mod agent_bridge_flat_v4_encode;
pub mod fast_sampler;
pub(crate) mod flat_action_contract_v2;
pub mod flat_policy_v1;
pub mod flat_policy_v2;
pub mod flat_policy_v3;
pub mod flat_policy_v4;
pub mod flat_policy_v5;
pub mod heartfire_history_v1;
pub mod heartfire_public_v1;
pub mod ids;
pub mod infoset_v1;
pub mod line_b_teacher_target_v1;
pub mod m4_sampler_v1;
pub mod ooze_public_v1;
pub mod phase1_agent_v1;
pub mod phase1_bo3_collection_v1;
pub mod phase1_bo3_learning_v1;
pub mod phase1_registry_transfer_v1;
pub mod policy_observation_v6;
pub mod policy_observation_v7;
pub mod policy_observation_v8;
pub mod policy_observation_v9;
pub mod policy_observation_variable_cast_v1;
pub mod rl_variable_cast_v1;
pub mod rules_meaning_authority_v1;
pub mod rules_meaning_garruk_v1;
pub mod rules_meaning_heartfire_v1;
pub mod rules_meaning_ooze_v1;
pub mod unclamped_softmax_sampler_v1;
// Calibration-only harness for the kernel-native search opponent: every
// function in this module either is, or exists only to call,
// `run_native_checkpoint_with_search_opponent_eval_v1`
// (`native_checkpoint_runner_v1`), which is itself `#[cfg(test)]`-gated so
// the search authority can never reach a non-test/production build. Gating
// the whole module the same way (rather than sprinkling `#[cfg(test)]`
// through it) keeps that single gate in one place and matches this module
// having no non-test consumer anywhere in the crate.
#[cfg(test)]
// The runner's only consumer is its own Windows-gated --ignored launcher
// module; on non-Windows test builds every item is unreferenced. Dead-code
// lint stays active where the callers exist.
#[cfg_attr(not(windows), allow(dead_code))]
pub mod kernel_native_search_calibration_runner_v1;
pub mod kernel_native_search_opponent_v1;
pub(crate) mod leyline_axe_v1;
#[cfg(feature = "limited-fdn-fixtures")]
pub mod limited_campaign_v1;
pub mod limited_common_session_v1;
pub mod limited_common_session_v2;
pub mod limited_common_session_v3;
pub mod limited_elenda_session_v4;
#[cfg(feature = "limited-fdn-fixtures")]
pub mod limited_match_v1;
pub mod limited_prepared_session_v5;
#[cfg(feature = "limited-fdn-fixtures")]
pub mod limited_rules_only_v1;
pub mod limited_session_v1;
pub mod london_mulligan_v1;
pub mod mana;
// Model-guided searcher authority record SCHEMA ONLY (design item 4,
// `CLAUDE-MODEL-GUIDED-SEARCHER-DESIGN-V1.md` Section 1.4 / 5.3). No
// dispatch, no science-loop or scorer-bridge wiring; that is item 6, its own
// reviewed diff. See the module's own doc comment for the full field-by-
// field mapping against v1's `kernel_native_search_opponent_v1`.
pub mod model_guided_search_authority_v1;
// Model-guided searcher (CLAUDE-MODEL-GUIDED-SEARCHER-DESIGN-V1.md Sections
// 1.2-1.3, implementation item 5): the new algorithm's own search-loop path
// (prior-ordered expansion, value-head leaf dispatch via a MOCK evaluator
// seam). v1's own path (`kernel_native_search_opponent_v1`) is untouched;
// this module's real-forward wiring into any launcher/eval path is item 6,
// out of scope here. See the module's own doc comment for the sharing
// architecture against v1 and the quantization contract modules below.
pub mod model_guided_search_core_v1;
#[cfg(any(
    test,
    feature = "experimental-burn-net8-packed-cuda-v1",
    feature = "viewer-recording-v1"
))]
pub(crate) mod model_guided_search_core_v4;
// Model-guided searcher (CLAUDE-MODEL-GUIDED-SEARCHER-DESIGN-V1.md Section
// 1.2, implementation item 1): pure PUCT prior-quantization contract
// (apportionment, expansion order, selection bonus). Disjoint stage-1 core,
// not wired into any search loop, Store record, or population dispatch.
pub mod model_guided_search_prior_quantization_v1;
// Model-guided searcher (CLAUDE-MODEL-GUIDED-SEARCHER-DESIGN-V1.md Section
// 1.3, implementation item 2): pure value-quantization contract (domain
// canonicalization, perspective flip, scale, round-ties-even, clamp). Same
// disjoint-core discipline as the prior-quantization module above.
pub mod model_guided_search_value_quantization_v1;
// Test-time-search wrapper S0 (LEAD_TEST_TIME_SEARCH_DESIGN_SKETCH_V2.md
// Section 5): content-bound digests for the two quantization contracts and
// for the deterministic-forward build identity, replacing the placeholder
// structural (lower-hex-shaped) checks the authority schema shipped with.
pub mod model_guided_search_contract_digests_v1;
// Test-time-search wrapper S0: outcome schema V4, the per-decision
// diagnostics record set the model-guided scorer selector publishes
// (atomic per-episode JSONL, hash-chained across decisions).
pub mod model_guided_search_outcome_v4;
// Fixed-shape synthetic CPU oracle only; not a production trainer API.
#[allow(dead_code)]
pub(crate) mod native_flat_cpu_reference_v1;
// Kernel-owned, bit-defined deterministic scalar math (tanh, and the MXCSR
// FTZ/DAZ/rounding-mode entry gate) for the model-guided-searcher's
// search-scoped forward variant. No libm calls anywhere in its body; see
// the module doc for the full algorithm and
// `docs/audits/model_guided_forward_determinism_audit_v1.md` for the
// determinism hole it closes.
pub(crate) mod deterministic_math_v1;
// The run-wide choice between the platform libm and portable, bit-defined
// tanh/exp/ln for training (collection forwards, replay checks, learner).
pub(crate) mod training_math_v1;
pub(crate) mod vector_tanh_v1;
// Auditable CPU inference reference for Python kernel-policy-value-net-8;
// deliberately not a production or performance backend.
#[cfg(feature = "gameplay-checkpoint-reconstruction-v1")]
pub mod gameplay_checkpoint_reconstruction_v1;
#[allow(dead_code)]
pub(crate) mod native_policy_value_net_v1;
// Native S, the W5 XS arm's object transformer (forward, backward, Adam,
// checkpoint) and its receipt tools. Opt-in: nothing else calls it yet.
pub mod s_transformer_v1;
pub mod entities_graph_v1;
pub mod entities_net_v1;
#[cfg(unix)]
pub(crate) mod entities_remote_v1;
#[cfg(unix)]
pub(crate) mod net8_remote_v1;
#[cfg(feature = "saved-input-scalar-diagnostic")]
pub mod saved_input_scalar_diagnostic;
// Shared cfg(test) helper: gates tests that read machine-local sealed
// evidence (real, already-published run/store artifacts under absolute
// D:\ / C:\ paths) so they skip cleanly on hosted CI runners instead of
// panicking with NotFound, while staying strict on the science host.
#[cfg(test)]
pub(crate) mod native_test_support_local_evidence_v1;
#[cfg(test)]
pub(crate) mod test_temp_dir_v1;
// Pure in-memory bridge from already-validated Store authorities and exact
// train-state bytes to a private, immutable native inference model.
pub mod native_checkpoint_inference_v1;
// Strict JSONL bridge from one exact checkpoint inference authority to the
// production FastActor/FlatScoredFamilyV2 decision path. Carries a large
// amount of scaffolding (CP7/XMage teacher-outcome record shapes, bounded
// value search, depth8 search) left in place by the fable/shadow-scorer-
// on-main-v1 port for future reactivation rather than deleted; allowed
// at module scope instead of item-by-item.
#[allow(dead_code)]
pub mod native_checkpoint_shadow_stdio_v1;
// Inference-only transport of a Store-validated checkpoint to the frozen
// native-inference-export/v1 bundle read by the sideboard play importer.
pub mod native_checkpoint_export_v1;
// Test-time-search wrapper S1 feasibility preflight
// (LEAD_TEST_TIME_SEARCH_DESIGN_SKETCH_V2.md Section 5, S1), CP7-free. The
// corpus builder plays seeded self-play with both seats on one checkpoint
// and freezes a stratified >= 512-decision corpus; the replay tool reruns
// each corpus decision through the production ModelGuidedSearch selector
// for one tier and publishes the timing verdict. `pub` (not `pub(crate)`)
// because `src/bin/tts_s1_corpus_v1.rs` and `src/bin/tts_s1_replay_v1.rs`
// are separate crates in this package and call them directly; neither
// module's public surface names a crate-private type.
pub mod native_tts_s1_corpus_v1;
pub mod native_tts_s1_replay_v1;
// Trimmed port (fable/shadow-scorer-on-main-v1): only the
// NativeStructuredHistoryEntryV1 record and its supporting constants, which
// native_checkpoint_shadow_stdio_v1's core session logic constructs
// unconditionally. See that file's own module doc for what was omitted.
mod native_structured_policy_residual_v1;
// Trainer-schedule-compatible in-memory checkpoint runner. It derives the
// engine/topology contract from a validated run and publishes no artifacts.
pub mod native_checkpoint_runner_v1;
// Exact, schema-neutral comparison of two same-run checkpoint rollouts against
// the frozen native uniform opponent. It publishes no artifacts or statistics.
pub mod native_checkpoint_evaluator_v1;
pub mod native_cuda_qualification_metrics_v1;
// Exact CPU loss/backward/Adam reference for terminal_reinforce_value/v3;
// deliberately not a scheduler, checkpoint format, or performance backend.
#[cfg(feature = "native-flat-tensorizer-diagnostic")]
pub mod native_flat_tensorizer_diagnostic_v1;
#[allow(dead_code)]
pub(crate) mod native_flat_tensorizer_v2;
pub(crate) mod native_flat_tensorizer_v3;
pub(crate) mod native_flat_tensorizer_v4;
pub mod native_flat_tensorizer_v5;
pub mod native_flat_tensorizer_v6;
pub(crate) mod native_flat_tensorizer_v7;
pub(crate) mod native_flat_tensorizer_v8;
// Multi-buffer SHA-512 for the tensorizer digest tails (byte-identical to sha2).
pub(crate) mod sha512_multi_v1;
// Deterministic-CPU-forward audit probe (model-guided-searcher design v1,
// Section 1.5 / Section 5.3 item 3). Test-only, `#[ignore]`d: requires the
// real de-novo screen checkpoint store on D:, which does not exist in a
// clean checkout or on hosted CI.
#[cfg(test)]
mod native_forward_determinism_probe_v1;
#[allow(dead_code)]
pub(crate) mod native_full_episode_trajectory_v1;
#[allow(dead_code)]
pub(crate) mod native_full_episode_trajectory_v2;
#[allow(dead_code)]
pub mod native_opponent_sampler_v1;
// Ladder-opponent identities layered on the frozen uniform sampler above
// (Self-Play Ladder Design Contract S2, Section 2). The V1 identities stay
// frozen forever; this module owns only the new ladder identity strings.
#[allow(dead_code)]
pub mod native_opponent_policy_v2;
#[allow(dead_code)]
pub(crate) mod native_policy_anchor_v1;
// Cell-centered advantage-baseline state for terminal_reinforce_value/v4:
// strict-lag EMA, canonical hashing, and the checkpoint wire form.
#[allow(dead_code)]
pub(crate) mod native_policy_baseline_state_v4;
#[allow(dead_code)]
pub(crate) mod native_policy_train_step_v1;
// Headerless, deterministic full model/Adam state payload codec. Store and CLI
// publication remain separate, later layers.
#[allow(dead_code)]
pub(crate) mod native_train_state_payload_v1;
#[allow(dead_code)]
pub(crate) mod native_trainer_schedule_v1;
// Ladder opponent seed schedule additions layered on the V1 schedule above
// (Self-Play Ladder Design Contract S2, Section 2): two new namespaces only.
#[allow(dead_code)]
pub(crate) mod native_trainer_schedule_v2;
// Ladder opponent engine: runtime bridge from a validated ladder pool
// contract plus three loaded frozen-checkpoint inference handles to
// per-decision opponent action selection (Self-Play Ladder Design Contract
// S2, Sections 2, 3, 5). Layers on native_opponent_policy_v2,
// native_trainer_schedule_v2, native_opponent_sampler_v1, and
// native_checkpoint_inference_v1.
#[allow(dead_code)]
pub(crate) mod native_ladder_opponent_v1;
// Eight-slot population-opponent runtime primitive.
#[allow(dead_code)]
pub(crate) mod native_population_opponent_v1;
// Cycle-4 successor refresh authority: content-resolving panel binding,
// placeholder-hash rejection, and the ratified cycle-4 roster.
#[allow(dead_code)]
pub(crate) mod native_population_refresh_manifest_cycle4_v1;
// Thin, pure builder wrapping the cycle-4 refresh manifest authority for the
// one-shot `cycle4_refresh_build_v1` bin: panel-document and slot-identities
// parsing, the MW update over the previous manifest's weights, and manifest
// assembly. `pub` (not `pub(crate)`) because the bin, a separate crate in
// this package, calls it directly; its own public surface never names the
// manifest module's `pub(crate)` types.
#[allow(dead_code)]
pub mod native_population_refresh_builder_cycle4_v1;
// Canonical hash-linked authority for each eight-slot population refresh.
#[allow(dead_code)]
pub(crate) mod native_population_refresh_manifest_v1;
// Store-backed resolution of one validated population refresh into eight
// immutable checkpoint-inference handles.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod native_population_runtime_resolution_v1;
// Pool resolution loader: an OpponentLadderPoolContractV1's checkpoint refs
// plus a base directory per ref -> validated NativeCheckpointInferenceV1
// handles ready for LadderOpponentEngineV1::new_v1 (Self-Play Ladder Design
// Contract S2, Section 3). Fail-closed digest gate on the three pinned
// artifacts before any parsing.
#[allow(dead_code)]
pub(crate) mod native_ladder_pool_resolution_v1;
// Pure promotion-gate arithmetic (Self-Play Ladder Design Contract S2,
// Section 4): the strictly-greater-than-55-percent-of-1,024-pairs win-rate
// test and the 2-sigma panel-regression check. No I/O, no run-record schema.
#[allow(dead_code)]
pub(crate) mod native_ladder_promotion_v1;
// Opt-in in-memory wall-clock diagnostics. These types are intentionally not a
// Store, benchmark, checkpoint, or evidence schema and implement no codec.
pub mod native_training_phase_diagnostic_v1;
// In-memory native rollout -> tensor -> inference -> grouped Adam integration.
// Persistence and the external trainer/runner record boundary remain separate.
#[allow(dead_code)]
pub(crate) mod native_trainer_v1;
// Public in-process execution facade for the native trainer. This deliberately
// owns no CLI grammar, serialized record, or filesystem publication contract.
pub mod native_training_executor_v1;
// Non-persisting provenance guard for the exact admitted production build.
// The non-Windows required-feature binary contains only its parser/refusal stub
// and therefore never compiles this module or its generated constants.
#[cfg(all(
    feature = "native-training-store-v2-production",
    target_os = "windows",
    target_env = "msvc",
    any(target_arch = "x86_64", target_arch = "aarch64"),
    not(debug_assertions)
))]
pub mod native_store_production_capture_v2;
// Pure genesis and trained parent-bound sidecar/head authority.
pub mod native_training_store_boundary_v2;
// Pure checkpoint-v3 authority for genesis and evidence-bound trained state.
pub mod native_training_store_checkpoint_v3;
// Checkpoint-manifest v4 sibling schema: adds the cell-centered advantage
// baseline to the checkpoint-v3 wire shape.
#[allow(dead_code)]
pub(crate) mod native_training_store_checkpoint_v4;
// Launcher-level, hash-chained baseline checkpoint chain for
// terminal_reinforce_value/v4: the arm's v3 Store stays untouched, and the
// baseline persists as its own append-only stream of checkpoint-manifest v4
// records outside the Store.
#[allow(dead_code)]
pub(crate) mod native_baseline_checkpoint_chain_v4;
// Pure complete-chain continuation-v2 authority. Largest-prefix partitioning
// is never claimed from one file in isolation.
pub mod native_training_store_segment_continuation_v2;
// Pure SegmentManifestV2 authority for genesis and explicit parent-bound
// trained continuation/checkpoint state.
pub mod native_training_store_segment_manifest_v2;
// Pure Store layout and same-parent stage-leaf grammar authority. This owns
// exact final basenames and `.B.stage-v2` recognition; it performs no
// filesystem access and makes no durability or publication claim.
pub mod native_training_store_layout_v2;
// One-clone, one-final-payload trained segment guard. Filesystem publication
// and receipt construction remain separate later layers.
pub mod native_training_store_prepared_segment_v2;
// Allocation-free closed-grammar admission plan for one trained segment.
// The public coordinator consumes this sealed proof before cloning a trainer.
#[allow(dead_code)]
pub(crate) mod native_training_store_segment_representability_v2;
// Pure Episode/UpdateEvidence/UpdateGroup authority. This validates one
// complete update and advances a move-only evidence-chain context; it owns no
// continuation partitioning, filesystem, publication, receipt, or mutation.
pub mod native_training_store_update_group_v1;
// v4 update-evidence baseline sidecar and validator: a pure validation layer
// over the existing v1 evidence wire shape plus a new `baseline_v4` record,
// recomputing the cell-centered EMA trajectory and the v4 policy sum
// bit-exactly from persisted evidence, the same way the v1 validator
// recomputes today's loss.
#[allow(dead_code)]
pub(crate) mod native_training_store_update_group_v4;
// Schema-neutral checked ATOM/raw32/SHA framing shared by Store records.
#[allow(dead_code)]
pub(crate) mod native_training_store_digest_v1;
// Idempotent B0-B8 root-skeleton bootstrap and pre-run recovery. Run-record
// byte authority, generation publication, and resume remain later layers.
pub mod native_training_store_bootstrap_v2;
// One-command development science loop: bootstrap-or-resume training to the
// exact target, full Store validation, checkpoint-ref boundary loads, runner
// episodes, and the seat-swapped uniform reward-delta evaluation. It claims
// no experiment-manifest authority.
// Cycle-4 arm launcher (round B): the first-class, contract-validated
// per-interval entry point for the CONTROL-R, STATIC-RB, and TREATMENT-RB
// arms, replacing the env-var `multirun_pilot_v1` harness. `pub` (not
// `pub(crate)`) because `src/bin/cycle4_arm_v1.rs`, a separate crate in this
// package, calls it directly; its public surface names only its own plain
// types.
pub mod native_cycle4_arm_v1;
// Cycle-4 arm run-record builder (round E): assembles one arm's `run.json`
// from the arm kind, the pinned parent Store, and the compiled cycle-4
// literals, then proves it against both the V2 record validator and the arm
// launcher's own record-level check before returning its bytes. `pub` for
// the same reason as the module above: `src/bin/cycle4_run_record_v1.rs`
// calls it directly.
#[cfg(all(
    feature = "native-training-store-v2-production",
    target_os = "windows",
    target_env = "msvc",
    any(target_arch = "x86_64", target_arch = "aarch64"),
    not(debug_assertions)
))]
pub mod native_cycle4_run_record_v1;
// Cycle-4 M3 centering audit (section-6 amendment V2, section A): the
// per-cell centered-residual statistics over one v4 arm's final 512 updates
// and the eligibility gate over them. `pub` for the same reason as the two
// modules above: `src/bin/cycle4_m3_audit_v1.rs` calls it directly. Read
// only: it opens no Store handle, takes no lock, and writes nothing.
pub mod native_cycle4_m3_audit_v1;
// Cycle-4 routing selector (section-6 amendment V2, sections B to D): the
// mechanical, CP7-free rule that reads the two v4 arms' M3 reports and the
// M2 common-root panel, applies separability, Copeland ranking and the carry
// rule, and publishes the immutable routing record. `pub` for the same
// reason as the module above: `src/bin/cycle4_routing_v1.rs` calls it.
pub mod native_cycle4_routing_v1;
pub mod native_science_loop_v1;
// Launch-ticket gate the `multirun_pilot_v1` harness applies before a
// substantial run (COMPUTE-POLICY item 5); tickets come from
// python/tools/multirun_launcher_v1.py. Test-only like its one caller.
#[cfg(test)]
mod multirun_launch_ticket_v1;
// Store-wide currentness validation and resume orchestration: shared-lock
// full-chain walk, exclusive-lock recognized-stage cleanup, the exact P=N
// no-op, and latest-checkpoint executor reconstruction.
pub mod native_training_store_resume_v2;
// Path-backed Store root authority: no-follow retained handles, local
// fixed-NTFS admission, identity recapture, and the nonblocking LockFileEx
// range locks. Non-Windows callers receive the stable unsupported-platform
// error before any filesystem access.
pub mod native_training_store_root_v2;
// Pure typed run/v2 record validation and deterministic digest authority.
// Capture, filesystem publication, and learning-quality claims live elsewhere.
pub mod native_training_store_run_v2;
// Pure checkpoint-reference/latest record authorities. These bind sealed
// boundary facts only; filesystem location, publication, and currentness are
// deliberately outside this module.
pub mod native_training_store_reference_latest_v2;
// Private-construction persistence receipt and the strict native generation
// store boundary. The high-level publisher/read/recovery path lands here.
pub mod game_summary_v1;
#[cfg(feature = "gameplay-decision-trace-v1")]
pub mod gameplay_trace_v1;
#[cfg(feature = "gpu-exact-v1")]
pub mod gpu_exact_v1;
pub mod human_bo3_v1;
pub mod human_match_v1;
pub mod human_match_v2;
pub(crate) mod inference_cache_v1;
pub mod learned_bo3_v1;
pub mod learned_sideboard_v1;
#[cfg(test)]
mod native_gate3_terminal_blind_coefficient_screen_v1;
pub mod native_training_store_v2;
pub mod paired_bo1_harness_v1;
pub mod phase1_w8a_live_swap_self_play_v1;
pub(crate) mod search_profile_v1;
pub mod sideboard_play_policy_v1;
pub mod sideboard_search_campaign_v1;
// MEASUREMENT HARNESS ONLY (throughput remeasure task, 2026-08-25): times
// the real read-only `validate_native_training_store_v2` genesis-to-latest
// walk against an externally supplied Store copy. Test-only, ignored by
// default, never built into the product binary.
pub mod aberration_consumer_v1;
pub mod aberration_public_v1;
mod authority_of_the_consuls_v1;
pub(crate) mod cerberus_capture_v1;
pub mod cerberus_public_v1;
pub(crate) mod combat_static_rules_v1;
mod counter_target_effects_v1;
pub mod curator_consumer_v1;
pub mod curator_public_v1;
pub(crate) mod curator_receipts_v1;
pub mod edict_consumer_v1;
pub mod edict_public_v1;
pub(crate) mod edict_receipts_v1;
pub mod electroduplicate_consumer_v1;
pub mod electroduplicate_public_v1;
pub mod etali_primal_storm_consumer_v1;
pub mod etali_primal_storm_public_v1;
pub(crate) mod etali_primal_storm_receipts_v1;
pub mod ex1_v1;
mod extravagant_replication_v1;
pub mod fiend_artisan_consumer_v1;
pub mod fiend_artisan_public_v1;
pub(crate) mod fiend_artisan_receipts_v1;
pub mod greatwurm_consumer_v1;
pub mod greatwurm_public_v1;
pub(crate) mod greatwurm_receipts_v1;
pub mod harvester_consumer_v1;
pub mod harvester_public_v1;
pub(crate) mod harvester_receipts_v1;
pub mod juggernaut_public_v1;
pub mod kykar_consumer_v1;
pub mod kykar_public_v1;
pub mod lathril_consumer_v1;
pub mod lathril_public_v1;
pub(crate) mod lathril_receipts_v1;
pub mod leyline_axe_consumer_v1;
pub mod leyline_axe_public_v1;
pub(crate) mod life_gain_turn_v1;
pub(crate) mod life_loss_turn_v1;
pub mod limited_full_pool_consumer_v1;
pub mod limited_mixed_consumer_v1;
pub mod loot_consumer_v1;
pub mod loot_public_v1;
pub mod moon_consumer_v1;
pub mod moon_public_v1;
pub mod omniscience_consumer_v1;
pub mod omniscience_public_v1;
pub mod own_registration_v1;
pub mod phase_profile;
pub mod policy_surface_v5;
pub mod priority_action_windows_v1;
pub(crate) mod private_physical_trajectory_core;
pub(crate) mod private_physical_trajectory_v1;
pub(crate) mod private_physical_trajectory_v2;
pub mod progenitus_consumer_v1;
pub mod progenitus_public_v1;
pub mod regret_census_v1;
pub mod rl;
pub mod rl_session;
pub mod rules_meaning_juggernaut_v1;
pub mod rules_meaning_soul_shackled_zombie_v1;
pub mod rules_meaning_stromkirk_v1;
pub mod runtime_decks;
mod self_reflection_v1;
pub mod sideboard;
mod slumbering_cerberus_v1;
pub mod snapshot;
pub mod soul_shackled_zombie_public_v1;
pub mod spellbench_qualify_v1;
pub mod spellbench_scorer_v1;
pub mod sphinx_lore_consumer_v1;
pub mod sphinx_lore_public_v1;
pub mod standard_legends_v1;
pub mod state;
#[cfg(test)]
mod store_v2_resume_walk_timing_harness_v1;
/// Frozen committed-source-tree capture for science workload preflight and
/// postflight binding.
pub mod strict_source_tree_attestation_v1;
pub(crate) mod stromkirk_bloodthief_v1;
pub(crate) mod stromkirk_dispatch_v1;
pub mod stromkirk_public_v1;
pub mod surface;
pub mod surface_v2;
pub mod thousand_year_storm_consumer_v1;
pub mod thousand_year_storm_public_v1;
pub mod trace;
// Test-only timing harness (ignored tests): w128 vs w64 forward and
// train-state cost. No production code reaches it.
pub mod trigger;
pub mod tutelage_consumer_v1;
pub mod tutelage_public_v1;
#[cfg(test)]
mod w128_cost_harness_v1;
pub mod w5_xact_v1;
mod wildwood_capture_v1;
mod wildwood_scourge_v1;
pub mod win_search_v1;
pub mod xmage_graph_v1;
pub mod xmage_observed_inference_v1;
pub mod zimone_consumer_v1;
mod zimone_paradox_sculptor_v1;
pub mod zimone_public_v1;

pub const KERNEL_VERSION: &str = "0.0.4-spike";

mod ashroot_animist_v1;
pub mod ashroot_dispatch_v2;
pub mod ashroot_public_v1;
mod frenzied_goblin_v1;
pub mod public_cost_features_v1;
pub(crate) mod public_stack_features_v1;
pub mod rules_meaning_ashroot_v1;
pub mod rules_meaning_crystal_barricade_v1;
pub mod rules_meaning_frenzied_goblin_v1;
pub mod rules_meaning_inspiration_v1;
pub mod rules_meaning_searslicer_v1;
pub mod rules_meaning_self_reflection_v1;
pub mod rules_meaning_sower_v1;
pub mod rules_meaning_squad_rallier_v1;
pub mod rules_meaning_v2;
pub mod rules_meaning_wildwood_v1;
/// Engine-derived per-card rules features (no names or registry labels).
pub mod rules_vector_v1;

/// Runs the opt-in production-parameter Burn/CUDA diagnostic. This surface is
/// intentionally hidden from normal documentation and absent from normal
/// builds; it is not a production trainer backend contract.
#[cfg(feature = "experimental-burn-net8-packed-cuda-v1")]
#[doc(hidden)]
pub fn run_experimental_burn_net8_packed_cuda_v1() -> Result<(), Box<dyn std::error::Error>> {
    experimental_burn_net8_packed_v1::run_cuda_v1()
}

/// Runs the opt-in Burn/CUDA training-feasibility diagnostic. This is an
/// experimental gradient/optimizer mapping probe, not a production trainer.
#[cfg(feature = "experimental-burn-net8-packed-cuda-v1")]
#[doc(hidden)]
pub fn run_experimental_burn_net8_cuda_train_v1() -> Result<(), Box<dyn std::error::Error>> {
    experimental_burn_net8_packed_v1::run_cuda_training_v1()
}

pub(crate) mod bloom_tender_mana_v1;
pub mod bloom_tender_public_v1;
pub mod cauldron_grants_v1;
mod crystal_barricade_v1;
pub mod rules_meaning_bloom_tender_v1;
pub mod rules_meaning_cerberus_v1;
pub mod rules_meaning_employment_v1;

pub mod extra_turn_public_v1;
pub mod raid_entry_public_v1;
pub mod rules_meaning_banishing_v1;
pub mod rules_meaning_extra_turn_v1;
pub mod rules_meaning_raid_entry_v1;

pub mod arahbo_v1;
pub mod banishing_public_v1;
pub(crate) mod entry_observations_v1;
pub mod garruks_uprising_v1;

pub mod rules_meaning_arahbo_v1;

pub mod arahbo_public_v1;
pub mod rules_meaning_strongbox_v1;

pub mod strongbox_public_v1;

pub mod fiery_observation_v1;

pub mod krenko_observation_v1;
pub mod krenko_public_v1;
pub mod rules_meaning_krenko_v1;

pub mod faebloom_public_v43;
pub mod faebloom_trick_v43;
pub mod fishing_pole_observation_v39;
pub mod fishing_pole_public_v39;
pub(crate) mod fishing_pole_v39;
pub mod rules_meaning_faebloom_v43;
pub mod rules_meaning_fishing_pole_v39;

pub mod ajani_full_v42;
pub mod akroma_early_public_v40;
pub mod akroma_family_public_v40;
pub mod akroma_public_v1;
pub mod conqueror_observation_v49;
pub mod conqueror_public_v49;
pub mod controlled_creature_grants_v1;
pub mod doubling_season_v48;
pub mod drake_hatcher_v1;
pub mod ravenous_amulet_v1;
pub mod ravenous_observation_v51;
pub mod ravenous_public_v51;
pub mod rules_meaning_akroma_v1;
pub mod rules_meaning_doubling_season_v48;
pub mod rules_meaning_ravenous_amulet_v51;
pub mod soul_counters_v1;
pub mod twinflame_observation_v1;
pub mod twinflame_tyrant_v1;

pub mod rules_meaning_ajani_v42;

pub mod ajani_public_v42;

pub mod ajani_observation_v42;

pub mod faebloom_observation_v43;

pub mod eaten_alive_v1;
pub mod rules_meaning_eaten_alive_v1;

pub mod doubling_season_public_v48;
pub mod season_observation_v48;

pub mod season_token_attachment_v48;

#[cfg(test)]
mod current_actor_probe_v1;
pub mod current_mixed_policy_v1;
pub mod current_tree_learner_v1;
pub mod current_tree_learner_v2;
pub mod eternal_actor_choice_v1;
pub mod eternal_actor_printed_v1;
pub mod eternal_actor_public_v1;
pub mod eternal_actor_stack_v1;
pub mod fake_observation_v50;

#[cfg(all(
    test,
    feature = "limited-fdn-fixtures",
    not(feature = "standard-magezero-fixtures")
))]
#[path = "flamewake_phoenix_v1/paid_printing_tests.rs"]
mod flamewake_phoenix_v1;

pub mod drake_public_v53;
pub mod optional_trigger_public_v1;
mod optional_trigger_source_v1;
#[cfg(all(
    test,
    feature = "limited-fdn-fixtures",
    not(feature = "standard-magezero-fixtures")
))]
mod painful_quandary_v1;
pub mod quandary_public_v55;
pub mod rules_meaning_drake_hatcher_v53;
pub mod rules_meaning_quandary_v55;
pub mod rules_meaning_spinner_v54;
pub mod scrawling_crawler_public_v1;
pub mod spinner_public_v54;

pub mod alesha_v1;
pub mod artist_public_v64;
pub mod chosen_type_consumer_v1;
pub mod chosen_type_public_v66;
pub mod giada_v1;
pub mod graveyard_return_candidates_v61;
pub mod graveyard_return_observation_v61;
pub mod graveyard_return_public_v61;
pub mod infernal_vessel_v1;
pub mod midnight_snack_v1;
pub mod nine_lives_familiar_v1;
pub mod prepared_observation_v57;
pub mod rules_meaning_artist_v64;
pub mod rules_meaning_chosen_type_v66;
pub mod rules_meaning_graveyard_return_v61;
pub mod rules_meaning_valkyries_call_v62;
pub mod snack_wide_life_v59;
pub mod snack_wide_public_v59;
pub mod valkyries_call_public_v62;
pub mod valkyries_call_v1;

#[cfg(all(
    test,
    feature = "limited-fdn-fixtures",
    not(feature = "standard-magezero-fixtures")
))]
pub(crate) mod fake_full_engine_admission_v1_tests;

#[cfg(all(
    test,
    feature = "limited-fdn-fixtures",
    not(feature = "standard-magezero-fixtures")
))]
pub(crate) mod ravenous_full_engine_admission_v1_tests;

pub mod midnight_snack_public_v58;
pub mod rules_meaning_midnight_snack_v58;

pub mod goblin_negotiation_v1;
pub mod next_five_public_v59;
pub mod rules_meaning_next_five_v59;

pub mod next_five_observation_v59;

pub mod limited_graveyard_return_session_v7;
pub mod limited_next_five_session_v6;

pub mod drakuseth_public_v67;
pub mod fdn_family_source_v76;
pub mod rules_meaning_drakuseth_v67;

pub mod call_candidates_v62;
pub mod call_observation_v62;
pub mod cast_identity_v1;

pub mod limited_call_session_v8;

pub mod end_turn_candidates_v68;
pub mod end_turn_observation_v68;
pub mod rules_meaning_time_stop_v68;
pub mod time_stop_public_v68;

pub mod limited_end_turn_session_v9;

pub mod genesis_wave_candidates_v69;
pub mod genesis_wave_observation_v69;
pub mod genesis_wave_public_v69;
pub mod limited_genesis_wave_session_v10;
pub mod rules_meaning_genesis_wave_v69;

pub mod rules_meaning_vivien_v70;
pub mod vivien_public_v70;

pub mod vivien_candidates_v70;
pub mod vivien_observation_v70;

pub mod limited_vivien_session_v11;

pub mod chandra_public_v74;
pub mod liliana_public_v73;
pub mod muldrotha_public_v71;
pub mod rules_meaning_chandra_v74;
pub mod rules_meaning_liliana_v73;
pub mod rules_meaning_muldrotha_v71;
pub mod rules_meaning_tinybones_v72;
pub mod tinybones_public_v72;

pub mod limited_muldrotha_session_v12;
pub mod muldrotha_candidates_v71;
pub mod muldrotha_observation_v71;
pub mod tinybones_candidates_v72;
pub mod tinybones_observation_v72;

pub mod kaito_public_v75;
pub mod liliana_candidates_v73;
pub mod liliana_observation_v73;
pub mod rules_meaning_kaito_v75;

pub mod chandra_candidates_v74;
pub mod chandra_observation_v74;
pub mod kaito_candidates_v75;
pub mod kaito_observation_v75;
pub mod limited_tinybones_session_v13;

pub mod limited_liliana_session_v14;

pub mod limited_chandra_session_v15;

pub mod artist_consumer_v1;
pub mod drakuseth_consumer_v1;
mod limited_consumer_wire_v1;
pub mod limited_kaito_session_v16;
pub mod limited_return_consumer_v1;
pub mod limited_v68_v75_consumer_v1;
pub mod niv_consumer_v1;
