//! Stable RL-facing contracts for the kernel-owned trainer/runner boundary.
//!
//! This module is intentionally data-shaped. It exposes a perspective-safe
//! observation projection, structured legal-action ids, versioned JSONL episode
//! records, generic Burn/Rally deck-pair construction, and a backward-compatible
//! deterministic Burn-mirror rollout helper. It does not make any learning or
//! strength claim.

pub(crate) mod heartfire_history_v1;

use crate::card_def::{
    preflight_fully_supported_deck, CardType, DeckPreflightError, Keywords, CARD_DEFS,
    KERNEL_CARDDB_HASH,
};
use crate::engine::{
    self, Action, CastMode, CostKind, Decision, OptionalCostChoice, PlayOrCast,
    PlayPermissionExpiry, UntilEndOfTurnEffect,
};
use crate::event::{self, ProposedEvent};
use crate::event_history_v1::EventKindV1;
use crate::ids::{ObjectId, PlayerId};
use crate::mana::ManaColor;
use crate::policy_observation_v6::{
    DecisionLocalLibraryV6, FinalizedChosenCreatureCostV6, HistoricalPublicSourceV6,
    HistoricalSourceContextV6, ObservationV6, PendingCastObjectCostV6, PendingChosenCreatureCostV6,
    PolicyObservationExtensionsV6, QueuedWardPaymentV6, WardPaymentV6,
    OBSERVATION_SCHEMA_VERSION_V6,
};
use crate::policy_surface_v5::{
    LimitedAppendixV1, PolicyActionV5, PolicyDecisionV5, PolicySurfaceContextIdsV5,
    PolicySurfaceStageV5, PolicySurfaceV5, POLICY_SURFACE_VERSION,
};
use crate::rl_session::{RlEpisodeSessionV1, RlSessionResponseV1};
use crate::runtime_decks::runtime_deck_by_id;
use crate::state::{
    CastMethodV4, DungeonStateV4, GameObject, GameState, PaidCostRefV4, SplitMix64, StackItem,
    StackItemKind, Target, Zone, DIAGNOSTIC_STATE_HASH_ALGORITHM,
};
use crate::surface_v2::{SurfaceAction, SurfaceDecision, H2_PREDICATE_VERSION};
use crate::KERNEL_VERSION;
use serde::de::{self, MapAccess, SeqAccess, Visitor};
#[path = "rl_legacy_hash_v1.rs"]
mod legacy_hash_v1;

use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::fmt;
use std::fs::{self, File};
use std::hash::Hash;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

pub const OBSERVATION_SCHEMA_VERSION_V1: u32 = 1;
pub const OBSERVATION_SCHEMA_VERSION: u32 = 4;
pub const LEGAL_ACTION_SCHEMA_VERSION: u32 = 4;
pub const OBSERVATION_SCHEMA_VERSION_V5: u32 = 5;
pub const LEGAL_ACTION_SCHEMA_VERSION_V5: u32 = 5;
pub const AUDIT_EPISODE_SCHEMA_VERSION: u32 = 11;
pub const POLICY_EPISODE_SCHEMA_VERSION: u32 = 5;
pub const MANIFEST_SCHEMA_VERSION: u32 = 9;
pub const DEFAULT_MAX_PHYSICAL_DECISIONS: u64 = 200_000;
pub const DEFAULT_MAX_POLICY_STEPS: u64 = 25_600_000;
pub const BURN_MIRROR_MATCHUP: &str = "burn_mirror";
pub const AUDIT_EPISODE_JSONL_FILENAME: &str = "audit_episodes.jsonl";
pub const POLICY_EPISODE_JSONL_FILENAME: &str = "policy_episodes.jsonl";
pub const MANIFEST_FILENAME: &str = "manifest.json";

const MAX_SUBSET_OBJECTS: usize = 12;
pub(crate) const MAX_TRIGGER_ORDER_OBJECTS: usize = 7;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RlContractError(pub String);

impl fmt::Display for RlContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RlContractError {}

impl From<std::io::Error> for RlContractError {
    fn from(value: std::io::Error) -> Self {
        RlContractError(value.to_string())
    }
}

impl From<serde_json::Error> for RlContractError {
    fn from(value: serde_json::Error) -> Self {
        RlContractError(value.to_string())
    }
}

type Result<T> = std::result::Result<T, RlContractError>;

/// A raw JSON value whose deserializer rejects duplicate object keys at every
/// nesting level. `serde_json::Value` otherwise accepts duplicates using
/// last-key-wins semantics, which is unsafe at the policy artifact boundary.
struct StrictJsonValue(serde_json::Value);

impl<'de> Deserialize<'de> for StrictJsonValue {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct StrictJsonValueVisitor;

        impl<'de> Visitor<'de> for StrictJsonValueVisitor {
            type Value = StrictJsonValue;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON value without duplicate object keys")
            }

            fn visit_bool<E>(self, value: bool) -> std::result::Result<Self::Value, E> {
                Ok(StrictJsonValue(serde_json::Value::Bool(value)))
            }

            fn visit_i64<E>(self, value: i64) -> std::result::Result<Self::Value, E> {
                Ok(StrictJsonValue(serde_json::Value::Number(value.into())))
            }

            fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E> {
                Ok(StrictJsonValue(serde_json::Value::Number(value.into())))
            }

            fn visit_f64<E>(self, value: f64) -> std::result::Result<Self::Value, E>
            where
                E: de::Error,
            {
                serde_json::Number::from_f64(value)
                    .map(serde_json::Value::Number)
                    .map(StrictJsonValue)
                    .ok_or_else(|| E::custom("non-finite JSON number"))
            }

            fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E> {
                Ok(StrictJsonValue(serde_json::Value::String(
                    value.to_string(),
                )))
            }

            fn visit_string<E>(self, value: String) -> std::result::Result<Self::Value, E> {
                Ok(StrictJsonValue(serde_json::Value::String(value)))
            }

            fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(StrictJsonValue(serde_json::Value::Null))
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(StrictJsonValue(serde_json::Value::Null))
            }

            fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut values = Vec::new();
                while let Some(value) = sequence.next_element::<StrictJsonValue>()? {
                    values.push(value.0);
                }
                Ok(StrictJsonValue(serde_json::Value::Array(values)))
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut values = serde_json::Map::new();
                while let Some(key) = map.next_key::<String>()? {
                    if values.contains_key(&key) {
                        return Err(<A::Error as de::Error>::custom("duplicate JSON object key"));
                    }
                    let value = map.next_value::<StrictJsonValue>()?;
                    values.insert(key, value.0);
                }
                Ok(StrictJsonValue(serde_json::Value::Object(values)))
            }
        }

        deserializer.deserialize_any(StrictJsonValueVisitor)
    }
}

pub(crate) fn parse_strict_json_value(input: &str) -> serde_json::Result<serde_json::Value> {
    serde_json::from_str::<StrictJsonValue>(input).map(|value| value.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlayerSeatV1 {
    P0,
    P1,
}

impl From<PlayerId> for PlayerSeatV1 {
    fn from(value: PlayerId) -> Self {
        match value {
            PlayerId::P0 => PlayerSeatV1::P0,
            PlayerId::P1 => PlayerSeatV1::P1,
            _ => panic!("unsupported player id {}", value.0),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CountersV1 {
    pub plus1_plus1: i16,
    pub minus1_minus1: i16,
    pub minus0_minus1: i16,
    pub stun: i16,
    pub lore: i16,
    #[serde(default, skip_serializing_if = "counter_i16_zero")]
    pub oil: i16,
    #[serde(default, skip_serializing_if = "counter_i32_zero")]
    pub charge: i32,
    #[serde(default, skip_serializing_if = "counter_i32_zero")]
    pub net: i32,
}
fn counter_i16_zero(value: &i16) -> bool {
    *value == 0
}
fn counter_i32_zero(value: &i32) -> bool {
    *value == 0
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CardStableRefV1 {
    pub arena_id: u32,
    pub card_db_id: u16,
    pub owner: PlayerSeatV1,
    pub controller: PlayerSeatV1,
    pub zone: Zone,
    pub zone_change_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CardPublicV1 {
    pub stable: CardStableRefV1,
    pub card_name: String,
    pub tapped: bool,
    pub summoning_sick: bool,
    pub damage: u16,
    pub counters: CountersV1,
    pub attachments: Vec<u32>,
    pub plotted_turn: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CardPrivateV1 {
    pub stable: CardStableRefV1,
    pub card_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KnownLibraryCardV4 {
    pub position: u32,
    pub card: CardPrivateV1,
}

/// Six fixed type bits. A type without a bit is left out: a planeswalker
/// sets none, and a Kindred instant sets only `instant`, as it did before the
/// registry had a Kindred type. The card's identity is reported beside them.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CardTypeFlagsV2 {
    pub land: bool,
    pub creature: bool,
    pub instant: bool,
    pub sorcery: bool,
    pub artifact: bool,
    pub enchantment: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KeywordFlagsV2 {
    pub flying: bool,
    pub reach: bool,
    pub haste: bool,
    pub vigilance: bool,
    pub trample: bool,
    pub first_strike: bool,
    pub double_strike: bool,
    pub deathtouch: bool,
    pub menace: bool,
    pub defender: bool,
    pub lifelink: bool,
    pub hexproof: bool,
    pub indestructible: bool,
    pub protection_from_monocolored: bool,
    pub ward_generic: u16,
    pub minimum_blockers: u8,
    pub landwalk_mask: u8,
}

/// Effective identity when printed catalog identity is insufficient, such as
/// an unlocked Room door or a transforming face with different supertypes.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EffectiveIdentityV1 {
    pub names: Vec<String>,
    pub mana_value: u16,
    pub supertypes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardCharacteristicsV2 {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_identity: Option<EffectiveIdentityV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legend_return_sources: Option<Vec<CardStableRefV1>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legend_rules: Option<crate::standard_legends_v1::LegendCharacteristicsV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_pt_until_end_of_turn: Option<[i16; 2]>,
    pub type_flags: CardTypeFlagsV2,
    pub base_power: Option<i32>,
    pub base_toughness: Option<i32>,
    pub effective_power: Option<i32>,
    pub effective_toughness: Option<i32>,
    pub effective_color_mask: u8,
    pub effective_subtype_ids: Vec<u16>,
    pub effective_keywords: KeywordFlagsV2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AbilityUsePublicV4 {
    pub ability_kind: crate::state::AbilityKindV4,
    pub ability_index: u16,
    pub uses: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GoadPublicV4 {
    pub player: PlayerSeatV1,
    pub expires_at_turn: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardPublicV2 {
    pub stable: CardStableRefV1,
    pub card_name: String,
    pub tapped: bool,
    pub summoning_sick: bool,
    pub damage: u16,
    pub counters: CountersV1,
    pub attachments: Vec<u32>,
    pub plotted_turn: Option<u32>,
    pub is_token: bool,
    pub face_index: u8,
    pub chosen_color: Option<ManaColor>,
    pub entered_battlefield_turn: Option<u32>,
    pub ability_uses_this_turn: Vec<AbilityUsePublicV4>,
    pub skip_next_untap: bool,
    pub goaded_by: Vec<GoadPublicV4>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creature_upgrade: Option<crate::standard_creatures_v1::CreatureUpgradeV1>,
    pub characteristics: CardCharacteristicsV2,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "target_kind", rename_all = "snake_case")]
pub enum TargetRefV1 {
    Player {
        player: PlayerSeatV1,
    },
    Object {
        object: CardStableRefV1,
    },
    StackItem {
        stack_item_id: u64,
        /// Current public stack row, absent once the targeted item departed.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stack_index: Option<u32>,
        source: CardStableRefV1,
        controller: PlayerSeatV1,
        kind: StackItemKindV2,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StackItemPublicV1 {
    pub stack_index: u32,
    pub source: CardStableRefV1,
    pub controller: PlayerSeatV1,
    pub targets: Vec<TargetRefV1>,
    pub is_trigger_or_ability: bool,
    pub is_flashback: bool,
    pub mode_chosen: u8,
    pub madness_offer: bool,
    pub kicked: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StackItemKindV2 {
    Spell,
    ActivatedAbility,
    TriggeredAbility,
    MadnessOffer,
}

impl From<StackItemKind> for StackItemKindV2 {
    fn from(value: StackItemKind) -> Self {
        match value {
            StackItemKind::Spell => StackItemKindV2::Spell,
            StackItemKind::ActivatedAbility => StackItemKindV2::ActivatedAbility,
            StackItemKind::TriggeredAbility => StackItemKindV2::TriggeredAbility,
            StackItemKind::MadnessOffer => StackItemKindV2::MadnessOffer,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackItemPublicV2 {
    pub stack_index: u32,
    pub source: CardStableRefV1,
    pub controller: PlayerSeatV1,
    pub targets: Vec<TargetRefV1>,
    pub stack_item_kind: StackItemKindV2,
    pub is_copy: bool,
    pub is_flashback: bool,
    pub mode_chosen: u8,
    pub madness_offer: bool,
    pub kicked: bool,
    pub cast_method: Option<CastMethodV4>,
    pub face_index: u8,
    pub x_value: u16,
    pub paid_cost_refs: Vec<CardStableRefV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counter_distribution: Option<CounterDistributionPublicV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counter_transfer: Option<crate::standard_creatures_v1::CounterTransferV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub granted_ability: Option<(CardStableRefV1, u16)>,
    /// Paid Thornscape Battlemage kickers. Bit 0 is red and bit 1 is white.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thornscape_kickers_v1: Option<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PlayerStatusV1 {
    pub has_lost: bool,
    pub lands_played_this_turn: u8,
    pub drew_from_empty: bool,
    pub draws_this_turn: u32,
    pub spells_cast_this_turn: u16,
    pub dungeon: DungeonStateV4,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PublicObservationProjectionV1 {
    pub turn: u32,
    pub phase: ZoneIndependentStepV1,
    pub active_player: PlayerSeatV1,
    pub priority_player: PlayerSeatV1,
    pub life_totals: [i32; 2],
    pub mana_pools: [[u8; 6]; 2],
    pub hand_counts: [usize; 2],
    pub library_counts: [usize; 2],
    pub player_status: [PlayerStatusV1; 2],
    pub battlefield: [Vec<CardPublicV1>; 2],
    pub graveyards: [Vec<CardPublicV1>; 2],
    pub exile: Vec<CardPublicV1>,
    pub stack: Vec<StackItemPublicV1>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CombatStatePublicV2 {
    pub attackers_declared: bool,
    pub blockers_declared: bool,
    pub ordered_attackers: Vec<CardStableRefV1>,
    pub attacker_to_ordered_blockers: Vec<(CardStableRefV1, Vec<CardStableRefV1>)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectDurationV2 {
    EndOfTurn,
    UntilControllersNextTurn,
    WhileAttached,
    WhileSourcePresent,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ContinuousEffectPublicV2 {
    pub source: Option<CardStableRefV1>,
    pub controller: Option<PlayerSeatV1>,
    pub affected_objects: Vec<CardStableRefV1>,
    pub affected_players: Vec<PlayerSeatV1>,
    pub global: bool,
    pub layers: u8,
    pub timestamp: u64,
    pub duration: EffectDurationV2,
    pub power_delta: i32,
    pub toughness_delta: i32,
    pub grants_haste: bool,
    pub set_power: Option<i32>,
    pub set_toughness: Option<i32>,
    pub add_color_mask: u8,
    pub remove_color_mask: u8,
    pub add_subtype_ids: Vec<u16>,
    pub remove_subtype_ids: Vec<u16>,
    pub add_keyword_mask: u32,
    pub remove_keyword_mask: u32,
    pub ward_generic_delta: i16,
    pub minimum_blockers: Option<u8>,
    pub add_landwalk_mask: u8,
    pub remove_landwalk_mask: u8,
    pub prevent_damage_from_color_mask: u8,
    pub damage_cannot_be_prevented: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "relation_kind", rename_all = "snake_case")]
pub enum ObjectRelationPublicV4 {
    AttachedTo {
        object: CardStableRefV1,
        attached_to: CardStableRefV1,
    },
    ExiledBy {
        object: CardStableRefV1,
        exiled_by: CardStableRefV1,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlayOrCastV2 {
    Play,
    Cast,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "expiry_kind", rename_all = "snake_case")]
pub enum PlayPermissionExpiryV2 {
    EndOfTurn,
    UntilHoldersNextTurn { holder_turn_started: bool },
    UntilHoldersNextEndStep,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExilePlayPermissionPublicV2 {
    #[serde(default, skip_serializing_if = "crate::engine::FreeCastV1::is_false")]
    pub without_mana_cost: crate::engine::FreeCastV1,
    pub object: CardStableRefV1,
    pub holder: PlayerSeatV1,
    pub play_or_cast: PlayOrCastV2,
    pub zone_change_generation: u32,
    pub expiry: PlayPermissionExpiryV2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineDecisionStageV2 {
    Priority,
    PendingCast,
    PendingActivation,
    PendingDiscard,
    PendingOptionalCost,
    PendingOptionalCostSacrifice,
    PendingSpellCopy,
    PendingEffect,
    PendingTriggers,
    Halted,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingCastSemanticV2 {
    pub source: Option<CardStableRefV1>,
    pub controller: PlayerSeatV1,
    pub chosen_targets: Vec<TargetRefV1>,
    pub is_flashback: bool,
    pub cast_mode: Option<CastMode>,
    pub additional_cost_discarded: Option<Vec<CardStableRefV1>>,
    pub mode_chosen: Option<u8>,
    pub origin_zone: Zone,
    /// Frozen sacrifice-only public binding. Privileged Escape graveyard
    /// selections are never reinterpreted through this field; a versioned
    /// policy successor must expose generic object-cost selections before an
    /// Escape deck can be admitted to training.
    pub sacrifice_chosen: Vec<CardStableRefV1>,
    pub kicked: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thornscape_white_kicker_v1: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingActivationSemanticV2 {
    pub source: Option<CardStableRefV1>,
    pub controller: PlayerSeatV1,
    pub ability_index: u8,
    pub chosen_targets: Vec<TargetRefV1>,
    pub cost_discard_paid: Option<Vec<CardStableRefV1>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub object_cost_chosen: Vec<CardStableRefV1>,
    #[serde(default, skip_serializing_if = "crate::engine::bool_is_false")]
    pub crew_finished: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loyalty_x: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub granted_ability: Option<(CardStableRefV1, u16)>,
}

impl std::hash::Hash for PendingActivationSemanticV2 {
    fn hash<H: std::hash::Hasher>(&self, hash: &mut H) {
        std::hash::Hash::hash(&self.source, hash);
        std::hash::Hash::hash(&self.controller, hash);
        std::hash::Hash::hash(&self.ability_index, hash);
        std::hash::Hash::hash(&self.chosen_targets, hash);
        std::hash::Hash::hash(&self.cost_discard_paid, hash);
        std::hash::Hash::hash(&self.object_cost_chosen, hash);
        if self.crew_finished {
            std::hash::Hash::hash(b"crew_finished_v1", hash);
            std::hash::Hash::hash(&true, hash);
        }
        if let Some(x) = self.loyalty_x {
            std::hash::Hash::hash(b"loyalty_x_v1", hash);
            std::hash::Hash::hash(&x, hash);
        }
        if let Some(grant) = &self.granted_ability {
            std::hash::Hash::hash(b"granted_ability_v1", hash);
            std::hash::Hash::hash(grant, hash);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiscardResumeSemanticV2 {
    None,
    FinishCast,
    FinishActivation,
    FinishSpellResolution,
    FinishOptionalCost,
    TimeStopCleanupV68,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PendingDiscardSemanticV2 {
    pub player: PlayerSeatV1,
    pub count: u32,
    pub resume_stage: DiscardResumeSemanticV2,
    pub resume_source: Option<CardStableRefV1>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PendingOptionalCostSemanticV2 {
    pub player: PlayerSeatV1,
    pub source: Option<CardStableRefV1>,
    pub discard_cards: u8,
    pub sacrifice_lands: u8,
    pub discard_payable: bool,
    pub sacrifice_payable: bool,
    pub spell_resume_source: Option<CardStableRefV1>,
    pub spell_resume_zone: Option<Zone>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PendingOptionalCostSacrificeSemanticV2 {
    pub player: PlayerSeatV1,
    pub source: Option<CardStableRefV1>,
    pub remaining: u8,
    pub chosen: Vec<CardStableRefV1>,
    pub spell_resume_source: Option<CardStableRefV1>,
    pub spell_resume_zone: Option<Zone>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpellCopyStageV2 {
    Payment,
    Retarget,
    Target,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PendingSpellCopySemanticV2 {
    pub parent: Option<CardStableRefV1>,
    pub player: PlayerSeatV1,
    pub inherited_target: TargetRefV1,
    pub stage: SpellCopyStageV2,
    pub copy: Option<CardStableRefV1>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetSelectionPurposeV4 {
    EffectTargets,
    CardSelection,
    PermanentSelection,
    PlayerSelection,
    DamageDivision,
    CostPayment,
    LibraryOrder,
    SearchResult,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BooleanChoicePurposeV4 {
    OptionalEffect,
    Shuffle,
    PayCost,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "choice_kind", rename_all = "snake_case")]
pub enum PendingEffectChoiceSemanticV4 {
    Options {
        player: PlayerSeatV1,
        structural_path: Vec<u16>,
        option_count: u16,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        creature_options: Option<Vec<crate::standard_creature_choices_v1::CreatureChoiceOptionV1>>,
    },
    Targets {
        player: PlayerSeatV1,
        structural_path: Vec<u16>,
        selected_targets: Vec<TargetRefV1>,
        legal_targets: Vec<TargetRefV1>,
        min_targets: u16,
        max_targets: u16,
        can_finish: bool,
        ordered: bool,
        purpose: TargetSelectionPurposeV4,
    },
    Color {
        player: PlayerSeatV1,
        structural_path: Vec<u16>,
        legal_colors: Vec<ManaColor>,
    },
    Number {
        player: PlayerSeatV1,
        structural_path: Vec<u16>,
        minimum: i32,
        maximum: i32,
    },
    Boolean {
        player: PlayerSeatV1,
        structural_path: Vec<u16>,
        default: Option<bool>,
        purpose: BooleanChoicePurposeV4,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PendingEffectSemanticV4 {
    pub source: Option<CardStableRefV1>,
    pub controller: PlayerSeatV1,
    pub choice: Option<PendingEffectChoiceSemanticV4>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PendingTriggerKindV2 {
    TriggeredAbility,
    MadnessOffer,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingTriggerSemanticV2 {
    pub source: Option<CardStableRefV1>,
    pub controller: PlayerSeatV1,
    pub trigger_kind: PendingTriggerKindV2,
    pub kicked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counter_distribution: Option<CounterDistributionPublicV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counter_transfer: Option<crate::standard_creatures_v1::CounterTransferV1>,
}

/// Public announcement facts. These counters are allocated before priority.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CounterDistributionPublicV1 {
    pub total: u32,
    pub targets: Vec<TargetRefV1>,
    pub amounts: Vec<u32>,
}

fn public_counter_transfer(
    state: &GameState,
    effect: Option<&crate::effect::EffectOp>,
    source: Option<crate::state::AbilitySourceContractV4>,
) -> Option<crate::standard_creatures_v1::CounterTransferV1> {
    let source = source?;
    matches!(
        effect?,
        crate::effect::EffectOp::CreatureUpgrade(
            crate::standard_creatures_v1::CreatureEffectV1::EssenceTransferCounters
        )
    )
    .then(|| crate::standard_creatures_v1::counter_transfer_snapshot(state, source))
}

fn public_counter_distribution(
    effect: Option<&crate::effect::EffectOp>,
    targets: Vec<TargetRefV1>,
) -> Option<CounterDistributionPublicV1> {
    let crate::effect::EffectOp::DistributePlusOneCounters {
        total, allocations, ..
    } = effect?
    else {
        return None;
    };
    Some(CounterDistributionPublicV1 {
        total: *total,
        targets,
        amounts: allocations.clone(),
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EngineContextV2 {
    pub priority_passes: [bool; 2],
    pub stack_nonempty: bool,
    pub stack_activity_since_priority_boundary: bool,
    pub mana_activity_since_priority_boundary: bool,
    pub last_mana_ability_activator_since_priority_boundary: Option<PlayerSeatV1>,
    pub current_stage: EngineDecisionStageV2,
    pub pending_cast: Option<PendingCastSemanticV2>,
    pub pending_activation: Option<PendingActivationSemanticV2>,
    pub pending_discard: Option<PendingDiscardSemanticV2>,
    pub pending_optional_cost: Option<PendingOptionalCostSemanticV2>,
    pub pending_optional_cost_sacrifice: Option<PendingOptionalCostSacrificeSemanticV2>,
    pub pending_spell_copy: Option<PendingSpellCopySemanticV2>,
    pub pending_effect: Option<PendingEffectSemanticV4>,
    pub pending_triggers: Vec<PendingTriggerSemanticV2>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_legend_rule: Option<Vec<LegendGroupSemanticV1>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planeswalkers: Option<Vec<PlaneswalkerSemanticV1>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combat_damage_prevention: Option<Vec<CombatPreventionSemanticV1>>,
    /// Exact counts overriding the legacy i16 card field when it is zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wide_plus_one_counters: Option<Vec<WidePlusOneCountersSemanticV1>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wide_marked_damage: Option<Vec<WideMarkedDamageSemanticV1>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_uses: Option<Vec<TriggerUseSemanticV1>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TriggerUseSemanticV1 {
    pub source: CardStableRefV1,
    pub ability_index: u16,
    pub turn: u32,
    pub active_player: PlayerSeatV1,
    pub uses: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WideMarkedDamageSemanticV1 {
    pub permanent: CardStableRefV1,
    pub damage: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WidePlusOneCountersSemanticV1 {
    pub permanent: CardStableRefV1,
    pub count: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PlaneswalkerSemanticV1 {
    pub permanent: CardStableRefV1,
    pub loyalty: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CombatPreventionSemanticV1 {
    pub permanent: CardStableRefV1,
    pub turn: u32,
    pub active_player: PlayerSeatV1,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LegendGroupSemanticV1 {
    pub controller: PlayerSeatV1,
    pub candidates: Vec<CardStableRefV1>,
    pub kept: Option<CardStableRefV1>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceDecisionStageV2 {
    Priority,
    DeclareBlockersForAttacker,
    DiscardPick,
    OptionalCostUse,
    OptionalCostWhich,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrivateBlockersContextV2 {
    pub current_attacker: Option<CardStableRefV1>,
    pub accumulated: Vec<(CardStableRefV1, CardStableRefV1)>,
    pub remaining: Vec<(CardStableRefV1, Vec<CardStableRefV1>)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrivateDiscardContextV2 {
    pub chosen: Vec<CardStableRefV1>,
    pub remaining_choices: Vec<CardStableRefV1>,
    pub remaining_needed: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrivateOptionalCostContextV2 {
    pub discard_payable: bool,
    pub sacrifice_payable: bool,
    pub stage: SurfaceDecisionStageV2,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HarnessSurfaceContextV2 {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_priority_version: Option<u32>,
    pub current_stage: SurfaceDecisionStageV2,
    pub combat_priority_spent: [bool; 2],
    pub combat_priority_rearmed_by_stack_activity: bool,
    pub combat_priority_rearmed_by_mana_activity: bool,
    pub stack_grew_since_round_open: bool,
    pub mana_activity_since_round_open: bool,
    pub stack_length_changed_since_observed: Option<bool>,
    pub mana_activity_since_last_stack_change: bool,
    pub madness_cast_reprompt_source: Option<CardStableRefV1>,
    pub private_blockers: Option<PrivateBlockersContextV2>,
    pub private_discard: Option<PrivateDiscardContextV2>,
    pub private_optional_cost: Option<PrivateOptionalCostContextV2>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicObservationProjectionV2 {
    pub turn: u32,
    pub phase: ZoneIndependentStepV1,
    pub active_player: PlayerSeatV1,
    pub priority_player: PlayerSeatV1,
    pub initiative: Option<PlayerSeatV1>,
    pub life_totals: [i32; 2],
    pub mana_pools: [[u8; 6]; 2],
    pub hand_counts: [usize; 2],
    pub library_counts: [usize; 2],
    pub player_status: [PlayerStatusV1; 2],
    pub battlefield: [Vec<CardPublicV2>; 2],
    pub graveyards: [Vec<CardPublicV2>; 2],
    pub exile: Vec<CardPublicV2>,
    pub stack: Vec<StackItemPublicV2>,
    pub combat: CombatStatePublicV2,
    pub continuous_effects: Vec<ContinuousEffectPublicV2>,
    pub object_relations: Vec<ObjectRelationPublicV4>,
    pub exile_play_permissions: Vec<ExilePlayPermissionPublicV2>,
    pub engine_context: EngineContextV2,
    pub surface_context: HarnessSurfaceContextV2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZoneIndependentStepV1 {
    Untap,
    Upkeep,
    Draw,
    Main1,
    BeginCombat,
    DeclareAttackers,
    DeclareBlockers,
    CombatDamage,
    EndCombat,
    Main2,
    End,
    Cleanup,
}

impl From<crate::state::Step> for ZoneIndependentStepV1 {
    fn from(value: crate::state::Step) -> Self {
        match value {
            crate::state::Step::Untap => ZoneIndependentStepV1::Untap,
            crate::state::Step::Upkeep => ZoneIndependentStepV1::Upkeep,
            crate::state::Step::Draw => ZoneIndependentStepV1::Draw,
            crate::state::Step::Main1 => ZoneIndependentStepV1::Main1,
            crate::state::Step::BeginCombat => ZoneIndependentStepV1::BeginCombat,
            crate::state::Step::DeclareAttackers => ZoneIndependentStepV1::DeclareAttackers,
            crate::state::Step::DeclareBlockers => ZoneIndependentStepV1::DeclareBlockers,
            crate::state::Step::CombatDamage => ZoneIndependentStepV1::CombatDamage,
            crate::state::Step::EndCombat => ZoneIndependentStepV1::EndCombat,
            crate::state::Step::Main2 => ZoneIndependentStepV1::Main2,
            crate::state::Step::End => ZoneIndependentStepV1::End,
            crate::state::Step::Cleanup => ZoneIndependentStepV1::Cleanup,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservationV1 {
    pub schema_version: u32,
    pub kernel_version: String,
    pub surface_version: u32,
    pub card_db_hash: u64,
    pub acting_player: PlayerSeatV1,
    pub step_index: u64,
    pub projection: PublicObservationProjectionV1,
    pub own_hand: Vec<CardPrivateV1>,
    pub visible_projection_hash: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservationV2 {
    pub schema_version: u32,
    pub kernel_version: String,
    pub surface_version: u32,
    pub card_db_hash: u64,
    pub acting_player: PlayerSeatV1,
    pub step_index: u64,
    pub projection: PublicObservationProjectionV2,
    pub own_hand: Vec<CardPrivateV1>,
    /// Acting-observer-only positional knowledge, indexed by library owner
    /// `[P0, P1]`. The other observer's knowledge matrix row is never
    /// serialized.
    pub known_library_cards: [Vec<KnownLibraryCardV4>; 2],
    /// Acting-observer-only revealed hand identities, indexed by hand owner.
    pub known_hand_cards: [Vec<CardPrivateV1>; 2],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub known_face_down_cards: Vec<FaceDownCardKnowledgeV1>,
    pub visible_projection_hash: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FaceDownCardKnowledgeV1 {
    pub object: CardStableRefV1,
    pub card_db_id: u16,
    pub card_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrivateCombatSelectionV5 {
    pub attacker: Option<CardStableRefV1>,
    pub candidate_index: u32,
    pub candidate_count: u32,
    pub selected: Vec<CardStableRefV1>,
    pub current_candidate: CardStableRefV1,
    pub remaining_after_current: Vec<CardStableRefV1>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PolicySurfaceContextV5 {
    pub current_stage: PolicySurfaceStageV5,
    pub private_combat_selection: Option<PrivateCombatSelectionV5>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicCombatDamageAssignmentV1 {
    pub source: CardStableRefV1,
    pub recipient: TargetRefV1,
    pub amount: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicFoundationsCombatV1 {
    pub phase: String,
    pub assignments: Vec<PublicCombatDamageAssignmentV1>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicObservationProjectionV5 {
    /// Public counters, omitted in games with no poison to preserve frozen observations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub poison_counters: Option<[u16; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub poison_prevention: Option<[bool; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creatures_attacked_this_turn: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ninja_emblems: Option<[u16; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restricted_mana: Option<[Vec<PublicRestrictedManaV1>; 2]>,
    #[serde(flatten)]
    pub surface: PublicObservationProjectionV2,
    pub policy_surface_context: PolicySurfaceContextV5,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foundations_combat: Option<PublicFoundationsCombatV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub london_mulligans: Option<PublicLondonMulligansV1>,
    /// Shroud on permanents and players, present in every observation of a
    /// game under the public shroud contract (Limited schema 5) and absent
    /// otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_shroud: Option<PublicShroudV1>,
    /// Each battlefield Meddling Mage whose chosen name applies, under the
    /// public shroud contract (Limited schema 5, Eternal wave S1k): seat 0's
    /// battlefield first, in public battlefield order. Absent while no
    /// Mage's name applies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meddling_mage_names: Option<Vec<PublicMeddlingMageNameV1>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copy_entry: Option<crate::copy_entry_v1::PublicMenuV1>,
    /// Live Layer-3 color-word replacements on battlefield permanents and stack
    /// spells under the public shroud contract (Limited schema 5): seat 0's
    /// battlefield then seat 1's in public battlefield order, then the stack
    /// bottom to top; each object's entries in timestamp order. Absent when
    /// empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_color_changes: Option<Vec<PublicTextColorChangeV1>>,
    /// The public turn schedule once an extra turn has been scheduled (Time
    /// Walk, Time Vault's ability, Emrakul, the Aeons Torn's cast trigger),
    /// under the public shroud contract (Limited schema 5). `turn` keeps its
    /// round numbering, so an extra turn repeats its round and active seat;
    /// the schedule's occurrence tells such turns apart and names the extra
    /// turn being taken and those still queued. While it is present every
    /// published goad has `expires_at_turn` 0: the goad lasts until its
    /// `player`'s next turn begins, whichever turn that is, and no round
    /// number names that turn. Fields stamped with the turn key
    /// (`entered_battlefield_turn`, `plotted_turn`, the turn in
    /// `creature_upgrade.wurmlet_resolved_turn`, and the `turn` of
    /// `engine_context.trigger_uses` and
    /// `engine_context.combat_damage_prevention`) hold the round until the
    /// schedule exists and its `occurrence` from then on, so they compare
    /// with `turn_schedule.occurrence`, not with `turn`.
    /// Absent until the game's first extra turn is scheduled, and in every
    /// other observation, which keeps refusing such games.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_schedule: Option<crate::extra_turn_public_v1::TurnScheduleV1>,
    /// Pending and queued Ward payments, each bound to its exact targeting
    /// stack item, under the public shroud contract (Limited schema 5).
    /// Absent while no Ward trigger is bound; every other observation mode
    /// keeps refusing the Ward states it cannot represent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ward_payments: Option<PublicWardPaymentsV1>,
    /// The acting player's Escape cast while they stage it, under the public
    /// shroud contract (Limited schema 5): from its announcement until its
    /// costs are paid. Absent otherwise; every other observation refuses a
    /// staged Escape cast. A graveyard route menu whose provisional first
    /// route is not an escape (Faithless Looting under Underworld Breach:
    /// printed flashback, then Breach) has no record: such states were never
    /// refused, so their bytes are kept; the record appears once Breach is
    /// chosen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub staged_escape: Option<PublicStagedEscapeV1>,
}

/// An Escape cast its caster is staging (Limited schema 5). The legacy
/// `pending_cast.sacrifice_chosen` stays empty for an Escape cast; this
/// record carries its picks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicStagedEscapeV1 {
    pub source: CardStableRefV1,
    pub controller: PlayerSeatV1,
    pub stage: PublicStagedEscapeStageV1,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PublicStagedEscapeStageV1 {
    /// The caster chooses how to cast the card from its graveyard: the
    /// `choose_effect_option` action with `option_index` i takes `routes[i]`.
    ChoosingRoute {
        routes: Vec<PublicGraveyardCastRouteV1>,
    },
    /// The escape route is chosen and its object costs are being chosen.
    Paying {
        /// Underworld Breach's escape (the card's mana cost and three other
        /// graveyard cards) rather than the card's printed escape cost.
        breach_escape: bool,
        /// False while a choice that can add or change an object cost is
        /// still open (kicker, spell mode, targets, cast mode, an optional or
        /// alternative additional cost, an X that sets a cost): `cost_groups`
        /// then holds only the escape exile, with nothing chosen.
        costs_chosen: bool,
        /// False while the caster still orders two cost groups: the
        /// `choose_effect_option` action with `option_index` 0 pays
        /// `cost_groups` in the listed order, 1 pays the escape exile first.
        payment_order_chosen: bool,
        /// The object costs in payment order.
        cost_groups: Vec<PublicEscapeCostGroupV1>,
        /// While X is being chosen: the X announced by the
        /// `choose_effect_option` action with `option_index` i is
        /// `x_options[i]`. Absent otherwise, and for the full-range X choice
        /// (`ChooseFullRangeCastXValueV59`), which this schema 5 action path
        /// refuses (requiring a v59+ successor whose actions carry their
        /// value).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        x_options: Option<Vec<u16>>,
    },
}

/// How a card in its owner's graveyard is cast.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PublicGraveyardCastRouteV1 {
    PrintedEscape,
    /// Underworld Breach's escape.
    BreachEscape,
    PrintedFlashback,
    /// Snapcaster Mage's flashback.
    SnapcasterFlashback,
    /// Sphinx of Forgotten Lore's flashback.
    GrantedFlashback,
    /// Beam Me Up's alternative cost.
    BeamMeUp,
    /// A permission to cast the card from the graveyard, paying its costs.
    GraveyardPermission,
    Retrace,
}

/// One object-cost group of a staged Escape cast.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicEscapeCostGroupV1 {
    pub kind: CostKind,
    /// Whether this group is the escape cost's "exile other cards from your
    /// graveyard". Otherwise it is a printed cost paid with the escape.
    pub escape: bool,
    /// Exactly this many objects. Absent for Nethergoyf's escape.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count: Option<u8>,
    /// Nethergoyf's escape: any number of other graveyard cards with at least
    /// this many card types among them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_card_types: Option<u8>,
    /// The objects chosen so far, in order. Each stays where it is until the
    /// whole cost is paid.
    pub selected: Vec<CardStableRefV1>,
    /// Nethergoyf's escape: the caster stopped exiling further cards.
    #[serde(default, skip_serializing_if = "engine::bool_is_false")]
    pub finished: bool,
}

/// The acting caster's staged Escape cast (Limited schema 5).
fn public_staged_escape_v1(
    state: &GameState,
    pending: &engine::PendingCast,
) -> Result<PublicStagedEscapeV1> {
    use crate::engine::sphinx_lore_cast_v1::RouteV1;
    let stage = match engine::staged_escape_v1(state, pending).map_err(RlContractError)? {
        engine::StagedEscapeV1::ChoosingRoute(routes) => PublicStagedEscapeStageV1::ChoosingRoute {
            routes: routes
                .into_iter()
                .map(|route| match route {
                    RouteV1::Escape => PublicGraveyardCastRouteV1::PrintedEscape,
                    RouteV1::Breach => PublicGraveyardCastRouteV1::BreachEscape,
                    RouteV1::PrintedFlashback => PublicGraveyardCastRouteV1::PrintedFlashback,
                    RouteV1::Snapcaster => PublicGraveyardCastRouteV1::SnapcasterFlashback,
                    RouteV1::Granted { .. } => PublicGraveyardCastRouteV1::GrantedFlashback,
                    RouteV1::BeamMeUp => PublicGraveyardCastRouteV1::BeamMeUp,
                    RouteV1::Normal => PublicGraveyardCastRouteV1::GraveyardPermission,
                    RouteV1::Retrace => PublicGraveyardCastRouteV1::Retrace,
                })
                .collect(),
        },
        engine::StagedEscapeV1::Paying {
            breach,
            costs_chosen,
            order_chosen,
            groups,
            x_options,
        } => PublicStagedEscapeStageV1::Paying {
            breach_escape: breach,
            costs_chosen,
            payment_order_chosen: order_chosen,
            x_options,
            cost_groups: groups
                .into_iter()
                .map(|group| {
                    let mut seen = HashSet::new();
                    let selected = group
                        .selected
                        .iter()
                        .map(|&id| {
                            let reference = card_ref(state, id)?;
                            // Escape exiles the caster's own graveyard cards;
                            // a printed cost takes what the caster controls.
                            let holder = if group.escape {
                                reference.owner
                            } else {
                                reference.controller
                            };
                            if id == pending.spell
                                || !seen.insert(id)
                                || holder != pending.controller.into()
                            {
                                return Err(RlContractError(
                                    "invalid staged Escape selection prefix".into(),
                                ));
                            }
                            Ok(reference)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let over = match (group.count, group.min_card_types) {
                        (Some(count), None) => selected.len() > usize::from(count),
                        (None, Some(_)) => !group.escape,
                        _ => true,
                    };
                    if over {
                        return Err(RlContractError(
                            "staged Escape cost group exceeds its cost".into(),
                        ));
                    }
                    Ok(PublicEscapeCostGroupV1 {
                        kind: group.kind,
                        escape: group.escape,
                        count: group.count,
                        min_card_types: group.min_card_types,
                        selected,
                        finished: group.finished,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        },
    };
    Ok(PublicStagedEscapeV1 {
        source: card_ref(state, pending.spell)?,
        controller: pending.controller.into(),
        stage,
    })
}

/// One live Layer-3 color-word replacement on a battlefield permanent or stack
/// spell (Alter Reality, Limited schema 5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicTextColorChangeV1 {
    pub object: CardStableRefV1,
    pub from: ManaColor,
    pub to: ManaColor,
}

/// A Meddling Mage and the card name it chose as it entered (Eternal wave
/// S1k). Spells with that name can't be cast while its ability applies.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicMeddlingMageNameV1 {
    pub source: CardStableRefV1,
    /// The printed name: a card's, a split half's or Room door's, or an
    /// Adventure, Omen or back face's.
    pub name: String,
}

/// Ward payments under the public shroud contract (Limited schema 5): the
/// Ward payment its payer is answering now and every Ward trigger on the
/// stack still bound to a live spell or ability. Present only while one
/// exists.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicWardPaymentsV1 {
    /// The resolving Ward trigger whose payer is choosing to pay or not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending: Option<PublicWardPaymentV1>,
    /// Ward triggers waiting on the stack, bottom first. A trigger whose
    /// targeting spell or ability has left the stack does nothing and has
    /// no record (its stack row remains).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub queued: Vec<PublicQueuedWardPaymentV1>,
}

/// "Counter that spell or ability unless its controller pays": the Ward
/// source, the exact spell or ability, who may pay and what.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicWardPaymentV1 {
    /// The permanent whose Ward (printed or granted) triggered.
    pub ward_source: CardStableRefV1,
    /// The public stack row of the spell or ability the trigger counters
    /// unless its cost is paid.
    pub targeting_stack_index: u32,
    /// That spell or ability's controller.
    pub payer: PlayerSeatV1,
    pub cost: PublicWardCostV1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PublicWardCostV1 {
    /// "Ward {N}": N generic mana.
    Generic { amount: u8 },
    /// "Ward--Pay N life": payable only with at least N life (rule 119.4).
    Life { amount: u8 },
}

/// A Ward trigger waiting on the stack and the payment it will ask for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicQueuedWardPaymentV1 {
    /// The Ward trigger's own public stack row.
    pub trigger_stack_index: u32,
    pub payment: PublicWardPaymentV1,
}

/// Shroud under the public shroud contract (Limited schema 5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicShroudV1 {
    /// Battlefield permanents with shroud (Argothian Enchantress, Sterling
    /// Grove's grant, Sylvan Safekeeper's ability), seat 0's battlefield
    /// first, each in public battlefield order.
    pub permanents: Vec<CardStableRefV1>,
    /// Each seat's shroud (Solitary Confinement, True Believer).
    pub players: [bool; 2],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicRestrictedManaV1 {
    pub color: ManaColor,
    pub restriction: crate::card_def::ManaSpendRestrictionDef,
    pub source_card_def: u16,
    /// A current public permanent reference, or None after the producer left.
    pub source: Option<CardStableRefV1>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicLondonMulligansV1 {
    pub phase: String,
    pub counts: [u8; 2],
    pub kept: [bool; 2],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservationV5 {
    pub schema_version: u32,
    pub kernel_version: String,
    pub surface_version: u32,
    pub policy_surface_version: u32,
    pub card_db_hash: u64,
    pub acting_player: PlayerSeatV1,
    pub step_index: u64,
    pub physical_decision_id: u64,
    pub substep_index: u32,
    pub substep_count: u32,
    pub projection: PublicObservationProjectionV5,
    pub own_hand: Vec<CardPrivateV1>,
    pub known_library_cards: [Vec<KnownLibraryCardV4>; 2],
    pub known_hand_cards: [Vec<CardPrivateV1>; 2],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub known_face_down_cards: Vec<FaceDownCardKnowledgeV1>,
    pub visible_projection_hash: u64,
}

/// Public provenance of an ability granted by a specific exiled card.
/// None emits no hash bytes, preserving the original activation action.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct GrantedAbilityPublicV1(pub Option<(CardStableRefV1, u16)>);
impl GrantedAbilityPublicV1 {
    pub fn is_none(&self) -> bool {
        self.0.is_none()
    }
    pub fn as_ref(&self) -> Option<&(CardStableRefV1, u16)> {
        self.0.as_ref()
    }
}
impl Hash for GrantedAbilityPublicV1 {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        if let Some(grant) = &self.0 {
            "granted-ability-public/v1".hash(state);
            grant.hash(state);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "action_kind", rename_all = "snake_case")]
pub enum ActionSemanticV1 {
    Pass {
        actor: PlayerSeatV1,
    },
    PlayLand {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
    },
    CastSpell {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
    },
    ActivateManaAbility {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        mana_choice: Option<ManaColor>,
        /// Additional permanent tapped as an activation cost. Absent from
        /// legacy serialized actions so their stable JSON identities remain
        /// byte-for-byte unchanged.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cost_target: Option<CardStableRefV1>,
    },
    ActivateAbility {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        ability_index: u8,
        #[serde(default, skip_serializing_if = "GrantedAbilityPublicV1::is_none")]
        granted_ability: GrantedAbilityPublicV1,
    },
    PlotSpell {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
    },
    ChooseTarget {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        remaining: u8,
        target: TargetRefV1,
    },
    ChooseCostTarget {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        cost_kind: CostKind,
        remaining: u8,
        candidate: CardStableRefV1,
    },
    ChooseCastMode {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        mode: CastMode,
    },
    ChooseKicker {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        pay: bool,
    },
    ChooseSpellMode {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        mode_index: u8,
        mode_count: u8,
    },
    ChooseEffectOption {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        option_index: u16,
        option_count: u16,
    },
    ChooseEffectTarget {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        target: TargetRefV1,
        selected_count: u16,
        min_targets: u16,
        max_targets: u16,
    },
    FinishEffectSelection {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        selected_count: u16,
    },
    ChooseEffectColor {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        color: ManaColor,
    },
    ChooseEffectNumber {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        number: i32,
        minimum: i32,
        maximum: i32,
    },
    ChooseEffectBoolean {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        value: bool,
    },
    FinishTargetSelection {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        selected_count: u16,
    },
    ChooseOptionalCostUse {
        actor: PlayerSeatV1,
        use_cost: bool,
    },
    ChooseOptionalCostWhich {
        actor: PlayerSeatV1,
        choice: OptionalCostChoice,
    },
    ChooseSpellCopyPayment {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        pay: bool,
    },
    ChooseSpellCopyRetarget {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        change_target: bool,
    },
    ChooseMadnessCast {
        actor: PlayerSeatV1,
        card: CardStableRefV1,
        cast_it: bool,
    },
    Discard {
        actor: PlayerSeatV1,
        cards: Vec<CardStableRefV1>,
    },
    DeclareAttackers {
        actor: PlayerSeatV1,
        attackers: Vec<CardStableRefV1>,
    },
    DeclareBlockersForAttacker {
        actor: PlayerSeatV1,
        attacker: CardStableRefV1,
        blockers: Vec<CardStableRefV1>,
    },
    ChooseAttackerInclusion {
        actor: PlayerSeatV1,
        attacker: CardStableRefV1,
        include: bool,
    },
    ChooseBlockerInclusion {
        actor: PlayerSeatV1,
        attacker: CardStableRefV1,
        blocker: CardStableRefV1,
        include: bool,
    },
    OrderTriggers {
        actor: PlayerSeatV1,
        pending_sources: Vec<CardStableRefV1>,
        order: Vec<usize>,
    },
    Ambiguous {
        reason: String,
    },
    ChooseCombatDamageRange {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        recipient: TargetRefV1,
        minimum: i32,
        maximum: i32,
        split_at: i32,
        upper_half: bool,
    },
    ChooseLegendPermanent {
        actor: PlayerSeatV1,
        keep: CardStableRefV1,
        candidates: Vec<CardStableRefV1>,
    },
    /// The opt-in Limited session selects a large simultaneous trigger
    /// group one index at a time, in bottom-to-top stack order. The prefix
    /// binds each answer to the exact ordering already selected.
    #[cfg(feature = "limited-fdn-fixtures")]
    ChooseTriggerOrderNext {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        trigger_index: usize,
        ordered_prefix: Vec<usize>,
        pending_count: usize,
    },
    ChooseLondonMulligan {
        actor: PlayerSeatV1,
        mulligan_count: u8,
        mulligan: bool,
    },
    ChooseLondonBottom {
        actor: PlayerSeatV1,
        remaining: u8,
        card: CardStableRefV1,
    },
    /// 508.1b: `attacker` attacks `target`, the defending player or one of
    /// their planeswalkers.
    ChooseAttackTarget {
        actor: PlayerSeatV1,
        attacker: CardStableRefV1,
        target: TargetRefV1,
    },
    /// Turn a disguised permanent face up. The wire action uses the
    /// reserved index 255; unlike activation, this is a special action.
    TurnFaceUp {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
    },
    ChooseEntryColorV36 {
        actor: PlayerSeatV1,
        entry_ordinal: u32,
        color: ManaColor,
    },
    /// Produced only by the explicit Divine V44 cast successor.
    ChooseDivineKickerV44 {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        pay: bool,
    },
    ChooseDivineTargetV44 {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        kicked: bool,
        selected_count: u64,
        target: CardStableRefV1,
    },
    FinishDivineTargetsV44 {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        selected_count: u64,
    },
    /// Appended exact65536-choice cast-X boundary, never a u16 count sentinel.
    ChooseFullRangeCastXValueV59 {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        x_value: u16,
    },
    ActivateManaAbilityWithTwoCostTargetsV1 {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        mana_choice: ManaColor,
        cost_targets: [CardStableRefV1; 2],
    },
    /// Native Limited entry choice over the complete pinned type domain.
    ChooseEntryCreatureTypeV60 {
        actor: PlayerSeatV1,
        entry_ordinal: u32,
        creature_type: crate::creature_types_v60::CreatureTypeV60,
    },
    /// One option of Meddling Mage's as-enters name menu (Eternal wave S1k):
    /// a first-letter group while `group` is `None`, then a name in the
    /// chosen group. `option_text` is the letter or the printed name.
    ChooseMeddlingMageNameV1 {
        actor: PlayerSeatV1,
        entry_ordinal: u32,
        group: Option<u16>,
        option_index: u16,
        option_count: u16,
        option_text: String,
    },
    /// One option of Alter Reality's color-word replacement menu (design §4.5):
    /// `stage` is `from` (five colors in WUBRG order) or `to` (the four other
    /// colors in WUBRG order, with `from` naming the chosen old color word).
    ChooseTextColorWordV1 {
        actor: PlayerSeatV1,
        source: CardStableRefV1,
        target: TargetRefV1,
        stage: crate::text_color_change_v1::TextColorWordStageV1,
        from: Option<ManaColor>,
        color: ManaColor,
        option_index: u16,
        option_count: u16,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegalActionV1 {
    pub schema_version: u32,
    pub selected_index: u32,
    /// Per-decision semantic transport identifier. This is not a global
    /// model action vocabulary and not a one-shot decision token; callers
    /// bind it with `episode_id` and `expected_step`.
    pub stable_id: String,
    pub semantic: ActionSemanticV1,
    pub display_text: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LegalActionCandidateV1 {
    pub record: LegalActionV1,
    pub surface_action: SurfaceAction,
}

/// Shared ordered action core used by both the wire-facing policy surface and
/// the in-process fast actor.  It deliberately contains no transport index,
/// stable id, display text, observation, or serialization concern.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CoreSurfaceActionCandidateV1 {
    pub(crate) semantic: ActionSemanticV1,
    pub(crate) surface_action: SurfaceAction,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegalActionV5 {
    pub schema_version: u32,
    pub selected_index: u32,
    pub stable_id: String,
    pub semantic: ActionSemanticV1,
    pub display_text: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PolicyLegalActionCandidateV5 {
    pub record: LegalActionV5,
    pub policy_action: PolicyActionV5,
}

/// Policy-v5 action semantics and executable action in their single canonical
/// order, before any wire record or stable id is materialized.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CorePolicyActionCandidateV1 {
    pub(crate) semantic: ActionSemanticV1,
    pub(crate) policy_action: PolicyActionV5,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibrarySetupV1 {
    pub setup_name: String,
    pub shuffle_algorithm: String,
    pub opening_hand_policy: String,
    pub env_seed: u64,
    pub deck_hashes: [u64; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalOutcomeV1 {
    P0Win,
    P1Win,
    Draw,
    Truncated,
    Halted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalClassificationV1 {
    Natural,
    Truncated,
    Halted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalSafeCodeV2 {
    NaturalGameOver,
    DecisionCap,
    FailClosed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "record_type", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)]
pub enum EpisodeRecordV1 {
    Header {
        schema_version: u32,
        diagnostic_state_hash_algorithm: String,
        stream_safety: String,
        kernel_version: String,
        surface_version: u32,
        policy_surface_version: u32,
        environment_hash_algorithm: String,
        card_db_hash: u64,
        matchup: String,
        episode_id: u64,
        game_id: String,
        env_seed: u64,
        policy_seed: u64,
        deck_identifiers: [String; 2],
        library_setup: LibrarySetupV1,
    },
    Decision {
        schema_version: u32,
        episode_id: u64,
        step: u64,
        physical_decision_id: u64,
        substep_index: u32,
        substep_count: u32,
        acting_player: PlayerSeatV1,
        observation: Box<ObservationV5>,
        observation_projection_hash: u64,
        diagnostic_state_hash: u64,
        environment_hash: u64,
        legal_actions: Vec<LegalActionV5>,
        selected_index: u32,
        selected_action_id: String,
        reward: [i32; 2],
    },
    Terminal {
        schema_version: u32,
        episode_id: u64,
        terminal_outcome: TerminalOutcomeV1,
        terminal_classification: TerminalClassificationV1,
        winner: Option<PlayerSeatV1>,
        terminal_reward: [i32; 2],
        terminal_reason: String,
        policy_step_count: u64,
        physical_decision_count: u64,
        diagnostic_state_hash: u64,
        environment_hash: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "record_type", rename_all = "snake_case")]
pub enum PolicyEpisodeRecordV2 {
    Header {
        schema_version: u32,
        stream_safety: String,
        kernel_version: String,
        surface_version: u32,
        policy_surface_version: u32,
        card_db_hash: u64,
        matchup: String,
        episode_id: u64,
        episode_key: String,
        deck_identifiers: [String; 2],
    },
    Decision {
        schema_version: u32,
        episode_id: u64,
        step: u64,
        physical_decision_id: u64,
        substep_index: u32,
        substep_count: u32,
        acting_player: PlayerSeatV1,
        observation: Box<ObservationV5>,
        legal_actions: Vec<LegalActionV5>,
        selected_index: u32,
        selected_action_id: String,
        reward: [i32; 2],
    },
    Terminal {
        schema_version: u32,
        episode_id: u64,
        terminal_outcome: TerminalOutcomeV1,
        terminal_classification: TerminalClassificationV1,
        terminal_code: TerminalSafeCodeV2,
        winner: Option<PlayerSeatV1>,
        terminal_reward: [i32; 2],
        policy_step_count: u64,
        physical_decision_count: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodeTerminalSummaryV1 {
    pub episode_id: u64,
    pub outcome: TerminalOutcomeV1,
    pub classification: TerminalClassificationV1,
    pub winner: Option<PlayerSeatV1>,
    pub terminal_reward: [i32; 2],
    pub terminal_reason: String,
    pub policy_step_count: u64,
    pub physical_decision_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpisodeRunV1 {
    pub audit_records: Vec<EpisodeRecordV1>,
    pub policy_records: Vec<PolicyEpisodeRecordV2>,
    pub terminal: EpisodeTerminalSummaryV1,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedManifestV1 {
    pub base_seed: u64,
    pub derivation: String,
    pub episode_ids: Vec<u64>,
    pub env_seeds: Vec<u64>,
    pub policy_seeds: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputFilesV1 {
    pub policy_episode_jsonl: String,
    pub audit_episode_jsonl: String,
    pub manifest_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeckManifestV1 {
    pub deck_identifiers: [String; 2],
    pub deck_hashes: [u64; 2],
    pub card_count: usize,
    pub provenance: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GitDirtyFlagV1 {
    Clean,
    Dirty,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GitMetadataV1 {
    pub commit: String,
    pub dirty: GitDirtyFlagV1,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunAggregateV1 {
    pub p0_wins: u64,
    pub p1_wins: u64,
    pub draws: u64,
    pub truncated: u64,
    pub halted: u64,
    pub total_policy_steps: u64,
    pub total_physical_decisions: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamManifestV1 {
    pub filename: String,
    pub policy_safe: bool,
    pub contains_hidden_state_diagnostics: bool,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VariableMetadataV1 {
    pub out_dir: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunManifestV1 {
    pub schema_version: u32,
    pub diagnostic_state_hash_algorithm: String,
    pub kernel_version: String,
    pub surface_version: u32,
    pub policy_surface_version: u32,
    pub card_db_hash: u64,
    pub matchup: String,
    pub game_count: u64,
    pub max_physical_decisions: u64,
    pub max_policy_steps: u64,
    pub cli_args: Vec<String>,
    pub seed: SeedManifestV1,
    pub output_files: OutputFilesV1,
    pub streams: Vec<StreamManifestV1>,
    pub deck: DeckManifestV1,
    pub git: GitMetadataV1,
    pub aggregate: RunAggregateV1,
    pub variable_metadata: VariableMetadataV1,
}

pub fn burn_deck_ids() -> Vec<u16> {
    runtime_deck_by_id("Burn")
        .expect("Burn is frozen in the runtime deck catalog")
        .card_ids
        .to_vec()
}

pub fn rally_deck_ids() -> Vec<u16> {
    runtime_deck_by_id("Rally")
        .expect("Rally is frozen in the runtime deck catalog")
        .card_ids
        .to_vec()
}

pub fn shuffled(ids: &[u16], rng: &mut SplitMix64) -> Vec<u16> {
    let mut v = ids.to_vec();
    for i in (1..v.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
    v
}

pub fn build_deck_pair_state(
    seed: u64,
    p0_deck: &[u16],
    p1_deck: &[u16],
) -> std::result::Result<GameState, DeckPreflightError> {
    // Thin wrapper over the starting-player-aware core below, with the exact
    // pre-existing literal (`PlayerId::P0`) supplied structurally: this
    // function's own body and behavior are unchanged.
    build_deck_pair_state_with_starting_player_v1(seed, p0_deck, p1_deck, PlayerId::P0)
}

/// Opt-in sibling of [`build_deck_pair_state`] taking an explicit starting
/// player (`P1-METAMORPHIC-AUDIT-DESIGN-V4.md` Section 1.2). The opening
/// seven-card deal below is unconditional and unordered by starting-player
/// status either way: 103.8a's draw-skip is a first-turn *draw step* rule,
/// which only applies later, after the pre-game deal already completed (see
/// Section 1.2's downstream-assumption audit on opening-hand composition).
pub fn build_deck_pair_state_with_starting_player_v1(
    seed: u64,
    p0_deck: &[u16],
    p1_deck: &[u16],
    starting_player: PlayerId,
) -> std::result::Result<GameState, DeckPreflightError> {
    // Both complete decks are admitted before RNG consumption or state
    // construction, so a bad second seat cannot partially shuffle/mutate an
    // environment that callers might otherwise retain.
    preflight_fully_supported_deck(p0_deck)?;
    preflight_fully_supported_deck(p1_deck)?;
    Ok(deal_validated_deck_pair_v1(
        seed,
        [p0_deck, p1_deck],
        starting_player,
    ))
}

/// Shared native shuffle and alternating opening deal. The owning entry
/// point admits both complete decks before calling this function.
pub(crate) fn deal_validated_deck_pair_v1(
    seed: u64,
    [p0_deck, p1_deck]: [&[u16]; 2],
    starting_player: PlayerId,
) -> GameState {
    let mut shuffle_rng = SplitMix64::seed(seed);
    let lib0 = shuffled(p0_deck, &mut shuffle_rng);
    let lib1 = shuffled(p1_deck, &mut shuffle_rng);
    let mut state = GameState::new_from_libraries_with_starting_player_v1(
        &lib0,
        &lib1,
        card_name,
        seed,
        starting_player,
    );
    for _ in 0..7 {
        event::propose_and_commit(&mut state, ProposedEvent::draw(PlayerId::P0));
        event::propose_and_commit(&mut state, ProposedEvent::draw(PlayerId::P1));
    }
    state
}

pub fn build_burn_mirror_state(seed: u64) -> GameState {
    let deck = burn_deck_ids();
    build_deck_pair_state(seed, &deck, &deck)
        .expect("the cataloged Burn deck is fully supported and token-free")
}

/// Typed failure vocabulary of the explicit environment-v2 deck-pair
/// builder: deck admission failures and sealed KDF failures, both
/// propagated verbatim and never collapsed or expected away.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeckPairBuildErrorV2 {
    DeckPreflight(DeckPreflightError),
    EnvironmentRandomization(crate::environment_randomization_v2::EnvironmentRandomizationErrorV2),
}

impl std::fmt::Display for DeckPairBuildErrorV2 {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DeckPairBuildErrorV2::DeckPreflight(error) => {
                write!(formatter, "v2 deck-pair build rejected a deck: {error}")
            }
            DeckPairBuildErrorV2::EnvironmentRandomization(error) => write!(
                formatter,
                "v2 deck-pair build seed derivation failed: {error:?}"
            ),
        }
    }
}

impl std::error::Error for DeckPairBuildErrorV2 {}

/// Explicit environment-v2 sibling of `build_deck_pair_state`. Both complete
/// decks are admitted (P0 first, then P1) before any derivation or
/// construction; the two initial libraries are permuted by the independent
/// `(owner, initial-library-shuffle, 0)` substreams of the full-width pair
/// root, consuming no live ordinal; the state is constructed in the v2
/// randomness representation (exact root retained, both live ordinals zero,
/// no legacy RNG, v6 diagnostic identity); and the same seven alternating
/// event draws as the legacy builder, P0 then P1, fill the hands.
pub fn build_deck_pair_state_environment_v2(
    pair_environment_seed: u64,
    p0_deck: &[u16],
    p1_deck: &[u16],
) -> std::result::Result<GameState, DeckPairBuildErrorV2> {
    // Thin wrapper, same discipline as `build_deck_pair_state` above.
    build_deck_pair_state_environment_v2_with_starting_player_v1(
        pair_environment_seed,
        p0_deck,
        p1_deck,
        PlayerId::P0,
    )
}

/// Opt-in sibling of [`build_deck_pair_state_environment_v2`] taking an
/// explicit starting player. Composes the starting-player authority with the
/// environment-randomization-v2 deck-pair builder (`P1-METAMORPHIC-AUDIT-DESIGN-V4.md`
/// Section 1.2's downstream-assumption audit, first bullet): a P1-first
/// request against an envrand-v2 game no longer silently falls back to
/// P0-first.
pub fn build_deck_pair_state_environment_v2_with_starting_player_v1(
    pair_environment_seed: u64,
    p0_deck: &[u16],
    p1_deck: &[u16],
    starting_player: PlayerId,
) -> std::result::Result<GameState, DeckPairBuildErrorV2> {
    preflight_fully_supported_deck(p0_deck).map_err(DeckPairBuildErrorV2::DeckPreflight)?;
    preflight_fully_supported_deck(p1_deck).map_err(DeckPairBuildErrorV2::DeckPreflight)?;
    build_preflighted_deck_pair_environment_v2(
        pair_environment_seed,
        p0_deck,
        p1_deck,
        starting_player,
    )
}

/// Construction only. Callers must apply their own explicit consumer preflight
/// before calling this helper; it grants no card or observation permission.
pub(crate) fn build_preflighted_deck_pair_environment_v2(
    pair_environment_seed: u64,
    p0_deck: &[u16],
    p1_deck: &[u16],
    starting_player: PlayerId,
) -> std::result::Result<GameState, DeckPairBuildErrorV2> {
    use crate::environment_randomization_v2 as env2;
    let p0_seed = env2::derive_environment_randomization_seed_v2(
        pair_environment_seed,
        env2::PhysicalOwnerV2::P0,
        env2::ShufflePurposeV2::InitialLibraryShuffle,
        0,
    )
    .map_err(DeckPairBuildErrorV2::EnvironmentRandomization)?;
    let p1_seed = env2::derive_environment_randomization_seed_v2(
        pair_environment_seed,
        env2::PhysicalOwnerV2::P1,
        env2::ShufflePurposeV2::InitialLibraryShuffle,
        0,
    )
    .map_err(DeckPairBuildErrorV2::EnvironmentRandomization)?;
    let lib0 = env2::permutation_v2(p0_seed, p0_deck);
    let lib1 = env2::permutation_v2(p1_seed, p1_deck);
    let mut state = GameState::new_from_libraries_environment_v2_with_starting_player_v1(
        &lib0,
        &lib1,
        card_name,
        pair_environment_seed,
        starting_player,
    );
    for _ in 0..7 {
        event::propose_and_commit(&mut state, ProposedEvent::draw(PlayerId::P0));
        event::propose_and_commit(&mut state, ProposedEvent::draw(PlayerId::P1));
    }
    Ok(state)
}

pub fn derive_env_seed(base_seed: u64, episode_id: u64) -> u64 {
    derive_seed(base_seed, episode_id, 0x4556_5f52_4c5f_7631)
}

pub fn derive_policy_seed(base_seed: u64, episode_id: u64) -> u64 {
    derive_seed(base_seed, episode_id, 0x504f_4c49_4359_7631)
}

fn derive_seed(base_seed: u64, episode_id: u64, stream: u64) -> u64 {
    let mut rng =
        SplitMix64::seed(base_seed ^ stream ^ episode_id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    rng.next_u64()
}

pub fn card_name(card_id: u16) -> String {
    let def = &CARD_DEFS[card_id as usize];
    if def.name == crate::self_reflection_v1::ANONYMOUS_BLUEPRINT {
        def.object_name.to_string()
    } else {
        def.name.to_string()
    }
}

fn refuse_unrepresented_twinflame(state: &GameState, accept: bool) -> Result<()> {
    if !accept && crate::twinflame_tyrant_v1::requires_successor(state) {
        return Err(RlContractError(
            "Twinflame damage multiplier requires V38".into(),
        ));
    }
    Ok(())
}
fn refuse_unrepresented_shroud(state: &GameState) -> Result<()> {
    refuse_unrepresented_shroud_in_mode(state, false, false)
}

/// Opts a fresh game into the public shroud contract (Limited schema 5):
/// its policy observations report shroud on permanents and players
/// (`PublicObservationProjectionV5::public_shroud`) instead of refusing it.
/// Every other observation of the game keeps refusing shroud.
pub fn enable_public_shroud_v1(state: &mut GameState) {
    state.public_shroud_v1 = true;
}

/// Each seat's shroud: Solitary Confinement's and True Believer's "You have
/// shroud." Only the eternal catalog has cards that grant it.
fn public_player_shroud_v1(state: &GameState) -> [bool; 2] {
    if !cfg!(feature = "eternal-fixtures") {
        return [false; 2];
    }
    [PlayerId::P0, PlayerId::P1]
        .map(|player| crate::eternal_premodern_p1b_v1::statics::player_has_shroud(state, player))
}

fn public_shroud_v1(state: &GameState) -> Result<PublicShroudV1> {
    let mut permanents = Vec::new();
    for player in &state.players {
        for &id in &player.battlefield {
            if engine::has_effective_keyword(state, id, Keywords::SHROUD) {
                permanents.push(card_ref(state, id)?);
            }
        }
    }
    Ok(PublicShroudV1 {
        permanents,
        players: public_player_shroud_v1(state),
    })
}

/// Schema 5's Ward payments (`PublicObservationProjectionV5::ward_payments`).
/// Each binding is the authenticated one the typed successors use
/// (`validated_ward_observation_targeter` for generic mana,
/// `validated_life_ward_observation_targeter` for life), so the exact
/// targeting stack item is reported rather than inferred. The Ward source is
/// the public source already shown for the trigger: its stack row, or the
/// pending effect's source while its payer answers. Every fact here is
/// public: the stack, its controllers and the printed or granted cost.
fn public_ward_payments_v1(
    state: &GameState,
    projection: &PublicObservationProjectionV2,
) -> Result<Option<PublicWardPaymentsV1>> {
    let bound = |trigger: &StackItem| -> Result<Option<(u32, PlayerSeatV1, PublicWardCostV1)>> {
        let generic = crate::effect::validated_ward_observation_targeter(state, trigger)
            .map_err(RlContractError)?
            .map(|(targeter, amount)| (targeter, PublicWardCostV1::Generic { amount }));
        let bound = match generic {
            Some(bound) => Some(bound),
            None => crate::effect::validated_life_ward_observation_targeter(state, trigger)
                .map_err(RlContractError)?
                .map(|(targeter, amount)| (targeter, PublicWardCostV1::Life { amount })),
        };
        bound
            .map(|(targeter, cost)| {
                let index = state
                    .stack
                    .iter()
                    .position(|live| live.v4.stack_item_id == targeter.v4.stack_item_id)
                    .ok_or_else(|| {
                        RlContractError("Ward targeter lost public stack membership".into())
                    })?;
                let index = u32::try_from(index)
                    .map_err(|_| RlContractError("Ward targeter index exceeds u32".into()))?;
                Ok((index, targeter.controller.into(), cost))
            })
            .transpose()
    };
    let pending_effect = state.engine.pending_effect.as_ref();
    let mut queued = Vec::new();
    for (index, trigger) in state.stack.iter().enumerate() {
        if pending_effect.is_some_and(|pending| {
            pending.resolving_item.v4.stack_item_id == trigger.v4.stack_item_id
        }) {
            continue;
        }
        let Some((targeting_stack_index, payer, cost)) = bound(trigger)? else {
            continue;
        };
        let trigger_stack_index = u32::try_from(index)
            .map_err(|_| RlContractError("Ward trigger index exceeds u32".into()))?;
        let ward_source = projection
            .stack
            .get(index)
            .filter(|row| row.stack_index == trigger_stack_index)
            .ok_or_else(|| RlContractError("Ward trigger has no public stack row".into()))?
            .source
            .clone();
        queued.push(PublicQueuedWardPaymentV1 {
            trigger_stack_index,
            payment: PublicWardPaymentV1 {
                ward_source,
                targeting_stack_index,
                payer,
                cost,
            },
        });
    }
    let mut pending = None;
    if let Some(continuation) = pending_effect {
        if matches!(
            continuation.choice.as_ref(),
            Some(crate::effect::PendingEffectChoice::ChooseBoolean {
                purpose: crate::effect::EffectBooleanChoicePurpose::CounterUnlessPaysGeneric { .. }
                    | crate::effect::EffectBooleanChoicePurpose::CounterUnlessPaysLife { .. },
                ..
            })
        ) {
            let (targeting_stack_index, payer, cost) = bound(&continuation.resolving_item)?
                .ok_or_else(|| {
                    RlContractError("pending Ward payment has no live bound targeter".into())
                })?;
            let ward_source = projection
                .engine_context
                .pending_effect
                .as_ref()
                .and_then(|pending| pending.source.clone())
                .ok_or_else(|| {
                    RlContractError("pending Ward payment has no public source".into())
                })?;
            pending = Some(PublicWardPaymentV1 {
                ward_source,
                targeting_stack_index,
                payer,
                cost,
            });
        }
    }
    Ok((pending.is_some() || !queued.is_empty())
        .then_some(PublicWardPaymentsV1 { pending, queued }))
}

/// Wave S1k's Meddling Mage names, in public battlefield order.
fn public_meddling_mage_names_v1(state: &GameState) -> Result<Vec<PublicMeddlingMageNameV1>> {
    crate::eternal_sideboard_s1b_v1::applying_mage_names(state)
        .into_iter()
        .map(|(mage, name)| {
            Ok(PublicMeddlingMageNameV1 {
                source: card_ref(state, mage)?,
                name: name.to_owned(),
            })
        })
        .collect()
}

/// Live Layer-3 color-word replacements on battlefield permanents and stack
/// spells (Alter Reality, schema 5 and registered Premodern ordered profile):
/// seat 0's battlefield, seat 1's battlefield, then stack spells bottom to top;
/// each object's changes in timestamp order.
fn public_text_color_changes_v1(state: &GameState) -> Result<Vec<PublicTextColorChangeV1>> {
    if state.text_color_changes_v1.is_none() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut push_for = |id: ObjectId| -> Result<()> {
        let entries = crate::text_color_change_v1::live_changes_for_object(state, id);
        if entries.is_empty() {
            return Ok(());
        }
        let object = card_ref(state, id)?;
        for (from, to) in entries {
            out.push(PublicTextColorChangeV1 {
                object: object.clone(),
                from,
                to,
            });
        }
        Ok(())
    };
    for player in &state.players {
        for &id in &player.battlefield {
            push_for(id)?;
        }
    }
    for item in &state.stack {
        if item.kind == StackItemKind::Spell {
            push_for(item.source)?;
        }
    }
    if let Some(pending) = state.engine.pending_effect.as_ref() {
        if pending.resolving_item.kind == StackItemKind::Spell
            && !state.stack.iter().any(|item| {
                item.kind == StackItemKind::Spell && item.source == pending.resolving_item.source
            })
        {
            push_for(pending.resolving_item.source)?;
        }
    }
    Ok(out)
}

fn public_attack_count_v1(state: &GameState) -> Option<u32> {
    if state.creatures_attacked_this_turn_v1() == 0 {
        None
    } else {
        Some(state.creatures_attacked_this_turn_v1())
    }
}

/// `public_shroud` is true only while building the schema 5 policy
/// observation (`ObservationTextModeV2::PublicShroudV5Artifact`), which
/// represents shroud. Every other observation refuses a permanent's or a
/// player's shroud.
fn refuse_unrepresented_shroud_in_mode(
    state: &GameState,
    accept_akroma: bool,
    public_shroud: bool,
) -> Result<()> {
    if crate::doubling_season_v48::requires_successor(state) {
        return Err(RlContractError(
            "effect token and counter replacement requires a distinct safe producer".into(),
        ));
    }
    if accept_akroma {
        crate::controlled_creature_grants_v1::validate_color_history(state)
            .map_err(RlContractError)?;
    } else {
        crate::controlled_creature_grants_v1::require_legacy_consumer_supported(state)
            .map_err(RlContractError)?;
    }
    if public_shroud {
        return Ok(());
    }
    if state.objects.iter().any(|(id, object)| {
        object.zone == Zone::Battlefield
            && engine::has_effective_keyword(state, id, Keywords::SHROUD)
    }) {
        return Err(RlContractError(
            "shroud requires an explicit public keyword representation".into(),
        ));
    }
    if public_player_shroud_v1(state).contains(&true) {
        return Err(RlContractError(
            "player shroud requires an explicit public representation".into(),
        ));
    }
    Ok(())
}

pub fn observe_v1(
    state: &GameState,
    acting_player: PlayerId,
    step_index: u64,
) -> Result<ObservationV1> {
    if crate::eternal_opening_v1::requires_successor(state) {
        return Err(RlContractError(
            "Eternal opening actions require their consumer successor".into(),
        ));
    }
    if crate::eternal_sideboard_s1b_v1::meddling_mage_entry::requires_successor(state) {
        return Err(RlContractError(
            "Meddling Mage named entry requires its consumer successor".into(),
        ));
    }
    if crate::text_color_change_v1::requires_successor(state) {
        return Err(RlContractError(
            "text color-word replacement requires its consumer successor".into(),
        ));
    }
    crate::full_text_v1::refuse_legacy(state).map_err(RlContractError)?;
    crate::continuous_characteristics_v1::refuse_land_override_consumer(state, acting_player)
        .map_err(RlContractError)?;
    crate::graveyard_return_public_v61::require_legacy_visible(state, Some(acting_player))
        .map_err(RlContractError)?;
    refuse_chosen_type_mana_v60(state)?;
    crate::fiend_artisan_receipts_v1::refuse_legacy(state).map_err(RlContractError)?;
    crate::effect::require_no_copied_token_abilities_v1(state).map_err(RlContractError)?;
    crate::engine::time_stop_v1::refuse_legacy(state).map_err(RlContractError)?;
    crate::effect::genesis_wave_v1::refuse_legacy(state, Some(acting_player))
        .map_err(RlContractError)?;
    crate::effect::thousand_year_storm_v1::refuse_legacy(state).map_err(RlContractError)?;
    crate::effect::curator_v1::refuse_legacy(state).map_err(RlContractError)?;
    crate::effect::loot_v1::refuse_legacy(state).map_err(RlContractError)?;
    crate::bloodthirsty_conqueror_v49::require_legacy_visible(state, Some(acting_player))
        .map_err(RlContractError)?;
    crate::elenda_public_v52::require_legacy_visible(state, Some(acting_player))
        .map_err(RlContractError)?;
    crate::ravenous_amulet_v1::require_legacy_consumer(state, Some(acting_player))
        .map_err(RlContractError)?;
    crate::fake_your_own_death_v50::public_v50::require_legacy_visible(state, Some(acting_player))?;
    crate::doubling_season_v48::require_legacy_visible(state, acting_player)
        .map_err(RlContractError)?;

    crate::engine::mandatory_cast_cost_v1::require_legacy_supported(state, Some(acting_player))
        .map_err(RlContractError)?;
    crate::fiendish_panda_v1::require_legacy_supported(state, Some(acting_player))
        .map_err(RlContractError)?;
    crate::high_society_hunter_v1::require_legacy_supported(state, Some(acting_player))
        .map_err(RlContractError)?;
    crate::effect::liliana_dreadhorde_v1::require_legacy(state, Some(acting_player))
        .map_err(RlContractError)?;
    crate::engine::muldrotha_v1::require_legacy(state, Some(acting_player))
        .map_err(RlContractError)?;
    crate::engine::tinybones_v72::require_legacy(state, Some(acting_player))
        .map_err(RlContractError)?;
    crate::effect::chandra_flameshaper_v1::require_legacy(state, Some(acting_player))
        .map_err(RlContractError)?;
    crate::effect::kaito_cunning_v75::require_legacy(state, Some(acting_player))
        .map_err(RlContractError)?;
    crate::effect::vivien_reid_v1::require_legacy(state, Some(acting_player))
        .map_err(RlContractError)?;
    crate::game_outcome_protection_v1::require_legacy_consumer_supported(
        state,
        Some(acting_player),
    )
    .map_err(RlContractError)?;
    refuse_unrepresented_shroud(state)?;
    crate::faebloom_trick_v43::require_legacy_supported(state, Some(acting_player))
        .map_err(RlContractError)?;
    refuse_unrepresented_twinflame(state, false)?;
    if crate::inspiration_observation_v1::requires_successor(state) {
        return Err(RlContractError(
            "Inspiration requires V37 exact choice transport".into(),
        ));
    }
    if crate::heraldic_banner_v1::requires_successor(state) {
        return Err(RlContractError(
            "Banner requires selected V36 transport".into(),
        ));
    }
    crate::extra_turn_v1::validate(state).map_err(RlContractError)?;
    if state.extra_turn_v1.is_some() {
        return Err(RlContractError(
            "extra turns require their selected public/Human successor".into(),
        ));
    }
    crate::effect::validate_legacy_ward_observation(state).map_err(RlContractError)?;
    crate::effect::temporary_control_v1::refuse_legacy_observation(state)
        .map_err(RlContractError)?;
    let projection = PublicObservationProjectionV1 {
        turn: state.turn,
        phase: state.step.into(),
        active_player: state.active_player.into(),
        priority_player: state.priority_player.into(),
        life_totals: [state.players[0].life, state.players[1].life],
        mana_pools: [state.players[0].mana_pool, state.players[1].mana_pool],
        hand_counts: [state.players[0].hand.len(), state.players[1].hand.len()],
        library_counts: [
            state.players[0].library.len(),
            state.players[1].library.len(),
        ],
        player_status: [
            player_status_v1(&state.players[0]),
            player_status_v1(&state.players[1]),
        ],
        battlefield: [
            public_cards(state, &state.players[0].battlefield)?,
            public_cards(state, &state.players[1].battlefield)?,
        ],
        graveyards: [
            public_cards(state, &state.players[0].graveyard)?,
            public_cards(state, &state.players[1].graveyard)?,
        ],
        exile: public_cards(state, &state.exile)?,
        stack: stack_public_v1(state)?,
    };
    let own_hand = state.players[acting_player.index()]
        .hand
        .iter()
        .map(|&id| {
            private_card(
                state,
                id,
                ObservationTextModeV2::FullArtifact,
                LimitedAppendixV1::Legacy,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let mut obs = ObservationV1 {
        schema_version: OBSERVATION_SCHEMA_VERSION_V1,
        kernel_version: KERNEL_VERSION.to_string(),
        surface_version: H2_PREDICATE_VERSION,
        card_db_hash: KERNEL_CARDDB_HASH,
        acting_player: acting_player.into(),
        step_index,
        projection,
        own_hand,
        visible_projection_hash: 0,
    };
    obs.visible_projection_hash = visible_projection_hash(&obs)?;
    Ok(obs)
}

pub fn observe_v2(
    state: &GameState,
    surface: &crate::surface_v2::HarnessSurfaceV2,
    acting_player: PlayerId,
    step_index: u64,
) -> Result<ObservationV2> {
    crate::elenda_public_v52::require_legacy_visible(state, Some(acting_player))
        .map_err(RlContractError)?;
    crate::effect::validate_legacy_ward_observation(state).map_err(RlContractError)?;
    crate::effect::temporary_control_v1::refuse_legacy_observation(state)
        .map_err(RlContractError)?;
    let mut observation = build_observation_v2(
        state,
        surface,
        acting_player,
        step_index,
        ObservationTextModeV2::FullArtifact,
    )?;
    observation.visible_projection_hash = visible_projection_hash_v2(&observation)?;
    Ok(observation)
}

/// Numeric observation for the explicit native ordered-graveyard profile.
/// Ordinary V2 only supplies stable common facts after its other guards run.
pub fn observe_premodern_ordered_v1(
    state: &GameState,
    surface: &crate::surface_v2::HarnessSurfaceV2,
    viewer: PlayerId,
    step_index: u64,
) -> Result<crate::premodern_ordered_public_v1::NumericObservationV1> {
    use crate::premodern_ordered_public_v1::{
        observe, NumericObservationV1, NumericStableSceneV1, NUMERIC_SCHEMA_V1,
    };

    let ordered = observe(state, viewer).map_err(RlContractError)?;
    let stable = if ordered.full_text.is_some() {
        crate::elenda_public_v52::require_legacy_visible(state, Some(viewer))
            .map_err(RlContractError)?;
        crate::effect::validate_legacy_ward_observation(state).map_err(RlContractError)?;
        crate::effect::temporary_control_v1::refuse_legacy_observation(state)
            .map_err(RlContractError)?;
        let common = build_observation_v2(
            state,
            surface,
            viewer,
            step_index,
            ObservationTextModeV2::PremodernOrderedV1Artifact,
        )?;
        Some(NumericStableSceneV1 {
            projection: common.projection,
            own_hand: common.own_hand,
            known_library_cards: common.known_library_cards,
            known_hand_cards: common.known_hand_cards,
            known_face_down_cards: common.known_face_down_cards,
        })
    } else {
        None
    };
    Ok(NumericObservationV1 {
        schema: NUMERIC_SCHEMA_V1,
        step_index,
        ordered,
        stable,
    })
}

/// Numeric observation for the registered Premodern ordered-graveyard profile.
/// Its stable scene carries the schema 5 public projection (Foundations combat,
/// London mulligans, public shroud, and Meddling Mage names) alongside the
/// ordered-graveyard and full-text facts.
pub fn observe_premodern_ordered_registered_v1(
    state: &GameState,
    surface: &crate::surface_v2::HarnessSurfaceV2,
    viewer: PlayerId,
    step_index: u64,
) -> Result<crate::premodern_ordered_public_v1::NumericRegisteredObservationV1> {
    use crate::premodern_ordered_public_v1::{
        observe, NumericRegisteredObservationV1, NumericRegisteredStableSceneV1,
        NUMERIC_REGISTERED_SCHEMA_V1,
    };

    if !state.public_shroud_v1 {
        return Err(RlContractError(
            "Premodern registered ordered observation requires the public shroud profile".into(),
        ));
    }
    let ordered = observe(state, viewer).map_err(RlContractError)?;
    let stable = if ordered.full_text.is_some() {
        crate::wildwood_capture_v1::refuse_legacy(state)?;
        crate::elenda_public_v52::require_legacy_visible(state, Some(viewer))
            .map_err(RlContractError)?;
        crate::effect::validate_legacy_ward_observation(state).map_err(RlContractError)?;
        crate::effect::temporary_control_v1::refuse_legacy_observation(state)
            .map_err(RlContractError)?;
        if state
            .engine
            .pending_cast
            .as_ref()
            .is_some_and(|pending| pending.source_contract.cast_method == CastMethodV4::Escape)
        {
            return Err(RlContractError(
                "policy schema v5 cannot represent a staged Escape graveyard-exile prefix; a versioned object-cost successor is required"
                    .to_string(),
            ));
        }
        let text_mode = ObservationTextModeV2::PremodernOrderedRegisteredV1Artifact;
        let common = build_observation_v2(state, surface, viewer, step_index, text_mode)?;
        let projection = PublicObservationProjectionV5 {
            poison_counters: public_poison_counters_v1(state),
            ninja_emblems: crate::standard_cards_v1::ninja_emblems(state),
            poison_prevention: {
                let flags = [
                    state.players[0].poison_prevention_v1.0,
                    state.players[1].poison_prevention_v1.0,
                ];
                flags.iter().any(|x| *x).then_some(flags)
            },
            creatures_attacked_this_turn: public_attack_count_v1(state),
            restricted_mana: public_restricted_mana_v1(
                state,
                text_mode,
                LimitedAppendixV1::Legacy,
            )?,
            surface: common.projection,
            policy_surface_context: PolicySurfaceContextV5 {
                current_stage: PolicySurfaceStageV5::Surface,
                private_combat_selection: None,
            },
            london_mulligans: public_london_mulligans_v1(state),
            foundations_combat: public_foundations_combat_v1(state)?,
            public_shroud: text_mode
                .accepts_public_shroud()
                .then(|| public_shroud_v1(state))
                .transpose()?,
            copy_entry: pending_copy_entry_v1(state, viewer),
            meddling_mage_names: text_mode
                .accepts_public_shroud()
                .then(|| public_meddling_mage_names_v1(state))
                .transpose()?
                .filter(|names| !names.is_empty()),
            text_color_changes: text_mode
                .accepts_public_shroud()
                .then(|| public_text_color_changes_v1(state))
                .transpose()?
                .filter(|changes| !changes.is_empty()),
            // This observation keeps refusing a game with extra turns, the
            // Ward states the legacy check cannot bind, and a staged Escape.
            turn_schedule: None,
            ward_payments: None,
            staged_escape: None,
        };
        Some(NumericRegisteredStableSceneV1 {
            projection,
            own_hand: common.own_hand,
            known_library_cards: common.known_library_cards,
            known_hand_cards: common.known_hand_cards,
            known_face_down_cards: common.known_face_down_cards,
        })
    } else {
        None
    };
    Ok(NumericRegisteredObservationV1 {
        schema: NUMERIC_REGISTERED_SCHEMA_V1,
        step_index,
        ordered,
        stable,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObservationTextModeV2 {
    FullArtifact,
    /// Stable common facts consumed by the ordered Premodern envelope only.
    PremodernOrderedV1Artifact,
    /// Union of `PublicShroudV5Artifact` and `PremodernOrderedV1Artifact` for
    /// the registered Premodern ordered-graveyard profile only.
    PremodernOrderedRegisteredV1Artifact,
    /// `FullArtifact` for a game under the public shroud contract (Limited
    /// schema 5): shroud on permanents and players is reported instead of
    /// refused. Only `observe_policy_v5` selects it.
    PublicShroudV5Artifact,
    // Private construction mode. Only the distinct V51 DTO publishes this
    // storage, together with its mandatory exact battlefield card roster.
    RavenousV51Artifact,
    FlatForbiddenElided,
    PreparedV57Artifact,
    NextFiveV59Artifact,
    GraveyardReturnV61Artifact,
    CallV62Artifact,
    EndTurnV68Artifact,
    GenesisWaveV69Artifact,
    VivienV70Artifact,
    MuldrothaV71Artifact,
    TinybonesV72Artifact,
    LilianaV73Artifact,
    ChandraV74Artifact,
    KaitoV75Artifact,
}

impl ObservationTextModeV2 {
    fn accepts_public_shroud(self) -> bool {
        matches!(
            self,
            Self::PublicShroudV5Artifact | Self::PremodernOrderedRegisteredV1Artifact
        )
    }

    fn accepts_ordered_full_text(self) -> bool {
        matches!(
            self,
            Self::PremodernOrderedV1Artifact | Self::PremodernOrderedRegisteredV1Artifact
        )
    }

    fn complete_source_scope(self) -> Option<CommonProjectionScopeV42> {
        match self {
            Self::PreparedV57Artifact => Some(CommonProjectionScopeV42::PreparedV57),
            Self::NextFiveV59Artifact => Some(CommonProjectionScopeV42::NextFiveV59),
            Self::GraveyardReturnV61Artifact => Some(CommonProjectionScopeV42::GraveyardReturnV61),
            Self::CallV62Artifact => Some(CommonProjectionScopeV42::CallV62),
            Self::EndTurnV68Artifact => Some(CommonProjectionScopeV42::EndTurnV68),
            Self::VivienV70Artifact => Some(CommonProjectionScopeV42::VivienV70),
            Self::MuldrothaV71Artifact => Some(CommonProjectionScopeV42::MuldrothaV71),
            Self::TinybonesV72Artifact => Some(CommonProjectionScopeV42::TinybonesV72),
            Self::LilianaV73Artifact => Some(CommonProjectionScopeV42::LilianaV73),
            Self::ChandraV74Artifact => Some(CommonProjectionScopeV42::ChandraV74),
            Self::KaitoV75Artifact => Some(CommonProjectionScopeV42::KaitoV75),
            Self::GenesisWaveV69Artifact => Some(CommonProjectionScopeV42::GenesisWaveV69),
            _ => None,
        }
    }

    fn kernel_version(self) -> String {
        match self {
            Self::FullArtifact
            | Self::PremodernOrderedV1Artifact
            | Self::PremodernOrderedRegisteredV1Artifact
            | Self::PublicShroudV5Artifact
            | Self::RavenousV51Artifact
            | Self::PreparedV57Artifact
            | Self::NextFiveV59Artifact
            | Self::GraveyardReturnV61Artifact
            | ObservationTextModeV2::CallV62Artifact
            | ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact => KERNEL_VERSION.to_string(),
            Self::FlatForbiddenElided => String::new(),
        }
    }

    fn card_name(self, card_id: u16) -> String {
        match self {
            Self::FullArtifact
            | Self::PremodernOrderedV1Artifact
            | Self::PremodernOrderedRegisteredV1Artifact
            | Self::PublicShroudV5Artifact
            | Self::RavenousV51Artifact
            | Self::PreparedV57Artifact
            | Self::NextFiveV59Artifact
            | Self::GraveyardReturnV61Artifact
            | ObservationTextModeV2::CallV62Artifact
            | ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact => card_name(card_id),
            Self::FlatForbiddenElided => String::new(),
        }
    }
}

fn build_observation_v2(
    state: &GameState,
    surface: &crate::surface_v2::HarnessSurfaceV2,
    acting_player: PlayerId,
    step_index: u64,
    text_mode: ObservationTextModeV2,
) -> Result<ObservationV2> {
    build_observation_common_v2(
        state,
        surface,
        acting_player,
        step_index,
        text_mode,
        (
            false, false, false, false, false, false, false, false, false, false, false, false,
            false, false, false,
        ),
    )
}

// Existing ordered capability tuples retain their exact positions and widths.
type FamilyCapabilitiesV40 = (
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
);
type FamilyCapabilitiesWithFishingV40 = (FamilyCapabilitiesV40, bool);
type AcceptedPlanesV48 = (bool, bool, bool, bool, bool, bool, bool, bool);
type AcceptedPlanesV49 = (AcceptedPlanesV48, bool);
type HistoricalSourcesV47 = (bool, bool, bool, bool);

fn build_observation_common_v2(
    state: &GameState,
    surface: &crate::surface_v2::HarnessSurfaceV2,
    acting_player: PlayerId,
    step_index: u64,
    text_mode: ObservationTextModeV2,
    capabilities: FamilyCapabilitiesV40,
) -> Result<ObservationV2> {
    build_observation_common_v2_fishing_v39(
        state,
        surface,
        acting_player,
        step_index,
        text_mode,
        (capabilities, false),
        false,
    )
}

fn build_observation_common_v2_fishing_v39(
    state: &GameState,
    surface: &crate::surface_v2::HarnessSurfaceV2,
    acting_player: PlayerId,
    step_index: u64,
    text_mode: ObservationTextModeV2,
    capabilities: FamilyCapabilitiesWithFishingV40,
    accept_akroma: bool,
) -> Result<ObservationV2> {
    build_observation_common_v2_fishing_v39_ajani_v42(
        state,
        surface,
        acting_player,
        step_index,
        text_mode,
        capabilities,
        (
            accept_akroma,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        ),
    )
}

fn build_observation_common_v2_fishing_v39_ajani_v42(
    state: &GameState,
    surface: &crate::surface_v2::HarnessSurfaceV2,
    acting_player: PlayerId,
    step_index: u64,
    text_mode: ObservationTextModeV2,
    capabilities: FamilyCapabilitiesWithFishingV40,
    accepted_planes: AcceptedPlanesV48,
) -> Result<ObservationV2> {
    build_observation_common_v2_fishing_v39_conqueror_v49(
        state,
        surface,
        acting_player,
        step_index,
        text_mode,
        capabilities,
        (accepted_planes, false),
    )
}

fn build_observation_common_v2_fishing_v39_conqueror_v49(
    state: &GameState,
    surface: &crate::surface_v2::HarnessSurfaceV2,
    acting_player: PlayerId,
    step_index: u64,
    text_mode: ObservationTextModeV2,
    capabilities: FamilyCapabilitiesWithFishingV40,
    accepted_planes: AcceptedPlanesV49,
) -> Result<ObservationV2> {
    build_observation_common_v2_fishing_v39_conqueror_v49_fake_v50(
        state,
        surface,
        acting_player,
        step_index,
        text_mode,
        capabilities,
        accepted_planes,
        false,
        None,
        crate::policy_surface_v5::LimitedAppendixV1::Legacy,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_observation_common_v2_fishing_v39_conqueror_v49_fake_v50(
    state: &GameState,
    surface: &crate::surface_v2::HarnessSurfaceV2,
    acting_player: PlayerId,
    step_index: u64,
    text_mode: ObservationTextModeV2,
    capabilities: FamilyCapabilitiesWithFishingV40,
    accepted_planes: AcceptedPlanesV49,
    accept_fake: bool,
    conqueror_proof: Option<&crate::conqueror_public_v49::ValidatedStateV49<'_>>,
    consumer: crate::policy_surface_v5::LimitedAppendixV1,
) -> Result<ObservationV2> {
    let owning_kaito = text_mode == ObservationTextModeV2::KaitoV75Artifact;
    let private_scope = if owning_kaito {
        consumer
    } else {
        LimitedAppendixV1::Legacy
    };
    let chosen_type = owning_kaito && consumer.includes(LimitedAppendixV1::ChosenType);
    if crate::eternal_opening_v1::requires_successor(state) {
        return Err(RlContractError(
            "Eternal opening actions require their consumer successor".into(),
        ));
    }
    // Only the schema 5 policy observation and the registered Premodern
    // ordered profile represent Meddling Mage's names (`meddling_mage_names`,
    // wave S1k). They never read a pending entry's saved world or answers, and
    // expose only the pending public copy menu or the viewer's own options.
    let mage_refused = if text_mode.accepts_public_shroud() {
        crate::eternal_sideboard_s1b_v1::meddling_mage_entry::requires_copy_successor(state)
    } else if matches!(text_mode, ObservationTextModeV2::FlatForbiddenElided) {
        crate::copy_entry_v1::flat_requires_successor(state)
    } else {
        crate::eternal_sideboard_s1b_v1::meddling_mage_entry::requires_successor(state)
    };
    if mage_refused {
        return Err(RlContractError(
            "Meddling Mage named entry requires its consumer successor".into(),
        ));
    }
    if !text_mode.accepts_public_shroud() && crate::text_color_change_v1::requires_successor(state)
    {
        return Err(RlContractError(
            "text color-word replacement requires its consumer successor".into(),
        ));
    }
    if !text_mode.accepts_ordered_full_text() {
        crate::full_text_v1::refuse_legacy(state).map_err(RlContractError)?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::NextFiveV59Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::snack_wide_life_v59::require_legacy(state).map_err(RlContractError)?;
    }
    if let Some(proof) = conqueror_proof {
        proof.require_state(state)?;
    }
    let allowed_moon = (private_scope.includes(LimitedAppendixV1::Moon))
        .then(crate::moon_public_v1::selected_id)
        .transpose()
        .map_err(RlContractError)?;
    crate::continuous_characteristics_v1::require_land_override_scope(
        state,
        acting_player,
        allowed_moon,
    )
    .map_err(RlContractError)?;
    if !chosen_type {
        refuse_chosen_type_mana_v60(state)?;
    }
    validate_copy_prefix_for_mode_v1(state, text_mode, private_scope)?;
    if !matches!(
        text_mode,
        ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::engine::time_stop_v1::refuse_legacy(state).map_err(RlContractError)?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::effect::genesis_wave_v1::refuse_legacy(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if text_mode != ObservationTextModeV2::KaitoV75Artifact
        || !private_scope.includes(LimitedAppendixV1::ThousandYearStorm)
    {
        crate::effect::thousand_year_storm_v1::refuse_legacy(state).map_err(RlContractError)?;
    }
    if text_mode != ObservationTextModeV2::KaitoV75Artifact
        || !private_scope.includes(LimitedAppendixV1::Curator)
    {
        crate::effect::curator_v1::refuse_legacy(state).map_err(RlContractError)?;
    }
    if text_mode != ObservationTextModeV2::KaitoV75Artifact
        || !private_scope.includes(LimitedAppendixV1::Loot)
    {
        crate::effect::loot_v1::refuse_legacy(state).map_err(RlContractError)?;
    }

    if !matches!(
        text_mode,
        ObservationTextModeV2::CallV62Artifact
            | ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::graveyard_return_public_v61::require_call_legacy_visible_v62(
            state,
            Some(acting_player),
        )
        .map_err(RlContractError)?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::GraveyardReturnV61Artifact
            | ObservationTextModeV2::CallV62Artifact
            | ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::graveyard_return_public_v61::require_legacy_visible(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::NextFiveV59Artifact
            | ObservationTextModeV2::GraveyardReturnV61Artifact
            | ObservationTextModeV2::CallV62Artifact
            | ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::next_five_public_v59::require_legacy_visible(state, Some(acting_player))
            .map_err(RlContractError)?;
    }

    if !matches!(
        text_mode,
        ObservationTextModeV2::RavenousV51Artifact
            | ObservationTextModeV2::PreparedV57Artifact
            | ObservationTextModeV2::NextFiveV59Artifact
            | ObservationTextModeV2::GraveyardReturnV61Artifact
            | ObservationTextModeV2::CallV62Artifact
            | ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::ravenous_amulet_v1::require_legacy_consumer(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if accept_fake {
        crate::fake_your_own_death_v50::public_v50::capture(state)?;
    } else {
        crate::fake_your_own_death_v50::public_v50::require_legacy_visible(
            state,
            Some(acting_player),
        )?;
    }
    let (accepted_planes, accept_conqueror) = accepted_planes;
    if accept_conqueror {
        crate::conqueror_public_v49::validate_with_proof(state, conqueror_proof)?;
    } else {
        crate::bloodthirsty_conqueror_v49::require_legacy_visible(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    let (
        accept_akroma,
        accept_ajani,
        accept_faebloom,
        accept_divine,
        accept_hunter,
        accept_eaten,
        accept_panda,
        accept_season,
    ) = accepted_planes;
    if accept_season {
        crate::doubling_season_v48::validate_token_journals(state).map_err(RlContractError)?;
    } else {
        crate::doubling_season_v48::require_legacy_visible(state, acting_player)
            .map_err(RlContractError)?;
    }
    if accept_panda {
        crate::fiendish_panda_v1::custody::validate(state).map_err(RlContractError)?;
    } else {
        crate::fiendish_panda_v1::require_legacy_supported(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if accept_eaten {
        crate::eaten_public_v46::validate_state(state).map_err(RlContractError)?;
    } else {
        crate::engine::mandatory_cast_cost_v1::require_legacy_supported(state, Some(acting_player))
            .map_err(RlContractError)?;
    }

    if accept_hunter {
        crate::high_society_hunter_custody_v45::validate(state).map_err(RlContractError)?;
    } else {
        crate::high_society_hunter_v1::require_legacy_supported(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    let (capabilities, accept_fishing) = capabilities;
    if accept_faebloom {
        crate::faebloom_trick_v43::validate_state(state).map_err(RlContractError)?;
    } else {
        crate::faebloom_trick_v43::require_legacy_supported(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if !accept_faebloom {
        refuse_unrepresented_shroud_in_mode(
            state,
            accept_akroma,
            text_mode.accepts_public_shroud(),
        )?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::effect::liliana_dreadhorde_v1::require_legacy(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::engine::tinybones_v72::require_legacy(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::ChandraV74Artifact | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::effect::chandra_flameshaper_v1::require_legacy(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if text_mode != ObservationTextModeV2::KaitoV75Artifact {
        crate::effect::kaito_cunning_v75::require_legacy(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::engine::muldrotha_v1::require_legacy(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::effect::vivien_reid_v1::require_legacy(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if !accept_akroma {
        crate::game_outcome_protection_v1::require_legacy_consumer_supported(
            state,
            Some(acting_player),
        )
        .map_err(RlContractError)?;
    }
    let (
        accept_cant_block,
        accept_temporary_control,
        accept_extra_turn,
        accept_banishing,
        accept_gourmand,
        accept_garruk,
        accept_crystal,
        accept_arahbo,
        accept_strongbox,
        accept_fiery,
        accept_krenko,
        accept_zul,
        accept_banner,
        accept_inspiration,
        accept_twinflame,
    ) = capabilities;
    if !accept_fishing && crate::fishing_pole_v39::lifecycle::requires_successor(state) {
        return Err(RlContractError(
            "Fishing Pole requires its unadmitted V39 transport".into(),
        ));
    }
    refuse_unrepresented_twinflame(state, accept_twinflame)?;
    if !accept_inspiration && crate::inspiration_observation_v1::requires_successor(state) {
        return Err(RlContractError(
            "Inspiration union and mandatory bounds require V37".into(),
        ));
    }
    if !accept_banner && crate::heraldic_banner_v1::requires_successor(state) {
        return Err(RlContractError(
            "Banner requires selected V36 entry/color transport".into(),
        ));
    }
    if !accept_ajani && crate::ajani_full_v42::lifecycle::requires_successor(state) {
        return Err(RlContractError(
            "full Ajani requires distinct V42 transport".into(),
        ));
    }
    if !accept_krenko && crate::krenko_v1::requires_successor(state) {
        return Err(RlContractError(
            "Krenko requires selected V34 transport".into(),
        ));
    }
    if !accept_zul && crate::zul_ashur_v1::requires_successor(state) {
        return Err(RlContractError(
            "Zul requires selected V35 transport".into(),
        ));
    }
    if !accept_fiery && crate::fiery_annihilation_v1::requires_successor(state) {
        return Err(RlContractError(
            "Fiery requires selected V33 transport".into(),
        ));
    }
    if !accept_strongbox {
        crate::effect::exile_top_choose_v1::require_legacy_consumer_supported(state)
            .map_err(RlContractError)?;
    }
    if !accept_arahbo && crate::arahbo_v1::requires_successor(state) {
        return Err(RlContractError(
            "Arahbo requires V31 public/Human successor".into(),
        ));
    }
    if !accept_garruk && crate::garruks_uprising_v1::requires_successor(state) {
        return Err(RlContractError(
            "Garruk requires V30 public/Human successor".into(),
        ));
    }
    crate::extra_turn_v1::validate(state).map_err(RlContractError)?;
    if !accept_extra_turn && state.extra_turn_v1.is_some() {
        return Err(RlContractError(
            "extra turns require their selected public/Human successor".into(),
        ));
    }
    if accept_temporary_control {
        crate::effect::temporary_control_v1::authority::validate(state).map_err(RlContractError)?;
    } else {
        crate::effect::temporary_control_v1::refuse_legacy_observation(state)
            .map_err(RlContractError)?;
    }
    crate::eternal_cards_v1::owned_draws_v1::portent::refuse_legacy(state)
        .map_err(RlContractError)?;
    crate::eternal_cards_v1::owned_draws_v1::standstill::refuse_legacy(state)
        .map_err(RlContractError)?;
    crate::eternal_cards_v1::owned_draws_v1::bonder::refuse_legacy(state)
        .map_err(RlContractError)?;
    crate::eternal_cards_v1::owned_draws_v1::knowledge::refuse_legacy(state)
        .map_err(RlContractError)?;
    crate::eternal_cards_v1::owned_draws_v1::denial::refuse_legacy(state)
        .map_err(RlContractError)?;
    let ordered_full_text = text_mode.accepts_ordered_full_text();
    if ordered_full_text {
        crate::fixed_source_damage_v3::validate_state(state).map_err(RlContractError)?;
    }
    if !accept_crystal
        && crate::effect::crystal_prevention_v1::requires_successor_with_full_text(
            state,
            ordered_full_text,
        )
    {
        return Err(RlContractError(
            "Crystal requires its selected public/Human successor".into(),
        ));
    }
    if ordered_full_text {
        crate::effect::crystal_prevention_v1::validate_ordered_donated_archive(state)
            .map_err(RlContractError)?;
    }
    let projection = PublicObservationProjectionV2 {
        turn: state.turn,
        phase: state.step.into(),
        active_player: state.active_player.into(),
        priority_player: state.priority_player.into(),
        initiative: state.initiative.map(Into::into),
        life_totals: [state.players[0].life, state.players[1].life],
        mana_pools: [state.players[0].mana_pool, state.players[1].mana_pool],
        hand_counts: [state.players[0].hand.len(), state.players[1].hand.len()],
        library_counts: [
            state.players[0].library.len(),
            state.players[1].library.len(),
        ],
        player_status: [
            player_status_v1(&state.players[0]),
            player_status_v1(&state.players[1]),
        ],
        battlefield: [
            public_cards_v2(state, &state.players[0].battlefield, text_mode)?,
            public_cards_v2(state, &state.players[1].battlefield, text_mode)?,
        ],
        graveyards: [
            public_cards_v2(state, &state.players[0].graveyard, text_mode)?,
            public_cards_v2(state, &state.players[1].graveyard, text_mode)?,
        ],
        exile: public_cards_v2(state, &state.exile, text_mode)?,
        stack: stack_public_conqueror_v49_fake_v50(
            state,
            acting_player,
            accept_fishing,
            (accept_akroma, accept_faebloom, accept_hunter, accept_panda),
            accept_divine,
            accept_conqueror,
            accept_fake,
            text_mode.complete_source_scope(),
            conqueror_proof,
        )?,
        combat: combat_public_v2(state, acting_player)?,
        continuous_effects: continuous_effects_common_v2(
            state,
            acting_player,
            (accept_cant_block, accept_gourmand),
            accept_temporary_control,
            accept_crystal || ordered_full_text,
        )?,
        object_relations: object_relations_public_v4(state, acting_player)?,
        exile_play_permissions: exile_play_permissions_public_v2(state, acting_player)?,
        engine_context: if accept_akroma {
            engine_context_v2_conqueror_inner_v49_fake_v50(
                state,
                acting_player,
                (accept_banishing, accept_inspiration, accept_fishing),
                (true, accept_faebloom, accept_hunter, accept_panda),
                accept_conqueror,
                accept_fake,
                text_mode.complete_source_scope(),
                conqueror_proof,
                private_scope,
            )?
        } else {
            engine_context_v2(
                state,
                acting_player,
                (accept_banishing, accept_inspiration, accept_fishing),
            )?
        },
        surface_context: surface_context_v2(state, surface, acting_player)?,
    };
    let own_hand = state.players[acting_player.index()]
        .hand
        .iter()
        .map(|&id| private_card(state, id, text_mode, private_scope))
        .collect::<Result<Vec<_>>>()?;
    Ok(ObservationV2 {
        schema_version: OBSERVATION_SCHEMA_VERSION,
        kernel_version: text_mode.kernel_version(),
        surface_version: H2_PREDICATE_VERSION,
        card_db_hash: KERNEL_CARDDB_HASH,
        acting_player: acting_player.into(),
        step_index,
        projection,
        own_hand,
        known_library_cards: known_library_cards_v4(
            state,
            acting_player,
            text_mode,
            private_scope,
        )?,
        known_hand_cards: known_hand_cards_v4(state, acting_player, text_mode, private_scope)?,
        known_face_down_cards: known_face_down_cards_v1(state, acting_player, text_mode)?,
        visible_projection_hash: 0,
    })
}

pub fn observe_policy_v5(
    state: &GameState,
    surface: &PolicySurfaceV5,
    acting_player: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep_index: u32,
    substep_count: u32,
) -> Result<ObservationV5> {
    crate::elenda_public_v52::require_legacy_visible(state, Some(acting_player))
        .map_err(RlContractError)?;
    let mut observation = build_policy_observation_v5(PolicyObservationBuildV5 {
        state,
        surface,
        acting_player,
        step_index,
        physical_decision_id,
        substep_index,
        substep_count,
        text_mode: if state.public_shroud_v1 {
            ObservationTextModeV2::PublicShroudV5Artifact
        } else {
            ObservationTextModeV2::FullArtifact
        },
    })?;
    observation.visible_projection_hash = visible_projection_hash_v5(&observation)?;
    Ok(observation)
}

/// Builds the complete model-semantic typed policy observation without
/// serializing it solely to populate the artifact-integrity hash. This is
/// restricted to the flat encoder, which classifies the hash plus human-readable
/// kernel/card-name text as forbidden input and consumes only typed fields
/// before the observation is dropped.
pub(crate) fn observe_policy_v5_unhashed_for_flat_policy(
    state: &GameState,
    surface: &PolicySurfaceV5,
    acting_player: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep_index: u32,
    substep_count: u32,
) -> Result<ObservationV5> {
    crate::elenda_public_v52::require_legacy_visible(state, Some(acting_player))
        .map_err(RlContractError)?;
    build_policy_observation_v5(PolicyObservationBuildV5 {
        state,
        surface,
        acting_player,
        step_index,
        physical_decision_id,
        substep_index,
        substep_count,
        text_mode: ObservationTextModeV2::FlatForbiddenElided,
    })
}

struct PolicyObservationBuildV5<'a> {
    state: &'a GameState,
    surface: &'a PolicySurfaceV5,
    acting_player: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep_index: u32,
    substep_count: u32,
    text_mode: ObservationTextModeV2,
}

fn build_policy_observation_v5(request: PolicyObservationBuildV5<'_>) -> Result<ObservationV5> {
    crate::wildwood_capture_v1::refuse_legacy(request.state)?;
    let PolicyObservationBuildV5 {
        state,
        surface,
        acting_player,
        step_index,
        physical_decision_id,
        substep_index,
        substep_count,
        text_mode,
    } = request;
    let public_contract = text_mode == ObservationTextModeV2::PublicShroudV5Artifact;
    if public_contract {
        // Schema 5 reports every bound Ward payment (`ward_payments`); only
        // the variable-target guard shared with the legacy check applies.
        crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    } else {
        crate::effect::validate_legacy_ward_observation(state).map_err(RlContractError)?;
    }
    crate::effect::temporary_control_v1::refuse_legacy_observation(state)
        .map_err(RlContractError)?;
    #[cfg(test)]
    TEST_POLICY_V5_OBSERVATIONS.with(|calls| calls.set(calls.get().saturating_add(1)));

    if substep_count == 0 || substep_index >= substep_count {
        return Err(RlContractError(format!(
            "invalid physical decision substep {substep_index}/{substep_count}"
        )));
    }
    // Only the public shroud contract (Limited schema 5) represents a staged
    // Escape cast, and only to its caster; every other observation keeps the
    // historical refusal.
    let staged_escape = match state
        .engine
        .pending_cast
        .as_ref()
        .filter(|pending| pending.source_contract.cast_method == CastMethodV4::Escape)
    {
        Some(pending)
            if text_mode == ObservationTextModeV2::PublicShroudV5Artifact
                && pending.controller == acting_player =>
        {
            Some(public_staged_escape_v1(state, pending)?)
        }
        Some(_) => {
            return Err(RlContractError(
                "policy schema v5 cannot represent a staged Escape graveyard-exile prefix; a versioned object-cost successor is required"
                    .to_string(),
            ));
        }
        None => None,
    };
    // V5 wraps the complete V2 projection but does not expose V2's standalone
    // projection hash. Building V2 without hashing avoids serializing the same
    // large projection twice. The public artifact constructor hashes the
    // completed V5 observation once; the flat typed path explicitly skips it.
    let (mut base, policy_surface_context) =
        build_policy_observation_parts(state, surface, acting_player, step_index, text_mode)?;
    let turn_schedule = if text_mode == ObservationTextModeV2::PublicShroudV5Artifact {
        crate::extra_turn_public_v1::schedule(state)?
    } else {
        None
    };
    if turn_schedule.is_some() {
        // Once the schedule exists a goad lasts until its player's next turn
        // begins, whichever turn that is (701.15a): the engine removes it at
        // that turn's untap step and no longer reads the stored round. No
        // number names that turn in advance, so none is published.
        for card in base.projection.battlefield.iter_mut().flatten() {
            for goad in &mut card.goaded_by {
                goad.expires_at_turn = 0;
            }
        }
    }
    let ward_payments = if public_contract {
        public_ward_payments_v1(state, &base.projection)?
    } else {
        None
    };
    Ok(ObservationV5 {
        schema_version: OBSERVATION_SCHEMA_VERSION_V5,
        kernel_version: base.kernel_version,
        surface_version: base.surface_version,
        policy_surface_version: POLICY_SURFACE_VERSION,
        card_db_hash: base.card_db_hash,
        acting_player: base.acting_player,
        step_index,
        physical_decision_id,
        substep_index,
        substep_count,
        projection: PublicObservationProjectionV5 {
            poison_counters: public_poison_counters_v1(state),
            ninja_emblems: crate::standard_cards_v1::ninja_emblems(state),
            poison_prevention: {
                let flags = [
                    state.players[0].poison_prevention_v1.0,
                    state.players[1].poison_prevention_v1.0,
                ];
                flags.iter().any(|x| *x).then_some(flags)
            },
            creatures_attacked_this_turn: public_attack_count_v1(state),
            restricted_mana: public_restricted_mana_v1(
                state,
                text_mode,
                LimitedAppendixV1::Legacy,
            )?,
            surface: base.projection,
            policy_surface_context,
            london_mulligans: public_london_mulligans_v1(state),
            foundations_combat: public_foundations_combat_v1(state)?,
            public_shroud: text_mode
                .accepts_public_shroud()
                .then(|| public_shroud_v1(state))
                .transpose()?,
            copy_entry: pending_copy_entry_v1(state, acting_player),
            meddling_mage_names: text_mode
                .accepts_public_shroud()
                .then(|| public_meddling_mage_names_v1(state))
                .transpose()?
                .filter(|names| !names.is_empty()),
            text_color_changes: text_mode
                .accepts_public_shroud()
                .then(|| public_text_color_changes_v1(state))
                .transpose()?
                .filter(|changes| !changes.is_empty()),
            turn_schedule,
            ward_payments,
            staged_escape,
        },
        own_hand: base.own_hand,
        known_library_cards: base.known_library_cards,
        known_hand_cards: base.known_hand_cards,
        known_face_down_cards: base.known_face_down_cards,
        visible_projection_hash: 0,
    })
}

/// Public Foundations combat-damage assignments, present only while a
/// custom-game combat damage step is pending. Frozen Pauper sessions have
/// none.
fn public_foundations_combat_v1(state: &GameState) -> Result<Option<PublicFoundationsCombatV1>> {
    crate::combat_damage_v1::public_assignment_ids_v1(state)
        .map(|view| {
            Ok::<_, RlContractError>(PublicFoundationsCombatV1 {
                phase: view.phase.to_string(),
                assignments: view
                    .assignments
                    .into_iter()
                    .map(|assignment| {
                        Ok(PublicCombatDamageAssignmentV1 {
                            source: card_ref(state, assignment.source)?,
                            recipient: target_ref(state, assignment.recipient)?,
                            amount: assignment.amount,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?,
            })
        })
        .transpose()
}

// Every predecessor counter/mana projection lacks the producing chosen type.
// Inspect the actual public mana rule, never a concealed source printing.
fn refuse_chosen_type_mana_v60(state: &GameState) -> Result<()> {
    if state.players.iter().any(|player| {
        player.restricted_mana_pool.0.iter().any(|unit| {
            matches!(
                unit.restriction,
                crate::card_def::ManaSpendRestrictionDef::ChosenCreatureTypeV60(_)
            )
        })
    }) {
        return Err(RlContractError(
            "chosen-type restricted mana requires a distinct complete consumer".into(),
        ));
    }
    Ok(())
}

/// Carry the complete owning envelope through shared observation and mana
/// prefixes. Every predecessor keeps the original refusal and all native
/// copied-ability checks remain active.
fn validate_copy_prefix_for_mode_v1(
    state: &GameState,
    mode: ObservationTextModeV2,
    appendix: LimitedAppendixV1,
) -> Result<()> {
    use crate::optional_trigger_public_v1::ConsumerV1;
    let consumer = match mode {
        ObservationTextModeV2::KaitoV75Artifact => ConsumerV1::for_kaito(appendix),
        ObservationTextModeV2::ChandraV74Artifact => ConsumerV1::ChandraV74,
        _ => ConsumerV1::Legacy,
    };
    consumer
        .validate_copy_prefix(state)
        .map_err(RlContractError)
}

#[cfg(all(
    test,
    feature = "limited-fdn-fixtures",
    not(feature = "standard-magezero-fixtures")
))]
#[path = "rl/complete_copy_prefix_scope_tests.rs"]
mod complete_copy_prefix_scope_tests;

#[cfg(test)]
#[path = "rl/effect_order_tests.rs"]
mod effect_order_tests;

fn public_restricted_mana_v1(
    state: &GameState,
    text_mode: ObservationTextModeV2,
    appendix: LimitedAppendixV1,
) -> Result<Option<[Vec<PublicRestrictedManaV1>; 2]>> {
    let chosen_type = text_mode == ObservationTextModeV2::KaitoV75Artifact
        && appendix.includes(LimitedAppendixV1::ChosenType);
    if !chosen_type {
        refuse_chosen_type_mana_v60(state)?;
    }
    validate_copy_prefix_for_mode_v1(state, text_mode, appendix)?;
    // Both frozen and complete constructors project this field, even for an
    // empty mana pool. Retain their private scope through these legacy guards.
    if !matches!(
        text_mode,
        ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::engine::time_stop_v1::refuse_legacy(state).map_err(RlContractError)?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::effect::genesis_wave_v1::refuse_legacy(state, None).map_err(RlContractError)?;
    }
    if text_mode != ObservationTextModeV2::KaitoV75Artifact
        || !appendix.includes(LimitedAppendixV1::ThousandYearStorm)
    {
        crate::effect::thousand_year_storm_v1::refuse_legacy(state).map_err(RlContractError)?;
    }
    if text_mode != ObservationTextModeV2::KaitoV75Artifact
        || !appendix.includes(LimitedAppendixV1::Curator)
    {
        crate::effect::curator_v1::refuse_legacy(state).map_err(RlContractError)?;
    }
    if text_mode != ObservationTextModeV2::KaitoV75Artifact
        || !appendix.includes(LimitedAppendixV1::Loot)
    {
        crate::effect::loot_v1::refuse_legacy(state).map_err(RlContractError)?;
    }
    let mut pools = [Vec::new(), Vec::new()];
    for (index, pool) in pools.iter_mut().enumerate() {
        for unit in &state.players[index].restricted_mana_pool.0 {
            let source = state
                .objects
                .try_get(unit.source.object)
                .filter(|object| {
                    object.zone == Zone::Battlefield
                        && object.zone_change_count == unit.source.zone_change_count
                })
                .map(|_| card_ref(state, unit.source.object))
                .transpose()?;
            pool.push(PublicRestrictedManaV1 {
                color: unit.color,
                restriction: unit.restriction,
                source_card_def: unit.source_card_def,
                source,
            });
        }
    }
    Ok(pools.iter().any(|pool| !pool.is_empty()).then_some(pools))
}

fn public_poison_counters_v1(state: &GameState) -> Option<[u16; 2]> {
    let counts = [
        state.players[0].poison_counters.0,
        state.players[1].poison_counters.0,
    ];
    (counts != [0, 0]).then_some(counts)
}

fn public_london_mulligans_v1(state: &GameState) -> Option<PublicLondonMulligansV1> {
    state
        .london_mulligans_v1
        .as_ref()
        .map(|pregame| PublicLondonMulligansV1 {
            phase: pregame.phase().to_string(),
            counts: pregame.counts(),
            kept: pregame.kept(),
        })
}

// Shared projection components, not an ObservationV5. Each version applies
// its own admission rules before assembling its concrete observation type.
fn build_policy_observation_parts(
    state: &GameState,
    surface: &PolicySurfaceV5,
    acting_player: PlayerId,
    step_index: u64,
    text_mode: ObservationTextModeV2,
) -> Result<(ObservationV2, PolicySurfaceContextV5)> {
    // The schema 5 public contract reports the turn schedule
    // (`PublicObservationProjectionV5::turn_schedule`), so its observation
    // accepts a game with extra turns. Every other mode keeps refusing.
    let accept_extra_turn = text_mode == ObservationTextModeV2::PublicShroudV5Artifact;
    build_policy_observation_parts_common(
        state,
        surface,
        acting_player,
        step_index,
        text_mode,
        (
            false,
            false,
            accept_extra_turn,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        ),
    )
}
fn build_policy_observation_parts_common(
    state: &GameState,
    surface: &PolicySurfaceV5,
    acting_player: PlayerId,
    step_index: u64,
    text_mode: ObservationTextModeV2,
    capabilities: FamilyCapabilitiesV40,
) -> Result<(ObservationV2, PolicySurfaceContextV5)> {
    build_policy_observation_parts_common_fishing_v39(
        state,
        surface,
        acting_player,
        step_index,
        text_mode,
        (capabilities, false),
        false,
    )
}

fn build_policy_observation_parts_common_fishing_v39(
    state: &GameState,
    surface: &PolicySurfaceV5,
    acting_player: PlayerId,
    step_index: u64,
    text_mode: ObservationTextModeV2,
    capabilities: FamilyCapabilitiesWithFishingV40,
    accept_akroma: bool,
) -> Result<(ObservationV2, PolicySurfaceContextV5)> {
    build_policy_observation_parts_common_fishing_v39_ajani_v42(
        state,
        surface,
        acting_player,
        step_index,
        text_mode,
        capabilities,
        (
            accept_akroma,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        ),
    )
}

fn build_policy_observation_parts_common_fishing_v39_ajani_v42(
    state: &GameState,
    surface: &PolicySurfaceV5,
    acting_player: PlayerId,
    step_index: u64,
    text_mode: ObservationTextModeV2,
    capabilities: FamilyCapabilitiesWithFishingV40,
    accepted_planes: AcceptedPlanesV48,
) -> Result<(ObservationV2, PolicySurfaceContextV5)> {
    build_policy_observation_parts_common_fishing_v39_conqueror_v49(
        state,
        surface,
        acting_player,
        step_index,
        text_mode,
        capabilities,
        (accepted_planes, false),
    )
}

fn build_policy_observation_parts_common_fishing_v39_conqueror_v49(
    state: &GameState,
    surface: &PolicySurfaceV5,
    acting_player: PlayerId,
    step_index: u64,
    text_mode: ObservationTextModeV2,
    capabilities: FamilyCapabilitiesWithFishingV40,
    accepted_planes: AcceptedPlanesV49,
) -> Result<(ObservationV2, PolicySurfaceContextV5)> {
    build_policy_observation_parts_common_fishing_v39_conqueror_v49_fake_v50(
        state,
        surface,
        acting_player,
        step_index,
        text_mode,
        capabilities,
        accepted_planes,
        false,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_policy_observation_parts_common_fishing_v39_conqueror_v49_fake_v50(
    state: &GameState,
    surface: &PolicySurfaceV5,
    acting_player: PlayerId,
    step_index: u64,
    text_mode: ObservationTextModeV2,
    capabilities: FamilyCapabilitiesWithFishingV40,
    accepted_planes: AcceptedPlanesV49,
    accept_fake: bool,
    conqueror_proof: Option<&crate::conqueror_public_v49::ValidatedStateV49<'_>>,
) -> Result<(ObservationV2, PolicySurfaceContextV5)> {
    if let Some(proof) = conqueror_proof {
        proof.require_state(state)?;
    }

    if accept_fake {
        crate::fake_your_own_death_v50::public_v50::capture(state)?;
    } else {
        crate::fake_your_own_death_v50::public_v50::require_legacy_visible(
            state,
            Some(acting_player),
        )?;
    }
    let (accepted_planes, accept_conqueror) = accepted_planes;
    if accept_conqueror {
        crate::conqueror_public_v49::validate_with_proof(state, conqueror_proof)?;
    } else {
        crate::bloodthirsty_conqueror_v49::require_legacy_visible(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    let (
        accept_akroma,
        accept_ajani,
        accept_faebloom,
        accept_divine,
        accept_hunter,
        accept_eaten,
        accept_panda,
        accept_season,
    ) = accepted_planes;
    if accept_season {
        crate::doubling_season_v48::validate_token_journals(state).map_err(RlContractError)?;
    } else {
        crate::doubling_season_v48::require_legacy_visible(state, acting_player)
            .map_err(RlContractError)?;
    }
    if accept_panda {
        crate::fiendish_panda_v1::custody::validate(state).map_err(RlContractError)?;
    } else {
        crate::fiendish_panda_v1::require_legacy_supported(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if accept_eaten {
        crate::eaten_public_v46::validate_state(state).map_err(RlContractError)?;
    } else {
        crate::engine::mandatory_cast_cost_v1::require_legacy_supported(state, Some(acting_player))
            .map_err(RlContractError)?;
    }

    let (capabilities, accept_fishing) = capabilities;
    if accept_faebloom {
        crate::faebloom_trick_v43::validate_state(state).map_err(RlContractError)?;
    } else {
        crate::faebloom_trick_v43::require_legacy_supported(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if !accept_faebloom {
        refuse_unrepresented_shroud_in_mode(
            state,
            accept_akroma,
            text_mode.accepts_public_shroud(),
        )?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::effect::liliana_dreadhorde_v1::require_legacy(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::engine::tinybones_v72::require_legacy(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::ChandraV74Artifact | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::effect::chandra_flameshaper_v1::require_legacy(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if text_mode != ObservationTextModeV2::KaitoV75Artifact {
        crate::effect::kaito_cunning_v75::require_legacy(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::engine::muldrotha_v1::require_legacy(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::effect::vivien_reid_v1::require_legacy(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if !accept_akroma {
        crate::game_outcome_protection_v1::require_legacy_consumer_supported(
            state,
            Some(acting_player),
        )
        .map_err(RlContractError)?;
    }
    let (
        accept_cant_block,
        accept_temporary_control,
        accept_extra_turn,
        accept_banishing,
        accept_gourmand,
        accept_garruk,
        accept_crystal,
        accept_arahbo,
        accept_strongbox,
        accept_fiery,
        accept_krenko,
        accept_zul,
        accept_banner,
        accept_inspiration,
        accept_twinflame,
    ) = capabilities;
    if !accept_fishing && crate::fishing_pole_v39::lifecycle::requires_successor(state) {
        return Err(RlContractError(
            "Fishing Pole requires its unadmitted V39 transport".into(),
        ));
    }
    refuse_unrepresented_twinflame(state, accept_twinflame)?;
    if !accept_inspiration && crate::inspiration_observation_v1::requires_successor(state) {
        return Err(RlContractError(
            "Inspiration union and mandatory bounds require V37".into(),
        ));
    }
    if !accept_banner && crate::heraldic_banner_v1::requires_successor(state) {
        return Err(RlContractError(
            "Banner requires selected V36 entry/color transport".into(),
        ));
    }
    if !accept_ajani && crate::ajani_full_v42::lifecycle::requires_successor(state) {
        return Err(RlContractError(
            "full Ajani requires distinct V42 transport".into(),
        ));
    }
    if !accept_krenko && crate::krenko_v1::requires_successor(state) {
        return Err(RlContractError(
            "Krenko requires selected V34 transport".into(),
        ));
    }
    if !accept_zul && crate::zul_ashur_v1::requires_successor(state) {
        return Err(RlContractError(
            "Zul requires selected V35 transport".into(),
        ));
    }
    if !accept_fiery && crate::fiery_annihilation_v1::requires_successor(state) {
        return Err(RlContractError(
            "Fiery requires selected V33 transport".into(),
        ));
    }
    if !accept_strongbox {
        crate::effect::exile_top_choose_v1::require_legacy_consumer_supported(state)
            .map_err(RlContractError)?;
    }

    let base = build_observation_common_v2_fishing_v39_conqueror_v49_fake_v50(
        state,
        surface.harness_surface(),
        acting_player,
        step_index,
        text_mode,
        (
            (
                accept_cant_block,
                accept_temporary_control,
                accept_extra_turn,
                accept_banishing,
                accept_gourmand,
                accept_garruk,
                accept_crystal,
                accept_arahbo,
                accept_strongbox,
                accept_fiery,
                accept_krenko,
                accept_zul,
                accept_banner,
                accept_inspiration,
                accept_twinflame,
            ),
            accept_fishing,
        ),
        (
            (
                accept_akroma,
                accept_ajani,
                accept_faebloom,
                accept_divine,
                accept_hunter,
                accept_eaten,
                accept_panda,
                accept_season,
            ),
            accept_conqueror,
        ),
        accept_fake,
        conqueror_proof,
        surface.limited_appendix_v1(),
    )?;
    let context = policy_surface_context_v5(
        state,
        surface
            .scan_context_for(acting_player)
            .map_err(RlContractError)?,
    )?;
    Ok((base, context))
}

pub fn observe_policy_v6(
    state: &GameState,
    surface: &PolicySurfaceV5,
    acting_player: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep_index: u32,
    substep_count: u32,
) -> Result<ObservationV6> {
    crate::elenda_public_v52::require_legacy_visible(state, Some(acting_player))
        .map_err(RlContractError)?;
    let mut observation = build_policy_observation_v6(PolicyObservationBuildV5 {
        state,
        surface,
        acting_player,
        step_index,
        physical_decision_id,
        substep_index,
        substep_count,
        text_mode: ObservationTextModeV2::FullArtifact,
    })?;
    observation.visible_projection_hash = visible_projection_hash_v6(&observation)?;
    Ok(observation)
}

pub(crate) fn observe_policy_v6_unhashed_for_flat_policy(
    state: &GameState,
    surface: &PolicySurfaceV5,
    acting_player: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep_index: u32,
    substep_count: u32,
) -> Result<ObservationV6> {
    crate::elenda_public_v52::require_legacy_visible(state, Some(acting_player))
        .map_err(RlContractError)?;
    build_policy_observation_v6(PolicyObservationBuildV5 {
        state,
        surface,
        acting_player,
        step_index,
        physical_decision_id,
        substep_index,
        substep_count,
        text_mode: ObservationTextModeV2::FlatForbiddenElided,
    })
}

fn build_policy_observation_v6(request: PolicyObservationBuildV5<'_>) -> Result<ObservationV6> {
    build_policy_observation_common_v6(request, false)
}

fn build_policy_observation_common_v6(
    request: PolicyObservationBuildV5<'_>,
    accept_life_ward: bool,
) -> Result<ObservationV6> {
    if crate::authority_of_the_consuls_v1::requires_successor(request.state) {
        return Err(RlContractError(
            "opposing-creature tapped entry and captured gain require their observation successor"
                .into(),
        ));
    }
    crate::engine::validate_legacy_variable_cast_targets(request.state).map_err(RlContractError)?;
    Ok(build_policy_observation_storage_v6(request, accept_life_ward)?.into_legacy())
}

/// Shared storage has no schema or commitment identity. Only the existing
/// gated entry point above may turn this into a predecessor observation.
#[derive(Clone)]
pub(crate) struct PolicyObservationStorageV6 {
    pub kernel_version: String,
    pub surface_version: u32,
    pub policy_surface_version: u32,
    pub card_db_hash: u64,
    pub acting_player: PlayerSeatV1,
    pub step_index: u64,
    pub physical_decision_id: u64,
    pub substep_index: u32,
    pub substep_count: u32,
    pub projection: PublicObservationProjectionV5,
    pub own_hand: Vec<CardPrivateV1>,
    pub known_library_cards: [Vec<KnownLibraryCardV4>; 2],
    pub known_hand_cards: [Vec<CardPrivateV1>; 2],
    pub known_face_down_cards: Vec<FaceDownCardKnowledgeV1>,
    pub extensions: crate::policy_observation_v6::PolicyObservationExtensionsV6,
}

impl From<ObservationV6> for PolicyObservationStorageV6 {
    fn from(base: ObservationV6) -> Self {
        Self {
            kernel_version: base.kernel_version,
            surface_version: base.surface_version,
            policy_surface_version: base.policy_surface_version,
            card_db_hash: base.card_db_hash,
            acting_player: base.acting_player,
            step_index: base.step_index,
            physical_decision_id: base.physical_decision_id,
            substep_index: base.substep_index,
            substep_count: base.substep_count,
            projection: base.projection,
            own_hand: base.own_hand,
            known_library_cards: base.known_library_cards,
            known_hand_cards: base.known_hand_cards,
            known_face_down_cards: base.known_face_down_cards,
            extensions: base.extensions,
        }
    }
}

impl PolicyObservationStorageV6 {
    fn into_legacy(self) -> ObservationV6 {
        ObservationV6 {
            schema_version: OBSERVATION_SCHEMA_VERSION_V6,
            kernel_version: self.kernel_version,
            surface_version: self.surface_version,
            policy_surface_version: self.policy_surface_version,
            card_db_hash: self.card_db_hash,
            acting_player: self.acting_player,
            step_index: self.step_index,
            physical_decision_id: self.physical_decision_id,
            substep_index: self.substep_index,
            substep_count: self.substep_count,
            projection: self.projection,
            own_hand: self.own_hand,
            known_library_cards: self.known_library_cards,
            known_hand_cards: self.known_hand_cards,
            known_face_down_cards: self.known_face_down_cards,
            extensions: self.extensions,
            visible_projection_hash: 0,
        }
    }
}

pub(crate) fn variable_cast_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    if let Some(pending) = &state.engine.pending_cast {
        crate::engine::validate_pending_cast(state, pending).map_err(RlContractError)?;
    }
    build_policy_observation_storage_v6(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
    )
}

fn build_policy_observation_storage_v6(
    request: PolicyObservationBuildV5<'_>,
    accept_life_ward: bool,
) -> Result<PolicyObservationStorageV6> {
    build_policy_observation_storage_common(
        request,
        accept_life_ward,
        false,
        false,
        false,
        false,
        (
            false, false, false, false, false, false, false, false, false, false, false, false,
            false, false, false,
        ),
    )
}

pub(crate) fn extra_turn_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::extra_turn_v1::validate(state).map_err(RlContractError)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        false,
        false,
        (
            false, true, false, false, false, false, false, false, false, false, false, false,
            false, false, false,
        ),
    )
}

/// Distinct selected Librarian input using shared internal typed storage.
/// This does not bypass any predecessor variable/cant-block/Wildwood refusal.
pub(crate) fn librarian_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::librarian_activation_v1::validate_state(state).map_err(RlContractError)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_v6(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
    )
}

pub(crate) fn sower_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::sower_restriction_capture_v1::active(state)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        true,
        false,
        false,
        false,
        (
            false, false, false, false, false, false, false, false, false, false, false, false,
            false, false, false,
        ),
    )
}

pub(crate) fn employment_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::effect::temporary_control_v1::authority::validate(state).map_err(RlContractError)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        true,
        false,
        (
            false, false, false, false, false, false, false, false, false, false, false, false,
            false, false, false,
        ),
    )
}

pub(crate) fn wildwood_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::wildwood_capture_v1::validate_state(state).map_err(RlContractError)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        true,
        false,
        false,
        (
            false, false, false, false, false, false, false, false, false, false, false, false,
            false, false, false,
        ),
    )
}

pub(crate) fn cerberus_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::cerberus_capture_v1::validate_state(state).map_err(RlContractError)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        false,
        true,
        (
            false, false, false, false, false, false, false, false, false, false, false, false,
            false, false, false,
        ),
    )
}

pub(crate) fn authority_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::authority_public_capture_v1::validate_state(state).map_err(RlContractError)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        false,
        false,
        (
            true, false, false, false, false, false, false, false, false, false, false, false,
            false, false, false,
        ),
    )
}

pub(crate) fn frenzied_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::frenzied_public_v1::validate_projection_authority(state)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        true,
        false,
        false,
        false,
        (
            false, false, false, false, false, false, false, false, false, false, false, false,
            false, false, false,
        ),
    )
}

pub(crate) fn juggernaut_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::juggernaut_public_v1::validate_state(state).map_err(RlContractError)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        false,
        false,
        (
            false, false, true, false, false, false, false, false, false, false, false, false,
            false, false, false,
        ),
    )
}

pub(crate) fn banishing_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::banishing_light_v1::validate_state(state).map_err(RlContractError)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        false,
        false,
        (
            false, false, false, true, false, false, false, false, false, false, false, false,
            false, false, false,
        ),
    )
}

pub(crate) fn gourmand_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::gourmand_public_v1::validate_projection_authority(state)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        false,
        false,
        (
            false, false, false, false, true, false, false, false, false, false, false, false,
            false, false, false,
        ),
    )
}
pub(crate) fn strongbox_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::strongbox_public_v1::validate_projection_authority(state)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        false,
        false,
        (
            false, false, false, false, false, false, false, false, true, false, false, false,
            false, false, false,
        ),
    )
}
pub(crate) fn fiery_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::fiery_observation_v1::validate_projection_authority(state)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        false,
        false,
        (
            false, false, false, false, false, false, false, false, false, true, false, false,
            false, false, false,
        ),
    )
}
pub(crate) fn twinflame_observation_storage_v38(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::twinflame_observation_v1::validate_projection_authority(state)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        false,
        false,
        (
            false, false, true, false, false, false, true, false, false, false, false, false,
            false, false, true,
        ),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CommonProjectionScopeV42 {
    ExistingV40,
    FullAjaniV42,
    FullFaebloomV43,
    DivineV44,
    HunterV45,
    EatenV46,
    PandaV47,
    SeasonV48,
    ConquerorV49,
    FakeV50,
    RavenousV51,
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
}

/// Classification of a caller-declared mainboard, never cast permission or a
/// replacement for Full preflight. No hidden native zones are inspected here.
pub(crate) fn require_declared_cards_for_scope(
    scope: CommonProjectionScopeV42,
    cards: &[u16],
) -> std::result::Result<(), String> {
    // Card ids 459 and up are FDN printings only in the FDN catalog build;
    // the Standard and Eternal catalogs assign those ids to other cards.
    let fdn_ids = cfg!(all(
        feature = "limited-fdn-fixtures",
        not(feature = "standard-magezero-fixtures")
    ));
    for &id in cards {
        let definition = CARD_DEFS
            .get(usize::from(id))
            .ok_or("unknown declared card")?;
        let next_five = matches!(
            definition.name,
            "Midnight Snack"
                | "Extravagant Replication"
                | "Infernal Vessel"
                | "Giada, Font of Hope"
                | "Goblin Negotiation"
        );
        let graveyard = matches!(
            definition.name,
            "Alesha, Who Laughs at Fate" | "Nine-Lives Familiar"
        );
        if (next_five
            && !matches!(
                scope,
                CommonProjectionScopeV42::NextFiveV59
                    | CommonProjectionScopeV42::GraveyardReturnV61
                    | CommonProjectionScopeV42::CallV62
                    | CommonProjectionScopeV42::EndTurnV68
                    | CommonProjectionScopeV42::GenesisWaveV69
                    | CommonProjectionScopeV42::VivienV70
                    | CommonProjectionScopeV42::MuldrothaV71
                    | CommonProjectionScopeV42::TinybonesV72
                    | CommonProjectionScopeV42::LilianaV73
                    | CommonProjectionScopeV42::ChandraV74
                    | CommonProjectionScopeV42::KaitoV75
            ))
            || (graveyard
                && !matches!(
                    scope,
                    CommonProjectionScopeV42::GraveyardReturnV61
                        | CommonProjectionScopeV42::CallV62
                        | CommonProjectionScopeV42::EndTurnV68
                        | CommonProjectionScopeV42::GenesisWaveV69
                        | CommonProjectionScopeV42::VivienV70
                        | CommonProjectionScopeV42::MuldrothaV71
                        | CommonProjectionScopeV42::TinybonesV72
                        | CommonProjectionScopeV42::LilianaV73
                        | CommonProjectionScopeV42::ChandraV74
                        | CommonProjectionScopeV42::KaitoV75
                ))
            || (fdn_ids
                && ((id == 459
                    && !matches!(
                        scope,
                        CommonProjectionScopeV42::CallV62
                            | CommonProjectionScopeV42::EndTurnV68
                            | CommonProjectionScopeV42::GenesisWaveV69
                            | CommonProjectionScopeV42::VivienV70
                            | CommonProjectionScopeV42::MuldrothaV71
                            | CommonProjectionScopeV42::TinybonesV72
                            | CommonProjectionScopeV42::LilianaV73
                            | CommonProjectionScopeV42::ChandraV74
                            | CommonProjectionScopeV42::KaitoV75
                    ))
                    || (scope == CommonProjectionScopeV42::CallV62 && id >= 460)
                    || (scope == CommonProjectionScopeV42::MuldrothaV71
                        && id >= 460
                        && !crate::engine::time_stop_v1::definition(id)
                        && !crate::effect::genesis_wave_v1::definition(id)
                        && !crate::effect::vivien_reid_v1::definition(id)
                        && !crate::engine::muldrotha_v1::definition(id))
                    || (scope == CommonProjectionScopeV42::LilianaV73
                        && id >= 460
                        && !crate::engine::time_stop_v1::definition(id)
                        && !crate::effect::genesis_wave_v1::definition(id)
                        && !crate::effect::vivien_reid_v1::definition(id)
                        && !crate::engine::muldrotha_v1::definition(id)
                        && !crate::engine::tinybones_v72::definition(id)
                        && !crate::effect::liliana_dreadhorde_v1::definition(id)
                        && !crate::effect::liliana_dreadhorde_v1::token_definition(id))
                    || (scope == CommonProjectionScopeV42::ChandraV74
                        && id >= 460
                        && !crate::engine::time_stop_v1::definition(id)
                        && !crate::effect::genesis_wave_v1::definition(id)
                        && !crate::effect::vivien_reid_v1::definition(id)
                        && !crate::engine::muldrotha_v1::definition(id)
                        && !crate::engine::tinybones_v72::definition(id)
                        && !crate::effect::liliana_dreadhorde_v1::definition(id)
                        && !crate::effect::liliana_dreadhorde_v1::token_definition(id)
                        && !crate::effect::chandra_flameshaper_v1::definition(id))
                    || (scope == CommonProjectionScopeV42::KaitoV75
                        && id >= 460
                        && !crate::engine::time_stop_v1::definition(id)
                        && !crate::effect::genesis_wave_v1::definition(id)
                        && !crate::effect::vivien_reid_v1::definition(id)
                        && !crate::engine::muldrotha_v1::definition(id)
                        && !crate::engine::tinybones_v72::definition(id)
                        && !crate::effect::liliana_dreadhorde_v1::definition(id)
                        && !crate::effect::liliana_dreadhorde_v1::token_definition(id)
                        && !crate::effect::chandra_flameshaper_v1::definition(id)
                        && !crate::effect::kaito_cunning_v75::definition(id)
                        && !crate::effect::kaito_cunning_v75::token_definition(id))
                    || (scope == CommonProjectionScopeV42::TinybonesV72
                        && id >= 460
                        && !crate::engine::time_stop_v1::definition(id)
                        && !crate::effect::genesis_wave_v1::definition(id)
                        && !crate::effect::vivien_reid_v1::definition(id)
                        && !crate::engine::muldrotha_v1::definition(id)
                        && !crate::engine::tinybones_v72::definition(id))
                    || (scope == CommonProjectionScopeV42::VivienV70
                        && id >= 460
                        && !crate::engine::time_stop_v1::definition(id)
                        && !crate::effect::genesis_wave_v1::definition(id)
                        && !crate::effect::vivien_reid_v1::definition(id))
                    || (scope == CommonProjectionScopeV42::GenesisWaveV69
                        && id >= 460
                        && !crate::engine::time_stop_v1::definition(id)
                        && !crate::effect::genesis_wave_v1::definition(id))
                    || (scope == CommonProjectionScopeV42::EndTurnV68
                        && id >= 460
                        && !crate::engine::time_stop_v1::definition(id))))
        {
            return Err("declared mainboard requires its distinct complete consumer".into());
        }
    }
    Ok(())
}

/// Public construction operands confined to one immutable complete-family call.
/// This is neither validation proof nor executable authority. The only factory
/// runs the original complete builder, including all private checks, first.
/// No world, surface, proof or input binding is cloned or retained across calls.
pub(crate) struct BorrowedCommonObservationV42<'a> {
    scope: CommonProjectionScopeV42,
    state: &'a GameState,
    surface: &'a PolicySurfaceV5,
    actor: PlayerId,
    step: u64,
    physical: u64,
    substep: (u32, u32),
    storage: PolicyObservationStorageV6,
}
impl<'a> BorrowedCommonObservationV42<'a> {
    pub(crate) fn build(
        request: (CommonProjectionScopeV42, &'a GameState),
        surface: &'a PolicySurfaceV5,
        actor: PlayerId,
        step: u64,
        physical: u64,
        substep: (u32, u32),
    ) -> Result<Self> {
        let storage = common_family_observation_storage_scoped(
            request, surface, actor, step, physical, substep,
        )?;
        Ok(Self {
            scope: request.0,
            state: request.1,
            surface,
            actor,
            step,
            physical,
            substep,
            storage,
        })
    }
    pub(crate) fn projection(&self) -> &PublicObservationProjectionV5 {
        &self.storage.projection
    }
    fn matches(
        &self,
        request: (CommonProjectionScopeV42, &GameState),
        surface: &PolicySurfaceV5,
        actor: PlayerId,
        step: u64,
        physical: u64,
        substep: (u32, u32),
    ) -> bool {
        matches!(
            self.scope,
            CommonProjectionScopeV42::RavenousV51 | CommonProjectionScopeV42::PreparedV57
        ) && self.scope == request.0
            && std::ptr::eq(self.state, request.1)
            && std::ptr::eq(self.surface, surface)
            && self.actor == actor
            && self.step == step
            && self.physical == physical
            && self.substep == substep
    }
}

/// Families keep their own checks and transforms. Only an exact later read of
/// an already successful immutable request can clone its public construction.
/// Standalone, other-scope and foreign/mismatched requests take the old path.
pub(crate) fn common_family_observation_storage_from_borrowed(
    request: (CommonProjectionScopeV42, &GameState),
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step: u64,
    physical: u64,
    substep: (u32, u32),
    common: Option<&BorrowedCommonObservationV42<'_>>,
) -> Result<PolicyObservationStorageV6> {
    if let Some(common) =
        common.filter(|c| c.matches(request, surface, actor, step, physical, substep))
    {
        return Ok(common.storage.clone());
    }
    common_family_observation_storage_scoped(request, surface, actor, step, physical, substep)
}

pub(crate) fn common_family_observation_storage_scoped(
    request: (CommonProjectionScopeV42, &GameState),
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step: u64,
    physical: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    let (scope, state) = request;
    if scope == CommonProjectionScopeV42::ExistingV40 {
        return akroma_family_observation_storage_v40(
            state, surface, actor, step, physical, substep,
        );
    }
    let conqueror_proof = if scope == CommonProjectionScopeV42::ConquerorV49 {
        Some(crate::conqueror_observation_v49::validated_state(state).map_err(RlContractError)?)
    } else {
        None
    };
    common_family_observation_storage_with_proof(
        request,
        surface,
        actor,
        step,
        physical,
        substep,
        conqueror_proof.as_ref(),
    )
}

fn common_family_observation_storage_with_proof(
    request: (CommonProjectionScopeV42, &GameState),
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step: u64,
    physical: u64,
    substep: (u32, u32),
    conqueror_proof: Option<&crate::conqueror_public_v49::ValidatedStateV49<'_>>,
) -> Result<PolicyObservationStorageV6> {
    let (scope, state) = request;
    if !matches!(
        scope,
        CommonProjectionScopeV42::NextFiveV59
            | CommonProjectionScopeV42::TinybonesV72
            | CommonProjectionScopeV42::LilianaV73
            | CommonProjectionScopeV42::ChandraV74
            | CommonProjectionScopeV42::KaitoV75
    ) {
        crate::snack_wide_life_v59::require_legacy(state).map_err(RlContractError)?;
    }
    if let Some(proof) = conqueror_proof {
        if scope != CommonProjectionScopeV42::ConquerorV49 {
            return Err(RlContractError(
                "Conqueror proof changed its common projection scope".into(),
            ));
        }
        proof.require_state(state)?;
    }
    match scope {
        CommonProjectionScopeV42::FullAjaniV42 => {
            crate::akroma_family_public_v40::validate_state_for_ajani_v42(state)
        }
        CommonProjectionScopeV42::FullFaebloomV43 => {
            crate::akroma_family_public_v40::validate_state_for_ajani_v42(state)
                .and_then(|_| crate::faebloom_trick_v43::validate_state(state))
        }
        CommonProjectionScopeV42::DivineV44 => {
            crate::akroma_family_public_v40::validate_state_for_divine_v44(state)
        }
        CommonProjectionScopeV42::EatenV46 => crate::eaten_observation_v46::validate_state(state),
        CommonProjectionScopeV42::PandaV47 => crate::panda_observation_v47::validate_state(state),
        CommonProjectionScopeV42::FakeV50 => crate::fake_observation_v50::validate_state(state),
        CommonProjectionScopeV42::NextFiveV59 => {
            crate::next_five_observation_v59::validate_state(state)
        }
        CommonProjectionScopeV42::GraveyardReturnV61 => {
            crate::graveyard_return_observation_v61::validate_state(state)
        }
        CommonProjectionScopeV42::CallV62 => crate::call_observation_v62::validate_state(state),
        CommonProjectionScopeV42::VivienV70 => crate::vivien_observation_v70::validate_state(state),
        CommonProjectionScopeV42::MuldrothaV71 => {
            crate::muldrotha_observation_v71::validate_state(state)
        }
        CommonProjectionScopeV42::TinybonesV72 => {
            crate::tinybones_observation_v72::validate_state(state)
        }
        CommonProjectionScopeV42::LilianaV73 => {
            crate::liliana_observation_v73::validate_state(state)
        }
        CommonProjectionScopeV42::ChandraV74 => {
            crate::chandra_observation_v74::validate_state(state)
        }
        CommonProjectionScopeV42::KaitoV75 => crate::kaito_observation_v75::validate_state_scoped(
            state,
            surface.limited_appendix_v1(),
        ),
        CommonProjectionScopeV42::GenesisWaveV69 => {
            crate::genesis_wave_observation_v69::validate_state(state)
        }
        CommonProjectionScopeV42::EndTurnV68 => {
            crate::end_turn_observation_v68::validate_state(state)
        }
        CommonProjectionScopeV42::PreparedV57 => {
            crate::prepared_observation_v57::validate_state(state)
        }
        CommonProjectionScopeV42::RavenousV51 => {
            crate::ravenous_observation_v51::validate_state(state)
        }
        CommonProjectionScopeV42::ConquerorV49 => match conqueror_proof {
            Some(proof) => proof.require_state(state).map_err(|e| e.0),
            None => crate::conqueror_observation_v49::validate_state(state),
        },
        CommonProjectionScopeV42::SeasonV48 => crate::season_observation_v48::validate_state(state),
        CommonProjectionScopeV42::HunterV45 => crate::hunter_observation_v45::validate_state(state),
        CommonProjectionScopeV42::ExistingV40 => {
            return Err(RlContractError("unexpected frozen common scope".into()))
        }
    }
    .map_err(RlContractError)?;
    let accept_faebloom = matches!(
        scope,
        CommonProjectionScopeV42::FullFaebloomV43
            | CommonProjectionScopeV42::DivineV44
            | CommonProjectionScopeV42::HunterV45
            | CommonProjectionScopeV42::EatenV46
            | CommonProjectionScopeV42::PandaV47
            | CommonProjectionScopeV42::SeasonV48
            | CommonProjectionScopeV42::ConquerorV49
            | CommonProjectionScopeV42::FakeV50
            | CommonProjectionScopeV42::RavenousV51
            | CommonProjectionScopeV42::PreparedV57
            | CommonProjectionScopeV42::NextFiveV59
            | CommonProjectionScopeV42::GraveyardReturnV61
            | CommonProjectionScopeV42::CallV62
            | CommonProjectionScopeV42::EndTurnV68
            | CommonProjectionScopeV42::GenesisWaveV69
            | CommonProjectionScopeV42::VivienV70
            | CommonProjectionScopeV42::MuldrothaV71
            | CommonProjectionScopeV42::TinybonesV72
            | CommonProjectionScopeV42::LilianaV73
            | CommonProjectionScopeV42::ChandraV74
            | CommonProjectionScopeV42::KaitoV75
    );
    build_policy_observation_storage_common_fishing_v39_conqueror_v49_fake_v50(
        (
            PolicyObservationBuildV5 {
                state,
                surface,
                acting_player: actor,
                step_index: step,
                physical_decision_id: physical,
                substep_index: substep.0,
                substep_count: substep.1,
                text_mode: if scope == CommonProjectionScopeV42::KaitoV75 {
                    ObservationTextModeV2::KaitoV75Artifact
                } else if scope == CommonProjectionScopeV42::ChandraV74 {
                    ObservationTextModeV2::ChandraV74Artifact
                } else if scope == CommonProjectionScopeV42::LilianaV73 {
                    ObservationTextModeV2::LilianaV73Artifact
                } else if scope == CommonProjectionScopeV42::TinybonesV72 {
                    ObservationTextModeV2::TinybonesV72Artifact
                } else if scope == CommonProjectionScopeV42::MuldrothaV71 {
                    ObservationTextModeV2::MuldrothaV71Artifact
                } else if scope == CommonProjectionScopeV42::VivienV70 {
                    ObservationTextModeV2::VivienV70Artifact
                } else if scope == CommonProjectionScopeV42::GenesisWaveV69 {
                    ObservationTextModeV2::GenesisWaveV69Artifact
                } else if scope == CommonProjectionScopeV42::EndTurnV68 {
                    ObservationTextModeV2::EndTurnV68Artifact
                } else if scope == CommonProjectionScopeV42::CallV62 {
                    ObservationTextModeV2::CallV62Artifact
                } else if scope == CommonProjectionScopeV42::GraveyardReturnV61 {
                    ObservationTextModeV2::GraveyardReturnV61Artifact
                } else if matches!(
                    scope,
                    CommonProjectionScopeV42::NextFiveV59
                        | CommonProjectionScopeV42::TinybonesV72
                        | CommonProjectionScopeV42::LilianaV73
                        | CommonProjectionScopeV42::ChandraV74
                        | CommonProjectionScopeV42::KaitoV75
                ) {
                    ObservationTextModeV2::NextFiveV59Artifact
                } else if scope == CommonProjectionScopeV42::PreparedV57 {
                    ObservationTextModeV2::PreparedV57Artifact
                } else if scope == CommonProjectionScopeV42::RavenousV51 {
                    ObservationTextModeV2::RavenousV51Artifact
                } else {
                    ObservationTextModeV2::FullArtifact
                },
            },
            (
                (
                    true,
                    true,
                    accept_faebloom,
                    matches!(
                        scope,
                        CommonProjectionScopeV42::DivineV44
                            | CommonProjectionScopeV42::HunterV45
                            | CommonProjectionScopeV42::EatenV46
                            | CommonProjectionScopeV42::PandaV47
                            | CommonProjectionScopeV42::SeasonV48
                            | CommonProjectionScopeV42::ConquerorV49
                            | CommonProjectionScopeV42::FakeV50
                            | CommonProjectionScopeV42::RavenousV51
                            | CommonProjectionScopeV42::PreparedV57
                            | CommonProjectionScopeV42::NextFiveV59
                            | CommonProjectionScopeV42::GraveyardReturnV61
                            | CommonProjectionScopeV42::CallV62
                            | CommonProjectionScopeV42::EndTurnV68
                            | CommonProjectionScopeV42::GenesisWaveV69
                            | CommonProjectionScopeV42::VivienV70
                            | CommonProjectionScopeV42::MuldrothaV71
                            | CommonProjectionScopeV42::TinybonesV72
                            | CommonProjectionScopeV42::LilianaV73
                            | CommonProjectionScopeV42::ChandraV74
                            | CommonProjectionScopeV42::KaitoV75
                    ),
                    matches!(
                        scope,
                        CommonProjectionScopeV42::HunterV45
                            | CommonProjectionScopeV42::EatenV46
                            | CommonProjectionScopeV42::PandaV47
                            | CommonProjectionScopeV42::SeasonV48
                            | CommonProjectionScopeV42::ConquerorV49
                            | CommonProjectionScopeV42::FakeV50
                            | CommonProjectionScopeV42::RavenousV51
                            | CommonProjectionScopeV42::PreparedV57
                            | CommonProjectionScopeV42::NextFiveV59
                            | CommonProjectionScopeV42::GraveyardReturnV61
                            | CommonProjectionScopeV42::CallV62
                            | CommonProjectionScopeV42::EndTurnV68
                            | CommonProjectionScopeV42::GenesisWaveV69
                            | CommonProjectionScopeV42::VivienV70
                            | CommonProjectionScopeV42::MuldrothaV71
                            | CommonProjectionScopeV42::TinybonesV72
                            | CommonProjectionScopeV42::LilianaV73
                            | CommonProjectionScopeV42::ChandraV74
                            | CommonProjectionScopeV42::KaitoV75
                    ),
                    matches!(
                        scope,
                        CommonProjectionScopeV42::EatenV46
                            | CommonProjectionScopeV42::PandaV47
                            | CommonProjectionScopeV42::SeasonV48
                            | CommonProjectionScopeV42::ConquerorV49
                            | CommonProjectionScopeV42::FakeV50
                            | CommonProjectionScopeV42::RavenousV51
                            | CommonProjectionScopeV42::PreparedV57
                            | CommonProjectionScopeV42::NextFiveV59
                            | CommonProjectionScopeV42::GraveyardReturnV61
                            | CommonProjectionScopeV42::CallV62
                            | CommonProjectionScopeV42::EndTurnV68
                            | CommonProjectionScopeV42::GenesisWaveV69
                            | CommonProjectionScopeV42::VivienV70
                            | CommonProjectionScopeV42::MuldrothaV71
                            | CommonProjectionScopeV42::TinybonesV72
                            | CommonProjectionScopeV42::LilianaV73
                            | CommonProjectionScopeV42::ChandraV74
                            | CommonProjectionScopeV42::KaitoV75
                    ),
                    matches!(
                        scope,
                        CommonProjectionScopeV42::PandaV47
                            | CommonProjectionScopeV42::SeasonV48
                            | CommonProjectionScopeV42::ConquerorV49
                            | CommonProjectionScopeV42::FakeV50
                            | CommonProjectionScopeV42::RavenousV51
                            | CommonProjectionScopeV42::PreparedV57
                            | CommonProjectionScopeV42::NextFiveV59
                            | CommonProjectionScopeV42::GraveyardReturnV61
                            | CommonProjectionScopeV42::CallV62
                            | CommonProjectionScopeV42::EndTurnV68
                            | CommonProjectionScopeV42::GenesisWaveV69
                            | CommonProjectionScopeV42::VivienV70
                            | CommonProjectionScopeV42::MuldrothaV71
                            | CommonProjectionScopeV42::TinybonesV72
                            | CommonProjectionScopeV42::LilianaV73
                            | CommonProjectionScopeV42::ChandraV74
                            | CommonProjectionScopeV42::KaitoV75
                    ),
                    matches!(
                        scope,
                        CommonProjectionScopeV42::SeasonV48
                            | CommonProjectionScopeV42::ConquerorV49
                            | CommonProjectionScopeV42::FakeV50
                            | CommonProjectionScopeV42::RavenousV51
                            | CommonProjectionScopeV42::PreparedV57
                            | CommonProjectionScopeV42::NextFiveV59
                            | CommonProjectionScopeV42::GraveyardReturnV61
                            | CommonProjectionScopeV42::CallV62
                            | CommonProjectionScopeV42::EndTurnV68
                            | CommonProjectionScopeV42::GenesisWaveV69
                            | CommonProjectionScopeV42::VivienV70
                            | CommonProjectionScopeV42::MuldrothaV71
                            | CommonProjectionScopeV42::TinybonesV72
                            | CommonProjectionScopeV42::LilianaV73
                            | CommonProjectionScopeV42::ChandraV74
                            | CommonProjectionScopeV42::KaitoV75
                    ),
                ),
                matches!(
                    scope,
                    CommonProjectionScopeV42::ConquerorV49
                        | CommonProjectionScopeV42::FakeV50
                        | CommonProjectionScopeV42::RavenousV51
                        | CommonProjectionScopeV42::PreparedV57
                        | CommonProjectionScopeV42::NextFiveV59
                        | CommonProjectionScopeV42::GraveyardReturnV61
                        | CommonProjectionScopeV42::CallV62
                        | CommonProjectionScopeV42::EndTurnV68
                        | CommonProjectionScopeV42::GenesisWaveV69
                        | CommonProjectionScopeV42::VivienV70
                        | CommonProjectionScopeV42::MuldrothaV71
                        | CommonProjectionScopeV42::TinybonesV72
                        | CommonProjectionScopeV42::LilianaV73
                        | CommonProjectionScopeV42::ChandraV74
                        | CommonProjectionScopeV42::KaitoV75
                ),
            ),
        ),
        true,
        true,
        true,
        true,
        true,
        (
            (
                true, true, true, true, true, true, true, true, true, true, true, true, true, true,
                true,
            ),
            true,
        ),
        matches!(
            scope,
            CommonProjectionScopeV42::FakeV50
                | CommonProjectionScopeV42::RavenousV51
                | CommonProjectionScopeV42::PreparedV57
                | CommonProjectionScopeV42::NextFiveV59
                | CommonProjectionScopeV42::GraveyardReturnV61
                | CommonProjectionScopeV42::CallV62
                | CommonProjectionScopeV42::EndTurnV68
                | CommonProjectionScopeV42::GenesisWaveV69
                | CommonProjectionScopeV42::VivienV70
                | CommonProjectionScopeV42::MuldrothaV71
                | CommonProjectionScopeV42::TinybonesV72
                | CommonProjectionScopeV42::LilianaV73
                | CommonProjectionScopeV42::ChandraV74
                | CommonProjectionScopeV42::KaitoV75
        ),
        conqueror_proof,
    )
}

#[cfg(all(
    test,
    feature = "limited-fdn-fixtures",
    not(feature = "standard-magezero-fixtures")
))]
#[test]
fn genuine_paid_conqueror_projection_proof_keeps_original_state_rows_and_full_projection_both_seats(
) {
    use crate::bloodthirsty_conqueror_v49::tests::future_printed;
    use crate::conqueror_public_v49::{self as public, ValidatedStateV49};
    for actor in [PlayerId::P0, PlayerId::P1] {
        let (mut state, _) = future_printed::paid(actor);
        for amount in [1, 2] {
            crate::event::propose_and_commit(
                &mut state,
                crate::event::ProposedEvent::life_loss(actor.opponent(), amount),
            );
        }
        assert!(matches!(
            engine::advance_until_decision(&mut state),
            Decision::OrderTriggers { player, ref pending }
                if player == actor && pending.len() == 2
        ));
        {
            let before = serde_json::to_vec(&state).unwrap();
            let proof = ValidatedStateV49::new(&state).unwrap();
            let restored: GameState = serde_json::from_slice(&before).unwrap();
            assert_eq!(restored, state);
            let restored_proof = ValidatedStateV49::new(&restored).unwrap();
            let surface = PolicySurfaceV5::new();
            assert!(common_family_observation_storage_with_proof(
                (CommonProjectionScopeV42::ConquerorV49, &restored),
                &surface,
                actor,
                0,
                0,
                (0, 1),
                Some(&proof),
            )
            .is_err());
            for (pending, restored_pending) in state
                .engine
                .pending_triggers
                .iter()
                .zip(&restored.engine.pending_triggers)
            {
                let expected = public::pending_source_reference(&state, pending).unwrap();
                assert!(expected.is_some());
                assert_eq!(
                    proof.pending_source_reference(&state, pending).unwrap(),
                    expected
                );
                assert!(proof
                    .pending_source_reference(&restored, restored_pending)
                    .is_err());
                assert_eq!(
                    restored_proof
                        .pending_source_reference(&restored, restored_pending)
                        .unwrap(),
                    expected
                );
                let mut foreign = pending.clone();
                foreign.controller = actor.opponent();
                assert!(public::pending_source_reference(&state, &foreign).is_err());
                assert!(proof.pending_source_reference(&state, &foreign).is_err());
            }
            let mut forged = restored.clone();
            forged.engine.pending_triggers[0].controller = actor.opponent();
            let forged_before = serde_json::to_vec(&forged).unwrap();
            assert!(ValidatedStateV49::new(&forged).is_err());
            assert!(
                public::pending_source_reference(&forged, &forged.engine.pending_triggers[0])
                    .is_err()
            );
            assert_eq!(serde_json::to_vec(&forged).unwrap(), forged_before);
            assert_eq!(serde_json::to_vec(&state).unwrap(), before);
            assert_eq!(serde_json::to_vec(&restored).unwrap(), before);
        }
        for published in [false, true] {
            if published {
                engine::step(&mut state, Action::OrderTriggers(vec![0, 1])).unwrap();
                assert!(state.engine.pending_triggers.is_empty());
                let proof = ValidatedStateV49::new(&state).unwrap();
                let rows = state
                    .stack
                    .iter()
                    .filter(|item| public::selected(item))
                    .collect::<Vec<_>>();
                assert_eq!(rows.len(), 2);
                for item in rows {
                    assert_eq!(
                        proof.stack_source_reference(&state, item).unwrap(),
                        public::stack_source_reference(&state, item).unwrap()
                    );
                    let mut foreign = item.clone();
                    foreign.controller = actor.opponent();
                    assert!(proof.stack_source_reference(&state, &foreign).is_err());
                    assert!(public::stack_source_reference(&state, &foreign).is_err());
                }
            }
            let before = serde_json::to_vec(&state).unwrap();
            let surface = PolicySurfaceV5::new();
            let proven = common_family_observation_storage_scoped(
                (CommonProjectionScopeV42::ConquerorV49, &state),
                &surface,
                actor,
                0,
                0,
                (0, 1),
            )
            .unwrap()
            .into_legacy();
            // The unchanged full-validation fallback builds every field, not
            // a normalized or partial comparison of selected source handles.
            let full = common_family_observation_storage_with_proof(
                (CommonProjectionScopeV42::ConquerorV49, &state),
                &surface,
                actor,
                0,
                0,
                (0, 1),
                None,
            )
            .unwrap()
            .into_legacy();
            assert_eq!(proven, full);
            assert_eq!(
                serde_json::to_vec(&proven).unwrap(),
                serde_json::to_vec(&full).unwrap()
            );
            assert_eq!(serde_json::to_vec(&state).unwrap(), before);
            assert!(observe_v1(&state, actor, 0).is_err());
            assert_eq!(serde_json::to_vec(&state).unwrap(), before);
        }
    }
}

pub(crate) fn akroma_family_observation_storage_v40(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::controlled_creature_grants_v1::validate_color_history(state).map_err(RlContractError)?;
    crate::akroma_family_public_v40::validate_state(state).map_err(RlContractError)?;
    build_policy_observation_storage_common_fishing_v39(
        (
            PolicyObservationBuildV5 {
                state,
                surface,
                acting_player: actor,
                step_index,
                physical_decision_id,
                substep_index: substep.0,
                substep_count: substep.1,
                text_mode: ObservationTextModeV2::FullArtifact,
            },
            true,
        ),
        true,
        true,
        true,
        true,
        true,
        (
            (
                true, true, true, true, true, true, true, true, true, true, true, true, true, true,
                true,
            ),
            true,
        ),
    )
}
pub(crate) fn inspiration_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::inspiration_observation_v1::validate_projection_authority(state)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        false,
        false,
        (
            false, false, false, false, false, false, false, false, false, false, false, false,
            false, true, false,
        ),
    )
}
pub(crate) fn banner_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::banner_observation_v1::validate_projection_authority(state)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        false,
        false,
        (
            false, false, false, false, false, false, false, false, false, false, false, false,
            true, false, false,
        ),
    )
}
pub(crate) fn fishing_pole_observation_storage_v39(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::fishing_pole_observation_v39::validate_projection_authority(state)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common_fishing_v39(
        (
            PolicyObservationBuildV5 {
                state,
                surface,
                acting_player: actor,
                step_index,
                physical_decision_id,
                substep_index: substep.0,
                substep_count: substep.1,
                text_mode: ObservationTextModeV2::FullArtifact,
            },
            false,
        ),
        true,
        false,
        false,
        false,
        false,
        (
            (
                false, false, false, false, false, false, false, false, false, false, false, false,
                false, false, false,
            ),
            true,
        ),
    )
}

pub(crate) fn krenko_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::krenko_observation_v1::validate_projection_authority(state)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        false,
        false,
        (
            false, false, false, false, false, false, false, false, false, false, true, false,
            false, false, false,
        ),
    )
}
pub(crate) fn zul_ashur_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::zul_ashur_observation_v1::validate_projection_authority(state)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        false,
        false,
        (
            false, false, false, false, false, false, false, false, false, false, false, true,
            false, false, false,
        ),
    )
}
pub(crate) fn garruk_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::garruks_uprising_v1::validate_state(state).map_err(RlContractError)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        false,
        false,
        (
            false, false, false, true, false, true, false, false, false, false, false, false,
            false, false, false,
        ),
    )
}

pub(crate) fn crystal_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::effect::crystal_prevention_v1::validate(state).map_err(RlContractError)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        false,
        false,
        (
            false, false, false, false, false, false, true, false, false, false, false, false,
            false, false, false,
        ),
    )
}

pub(crate) fn arahbo_observation_storage_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep: (u32, u32),
) -> Result<PolicyObservationStorageV6> {
    crate::arahbo_v1::validate_state(state).map_err(RlContractError)?;
    crate::garruks_uprising_v1::validate_state(state).map_err(RlContractError)?;
    crate::engine::validate_legacy_variable_cast_targets(state).map_err(RlContractError)?;
    build_policy_observation_storage_common(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player: actor,
            step_index,
            physical_decision_id,
            substep_index: substep.0,
            substep_count: substep.1,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
        false,
        false,
        false,
        false,
        (
            false, false, false, true, false, true, false, true, false, false, false, false, false,
            false, false,
        ),
    )
}

fn build_policy_observation_storage_common(
    request: PolicyObservationBuildV5<'_>,
    accept_life_ward: bool,
    accept_cant_block: bool,
    accept_wildwood: bool,
    accept_temporary_control: bool,
    accept_cerberus: bool,
    accepted_statics: FamilyCapabilitiesV40,
) -> Result<PolicyObservationStorageV6> {
    build_policy_observation_storage_common_fishing_v39(
        (request, false),
        accept_life_ward,
        accept_cant_block,
        accept_wildwood,
        accept_temporary_control,
        accept_cerberus,
        (accepted_statics, false),
    )
}

fn build_policy_observation_storage_common_fishing_v39(
    request: (PolicyObservationBuildV5<'_>, bool),
    accept_life_ward: bool,
    accept_cant_block: bool,
    accept_wildwood: bool,
    accept_temporary_control: bool,
    accept_cerberus: bool,
    accepted_statics: FamilyCapabilitiesWithFishingV40,
) -> Result<PolicyObservationStorageV6> {
    build_policy_observation_storage_common_fishing_v39_ajani_v42(
        (
            request.0,
            (request.1, false, false, false, false, false, false, false),
        ),
        accept_life_ward,
        accept_cant_block,
        accept_wildwood,
        accept_temporary_control,
        accept_cerberus,
        accepted_statics,
    )
}

fn build_policy_observation_storage_common_fishing_v39_ajani_v42(
    request: (PolicyObservationBuildV5<'_>, AcceptedPlanesV48),
    accept_life_ward: bool,
    accept_cant_block: bool,
    accept_wildwood: bool,
    accept_temporary_control: bool,
    accept_cerberus: bool,
    accepted_statics: FamilyCapabilitiesWithFishingV40,
) -> Result<PolicyObservationStorageV6> {
    build_policy_observation_storage_common_fishing_v39_conqueror_v49(
        (request.0, (request.1, false)),
        accept_life_ward,
        accept_cant_block,
        accept_wildwood,
        accept_temporary_control,
        accept_cerberus,
        accepted_statics,
    )
}

fn build_policy_observation_storage_common_fishing_v39_conqueror_v49(
    request: (PolicyObservationBuildV5<'_>, AcceptedPlanesV49),
    accept_life_ward: bool,
    accept_cant_block: bool,
    accept_wildwood: bool,
    accept_temporary_control: bool,
    accept_cerberus: bool,
    accepted_statics: FamilyCapabilitiesWithFishingV40,
) -> Result<PolicyObservationStorageV6> {
    build_policy_observation_storage_common_fishing_v39_conqueror_v49_fake_v50(
        request,
        accept_life_ward,
        accept_cant_block,
        accept_wildwood,
        accept_temporary_control,
        accept_cerberus,
        accepted_statics,
        false,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_policy_observation_storage_common_fishing_v39_conqueror_v49_fake_v50(
    request: (PolicyObservationBuildV5<'_>, AcceptedPlanesV49),
    accept_life_ward: bool,
    accept_cant_block: bool,
    accept_wildwood: bool,
    accept_temporary_control: bool,
    accept_cerberus: bool,
    accepted_statics: FamilyCapabilitiesWithFishingV40,
    accept_fake: bool,
    conqueror_proof: Option<&crate::conqueror_public_v49::ValidatedStateV49<'_>>,
) -> Result<PolicyObservationStorageV6> {
    crate::full_text_v1::refuse_legacy(request.0.state).map_err(RlContractError)?;
    if let Some(proof) = conqueror_proof {
        proof.require_state(request.0.state)?;
    }

    if !matches!(
        request.0.text_mode,
        ObservationTextModeV2::CallV62Artifact
            | ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::graveyard_return_public_v61::require_call_legacy_visible_v62(
            request.0.state,
            Some(request.0.acting_player),
        )
        .map_err(RlContractError)?;
    }
    if !matches!(
        request.0.text_mode,
        ObservationTextModeV2::GraveyardReturnV61Artifact
            | ObservationTextModeV2::CallV62Artifact
            | ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::graveyard_return_public_v61::require_legacy_visible(
            request.0.state,
            Some(request.0.acting_player),
        )
        .map_err(RlContractError)?;
    }
    if !matches!(
        request.0.text_mode,
        ObservationTextModeV2::NextFiveV59Artifact
            | ObservationTextModeV2::GraveyardReturnV61Artifact
            | ObservationTextModeV2::CallV62Artifact
            | ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::next_five_public_v59::require_legacy_visible(
            request.0.state,
            Some(request.0.acting_player),
        )
        .map_err(RlContractError)?;
    }

    if accept_fake {
        crate::fake_your_own_death_v50::public_v50::capture(request.0.state)?;
    } else {
        crate::fake_your_own_death_v50::public_v50::require_legacy_visible(
            request.0.state,
            Some(request.0.acting_player),
        )?;
    }
    let (request, (accepted_planes, accept_conqueror)) = request;
    if accept_conqueror {
        crate::conqueror_public_v49::validate_with_proof(request.state, conqueror_proof)?;
    } else {
        crate::bloodthirsty_conqueror_v49::require_legacy_visible(
            request.state,
            Some(request.acting_player),
        )
        .map_err(RlContractError)?;
    }
    let (
        request,
        (
            accept_akroma,
            accept_ajani,
            accept_faebloom,
            accept_divine,
            accept_hunter,
            accept_eaten,
            accept_panda,
            accept_season,
        ),
    ) = (request, accepted_planes);
    if !matches!(
        request.text_mode,
        ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::effect::liliana_dreadhorde_v1::require_legacy(
            request.state,
            Some(request.acting_player),
        )
        .map_err(RlContractError)?;
    }
    if !matches!(
        request.text_mode,
        ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::engine::tinybones_v72::require_legacy(request.state, Some(request.acting_player))
            .map_err(RlContractError)?;
    }
    if !matches!(
        request.text_mode,
        ObservationTextModeV2::ChandraV74Artifact | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::effect::chandra_flameshaper_v1::require_legacy(
            request.state,
            Some(request.acting_player),
        )
        .map_err(RlContractError)?;
    }
    if request.text_mode != ObservationTextModeV2::KaitoV75Artifact {
        crate::effect::kaito_cunning_v75::require_legacy(
            request.state,
            Some(request.acting_player),
        )
        .map_err(RlContractError)?;
    }
    if !matches!(
        request.text_mode,
        ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::engine::muldrotha_v1::require_legacy(request.state, Some(request.acting_player))
            .map_err(RlContractError)?;
    }
    if !matches!(
        request.text_mode,
        ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::effect::vivien_reid_v1::require_legacy(request.state, Some(request.acting_player))
            .map_err(RlContractError)?;
    }
    if !accept_akroma {
        crate::game_outcome_protection_v1::require_legacy_consumer_supported(
            request.state,
            Some(request.acting_player),
        )
        .map_err(RlContractError)?;
    }
    let (accepted_statics, accept_fishing) = accepted_statics;
    let (
        accept_authority,
        accept_extra_turn,
        accept_combat_rules,
        accept_banishing,
        accept_gourmand,
        accept_garruk,
        accept_crystal,
        accept_arahbo,
        accept_strongbox,
        accept_fiery,
        accept_krenko,
        accept_zul,
        accept_banner,
        accept_inspiration,
        accept_twinflame,
    ) = accepted_statics;
    if !accept_fishing && crate::fishing_pole_v39::lifecycle::requires_successor(request.state) {
        return Err(RlContractError(
            "Fishing Pole requires its unadmitted V39 transport".into(),
        ));
    }
    if accept_faebloom {
        crate::faebloom_trick_v43::validate_state(request.state).map_err(RlContractError)?;
    } else {
        crate::faebloom_trick_v43::require_legacy_supported(
            request.state,
            Some(request.acting_player),
        )
        .map_err(RlContractError)?;
    }
    refuse_unrepresented_twinflame(request.state, accept_twinflame)?;
    if !accept_inspiration && crate::inspiration_observation_v1::requires_successor(request.state) {
        return Err(RlContractError(
            "Inspiration union and mandatory bounds require V37".into(),
        ));
    }
    if !accept_banner && crate::heraldic_banner_v1::requires_successor(request.state) {
        return Err(RlContractError(
            "Banner requires selected V36 entry/color transport".into(),
        ));
    }
    if !accept_ajani && crate::ajani_full_v42::lifecycle::requires_successor(request.state) {
        return Err(RlContractError(
            "full Ajani requires distinct V42 transport".into(),
        ));
    }
    if !accept_krenko && crate::krenko_v1::requires_successor(request.state) {
        return Err(RlContractError(
            "Krenko requires selected V34 transport".into(),
        ));
    }
    if !accept_zul && crate::zul_ashur_v1::requires_successor(request.state) {
        return Err(RlContractError(
            "Zul requires selected V35 transport".into(),
        ));
    }
    if !accept_fiery && crate::fiery_annihilation_v1::requires_successor(request.state) {
        return Err(RlContractError(
            "Fiery requires selected V33 transport".into(),
        ));
    }
    if !accept_strongbox {
        crate::effect::exile_top_choose_v1::require_legacy_consumer_supported(request.state)
            .map_err(RlContractError)?;
    }
    if !accept_arahbo && crate::arahbo_v1::requires_successor(request.state) {
        return Err(RlContractError(
            "Arahbo requires V31 public/Human successor".into(),
        ));
    }
    if !accept_garruk && crate::garruks_uprising_v1::requires_successor(request.state) {
        return Err(RlContractError(
            "Garruk requires V30 public/Human successor".into(),
        ));
    }
    if !accept_gourmand && crate::vampire_gourmand_dispatch_v2::requires_successor(request.state) {
        return Err(RlContractError(
            "Gourmand requires its selected public/Human successor".into(),
        ));
    }
    if !accept_banishing && crate::banishing_light_v1::requires_successor(request.state) {
        return Err(RlContractError(
            "Banishing Light requires its selected public/Human successor".into(),
        ));
    }
    crate::eternal_cards_v1::owned_draws_v1::portent::refuse_legacy(request.state)
        .map_err(RlContractError)?;
    crate::eternal_cards_v1::owned_draws_v1::standstill::refuse_legacy(request.state)
        .map_err(RlContractError)?;
    crate::eternal_cards_v1::owned_draws_v1::bonder::refuse_legacy(request.state)
        .map_err(RlContractError)?;
    crate::eternal_cards_v1::owned_draws_v1::knowledge::refuse_legacy(request.state)
        .map_err(RlContractError)?;
    crate::eternal_cards_v1::owned_draws_v1::denial::refuse_legacy(request.state)
        .map_err(RlContractError)?;
    if !accept_crystal && crate::effect::crystal_prevention_v1::requires_successor(request.state) {
        return Err(RlContractError(
            "Crystal requires its selected public/Human successor".into(),
        ));
    }
    if !accept_combat_rules && crate::combat_static_rules_v1::requires_successor(request.state) {
        return Err(RlContractError(
            "printed combat statics require their selected successor".into(),
        ));
    }
    if !accept_authority && crate::authority_of_the_consuls_v1::requires_successor(request.state) {
        return Err(RlContractError(
            "Authority requires its selected public/Human successor".into(),
        ));
    }
    if !accept_cerberus && crate::cerberus_capture_v1::requires_successor(request.state) {
        return Err(RlContractError(
            "Cerberus requires its selected public/Human successor".into(),
        ));
    }
    if !accept_wildwood {
        crate::wildwood_capture_v1::refuse_legacy(request.state)?;
    }
    let PolicyObservationBuildV5 {
        state,
        surface,
        acting_player,
        step_index,
        physical_decision_id,
        substep_index,
        substep_count,
        text_mode,
    } = request;
    if substep_count == 0 || substep_index >= substep_count {
        return Err(RlContractError(format!(
            "invalid physical decision substep {substep_index}/{substep_count}"
        )));
    }
    let extensions = policy_observation_extensions_conqueror_inner_v49_fake_v50(
        state,
        acting_player,
        text_mode,
        accept_life_ward,
        accept_fishing,
        (accept_akroma, accept_faebloom, accept_hunter, accept_panda),
        accept_conqueror,
        accept_fake,
        conqueror_proof,
        if text_mode == ObservationTextModeV2::KaitoV75Artifact {
            surface.limited_appendix_v1()
        } else {
            LimitedAppendixV1::Legacy
        },
    )?;
    let (mut base, policy_surface_context) =
        build_policy_observation_parts_common_fishing_v39_conqueror_v49_fake_v50(
            state,
            surface,
            acting_player,
            step_index,
            text_mode,
            (
                (
                    accept_cant_block,
                    accept_temporary_control,
                    accept_extra_turn,
                    accept_banishing,
                    accept_gourmand,
                    accept_garruk,
                    accept_crystal,
                    accept_arahbo,
                    accept_strongbox,
                    accept_fiery,
                    accept_krenko,
                    accept_zul,
                    accept_banner,
                    accept_inspiration,
                    accept_twinflame,
                ),
                accept_fishing,
            ),
            (
                (
                    accept_akroma,
                    accept_ajani,
                    accept_faebloom,
                    accept_divine,
                    accept_hunter,
                    accept_eaten,
                    accept_panda,
                    accept_season,
                ),
                accept_conqueror,
            ),
            accept_fake,
            conqueror_proof,
        )?;
    if let Some(search) = &extensions.decision_local_library {
        let Some(PendingEffectChoiceSemanticV4::Targets { legal_targets, .. }) = base
            .projection
            .engine_context
            .pending_effect
            .as_mut()
            .and_then(|pending| pending.choice.as_mut())
        else {
            return Err(RlContractError(
                "decision-local library lost its search context".into(),
            ));
        };
        let ordinal = |target: &TargetRefV1| -> Result<usize> {
            let TargetRefV1::Object { object } = target else {
                return Err(RlContractError(
                    "library search has a non-card target".into(),
                ));
            };
            search
                .cards
                .iter()
                .position(|card| card.stable == *object)
                .ok_or_else(|| RlContractError("library target has no decision-local card".into()))
        };
        let mut ordered = legal_targets
            .iter()
            .map(|target| Ok((ordinal(target)?, target.clone())))
            .collect::<Result<Vec<_>>>()?;
        ordered.sort_by_key(|(index, _)| *index);
        *legal_targets = ordered.into_iter().map(|(_, target)| target).collect();
    }
    Ok(PolicyObservationStorageV6 {
        kernel_version: base.kernel_version,
        surface_version: base.surface_version,
        policy_surface_version: POLICY_SURFACE_VERSION,
        card_db_hash: base.card_db_hash,
        acting_player: base.acting_player,
        step_index,
        physical_decision_id,
        substep_index,
        substep_count,
        projection: PublicObservationProjectionV5 {
            poison_counters: public_poison_counters_v1(state),
            ninja_emblems: crate::standard_cards_v1::ninja_emblems(state),
            poison_prevention: {
                let flags = [
                    state.players[0].poison_prevention_v1.0,
                    state.players[1].poison_prevention_v1.0,
                ];
                flags.iter().any(|x| *x).then_some(flags)
            },
            creatures_attacked_this_turn: (state.creatures_attacked_this_turn_v1() != 0)
                .then(|| state.creatures_attacked_this_turn_v1()),
            restricted_mana: public_restricted_mana_v1(
                state,
                text_mode,
                surface.limited_appendix_v1(),
            )?,
            surface: base.projection,
            policy_surface_context,
            foundations_combat: public_foundations_combat_v1(state)?,
            london_mulligans: public_london_mulligans_v1(state),
            public_shroud: None,
            meddling_mage_names: None,
            copy_entry: None,
            text_color_changes: None,
            turn_schedule: None,
            ward_payments: None,
            staged_escape: None,
        },
        own_hand: base.own_hand,
        known_library_cards: base.known_library_cards,
        known_hand_cards: base.known_hand_cards,
        known_face_down_cards: base.known_face_down_cards,
        extensions,
    })
}

/// Typed public successor for life-payment Ward. Frozen model encodings
/// require their own successor before they may consume this transport.
#[allow(clippy::too_many_arguments)]
pub fn observe_policy_v8(
    state: &GameState,
    surface: &PolicySurfaceV5,
    acting_player: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep_index: u32,
    substep_count: u32,
) -> Result<crate::policy_observation_v8::ObservationV8> {
    crate::elenda_public_v52::require_legacy_visible(state, Some(acting_player))
        .map_err(RlContractError)?;
    let base = build_policy_observation_common_v6(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player,
            step_index,
            physical_decision_id,
            substep_index,
            substep_count,
            text_mode: ObservationTextModeV2::FullArtifact,
        },
        true,
    )?;
    let mut observation =
        crate::policy_observation_v8::ObservationV8::from_base(state, acting_player, base)?;
    let mut value = serde_json::to_value(&observation)?;
    value
        .as_object_mut()
        .ok_or_else(|| RlContractError("V8 observation is not an object".into()))?
        .remove("visible_projection_hash");
    observation.visible_projection_hash = stable_hash_json(&value)?;
    Ok(observation)
}

/// V8 native input omits forbidden text and the artifact-only JSON hash.
/// The common builder supplies storage, then the V8 producer validates its
/// own life Ward and captured-source authority before publication.
#[allow(clippy::too_many_arguments)]
pub(crate) fn observe_policy_v8_unhashed_for_flat_policy(
    state: &GameState,
    surface: &PolicySurfaceV5,
    acting_player: PlayerId,
    step_index: u64,
    physical_decision_id: u64,
    substep_index: u32,
    substep_count: u32,
) -> Result<crate::policy_observation_v8::ObservationV8> {
    crate::elenda_public_v52::require_legacy_visible(state, Some(acting_player))
        .map_err(RlContractError)?;
    let base = build_policy_observation_common_v6(
        PolicyObservationBuildV5 {
            state,
            surface,
            acting_player,
            step_index,
            physical_decision_id,
            substep_index,
            substep_count,
            text_mode: ObservationTextModeV2::FlatForbiddenElided,
        },
        true,
    )?;
    crate::policy_observation_v8::ObservationV8::from_base(state, acting_player, base)
}

/// The action cache needs the same versioned authority once per decision,
/// without constructing an observation or exposing private engine state.
pub(crate) fn policy_observation_extensions_v6(
    state: &GameState,
    acting_player: PlayerId,
) -> Result<PolicyObservationExtensionsV6> {
    policy_observation_extensions_with_text_v6(
        state,
        acting_player,
        ObservationTextModeV2::FlatForbiddenElided,
    )
}

/// Common extension storage used by the explicit Human V8 session path.
/// This carries normalization authority, not a V6 observation or scorer
/// identity. Life-payment fields remain in the complete typed V8 input.
pub(crate) fn policy_observation_extensions_common_for_human_v8(
    state: &GameState,
    acting_player: PlayerId,
) -> Result<PolicyObservationExtensionsV6> {
    policy_observation_extensions_common_v6(
        state,
        acting_player,
        ObservationTextModeV2::FlatForbiddenElided,
        true,
    )
}

pub(crate) fn policy_observation_extensions_fishing_v39(
    state: &GameState,
    actor: PlayerId,
) -> Result<PolicyObservationExtensionsV6> {
    policy_observation_extensions_common_v6_fishing_v39(
        state,
        actor,
        ObservationTextModeV2::FlatForbiddenElided,
        true,
        true,
    )
}

// Retain the committed V40 join API; its per-item dispatcher now handles both
// authenticated Fishing and copied Heartfire sources without widening V39.
pub(crate) fn policy_observation_extensions_fishing_union_v40(
    state: &GameState,
    actor: PlayerId,
) -> Result<PolicyObservationExtensionsV6> {
    policy_observation_extensions_union_inner_v40(
        state,
        actor,
        ObservationTextModeV2::FlatForbiddenElided,
        true,
        true,
        (true, false, false, false),
    )
}
pub(crate) fn policy_observation_extensions_faebloom_v43(
    state: &GameState,
    actor: PlayerId,
) -> Result<PolicyObservationExtensionsV6> {
    policy_observation_extensions_union_inner_v40(
        state,
        actor,
        ObservationTextModeV2::FlatForbiddenElided,
        true,
        true,
        (true, true, false, false),
    )
}
pub(crate) fn policy_observation_extensions_eaten_v46(
    state: &GameState,
    actor: PlayerId,
) -> Result<PolicyObservationExtensionsV6> {
    crate::eaten_public_v46::validate_state(state).map_err(RlContractError)?;
    policy_observation_extensions_hunter_v45(state, actor)
}
pub(crate) fn policy_observation_extensions_panda_v47(
    state: &GameState,
    actor: PlayerId,
) -> Result<PolicyObservationExtensionsV6> {
    crate::eaten_public_v46::validate_state(state).map_err(RlContractError)?;
    crate::high_society_hunter_custody_v45::validate(state).map_err(RlContractError)?;
    crate::fiendish_panda_v1::custody::validate(state).map_err(RlContractError)?;
    policy_observation_extensions_union_inner_v40(
        state,
        actor,
        ObservationTextModeV2::FlatForbiddenElided,
        true,
        true,
        (true, true, true, true),
    )
}
pub(crate) fn policy_observation_extensions_hunter_v45(
    state: &GameState,
    actor: PlayerId,
) -> Result<PolicyObservationExtensionsV6> {
    crate::high_society_hunter_custody_v45::validate(state).map_err(RlContractError)?;
    policy_observation_extensions_union_inner_v40(
        state,
        actor,
        ObservationTextModeV2::FlatForbiddenElided,
        true,
        true,
        (true, true, true, false),
    )
}

fn policy_observation_extensions_with_text_v6(
    state: &GameState,
    acting_player: PlayerId,
    text_mode: ObservationTextModeV2,
) -> Result<PolicyObservationExtensionsV6> {
    policy_observation_extensions_common_v6(state, acting_player, text_mode, false)
}

fn policy_observation_extensions_common_v6(
    state: &GameState,
    acting_player: PlayerId,
    text_mode: ObservationTextModeV2,
    accept_life_ward: bool,
) -> Result<PolicyObservationExtensionsV6> {
    policy_observation_extensions_common_v6_fishing_v39(
        state,
        acting_player,
        text_mode,
        accept_life_ward,
        false,
    )
}
fn policy_observation_extensions_common_v6_fishing_v39(
    state: &GameState,
    acting_player: PlayerId,
    text_mode: ObservationTextModeV2,
    accept_life_ward: bool,
    accept_fishing: bool,
) -> Result<PolicyObservationExtensionsV6> {
    policy_observation_extensions_union_inner_v40(
        state,
        acting_player,
        text_mode,
        accept_life_ward,
        accept_fishing,
        (false, false, false, false),
    )
}
fn policy_observation_extensions_union_inner_v40(
    state: &GameState,
    acting_player: PlayerId,
    text_mode: ObservationTextModeV2,
    accept_life_ward: bool,
    accept_fishing: bool,
    accepted_sources: HistoricalSourcesV47,
) -> Result<PolicyObservationExtensionsV6> {
    policy_observation_extensions_conqueror_inner_v49(
        state,
        acting_player,
        text_mode,
        accept_life_ward,
        accept_fishing,
        accepted_sources,
        false,
    )
}

fn policy_observation_extensions_conqueror_inner_v49(
    state: &GameState,
    acting_player: PlayerId,
    text_mode: ObservationTextModeV2,
    accept_life_ward: bool,
    accept_fishing: bool,
    accepted_sources: HistoricalSourcesV47,
    accept_conqueror: bool,
) -> Result<PolicyObservationExtensionsV6> {
    policy_observation_extensions_conqueror_inner_v49_fake_v50(
        state,
        acting_player,
        text_mode,
        accept_life_ward,
        accept_fishing,
        accepted_sources,
        accept_conqueror,
        false,
        None,
        LimitedAppendixV1::Legacy,
    )
}

#[allow(clippy::too_many_arguments)]
fn policy_observation_extensions_conqueror_inner_v49_fake_v50(
    state: &GameState,
    acting_player: PlayerId,
    text_mode: ObservationTextModeV2,
    accept_life_ward: bool,
    accept_fishing: bool,
    accepted_sources: HistoricalSourcesV47,
    accept_conqueror: bool,
    accept_fake: bool,
    conqueror_proof: Option<&crate::conqueror_public_v49::ValidatedStateV49<'_>>,
    private_scope: LimitedAppendixV1,
) -> Result<PolicyObservationExtensionsV6> {
    if let Some(proof) = conqueror_proof {
        proof.require_state(state)?;
    }
    validate_copy_prefix_for_mode_v1(state, text_mode, private_scope)?;
    if !matches!(
        text_mode,
        ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::engine::time_stop_v1::refuse_legacy(state).map_err(RlContractError)?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::effect::genesis_wave_v1::refuse_legacy(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if text_mode != ObservationTextModeV2::KaitoV75Artifact
        || !private_scope.includes(LimitedAppendixV1::ThousandYearStorm)
    {
        crate::effect::thousand_year_storm_v1::refuse_legacy(state).map_err(RlContractError)?;
    }
    if text_mode != ObservationTextModeV2::KaitoV75Artifact
        || !private_scope.includes(LimitedAppendixV1::Curator)
    {
        crate::effect::curator_v1::refuse_legacy(state).map_err(RlContractError)?;
    }
    if text_mode != ObservationTextModeV2::KaitoV75Artifact
        || !private_scope.includes(LimitedAppendixV1::Loot)
    {
        crate::effect::loot_v1::refuse_legacy(state).map_err(RlContractError)?;
    }

    if !matches!(
        text_mode,
        ObservationTextModeV2::CallV62Artifact
            | ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::graveyard_return_public_v61::require_call_legacy_visible_v62(
            state,
            Some(acting_player),
        )
        .map_err(RlContractError)?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::GraveyardReturnV61Artifact
            | ObservationTextModeV2::CallV62Artifact
            | ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::graveyard_return_public_v61::require_legacy_visible(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if !matches!(
        text_mode,
        ObservationTextModeV2::NextFiveV59Artifact
            | ObservationTextModeV2::GraveyardReturnV61Artifact
            | ObservationTextModeV2::CallV62Artifact
            | ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::next_five_public_v59::require_legacy_visible(state, Some(acting_player))
            .map_err(RlContractError)?;
    }

    if !matches!(
        text_mode,
        ObservationTextModeV2::RavenousV51Artifact
            | ObservationTextModeV2::PreparedV57Artifact
            | ObservationTextModeV2::NextFiveV59Artifact
            | ObservationTextModeV2::GraveyardReturnV61Artifact
            | ObservationTextModeV2::CallV62Artifact
            | ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::ravenous_amulet_v1::require_legacy_consumer(state, Some(acting_player))
            .map_err(RlContractError)?;
    }
    if accept_fake {
        crate::fake_your_own_death_v50::public_v50::capture(state)?;
    } else {
        crate::fake_your_own_death_v50::public_v50::require_legacy_visible(
            state,
            Some(acting_player),
        )?;
    }
    let (accept_akroma, accept_faebloom, accept_hunter, accept_panda) = accepted_sources;
    let pending = state
        .engine
        .pending_effect
        .as_ref()
        .map(|pending| &pending.resolving_item);
    if !accept_life_ward
        && state.stack.iter().chain(pending).any(|item| {
            matches!(
                item.inline_effect.as_ref(),
                Some(crate::effect::EffectOp::CounterUnlessPaysLifeWithChoice { .. })
            )
        })
    {
        return Err(RlContractError(
            "life-payment Ward requires its typed observation successor".into(),
        ));
    }
    let pending_cast_object_cost = if let Some(pending) = &state.engine.pending_cast {
        engine::validate_pending_cast(state, pending).map_err(RlContractError)?;
        if pending.source_contract.cast_method == CastMethodV4::Escape {
            let definition = CARD_DEFS
                .get(pending.source_contract.card_def as usize)
                .ok_or_else(|| RlContractError("Escape source definition is absent".into()))?;
            let escape = if pending.source_contract.breach_escape() {
                crate::eternal_lurrus_v1::granted_escape_cost(definition)
            } else {
                definition.escape.as_ref().map(|escape| escape.cost)
            }
            .ok_or_else(|| RlContractError("Escape cost definition is absent".into()))?;
            let required_count = escape
                .iter()
                .find_map(|component| match component {
                    crate::card_def::CostComponent::ExileOtherCardsFromOwnGraveyard(count) => {
                        Some(u32::from(*count))
                    }
                    _ => None,
                })
                .ok_or_else(|| RlContractError("Escape exile cost is absent".into()))?;
            let mut seen = HashSet::new();
            let selected = pending
                .sacrifice_chosen
                .iter()
                .map(|&id| {
                    let reference = card_ref(state, id)?;
                    if id == pending.spell
                        || !seen.insert(id)
                        || reference.owner != pending.controller.into()
                        || reference.zone != Zone::Graveyard
                        || !state.players[pending.controller.index()]
                            .graveyard
                            .contains(&id)
                    {
                        return Err(RlContractError("invalid Escape selection prefix".into()));
                    }
                    Ok(reference)
                })
                .collect::<Result<Vec<_>>>()?;
            let selected_count = u32::try_from(selected.len())
                .map_err(|_| RlContractError("Escape prefix exceeds u32".into()))?;
            let remaining_count = required_count
                .checked_sub(selected_count)
                .ok_or_else(|| RlContractError("Escape prefix exceeds its cost".into()))?;
            Some(PendingCastObjectCostV6 {
                source: card_ref(state, pending.spell)?,
                controller: pending.controller.into(),
                cast_method: CastMethodV4::Escape,
                cost_kind: CostKind::ExileFromGraveyard,
                required_count,
                selected,
                remaining_count,
            })
        } else {
            None
        }
    } else {
        None
    };

    let pending_chosen_creature_cost = state
        .engine
        .pending_cast
        .as_ref()
        .filter(|pending| pending.controller == acting_player)
        .and_then(|pending| {
            pending
                .chosen_creature_cost_zone
                .map(|zone| (pending, zone))
        })
        .map(|(pending, selected_zone)| {
            Ok::<_, RlContractError>(PendingChosenCreatureCostV6 {
                source: card_ref(state, pending.spell)?,
                controller: pending.controller.into(),
                selected_zone,
            })
        })
        .transpose()?;
    let mut finalized_chosen_creature_costs = Vec::new();
    let mut historical_public_sources = Vec::new();
    let mut queued_ward_payments = Vec::new();
    let ward_payment = |item: &StackItem| -> Result<Option<WardPaymentV6>> {
        crate::effect::validated_ward_observation_targeter(state, item)
            .map_err(RlContractError)?
            .map(|(targeter, generic)| {
                let index = state
                    .stack
                    .iter()
                    .position(|live| live.v4.stack_item_id == targeter.v4.stack_item_id)
                    .ok_or_else(|| {
                        RlContractError("Ward targeter lost public stack membership".into())
                    })?;
                Ok(WardPaymentV6 {
                    targeting_stack_index: u32::try_from(index)
                        .map_err(|_| RlContractError("Ward targeter index exceeds u32".into()))?,
                    payer: targeter.controller.into(),
                    generic,
                })
            })
            .transpose()
    };
    let show_and_tell_hand = show_and_tell_hand_projection(state)?;
    let pending_effect = state
        .engine
        .pending_effect
        .as_ref()
        .or(show_and_tell_hand.as_ref());
    for (index, item) in state.stack.iter().enumerate() {
        let resolving = pending_effect.is_some_and(|pending| {
            pending.resolving_item.v4.stack_item_id == item.v4.stack_item_id
        });
        if let Some(payment) = if resolving { None } else { ward_payment(item)? } {
            queued_ward_payments.push(QueuedWardPaymentV6 {
                stack_index: u32::try_from(index)
                    .map_err(|_| RlContractError("Ward trigger index exceeds u32".into()))?,
                payment,
            });
        }
        // stack_source_ref validates the independent finalized cast binding,
        // including equality with the complete paid-cost record and its LKI.
        if item.kind == StackItemKind::Spell {
            let source = stack_source_ref_conqueror_v49_fake_v50(
                state,
                item,
                accept_fishing,
                (accept_akroma, accept_faebloom, accept_hunter, accept_panda),
                accept_conqueror,
                accept_fake,
                text_mode.complete_source_scope(),
                conqueror_proof,
            )?;
            let chosen_creature_cost = CARD_DEFS[source.card_db_id as usize].additional_cost
                .is_some_and(|cost| cost.iter().any(|component| matches!(component,
                    crate::card_def::CostComponent::ChooseControlledCreatureOrRevealCreatureCardFromHand)));
            for paid in item
                .v4
                .paid_cost_refs
                .iter()
                .filter(|paid| chosen_creature_cost && paid.visible_to(acting_player))
            {
                let power_lki = paid.power_lki.ok_or_else(|| {
                    RlContractError("chosen-creature cost lost its recorded power".into())
                })?;
                finalized_chosen_creature_costs.push(FinalizedChosenCreatureCostV6 {
                    stack_index: u32::try_from(index)
                        .map_err(|_| RlContractError("stack index exceeds u32".into()))?,
                    source: source.clone(),
                    chosen: paid_cost_card_refs(state, &[*paid], acting_player)[0].clone(),
                    power_lki,
                });
            }
        }
        if item.kind != StackItemKind::Spell {
            historical_public_sources.push(HistoricalPublicSourceV6 {
                context: HistoricalSourceContextV6::Stack {
                    stack_index: u32::try_from(index)
                        .map_err(|_| RlContractError("stack index exceeds u32".into()))?,
                },
                source: stack_source_ref_conqueror_v49_fake_v50(
                    state,
                    item,
                    accept_fishing,
                    (accept_akroma, accept_faebloom, accept_hunter, accept_panda),
                    accept_conqueror,
                    accept_fake,
                    text_mode.complete_source_scope(),
                    conqueror_proof,
                )?,
                stack_item_kind: item.kind.into(),
            });
        }
    }
    let mut decision_local_library = None;
    let mut pending_ward_payment = None;
    if let Some(pending) = pending_effect {
        crate::effect::validate_pending_effect_choice(state).map_err(RlContractError)?;
        if matches!(
            pending.choice.as_ref(),
            Some(crate::effect::PendingEffectChoice::ChooseBoolean {
                purpose: crate::effect::EffectBooleanChoicePurpose::CounterUnlessPaysGeneric { .. },
                ..
            })
        ) {
            pending_ward_payment =
                Some(ward_payment(&pending.resolving_item)?.ok_or_else(|| {
                    RlContractError("pending Ward payment has no live bound targeter".into())
                })?);
        }
        historical_public_sources.push(HistoricalPublicSourceV6 {
            context: HistoricalSourceContextV6::PendingEffect,
            source: stack_source_ref_conqueror_v49_fake_v50(
                state,
                &pending.resolving_item,
                accept_fishing,
                (accept_akroma, accept_faebloom, accept_hunter, accept_panda),
                accept_conqueror,
                accept_fake,
                text_mode.complete_source_scope(),
                conqueror_proof,
            )?,
            stack_item_kind: pending.resolving_item.kind.into(),
        });
        if let Some(crate::effect::PendingEffectChoice::SelectTargets {
            player,
            selected,
            legal,
            purpose,
            ..
        }) = &pending.choice
        {
            use crate::effect::EffectTargetSelectionPurpose;
            let library_owner = match purpose {
                EffectTargetSelectionPurpose::SearchLibraryToHand { player, .. }
                | EffectTargetSelectionPurpose::SearchLibraryToHandMany { player, .. }
                | EffectTargetSelectionPurpose::SearchLibraryCardsToDestination {
                    player, ..
                }
                | EffectTargetSelectionPurpose::SearchLibraryToBattlefieldTapped {
                    player, ..
                } => Some(*player),
                _ => None,
            };
            if *player == acting_player {
                if let Some(library_owner) = library_owner {
                    let mut seen = HashSet::new();
                    let mut cards = Vec::new();
                    for candidate in selected.iter().chain(legal.iter()) {
                        let Target::Object(id) = candidate.target else {
                            return Err(RlContractError("library search names a non-card".into()));
                        };
                        let object = state.objects.try_get(id).ok_or_else(|| {
                            RlContractError("library search card is absent".into())
                        })?;
                        if object.owner != library_owner
                            || object.zone != Zone::Library
                            || !state.players[library_owner.index()].library.contains(&id)
                            || candidate.expected_object.is_none_or(|binding| {
                                binding.object != id
                                    || binding.expected_zone != Zone::Library
                                    || binding.expected_zone_change_count
                                        != object.zone_change_count
                            })
                        {
                            return Err(RlContractError(
                                "invalid decision-local library card".into(),
                            ));
                        }
                        if seen.insert(id) {
                            if !matches!(
                                text_mode,
                                ObservationTextModeV2::RavenousV51Artifact
                                    | ObservationTextModeV2::PreparedV57Artifact
                                    | ObservationTextModeV2::NextFiveV59Artifact
                                    | ObservationTextModeV2::GraveyardReturnV61Artifact
                                    | ObservationTextModeV2::CallV62Artifact
                                    | ObservationTextModeV2::EndTurnV68Artifact
                                    | ObservationTextModeV2::GenesisWaveV69Artifact
                                    | ObservationTextModeV2::VivienV70Artifact
                                    | ObservationTextModeV2::MuldrothaV71Artifact
                                    | ObservationTextModeV2::TinybonesV72Artifact
                                    | ObservationTextModeV2::LilianaV73Artifact
                                    | ObservationTextModeV2::ChandraV74Artifact
                                    | ObservationTextModeV2::KaitoV75Artifact
                            ) && crate::ravenous_amulet_v1::definition(object.card_def)
                            {
                                return Err(RlContractError(
                                    "known Ravenous search candidate requires V51".into(),
                                ));
                            }
                            cards.push(private_card(state, id, text_mode, private_scope)?);
                        }
                    }
                    // Only observable card identity determines class order.
                    // The selected prefix is visible and distinguishes copies.
                    // Arena ids break ties inside indistinguishable classes
                    // for private authority; scorers must erase that tie-break.
                    cards.sort_by_key(|card| {
                        (
                            card.stable.card_db_id,
                            card.stable.owner as u8,
                            card.stable.controller as u8,
                            selected
                                .iter()
                                .position(|target| {
                                    matches!(target.target,
                                Target::Object(id) if id.0 == card.stable.arena_id)
                                })
                                .unwrap_or(usize::MAX),
                            card.stable.arena_id,
                        )
                    });
                    decision_local_library = Some(DecisionLocalLibraryV6 {
                        chooser: (*player).into(),
                        library_owner: library_owner.into(),
                        cards,
                    });
                }
            }
        }
    }
    if let Some(pending) = state
        .engine
        .pending_spell_copy
        .as_ref()
        .filter(|pending| pending.stage == engine::SpellCopyStage::Copy)
    {
        let parent =
            engine::validate_pending_spell_copy(state, pending).map_err(RlContractError)?;
        historical_public_sources.push(HistoricalPublicSourceV6 {
            context: HistoricalSourceContextV6::PendingEffect,
            source: card_ref(state, parent.source)?,
            stack_item_kind: StackItemKindV2::Spell,
        });
    }
    Ok(PolicyObservationExtensionsV6 {
        pending_cast_object_cost,
        decision_local_library,
        historical_public_sources,
        pending_chosen_creature_cost,
        finalized_chosen_creature_costs,
        pending_ward_payment,
        queued_ward_payments,
    })
}

/// V6 commits every field except the commitment field itself, using canonical
/// JSON object-key order. V5's original field-order hash is left untouched.
fn visible_projection_hash_v6(observation: &ObservationV6) -> Result<u64> {
    let mut value = serde_json::to_value(observation)?;
    value
        .as_object_mut()
        .expect("observation is an object")
        .remove("visible_projection_hash");
    stable_hash_json(&value)
}

fn policy_surface_context_v5(
    state: &GameState,
    context: PolicySurfaceContextIdsV5,
) -> Result<PolicySurfaceContextV5> {
    let private_combat_selection = context
        .private_combat_selection
        .map(|private| {
            Ok::<PrivateCombatSelectionV5, RlContractError>(PrivateCombatSelectionV5 {
                attacker: private.attacker.map(|id| card_ref(state, id)).transpose()?,
                candidate_index: private.candidate_index,
                candidate_count: private.candidate_count,
                selected: private
                    .selected
                    .into_iter()
                    .map(|id| card_ref(state, id))
                    .collect::<Result<Vec<_>>>()?,
                current_candidate: card_ref(state, private.current_candidate)?,
                remaining_after_current: private
                    .remaining_after_current
                    .into_iter()
                    .map(|id| card_ref(state, id))
                    .collect::<Result<Vec<_>>>()?,
            })
        })
        .transpose()?;
    Ok(PolicySurfaceContextV5 {
        current_stage: context.current_stage,
        private_combat_selection,
    })
}

pub fn make_legal_action_v1(
    selected_index: u32,
    semantic: ActionSemanticV1,
    display_text: Option<String>,
) -> Result<LegalActionV1> {
    refuse_divine_semantic_in_frozen_transport(&semantic)?;
    if let ActionSemanticV1::Ambiguous { reason } = &semantic {
        return Err(RlContractError(format!(
            "ambiguous legal action representation refused: {reason}"
        )));
    }
    let hash = stable_hash_json(&semantic)?;
    Ok(LegalActionV1 {
        schema_version: LEGAL_ACTION_SCHEMA_VERSION,
        selected_index,
        stable_id: format!("legal-action-v4:{hash:016x}"),
        semantic,
        display_text,
    })
}

pub fn make_legal_action_v5(
    selected_index: u32,
    semantic: ActionSemanticV1,
    display_text: Option<String>,
) -> Result<LegalActionV5> {
    #[cfg(test)]
    TEST_POLICY_V5_STABLE_ACTIONS.with(|calls| calls.set(calls.get().saturating_add(1)));

    validate_policy_action_semantic_v5(&semantic)?;
    let hash = stable_hash_json(&semantic)?;
    Ok(LegalActionV5 {
        schema_version: LEGAL_ACTION_SCHEMA_VERSION_V5,
        selected_index,
        stable_id: format!("legal-action-v5:{hash:016x}"),
        semantic,
        display_text,
    })
}

/// The policy surface's original candidates for `decision`: for a combat scan
/// step, always the `[include: false, include: true]` pair, which remains the
/// private origin contract. A policy is offered
/// [`policy_legal_action_candidates_v5`].
pub fn legal_action_candidates_v5(
    decision: &PolicyDecisionV5,
    state: &GameState,
) -> Result<Vec<PolicyLegalActionCandidateV5>> {
    legal_action_records_v5(core_policy_action_candidates_v5(decision, state)?)
}

/// The legal actions a policy is offered at `decision`: the original
/// candidates without any combat scan answer that leaves no legal completion
/// of the aggregate declaration (declining a goaded attacker, or a block that
/// can no longer end empty or reach the attacker's minimum). A step whose
/// other answer is infeasible offers its single legal answer at index 0.
pub fn policy_legal_action_candidates_v5(
    decision: &PolicyDecisionV5,
    surface: &PolicySurfaceV5,
    state: &GameState,
) -> Result<Vec<PolicyLegalActionCandidateV5>> {
    let mut core = core_policy_action_candidates_v5(decision, state)?;
    // An XMage combat decision's options are already exactly the feasible ones.
    if matches!(
        decision,
        PolicyDecisionV5::AttackerInclusion { .. } | PolicyDecisionV5::BlockerInclusion { .. }
    ) {
        let feasible = surface
            .feasible_scan_answers(state, decision)
            .map_err(RlContractError)?;
        core.retain(|candidate| match candidate.policy_action {
            PolicyActionV5::ChooseAttackerInclusion { include, .. }
            | PolicyActionV5::ChooseBlockerInclusion { include, .. } => {
                feasible[usize::from(include)]
            }
            _ => true,
        });
    }
    legal_action_records_v5(core)
}

fn legal_action_records_v5(
    core: Vec<CorePolicyActionCandidateV1>,
) -> Result<Vec<PolicyLegalActionCandidateV5>> {
    let out = core
        .into_iter()
        .enumerate()
        .map(|(selected_index, candidate)| {
            Ok(PolicyLegalActionCandidateV5 {
                record: make_legal_action_v5(
                    u32::try_from(selected_index).map_err(|_| {
                        RlContractError("policy action index exceeds u32".to_string())
                    })?,
                    candidate.semantic,
                    None,
                )?,
                policy_action: candidate.policy_action,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    ensure_unique_policy_action_ids(&out)?;
    Ok(out)
}

#[cfg(feature = "limited-fdn-fixtures")]
pub(crate) fn limited_trigger_order_candidates_v1(
    player: PlayerId,
    pending: &[crate::trigger::PendingTrigger],
    ordered_prefix: &[usize],
    state: &GameState,
) -> Result<Vec<PolicyLegalActionCandidateV5>> {
    legal_action_records_v5(hunter_trigger_order_candidates_v45(
        player,
        pending,
        ordered_prefix,
        state,
    )?)
}
#[cfg(feature = "limited-fdn-fixtures")]
pub(crate) fn hunter_trigger_order_candidates_v45(
    player: PlayerId,
    pending: &[crate::trigger::PendingTrigger],
    ordered_prefix: &[usize],
    state: &GameState,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    let mut selected = vec![false; pending.len()];
    for &index in ordered_prefix {
        let chosen = selected
            .get_mut(index)
            .ok_or_else(|| RlContractError("trigger prefix index is out of range".into()))?;
        if *chosen {
            return Err(RlContractError("trigger prefix repeats an index".into()));
        }
        *chosen = true;
    }
    let mut candidates = Vec::new();
    for (index, trigger) in pending.iter().enumerate() {
        if selected[index] {
            continue;
        }
        let mut order = ordered_prefix.to_vec();
        order.push(index);
        candidates.push(CorePolicyActionCandidateV1 {
            semantic: ActionSemanticV1::ChooseTriggerOrderNext {
                actor: player.into(),
                source: card_ref(state, trigger.source)?,
                trigger_index: index,
                ordered_prefix: ordered_prefix.to_vec(),
                pending_count: pending.len(),
            },
            policy_action: PolicyActionV5::Surface(SurfaceAction::Action(Action::OrderTriggers(
                order,
            ))),
        });
    }
    Ok(candidates)
}

pub(crate) fn core_policy_action_candidates_v5(
    decision: &PolicyDecisionV5,
    state: &GameState,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    crate::elenda_public_v52::require_legacy_visible(state, decision.actor(state))
        .map_err(RlContractError)?;
    core_policy_action_candidates_hunter_scoped_v45(decision, state, false)
}
/// Distinct V51 entry point. Prior consumer entry points retain their modes.
pub(crate) fn policy_observation_extensions_ravenous_v51(
    state: &GameState,
    actor: PlayerId,
) -> Result<PolicyObservationExtensionsV6> {
    crate::ravenous_observation_v51::validate_state(state).map_err(RlContractError)?;
    policy_observation_extensions_conqueror_inner_v49_fake_v50(
        state,
        actor,
        ObservationTextModeV2::RavenousV51Artifact,
        true,
        true,
        (true, true, true, true),
        true,
        true,
        None,
        LimitedAppendixV1::Legacy,
    )
}

/// Actions contain stable references rather than narrow public-card counters.
/// Validate the actual V51 world before reusing the unchanged family generator.
pub(crate) fn core_policy_action_candidates_ravenous_scoped_v51(
    decision: &PolicyDecisionV5,
    state: &GameState,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    crate::ravenous_observation_v51::validate_state(state).map_err(RlContractError)?;
    core_policy_action_candidates_fake_scoped_v50(decision, state, true, true, true, true)
}

pub(crate) fn policy_observation_extensions_fake_v50(
    state: &GameState,
    actor: PlayerId,
) -> Result<PolicyObservationExtensionsV6> {
    policy_observation_extensions_conqueror_inner_v49_fake_v50(
        state,
        actor,
        ObservationTextModeV2::FullArtifact,
        true,
        true,
        (true, true, true, true),
        true,
        true,
        None,
        LimitedAppendixV1::Legacy,
    )
}
pub(crate) fn policy_observation_extensions_conqueror_v49(
    state: &GameState,
    actor: PlayerId,
) -> Result<PolicyObservationExtensionsV6> {
    policy_observation_extensions_conqueror_inner_v49(
        state,
        actor,
        ObservationTextModeV2::FullArtifact,
        true,
        true,
        (true, true, true, true),
        true,
    )
}
pub(crate) fn core_policy_action_candidates_hunter_scoped_v45(
    decision: &PolicyDecisionV5,
    state: &GameState,
    accept_hunter: bool,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    core_policy_action_candidates_panda_scoped_v47(decision, state, accept_hunter, false)
}
pub(crate) fn core_policy_action_candidates_panda_scoped_v47(
    decision: &PolicyDecisionV5,
    state: &GameState,
    accept_hunter: bool,
    accept_panda: bool,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    core_policy_action_candidates_conqueror_scoped_v49(
        decision,
        state,
        accept_hunter,
        accept_panda,
        false,
    )
}

pub(crate) fn core_policy_action_candidates_conqueror_scoped_v49(
    decision: &PolicyDecisionV5,
    state: &GameState,
    accept_hunter: bool,
    accept_panda: bool,
    accept_conqueror: bool,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    core_policy_action_candidates_fake_scoped_v50(
        decision,
        state,
        accept_hunter,
        accept_panda,
        accept_conqueror,
        false,
    )
}

pub(crate) fn core_policy_action_candidates_fake_scoped_v50(
    decision: &PolicyDecisionV5,
    state: &GameState,
    accept_hunter: bool,
    accept_panda: bool,
    accept_conqueror: bool,
    accept_fake: bool,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    core_policy_action_candidates_next_five_scoped_v59(
        decision,
        state,
        accept_hunter,
        accept_panda,
        accept_conqueror,
        accept_fake,
        CommonProjectionScopeV42::ExistingV40,
    )
}
pub(crate) fn core_policy_action_candidates_next_five_scoped_v59(
    decision: &PolicyDecisionV5,
    state: &GameState,
    accept_hunter: bool,
    accept_panda: bool,
    accept_conqueror: bool,
    accept_fake: bool,
    scope: CommonProjectionScopeV42,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    if !matches!(
        scope,
        CommonProjectionScopeV42::CallV62
            | CommonProjectionScopeV42::EndTurnV68
            | CommonProjectionScopeV42::GenesisWaveV69
            | CommonProjectionScopeV42::VivienV70
            | CommonProjectionScopeV42::MuldrothaV71
            | CommonProjectionScopeV42::TinybonesV72
            | CommonProjectionScopeV42::LilianaV73
            | CommonProjectionScopeV42::ChandraV74
            | CommonProjectionScopeV42::KaitoV75
    ) {
        crate::graveyard_return_public_v61::require_call_legacy_visible_v62(
            state,
            decision.actor(state),
        )
        .map_err(RlContractError)?;
    }
    if !matches!(
        scope,
        CommonProjectionScopeV42::GraveyardReturnV61
            | CommonProjectionScopeV42::CallV62
            | CommonProjectionScopeV42::EndTurnV68
            | CommonProjectionScopeV42::GenesisWaveV69
            | CommonProjectionScopeV42::VivienV70
            | CommonProjectionScopeV42::MuldrothaV71
            | CommonProjectionScopeV42::TinybonesV72
            | CommonProjectionScopeV42::LilianaV73
            | CommonProjectionScopeV42::ChandraV74
            | CommonProjectionScopeV42::KaitoV75
    ) {
        crate::graveyard_return_public_v61::require_legacy_visible(state, decision.actor(state))
            .map_err(RlContractError)?;
    }
    if !matches!(
        scope,
        CommonProjectionScopeV42::NextFiveV59
            | CommonProjectionScopeV42::GraveyardReturnV61
            | CommonProjectionScopeV42::CallV62
            | CommonProjectionScopeV42::EndTurnV68
            | CommonProjectionScopeV42::GenesisWaveV69
            | CommonProjectionScopeV42::VivienV70
            | CommonProjectionScopeV42::MuldrothaV71
            | CommonProjectionScopeV42::TinybonesV72
            | CommonProjectionScopeV42::LilianaV73
            | CommonProjectionScopeV42::ChandraV74
            | CommonProjectionScopeV42::KaitoV75
    ) {
        crate::next_five_public_v59::require_legacy_visible(state, decision.actor(state))
            .map_err(RlContractError)?;
    }
    if accept_fake {
        crate::fake_your_own_death_v50::public_v50::capture(state)?;
    } else {
        crate::fake_your_own_death_v50::public_v50::require_legacy_visible(
            state,
            decision.actor(state),
        )?;
    }
    if accept_conqueror {
        crate::bloodthirsty_conqueror_v49::validate(state).map_err(RlContractError)?;
    } else {
        crate::bloodthirsty_conqueror_v49::require_legacy_visible(state, decision.actor(state))
            .map_err(RlContractError)?;
    }
    if accept_panda {
        crate::fiendish_panda_v1::custody::validate(state).map_err(RlContractError)?;
    }
    if accept_hunter {
        crate::high_society_hunter_custody_v45::validate(state).map_err(RlContractError)?;
    }
    if let PolicyDecisionV5::Surface(SurfaceDecision::Decision(
        Decision::ChooseFullRangeCastXValueV59 { player, spell },
    )) = decision
    {
        if !matches!(
            scope,
            CommonProjectionScopeV42::NextFiveV59
                | CommonProjectionScopeV42::GraveyardReturnV61
                | CommonProjectionScopeV42::CallV62
                | CommonProjectionScopeV42::EndTurnV68
                | CommonProjectionScopeV42::GenesisWaveV69
                | CommonProjectionScopeV42::VivienV70
                | CommonProjectionScopeV42::MuldrothaV71
                | CommonProjectionScopeV42::TinybonesV72
                | CommonProjectionScopeV42::LilianaV73
                | CommonProjectionScopeV42::ChandraV74
                | CommonProjectionScopeV42::KaitoV75
        ) {
            return Err(RlContractError(
                "full-range cast X requires its current successor".into(),
            ));
        }
        engine::validate_full_range_cast_x_v59(state, *player, *spell).map_err(RlContractError)?;
        let source = card_ref(state, *spell)?;
        return Ok((0..=u16::MAX)
            .map(|x_value| CorePolicyActionCandidateV1 {
                semantic: ActionSemanticV1::ChooseFullRangeCastXValueV59 {
                    actor: (*player).into(),
                    source: source.clone(),
                    x_value,
                },
                policy_action: PolicyActionV5::Surface(SurfaceAction::Action(
                    Action::ChooseEffectOption(x_value),
                )),
            })
            .collect());
    }
    let out: Vec<CorePolicyActionCandidateV1> = match decision {
        PolicyDecisionV5::Surface(surface_decision) => {
            core_surface_action_candidates_fake_scoped_v50(
                surface_decision,
                state,
                accept_hunter,
                accept_panda,
                accept_conqueror,
                accept_fake,
            )?
            .into_iter()
            .map(|candidate| CorePolicyActionCandidateV1 {
                semantic: candidate.semantic,
                policy_action: PolicyActionV5::Surface(candidate.surface_action),
            })
            .collect()
        }
        PolicyDecisionV5::AttackerInclusion {
            player, attacker, ..
        } => {
            let actor = (*player).into();
            let attacker_ref = card_ref(state, *attacker)?;
            [false, true]
                .into_iter()
                .map(|include| {
                    let semantic = ActionSemanticV1::ChooseAttackerInclusion {
                        actor,
                        attacker: attacker_ref.clone(),
                        include,
                    };
                    CorePolicyActionCandidateV1 {
                        semantic,
                        policy_action: PolicyActionV5::ChooseAttackerInclusion {
                            actor: *player,
                            attacker: *attacker,
                            include,
                        },
                    }
                })
                .collect()
        }
        PolicyDecisionV5::BlockerInclusion {
            player,
            attacker,
            blocker,
            ..
        } => {
            let actor = (*player).into();
            let attacker_ref = card_ref(state, *attacker)?;
            let blocker_ref = card_ref(state, *blocker)?;
            [false, true]
                .into_iter()
                .map(|include| {
                    let semantic = ActionSemanticV1::ChooseBlockerInclusion {
                        actor,
                        attacker: attacker_ref.clone(),
                        blocker: blocker_ref.clone(),
                        include,
                    };
                    CorePolicyActionCandidateV1 {
                        semantic,
                        policy_action: PolicyActionV5::ChooseBlockerInclusion {
                            actor: *player,
                            attacker: *attacker,
                            blocker: *blocker,
                            include,
                        },
                    }
                })
                .collect()
        }
        // XMage combat (`CombatDecisionsV1::Xmage`) reuses the inclusion
        // semantics, so net-8's action rows keep their width, and every
        // option of one decision gets a distinct row. No attack and an attack
        // on the defending player are the attacker-inclusion pair; an attack
        // on a planeswalker is the engine's attack-target semantic.
        PolicyDecisionV5::AttackerTarget {
            player,
            attacker,
            options,
            ..
        } => {
            let actor = (*player).into();
            let attacker_ref = card_ref(state, *attacker)?;
            let defending_player = Target::Player(player.opponent());
            options
                .iter()
                .map(|defender| {
                    let semantic = match defender {
                        None => ActionSemanticV1::ChooseAttackerInclusion {
                            actor,
                            attacker: attacker_ref.clone(),
                            include: false,
                        },
                        Some(target) if *target == defending_player => {
                            ActionSemanticV1::ChooseAttackerInclusion {
                                actor,
                                attacker: attacker_ref.clone(),
                                include: true,
                            }
                        }
                        Some(target) => ActionSemanticV1::ChooseAttackTarget {
                            actor,
                            attacker: attacker_ref.clone(),
                            target: target_ref(state, *target)?,
                        },
                    };
                    Ok(CorePolicyActionCandidateV1 {
                        semantic,
                        policy_action: PolicyActionV5::ChooseAttackerTarget {
                            actor: *player,
                            attacker: *attacker,
                            defender: *defender,
                        },
                    })
                })
                .collect::<Result<Vec<_>>>()?
        }
        // "B blocks A" is the blocker-inclusion semantic (A, B, include).
        // "B blocks nothing" is (B, B, exclude): the blocker fills its own
        // attacker slot, which no inclusion decision presents (both refs stay
        // required by the flat row), so the no-block row differs from every
        // block row in its include flag and from any inclusion row in its
        // attacker ref.
        PolicyDecisionV5::BlockerTarget {
            player,
            blocker,
            options,
            ..
        } => {
            let actor = (*player).into();
            let blocker_ref = card_ref(state, *blocker)?;
            options
                .iter()
                .map(|attacker| {
                    let (attacker_ref, include) = match attacker {
                        Some(attacker) => (card_ref(state, *attacker)?, true),
                        None => (blocker_ref.clone(), false),
                    };
                    Ok(CorePolicyActionCandidateV1 {
                        semantic: ActionSemanticV1::ChooseBlockerInclusion {
                            actor,
                            attacker: attacker_ref,
                            blocker: blocker_ref.clone(),
                            include,
                        },
                        policy_action: PolicyActionV5::ChooseBlockerTarget {
                            actor: *player,
                            blocker: *blocker,
                            attacker: *attacker,
                        },
                    })
                })
                .collect::<Result<Vec<_>>>()?
        }
    };
    validate_core_policy_action_candidates_v5(&out)?;
    Ok(out)
}

fn validate_policy_action_semantic_v5(semantic: &ActionSemanticV1) -> Result<()> {
    refuse_divine_semantic_in_frozen_transport(semantic)?;
    if matches!(
        semantic,
        ActionSemanticV1::ChooseEntryCreatureTypeV60 { .. }
    ) {
        return Err(RlContractError(
            "chosen creature type requires its declared Limited owner".into(),
        ));
    }
    if let ActionSemanticV1::Ambiguous { reason } = semantic {
        return Err(RlContractError(format!(
            "ambiguous legal action representation refused: {reason}"
        )));
    }
    if matches!(
        semantic,
        ActionSemanticV1::DeclareAttackers { .. }
            | ActionSemanticV1::DeclareBlockersForAttacker { .. }
    ) {
        return Err(RlContractError(
            "legacy aggregate combat semantic is forbidden on policy surface v5".to_string(),
        ));
    }
    Ok(())
}
fn refuse_divine_semantic_in_frozen_transport(semantic: &ActionSemanticV1) -> Result<()> {
    if matches!(
        semantic,
        ActionSemanticV1::ChooseFullRangeCastXValueV59 { .. }
            | ActionSemanticV1::ChooseDivineKickerV44 { .. }
            | ActionSemanticV1::ChooseDivineTargetV44 { .. }
            | ActionSemanticV1::FinishDivineTargetsV44 { .. }
    ) {
        return Err(RlContractError(
            "Divine V44 actions require their named successor".into(),
        ));
    }
    Ok(())
}

pub(crate) fn validate_core_policy_action_candidates_v5(
    actions: &[CorePolicyActionCandidateV1],
) -> Result<()> {
    for action in actions {
        validate_policy_action_semantic_v5(&action.semantic)?;
    }

    // Avoid a second allocation on ordinary small policy windows while still
    // keeping pathological trigger-order windows linear rather than quadratic.
    const LINEAR_SCAN_LIMIT: usize = 32;
    if actions.len() <= LINEAR_SCAN_LIMIT {
        for (index, action) in actions.iter().enumerate() {
            if actions[..index]
                .iter()
                .any(|prior| prior.semantic == action.semantic)
            {
                return Err(RlContractError(
                    "duplicate policy action semantic within one decision".to_string(),
                ));
            }
        }
    } else {
        let mut seen = HashSet::with_capacity(actions.len());
        for action in actions {
            if !seen.insert(&action.semantic) {
                return Err(RlContractError(
                    "duplicate policy action semantic within one decision".to_string(),
                ));
            }
        }
    }
    Ok(())
}

pub fn legal_action_candidates_v1(
    decision: &SurfaceDecision,
    state: &GameState,
) -> Result<Vec<LegalActionCandidateV1>> {
    let core = core_surface_action_candidates_v1(decision, state)?;
    let out = core
        .into_iter()
        .enumerate()
        .map(|(selected_index, candidate)| {
            Ok(LegalActionCandidateV1 {
                record: make_legal_action_v1(
                    u32::try_from(selected_index).map_err(|_| {
                        RlContractError("surface action index exceeds u32".to_string())
                    })?,
                    candidate.semantic,
                    None,
                )?,
                surface_action: candidate.surface_action,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    ensure_unique_action_ids(&out)?;
    Ok(out)
}

fn core_surface_action_candidates_v1(
    decision: &SurfaceDecision,
    state: &GameState,
) -> Result<Vec<CoreSurfaceActionCandidateV1>> {
    crate::graveyard_return_public_v61::require_legacy_visible(
        state,
        PolicyDecisionV5::Surface(decision.clone()).actor(state),
    )
    .map_err(RlContractError)?;
    crate::elenda_public_v52::require_legacy_visible(
        state,
        PolicyDecisionV5::Surface(decision.clone()).actor(state),
    )
    .map_err(RlContractError)?;
    core_surface_action_candidates_hunter_scoped_v45(decision, state, false)
}
fn core_surface_action_candidates_hunter_scoped_v45(
    decision: &SurfaceDecision,
    state: &GameState,
    accept_hunter: bool,
) -> Result<Vec<CoreSurfaceActionCandidateV1>> {
    core_surface_action_candidates_panda_scoped_v47(decision, state, accept_hunter, false)
}
fn core_surface_action_candidates_panda_scoped_v47(
    decision: &SurfaceDecision,
    state: &GameState,
    accept_hunter: bool,
    accept_panda: bool,
) -> Result<Vec<CoreSurfaceActionCandidateV1>> {
    core_surface_action_candidates_conqueror_scoped_v49(
        decision,
        state,
        accept_hunter,
        accept_panda,
        false,
    )
}

fn core_surface_action_candidates_conqueror_scoped_v49(
    decision: &SurfaceDecision,
    state: &GameState,
    accept_hunter: bool,
    accept_panda: bool,
    accept_conqueror: bool,
) -> Result<Vec<CoreSurfaceActionCandidateV1>> {
    core_surface_action_candidates_fake_scoped_v50(
        decision,
        state,
        accept_hunter,
        accept_panda,
        accept_conqueror,
        false,
    )
}

fn core_surface_action_candidates_fake_scoped_v50(
    decision: &SurfaceDecision,
    state: &GameState,
    accept_hunter: bool,
    accept_panda: bool,
    accept_conqueror: bool,
    accept_fake: bool,
) -> Result<Vec<CoreSurfaceActionCandidateV1>> {
    if accept_fake {
        crate::fake_your_own_death_v50::public_v50::capture(state)?;
    } else {
        crate::fake_your_own_death_v50::public_v50::require_legacy_visible(
            state,
            PolicyDecisionV5::Surface(decision.clone()).actor(state),
        )?;
    }
    if accept_conqueror {
        crate::bloodthirsty_conqueror_v49::validate(state).map_err(RlContractError)?;
    } else {
        crate::bloodthirsty_conqueror_v49::require_legacy_visible(
            state,
            PolicyDecisionV5::Surface(decision.clone()).actor(state),
        )
        .map_err(RlContractError)?;
    }
    if accept_panda {
        crate::fiendish_panda_v1::custody::validate(state).map_err(RlContractError)?;
    } else {
        crate::fiendish_panda_v1::require_legacy_supported(state, None).map_err(RlContractError)?;
    }
    if accept_hunter {
        crate::high_society_hunter_custody_v45::validate(state).map_err(RlContractError)?;
    } else {
        crate::high_society_hunter_v1::require_legacy_supported(state, None)
            .map_err(RlContractError)?;
    }
    let mut out = Vec::new();
    match decision {
        SurfaceDecision::Decision(decision) => match decision {
            Decision::CastSpellOrPass {
                player,
                castable_spells,
                mana_abilities,
                land_drops,
                activatable_abilities,
                plot_actions,
            } => {
                let actor = (*player).into();
                if !accept_panda {
                    crate::fiendish_panda_v1::require_legacy_supported(state, Some(*player))
                        .map_err(RlContractError)?;
                }
                if !accept_hunter {
                    crate::high_society_hunter_v1::require_legacy_supported(state, Some(*player))
                        .map_err(RlContractError)?;
                }
                for &id in castable_spells {
                    if CARD_DEFS[state.objects.get(id).card_def as usize].target_spec
                        == crate::card_def::TargetSpec::KickerControlledCreatures
                    {
                        return Err(RlContractError(
                            "variable cast targeting requires its legal-action successor".into(),
                        ));
                    }
                    push_action(
                        &mut out,
                        ActionSemanticV1::CastSpell {
                            actor,
                            source: card_ref(state, id)?,
                        },
                        SurfaceAction::Action(Action::CastSpell(id)),
                    )?;
                }
                for &id in mana_abilities {
                    for_each_mana_action(state, *player, actor, id, |semantic, action| {
                        push_action(&mut out, semantic, SurfaceAction::Action(action))
                    })?;
                }
                for &id in land_drops {
                    push_action(
                        &mut out,
                        ActionSemanticV1::PlayLand {
                            actor,
                            source: card_ref(state, id)?,
                        },
                        SurfaceAction::Action(Action::PlayLand(id)),
                    )?;
                }
                for &(id, ability_index) in activatable_abilities {
                    push_action(
                        &mut out,
                        if ability_index == 255 {
                            ActionSemanticV1::TurnFaceUp {
                                actor,
                                source: card_ref(state, id)?,
                            }
                        } else {
                            ActionSemanticV1::ActivateAbility {
                                actor,
                                source: card_ref(state, id)?,
                                ability_index,
                                granted_ability: GrantedAbilityPublicV1(public_granted_ability(
                                    crate::standard_cards_v1::capture_cauldron_grant(
                                        state,
                                        id,
                                        ability_index,
                                    ),
                                )),
                            }
                        },
                        SurfaceAction::Action(Action::ActivateAbility(id, ability_index)),
                    )?;
                }
                for &id in plot_actions {
                    push_action(
                        &mut out,
                        ActionSemanticV1::PlotSpell {
                            actor,
                            source: card_ref(state, id)?,
                        },
                        SurfaceAction::Action(Action::PlotSpell(id)),
                    )?;
                }
                push_action(
                    &mut out,
                    ActionSemanticV1::Pass { actor },
                    SurfaceAction::Action(Action::Pass),
                )?;
            }
            Decision::ChooseFullRangeCastXValueV59 { .. }
            | Decision::ChooseVariableCastTargets { .. }
            | Decision::ChooseVariableCastKicker { .. }
            | Decision::ChooseEntryColorV36 { .. }
            | Decision::ChooseEntryCreatureTypeV1 { .. }
            | Decision::ChooseEternalOpeningV1 { .. } => {
                return Err(RlContractError(
                    "variable cast targeting requires its legal-action successor".into(),
                ))
            }
            // The engine's catalog menu (wave S1k): public names, never a
            // hidden card. Each option answers with its index.
            Decision::ChooseMeddlingMageNameV1 {
                player,
                entry_ordinal,
                group,
                options,
            } => {
                let actor = (*player).into();
                let option_count = u16::try_from(options.len()).map_err(|_| {
                    RlContractError(
                        "Meddling Mage name menu exceeds the u16 option contract".into(),
                    )
                })?;
                for (option_index, option_text) in (0..option_count).zip(options) {
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseMeddlingMageNameV1 {
                            actor,
                            entry_ordinal: *entry_ordinal,
                            group: *group,
                            option_index,
                            option_count,
                            option_text: option_text.clone(),
                        },
                        SurfaceAction::Action(Action::ChooseEffectOption(option_index)),
                    )?;
                }
            }
            Decision::ChooseTargets {
                player,
                spell,
                remaining,
                legal_targets,
                can_finish,
            } => {
                let actor = (*player).into();
                let source = card_ref(state, *spell)?;
                for &target in legal_targets {
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseTarget {
                            actor,
                            source: source.clone(),
                            remaining: *remaining,
                            target: target_ref(state, target)?,
                        },
                        SurfaceAction::Action(Action::ChooseTarget(target)),
                    )?;
                }
                if *can_finish {
                    let selected_count = crate::engine::optional_targets_selected_count(
                        state, *spell,
                    )
                    .ok_or_else(|| {
                        RlContractError(
                            "optional cast target decision lost its pending cast".to_string(),
                        )
                    })?;
                    push_action(
                        &mut out,
                        ActionSemanticV1::FinishTargetSelection {
                            actor,
                            source,
                            selected_count,
                        },
                        SurfaceAction::Action(Action::FinishEffectSelection),
                    )?;
                }
            }
            Decision::ChooseCostTargets {
                player,
                source,
                cost_kind,
                remaining,
                candidates,
            } => {
                let actor = (*player).into();
                let source_ref = card_ref(state, *source)?;
                for &candidate in candidates {
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseCostTarget {
                            actor,
                            source: source_ref.clone(),
                            cost_kind: *cost_kind,
                            remaining: *remaining,
                            candidate: card_ref(state, candidate)?,
                        },
                        SurfaceAction::Action(Action::ChooseCostTarget(candidate)),
                    )?;
                }
            }
            Decision::ChooseCastMode {
                player,
                spell,
                options,
            } => {
                let actor = (*player).into();
                let source = card_ref(state, *spell)?;
                for &mode in options {
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseCastMode {
                            actor,
                            source: source.clone(),
                            mode,
                        },
                        SurfaceAction::Action(Action::ChooseCastMode(mode)),
                    )?;
                }
            }
            Decision::ChooseKicker { player, spell } => {
                let actor = (*player).into();
                let source = card_ref(state, *spell)?;
                for pay in [false, true] {
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseKicker {
                            actor,
                            source: source.clone(),
                            pay,
                        },
                        SurfaceAction::Action(Action::ChooseKicker(pay)),
                    )?;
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
                let actor = (*player).into();
                let source = card_ref(state, *spell)?;
                for &mode_index in legal_modes {
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseSpellMode {
                            actor,
                            source: source.clone(),
                            mode_index,
                            mode_count: *mode_count,
                        },
                        SurfaceAction::Action(
                            if matches!(decision, Decision::ChooseTriggerMode { .. }) {
                                Action::ChooseTriggerMode(mode_index)
                            } else {
                                Action::ChooseSpellMode(mode_index)
                            },
                        ),
                    )?;
                }
            }
            Decision::ChooseEffectOption {
                player,
                source,
                option_count,
            } => {
                let actor = (*player).into();
                let source = card_ref(state, *source)?;
                if let Some(pending) = state.engine.pending_spell_copy.as_ref() {
                    engine::validate_pending_spell_copy(state, pending).map_err(RlContractError)?;
                    if pending.stage != engine::SpellCopyStage::Copy
                        || pending.player != *player
                        || pending.resolving_source.0 != source.arena_id
                        || *option_count != 2
                    {
                        return Err(RlContractError(
                            "effect choice disagrees with the pending spell copy".into(),
                        ));
                    }
                }
                if let Some(pending) = state.engine.pending_land_play.as_ref() {
                    engine::validate_pending_land_play(state, pending).map_err(RlContractError)?;
                    if pending.controller != *player
                        || pending.source.0 != source.arena_id
                        || *option_count != 4
                    {
                        return Err(RlContractError(
                            "land color-choice decision disagrees with its staged source"
                                .to_string(),
                        ));
                    }
                    let legal_colors = [
                        ManaColor::W,
                        ManaColor::U,
                        ManaColor::B,
                        ManaColor::R,
                        ManaColor::G,
                    ]
                    .into_iter()
                    .filter(|color| *color != pending.excluded_color)
                    .collect::<Vec<_>>();
                    for (option_index, color) in legal_colors.into_iter().enumerate() {
                        let option_index =
                            u16::try_from(option_index).expect("four colors fit u16");
                        push_action(
                            &mut out,
                            ActionSemanticV1::ChooseEffectColor {
                                actor,
                                source: source.clone(),
                                color,
                            },
                            SurfaceAction::Action(Action::ChooseEffectOption(option_index)),
                        )?;
                    }
                } else if let Some(crate::effect::PendingEffectChoice::ChooseOption {
                    player: color_player,
                    options,
                    purpose:
                        crate::effect::EffectOptionChoicePurpose::ChooseColor { legal_colors, .. },
                    ..
                }) = state
                    .engine
                    .pending_effect
                    .as_ref()
                    .and_then(|pending| pending.choice.as_ref())
                {
                    if color_player != player
                        || options.len() != usize::from(*option_count)
                        || state.engine.pending_effect.as_ref().is_none_or(|pending| {
                            pending.resolving_item.source.0 != source.arena_id
                        })
                    {
                        return Err(RlContractError(
                            "effect color-choice decision disagrees with its continuation"
                                .to_string(),
                        ));
                    }
                    for (option_index, color) in legal_colors.iter().copied().enumerate() {
                        push_action(
                            &mut out,
                            ActionSemanticV1::ChooseEffectColor {
                                actor,
                                source: source.clone(),
                                color,
                            },
                            SurfaceAction::Action(Action::ChooseEffectOption(
                                u16::try_from(option_index)
                                    .expect("five colors fit the u16 option contract"),
                            )),
                        )?;
                    }
                } else if let Some(crate::effect::PendingEffectChoice::ChooseOption {
                    player: word_player,
                    options,
                    purpose:
                        crate::effect::EffectOptionChoicePurpose::ChooseTextColorWordV1 { stage, from },
                    ..
                }) = state
                    .engine
                    .pending_effect
                    .as_ref()
                    .and_then(|pending| pending.choice.as_ref())
                {
                    let Some(pending) = state.engine.pending_effect.as_ref() else {
                        return Err(RlContractError(
                            "text color-word decision lost its pending continuation".to_string(),
                        ));
                    };
                    let Some(colors) = crate::text_color_change_v1::choice_colors(*stage, *from)
                    else {
                        return Err(RlContractError(
                            "text color-word decision has inconsistent stage metadata".to_string(),
                        ));
                    };
                    let Some(&raw_target) = pending.ctx.targets.first() else {
                        return Err(RlContractError(
                            "text color-word decision is missing its target".to_string(),
                        ));
                    };
                    if word_player != player
                        || options.len() != usize::from(*option_count)
                        || colors.len() != options.len()
                        || pending.resolving_item.source.0 != source.arena_id
                    {
                        return Err(RlContractError(
                            "text color-word decision disagrees with its continuation".to_string(),
                        ));
                    }
                    let target = target_ref(state, raw_target)?;
                    for (option_index, color) in colors.into_iter().enumerate() {
                        let option_index = u16::try_from(option_index)
                            .expect("five colors fit the u16 option contract");
                        push_action(
                            &mut out,
                            ActionSemanticV1::ChooseTextColorWordV1 {
                                actor,
                                source: source.clone(),
                                target: target.clone(),
                                stage: *stage,
                                from: *from,
                                color,
                                option_index,
                                option_count: *option_count,
                            },
                            SurfaceAction::Action(Action::ChooseEffectOption(option_index)),
                        )?;
                    }
                } else if state.engine.spellbench_neutral_v1.choices
                    && *option_count == 1
                    && state.engine.pending_cast.as_ref().is_some_and(|pending| {
                        pending.controller == *player
                            && pending.spell.0 == source.arena_id
                            && pending.selected_x_v59().is_none()
                    })
                {
                    // The opt-in explicit X=0 prompt is a singleton numeric
                    // choice. Use the existing numeric feature kind so the
                    // pinned categorical encoder's >=2 contract stays intact.
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseEffectNumber {
                            actor,
                            source,
                            number: 0,
                            minimum: 0,
                            maximum: 0,
                        },
                        SurfaceAction::Action(Action::ChooseEffectOption(0)),
                    )?;
                } else {
                    for option_index in 0..*option_count {
                        push_action(
                            &mut out,
                            ActionSemanticV1::ChooseEffectOption {
                                actor,
                                source: source.clone(),
                                option_index,
                                option_count: *option_count,
                            },
                            SurfaceAction::Action(Action::ChooseEffectOption(option_index)),
                        )?;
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
                let actor = (*player).into();
                let source = card_ref(state, *source)?;
                for &target in legal_targets {
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseEffectTarget {
                            actor,
                            source: source.clone(),
                            target: target_ref(state, target)?,
                            selected_count: *selected_count,
                            min_targets: *min_targets,
                            max_targets: *max_targets,
                        },
                        SurfaceAction::Action(Action::ChooseEffectTarget(target)),
                    )?;
                }
                if *can_finish {
                    push_action(
                        &mut out,
                        ActionSemanticV1::FinishEffectSelection {
                            actor,
                            source,
                            selected_count: *selected_count,
                        },
                        SurfaceAction::Action(Action::FinishEffectSelection),
                    )?;
                }
            }
            Decision::ChooseLondonMulligan {
                player,
                mulligan_count,
            } => {
                for mulligan in [false, true] {
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseLondonMulligan {
                            actor: (*player).into(),
                            mulligan_count: *mulligan_count,
                            mulligan,
                        },
                        SurfaceAction::Action(Action::ChooseLondonMulligan { mulligan }),
                    )?;
                }
            }
            Decision::ChooseLondonBottom {
                player,
                remaining,
                candidates,
            } => {
                for &card in candidates {
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseLondonBottom {
                            actor: (*player).into(),
                            remaining: *remaining,
                            card: card_ref(state, card)?,
                        },
                        SurfaceAction::Action(Action::ChooseLondonBottom(card)),
                    )?;
                }
            }
            Decision::ChooseAttackTarget {
                player,
                attacker,
                candidates,
            } => {
                let actor = (*player).into();
                let attacker = card_ref(state, *attacker)?;
                for &target in candidates {
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseAttackTarget {
                            actor,
                            attacker: attacker.clone(),
                            target: target_ref(state, target)?,
                        },
                        SurfaceAction::Action(Action::ChooseAttackTarget(target)),
                    )?;
                }
            }
            Decision::ChooseLegendPermanent { player, candidates } => {
                let actor = (*player).into();
                let references = candidates
                    .iter()
                    .map(|&id| card_ref(state, id))
                    .collect::<Result<Vec<_>>>()?;
                for (&keep, reference) in candidates.iter().zip(&references) {
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseLegendPermanent {
                            actor,
                            keep: reference.clone(),
                            candidates: references.clone(),
                        },
                        SurfaceAction::Action(Action::ChooseLegendPermanent(keep)),
                    )?;
                }
            }
            Decision::ChooseCombatDamageRange {
                player,
                source,
                recipient,
                minimum,
                maximum,
                split_at,
            } => {
                let actor = (*player).into();
                let source = card_ref(state, *source)?;
                let recipient = target_ref(state, *recipient)?;
                for upper_half in [false, true] {
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseCombatDamageRange {
                            actor,
                            source: source.clone(),
                            recipient: recipient.clone(),
                            minimum: *minimum,
                            maximum: *maximum,
                            split_at: *split_at,
                            upper_half,
                        },
                        SurfaceAction::Action(Action::ChooseCombatDamageRange { upper_half }),
                    )?;
                }
            }
            Decision::ChooseEffectBoolean {
                player,
                source,
                purpose,
                ..
            } => {
                let actor = (*player).into();
                // Under the public shroud contract (Limited schema 5) a Ward
                // payment answer names the Ward source by the public
                // incarnation its trigger showed (`ward_payments`), never by
                // a zone it has since moved to: a bounced source put back
                // into its owner's library (Brainstorm) stays hidden. Every
                // other mode keeps the current reference.
                let ward = matches!(
                    purpose,
                    crate::effect::EffectBooleanChoicePurpose::CounterUnlessPaysGeneric { .. }
                        | crate::effect::EffectBooleanChoicePurpose::CounterUnlessPaysLife { .. }
                );
                let source = match state.engine.pending_effect.as_ref() {
                    Some(pending) if ward && state.public_shroud_v1 => {
                        stack_source_ref(state, &pending.resolving_item)?
                    }
                    _ => card_ref(state, *source)?,
                };
                // Schema-v4's canonical Boolean ordering follows the
                // existing ChooseKicker convention: false/No, then true/Yes.
                // Legacy AIRL displays chooseUse as Yes then No; the semantic
                // values agree even though candidate indices are reversed.
                for value in [false, true] {
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseEffectBoolean {
                            actor,
                            source: source.clone(),
                            value,
                        },
                        SurfaceAction::Action(Action::ChooseEffectBoolean(value)),
                    )?;
                }
            }
            Decision::ChooseOptionalCost {
                player,
                discard_payable,
                sacrifice_payable,
                return_permanent_payable,
            } => {
                let actor = (*player).into();
                if *return_permanent_payable {
                    // Glint Hawk: `HarnessSurfaceV2::next_decision` never
                    // captures a decision like this into its Discard/
                    // SacrificeLand-only `OptionalCostReshape` (a reshaped
                    // decision always reports `return_permanent_payable:
                    // false` -- see `next_optional_cost_subdecision`'s
                    // doc), so this is always the real, raw decision, with
                    // exactly two real choices and no further staging
                    // needed. Offer both directly through the engine's
                    // one-shot `Action::ChooseOptionalCost` bypass rather
                    // than through the Discard/SacrificeLand-only Use/
                    // Which stage scheme below (whose `(false, false)`/
                    // `(true, true)` sentinels this decision's own
                    // `discard_payable`/`sacrifice_payable` would
                    // otherwise collide with).
                    for choice in [
                        OptionalCostChoice::Decline,
                        OptionalCostChoice::ReturnPermanent,
                    ] {
                        push_action(
                            &mut out,
                            ActionSemanticV1::ChooseOptionalCostWhich { actor, choice },
                            SurfaceAction::Action(Action::ChooseOptionalCost(choice)),
                        )?;
                    }
                } else {
                    match (*discard_payable, *sacrifice_payable) {
                        (false, false) => {
                            for use_cost in [false, true] {
                                push_action(
                                    &mut out,
                                    ActionSemanticV1::ChooseOptionalCostUse { actor, use_cost },
                                    SurfaceAction::Action(Action::ChooseOptionalCostStage(
                                        use_cost,
                                    )),
                                )?;
                            }
                        }
                        (true, true) => {
                            for (choice, use_it) in [
                                (OptionalCostChoice::Discard, true),
                                (OptionalCostChoice::SacrificeLand, false),
                            ] {
                                push_action(
                                    &mut out,
                                    ActionSemanticV1::ChooseOptionalCostWhich { actor, choice },
                                    SurfaceAction::Action(Action::ChooseOptionalCostStage(use_it)),
                                )?;
                            }
                        }
                        other => {
                            return Err(RlContractError(format!(
                                "unsupported surfaced ChooseOptionalCost flags {other:?}; expected H2 use-gate or which-gate sentinel"
                            )));
                        }
                    }
                }
            }
            Decision::ChooseSpellCopyPayment { player, spell } => {
                let actor = (*player).into();
                let source = card_ref(state, *spell)?;
                for pay in [true, false] {
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseSpellCopyPayment {
                            actor,
                            source: source.clone(),
                            pay,
                        },
                        SurfaceAction::Action(Action::ChooseSpellCopyPayment(pay)),
                    )?;
                }
            }
            Decision::ChooseSpellCopyRetarget { player, copy } => {
                let actor = (*player).into();
                let source = card_ref(state, *copy)?;
                for change_target in [true, false] {
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseSpellCopyRetarget {
                            actor,
                            source: source.clone(),
                            change_target,
                        },
                        SurfaceAction::Action(Action::ChooseSpellCopyRetarget(change_target)),
                    )?;
                }
            }
            Decision::ChooseMadnessCast { player, card } => {
                let actor = (*player).into();
                let card = card_ref(state, *card)?;
                for cast_it in [false, true] {
                    push_action(
                        &mut out,
                        ActionSemanticV1::ChooseMadnessCast {
                            actor,
                            card: card.clone(),
                            cast_it,
                        },
                        SurfaceAction::Action(Action::ChooseMadnessCast(cast_it)),
                    )?;
                }
            }
            Decision::Discard {
                player,
                count,
                choices,
            } => {
                if *count != 1 {
                    return Err(RlContractError(format!(
                        "surface discard contract expected count=1 after H2 reshape, got count={count}"
                    )));
                }
                let actor = (*player).into();
                for &id in choices {
                    push_action(
                        &mut out,
                        ActionSemanticV1::Discard {
                            actor,
                            cards: vec![card_ref(state, id)?],
                        },
                        SurfaceAction::Action(Action::Discard(vec![id])),
                    )?;
                }
            }
            Decision::DeclareAttackers { player, eligible } => {
                let actor = (*player).into();
                for attackers in subsets(eligible)? {
                    if engine::validate_declare_attackers(state, &attackers).is_err() {
                        continue;
                    }
                    let attacker_refs = attackers
                        .iter()
                        .map(|&id| card_ref(state, id))
                        .collect::<Result<Vec<_>>>()?;
                    push_action(
                        &mut out,
                        ActionSemanticV1::DeclareAttackers {
                            actor,
                            attackers: attacker_refs,
                        },
                        SurfaceAction::Action(Action::DeclareAttackers(attackers)),
                    )?;
                }
            }
            Decision::DeclareBlockers { .. } => {
                return Err(RlContractError(
                    "raw DeclareBlockers is not a HarnessSurfaceV2 decision; expected DeclareBlockersForAttacker reshape".to_string(),
                ));
            }
            Decision::OrderTriggers { player, pending } => {
                let actor = (*player).into();
                let pending_sources = pending
                    .iter()
                    .map(|p| match owned_draw_pending_source_ref(state, p)? {
                        Some(source) => Ok(source),
                        None => card_ref(state, p.source),
                    })
                    .collect::<Result<Vec<_>>>()?;
                for order in permutations(pending.len())? {
                    push_action(
                        &mut out,
                        ActionSemanticV1::OrderTriggers {
                            actor,
                            pending_sources: pending_sources.clone(),
                            order: order.clone(),
                        },
                        SurfaceAction::Action(Action::OrderTriggers(order)),
                    )?;
                }
            }
            Decision::GameOver { .. } | Decision::Halted { .. } => {}
        },
        SurfaceDecision::DeclareBlockersForAttacker {
            attacker,
            legal_blockers,
        } => {
            let attacker_object = state.objects.get(*attacker);
            let actor = attacker_object.controller.opponent().into();
            let attacker_ref = card_ref(state, *attacker)?;
            let minimum_blockers = engine::minimum_blockers_required(state, *attacker);
            for blockers in subsets(legal_blockers)? {
                if !blockers.is_empty() && blockers.len() < minimum_blockers {
                    continue;
                }
                let blocker_refs = blockers
                    .iter()
                    .map(|&id| card_ref(state, id))
                    .collect::<Result<Vec<_>>>()?;
                push_action(
                    &mut out,
                    ActionSemanticV1::DeclareBlockersForAttacker {
                        actor,
                        attacker: attacker_ref.clone(),
                        blockers: blocker_refs,
                    },
                    SurfaceAction::DeclareBlockersForAttacker(blockers),
                )?;
            }
        }
    }
    Ok(out)
}

pub fn acting_player_for_surface_decision(
    decision: &SurfaceDecision,
    state: &GameState,
) -> Option<PlayerId> {
    match decision {
        SurfaceDecision::Decision(decision) => match decision {
            Decision::CastSpellOrPass { player, .. }
            | Decision::ChooseTargets { player, .. }
            | Decision::ChooseCostTargets { player, .. }
            | Decision::ChooseCastMode { player, .. }
            | Decision::ChooseKicker { player, .. }
            | Decision::ChooseSpellMode { player, .. }
            | Decision::ChooseTriggerMode { player, .. }
            | Decision::ChooseEffectOption { player, .. }
            | Decision::ChooseFullRangeCastXValueV59 { player, .. }
            | Decision::ChooseEffectTargets { player, .. }
            | Decision::ChooseEffectBoolean { player, .. }
            | Decision::ChooseCombatDamageRange { player, .. }
            | Decision::ChooseLegendPermanent { player, .. }
            | Decision::ChooseLondonMulligan { player, .. }
            | Decision::ChooseLondonBottom { player, .. }
            | Decision::ChooseAttackTarget { player, .. }
            | Decision::ChooseVariableCastTargets { player, .. }
            | Decision::ChooseVariableCastKicker { player, .. }
            | Decision::ChooseEntryColorV36 { player, .. }
            | Decision::ChooseEntryCreatureTypeV1 { player, .. }
            | Decision::ChooseMeddlingMageNameV1 { player, .. }
            | Decision::ChooseEternalOpeningV1 { player, .. }
            | Decision::ChooseOptionalCost { player, .. }
            | Decision::ChooseSpellCopyPayment { player, .. }
            | Decision::ChooseSpellCopyRetarget { player, .. }
            | Decision::ChooseMadnessCast { player, .. }
            | Decision::Discard { player, .. }
            | Decision::DeclareAttackers { player, .. }
            | Decision::DeclareBlockers { player, .. }
            | Decision::OrderTriggers { player, .. } => Some(*player),
            Decision::GameOver { .. } | Decision::Halted { .. } => None,
        },
        SurfaceDecision::DeclareBlockersForAttacker { attacker, .. } => {
            Some(state.objects.get(*attacker).controller.opponent())
        }
    }
}

pub fn record_burn_mirror_episode(
    episode_id: u64,
    env_seed: u64,
    policy_seed: u64,
    max_physical_decisions: u64,
) -> Result<EpisodeRunV1> {
    record_burn_mirror_episode_with_limits(
        episode_id,
        env_seed,
        policy_seed,
        max_physical_decisions,
        max_physical_decisions.saturating_mul(128).max(1),
    )
}

/// Records through an in-process session, which drops combat scan answers
/// without a legal completion. Python's V5 encoder (`features.py`) reads these
/// records and requires both answers at every scan step; the Burn mirror never
/// has a filtered step. A recorder for other decks must offer the JSONL
/// server's original pair.
pub fn record_burn_mirror_episode_with_limits(
    episode_id: u64,
    env_seed: u64,
    policy_seed: u64,
    max_physical_decisions: u64,
    max_policy_steps: u64,
) -> Result<EpisodeRunV1> {
    let mut session = RlEpisodeSessionV1::reset_with_limits(
        episode_id,
        env_seed,
        max_physical_decisions,
        max_policy_steps,
    );
    let mut policy_rng = SplitMix64::seed(policy_seed);
    let deck_hash = burn_deck_hash();
    let game_id =
        format!("burn_mirror_env_{env_seed:016x}_policy_{policy_seed:016x}_game_{episode_id:06}");
    let mut audit_records = vec![EpisodeRecordV1::Header {
        schema_version: AUDIT_EPISODE_SCHEMA_VERSION,
        diagnostic_state_hash_algorithm: DIAGNOSTIC_STATE_HASH_ALGORITHM.to_string(),
        stream_safety: "privileged_audit_contains_hidden_state_diagnostics".to_string(),
        kernel_version: KERNEL_VERSION.to_string(),
        surface_version: H2_PREDICATE_VERSION,
        policy_surface_version: POLICY_SURFACE_VERSION,
        environment_hash_algorithm: crate::policy_surface_v5::POLICY_ENVIRONMENT_HASH_ALGORITHM
            .to_string(),
        card_db_hash: KERNEL_CARDDB_HASH,
        matchup: BURN_MIRROR_MATCHUP.to_string(),
        episode_id,
        game_id: game_id.clone(),
        env_seed,
        policy_seed,
        deck_identifiers: deck_identifiers(),
        library_setup: LibrarySetupV1 {
            setup_name: "burn_mirror_splitmix64_v1".to_string(),
            shuffle_algorithm: "splitmix64_fisher_yates_sequential_p0_then_p1".to_string(),
            opening_hand_policy: "seven alternating event draws starting with P0".to_string(),
            env_seed,
            deck_hashes: [deck_hash, deck_hash],
        },
    }];
    let mut policy_records = vec![PolicyEpisodeRecordV2::Header {
        schema_version: POLICY_EPISODE_SCHEMA_VERSION,
        stream_safety: "policy_safe_model_visible_v5".to_string(),
        kernel_version: KERNEL_VERSION.to_string(),
        surface_version: H2_PREDICATE_VERSION,
        policy_surface_version: POLICY_SURFACE_VERSION,
        card_db_hash: KERNEL_CARDDB_HASH,
        matchup: BURN_MIRROR_MATCHUP.to_string(),
        episode_id,
        episode_key: format!("burn_mirror_episode_{episode_id:06}"),
        deck_identifiers: deck_identifiers(),
    }];
    loop {
        match session.current_response() {
            RlSessionResponseV1::Decision(decision) => {
                let selected_index = rng_below(&mut policy_rng, decision.legal_actions.len());
                let selected_action_id = decision.legal_actions[selected_index].stable_id.clone();
                let legal_actions = decision.legal_actions.clone();
                let observation = (*decision.observation).clone();
                audit_records.push(EpisodeRecordV1::Decision {
                    schema_version: AUDIT_EPISODE_SCHEMA_VERSION,
                    episode_id,
                    step: decision.step,
                    physical_decision_id: decision.physical_decision_id,
                    substep_index: decision.substep_index,
                    substep_count: decision.substep_count,
                    acting_player: decision.acting_player,
                    observation_projection_hash: observation.visible_projection_hash,
                    diagnostic_state_hash: session.diagnostic_state_hash(),
                    environment_hash: session.privileged_environment_hash(),
                    observation: Box::new(observation.clone()),
                    legal_actions: legal_actions.clone(),
                    selected_index: selected_index as u32,
                    selected_action_id: selected_action_id.clone(),
                    reward: [0, 0],
                });
                policy_records.push(PolicyEpisodeRecordV2::Decision {
                    schema_version: POLICY_EPISODE_SCHEMA_VERSION,
                    episode_id,
                    step: decision.step,
                    physical_decision_id: decision.physical_decision_id,
                    substep_index: decision.substep_index,
                    substep_count: decision.substep_count,
                    acting_player: decision.acting_player,
                    observation: Box::new(observation),
                    legal_actions,
                    selected_index: selected_index as u32,
                    selected_action_id: selected_action_id.clone(),
                    reward: [0, 0],
                });
                session.step(
                    episode_id,
                    decision.step,
                    selected_index as u32,
                    &selected_action_id,
                )?;
            }
            RlSessionResponseV1::Terminal(terminal) => {
                let summary = terminal.into();
                push_terminal(
                    &mut audit_records,
                    &summary,
                    session.diagnostic_state_hash(),
                    session.privileged_environment_hash(),
                );
                push_policy_terminal(&mut policy_records, &summary);
                return Ok(EpisodeRunV1 {
                    audit_records,
                    policy_records,
                    terminal: summary,
                });
            }
        }
    }
}

pub fn build_rollout_records(
    games: u64,
    base_seed: u64,
    max_physical_decisions: u64,
) -> Result<(
    Vec<EpisodeRecordV1>,
    Vec<PolicyEpisodeRecordV2>,
    Vec<EpisodeTerminalSummaryV1>,
)> {
    build_rollout_records_with_limits(
        games,
        base_seed,
        max_physical_decisions,
        max_physical_decisions.saturating_mul(128).max(1),
    )
}

pub fn build_rollout_records_with_limits(
    games: u64,
    base_seed: u64,
    max_physical_decisions: u64,
    max_policy_steps: u64,
) -> Result<(
    Vec<EpisodeRecordV1>,
    Vec<PolicyEpisodeRecordV2>,
    Vec<EpisodeTerminalSummaryV1>,
)> {
    let mut audit_records = Vec::new();
    let mut policy_records = Vec::new();
    let mut summaries = Vec::new();
    for episode_id in 0..games {
        let env_seed = derive_env_seed(base_seed, episode_id);
        let policy_seed = derive_policy_seed(base_seed, episode_id);
        let run = record_burn_mirror_episode_with_limits(
            episode_id,
            env_seed,
            policy_seed,
            max_physical_decisions,
            max_policy_steps,
        )?;
        audit_records.extend(run.audit_records);
        policy_records.extend(run.policy_records);
        summaries.push(run.terminal);
    }
    Ok((audit_records, policy_records, summaries))
}

pub fn build_run_manifest(
    games: u64,
    base_seed: u64,
    max_physical_decisions: u64,
    cli_args: Vec<String>,
    out_dir: &Path,
    summaries: &[EpisodeTerminalSummaryV1],
    git: GitMetadataV1,
) -> Result<RunManifestV1> {
    build_run_manifest_with_limits(
        games,
        base_seed,
        max_physical_decisions,
        max_physical_decisions.saturating_mul(128).max(1),
        cli_args,
        out_dir,
        summaries,
        git,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_run_manifest_with_limits(
    games: u64,
    base_seed: u64,
    max_physical_decisions: u64,
    max_policy_steps: u64,
    cli_args: Vec<String>,
    out_dir: &Path,
    summaries: &[EpisodeTerminalSummaryV1],
    git: GitMetadataV1,
) -> Result<RunManifestV1> {
    validate_manifest_inputs(games, summaries)?;
    if summaries.iter().any(|summary| {
        summary.policy_step_count > max_policy_steps
            || summary.physical_decision_count > max_physical_decisions
    }) {
        return Err(RlContractError(
            "terminal summary exceeds the requested policy/physical decision caps".to_string(),
        ));
    }
    let deck_hash = burn_deck_hash();
    Ok(RunManifestV1 {
        schema_version: MANIFEST_SCHEMA_VERSION,
        diagnostic_state_hash_algorithm: DIAGNOSTIC_STATE_HASH_ALGORITHM.to_string(),
        kernel_version: KERNEL_VERSION.to_string(),
        surface_version: H2_PREDICATE_VERSION,
        policy_surface_version: POLICY_SURFACE_VERSION,
        card_db_hash: KERNEL_CARDDB_HASH,
        matchup: BURN_MIRROR_MATCHUP.to_string(),
        game_count: games,
        max_physical_decisions,
        max_policy_steps,
        cli_args,
        seed: SeedManifestV1 {
            base_seed,
            derivation: "env_seed=splitmix64(base_seed ^ ENV_STREAM ^ episode_id*golden_ratio); policy_seed=splitmix64(base_seed ^ POLICY_STREAM ^ episode_id*golden_ratio)".to_string(),
            episode_ids: (0..games).collect(),
            env_seeds: (0..games).map(|episode_id| derive_env_seed(base_seed, episode_id)).collect(),
            policy_seeds: (0..games).map(|episode_id| derive_policy_seed(base_seed, episode_id)).collect(),
        },
        output_files: OutputFilesV1 {
            policy_episode_jsonl: POLICY_EPISODE_JSONL_FILENAME.to_string(),
            audit_episode_jsonl: AUDIT_EPISODE_JSONL_FILENAME.to_string(),
            manifest_json: MANIFEST_FILENAME.to_string(),
        },
        streams: vec![
            StreamManifestV1 {
                filename: POLICY_EPISODE_JSONL_FILENAME.to_string(),
                policy_safe: true,
                contains_hidden_state_diagnostics: false,
                description: "model-visible v2 observations, ordered legal actions, selected transport action, rewards, and terminal records only".to_string(),
            },
            StreamManifestV1 {
                filename: AUDIT_EPISODE_JSONL_FILENAME.to_string(),
                policy_safe: false,
                contains_hidden_state_diagnostics: true,
                description: "privileged deterministic audit stream with env/policy seeds and hidden-state diagnostic hashes for parity debugging".to_string(),
            },
        ],
        deck: DeckManifestV1 {
            deck_identifiers: deck_identifiers(),
            deck_hashes: [deck_hash, deck_hash],
            card_count: 60,
            provenance: "kernel Burn mainboard copied from Deck - Mono-Red Burn.dek sideboard=false entries".to_string(),
        },
        git,
        aggregate: aggregate_summaries(summaries),
        variable_metadata: VariableMetadataV1 {
            out_dir: out_dir.display().to_string(),
        },
    })
}

pub fn git_metadata() -> GitMetadataV1 {
    let commit = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string());
    let dirty = std::process::Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| {
            if s.trim().is_empty() {
                GitDirtyFlagV1::Clean
            } else {
                GitDirtyFlagV1::Dirty
            }
        })
        .unwrap_or(GitDirtyFlagV1::Unknown);
    GitMetadataV1 { commit, dirty }
}

/// Parses and validates a privileged audit JSONL stream. Validation is
/// deliberately fail-closed: every episode must begin with a current-schema
/// header naming the exact diagnostic hash algorithm, and must end with its
/// matching terminal record before another header begins.
pub fn parse_audit_episode_jsonl(input: &str) -> Result<Vec<EpisodeRecordV1>> {
    let mut records = Vec::new();
    for (line_index, line) in input.lines().enumerate() {
        if line.trim().is_empty() {
            return Err(RlContractError(format!(
                "audit JSONL line {} is empty",
                line_index + 1
            )));
        }
        let raw = parse_strict_json_value(line).map_err(|_| {
            RlContractError(format!(
                "invalid audit JSONL record on line {}",
                line_index + 1
            ))
        })?;
        let record: EpisodeRecordV1 = serde_json::from_value(raw.clone()).map_err(|_| {
            RlContractError(format!(
                "audit JSONL record on line {} does not exactly match the audit schema",
                line_index + 1
            ))
        })?;
        let canonical = serde_json::to_value(&record).map_err(|_| {
            RlContractError(format!(
                "could not canonicalize audit JSONL record on line {}",
                line_index + 1
            ))
        })?;
        if raw != canonical {
            return Err(RlContractError(format!(
                "audit JSONL record on line {} does not exactly match the audit schema",
                line_index + 1
            )));
        }
        records.push(record);
    }
    validate_audit_episode_records(&records)?;
    Ok(records)
}

pub fn read_audit_episode_jsonl(path: &Path) -> Result<Vec<EpisodeRecordV1>> {
    let file = File::open(path)?;
    let mut input = String::new();
    for line in BufReader::new(file).lines() {
        input.push_str(&line?);
        input.push('\n');
    }
    parse_audit_episode_jsonl(&input)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OpenPhysicalGroupV5 {
    physical_decision_id: u64,
    next_substep_index: u32,
    substep_count: u32,
    actor: PlayerSeatV1,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum FrozenCombatScanKindV5 {
    Attackers,
    Blockers { attacker: CardStableRefV1 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FrozenCombatScanV5 {
    kind: FrozenCombatScanKindV5,
    ordered_candidates: Vec<CardStableRefV1>,
    selected: Vec<CardStableRefV1>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EpisodeValidationCursorV5 {
    episode_id: u64,
    kernel_version: String,
    card_db_hash: u64,
    next_step: u64,
    next_physical_decision_id: u64,
    open_group: Option<OpenPhysicalGroupV5>,
    combat_scan: Option<FrozenCombatScanV5>,
}

impl EpisodeValidationCursorV5 {
    fn new(episode_id: u64, kernel_version: String, card_db_hash: u64) -> Self {
        Self {
            episode_id,
            kernel_version,
            card_db_hash,
            next_step: 0,
            next_physical_decision_id: 0,
            open_group: None,
            combat_scan: None,
        }
    }

    fn validate_observation_provenance(
        &self,
        context: &str,
        observation: &ObservationV5,
    ) -> Result<()> {
        if observation.kernel_version != self.kernel_version
            || observation.card_db_hash != self.card_db_hash
        {
            return Err(RlContractError(format!(
                "{context} observation kernel/card-db provenance differs from its episode header"
            )));
        }
        Ok(())
    }

    fn accept_policy_payload(
        &mut self,
        context: &str,
        observation: &ObservationV5,
        legal_actions: &[LegalActionV5],
        selected_index: u32,
    ) -> Result<()> {
        let policy = &observation.projection.policy_surface_context;
        if policy.current_stage == PolicySurfaceStageV5::Surface {
            if self.combat_scan.is_some() {
                return Err(RlContractError(format!(
                    "{context} changed from a combat scan to surface stage mid-group"
                )));
            }
            return Ok(());
        }
        let private = policy.private_combat_selection.as_ref().ok_or_else(|| {
            RlContractError(format!("{context} combat scan is missing private context"))
        })?;
        let kind = match policy.current_stage {
            PolicySurfaceStageV5::AttackerInclusion => FrozenCombatScanKindV5::Attackers,
            PolicySurfaceStageV5::BlockerInclusion => FrozenCombatScanKindV5::Blockers {
                attacker: private.attacker.clone().ok_or_else(|| {
                    RlContractError(format!("{context} blocker scan lacks fixed attacker"))
                })?,
            },
            PolicySurfaceStageV5::Surface => unreachable!(),
        };
        let mut ordered = Vec::with_capacity(1 + private.remaining_after_current.len());
        ordered.push(private.current_candidate.clone());
        ordered.extend(private.remaining_after_current.iter().cloned());

        if private.candidate_index == 0 {
            if !private.selected.is_empty() || self.combat_scan.is_some() {
                return Err(RlContractError(format!(
                    "{context} combat scan must start with an empty selected prefix"
                )));
            }
            self.combat_scan = Some(FrozenCombatScanV5 {
                kind: kind.clone(),
                ordered_candidates: ordered.clone(),
                selected: Vec::new(),
            });
        }
        let frozen = self.combat_scan.as_mut().ok_or_else(|| {
            RlContractError(format!("{context} continues without a frozen combat scan"))
        })?;
        let index = private.candidate_index as usize;
        if frozen.kind != kind
            || private.selected != frozen.selected
            || frozen.ordered_candidates.get(index) != Some(&private.current_candidate)
            || frozen.ordered_candidates[(index + 1)..] != private.remaining_after_current
            || frozen.ordered_candidates.len() != private.candidate_count as usize
        {
            return Err(RlContractError(format!(
                "{context} combat scan stage, fixed attacker, candidate suffix, or selected history drifted"
            )));
        }
        let selected_action = legal_actions
            .get(selected_index as usize)
            .ok_or_else(|| RlContractError(format!("{context} selected action is out of range")))?;
        let include = match &selected_action.semantic {
            ActionSemanticV1::ChooseAttackerInclusion { include, .. }
            | ActionSemanticV1::ChooseBlockerInclusion { include, .. } => *include,
            _ => {
                return Err(RlContractError(format!(
                    "{context} combat scan selected a non-inclusion action"
                )));
            }
        };
        if include {
            frozen.selected.push(private.current_candidate.clone());
        }
        if private.candidate_index + 1 == private.candidate_count {
            self.combat_scan = None;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn accept_decision(
        &mut self,
        context: &str,
        episode_id: u64,
        step: u64,
        physical_decision_id: u64,
        substep_index: u32,
        substep_count: u32,
        actor: PlayerSeatV1,
    ) -> Result<()> {
        if episode_id != self.episode_id || step != self.next_step {
            return Err(RlContractError(format!(
                "{context} has out-of-order episode_id/step ({episode_id}, {step})"
            )));
        }
        if substep_count == 0 || substep_index >= substep_count {
            return Err(RlContractError(format!(
                "{context} has invalid substep {substep_index}/{substep_count}"
            )));
        }
        match self.open_group {
            Some(group)
                if physical_decision_id == group.physical_decision_id
                    && substep_index == group.next_substep_index
                    && substep_count == group.substep_count
                    && actor == group.actor => {}
            Some(_) => {
                return Err(RlContractError(format!(
                    "{context} drifts actor, physical id, substep index, or frozen substep count within an open group"
                )));
            }
            None if physical_decision_id == self.next_physical_decision_id
                && substep_index == 0 => {}
            None => {
                return Err(RlContractError(format!(
                    "{context} must start physical decision {} at substep 0",
                    self.next_physical_decision_id
                )));
            }
        }
        self.next_step += 1;
        if substep_index + 1 == substep_count {
            self.next_physical_decision_id += 1;
            self.open_group = None;
        } else {
            self.open_group = Some(OpenPhysicalGroupV5 {
                physical_decision_id,
                next_substep_index: substep_index + 1,
                substep_count,
                actor,
            });
        }
        Ok(())
    }

    fn validate_terminal(
        &self,
        context: &str,
        episode_id: u64,
        policy_step_count: u64,
        physical_decision_count: u64,
    ) -> Result<()> {
        if self.open_group.is_some() {
            return Err(RlContractError(format!(
                "{context} cannot terminate during a partial physical decision"
            )));
        }
        if self.combat_scan.is_some() {
            return Err(RlContractError(format!(
                "{context} cannot terminate with incomplete combat scan context"
            )));
        }
        if episode_id != self.episode_id
            || policy_step_count != self.next_step
            || physical_decision_count != self.next_physical_decision_id
        {
            return Err(RlContractError(format!(
                "{context} terminal policy/physical counts do not match the validated stream"
            )));
        }
        Ok(())
    }
}

pub fn validate_audit_episode_records(records: &[EpisodeRecordV1]) -> Result<()> {
    if records.is_empty() {
        return Err(RlContractError("audit stream is empty".to_string()));
    }
    let mut current_episode: Option<EpisodeValidationCursorV5> = None;
    let mut seen_episode_ids = BTreeSet::new();
    for (record_index, record) in records.iter().enumerate() {
        match record {
            EpisodeRecordV1::Header {
                schema_version,
                diagnostic_state_hash_algorithm,
                environment_hash_algorithm,
                surface_version,
                policy_surface_version,
                stream_safety,
                kernel_version,
                card_db_hash,
                episode_id,
                ..
            } => {
                if current_episode.is_some() {
                    return Err(RlContractError(format!(
                        "audit header at record {record_index} begins before the previous episode terminal"
                    )));
                }
                validate_audit_schema_version(*schema_version, record_index)?;
                if diagnostic_state_hash_algorithm != DIAGNOSTIC_STATE_HASH_ALGORITHM {
                    return Err(RlContractError(format!(
                        "unsupported diagnostic_state_hash_algorithm at audit record {record_index}"
                    )));
                }
                if environment_hash_algorithm
                    != crate::policy_surface_v5::POLICY_ENVIRONMENT_HASH_ALGORITHM
                    || *surface_version != H2_PREDICATE_VERSION
                    || *policy_surface_version != POLICY_SURFACE_VERSION
                    || stream_safety != "privileged_audit_contains_hidden_state_diagnostics"
                {
                    return Err(RlContractError(format!(
                        "audit header provenance mismatch at record {record_index}"
                    )));
                }
                if !seen_episode_ids.insert(*episode_id) {
                    return Err(RlContractError(format!(
                        "duplicate audit episode_id {episode_id} at record {record_index}"
                    )));
                }
                current_episode = Some(EpisodeValidationCursorV5::new(
                    *episode_id,
                    kernel_version.clone(),
                    *card_db_hash,
                ));
            }
            EpisodeRecordV1::Decision {
                schema_version,
                episode_id,
                step,
                physical_decision_id,
                substep_index,
                substep_count,
                acting_player,
                observation,
                observation_projection_hash,
                legal_actions,
                selected_index,
                selected_action_id,
                ..
            } => {
                validate_audit_schema_version(*schema_version, record_index)?;
                let context = format!("audit record {record_index}");
                if observation.physical_decision_id != *physical_decision_id
                    || observation.substep_index != *substep_index
                    || observation.substep_count != *substep_count
                {
                    return Err(RlContractError(format!(
                        "{context} outer grouping fields do not match the observation"
                    )));
                }
                if let Some(cursor) = current_episode.as_ref() {
                    cursor.validate_observation_provenance(&context, observation)?;
                }
                current_episode
                    .as_mut()
                    .ok_or_else(|| {
                        RlContractError(format!(
                            "audit decision at record {record_index} appears before a header"
                        ))
                    })?
                    .accept_decision(
                        &context,
                        *episode_id,
                        *step,
                        *physical_decision_id,
                        *substep_index,
                        *substep_count,
                        *acting_player,
                    )?;
                validate_episode_decision_payload(
                    &context,
                    *step,
                    *acting_player,
                    observation,
                    legal_actions,
                    *selected_index,
                    selected_action_id,
                )?;
                current_episode
                    .as_mut()
                    .expect("audit decision header was validated above")
                    .accept_policy_payload(&context, observation, legal_actions, *selected_index)?;
                if *observation_projection_hash != observation.visible_projection_hash {
                    return Err(RlContractError(format!(
                        "audit observation_projection_hash mismatch at record {record_index}"
                    )));
                }
            }
            EpisodeRecordV1::Terminal {
                schema_version,
                episode_id,
                terminal_outcome,
                terminal_classification,
                winner,
                terminal_reward,
                policy_step_count,
                physical_decision_count,
                ..
            } => {
                validate_audit_schema_version(*schema_version, record_index)?;
                current_episode
                    .as_ref()
                    .ok_or_else(|| {
                        RlContractError(format!(
                            "audit terminal at record {record_index} appears before a header"
                        ))
                    })?
                    .validate_terminal(
                        &format!("audit record {record_index}"),
                        *episode_id,
                        *policy_step_count,
                        *physical_decision_count,
                    )?;
                validate_terminal_tuple(
                    *episode_id,
                    *terminal_outcome,
                    *terminal_classification,
                    *winner,
                    *terminal_reward,
                )?;
                current_episode = None;
            }
        }
    }
    if let Some(cursor) = current_episode {
        return Err(RlContractError(format!(
            "audit episode {} is missing its terminal record",
            cursor.episode_id
        )));
    }
    Ok(())
}

fn validate_audit_schema_version(schema_version: u32, record_index: usize) -> Result<()> {
    if schema_version != AUDIT_EPISODE_SCHEMA_VERSION {
        return Err(RlContractError(format!(
            "unsupported audit schema_version at record {record_index}"
        )));
    }
    Ok(())
}

pub fn parse_policy_episode_jsonl(input: &str) -> Result<Vec<PolicyEpisodeRecordV2>> {
    let mut records = Vec::new();
    for (line_index, line) in input.lines().enumerate() {
        if line.trim().is_empty() {
            return Err(RlContractError(format!(
                "policy JSONL line {} is empty",
                line_index + 1
            )));
        }
        let raw = serde_json::from_str::<StrictJsonValue>(line).map_err(|error| {
            RlContractError(format!(
                "invalid policy JSONL record on line {}: {error}",
                line_index + 1
            ))
        })?;
        let record: PolicyEpisodeRecordV2 =
            serde_json::from_value(raw.0.clone()).map_err(|error| {
                RlContractError(format!(
                    "invalid policy JSONL record on line {}: {error}",
                    line_index + 1
                ))
            })?;
        let canonical = serde_json::to_value(&record).map_err(|error| {
            RlContractError(format!(
                "could not canonicalize policy JSONL record on line {}: {error}",
                line_index + 1
            ))
        })?;
        if raw.0 != canonical {
            return Err(RlContractError(format!(
                "policy JSONL record on line {} does not exactly match the policy schema; unknown, forbidden, or omitted fields are rejected",
                line_index + 1
            )));
        }
        records.push(record);
    }
    validate_policy_episode_records(&records)?;
    Ok(records)
}

pub fn read_policy_episode_jsonl(path: &Path) -> Result<Vec<PolicyEpisodeRecordV2>> {
    let file = File::open(path)?;
    let mut input = String::new();
    for line in BufReader::new(file).lines() {
        input.push_str(&line?);
        input.push('\n');
    }
    parse_policy_episode_jsonl(&input)
}

pub fn validate_policy_episode_records(records: &[PolicyEpisodeRecordV2]) -> Result<()> {
    if records.is_empty() {
        return Err(RlContractError("policy stream is empty".to_string()));
    }
    let mut current_episode: Option<EpisodeValidationCursorV5> = None;
    let mut seen_episode_ids = BTreeSet::new();
    for (record_index, record) in records.iter().enumerate() {
        match record {
            PolicyEpisodeRecordV2::Header {
                schema_version,
                surface_version,
                policy_surface_version,
                stream_safety,
                kernel_version,
                card_db_hash,
                episode_id,
                ..
            } => {
                if current_episode.is_some() {
                    return Err(RlContractError(format!(
                        "policy header at record {record_index} begins before the previous episode terminal"
                    )));
                }
                validate_policy_schema_version(*schema_version, record_index)?;
                if *surface_version != H2_PREDICATE_VERSION
                    || *policy_surface_version != POLICY_SURFACE_VERSION
                    || stream_safety != "policy_safe_model_visible_v5"
                {
                    return Err(RlContractError(format!(
                        "policy header provenance mismatch at record {record_index}"
                    )));
                }
                if !seen_episode_ids.insert(*episode_id) {
                    return Err(RlContractError(format!(
                        "duplicate policy episode_id {episode_id} at record {record_index}"
                    )));
                }
                current_episode = Some(EpisodeValidationCursorV5::new(
                    *episode_id,
                    kernel_version.clone(),
                    *card_db_hash,
                ));
            }
            PolicyEpisodeRecordV2::Decision {
                schema_version,
                episode_id,
                step,
                physical_decision_id,
                substep_index,
                substep_count,
                acting_player,
                observation,
                legal_actions,
                selected_index,
                selected_action_id,
                ..
            } => {
                validate_policy_schema_version(*schema_version, record_index)?;
                let context = format!("policy record {record_index}");
                if observation.physical_decision_id != *physical_decision_id
                    || observation.substep_index != *substep_index
                    || observation.substep_count != *substep_count
                {
                    return Err(RlContractError(format!(
                        "{context} outer grouping fields do not match the observation"
                    )));
                }
                if let Some(cursor) = current_episode.as_ref() {
                    cursor.validate_observation_provenance(&context, observation)?;
                }
                current_episode
                    .as_mut()
                    .ok_or_else(|| {
                        RlContractError(format!(
                            "policy decision at record {record_index} appears before a header"
                        ))
                    })?
                    .accept_decision(
                        &context,
                        *episode_id,
                        *step,
                        *physical_decision_id,
                        *substep_index,
                        *substep_count,
                        *acting_player,
                    )?;
                validate_episode_decision_payload(
                    &context,
                    *step,
                    *acting_player,
                    observation,
                    legal_actions,
                    *selected_index,
                    selected_action_id,
                )?;
                current_episode
                    .as_mut()
                    .expect("policy decision header was validated above")
                    .accept_policy_payload(&context, observation, legal_actions, *selected_index)?;
            }
            PolicyEpisodeRecordV2::Terminal {
                schema_version,
                episode_id,
                terminal_outcome,
                terminal_classification,
                terminal_code,
                winner,
                terminal_reward,
                policy_step_count,
                physical_decision_count,
            } => {
                validate_policy_schema_version(*schema_version, record_index)?;
                current_episode
                    .as_ref()
                    .ok_or_else(|| {
                        RlContractError(format!(
                            "policy terminal at record {record_index} appears before a header"
                        ))
                    })?
                    .validate_terminal(
                        &format!("policy record {record_index}"),
                        *episode_id,
                        *policy_step_count,
                        *physical_decision_count,
                    )?;
                validate_terminal_tuple(
                    *episode_id,
                    *terminal_outcome,
                    *terminal_classification,
                    *winner,
                    *terminal_reward,
                )?;
                if *terminal_code != terminal_safe_code_for_classification(*terminal_classification)
                {
                    return Err(RlContractError(format!(
                        "policy terminal_code mismatch at record {record_index}"
                    )));
                }
                current_episode = None;
            }
        }
    }
    if let Some(cursor) = current_episode {
        return Err(RlContractError(format!(
            "policy episode {} is missing its terminal record",
            cursor.episode_id
        )));
    }
    Ok(())
}

fn validate_policy_schema_version(schema_version: u32, record_index: usize) -> Result<()> {
    if schema_version != POLICY_EPISODE_SCHEMA_VERSION {
        return Err(RlContractError(format!(
            "unsupported policy schema_version {schema_version} at record {record_index}; expected {POLICY_EPISODE_SCHEMA_VERSION}"
        )));
    }
    Ok(())
}

fn validate_episode_decision_payload(
    context: &str,
    step: u64,
    acting_player: PlayerSeatV1,
    observation: &ObservationV5,
    legal_actions: &[LegalActionV5],
    selected_index: u32,
    selected_action_id: &str,
) -> Result<()> {
    if observation.schema_version != OBSERVATION_SCHEMA_VERSION_V5
        || observation.step_index != step
        || observation.acting_player != acting_player
        || observation.surface_version != H2_PREDICATE_VERSION
        || observation.policy_surface_version != POLICY_SURFACE_VERSION
        || observation.substep_count == 0
        || observation.substep_index >= observation.substep_count
    {
        return Err(RlContractError(format!(
            "{context} observation metadata mismatch"
        )));
    }
    if observation.visible_projection_hash != visible_projection_hash_v5(observation)? {
        return Err(RlContractError(format!(
            "{context} observation visible_projection_hash mismatch"
        )));
    }
    let policy_context = &observation.projection.policy_surface_context;
    let private = policy_context.private_combat_selection.as_ref();
    match policy_context.current_stage {
        PolicySurfaceStageV5::Surface => {
            if private.is_some()
                || observation.substep_index != 0
                || observation.substep_count != 1
                || legal_actions.iter().any(|action| {
                    matches!(
                        action.semantic,
                        ActionSemanticV1::ChooseAttackerInclusion { .. }
                            | ActionSemanticV1::ChooseBlockerInclusion { .. }
                            | ActionSemanticV1::DeclareAttackers { .. }
                            | ActionSemanticV1::DeclareBlockersForAttacker { .. }
                    )
                })
            {
                return Err(RlContractError(format!(
                    "{context} surface-stage decision contains combat-scan payload"
                )));
            }
        }
        PolicySurfaceStageV5::AttackerInclusion | PolicySurfaceStageV5::BlockerInclusion => {
            let private = private.ok_or_else(|| {
                RlContractError(format!(
                    "{context} combat-scan stage is missing private selection context"
                ))
            })?;
            if private.candidate_index != observation.substep_index
                || private.candidate_count != observation.substep_count
                || private.remaining_after_current.len()
                    != (private.candidate_count - private.candidate_index - 1) as usize
                || private.selected.len() > private.candidate_index as usize
            {
                return Err(RlContractError(format!(
                    "{context} combat-scan context does not partition the frozen candidate sequence"
                )));
            }
            let mut refs = BTreeSet::new();
            for reference in private
                .selected
                .iter()
                .chain(std::iter::once(&private.current_candidate))
                .chain(private.remaining_after_current.iter())
            {
                let key = serde_json::to_string(reference)?;
                if !refs.insert(key) {
                    return Err(RlContractError(format!(
                        "{context} combat-scan context contains duplicate stable references"
                    )));
                }
            }
            let expected_actor = acting_player;
            let (context_matches_stage, fixed_attacker) = match policy_context.current_stage {
                PolicySurfaceStageV5::AttackerInclusion => (private.attacker.is_none(), None),
                PolicySurfaceStageV5::BlockerInclusion => {
                    let Some(fixed_attacker) = private.attacker.as_ref() else {
                        return Err(RlContractError(format!(
                            "{context} blocker scan is missing its fixed attacker"
                        )));
                    };
                    (true, Some(fixed_attacker))
                }
                PolicySurfaceStageV5::Surface => unreachable!(),
            };
            // Whether `action` answers the current candidate with `include`.
            let answers = |action: &LegalActionV5, include: bool| {
                context_matches_stage
                    && match (&action.semantic, fixed_attacker) {
                        (
                            ActionSemanticV1::ChooseAttackerInclusion {
                                actor,
                                attacker,
                                include: answer,
                            },
                            None,
                        ) => {
                            *actor == expected_actor
                                && attacker == &private.current_candidate
                                && *answer == include
                        }
                        (
                            ActionSemanticV1::ChooseBlockerInclusion {
                                actor,
                                attacker,
                                blocker,
                                include: answer,
                            },
                            Some(fixed_attacker),
                        ) => {
                            *actor == expected_actor
                                && attacker == fixed_attacker
                                && blocker == &private.current_candidate
                                && *answer == include
                        }
                        _ => false,
                    }
            };
            match legal_actions {
                [exclude, include] => {
                    if !(answers(exclude, false) && answers(include, true)) {
                        return Err(RlContractError(format!(
                            "{context} combat scan actions must be the exact [include:false, include:true] pair bound to the current candidate"
                        )));
                    }
                }
                // The other answer leaves no legal completion of the declaration.
                [single] => {
                    if !(answers(single, false) || answers(single, true)) {
                        return Err(RlContractError(format!(
                            "{context} single combat scan action must answer the current candidate"
                        )));
                    }
                }
                _ => {
                    return Err(RlContractError(format!(
                        "{context} combat scan must expose one or two Boolean actions"
                    )));
                }
            }
        }
    }
    let mut stable_ids = BTreeSet::new();
    for (index, action) in legal_actions.iter().enumerate() {
        if action.schema_version != LEGAL_ACTION_SCHEMA_VERSION_V5
            || action.selected_index as usize != index
        {
            return Err(RlContractError(format!(
                "{context} legal action metadata mismatch at action {index}"
            )));
        }
        let expected = make_legal_action_v5(
            action.selected_index,
            action.semantic.clone(),
            action.display_text.clone(),
        )?;
        if action.stable_id != expected.stable_id || !stable_ids.insert(&action.stable_id) {
            return Err(RlContractError(format!(
                "{context} legal action stable_id mismatch or duplicate at action {index}"
            )));
        }
    }
    let selected = legal_actions.get(selected_index as usize).ok_or_else(|| {
        RlContractError(format!(
            "{context} selected_index {selected_index} is out of range"
        ))
    })?;
    if selected.stable_id != selected_action_id {
        return Err(RlContractError(format!(
            "{context} selected_action_id mismatch"
        )));
    }
    Ok(())
}

pub(crate) const fn terminal_tuple_is_valid_v1(
    outcome: TerminalOutcomeV1,
    classification: TerminalClassificationV1,
    winner: Option<PlayerSeatV1>,
    reward: [i32; 2],
) -> bool {
    matches!(
        (outcome, classification, winner, reward),
        (
            TerminalOutcomeV1::P0Win,
            TerminalClassificationV1::Natural,
            Some(PlayerSeatV1::P0),
            [1, -1],
        ) | (
            TerminalOutcomeV1::P1Win,
            TerminalClassificationV1::Natural,
            Some(PlayerSeatV1::P1),
            [-1, 1],
        ) | (
            TerminalOutcomeV1::Draw,
            TerminalClassificationV1::Natural,
            None,
            [0, 0]
        ) | (
            TerminalOutcomeV1::Truncated,
            TerminalClassificationV1::Truncated,
            None,
            [0, 0]
        ) | (
            TerminalOutcomeV1::Halted,
            TerminalClassificationV1::Halted,
            None,
            [0, 0]
        )
    )
}

fn validate_terminal_tuple(
    episode_id: u64,
    outcome: TerminalOutcomeV1,
    classification: TerminalClassificationV1,
    winner: Option<PlayerSeatV1>,
    reward: [i32; 2],
) -> Result<()> {
    if terminal_tuple_is_valid_v1(outcome, classification, winner, reward) {
        Ok(())
    } else {
        Err(RlContractError(format!(
            "invalid terminal tuple for episode {episode_id}: outcome={outcome:?} classification={classification:?} winner={winner:?} reward={reward:?}"
        )))
    }
}

fn terminal_safe_code_for_classification(
    classification: TerminalClassificationV1,
) -> TerminalSafeCodeV2 {
    match classification {
        TerminalClassificationV1::Natural => TerminalSafeCodeV2::NaturalGameOver,
        TerminalClassificationV1::Truncated => TerminalSafeCodeV2::DecisionCap,
        TerminalClassificationV1::Halted => TerminalSafeCodeV2::FailClosed,
    }
}

pub fn parse_run_manifest_json(input: &str) -> Result<RunManifestV1> {
    let raw = parse_strict_json_value(input)
        .map_err(|_| RlContractError("invalid run manifest JSON".to_string()))?;
    let manifest: RunManifestV1 = serde_json::from_value(raw.clone()).map_err(|_| {
        RlContractError("run manifest does not exactly match the manifest schema".to_string())
    })?;
    let canonical = serde_json::to_value(&manifest)
        .map_err(|_| RlContractError("could not canonicalize run manifest".to_string()))?;
    if raw != canonical {
        return Err(RlContractError(
            "run manifest does not exactly match the manifest schema".to_string(),
        ));
    }
    validate_run_manifest(&manifest)?;
    Ok(manifest)
}

pub fn read_run_manifest(path: &Path) -> Result<RunManifestV1> {
    let mut input = String::new();
    for line in BufReader::new(File::open(path)?).lines() {
        input.push_str(&line?);
        input.push('\n');
    }
    parse_run_manifest_json(&input)
}

pub fn validate_run_manifest(manifest: &RunManifestV1) -> Result<()> {
    if manifest.schema_version != MANIFEST_SCHEMA_VERSION {
        return Err(RlContractError(
            "unsupported manifest schema_version".to_string(),
        ));
    }
    if manifest.diagnostic_state_hash_algorithm != DIAGNOSTIC_STATE_HASH_ALGORITHM {
        return Err(RlContractError(
            "unsupported diagnostic_state_hash_algorithm in manifest".to_string(),
        ));
    }
    if manifest.surface_version != H2_PREDICATE_VERSION
        || manifest.policy_surface_version != POLICY_SURFACE_VERSION
    {
        return Err(RlContractError(
            "manifest surface provenance does not match H2/policy-v5".to_string(),
        ));
    }
    Ok(())
}

pub fn validate_rollout_artifact_bundle(
    audit_records: &[EpisodeRecordV1],
    policy_records: &[PolicyEpisodeRecordV2],
    manifest: &RunManifestV1,
) -> Result<()> {
    validate_audit_episode_records(audit_records)?;
    validate_policy_episode_records(policy_records)?;
    validate_run_manifest(manifest)?;
    if audit_records.len() != policy_records.len() {
        return Err(RlContractError(format!(
            "audit/policy record-count mismatch: {} != {}",
            audit_records.len(),
            policy_records.len()
        )));
    }

    let mut episode_ids = Vec::new();
    let mut env_seeds = Vec::new();
    let mut policy_seeds = Vec::new();
    let mut aggregate = RunAggregateV1 {
        p0_wins: 0,
        p1_wins: 0,
        draws: 0,
        truncated: 0,
        halted: 0,
        total_policy_steps: 0,
        total_physical_decisions: 0,
    };
    for (record_index, (audit, policy)) in
        audit_records.iter().zip(policy_records.iter()).enumerate()
    {
        match (audit, policy) {
            (
                EpisodeRecordV1::Header {
                    stream_safety: audit_safety,
                    kernel_version: audit_kernel,
                    surface_version: audit_surface,
                    policy_surface_version: audit_policy_surface,
                    environment_hash_algorithm,
                    card_db_hash: audit_card_db,
                    matchup: audit_matchup,
                    episode_id: audit_episode,
                    game_id,
                    env_seed,
                    policy_seed,
                    deck_identifiers: audit_decks,
                    library_setup,
                    ..
                },
                PolicyEpisodeRecordV2::Header {
                    stream_safety: policy_safety,
                    kernel_version: policy_kernel,
                    surface_version: policy_surface,
                    policy_surface_version,
                    card_db_hash: policy_card_db,
                    matchup: policy_matchup,
                    episode_id: policy_episode,
                    episode_key,
                    deck_identifiers: policy_decks,
                    ..
                },
            ) => {
                if audit_safety != "privileged_audit_contains_hidden_state_diagnostics"
                    || policy_safety != "policy_safe_model_visible_v5"
                    || environment_hash_algorithm
                        != crate::policy_surface_v5::POLICY_ENVIRONMENT_HASH_ALGORITHM
                {
                    return Err(RlContractError(format!(
                        "stream_safety mismatch at paired header record {record_index}"
                    )));
                }
                if audit_kernel != policy_kernel
                    || audit_surface != policy_surface
                    || audit_policy_surface != policy_surface_version
                    || audit_card_db != policy_card_db
                    || audit_matchup != policy_matchup
                    || audit_episode != policy_episode
                    || audit_decks != policy_decks
                {
                    return Err(RlContractError(format!(
                        "audit/policy shared header mismatch at record {record_index}"
                    )));
                }
                if audit_kernel != &manifest.kernel_version
                    || audit_surface != &manifest.surface_version
                    || audit_policy_surface != &manifest.policy_surface_version
                    || audit_card_db != &manifest.card_db_hash
                    || audit_matchup != &manifest.matchup
                    || audit_decks != &manifest.deck.deck_identifiers
                    || library_setup.deck_hashes != manifest.deck.deck_hashes
                {
                    return Err(RlContractError(format!(
                        "header/manifest provenance mismatch at record {record_index}"
                    )));
                }
                if library_setup.env_seed != *env_seed
                    || game_id
                        != &format!(
                            "burn_mirror_env_{env_seed:016x}_policy_{policy_seed:016x}_game_{audit_episode:06}"
                        )
                    || episode_key != &format!("burn_mirror_episode_{policy_episode:06}")
                {
                    return Err(RlContractError(format!(
                        "episode header identity mismatch at record {record_index}"
                    )));
                }
                episode_ids.push(*audit_episode);
                env_seeds.push(*env_seed);
                policy_seeds.push(*policy_seed);
            }
            (
                EpisodeRecordV1::Decision {
                    episode_id: audit_episode,
                    step: audit_step,
                    physical_decision_id: audit_physical_id,
                    substep_index: audit_substep_index,
                    substep_count: audit_substep_count,
                    acting_player: audit_actor,
                    observation: audit_observation,
                    legal_actions: audit_actions,
                    selected_index: audit_selected_index,
                    selected_action_id: audit_selected_id,
                    reward: audit_reward,
                    ..
                },
                PolicyEpisodeRecordV2::Decision {
                    episode_id: policy_episode,
                    step: policy_step,
                    physical_decision_id: policy_physical_id,
                    substep_index: policy_substep_index,
                    substep_count: policy_substep_count,
                    acting_player: policy_actor,
                    observation: policy_observation,
                    legal_actions: policy_actions,
                    selected_index: policy_selected_index,
                    selected_action_id: policy_selected_id,
                    reward: policy_reward,
                    ..
                },
            ) => {
                if audit_episode != policy_episode
                    || audit_step != policy_step
                    || audit_physical_id != policy_physical_id
                    || audit_substep_index != policy_substep_index
                    || audit_substep_count != policy_substep_count
                    || audit_actor != policy_actor
                    || audit_observation != policy_observation
                    || audit_actions != policy_actions
                    || audit_selected_index != policy_selected_index
                    || audit_selected_id != policy_selected_id
                    || audit_reward != policy_reward
                {
                    return Err(RlContractError(format!(
                        "audit/policy decision mismatch at paired record {record_index}"
                    )));
                }
                if audit_observation.kernel_version != manifest.kernel_version
                    || audit_observation.surface_version != manifest.surface_version
                    || audit_observation.policy_surface_version != manifest.policy_surface_version
                    || audit_observation.card_db_hash != manifest.card_db_hash
                {
                    return Err(RlContractError(format!(
                        "decision/manifest provenance mismatch at paired record {record_index}"
                    )));
                }
            }
            (
                EpisodeRecordV1::Terminal {
                    episode_id: audit_episode,
                    terminal_outcome: audit_outcome,
                    terminal_classification: audit_classification,
                    winner: audit_winner,
                    terminal_reward: audit_reward,
                    policy_step_count: audit_policy_steps,
                    physical_decision_count: audit_physical_decisions,
                    ..
                },
                PolicyEpisodeRecordV2::Terminal {
                    episode_id: policy_episode,
                    terminal_outcome: policy_outcome,
                    terminal_classification: policy_classification,
                    winner: policy_winner,
                    terminal_reward: policy_reward,
                    policy_step_count: policy_steps,
                    physical_decision_count: policy_physical_decisions,
                    ..
                },
            ) => {
                if audit_episode != policy_episode
                    || audit_outcome != policy_outcome
                    || audit_classification != policy_classification
                    || audit_winner != policy_winner
                    || audit_reward != policy_reward
                    || audit_policy_steps != policy_steps
                    || audit_physical_decisions != policy_physical_decisions
                {
                    return Err(RlContractError(format!(
                        "audit/policy terminal mismatch at paired record {record_index}"
                    )));
                }
                if *audit_policy_steps > manifest.max_policy_steps
                    || *audit_physical_decisions > manifest.max_physical_decisions
                {
                    return Err(RlContractError(format!(
                        "episode {audit_episode} policy/physical counts exceed manifest caps"
                    )));
                }
                aggregate.total_policy_steps += audit_policy_steps;
                aggregate.total_physical_decisions += audit_physical_decisions;
                match audit_outcome {
                    TerminalOutcomeV1::P0Win => aggregate.p0_wins += 1,
                    TerminalOutcomeV1::P1Win => aggregate.p1_wins += 1,
                    TerminalOutcomeV1::Draw => aggregate.draws += 1,
                    TerminalOutcomeV1::Truncated => aggregate.truncated += 1,
                    TerminalOutcomeV1::Halted => aggregate.halted += 1,
                }
            }
            _ => {
                return Err(RlContractError(format!(
                    "audit/policy record-type mismatch at paired record {record_index}"
                )));
            }
        }
    }

    if manifest.game_count != episode_ids.len() as u64
        || manifest.seed.episode_ids != episode_ids
        || manifest.seed.env_seeds != env_seeds
        || manifest.seed.policy_seeds != policy_seeds
        || manifest.aggregate != aggregate
    {
        return Err(RlContractError(
            "manifest counts, episode ids, seeds, or aggregate do not match the streams"
                .to_string(),
        ));
    }
    for ((episode_id, env_seed), policy_seed) in episode_ids
        .iter()
        .zip(env_seeds.iter())
        .zip(policy_seeds.iter())
    {
        if derive_env_seed(manifest.seed.base_seed, *episode_id) != *env_seed
            || derive_policy_seed(manifest.seed.base_seed, *episode_id) != *policy_seed
        {
            return Err(RlContractError(format!(
                "manifest seed derivation mismatch for episode {episode_id}"
            )));
        }
    }
    if manifest.output_files.policy_episode_jsonl != POLICY_EPISODE_JSONL_FILENAME
        || manifest.output_files.audit_episode_jsonl != AUDIT_EPISODE_JSONL_FILENAME
        || manifest.output_files.manifest_json != MANIFEST_FILENAME
    {
        return Err(RlContractError(
            "manifest output filenames do not match the artifact contract".to_string(),
        ));
    }
    if manifest.streams.len() != 2 {
        return Err(RlContractError(
            "manifest must describe exactly the policy and audit streams".to_string(),
        ));
    }
    let policy_stream = manifest
        .streams
        .iter()
        .find(|stream| stream.filename == POLICY_EPISODE_JSONL_FILENAME)
        .ok_or_else(|| RlContractError("manifest is missing the policy stream".to_string()))?;
    let audit_stream = manifest
        .streams
        .iter()
        .find(|stream| stream.filename == AUDIT_EPISODE_JSONL_FILENAME)
        .ok_or_else(|| RlContractError("manifest is missing the audit stream".to_string()))?;
    if !policy_stream.policy_safe
        || policy_stream.contains_hidden_state_diagnostics
        || audit_stream.policy_safe
        || !audit_stream.contains_hidden_state_diagnostics
    {
        return Err(RlContractError(
            "manifest stream safety flags do not match the artifact contract".to_string(),
        ));
    }
    Ok(())
}

pub fn read_and_validate_rollout_artifacts(
    out_dir: &Path,
) -> Result<(
    Vec<EpisodeRecordV1>,
    Vec<PolicyEpisodeRecordV2>,
    RunManifestV1,
)> {
    let audit = read_audit_episode_jsonl(&out_dir.join(AUDIT_EPISODE_JSONL_FILENAME))?;
    let policy = read_policy_episode_jsonl(&out_dir.join(POLICY_EPISODE_JSONL_FILENAME))?;
    let manifest = read_run_manifest(&out_dir.join(MANIFEST_FILENAME))?;
    validate_rollout_artifact_bundle(&audit, &policy, &manifest)?;
    Ok((audit, policy, manifest))
}

pub fn write_rollout_artifacts(
    out_dir: &Path,
    audit_records: &[EpisodeRecordV1],
    policy_records: &[PolicyEpisodeRecordV2],
    manifest: &RunManifestV1,
) -> Result<()> {
    validate_rollout_artifact_bundle(audit_records, policy_records, manifest)?;
    if manifest.variable_metadata.out_dir != out_dir.display().to_string() {
        return Err(RlContractError(format!(
            "manifest out_dir {:?} does not match write destination {:?}",
            manifest.variable_metadata.out_dir,
            out_dir.display().to_string()
        )));
    }
    fs::create_dir_all(out_dir)?;
    write_jsonl_atomic(&out_dir.join(AUDIT_EPISODE_JSONL_FILENAME), audit_records)?;
    write_jsonl_atomic(&out_dir.join(POLICY_EPISODE_JSONL_FILENAME), policy_records)?;
    write_json_pretty_atomic(&out_dir.join(MANIFEST_FILENAME), manifest)?;
    Ok(())
}

pub fn validate_selected_action(
    actions: &[LegalActionCandidateV1],
    selected_index: usize,
    selected_id: &str,
) -> Result<()> {
    let Some(action) = actions.get(selected_index) else {
        return Err(RlContractError(format!(
            "selected action index {selected_index} out of range {}",
            actions.len()
        )));
    };
    if action.record.selected_index as usize != selected_index {
        return Err(RlContractError(format!(
            "selected action transport index mismatch: vector index {selected_index}, record index {}",
            action.record.selected_index
        )));
    }
    if action.record.stable_id != selected_id {
        return Err(RlContractError(format!(
            "selected action id mismatch: expected {}, got {selected_id}",
            action.record.stable_id
        )));
    }
    Ok(())
}

pub fn burn_deck_hash() -> u64 {
    runtime_deck_by_id("Burn")
        .expect("Burn is frozen in the runtime deck catalog")
        .runtime_deck_hash
}

pub fn rally_deck_hash() -> u64 {
    runtime_deck_by_id("Rally")
        .expect("Rally is frozen in the runtime deck catalog")
        .runtime_deck_hash
}

fn deck_identifiers() -> [String; 2] {
    [
        "mono_red_burn_mainboard_v1".to_string(),
        "mono_red_burn_mainboard_v1".to_string(),
    ]
}

fn validate_manifest_inputs(games: u64, summaries: &[EpisodeTerminalSummaryV1]) -> Result<()> {
    if games != summaries.len() as u64 {
        return Err(RlContractError(format!(
            "manifest game_count {games} does not match terminal summary count {}",
            summaries.len()
        )));
    }
    for summary in summaries {
        validate_terminal_summary(summary)?;
    }
    let aggregate = aggregate_summaries(summaries);
    let counted_games = aggregate.p0_wins
        + aggregate.p1_wins
        + aggregate.draws
        + aggregate.truncated
        + aggregate.halted;
    if counted_games != games {
        return Err(RlContractError(format!(
            "manifest aggregate terminal counts sum to {counted_games}, expected {games}"
        )));
    }
    Ok(())
}

fn validate_terminal_summary(summary: &EpisodeTerminalSummaryV1) -> Result<()> {
    let valid = matches!(
        (
            summary.outcome,
            summary.classification,
            summary.winner,
            summary.terminal_reward,
        ),
        (
            TerminalOutcomeV1::P0Win,
            TerminalClassificationV1::Natural,
            Some(PlayerSeatV1::P0),
            [1, -1],
        ) | (
            TerminalOutcomeV1::P1Win,
            TerminalClassificationV1::Natural,
            Some(PlayerSeatV1::P1),
            [-1, 1],
        ) | (
            TerminalOutcomeV1::Draw,
            TerminalClassificationV1::Natural,
            None,
            [0, 0]
        ) | (
            TerminalOutcomeV1::Truncated,
            TerminalClassificationV1::Truncated,
            None,
            [0, 0]
        ) | (
            TerminalOutcomeV1::Halted,
            TerminalClassificationV1::Halted,
            None,
            [0, 0]
        )
    );
    if valid {
        Ok(())
    } else {
        Err(RlContractError(format!(
            "invalid terminal tuple for episode {}: outcome={:?} classification={:?} winner={:?} reward={:?}",
            summary.episode_id,
            summary.outcome,
            summary.classification,
            summary.winner,
            summary.terminal_reward
        )))
    }
}

fn aggregate_summaries(summaries: &[EpisodeTerminalSummaryV1]) -> RunAggregateV1 {
    let mut aggregate = RunAggregateV1 {
        p0_wins: 0,
        p1_wins: 0,
        draws: 0,
        truncated: 0,
        halted: 0,
        total_policy_steps: 0,
        total_physical_decisions: 0,
    };
    for summary in summaries {
        aggregate.total_policy_steps += summary.policy_step_count;
        aggregate.total_physical_decisions += summary.physical_decision_count;
        match summary.outcome {
            TerminalOutcomeV1::P0Win => aggregate.p0_wins += 1,
            TerminalOutcomeV1::P1Win => aggregate.p1_wins += 1,
            TerminalOutcomeV1::Draw => aggregate.draws += 1,
            TerminalOutcomeV1::Truncated => aggregate.truncated += 1,
            TerminalOutcomeV1::Halted => aggregate.halted += 1,
        }
    }
    aggregate
}

fn terminal_safe_code(summary: &EpisodeTerminalSummaryV1) -> TerminalSafeCodeV2 {
    match summary.classification {
        TerminalClassificationV1::Natural => TerminalSafeCodeV2::NaturalGameOver,
        TerminalClassificationV1::Truncated => TerminalSafeCodeV2::DecisionCap,
        TerminalClassificationV1::Halted => TerminalSafeCodeV2::FailClosed,
    }
}

fn push_terminal(
    records: &mut Vec<EpisodeRecordV1>,
    summary: &EpisodeTerminalSummaryV1,
    diagnostic_state_hash: u64,
    environment_hash: u64,
) {
    records.push(EpisodeRecordV1::Terminal {
        schema_version: AUDIT_EPISODE_SCHEMA_VERSION,
        episode_id: summary.episode_id,
        terminal_outcome: summary.outcome,
        terminal_classification: summary.classification,
        winner: summary.winner,
        terminal_reward: summary.terminal_reward,
        terminal_reason: summary.terminal_reason.clone(),
        policy_step_count: summary.policy_step_count,
        physical_decision_count: summary.physical_decision_count,
        diagnostic_state_hash,
        environment_hash,
    });
}

fn push_policy_terminal(
    records: &mut Vec<PolicyEpisodeRecordV2>,
    summary: &EpisodeTerminalSummaryV1,
) {
    records.push(PolicyEpisodeRecordV2::Terminal {
        schema_version: POLICY_EPISODE_SCHEMA_VERSION,
        episode_id: summary.episode_id,
        terminal_outcome: summary.outcome,
        terminal_classification: summary.classification,
        terminal_code: terminal_safe_code(summary),
        winner: summary.winner,
        terminal_reward: summary.terminal_reward,
        policy_step_count: summary.policy_step_count,
        physical_decision_count: summary.physical_decision_count,
    });
}

fn player_status_v1(player: &crate::state::PlayerState) -> PlayerStatusV1 {
    PlayerStatusV1 {
        has_lost: player.has_lost,
        lands_played_this_turn: player.lands_played_this_turn,
        drew_from_empty: player.drew_from_empty,
        draws_this_turn: player.draws_this_turn,
        spells_cast_this_turn: player.spells_cast_this_turn,
        dungeon: player.dungeon.clone(),
    }
}

pub(crate) fn projected_card_def(state: &GameState, id: ObjectId, generation: u32) -> u16 {
    let object = state.objects.get(id);
    if object.zone_change_count == generation {
        if let Some(face) = object.v4.face_down_v1 {
            return crate::card_def::card_id_by_name(if face.disguised {
                "Face-down creature"
            } else {
                "Face-down card"
            })
            .expect("face-down sentinel registered");
        }
    }
    object.card_def
}
fn known_face_down_cards_v1(
    state: &GameState,
    observer: PlayerId,
    text_mode: ObservationTextModeV2,
) -> Result<Vec<FaceDownCardKnowledgeV1>> {
    state
        .objects
        .iter()
        .filter(|(_, object)| {
            object
                .v4
                .face_down_v1
                .is_some_and(|face| face.lookers & (1 << observer.index()) != 0)
        })
        .map(|(id, object)| {
            Ok(FaceDownCardKnowledgeV1 {
                object: card_ref(state, id)?,
                card_db_id: object.card_def,
                card_name: text_mode.card_name(object.card_def),
            })
        })
        .collect()
}

/// Positionless visible library ordering shared by frozen normalization and
/// source-only successor projections. Native indices remain private bindings.
pub(crate) fn positionless_library_candidate_order(
    semantic: &ActionSemanticV1,
    search: &DecisionLocalLibraryV6,
) -> Result<usize> {
    match semantic {
        ActionSemanticV1::ChooseEffectTarget {
            target: TargetRefV1::Object { object },
            ..
        } => search
            .cards
            .iter()
            .position(|card| card.stable == *object)
            .ok_or_else(|| {
                RlContractError("library candidate has no positionless visible card".into())
            }),
        ActionSemanticV1::FinishEffectSelection { .. } => Ok(usize::MAX),
        _ => Err(RlContractError(
            "library candidate changed semantic family".into(),
        )),
    }
}

/// Typed projection of a pending noncast copy menu. The native Vial opening
/// profile can use this projection without relaxing schema 5's opening gate.
pub fn pending_copy_entry_v1(
    state: &GameState,
    viewer: PlayerId,
) -> Option<crate::copy_entry_v1::PublicMenuV1> {
    crate::copy_entry_v1::public_menu(state, viewer)
}

pub(crate) fn card_ref(state: &GameState, id: ObjectId) -> Result<CardStableRefV1> {
    let object = state
        .objects
        .try_get(id)
        .ok_or_else(|| RlContractError(format!("object id {} missing", id.0)))?;
    if let Some(face) = object.v4.face_down_v1 {
        let sentinel = if face.disguised {
            "Face-down creature"
        } else {
            "Face-down card"
        };
        if crate::card_def::card_id_by_name(sentinel).is_none() {
            return Err(RlContractError(
                "face-down public reference requires its registered neutral sentinel".into(),
            ));
        }
    }
    Ok(CardStableRefV1 {
        arena_id: id.0,
        card_db_id: projected_card_def(state, id, object.zone_change_count),
        owner: object.owner.into(),
        controller: object.controller.into(),
        zone: object.zone,
        zone_change_count: object.zone_change_count,
    })
}

fn detached_resolving_source_ref(
    state: &GameState,
    id: ObjectId,
    context: &'static str,
) -> Result<CardStableRefV1> {
    let object = state
        .objects
        .try_get(id)
        .ok_or_else(|| RlContractError(format!("{context} source object is missing")))?;
    if object.zone != Zone::Stack {
        return Err(RlContractError(format!(
            "{context} source must retain its public Stack zone marker"
        )));
    }
    card_ref(state, id)
}

fn object_is_live_in_zone_index(state: &GameState, id: ObjectId) -> Result<bool> {
    let object = state
        .objects
        .try_get(id)
        .ok_or_else(|| RlContractError(format!("object id {} missing", id.0)))?;
    Ok(match object.zone {
        Zone::Library => state.players[object.owner.index()].library.contains(&id),
        Zone::Hand => state.players[object.owner.index()].hand.contains(&id),
        Zone::Battlefield => state.players[object.controller.index()]
            .battlefield
            .contains(&id),
        Zone::Graveyard => state.players[object.owner.index()].graveyard.contains(&id),
        Zone::Exile => state.exile.contains(&id),
        Zone::Stack => state.stack.iter().any(|item| {
            item.kind == StackItemKind::Spell
                && item.source == id
                && item.v4.source_contract.is_some_and(|contract| {
                    contract.source == id
                        && contract.card_def == object.card_def
                        && contract.owner == object.owner
                        && contract.zone_change_count == object.zone_change_count
                })
        }),
        Zone::Command => state.command.contains(&id),
    })
}

fn visible_card_ref(
    state: &GameState,
    id: ObjectId,
    acting_player: PlayerId,
) -> Result<Option<CardStableRefV1>> {
    let object = state
        .objects
        .try_get(id)
        .ok_or_else(|| RlContractError(format!("object id {} missing", id.0)))?;
    let visible = object_is_live_in_zone_index(state, id)?
        && match object.zone {
            Zone::Battlefield | Zone::Graveyard | Zone::Exile | Zone::Stack | Zone::Command => true,
            Zone::Hand => object.owner == acting_player,
            Zone::Library => false,
        };
    if visible {
        Ok(Some(card_ref(state, id)?))
    } else {
        Ok(None)
    }
}

/// Mirrors `register_objects`' (`flat_policy_v2.rs`) actual model-row
/// membership rule, which `visible_card_ref` above does not: that registry
/// also admits an opponent's hand card through `known_hand_cards_v4`
/// (`state.known_hand_cards`, populated by `state.reveal_hand_card`) when
/// this exact incarnation was previously revealed to `acting_player` and is
/// still sitting in that same hand. `visible_card_ref` treats every
/// opponent-hand object as unresolvable -- correct for
/// `object_relations_public_v4` (an attachment or an exile link never
/// originates from a revealed-hand card), but not a faithful membership
/// check for combat residue, where a bounced-and-revealed blocker is a real
/// case the registry already resolves. Used by `combat_public_v2` only.
fn combat_participant_visible_v2(
    state: &GameState,
    id: ObjectId,
    acting_player: PlayerId,
) -> Result<bool> {
    let object = state
        .objects
        .try_get(id)
        .ok_or_else(|| RlContractError(format!("object id {} missing", id.0)))?;
    if !object_is_live_in_zone_index(state, id)? {
        return Ok(false);
    }
    Ok(match object.zone {
        Zone::Battlefield | Zone::Graveyard | Zone::Exile | Zone::Stack | Zone::Command => true,
        Zone::Hand => {
            object.owner == acting_player
                || state
                    .known_hand_cards(acting_player, object.owner)
                    .iter()
                    .any(|entry| {
                        entry.object == id && entry.zone_change_count == object.zone_change_count
                    })
        }
        Zone::Library => false,
    })
}

fn visible_card_refs(
    state: &GameState,
    ids: &[ObjectId],
    acting_player: PlayerId,
) -> Result<Vec<CardStableRefV1>> {
    let mut out = Vec::new();
    for &id in ids {
        if let Some(card) = visible_card_ref(state, id, acting_player)? {
            out.push(card);
        }
    }
    Ok(out)
}

// A public reference must preserve its captured identity after an incarnation
// changes. Disguise's Stack-to-Battlefield resolution is the exception to
// revealing a departing face-down object: that next incarnation stays hidden.
pub(crate) fn projected_captured_card_def(
    state: &GameState,
    id: ObjectId,
    generation: u32,
    zone: Zone,
    captured_card_def: u16,
) -> u16 {
    if let Some(object) = state.objects.try_get(id) {
        if let Some(face) = object.v4.face_down_v1 {
            let same_incarnation = object.zone_change_count == generation;
            let disguised_resolution = face.disguised
                && zone == Zone::Stack
                && object.zone == Zone::Battlefield
                && generation.checked_add(1) == Some(object.zone_change_count);
            if same_incarnation || disguised_resolution {
                return projected_card_def(state, id, object.zone_change_count);
            }
        }
    }
    captured_card_def
}

fn paid_cost_card_refs(
    state: &GameState,
    refs: &[PaidCostRefV4],
    acting_player: PlayerId,
) -> Vec<CardStableRefV1> {
    refs.iter()
        .copied()
        .filter(|paid| paid.visible_to(acting_player))
        .map(|paid| CardStableRefV1 {
            arena_id: paid.object.0,
            card_db_id: projected_captured_card_def(
                state,
                paid.object,
                paid.zone_change_count,
                paid.zone,
                paid.card_def,
            ),
            owner: paid.owner.into(),
            controller: paid.controller.into(),
            zone: paid.zone,
            zone_change_count: paid.zone_change_count,
        })
        .collect()
}

fn stack_paid_cost_card_refs(
    state: &GameState,
    item: &StackItem,
    acting_player: PlayerId,
) -> Result<Vec<CardStableRefV1>> {
    if let Some(printings) =
        crate::lathril_receipts_v1::payment_printings(state, item).map_err(RlContractError)?
    {
        return Ok(item
            .v4
            .paid_cost_refs
            .iter()
            .zip(printings)
            .filter(|(paid, _)| paid.visible_to(acting_player))
            .map(|(paid, &printing)| CardStableRefV1 {
                arena_id: paid.object.0,
                card_db_id: printing,
                owner: paid.owner.into(),
                controller: paid.controller.into(),
                zone: paid.zone,
                zone_change_count: paid.zone_change_count,
            })
            .collect());
    }
    Ok(paid_cost_card_refs(
        state,
        &item.v4.paid_cost_refs,
        acting_player,
    ))
}

pub(crate) fn stack_item_target_ref_from_contract(
    state: &GameState,
    contract: crate::state::StackTargetContractV4,
) -> Result<TargetRefV1> {
    let crate::state::StackTargetContractV4::StackItem {
        stack_item_id,
        source,
        card_def,
        owner,
        controller,
        source_zone,
        source_zone_change_count,
        kind,
    } = contract
    else {
        return Err(RlContractError(
            "expected a stack-item target contract".into(),
        ));
    };
    Ok(TargetRefV1::StackItem {
        stack_item_id: stack_item_id.0,
        stack_index: state
            .stack
            .iter()
            .position(|item| item.v4.stack_item_id == stack_item_id)
            .map(|index| index as u32),
        controller: controller.into(),
        kind: kind.into(),
        source: CardStableRefV1 {
            arena_id: source.0,
            card_db_id: projected_captured_card_def(
                state,
                source,
                source_zone_change_count,
                source_zone,
                card_def,
            ),
            owner: owner.into(),
            controller: controller.into(),
            zone: source_zone,
            zone_change_count: source_zone_change_count,
        },
    })
}
pub(crate) fn stack_item_target_ref(
    state: &GameState,
    id: crate::ids::StackItemId,
) -> Result<TargetRefV1> {
    if !state.stack.iter().any(|item| item.v4.stack_item_id == id) {
        return Err(RlContractError("stack target no longer exists".into()));
    }
    stack_item_target_ref_from_contract(
        state,
        crate::state::StackTargetContractV4::capture(state, Target::StackItem(id)),
    )
}

fn target_ref_visible(
    state: &GameState,
    target: Target,
    acting_player: PlayerId,
) -> Result<Option<TargetRefV1>> {
    match target {
        Target::StackItem(id) => Ok(Some(stack_item_target_ref(state, id)?)),
        Target::Player(player) => Ok(Some(TargetRefV1::Player {
            player: player.into(),
        })),
        Target::Object(object) => Ok(visible_card_ref(state, object, acting_player)?
            .map(|object| TargetRefV1::Object { object })),
    }
}

fn target_refs_visible(
    state: &GameState,
    targets: &[Target],
    acting_player: PlayerId,
) -> Result<Vec<TargetRefV1>> {
    let mut out = Vec::new();
    for &target in targets {
        if let Some(target) = target_ref_visible(state, target, acting_player)? {
            out.push(target);
        }
    }
    Ok(out)
}

/// A pending effect selection may name a card in an otherwise-hidden zone
/// only when this observer knows that exact incarnation. Winding Way's
/// public reveal satisfies this for both observers; future private look or
/// hand selections therefore fail closed for a non-chooser instead of
/// leaking candidate identities through the generic pending context.
fn effect_target_ref_visible(
    state: &GameState,
    target: Target,
    acting_player: PlayerId,
) -> Result<TargetRefV1> {
    if let Target::StackItem(id) = target {
        return stack_item_target_ref(state, id);
    }
    let Target::Object(object_id) = target else {
        let Target::Player(player) = target else {
            unreachable!("Target has only player and object variants")
        };
        return Ok(TargetRefV1::Player {
            player: player.into(),
        });
    };
    let object = state
        .objects
        .try_get(object_id)
        .ok_or_else(|| RlContractError(format!("object id {} missing", object_id.0)))?;
    if let Some(visible) = visible_card_ref(state, object_id, acting_player)? {
        return Ok(TargetRefV1::Object { object: visible });
    }

    let known = match object.zone {
        Zone::Library => state
            .known_library_cards(acting_player, object.owner)
            .iter()
            .any(|entry| {
                entry.object == object_id
                    && entry.zone_change_count == object.zone_change_count
                    && state.players[object.owner.index()]
                        .library
                        .get(entry.position as usize)
                        .is_some_and(|&candidate| candidate == object_id)
            }),
        Zone::Hand => state
            .known_hand_cards(acting_player, object.owner)
            .iter()
            .any(|entry| {
                entry.object == object_id && entry.zone_change_count == object.zone_change_count
            }),
        _ => false,
    };
    if !known {
        return Err(RlContractError(format!(
            "pending effect target object {} is hidden from {:?}",
            object_id.0, acting_player
        )));
    }
    Ok(TargetRefV1::Object {
        object: card_ref(state, object_id)?,
    })
}

/// Frozen RL card rows have no revival or fellowship counter field. Refuse
/// before projecting any card carrying one through those older shapes. Keep this guard in `rl.rs`
/// so the existing RL source-identity closure covers the behavior.
fn require_legacy_public_counter_schema(state: &GameState, object: ObjectId) -> Result<()> {
    if state
        .objects
        .try_get(object)
        .is_some_and(|o| o.counters.stash != 0)
    {
        return Err(RlContractError(
            "legacy public counter schema cannot represent stash counters".into(),
        ));
    }
    if state.objects.try_get(object).is_some_and(|o| {
        o.v4.face_down_v1.is_none()
            && (crate::progenitus_v1::definition(o.card_def)
                || crate::leyline_axe_v1::definition(o.card_def)
                || crate::effect::harvester_v1::definition(o.card_def)
                || crate::engine::omniscience_cast_v1::definition(o.card_def)
                || crate::effect::sphinx_lore_v1::definition(o.card_def)
                || crate::effect::greatwurm_v1::definition(o.card_def)
                || crate::effect::kykar_v1::definition(o.card_def)
                || crate::effect::kykar_v1::token_definition(o.card_def))
    }) {
        return Err(RlContractError(
            "Kykar requires a distinct complete consumer".into(),
        ));
    }
    if state.objects.try_get(object).is_some_and(|o| {
        o.v4.face_down_v1.is_none()
            && CARD_DEFS[usize::from(o.card_def)].name == "Loot, Exuberant Explorer"
    }) {
        return Err(RlContractError(
            "Loot requires a distinct complete consumer".into(),
        ));
    }
    if state.objects.try_get(object).is_some_and(|o| {
        o.v4.face_down_v1.is_none()
            && CARD_DEFS[usize::from(o.card_def)].name == "Curator of Destinies"
    }) {
        return Err(RlContractError(
            "Curator private piles require a distinct complete consumer".into(),
        ));
    }
    if state.objects.try_get(object).is_some_and(|o| {
        o.v4.face_down_v1.is_none() && CARD_DEFS[usize::from(o.card_def)].name == "Electroduplicate"
    }) {
        return Err(RlContractError(
            "Electroduplicate requires a distinct complete consumer".into(),
        ));
    }

    if state
        .objects
        .try_get(object)
        .is_some_and(|o| o.v4.face_down_v1.is_none() && crate::event::is_lathril_v1(o.card_def))
    {
        return Err(RlContractError(
            "Lathril requires its distinct complete consumer".into(),
        ));
    }

    if state.objects.try_get(object).is_some_and(|o| {
        o.v4.face_down_v1.is_none()
            && CARD_DEFS[usize::from(o.card_def)].name == "Consuming Aberration"
    }) {
        return Err(RlContractError(
            "Aberration requires its distinct complete consumer".into(),
        ));
    }

    if state.objects.try_get(object).is_some_and(|live| {
        live.v4.face_down_v1.is_none() && crate::event::is_sphinxs_tutelage_v1(live.card_def)
    }) {
        return Err(RlContractError(
            "Tutelage requires its distinct complete consumer".into(),
        ));
    }
    if state.objects.try_get(object).is_some_and(|live| {
        live.v4.kinship_type_v1.is_some()
            || CARD_DEFS
                .get(usize::from(live.card_def))
                .is_some_and(|d| d.creature_type_entry_v1.is_some())
    }) {
        return Err(RlContractError(
            "creature type entry requires its native-only successor".into(),
        ));
    }
    if state
        .objects
        .try_get(object)
        .is_some_and(|live| live.counters.fellowship != 0)
    {
        return Err(RlContractError(
            "legacy public counter schema cannot represent fellowship counters".into(),
        ));
    }
    if state
        .objects
        .try_get(object)
        .is_some_and(|live| live.counters.revival != 0)
    {
        Err(RlContractError(
            "legacy public counter schema cannot represent revival counters".into(),
        ))
    } else {
        Ok(())
    }
}

fn public_card(state: &GameState, id: ObjectId) -> Result<CardPublicV1> {
    crate::drake_hatcher_v1::require_public_counter(state, id).map_err(RlContractError)?;
    let object = state
        .objects
        .try_get(id)
        .ok_or_else(|| RlContractError(format!("object id {} missing", id.0)))?;
    require_legacy_public_counter_schema(state, id)?;
    if object.counters.soul != 0 {
        return Err(RlContractError(
            "public counter schema cannot represent soul counters".into(),
        ));
    }
    Ok(CardPublicV1 {
        stable: card_ref(state, id)?,
        card_name: if object.v4.face_down_v1.is_some() {
            card_name(projected_card_def(state, id, object.zone_change_count))
        } else if object.v4.face_index == 1
            || card_effective_identity_v1(state, id).is_some()
            || crate::continuous_characteristics_v1::creature_override(state, id).is_some()
        {
            engine::effective_name(state, id).to_string()
        } else {
            card_name(object.card_def)
        },
        tapped: object.tapped,
        summoning_sick: object.summoning_sick,
        damage: u16::try_from(object.damage)
            .map_err(|_| RlContractError("schema-v1 cannot represent wide damage".into()))?,
        counters: CountersV1 {
            plus1_plus1: i16::try_from(object.counters.plus1_plus1)
                .map_err(|_| RlContractError("schema-v1 cannot represent wide counters".into()))?,
            minus1_minus1: object.counters.minus1_minus1,
            minus0_minus1: object.counters.minus0_minus1,
            stun: object.counters.stun,
            lore: object.counters.lore,
            oil: object.counters.oil,
            charge: object.counters.charge,
            net: object.counters.net,
        },
        attachments: object.attachments.iter().map(|id| id.0).collect(),
        plotted_turn: object.plotted_turn,
    })
}

fn public_card_v2(
    state: &GameState,
    id: ObjectId,
    text_mode: ObservationTextModeV2,
) -> Result<CardPublicV2> {
    crate::continuous_source_frame_v1::with_frame(state, || {
        public_card_v2_unframed(state, id, text_mode)
    })
}
// The body of the function above, run inside its source-list frame.
fn public_card_v2_unframed(
    state: &GameState,
    id: ObjectId,
    text_mode: ObservationTextModeV2,
) -> Result<CardPublicV2> {
    let object = state
        .objects
        .try_get(id)
        .ok_or_else(|| RlContractError(format!("object id {} missing", id.0)))?;
    if object.counters.soul != 0
        && !(matches!(
            text_mode,
            ObservationTextModeV2::RavenousV51Artifact
                | ObservationTextModeV2::PreparedV57Artifact
                | ObservationTextModeV2::NextFiveV59Artifact
                | ObservationTextModeV2::GraveyardReturnV61Artifact
                | ObservationTextModeV2::CallV62Artifact
                | ObservationTextModeV2::EndTurnV68Artifact
                | ObservationTextModeV2::GenesisWaveV69Artifact
                | ObservationTextModeV2::VivienV70Artifact
                | ObservationTextModeV2::MuldrothaV71Artifact
                | ObservationTextModeV2::TinybonesV72Artifact
                | ObservationTextModeV2::LilianaV73Artifact
                | ObservationTextModeV2::ChandraV74Artifact
                | ObservationTextModeV2::KaitoV75Artifact
        ) && object.zone == Zone::Battlefield)
    {
        return Err(RlContractError(
            "public counter schema cannot represent soul counters".into(),
        ));
    }
    public_card_v2_non_soul_fields(state, id, text_mode)
}

/// Only the V51 card wrapper may use this omission explicitly: it publishes
/// mandatory exact soul, wide counter and damage fields alongside this base.
/// Legacy observation paths continue through `public_card_v2` and its refusal.
pub(crate) fn public_card_v51_base(state: &GameState, id: ObjectId) -> Result<CardPublicV2> {
    public_card_v2_non_soul_fields(state, id, ObservationTextModeV2::FullArtifact)
}

/// Layout-compatible fields are subordinate to V57's complete native-width roster.
pub(crate) fn public_card_prepared_compat_v57(
    state: &GameState,
    id: ObjectId,
) -> Result<CardPublicV2> {
    public_card_v2_non_soul_fields(state, id, ObservationTextModeV2::PreparedV57Artifact)
}
pub(crate) fn public_card_graveyard_return_compat_v61(
    state: &GameState,
    id: ObjectId,
) -> Result<CardPublicV2> {
    public_card_v2_non_soul_fields(state, id, ObservationTextModeV2::GraveyardReturnV61Artifact)
}
pub(crate) fn public_card_call_compat_v62(state: &GameState, id: ObjectId) -> Result<CardPublicV2> {
    public_card_v2_non_soul_fields(state, id, ObservationTextModeV2::CallV62Artifact)
}
pub(crate) fn public_card_tinybones_compat_v72(
    state: &GameState,
    id: ObjectId,
) -> Result<CardPublicV2> {
    public_card_v2_non_soul_fields(state, id, ObservationTextModeV2::TinybonesV72Artifact)
}
pub(crate) fn policy_observation_extensions_prepared_v57(
    state: &GameState,
    actor: PlayerId,
) -> Result<PolicyObservationExtensionsV6> {
    crate::prepared_observation_v57::validate_state(state).map_err(RlContractError)?;
    policy_observation_extensions_conqueror_inner_v49_fake_v50(
        state,
        actor,
        ObservationTextModeV2::PreparedV57Artifact,
        true,
        true,
        (true, true, true, true),
        true,
        true,
        None,
        LimitedAppendixV1::Legacy,
    )
}
pub(crate) fn core_policy_action_candidates_prepared_v57(
    decision: &PolicyDecisionV5,
    state: &GameState,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    crate::prepared_observation_v57::validate_state(state).map_err(RlContractError)?;
    core_policy_action_candidates_fake_scoped_v50(decision, state, true, true, true, true)
}

pub(crate) fn policy_observation_extensions_next_five_v59(
    state: &GameState,
    actor: PlayerId,
) -> Result<PolicyObservationExtensionsV6> {
    crate::next_five_observation_v59::validate_state(state).map_err(RlContractError)?;
    policy_observation_extensions_conqueror_inner_v49_fake_v50(
        state,
        actor,
        ObservationTextModeV2::NextFiveV59Artifact,
        true,
        true,
        (true, true, true, true),
        true,
        true,
        None,
        LimitedAppendixV1::Legacy,
    )
}
pub(crate) fn core_policy_action_candidates_next_five_v59(
    decision: &PolicyDecisionV5,
    state: &GameState,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    crate::next_five_observation_v59::validate_state(state).map_err(RlContractError)?;
    core_policy_action_candidates_next_five_scoped_v59(
        decision,
        state,
        true,
        true,
        true,
        true,
        CommonProjectionScopeV42::NextFiveV59,
    )
}

/// Read-only V61 source projection. This does not admit an owning consumer.
pub(crate) fn core_policy_action_candidates_graveyard_return_v61(
    decision: &PolicyDecisionV5,
    state: &GameState,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    crate::graveyard_return_observation_v61::validate_state(state).map_err(RlContractError)?;
    core_policy_action_candidates_next_five_scoped_v59(
        decision,
        state,
        true,
        true,
        true,
        true,
        CommonProjectionScopeV42::GraveyardReturnV61,
    )
}
pub(crate) fn core_policy_action_candidates_call_v62(
    decision: &PolicyDecisionV5,
    state: &GameState,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    crate::call_observation_v62::validate_state(state).map_err(RlContractError)?;
    core_policy_action_candidates_next_five_scoped_v59(
        decision,
        state,
        true,
        true,
        true,
        true,
        CommonProjectionScopeV42::CallV62,
    )
}

pub(crate) fn core_policy_action_candidates_end_turn_v68(
    decision: &PolicyDecisionV5,
    state: &GameState,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    crate::end_turn_observation_v68::validate_state(state).map_err(RlContractError)?;
    core_policy_action_candidates_next_five_scoped_v59(
        decision,
        state,
        true,
        true,
        true,
        true,
        CommonProjectionScopeV42::EndTurnV68,
    )
}
pub(crate) fn core_policy_action_candidates_genesis_wave_v69(
    decision: &PolicyDecisionV5,
    state: &GameState,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    crate::genesis_wave_observation_v69::validate_state(state).map_err(RlContractError)?;
    core_policy_action_candidates_next_five_scoped_v59(
        decision,
        state,
        true,
        true,
        true,
        true,
        CommonProjectionScopeV42::GenesisWaveV69,
    )
}
pub(crate) fn core_policy_action_candidates_vivien_v70(
    decision: &PolicyDecisionV5,
    state: &GameState,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    crate::vivien_observation_v70::validate_state(state).map_err(RlContractError)?;
    core_policy_action_candidates_next_five_scoped_v59(
        decision,
        state,
        true,
        true,
        true,
        true,
        CommonProjectionScopeV42::VivienV70,
    )
}
pub(crate) fn core_policy_action_candidates_muldrotha_v71(
    decision: &PolicyDecisionV5,
    state: &GameState,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    crate::muldrotha_observation_v71::validate_state(state).map_err(RlContractError)?;
    core_policy_action_candidates_next_five_scoped_v59(
        decision,
        state,
        true,
        true,
        true,
        true,
        CommonProjectionScopeV42::MuldrothaV71,
    )
}
pub(crate) fn core_policy_action_candidates_tinybones_v72(
    decision: &PolicyDecisionV5,
    state: &GameState,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    crate::tinybones_observation_v72::validate_state(state).map_err(RlContractError)?;
    core_policy_action_candidates_next_five_scoped_v59(
        decision,
        state,
        true,
        true,
        true,
        true,
        CommonProjectionScopeV42::TinybonesV72,
    )
}
pub(crate) fn core_policy_action_candidates_liliana_v73(
    decision: &PolicyDecisionV5,
    state: &GameState,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    crate::liliana_observation_v73::validate_state(state).map_err(RlContractError)?;
    core_policy_action_candidates_next_five_scoped_v59(
        decision,
        state,
        true,
        true,
        true,
        true,
        CommonProjectionScopeV42::LilianaV73,
    )
}
pub(crate) fn core_policy_action_candidates_chandra_v74(
    decision: &PolicyDecisionV5,
    state: &GameState,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    crate::chandra_observation_v74::validate_state(state).map_err(RlContractError)?;
    core_policy_action_candidates_next_five_scoped_v59(
        decision,
        state,
        true,
        true,
        true,
        true,
        CommonProjectionScopeV42::ChandraV74,
    )
}
pub(crate) fn core_policy_action_candidates_kaito_scoped_v75(
    decision: &PolicyDecisionV5,
    state: &GameState,
    appendix: crate::policy_surface_v5::LimitedAppendixV1,
) -> Result<Vec<CorePolicyActionCandidateV1>> {
    crate::kaito_observation_v75::validate_state_scoped(state, appendix)
        .map_err(RlContractError)?;
    let mut candidates = core_policy_action_candidates_next_five_scoped_v59(
        decision,
        state,
        true,
        true,
        true,
        true,
        CommonProjectionScopeV42::KaitoV75,
    )?;
    if appendix == LimitedAppendixV1::FullPool {
        use crate::limited_full_pool_consumer_v1::trigger_programs::{self, ProgramV1};
        if let PolicyDecisionV5::Surface(SurfaceDecision::Decision(Decision::ChooseTriggerMode {
            player,
            source,
            ..
        })) = decision
        {
            if let Some(pending) = state.engine.pending_triggers.first().filter(|row| {
                row.source == *source
                    && row.controller == *player
                    && row.source_contract.is_some_and(|source| {
                        matches!(
                            trigger_programs::printed_program(source, &row.effect),
                            Some(ProgramV1::SylvanChooseMode | ProgramV1::WardensChooseMode)
                        )
                    })
            }) {
                if let Some(reference) = crate::kaito_observation_v75::pending_source_reference(
                    state, pending, appendix,
                )? {
                    for candidate in &mut candidates {
                        if let ActionSemanticV1::ChooseSpellMode { source, .. } =
                            &mut candidate.semantic
                        {
                            *source = reference.clone();
                        }
                    }
                }
            }
        }
        if let PolicyDecisionV5::Surface(SurfaceDecision::Decision(
            Decision::ChooseEffectOption { player, source, .. },
        )) = decision
        {
            let resolving = state
                .engine
                .pending_effect
                .as_ref()
                .map(|p| &p.resolving_item);
            if let Some(item) = resolving.filter(|item| {
                item.kind == StackItemKind::TriggeredAbility
                    && item.source == *source
                    && item.controller == *player
                    && item.v4.granted_by.is_none()
                    && item
                        .v4
                        .ability_source_contract
                        .zip(item.inline_effect.as_ref())
                        .is_some_and(|(contract, effect)| {
                            trigger_programs::printed_program(contract, effect)
                                == Some(ProgramV1::KioraThreshold)
                        })
            }) {
                crate::effect::validate_pending_effect_choice(state).map_err(RlContractError)?;
                crate::engine::validated_stack_item_target_spec(item, state)
                    .map_err(RlContractError)?;
                // Match the frozen public source before the sampler compares
                // original candidates. Its later library printing is private.
                let reference = frozen_stack_source_ref(state, item)?;
                for candidate in &mut candidates {
                    if let ActionSemanticV1::ChooseEffectOption { source, .. } =
                        &mut candidate.semantic
                    {
                        *source = reference.clone();
                    }
                }
            }
        }
    }
    Ok(candidates)
}

fn public_card_v2_non_soul_fields(
    state: &GameState,
    id: ObjectId,
    text_mode: ObservationTextModeV2,
) -> Result<CardPublicV2> {
    if !matches!(
        text_mode,
        ObservationTextModeV2::PreparedV57Artifact
            | ObservationTextModeV2::NextFiveV59Artifact
            | ObservationTextModeV2::GraveyardReturnV61Artifact
            | ObservationTextModeV2::CallV62Artifact
            | ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::drake_hatcher_v1::require_public_counter(state, id).map_err(RlContractError)?;
    }
    let object = state
        .objects
        .try_get(id)
        .ok_or_else(|| RlContractError(format!("object id {} missing", id.0)))?;
    if matches!(
        text_mode,
        ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::tinybones_public_v72::counters(state, id).map_err(RlContractError)?;
    } else if matches!(
        text_mode,
        ObservationTextModeV2::CallV62Artifact
            | ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::graveyard_return_public_v61::counter_values_call_compat_v62(state, id)
            .map_err(RlContractError)?;
    } else if text_mode == ObservationTextModeV2::GraveyardReturnV61Artifact {
        crate::graveyard_return_public_v61::counter_values(state, id).map_err(RlContractError)?;
    } else {
        require_legacy_public_counter_schema(state, id)?;
    }
    Ok(CardPublicV2 {
        stable: card_ref(state, id)?,
        card_name: if object.v4.face_down_v1.is_some() {
            text_mode.card_name(projected_card_def(state, id, object.zone_change_count))
        } else if matches!(
            text_mode,
            ObservationTextModeV2::FullArtifact
                | ObservationTextModeV2::RavenousV51Artifact
                | ObservationTextModeV2::PreparedV57Artifact
                | ObservationTextModeV2::NextFiveV59Artifact
                | ObservationTextModeV2::GraveyardReturnV61Artifact
                | ObservationTextModeV2::CallV62Artifact
                | ObservationTextModeV2::EndTurnV68Artifact
                | ObservationTextModeV2::GenesisWaveV69Artifact
                | ObservationTextModeV2::VivienV70Artifact
                | ObservationTextModeV2::MuldrothaV71Artifact
                | ObservationTextModeV2::TinybonesV72Artifact
                | ObservationTextModeV2::LilianaV73Artifact
                | ObservationTextModeV2::ChandraV74Artifact
                | ObservationTextModeV2::KaitoV75Artifact
        ) && (object.v4.face_index == 1
            || card_effective_identity_v1(state, id).is_some()
            || crate::continuous_characteristics_v1::creature_override(state, id).is_some())
        {
            engine::effective_name(state, id).to_string()
        } else {
            text_mode.card_name(object.card_def)
        },
        tapped: object.tapped,
        summoning_sick: object.summoning_sick,
        // engine_context.wide_marked_damage overrides this legacy slot.
        damage: u16::try_from(object.damage).unwrap_or(0),
        counters: CountersV1 {
            // Extended counts live in engine_context.wide_plus_one_counters.
            // Zero is the legacy placeholder; flat publication refuses this state.
            plus1_plus1: i16::try_from(object.counters.plus1_plus1).unwrap_or(0),
            minus1_minus1: object.counters.minus1_minus1,
            minus0_minus1: object.counters.minus0_minus1,
            stun: object.counters.stun,
            lore: object.counters.lore,
            oil: object.counters.oil,
            charge: object.counters.charge,
            net: object.counters.net,
        },
        attachments: object.attachments.iter().map(|id| id.0).collect(),
        plotted_turn: object.plotted_turn,
        is_token: object.v4.is_token,
        face_index: object.v4.face_index,
        chosen_color: object.v4.chosen_color,
        entered_battlefield_turn: object.v4.entered_battlefield_turn,
        ability_uses_this_turn: object
            .v4
            .ability_uses_this_turn
            .iter()
            .map(|entry| AbilityUsePublicV4 {
                ability_kind: entry.ability_kind,
                ability_index: entry.ability_index,
                uses: entry.uses,
            })
            .collect(),
        skip_next_untap: object.v4.skip_next_untap,
        goaded_by: object
            .v4
            .goaded_by
            .iter()
            .map(|entry| GoadPublicV4 {
                player: entry.player.into(),
                expires_at_turn: entry.expires_at_turn,
            })
            .collect(),
        creature_upgrade: object.v4.creature_upgrade.clone(),
        characteristics: card_characteristics_v2(state, id),
    })
}

fn public_cards(state: &GameState, ids: &[ObjectId]) -> Result<Vec<CardPublicV1>> {
    ids.iter().map(|&id| public_card(state, id)).collect()
}

fn public_cards_v2(
    state: &GameState,
    ids: &[ObjectId],
    text_mode: ObservationTextModeV2,
) -> Result<Vec<CardPublicV2>> {
    crate::continuous_source_frame_v1::with_frame(state, || {
        public_cards_v2_unframed(state, ids, text_mode)
    })
}
// The body of the function above, run inside its source-list frame.
fn public_cards_v2_unframed(
    state: &GameState,
    ids: &[ObjectId],
    text_mode: ObservationTextModeV2,
) -> Result<Vec<CardPublicV2>> {
    ids.iter()
        .map(|&id| public_card_v2(state, id, text_mode))
        .collect()
}

fn private_card(
    state: &GameState,
    id: ObjectId,
    text_mode: ObservationTextModeV2,
    appendix: LimitedAppendixV1,
) -> Result<CardPrivateV1> {
    if state.objects.try_get(id).is_some_and(|o| {
        o.v4.face_down_v1.is_none()
            && ((!appendix.includes(LimitedAppendixV1::Progenitus)
                && crate::progenitus_v1::definition(o.card_def))
                || (!appendix.includes(LimitedAppendixV1::LeylineAxe)
                    && crate::leyline_axe_v1::definition(o.card_def))
                || (!appendix.includes(LimitedAppendixV1::ThousandYearStorm)
                    && crate::effect::thousand_year_storm_v1::definition(o.card_def))
                || (!appendix.includes(LimitedAppendixV1::Harvester)
                    && crate::effect::harvester_v1::definition(o.card_def))
                || (!appendix.includes(LimitedAppendixV1::Omniscience)
                    && crate::engine::omniscience_cast_v1::definition(o.card_def))
                || (!appendix.includes(LimitedAppendixV1::SphinxLore)
                    && crate::effect::sphinx_lore_v1::definition(o.card_def))
                || (!appendix.includes(LimitedAppendixV1::Greatwurm)
                    && crate::effect::greatwurm_v1::definition(o.card_def))
                || (!appendix.includes(LimitedAppendixV1::Kykar)
                    && (crate::effect::kykar_v1::definition(o.card_def)
                        || crate::effect::kykar_v1::token_definition(o.card_def))))
    }) {
        return Err(RlContractError(
            "Kykar requires a distinct complete consumer".into(),
        ));
    }
    if state.objects.try_get(id).is_some_and(|o| {
        o.v4.face_down_v1.is_none()
            && !appendix.includes(LimitedAppendixV1::Loot)
            && CARD_DEFS[usize::from(o.card_def)].name == "Loot, Exuberant Explorer"
    }) {
        return Err(RlContractError(
            "Loot requires a distinct complete consumer".into(),
        ));
    }
    if !appendix.includes(LimitedAppendixV1::FiendArtisan)
        && state.objects.try_get(id).is_some_and(|o| {
            o.v4.face_down_v1.is_none() && crate::effect::fiend_artisan_v1::definition(o.card_def)
        })
    {
        return Err(RlContractError(
            "Fiend Artisan requires its distinct complete consumer".into(),
        ));
    }
    if !appendix.includes(LimitedAppendixV1::Etali)
        && state.objects.try_get(id).is_some_and(|o| {
            o.v4.face_down_v1.is_none()
                && crate::etali_primal_storm_public_v1::definition(o.card_def)
        })
    {
        return Err(RlContractError(
            "Etali requires its distinct complete consumer".into(),
        ));
    }
    if state.objects.try_get(id).is_some_and(|o| {
        o.v4.face_down_v1.is_none()
            && !appendix.includes(LimitedAppendixV1::Curator)
            && CARD_DEFS[usize::from(o.card_def)].name == "Curator of Destinies"
    }) {
        return Err(RlContractError(
            "Curator private piles require a distinct complete consumer".into(),
        ));
    }
    if state.objects.try_get(id).is_some_and(|o| {
        o.v4.face_down_v1.is_none()
            && !appendix.includes(LimitedAppendixV1::Electroduplicate)
            && CARD_DEFS[usize::from(o.card_def)].name == "Electroduplicate"
    }) {
        return Err(RlContractError(
            "Electroduplicate requires a distinct complete consumer".into(),
        ));
    }

    if state.objects.try_get(id).is_some_and(|live| {
        !(appendix.includes(LimitedAppendixV1::ChosenType)
            && crate::banner_of_kinship_v1::entry::owns_entry_definition(live.card_def))
            && (live.v4.kinship_type_v1.is_some()
                || CARD_DEFS
                    .get(usize::from(live.card_def))
                    .is_some_and(|d| d.creature_type_entry_v1.is_some()))
    }) {
        return Err(RlContractError(
            "creature type entry requires its native-only successor".into(),
        ));
    }
    // Callers have already selected an actor-authorized identity: own hand,
    // known hand/library, or a visible choice. Do not scan concealed zones.
    if !matches!(
        text_mode,
        ObservationTextModeV2::PreparedV57Artifact
            | ObservationTextModeV2::NextFiveV59Artifact
            | ObservationTextModeV2::GraveyardReturnV61Artifact
            | ObservationTextModeV2::CallV62Artifact
            | ObservationTextModeV2::EndTurnV68Artifact
            | ObservationTextModeV2::GenesisWaveV69Artifact
            | ObservationTextModeV2::VivienV70Artifact
            | ObservationTextModeV2::MuldrothaV71Artifact
            | ObservationTextModeV2::TinybonesV72Artifact
            | ObservationTextModeV2::LilianaV73Artifact
            | ObservationTextModeV2::ChandraV74Artifact
            | ObservationTextModeV2::KaitoV75Artifact
    ) {
        crate::drake_hatcher_v1::require_public_counter(state, id).map_err(RlContractError)?;
    }
    let object = state
        .objects
        .try_get(id)
        .ok_or_else(|| RlContractError(format!("object id {} missing", id.0)))?;
    Ok(CardPrivateV1 {
        stable: card_ref(state, id)?,
        card_name: text_mode.card_name(object.card_def),
    })
}

fn known_library_cards_v4(
    state: &GameState,
    observer: PlayerId,
    text_mode: ObservationTextModeV2,
    appendix: LimitedAppendixV1,
) -> Result<[Vec<KnownLibraryCardV4>; 2]> {
    let mut result: [Vec<KnownLibraryCardV4>; 2] = std::array::from_fn(|_| Vec::new());
    for owner in [PlayerId::P0, PlayerId::P1] {
        for entry in state.known_library_cards(observer, owner) {
            let library = &state.players[owner.index()].library;
            let Some(&object) = library.get(entry.position as usize) else {
                return Err(RlContractError(format!(
                    "known library position {} is outside {:?}'s library",
                    entry.position, owner
                )));
            };
            if object != entry.object
                || state.objects.get(object).zone_change_count != entry.zone_change_count
            {
                return Err(RlContractError(
                    "known library entry does not match the live object incarnation".to_string(),
                ));
            }
            result[owner.index()].push(KnownLibraryCardV4 {
                position: entry.position,
                card: private_card(state, object, text_mode, appendix)?,
            });
        }
    }
    Ok(result)
}

fn known_hand_cards_v4(
    state: &GameState,
    observer: PlayerId,
    text_mode: ObservationTextModeV2,
    appendix: LimitedAppendixV1,
) -> Result<[Vec<CardPrivateV1>; 2]> {
    let mut result: [Vec<CardPrivateV1>; 2] = std::array::from_fn(|_| Vec::new());
    for owner in [PlayerId::P0, PlayerId::P1] {
        if owner == observer {
            continue;
        }
        for entry in state.known_hand_cards(observer, owner) {
            let object = state.objects.try_get(entry.object).ok_or_else(|| {
                RlContractError(format!("known hand object {} is missing", entry.object))
            })?;
            if object.owner != owner
                || object.zone != Zone::Hand
                || object.zone_change_count != entry.zone_change_count
                || !state.players[owner.index()].hand.contains(&entry.object)
            {
                return Err(RlContractError(
                    "known hand entry does not match the live object incarnation".to_string(),
                ));
            }
            result[owner.index()].push(private_card(state, entry.object, text_mode, appendix)?);
        }
    }
    Ok(result)
}

fn card_effective_identity_v1(state: &GameState, id: ObjectId) -> Option<EffectiveIdentityV1> {
    let object = state.objects.get(id);
    if object.v4.face_down_v1.is_some() {
        return None;
    }
    let definition = &CARD_DEFS[object.card_def as usize];
    let needs_identity = definition.name == "Unholy Annex // Ritual Chamber"
        || engine::effective_supertypes(state, id) != definition.supertypes;
    needs_identity.then(|| EffectiveIdentityV1 {
        names: engine::effective_names(state, id)
            .into_iter()
            .map(str::to_owned)
            .collect(),
        mana_value: engine::object_mana_value(state, id),
        supertypes: engine::effective_supertypes(state, id)
            .iter()
            .map(|value| format!("{value:?}"))
            .collect(),
    })
}

fn card_characteristics_v2(state: &GameState, id: ObjectId) -> CardCharacteristicsV2 {
    let object = state.objects.get(id);
    let base_power = engine::effective_base_power(state, id);
    let base_toughness = engine::effective_base_toughness(state, id);
    let has_pt = base_power.is_some() || base_toughness.is_some();
    // One query for the fourteen keyword flags below.
    let keywords = engine::effective_keywords(
        state,
        id,
        Keywords(
            [
                Keywords::FLYING,
                Keywords::REACH,
                Keywords::HASTE,
                Keywords::VIGILANCE,
                Keywords::TRAMPLE,
                Keywords::FIRST_STRIKE,
                Keywords::DOUBLE_STRIKE,
                Keywords::DEATHTOUCH,
                Keywords::MENACE,
                Keywords::DEFENDER,
                Keywords::LIFELINK,
                Keywords::HEXPROOF,
                Keywords::INDESTRUCTIBLE,
                Keywords::PROTECTION_FROM_MONOCOLORED,
            ]
            .iter()
            .fold(0, |all, k| all | k.0),
        ),
    );
    CardCharacteristicsV2 {
        effective_identity: card_effective_identity_v1(state, id),
        legend_rules: crate::standard_legends_v1::characteristics(state, id),
        legend_return_sources: object.v4.melira_protection_v1.as_ref().map(|sources| {
            sources
                .iter()
                .map(|source| CardStableRefV1 {
                    arena_id: source.source.0,
                    card_db_id: source.card_def,
                    owner: source.owner.into(),
                    controller: source.controller.into(),
                    zone: source.zone,
                    zone_change_count: source.zone_change_count,
                })
                .collect()
        }),
        base_pt_until_end_of_turn: state
            .objects
            .get(id)
            .v4
            .temporary_base_pt_v1
            .map(|(power, toughness, _)| [power, toughness]),
        type_flags: CardTypeFlagsV2 {
            land: engine::object_has_type(state, id, CardType::Land),
            creature: engine::object_has_type(state, id, CardType::Creature),
            instant: engine::object_has_type(state, id, CardType::Instant),
            sorcery: engine::object_has_type(state, id, CardType::Sorcery),
            artifact: engine::object_has_type(state, id, CardType::Artifact),
            enchantment: engine::object_has_type(state, id, CardType::Enchantment),
        },
        base_power,
        base_toughness,
        effective_power: has_pt.then(|| engine::effective_power(state, id)),
        effective_toughness: has_pt.then(|| engine::effective_toughness(state, id)),
        effective_color_mask: engine::object_color_mask(state, id),
        effective_subtype_ids: engine::effective_subtype_ids(state, id),
        effective_keywords: KeywordFlagsV2 {
            flying: keywords.has(Keywords::FLYING),
            reach: keywords.has(Keywords::REACH),
            haste: keywords.has(Keywords::HASTE),
            vigilance: keywords.has(Keywords::VIGILANCE),
            trample: keywords.has(Keywords::TRAMPLE),
            first_strike: keywords.has(Keywords::FIRST_STRIKE),
            double_strike: keywords.has(Keywords::DOUBLE_STRIKE),
            deathtouch: keywords.has(Keywords::DEATHTOUCH),
            menace: keywords.has(Keywords::MENACE),
            defender: keywords.has(Keywords::DEFENDER),
            lifelink: keywords.has(Keywords::LIFELINK),
            hexproof: keywords.has(Keywords::HEXPROOF),
            indestructible: keywords.has(Keywords::INDESTRUCTIBLE),
            protection_from_monocolored: keywords.has(Keywords::PROTECTION_FROM_MONOCOLORED),
            ward_generic: if object.v4.face_down_v1.is_some_and(|face| face.disguised)
                && crate::continuous_characteristics_v1::removal_timestamp(state, id).is_none()
            {
                2
            } else if crate::continuous_characteristics_v1::printed_abilities_active(state, id) {
                object.v4.ward_generic
            } else {
                0
            },
            minimum_blockers: if engine::object_has_type(state, id, CardType::Creature) {
                engine::minimum_blockers_required(state, id) as u8
            } else {
                0
            },
            landwalk_mask: object.v4.landwalk_mask,
        },
    }
}

/// Combat is retained verbatim from the turn's declare-attackers/-blockers
/// steps until the next `Step::BeginCombat` (`CombatState` doc comment,
/// `engine.rs`), so this residue is still being reported well after the
/// combat phase ends -- including after a participant has left every
/// zone `register_objects` (`flat_policy_v2.rs`) can register an object
/// from. `object_is_live_in_zone_index` only asks whether the id still
/// resolves to *some* zone slot, not whether that zone is one the registry
/// can ever contain, so a stale reference into an unregistered zone reached
/// the V3 encoder as `InvalidReference`. `combat_participant_visible_v2` is
/// the exact registry-membership check (including a revealed opponent-hand
/// incarnation); reuse it here so combat residue drops a participant the
/// instant it becomes unresolvable, the same way an already-filtered
/// dead/replaced id is dropped below.
fn combat_public_v2(state: &GameState, acting_player: PlayerId) -> Result<CombatStatePublicV2> {
    let live_attackers = state
        .engine
        .combat
        .attackers
        .iter()
        .copied()
        .filter_map(
            |id| match combat_participant_visible_v2(state, id, acting_player) {
                Ok(true) => Some(Ok(id)),
                Ok(false) => None,
                Err(err) => Some(Err(err)),
            },
        )
        .collect::<Result<Vec<_>>>()?;
    Ok(CombatStatePublicV2 {
        attackers_declared: state.engine.combat.attackers_declared,
        blockers_declared: state.engine.combat.blockers_declared,
        ordered_attackers: live_attackers
            .iter()
            .map(|&id| card_ref(state, id))
            .collect::<Result<Vec<_>>>()?,
        attacker_to_ordered_blockers: state
            .engine
            .combat
            .blocked_by
            .iter()
            .filter(|(attacker, _)| live_attackers.contains(attacker))
            .map(|(attacker, blockers)| {
                Ok((
                    card_ref(state, *attacker)?,
                    blockers
                        .iter()
                        .copied()
                        .filter_map(|id| {
                            match combat_participant_visible_v2(state, id, acting_player) {
                                Ok(true) => Some(card_ref(state, id)),
                                Ok(false) => None,
                                Err(err) => Some(Err(err)),
                            }
                        })
                        .collect::<Result<Vec<_>>>()?,
                ))
            })
            .collect::<Result<Vec<_>>>()?,
    })
}

fn object_relations_public_v4(
    state: &GameState,
    acting_player: PlayerId,
) -> Result<Vec<ObjectRelationPublicV4>> {
    validate_linked_exile_records_public_v4(state)?;
    state.validate_attachment_relations().map_err(|object| {
        RlContractError(format!(
            "invalid attachment relation at object {}",
            object.0
        ))
    })?;
    let mut out = Vec::new();
    for (id, object) in state.objects.iter() {
        let Some(source) = visible_card_ref(state, id, acting_player)? else {
            continue;
        };
        if let Some(face) = object
            .v4
            .face_down_v1
            .filter(|face| face.hidden_by.is_some())
        {
            let contract = face.hidden_by_source.ok_or_else(|| {
                RlContractError("hideaway relation lost its historical source".into())
            })?;
            let link = face.hidden_by.expect("filtered linked hideaway");
            let cage = state.objects.try_get(link.object).ok_or_else(|| {
                RlContractError("hideaway relation lost its source object".into())
            })?;
            if face.disguised
                || object.zone != Zone::Exile
                || contract.source != link.object
                || contract.zone_change_count != link.zone_change_count
                || contract.zone != Zone::Battlefield
                || cage.owner != contract.owner
                || cage.card_def != contract.card_def
                || cage.zone_change_count < contract.zone_change_count
                || !matches!(
                    crate::card_def::CARD_DEFS[contract.card_def as usize].name,
                    "Collector's Cage" | "Shelldock Isle"
                )
            {
                return Err(RlContractError(
                    "hideaway relation changed its source incarnation".into(),
                ));
            }
            let exiled_by = if cage.zone_change_count == contract.zone_change_count {
                visible_card_ref(state, link.object, acting_player)?
                    .ok_or_else(|| RlContractError("live hideaway source is hidden".into()))?
            } else {
                CardStableRefV1 {
                    arena_id: contract.source.0,
                    card_db_id: contract.card_def,
                    owner: contract.owner.into(),
                    controller: contract.controller.into(),
                    zone: contract.zone,
                    zone_change_count: contract.zone_change_count,
                }
            };
            out.push(ObjectRelationPublicV4::ExiledBy {
                object: source.clone(),
                exiled_by,
            });
        }
        if let Some(link) = object.v4.attached_to {
            let target = state.objects.try_get(link.object).ok_or_else(|| {
                RlContractError("attached_to relation points at a missing object".to_string())
            })?;
            if target.zone_change_count != link.zone_change_count {
                return Err(RlContractError(
                    "attached_to relation points at a stale object incarnation".to_string(),
                ));
            }
            if let Some(attached_to) = visible_card_ref(state, link.object, acting_player)? {
                out.push(ObjectRelationPublicV4::AttachedTo {
                    object: source.clone(),
                    attached_to,
                });
            }
        }
        if let Some(link) = object.v4.exiled_by {
            let target = state.objects.try_get(link.object).ok_or_else(|| {
                RlContractError("exiled_by relation points at a missing object".to_string())
            })?;
            let exiled_by = if target.zone_change_count == link.zone_change_count {
                visible_card_ref(state, link.object, acting_player)?
            } else {
                let matches = state
                    .engine
                    .linked_exile_records
                    .iter()
                    .filter(|record| {
                        record.exiled == id
                            && record.exiled_zone_change_count == object.zone_change_count
                            && record.source.source == link.object
                            && record.source.zone_change_count == link.zone_change_count
                    })
                    .collect::<Vec<_>>();
                let [record] = matches.as_slice() else {
                    return Err(RlContractError(
                        "exiled_by relation points at an unauthenticated historical incarnation"
                            .to_string(),
                    ));
                };
                Some(CardStableRefV1 {
                    arena_id: record.source.source.0,
                    card_db_id: record.source.card_def,
                    owner: record.source.owner.into(),
                    controller: record.source.controller.into(),
                    zone: record.source.zone,
                    zone_change_count: record.source.zone_change_count,
                })
            };
            if let Some(exiled_by) = exiled_by {
                out.push(ObjectRelationPublicV4::ExiledBy {
                    object: source,
                    exiled_by,
                });
            }
        }
    }
    for record in &state.engine.linked_exile_records {
        let exiled = state.objects.get(record.exiled);
        if exiled.zone_change_count != record.exiled_zone_change_count
            || out.iter().any(|relation| {
                matches!(
                    relation,
                    ObjectRelationPublicV4::ExiledBy { object, exiled_by }
                        if object.arena_id == record.exiled.0
                            && object.zone_change_count == record.exiled_zone_change_count
                            && exiled_by.arena_id == record.source.source.0
                            && exiled_by.zone_change_count == record.source.zone_change_count
                )
            })
        {
            continue;
        }
        let Some(object) = visible_card_ref(state, record.exiled, acting_player)? else {
            continue;
        };
        out.push(ObjectRelationPublicV4::ExiledBy {
            object,
            exiled_by: CardStableRefV1 {
                arena_id: record.source.source.0,
                card_db_id: record.source.card_def,
                owner: record.source.owner.into(),
                controller: record.source.controller.into(),
                zone: record.source.zone,
                zone_change_count: record.source.zone_change_count,
            },
        });
    }
    Ok(out)
}

fn validate_linked_exile_records_public_v4(state: &GameState) -> Result<()> {
    for (index, record) in state.engine.linked_exile_records.iter().enumerate() {
        let definition = crate::card_def::CARD_DEFS
            .get(record.source.card_def as usize)
            .ok_or_else(|| RlContractError("linked-exile source definition is missing".into()))?;
        let until_leaves =
            crate::effect::battlefield_exile_until_source_leaves(record.source.card_def);
        let hand_exile = crate::effect::linked_hand_exile_kind(record.source.card_def).is_some();
        if record.source.zone != Zone::Battlefield
            || (record.source.attached_to.is_some()
                && !definition
                    .subtypes
                    .contains(&crate::card_def::Subtype::Aura))
            || !(until_leaves
                || hand_exile
                || matches!(
                    definition.name,
                    "Journey to Nowhere" | "Lagrella, the Magpie"
                ))
            || state.engine.linked_exile_records[..index]
                .iter()
                .any(|other| {
                    let allows_duplicate_source = until_leaves
                        || matches!(
                            definition.name,
                            "Journey to Nowhere" | "Mesmeric Fiend" | "Lagrella, the Magpie"
                        )
                        || (cfg!(feature = "eternal-fixtures")
                            && definition.name == "Tidehollow Sculler");
                    (other.exiled == record.exiled
                        && other.exiled_zone_change_count == record.exiled_zone_change_count)
                        || (other.source == record.source && !allows_duplicate_source)
                })
        {
            return Err(RlContractError(
                "linked-exile record has an invalid or duplicate source contract".to_string(),
            ));
        }
        let source = state.objects.try_get(record.source.source).ok_or_else(|| {
            RlContractError("linked-exile record source object is missing".to_string())
        })?;
        let exiled = state.objects.try_get(record.exiled).ok_or_else(|| {
            RlContractError("linked-exile record exiled object is missing".to_string())
        })?;
        let source_matches = match definition.name {
            "Mesmeric Fiend" | "Journey to Nowhere" => {
                crate::engine::source_card_def_matches(state, record.source, source.card_def)
            }
            "Tidehollow Sculler" if cfg!(feature = "eternal-fixtures") => {
                crate::engine::source_card_def_matches(state, record.source, source.card_def)
            }
            // Becoming a copy is not a zone change (707.4, 400.7): the same
            // battlefield incarnation keeps its linked exile while a copy
            // effect it recorded (Saheeli's -2 on Portable Hole) changes its
            // definition.
            _ => {
                source.card_def == record.source.card_def
                    || (source.zone == Zone::Battlefield
                        && source.zone_change_count == record.source.zone_change_count
                        && crate::engine::source_card_def_matches(
                            state,
                            record.source,
                            source.card_def,
                        ))
            }
        };
        if !source_matches
            || source.owner != record.source.owner
            || source.zone_change_count < record.source.zone_change_count
            || !crate::linked_exile_v4::target_matches(state, record, exiled)
        {
            return Err(RlContractError(
                "linked-exile record no longer matches its physical objects".to_string(),
            ));
        }
        if exiled.zone_change_count == record.exiled_zone_change_count {
            let exile_memberships = state
                .exile
                .iter()
                .filter(|&&candidate| candidate == record.exiled)
                .count();
            if exiled.zone != Zone::Exile || exile_memberships != 1 {
                return Err(RlContractError(
                    "linked-exile exact card incarnation is not uniquely in exile".to_string(),
                ));
            }
        }
        if source.zone_change_count == record.source.zone_change_count
            && exiled.zone_change_count == record.exiled_zone_change_count
            && (source.zone != Zone::Battlefield
                || exiled.v4.exiled_by
                    != Some(crate::state::ObjectLinkV4 {
                        object: record.source.source,
                        zone_change_count: record.source.zone_change_count,
                    }))
        {
            return Err(RlContractError(
                "live linked-exile source lost its public object relation".to_string(),
            ));
        }
    }
    Ok(())
}

fn continuous_effects_common_v2(
    state: &GameState,
    acting_player: PlayerId,
    accept_cant_block: (bool, bool),
    accept_temporary_control: bool,
    accept_crystal: bool,
) -> Result<Vec<ContinuousEffectPublicV2>> {
    let (accept_cant_block, accept_gourmand) = accept_cant_block;
    crate::eternal_cards_v1::owned_draws_v1::portent::refuse_legacy(state)
        .map_err(RlContractError)?;
    crate::eternal_cards_v1::owned_draws_v1::standstill::refuse_legacy(state)
        .map_err(RlContractError)?;
    crate::eternal_cards_v1::owned_draws_v1::bonder::refuse_legacy(state)
        .map_err(RlContractError)?;
    crate::eternal_cards_v1::owned_draws_v1::knowledge::refuse_legacy(state)
        .map_err(RlContractError)?;
    crate::eternal_cards_v1::owned_draws_v1::denial::refuse_legacy(state)
        .map_err(RlContractError)?;
    if !accept_crystal && crate::effect::crystal_prevention_v1::requires_successor(state) {
        return Err(RlContractError(
            "player hexproof and controlled-creature noncombat prevention require a public successor".into(),
        ));
    }
    if accept_temporary_control {
        crate::effect::temporary_control_v1::authority::validate(state).map_err(RlContractError)?;
    } else {
        crate::effect::temporary_control_v1::refuse_legacy_observation(state)
            .map_err(RlContractError)?;
    }
    state.validate_attachment_relations().map_err(|object| {
        RlContractError(format!(
            "invalid attachment relation at object {}",
            object.0
        ))
    })?;
    let mut out = Vec::new();
    // Hosts, and each host's equipment, in public battlefield order (seat 0,
    // then seat 1, each in entry order), never arena order: the effect list
    // is model input in list order, and arena ids are not a function of the
    // observer's information (the W1 information-set import renumbers them,
    // so arena order made the imported and native observations of one state
    // differ). `attachments` is itself kept in arena order.
    let battlefield: Vec<ObjectId> = state.players[0]
        .battlefield
        .iter()
        .chain(state.players[1].battlefield.iter())
        .copied()
        .collect();
    let position = |id: ObjectId| {
        battlefield
            .iter()
            .position(|x| *x == id)
            .unwrap_or(usize::MAX)
    };
    for &host_id in &battlefield {
        if state.objects.get(host_id).zone != Zone::Battlefield {
            continue;
        }
        let mut equipped: Vec<_> = engine::attached_equipment_profiles(state, host_id).collect();
        equipped.sort_by_key(|(equipment_id, _)| position(*equipment_id));
        for (equipment_id, equipment) in equipped {
            let equipment_object = state.objects.get(equipment_id);
            let controller_turn = state.active_player == equipment_object.controller;
            let keywords = if controller_turn {
                equipment.controller_turn_keywords
            } else {
                equipment.other_turn_keywords
            };
            let (power_delta, toughness_delta) = equipment.pt_deltas(controller_turn);
            let mut layers = engine::Layers::POWER_TOUGHNESS.0;
            if equipment.add_subtype.is_some() {
                layers |= engine::Layers::TYPE_CHANGING.0;
            }
            if keywords != Keywords::NONE {
                layers |= engine::Layers::ABILITY_ADDING.0;
            }
            out.push(ContinuousEffectPublicV2 {
                source: Some(card_ref(state, equipment_id)?),
                controller: Some(equipment_object.controller.into()),
                affected_objects: vec![card_ref(state, host_id)?],
                affected_players: Vec::new(),
                global: false,
                layers,
                timestamp: (u64::from(equipment_id.0) << 32)
                    | u64::from(equipment_object.zone_change_count),
                duration: EffectDurationV2::WhileAttached,
                power_delta: i32::from(power_delta),
                toughness_delta: i32::from(toughness_delta),
                grants_haste: keywords.has(Keywords::HASTE),
                set_power: None,
                set_toughness: None,
                add_color_mask: 0,
                remove_color_mask: 0,
                add_subtype_ids: equipment
                    .add_subtype
                    .map(|subtype| vec![subtype.stable_id()])
                    .unwrap_or_default(),
                remove_subtype_ids: Vec::new(),
                add_keyword_mask: keywords.0,
                remove_keyword_mask: 0,
                ward_generic_delta: 0,
                minimum_blockers: None,
                add_landwalk_mask: 0,
                remove_landwalk_mask: 0,
                prevent_damage_from_color_mask: 0,
                damage_cannot_be_prevented: false,
            });
        }
    }
    for effect in &state.engine.until_end_of_turn {
        match effect {
            UntilEndOfTurnEffect::ResolvedObjectControlEffect { .. }
                if accept_temporary_control => {}
            UntilEndOfTurnEffect::ResolvedObjectControlEffect { .. } => {
                return Err(RlContractError(
                    "temporary creature control requires an explicit observation successor".into(),
                ));
            }
            UntilEndOfTurnEffect::SyntheticMarker(_) => {}
            UntilEndOfTurnEffect::ResolvedSetEffect {
                object_ids,
                layer,
                timestamp,
                duration,
                power,
                toughness,
                grant_haste,
            } => {
                let duration = match duration {
                    engine::EffectDuration::EndOfTurn => EffectDurationV2::EndOfTurn,
                };
                let affected_objects = visible_card_refs(state, object_ids, acting_player)?;
                if affected_objects.is_empty() {
                    continue;
                }
                out.push(ContinuousEffectPublicV2 {
                    source: None,
                    controller: None,
                    affected_objects,
                    affected_players: Vec::new(),
                    global: false,
                    layers: layer.0,
                    timestamp: *timestamp,
                    duration,
                    power_delta: *power,
                    toughness_delta: *toughness,
                    grants_haste: *grant_haste,
                    set_power: None,
                    set_toughness: None,
                    add_color_mask: 0,
                    remove_color_mask: 0,
                    add_subtype_ids: Vec::new(),
                    remove_subtype_ids: Vec::new(),
                    add_keyword_mask: if *grant_haste { Keywords::HASTE.0 } else { 0 },
                    remove_keyword_mask: 0,
                    ward_generic_delta: 0,
                    minimum_blockers: None,
                    add_landwalk_mask: 0,
                    remove_landwalk_mask: 0,
                    prevent_damage_from_color_mask: 0,
                    damage_cannot_be_prevented: false,
                });
            }
            UntilEndOfTurnEffect::ResolvedObjectEffect {
                object_id,
                object_zone_change_count,
                layer,
                timestamp,
                duration,
                power,
                toughness,
                grant_haste,
            } => {
                let Some(object) = state.objects.try_get(*object_id) else {
                    continue;
                };
                if object.zone != Zone::Battlefield
                    || object.zone_change_count != *object_zone_change_count
                {
                    continue;
                }
                let duration = match duration {
                    engine::EffectDuration::EndOfTurn => EffectDurationV2::EndOfTurn,
                };
                let affected_objects = visible_card_refs(state, &[*object_id], acting_player)?;
                if affected_objects.is_empty() {
                    continue;
                }
                out.push(ContinuousEffectPublicV2 {
                    source: None,
                    controller: None,
                    affected_objects,
                    affected_players: Vec::new(),
                    global: false,
                    layers: layer.0,
                    timestamp: *timestamp,
                    duration,
                    power_delta: *power,
                    toughness_delta: *toughness,
                    grants_haste: *grant_haste,
                    set_power: None,
                    set_toughness: None,
                    add_color_mask: 0,
                    remove_color_mask: 0,
                    add_subtype_ids: Vec::new(),
                    remove_subtype_ids: Vec::new(),
                    add_keyword_mask: if *grant_haste { Keywords::HASTE.0 } else { 0 },
                    remove_keyword_mask: 0,
                    ward_generic_delta: 0,
                    minimum_blockers: None,
                    add_landwalk_mask: 0,
                    remove_landwalk_mask: 0,
                    prevent_damage_from_color_mask: 0,
                    damage_cannot_be_prevented: false,
                });
            }
            UntilEndOfTurnEffect::ResolvedObjectKeywordEffect {
                object_id,
                object_zone_change_count,
                layer,
                timestamp,
                duration,
                keywords,
            } => {
                let Some(object) = state.objects.try_get(*object_id) else {
                    continue;
                };
                if object.zone != Zone::Battlefield
                    || object.zone_change_count != *object_zone_change_count
                {
                    continue;
                }
                let duration = match duration {
                    engine::EffectDuration::EndOfTurn => EffectDurationV2::EndOfTurn,
                };
                let affected_objects = visible_card_refs(state, &[*object_id], acting_player)?;
                if affected_objects.is_empty() {
                    continue;
                }
                out.push(ContinuousEffectPublicV2 {
                    source: None,
                    controller: None,
                    affected_objects,
                    affected_players: Vec::new(),
                    global: false,
                    layers: layer.0,
                    timestamp: *timestamp,
                    duration,
                    power_delta: 0,
                    toughness_delta: 0,
                    grants_haste: keywords.has(Keywords::HASTE),
                    set_power: None,
                    set_toughness: None,
                    add_color_mask: 0,
                    remove_color_mask: 0,
                    add_subtype_ids: Vec::new(),
                    remove_subtype_ids: Vec::new(),
                    add_keyword_mask: keywords.0,
                    remove_keyword_mask: 0,
                    ward_generic_delta: 0,
                    minimum_blockers: None,
                    add_landwalk_mask: if keywords.has(Keywords::ISLANDWALK) {
                        crate::card_def::mana_color_mask(crate::mana::ManaColor::U)
                    } else {
                        0
                    },
                    remove_landwalk_mask: 0,
                    prevent_damage_from_color_mask: 0,
                    damage_cannot_be_prevented: false,
                });
            }
            UntilEndOfTurnEffect::ResolvedObjectCantBlock { .. } => {
                if accept_cant_block {
                    continue;
                }
                return Err(RlContractError(
                    "temporary cant-block restriction requires a public successor".into(),
                ));
            }
            UntilEndOfTurnEffect::ResolvedObjectCantBeBlockedV1 { .. } => {
                if accept_gourmand {
                    continue;
                }
                return Err(RlContractError(
                    "temporary cant-block restriction requires a public successor".into(),
                ));
            }
            UntilEndOfTurnEffect::DamageCannotBePrevented {
                timestamp,
                duration,
            } => {
                let duration = match duration {
                    engine::EffectDuration::EndOfTurn => EffectDurationV2::EndOfTurn,
                };
                out.push(ContinuousEffectPublicV2 {
                    source: None,
                    controller: None,
                    affected_objects: Vec::new(),
                    affected_players: Vec::new(),
                    global: true,
                    layers: 0,
                    timestamp: *timestamp,
                    duration,
                    power_delta: 0,
                    toughness_delta: 0,
                    grants_haste: false,
                    set_power: None,
                    set_toughness: None,
                    add_color_mask: 0,
                    remove_color_mask: 0,
                    add_subtype_ids: Vec::new(),
                    remove_subtype_ids: Vec::new(),
                    add_keyword_mask: 0,
                    remove_keyword_mask: 0,
                    ward_generic_delta: 0,
                    minimum_blockers: None,
                    add_landwalk_mask: 0,
                    remove_landwalk_mask: 0,
                    prevent_damage_from_color_mask: 0,
                    damage_cannot_be_prevented: true,
                });
            }
        }
    }
    // Keyword grants lasting until their holder's next turn (Undercity's
    // Throne of the Dead Three: "It gains hexproof until your next turn").
    // They change the affected object's projected keywords, so an observer
    // must be able to see which effect grants them and for how long.
    for effect in &state.engine.until_next_turn_keywords {
        let Some(object) = state.objects.try_get(effect.object_id) else {
            continue;
        };
        if object.zone != Zone::Battlefield
            || object.zone_change_count != effect.object_zone_change_count
        {
            continue;
        }
        let affected_objects = visible_card_refs(state, &[effect.object_id], acting_player)?;
        if affected_objects.is_empty() {
            continue;
        }
        out.push(ContinuousEffectPublicV2 {
            source: None,
            controller: Some(effect.holder.into()),
            affected_objects,
            affected_players: Vec::new(),
            global: false,
            layers: engine::Layers::ABILITY_ADDING.0,
            // The stored grant has no engine timestamp; like an attached
            // equipment profile, key it by the exact affected incarnation.
            timestamp: (u64::from(effect.object_id.0) << 32)
                | u64::from(effect.object_zone_change_count),
            duration: EffectDurationV2::UntilControllersNextTurn,
            power_delta: 0,
            toughness_delta: 0,
            grants_haste: effect.keywords.has(Keywords::HASTE),
            set_power: None,
            set_toughness: None,
            add_color_mask: 0,
            remove_color_mask: 0,
            add_subtype_ids: Vec::new(),
            remove_subtype_ids: Vec::new(),
            add_keyword_mask: effect.keywords.0,
            remove_keyword_mask: 0,
            ward_generic_delta: 0,
            minimum_blockers: None,
            add_landwalk_mask: 0,
            remove_landwalk_mask: 0,
            prevent_damage_from_color_mask: 0,
            damage_cannot_be_prevented: false,
        });
    }
    // Strands prevention lives in active_replacements, not until_end_of_turn.
    // Its chosen colors are public and affect every matching damage source.
    // Aggregate equal-duration shields: duplicate installations have no extra
    // effect, and neither source allocation nor replacement IDs belong in the
    // actor's observation. In particular the originating card can have moved
    // to a hidden zone without making its already-resolved effect secret.
    let prevention_mask = state
        .engine
        .active_replacements
        .iter()
        .fold(0, |mask, replacement| match replacement.kind {
            crate::event::ReplacementEffectKind::PreventDamageFromColorUntilEndOfTurn {
                color,
                turn,
                active_player,
            } if turn == state.turn_key_v1() && active_player == state.active_player => {
                mask | crate::card_def::mana_color_mask(color)
            }
            _ => mask,
        });
    if prevention_mask != 0 {
        out.push(ContinuousEffectPublicV2 {
            source: None,
            controller: None,
            affected_objects: Vec::new(),
            affected_players: Vec::new(),
            global: true,
            layers: 0,
            timestamp: 0,
            duration: EffectDurationV2::EndOfTurn,
            power_delta: 0,
            toughness_delta: 0,
            grants_haste: false,
            set_power: None,
            set_toughness: None,
            add_color_mask: 0,
            remove_color_mask: 0,
            add_subtype_ids: Vec::new(),
            remove_subtype_ids: Vec::new(),
            add_keyword_mask: 0,
            remove_keyword_mask: 0,
            ward_generic_delta: 0,
            minimum_blockers: None,
            add_landwalk_mask: 0,
            remove_landwalk_mask: 0,
            prevent_damage_from_color_mask: prevention_mask,
            damage_cannot_be_prevented: false,
        });
    }
    Ok(out)
}

fn exile_play_permissions_public_v2(
    state: &GameState,
    acting_player: PlayerId,
) -> Result<Vec<ExilePlayPermissionPublicV2>> {
    let mut out = Vec::new();
    for perm in &state.engine.exile_play_permissions {
        // Validate this grant's incarnation. Looking up any active grant for
        // the same holder/object can incorrectly revive an older grant when
        // the card leaves exile and later returns with a fresh permission.
        let obj = state.objects.get(perm.object);
        if perm.zone_change_generation != obj.zone_change_count {
            continue;
        }
        // Concealed face-down exiled cards (Headliner Scarlett, Gandalf's
        // Flameshape) grant "play" for both lands and spells. Never leak
        // whether a concealed card is a land or nonland to a non-looker.
        let hidden_from_observer = obj
            .v4
            .face_down_v1
            .is_some_and(|face| face.lookers & (1u8 << acting_player.index()) == 0);
        out.push(ExilePlayPermissionPublicV2 {
            without_mana_cost: perm.without_mana_cost,
            object: card_ref(state, perm.object)?,
            holder: perm.holder.into(),
            play_or_cast: if hidden_from_observer {
                PlayOrCastV2::Play
            } else {
                match perm.play_or_cast {
                    PlayOrCast::Play => PlayOrCastV2::Play,
                    PlayOrCast::Cast => PlayOrCastV2::Cast,
                }
            },
            zone_change_generation: perm.zone_change_generation,
            expiry: match perm.expiry {
                PlayPermissionExpiry::EndOfTurn => PlayPermissionExpiryV2::EndOfTurn,
                PlayPermissionExpiry::UntilHoldersNextEndStep => {
                    PlayPermissionExpiryV2::UntilHoldersNextEndStep
                }
                PlayPermissionExpiry::UntilHoldersNextTurn {
                    holder_turn_started,
                } => PlayPermissionExpiryV2::UntilHoldersNextTurn {
                    holder_turn_started,
                },
                // The frozen V2 projection has no unbounded expiry. Warp's
                // later-turn permission and Flameshape's unbounded permission
                // are projected as a not-yet-started multi-turn permission,
                // their nearest public meaning.
                PlayPermissionExpiry::LaterTurn { .. } | PlayPermissionExpiry::AsLongAsExiled => {
                    PlayPermissionExpiryV2::UntilHoldersNextTurn {
                        holder_turn_started: false,
                    }
                }
            },
        });
    }
    Ok(out)
}

fn engine_context_v2(
    state: &GameState,
    acting_player: PlayerId,
    capabilities: (bool, bool, bool),
) -> Result<EngineContextV2> {
    engine_context_v2_akroma_inner(
        state,
        acting_player,
        capabilities,
        (false, false, false, false),
    )
}
fn engine_context_v2_akroma_inner(
    state: &GameState,
    acting_player: PlayerId,
    capabilities: (bool, bool, bool),
    accepted_sources: HistoricalSourcesV47,
) -> Result<EngineContextV2> {
    engine_context_v2_conqueror_inner_v49(
        state,
        acting_player,
        capabilities,
        accepted_sources,
        false,
    )
}

fn engine_context_v2_conqueror_inner_v49(
    state: &GameState,
    acting_player: PlayerId,
    capabilities: (bool, bool, bool),
    accepted_sources: HistoricalSourcesV47,
    accept_conqueror: bool,
) -> Result<EngineContextV2> {
    engine_context_v2_conqueror_inner_v49_fake_v50(
        state,
        acting_player,
        capabilities,
        accepted_sources,
        accept_conqueror,
        false,
        None,
        None,
        LimitedAppendixV1::Legacy,
    )
}

#[allow(clippy::too_many_arguments)]
fn engine_context_v2_conqueror_inner_v49_fake_v50(
    state: &GameState,
    acting_player: PlayerId,
    capabilities: (bool, bool, bool),
    accepted_sources: HistoricalSourcesV47,
    accept_conqueror: bool,
    accept_fake: bool,
    prepared_scope: Option<CommonProjectionScopeV42>,
    conqueror_proof: Option<&crate::conqueror_public_v49::ValidatedStateV49<'_>>,
    appendix: LimitedAppendixV1,
) -> Result<EngineContextV2> {
    if let Some(proof) = conqueror_proof {
        proof.require_state(state)?;
    }

    if accept_fake {
        crate::fake_your_own_death_v50::public_v50::capture(state)?;
    } else {
        crate::fake_your_own_death_v50::public_v50::require_legacy_visible(
            state,
            Some(acting_player),
        )?;
    }
    let (accept_akroma, accept_faebloom, accept_hunter, accept_panda) = accepted_sources;
    let (accept_banishing, accept_inspiration, accept_fishing) = capabilities;
    let planeswalkers = if state.planeswalkers_v1.is_some() {
        state
            .objects
            .iter()
            .filter_map(|(id, _)| {
                crate::planeswalker_v1::loyalty(state, id).map(|loyalty| {
                    card_ref(state, id)
                        .map(|permanent| PlaneswalkerSemanticV1 { permanent, loyalty })
                })
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    let combat_damage_prevention = state
        .engine
        .active_replacements
        .iter()
        .filter_map(|replacement| {
            let crate::event::ReplacementEffectKind::PreventCombatDamageToObjectUntilEndOfTurn {
                object,
                turn,
                active_player,
            } = replacement.kind
            else {
                return None;
            };
            let live = state.objects.try_get(object.object)?;
            (live.zone == Zone::Battlefield
                && live.zone_change_count == object.zone_change_count
                && turn == state.turn_key_v1()
                && active_player == state.active_player)
                .then(|| {
                    card_ref(state, object.object).map(|permanent| CombatPreventionSemanticV1 {
                        permanent,
                        turn,
                        active_player: active_player.into(),
                    })
                })
        })
        .collect::<Result<Vec<_>>>()?;
    let show_and_tell_hand = show_and_tell_hand_projection(state)?;
    let pending_effect = state
        .engine
        .pending_effect
        .as_ref()
        .or(show_and_tell_hand.as_ref());
    // The decision to create a copy is a binary effect option on the still
    // resolving parent. Reuse that shape in the frozen observation schema.
    let (paid_copy, other_copy) =
        state
            .engine
            .pending_spell_copy
            .as_ref()
            .map_or((None, None), |pending| {
                if pending.stage == engine::SpellCopyStage::Copy {
                    (Some(pending), None)
                } else {
                    (None, Some(pending))
                }
            });
    let current_stage = if state.engine.halted.is_some() {
        EngineDecisionStageV2::Halted
    } else if state.pending_legend_rule_v1.is_some() {
        // This checkpoint holds trigger placement until all SBAs finish.
        // Its public legend context supplies the exact choice and prefix.
        EngineDecisionStageV2::PendingTriggers
    } else if state.engine.pending_cast.is_some() {
        EngineDecisionStageV2::PendingCast
    } else if state.engine.pending_activation.is_some() {
        EngineDecisionStageV2::PendingActivation
    } else if state.engine.pending_discard.is_some() {
        EngineDecisionStageV2::PendingDiscard
    } else if state.engine.pending_optional_cost.is_some() {
        EngineDecisionStageV2::PendingOptionalCost
    } else if state.engine.pending_optional_cost_sacrifice.is_some() {
        EngineDecisionStageV2::PendingOptionalCostSacrifice
    } else if other_copy.is_some() {
        EngineDecisionStageV2::PendingSpellCopy
    } else if paid_copy.is_some()
        || pending_effect.is_some()
        || state.engine.pending_land_play.is_some()
    {
        EngineDecisionStageV2::PendingEffect
    } else if !state.engine.pending_triggers.is_empty() {
        EngineDecisionStageV2::PendingTriggers
    } else {
        EngineDecisionStageV2::Priority
    };

    let mana_activity_since_priority_boundary =
        state.engine.mana_ability_activations != state.engine.mana_ability_count_at_round_open;

    Ok(EngineContextV2 {
        trigger_uses: if appendix == LimitedAppendixV1::FullPool {
            crate::limited_full_pool_consumer_v1::trigger_programs::project_live_uses(state)
                .map_err(RlContractError)?
        } else {
            state
                .trigger_uses_v1
                .as_ref()
                .map(|uses| {
                    uses.iter()
                        .map(|entry| {
                            card_ref(state, entry.source.object).map(|source| {
                                TriggerUseSemanticV1 {
                                    source,
                                    ability_index: entry.ability_index,
                                    turn: entry.turn,
                                    active_player: entry.active_player.into(),
                                    uses: entry.uses,
                                }
                            })
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .transpose()?
        },
        wide_marked_damage: {
            let damage = state
                .objects
                .iter()
                .filter(|(_, object)| {
                    object.zone == Zone::Battlefield && u16::try_from(object.damage).is_err()
                })
                .map(|(id, object)| {
                    card_ref(state, id).map(|permanent| WideMarkedDamageSemanticV1 {
                        permanent,
                        damage: object.damage,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            (!damage.is_empty()).then_some(damage)
        },
        wide_plus_one_counters: {
            let counters = state
                .objects
                .iter()
                .filter(|(_, object)| {
                    object.zone == Zone::Battlefield
                        && i16::try_from(object.counters.plus1_plus1).is_err()
                })
                .map(|(id, object)| {
                    card_ref(state, id).map(|permanent| WidePlusOneCountersSemanticV1 {
                        permanent,
                        count: object.counters.plus1_plus1,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            (!counters.is_empty()).then_some(counters)
        },
        planeswalkers: (!planeswalkers.is_empty()).then_some(planeswalkers),
        combat_damage_prevention: (!combat_damage_prevention.is_empty())
            .then_some(combat_damage_prevention),
        priority_passes: state.engine.priority_passes,
        stack_nonempty: !state.stack.is_empty(),
        stack_activity_since_priority_boundary: state.stack.len()
            != state.engine.stack_len_at_round_open,
        mana_activity_since_priority_boundary,
        last_mana_ability_activator_since_priority_boundary:
            if mana_activity_since_priority_boundary {
                state.engine.last_mana_ability_activator.map(Into::into)
            } else {
                None
            },
        current_stage,
        pending_legend_rule: state
            .pending_legend_rule_v1
            .as_ref()
            .map(|pending| {
                pending
                    .public_groups()
                    .map(|(controller, candidates, kept)| {
                        Ok(LegendGroupSemanticV1 {
                            controller: controller.into(),
                            candidates: candidates
                                .into_iter()
                                .map(|id| card_ref(state, id))
                                .collect::<Result<Vec<_>>>()?,
                            kept: kept.map(|id| card_ref(state, id)).transpose()?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?,
        pending_cast: state
            .engine
            .pending_cast
            .as_ref()
            .map(|p| pending_cast_semantic_v2(state, acting_player, p))
            .transpose()?,
        pending_activation: state
            .engine
            .pending_activation
            .as_ref()
            .map(|p| {
                if accept_banishing {
                    if let Some(owner) = state.engine.linked_aura_operation_v1.pending.as_ref() {
                        crate::linked_aura_operation_v1::validate(state)
                            .map_err(RlContractError)?;
                        if owner.original.engine.pending_activation.as_ref() != Some(p) {
                            return Err(RlContractError(
                                "linked Aura changed original activation announcement".into(),
                            ));
                        }
                        // This is the genuine pre-operation announcement,
                        // not a manufactured live source after sacrifice.
                        return pending_activation_semantic_v2(&owner.original, acting_player, p);
                    }
                }
                pending_activation_semantic_v2(state, acting_player, p)
            })
            .transpose()?,
        pending_discard: state
            .engine
            .pending_discard
            .as_ref()
            .map(|p| {
                if matches!(
                    prepared_scope,
                    Some(
                        CommonProjectionScopeV42::EndTurnV68
                            | CommonProjectionScopeV42::GenesisWaveV69
                            | CommonProjectionScopeV42::VivienV70
                            | CommonProjectionScopeV42::MuldrothaV71
                            | CommonProjectionScopeV42::TinybonesV72
                            | CommonProjectionScopeV42::LilianaV73
                            | CommonProjectionScopeV42::ChandraV74
                            | CommonProjectionScopeV42::KaitoV75
                    )
                ) {
                    pending_discard_semantic_end_turn_v68(state, acting_player, p)
                } else {
                    pending_discard_semantic_v2(state, acting_player, p)
                }
            })
            .transpose()?,
        pending_optional_cost: state
            .engine
            .pending_optional_cost
            .as_ref()
            .map(|p| pending_optional_cost_semantic_v2(state, acting_player, p))
            .transpose()?,
        pending_optional_cost_sacrifice: state
            .engine
            .pending_optional_cost_sacrifice
            .as_ref()
            .map(|p| pending_optional_cost_sacrifice_semantic_v2(state, acting_player, p))
            .transpose()?,
        pending_spell_copy: other_copy
            .map(|p| pending_spell_copy_semantic_v2(state, acting_player, p))
            .transpose()?,
        pending_effect: if let Some(pending) = paid_copy {
            let parent =
                engine::validate_pending_spell_copy(state, pending).map_err(RlContractError)?;
            Some(PendingEffectSemanticV4 {
                source: Some(card_ref(state, parent.source)?),
                controller: parent.controller.into(),
                choice: Some(PendingEffectChoiceSemanticV4::Options {
                    player: pending.player.into(),
                    structural_path: engine::SPELL_COPY_CHOICE_PATH.to_vec(),
                    option_count: 2,
                    creature_options: None,
                }),
            })
        } else if let Some(pending) = pending_effect {
            Some(if accept_akroma {
                pending_effect_semantic_v4_akroma_inner_fake_v50(
                    state,
                    acting_player,
                    pending,
                    (accept_inspiration, accept_fishing),
                    (true, accept_hunter, accept_panda),
                    accept_fake,
                    prepared_scope,
                    conqueror_proof,
                    appendix,
                )?
            } else {
                pending_effect_semantic_v4(
                    state,
                    acting_player,
                    pending,
                    (accept_inspiration, accept_fishing),
                )?
            })
        } else if let Some(pending) = state.engine.pending_land_play.as_ref() {
            engine::validate_pending_land_play(state, pending).map_err(RlContractError)?;
            Some(PendingEffectSemanticV4 {
                source: Some(card_ref(state, pending.source)?),
                controller: pending.controller.into(),
                choice: Some(PendingEffectChoiceSemanticV4::Color {
                    player: pending.controller.into(),
                    structural_path: Vec::new(),
                    legal_colors: ManaColor::ALL
                        .into_iter()
                        .filter(|color| *color != pending.excluded_color && *color != ManaColor::C)
                        .collect(),
                }),
            })
        } else {
            None
        },
        pending_triggers: state
            .engine
            .pending_triggers
            .iter()
            .chain(
                state
                    .pending_legend_rule_v1
                    .iter()
                    .flat_map(|pending| pending.waiting_triggers()),
            )
            .chain(dredge_waiting_triggers(state))
            .map(|p| {
                let prepared_source = match prepared_scope {
                    Some(CommonProjectionScopeV42::NextFiveV59) => {
                        crate::next_five_observation_v59::pending_source_reference(state, p)?
                    }
                    Some(CommonProjectionScopeV42::CallV62) => {
                        crate::call_observation_v62::pending_source_reference(state, p)?
                    }
                    Some(CommonProjectionScopeV42::MuldrothaV71) => {
                        crate::muldrotha_observation_v71::pending_source_reference(state, p)?
                    }
                    Some(CommonProjectionScopeV42::TinybonesV72) => {
                        crate::tinybones_observation_v72::pending_source_reference(state, p)?
                    }
                    Some(CommonProjectionScopeV42::LilianaV73) => {
                        crate::liliana_observation_v73::pending_source_reference(state, p)?
                    }
                    Some(CommonProjectionScopeV42::ChandraV74) => {
                        crate::chandra_observation_v74::pending_source_reference(state, p)?
                    }
                    Some(CommonProjectionScopeV42::KaitoV75) => {
                        crate::kaito_observation_v75::pending_source_reference(state, p, appendix)?
                    }
                    Some(CommonProjectionScopeV42::VivienV70) => {
                        crate::vivien_observation_v70::pending_source_reference(state, p)?
                    }
                    Some(CommonProjectionScopeV42::GenesisWaveV69) => {
                        crate::genesis_wave_observation_v69::pending_source_reference(state, p)?
                    }
                    Some(CommonProjectionScopeV42::EndTurnV68) => {
                        crate::end_turn_observation_v68::pending_source_reference(state, p)?
                    }
                    Some(CommonProjectionScopeV42::GraveyardReturnV61) => {
                        crate::graveyard_return_observation_v61::pending_source_reference(state, p)?
                    }
                    Some(CommonProjectionScopeV42::PreparedV57) => {
                        crate::prepared_observation_v57::pending_source_reference(state, p)?
                    }
                    _ => None,
                };
                let fake_source = if accept_fake {
                    crate::fake_your_own_death_v50::public_v50::pending_source_reference(state, p)?
                } else {
                    None
                };
                let conqueror_source = if accept_conqueror {
                    if let Some(proof) = conqueror_proof {
                        proof.pending_source_reference(state, p)?
                    } else {
                        if matches!(
                            prepared_scope,
                            Some(
                                CommonProjectionScopeV42::NextFiveV59
                                    | CommonProjectionScopeV42::TinybonesV72
                                    | CommonProjectionScopeV42::LilianaV73
                                    | CommonProjectionScopeV42::ChandraV74
                                    | CommonProjectionScopeV42::KaitoV75
                            )
                        ) {
                            crate::conqueror_public_v49::pending_source_reference_for_next_five(
                                state, p,
                            )?
                        } else {
                            crate::conqueror_public_v49::pending_source_reference(state, p)?
                        }
                    }
                } else {
                    None
                };
                let panda_source = if accept_panda {
                    if matches!(
                        prepared_scope,
                        Some(
                            CommonProjectionScopeV42::NextFiveV59
                                | CommonProjectionScopeV42::TinybonesV72
                                | CommonProjectionScopeV42::LilianaV73
                                | CommonProjectionScopeV42::ChandraV74
                                | CommonProjectionScopeV42::KaitoV75
                        )
                    ) {
                        crate::panda_public_v47::pending_source_reference_for_next_five(state, p)?
                    } else {
                        crate::panda_public_v47::pending_source_reference(state, p)?
                    }
                } else {
                    None
                };
                Ok(PendingTriggerSemanticV2 {
                    source: if let Some(source) = owned_draw_pending_source_ref(state, p)? {
                        Some(source)
                    } else if let Some(source) = prepared_source
                        .or(fake_source)
                        .or(conqueror_source)
                        .or(panda_source)
                    {
                        Some(source)
                    } else if accept_hunter
                        && crate::high_society_hunter_custody_v45::binding(&p.effect).is_some()
                    {
                        crate::high_society_hunter_public_v45::pending_source_reference(state, p)?
                    } else if accept_faebloom {
                        match crate::faebloom_public_v43::pending_source_reference(state, p)? {
                            Some(source) => Some(source),
                            None => visible_card_ref(state, p.source, acting_player)?,
                        }
                    } else {
                        visible_card_ref(state, p.source, acting_player)?
                    },
                    controller: p.controller.into(),
                    trigger_kind: if p.is_madness_offer {
                        PendingTriggerKindV2::MadnessOffer
                    } else {
                        PendingTriggerKindV2::TriggeredAbility
                    },
                    kicked: p.kicked,
                    counter_transfer: public_counter_transfer(
                        state,
                        Some(&p.effect),
                        p.source_contract,
                    ),
                    counter_distribution: public_counter_distribution(
                        Some(&p.effect),
                        p.targets
                            .iter()
                            .copied()
                            .map(|target| target_ref(state, target))
                            .collect::<Result<Vec<_>>>()?,
                    ),
                })
            })
            .collect::<Result<Vec<_>>>()?,
    })
}

/// Reuse the historical hand-selection projection without putting a second
/// executable continuation in the game or exposing earlier private answers.
fn show_and_tell_hand_projection(
    state: &GameState,
) -> Result<Option<crate::effect::EffectContinuation>> {
    use crate::effect::{EffectContinuation, EffectObjectBinding, ExecCtx};
    use crate::eternal_cards_v1::e3::{self, E3ChoiceKindV1, E3ChoiceV1};
    use crate::linked_aura_operation_v1::GeneralChoiceV36;

    let Some(checkpoint) = state
        .engine
        .linked_aura_operation_v1
        .pending_meddling_mage_v1
        .as_ref()
    else {
        return Ok(None);
    };
    let GeneralChoiceV36::ShowAndTellV1 { choice, .. } = &checkpoint.choice else {
        return Ok(None);
    };
    if choice.physical.is_some() {
        return Ok(None);
    }
    let item = checkpoint.original.stack.last().ok_or_else(|| {
        RlContractError("Show and Tell hand projection lost its original spell".into())
    })?;
    let mut ctx = ExecCtx::no_targets(item.source, item.controller);
    ctx.stack_item_id = Some(item.v4.stack_item_id);
    let mut projection = EffectContinuation {
        resolving_item: item.clone(),
        ctx,
        frames: Vec::new(),
        choice: None,
        answered_choice_guard: None,
    };
    e3::offer(
        &mut projection,
        E3ChoiceV1 {
            kind: E3ChoiceKindV1::ShowAndTellV1 {
                chosen: Vec::new(),
                later: Vec::new(),
            },
            player: choice.player,
            candidates: choice
                .candidates
                .iter()
                .map(|source| Target::Object(source.source))
                .collect(),
            bindings: choice
                .candidates
                .iter()
                .map(|source| EffectObjectBinding {
                    object: source.source,
                    expected_zone: source.zone,
                    expected_zone_change_count: source.zone_change_count,
                })
                .collect(),
            min: 0,
            max: 1,
            ordered: false,
            path: Vec::new(),
            remaining: Vec::new(),
        },
    );
    Ok(Some(projection))
}

fn pending_effect_semantic_v4(
    state: &GameState,
    acting_player: PlayerId,
    pending: &crate::effect::EffectContinuation,
    capabilities: (bool, bool),
) -> Result<PendingEffectSemanticV4> {
    pending_effect_semantic_v4_akroma_inner(
        state,
        acting_player,
        pending,
        capabilities,
        (false, false, false),
    )
}
fn pending_effect_semantic_v4_akroma_inner(
    state: &GameState,
    acting_player: PlayerId,
    pending: &crate::effect::EffectContinuation,
    capabilities: (bool, bool),
    accepted_sources: (bool, bool, bool),
) -> Result<PendingEffectSemanticV4> {
    pending_effect_semantic_v4_akroma_inner_fake_v50(
        state,
        acting_player,
        pending,
        capabilities,
        accepted_sources,
        false,
        None,
        None,
        LimitedAppendixV1::Legacy,
    )
}

#[allow(clippy::too_many_arguments)]
fn pending_effect_semantic_v4_akroma_inner_fake_v50(
    state: &GameState,
    acting_player: PlayerId,
    pending: &crate::effect::EffectContinuation,
    capabilities: (bool, bool),
    accepted_sources: (bool, bool, bool),
    accept_fake: bool,
    prepared_scope: Option<CommonProjectionScopeV42>,
    conqueror_proof: Option<&crate::conqueror_public_v49::ValidatedStateV49<'_>>,
    appendix: LimitedAppendixV1,
) -> Result<PendingEffectSemanticV4> {
    let etali = appendix.includes(LimitedAppendixV1::Etali)
        && crate::effect::standard_exile::top_batch_pending(pending);
    let curator = appendix.includes(LimitedAppendixV1::Curator)
        && crate::effect::curator_v1::pending_selected(state, pending);
    if curator {
        crate::effect::curator_v1::validate(state, pending).map_err(RlContractError)?;
    }
    let artist = appendix.includes(LimitedAppendixV1::Artist)
        && pending
            .resolving_item
            .v4
            .ability_source_contract
            .is_some_and(|source| source.card_def == crate::artist_consumer_v1::PRINTING_V1);
    if artist {
        crate::effect::perforating_artist_v1::validate_origin(state, &pending.resolving_item)
            .map_err(RlContractError)?;
    }
    let liliana_sacrifice = matches!(
        prepared_scope,
        Some(
            CommonProjectionScopeV42::LilianaV73
                | CommonProjectionScopeV42::ChandraV74
                | CommonProjectionScopeV42::KaitoV75
        )
    ) && crate::effect::liliana_dreadhorde_v1::sacrifice_selected(
        state,
        &pending.resolving_item,
    );
    let edict = appendix.includes(LimitedAppendixV1::Edict)
        && pending
            .resolving_item
            .v4
            .source_contract
            .is_some_and(|source| crate::edict_receipts_v1::is_printing(source.card_def));
    if crate::effect::blasphemous_edict_v1::selected(state, &pending.resolving_item)
        && !liliana_sacrifice
        && !edict
    {
        return Err(RlContractError(
            "Blasphemous Edict requires its distinct complete consumer".into(),
        ));
    }
    let nonland_payment = pending
        .resolving_item
        .inline_effect
        .as_ref()
        .is_some_and(crate::effect::contains_nonland_sacrifice_payment_v1)
        || pending.frames.iter().any(|frame| {
            matches!(
                frame,
                crate::effect::EffectFrame::NonlandSacrificePaymentV1 { .. }
            )
        });
    if nonland_payment && !artist {
        return Err(RlContractError(
            "nonland sacrifice payment requires its distinct consumer".into(),
        ));
    }

    if let Some(proof) = conqueror_proof {
        proof.require_state(state)?;
    }

    let (accept_akroma, accept_hunter, accept_panda) = accepted_sources;
    let (accept_inspiration, accept_fishing) = capabilities;
    crate::effect::validate_pending_effect_choice(state).map_err(RlContractError)?;
    // Every private batch stage, including an accepted answer waiting for
    // engine advance, shares one nonchooser envelope. Stage/purpose and kept
    // cardinality must not reveal a private partition before its zone moves.
    let surveil_player = match pending.choice.as_ref() {
        Some(crate::effect::PendingEffectChoice::SelectTargets {
            player,
            purpose: crate::effect::EffectTargetSelectionPurpose::SurveilLibraryMany { .. },
            ..
        }) => Some(*player),
        None => match pending.answered_choice_guard.as_ref() {
            Some(crate::effect::EffectAnsweredChoiceGuard::SurveilLibraryMany { frame }) => {
                match frame.as_ref() {
                    crate::effect::EffectFrame::SurveilLibraryMany { player, .. } => Some(*player),
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    };
    if let Some(player) = surveil_player.filter(|player| *player != acting_player) {
        return Ok(PendingEffectSemanticV4 {
            source: Some(stack_source_ref_conqueror_v49_fake_v50(
                state,
                &pending.resolving_item,
                accept_fishing,
                (accept_akroma, false, accept_hunter, accept_panda),
                false,
                accept_fake,
                prepared_scope,
                conqueror_proof,
            )?),
            controller: pending.resolving_item.controller.into(),
            choice: Some(PendingEffectChoiceSemanticV4::Targets {
                player: player.into(),
                structural_path: Vec::new(),
                selected_targets: Vec::new(),
                legal_targets: Vec::new(),
                min_targets: 0,
                max_targets: 0,
                can_finish: true,
                ordered: true,
                purpose: TargetSelectionPurposeV4::CardSelection,
            }),
        });
    }
    let choice = pending
        .choice
        .as_ref()
        .filter(|choice| {
            !matches!(
                choice,
                crate::effect::PendingEffectChoice::ChooseOption { player, options, .. }
                    if *player != acting_player
                        && crate::eternal_outside_game_v1::is_outside_game_choice(options)
            )
        })
        .map(|choice| -> Result<PendingEffectChoiceSemanticV4> {
            match choice {
                crate::effect::PendingEffectChoice::ChooseOption {
                    player,
                    path,
                    options,
                    purpose,
                } => match purpose {
                    crate::effect::EffectOptionChoicePurpose::ChooseColor {
                        legal_colors, ..
                    } => Ok(PendingEffectChoiceSemanticV4::Color {
                        player: (*player).into(),
                        structural_path: path.clone(),
                        legal_colors: legal_colors.clone(),
                    }),
                    _ => Ok(PendingEffectChoiceSemanticV4::Options {
                        creature_options: if matches!(purpose, crate::effect::EffectOptionChoicePurpose::CreatureChoiceV1 {..}) { Some(options.iter().filter_map(|op| crate::standard_creature_choices_v1::public_option(op, &pending.ctx, state)).collect()) } else { None },
                        player: (*player).into(),
                        structural_path: path.clone(),
                        option_count: options.len().try_into().map_err(|_| {
                            RlContractError("effect option count exceeds u16".to_string())
                        })?,
                    }),
                },
                crate::effect::PendingEffectChoice::SelectTargets {
                    player,
                    path,
                    selected,
                    legal,
                    min_targets,
                    max_targets,
                    ordered,
                    purpose,
                } => {
                    if !artist && matches!(
                        purpose,
                        crate::effect::EffectTargetSelectionPurpose::NonlandSacrificePaymentV1 { .. }
                    ) {
                        return Err(RlContractError(
                            "nonland sacrifice payment requires its distinct consumer".into(),
                        ));
                    }
                    let aberration_order = appendix.includes(LimitedAppendixV1::Aberration)
                        && crate::effect::aberration_item_v1(&pending.resolving_item)
                        && matches!(purpose, crate::effect::EffectTargetSelectionPurpose::OrderRevealedIntoGraveyard { .. });
                    let private_etali_menu = etali && matches!(
                        purpose, crate::effect::EffectTargetSelectionPurpose::ExileBatch { .. }
                    );
                    let revealed_discard = appendix == LimitedAppendixV1::FullPool
                        && prepared_scope == Some(CommonProjectionScopeV42::KaitoV75)
                        && state.reveal_knowledge_v4.is_some()
                        && *player == acting_player
                        && matches!(purpose, crate::effect::EffectTargetSelectionPurpose::DuressDiscard { player: owner, .. }
                            if *owner == acting_player.opponent());
                    let chooser_private = (aberration_order || private_etali_menu || matches!(
                        purpose,
                        crate::effect::EffectTargetSelectionPurpose::OrderMilledIntoGraveyard
                            | crate::effect::EffectTargetSelectionPurpose::BlasphemousEdictV1 { .. }
                            | crate::effect::EffectTargetSelectionPurpose::CuratorCardsV1 { .. }
                            | crate::effect::EffectTargetSelectionPurpose::SphinxsTutelageMillOrderV1 { .. }
                            | crate::effect::EffectTargetSelectionPurpose::OrderLookedLibraryTop {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::PutHandCardOnLibraryTop {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::ScryLibrary { .. }
                            | crate::effect::EffectTargetSelectionPurpose::SurveilLibraryOne { .. }
                            | crate::effect::EffectTargetSelectionPurpose::ConvokeLook { .. }
                            | crate::effect::EffectTargetSelectionPurpose::Hideaway { .. }
                            | crate::effect::EffectTargetSelectionPurpose::DiscardDraw { .. }
                            | crate::effect::EffectTargetSelectionPurpose::DiscardPaymentV1 { .. }
                            | crate::effect::EffectTargetSelectionPurpose::CrystalDiscardAfterDamageV2 { .. }
                            | crate::effect::EffectTargetSelectionPurpose::WardCards { .. }
                            | crate::effect::EffectTargetSelectionPurpose::SurveilLibraryMany { .. }
                            | crate::effect::EffectTargetSelectionPurpose::OrderProgenitusGraveyardV1 { .. }
                            | crate::effect::EffectTargetSelectionPurpose::SearchLibraryToHand {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::LookTopSelectByTypeToHandBottomRest {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::LookTopPickToHandBottomRest {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::DiscardBasicLandInstead {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::LookTopTakeCreatureManaValueAtMostToHand {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::SearchLibraryToHandMany {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::SearchLibraryCardsToDestination {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::SearchLibraryToBattlefieldTapped {
                                ..
                            }
                    ) || matches!(
                        purpose,
                        crate::effect::EffectTargetSelectionPurpose::EternalV1 { choice }
                            if choice.chooser_private()
                    )) && acting_player != *player;
                    let search_for_chooser = (matches!(
                        purpose,
                        crate::effect::EffectTargetSelectionPurpose::SearchLibraryToHand { .. }
                            | crate::effect::EffectTargetSelectionPurpose::SearchLibraryToHandMany { .. } | crate::effect::EffectTargetSelectionPurpose::SearchLibraryCardsToDestination { .. }
                            | crate::effect::EffectTargetSelectionPurpose::SearchLibraryToBattlefieldTapped { .. }
                    ) || matches!(
                        purpose,
                        crate::effect::EffectTargetSelectionPurpose::EternalV1 { choice }
                            if choice.library_search()
                    )) && acting_player == *player;
                    let redact_search_shape = (private_etali_menu || matches!(
                        purpose,
                        crate::effect::EffectTargetSelectionPurpose::ConvokeLook { .. }
                            | crate::effect::EffectTargetSelectionPurpose::BlasphemousEdictV1 { .. }
                            | crate::effect::EffectTargetSelectionPurpose::CuratorCardsV1 { .. }
                            | crate::effect::EffectTargetSelectionPurpose::Hideaway { .. }
                            | crate::effect::EffectTargetSelectionPurpose::DiscardDraw { .. }
                            | crate::effect::EffectTargetSelectionPurpose::DiscardPaymentV1 { .. }
                            | crate::effect::EffectTargetSelectionPurpose::WardCards { .. }
                            | crate::effect::EffectTargetSelectionPurpose::SurveilLibraryMany { .. }
                            | crate::effect::EffectTargetSelectionPurpose::OrderProgenitusGraveyardV1 { .. }
                            | crate::effect::EffectTargetSelectionPurpose::SearchLibraryToHand { .. }
                            | crate::effect::EffectTargetSelectionPurpose::LookTopSelectByTypeToHandBottomRest { .. }
                            | crate::effect::EffectTargetSelectionPurpose::SearchLibraryToHandMany { .. } | crate::effect::EffectTargetSelectionPurpose::SearchLibraryCardsToDestination { .. }
                            | crate::effect::EffectTargetSelectionPurpose::LookTopTakeCreatureManaValueAtMostToHand { .. }
                            | crate::effect::EffectTargetSelectionPurpose::SearchLibraryToBattlefieldTapped { .. }
                    ) || matches!(
                        purpose,
                        crate::effect::EffectTargetSelectionPurpose::EternalV1 { choice }
                            if choice.is_extraction_search()
                    )) && acting_player != *player;
                    let visible_targets = |candidates: &[crate::effect::EffectTargetCandidate]| {
                        if chooser_private {
                            return Ok(Vec::new());
                        }
                        candidates
                            .iter()
                            .map(|candidate| {
                                if revealed_discard {
                                    // The validated native prompt just showed
                                    // every original hand card, including duplicates.
                                    target_ref(state, candidate.target)
                                } else if search_for_chooser {
                                    // A library search grants its chooser
                                    // temporary access to every matching
                                    // physical object without installing
                                    // persistent library-order knowledge.
                                    // This direct projection is therefore
                                    // confined to the chooser and prompt.
                                    target_ref(state, candidate.target)
                                } else {
                                    if accept_inspiration && matches!(purpose, crate::effect::EffectTargetSelectionPurpose::OrderMilledIntoGraveyard) && crate::inspiration_observation_v1::requires_successor(state) {
                                        let Target::Object(id)=candidate.target else { return Err(RlContractError("private mill target is not a card".into())); };
                                        return Ok(TargetRefV1::Object{object:crate::inspiration_observation_v1::mill_card_ref(state,acting_player,id)?});
                                    }
                                    effect_target_ref_visible(
                                        state,
                                        candidate.target,
                                        acting_player,
                                    )
                                }
                            })
                            .collect::<Result<Vec<_>>>()
                    };
                    Ok(PendingEffectChoiceSemanticV4::Targets {
                        player: (*player).into(),
                        structural_path: path.clone(),
                        // Cards physically in a private library remain
                        // chooser-private. Fixed-cardinality reorder/scry
                        // prompts retain their public shape; a whole-library
                        // search also redacts its match count, leaving only
                        // the typed envelope for a non-chooser.
                        selected_targets: visible_targets(selected)?,
                        legal_targets: visible_targets(legal)?,
                        min_targets: if redact_search_shape { 0 } else { *min_targets },
                        max_targets: if redact_search_shape { 0 } else { *max_targets },
                        can_finish: if redact_search_shape {
                            true
                        } else {
                            selected.len() >= usize::from(*min_targets)
                        },
                        ordered: *ordered,
                        purpose: match purpose {
                            crate::effect::EffectTargetSelectionPurpose::LilianaV1 { .. } => {
                                if !matches!(prepared_scope, Some(CommonProjectionScopeV42::LilianaV73 | CommonProjectionScopeV42::ChandraV74 | CommonProjectionScopeV42::KaitoV75)) { return Err(RlContractError("Liliana sacrifice choice requires a complete V73 consumer".into())); }
                                TargetSelectionPurposeV4::CardSelection
                            },
                            crate::effect::EffectTargetSelectionPurpose::OrderProgenitusGraveyardV1 { .. } => {
                                if !appendix.includes(LimitedAppendixV1::Progenitus) {
                                    return Err(RlContractError("Progenitus mill ordering needs a complete successor".into()));
                                }
                                TargetSelectionPurposeV4::LibraryOrder
                            }
                            crate::effect::EffectTargetSelectionPurpose::SurveilLibraryMany { graveyard_order: Some(_), .. } => TargetSelectionPurposeV4::LibraryOrder,
                            crate::effect::EffectTargetSelectionPurpose::SurveilLibraryMany { graveyard_order: None, .. }
                            | crate::effect::EffectTargetSelectionPurpose::SurveilLibraryOne { .. }
                            | crate::effect::EffectTargetSelectionPurpose::CrystalDiscardAfterDamageV2 { .. }
                            | crate::effect::EffectTargetSelectionPurpose::OrderIntoGraveyard {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::OrderMilledIntoGraveyard => {
                                TargetSelectionPurposeV4::CardSelection
                            }
                            crate::effect::EffectTargetSelectionPurpose::OrderRevealedIntoGraveyard {
                                ..
                            } => TargetSelectionPurposeV4::LibraryOrder,
                            crate::effect::EffectTargetSelectionPurpose::OrderLookedLibraryTop {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::PutHandCardOnLibraryTop {
                                ..
                            } => TargetSelectionPurposeV4::LibraryOrder,
                            crate::effect::EffectTargetSelectionPurpose::ScryLibrary {
                                stage,
                                ..
                            } => match stage {
                                crate::effect::ScrySelectionStage::ChooseBottomSubset => {
                                    TargetSelectionPurposeV4::CardSelection
                                }
                                crate::effect::ScrySelectionStage::OrderBottom { .. }
                                | crate::effect::ScrySelectionStage::OrderRetainedTop { .. } => {
                                    TargetSelectionPurposeV4::LibraryOrder
                                }
                            },
                            crate::effect::EffectTargetSelectionPurpose::SearchLibraryToHand {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::SearchLibraryToHandMany {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::SearchLibraryCardsToDestination {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::SearchLibraryToBattlefieldTapped {
                                ..
                            } => TargetSelectionPurposeV4::SearchResult,
                            crate::effect::EffectTargetSelectionPurpose::UntapLands {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::AttachCopiedAuraV1 { .. }
                            | crate::effect::EffectTargetSelectionPurpose::AttachReturningAura {
                                ..
                            } => TargetSelectionPurposeV4::PermanentSelection,
                            crate::effect::EffectTargetSelectionPurpose::LookTopSelectByTypeToHandBottomRest {
                                stage,
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::LookTopPickToHandBottomRest {
                                stage,
                                ..
                            } => match stage {
                                crate::effect::LibraryPartitionSelectionStage::ChooseMatchingSubset => {
                                    TargetSelectionPurposeV4::CardSelection
                                }
                                crate::effect::LibraryPartitionSelectionStage::OrderRest { .. } => {
                                    TargetSelectionPurposeV4::LibraryOrder
                                }
                            },
                            crate::effect::EffectTargetSelectionPurpose::GenesisWaveCardsV1 { choice } => {
                                if !matches!(prepared_scope,Some(CommonProjectionScopeV42::GenesisWaveV69|CommonProjectionScopeV42::VivienV70
|CommonProjectionScopeV42::MuldrothaV71|CommonProjectionScopeV42::TinybonesV72|CommonProjectionScopeV42::LilianaV73|CommonProjectionScopeV42::ChandraV74|CommonProjectionScopeV42::KaitoV75)) {return Err(RlContractError("Genesis Wave requires its distinct complete consumer".into()));}
                                crate::effect::genesis_wave_v1::selection_purpose_v69(choice)
                            },
                            crate::effect::EffectTargetSelectionPurpose::ChandraExileV74{..}=>{if !matches!(prepared_scope, Some(CommonProjectionScopeV42::ChandraV74 | CommonProjectionScopeV42::KaitoV75)) {return Err(RlContractError("Chandra requires its complete V74 consumer".into()));} TargetSelectionPurposeV4::CardSelection},
                            crate::effect::EffectTargetSelectionPurpose::BlasphemousEdictV1 { choice } => {
                                if !edict {
                                    return Err(RlContractError("Blasphemous Edict requires a distinct complete consumer".into()));
                                }
                                if choice.stage_for_consumer().1 {
                                    TargetSelectionPurposeV4::LibraryOrder
                                } else {
                                    TargetSelectionPurposeV4::CardSelection
                                }
                            }
                            crate::effect::EffectTargetSelectionPurpose::CuratorCardsV1 { .. } => {
                                if !curator {
                                    return Err(RlContractError("Curator requires its distinct complete consumer".into()));
                                }
                                if *ordered {
                                    TargetSelectionPurposeV4::LibraryOrder
                                } else {
                                    TargetSelectionPurposeV4::CardSelection
                                }
                            }
                            crate::effect::EffectTargetSelectionPurpose::SphinxsTutelageMillOrderV1 { .. } => {
                                if !appendix.includes(LimitedAppendixV1::Tutelage) {
                                    return Err(RlContractError("Tutelage mill requires its distinct complete consumer".into()));
                                }
                                TargetSelectionPurposeV4::LibraryOrder
                            }
                            crate::effect::EffectTargetSelectionPurpose::NonlandSacrificePaymentV1 { .. } => {
                                TargetSelectionPurposeV4::CostPayment
                            }
                            crate::effect::EffectTargetSelectionPurpose::ChooseNewlyExiledCard { .. }
                            | crate::effect::EffectTargetSelectionPurpose::ExileBatch { .. }
                            | crate::effect::EffectTargetSelectionPurpose::ConvokeLook { .. }
                            | crate::effect::EffectTargetSelectionPurpose::Hideaway { .. }
                            | crate::effect::EffectTargetSelectionPurpose::DiscardDraw { .. }
                            | crate::effect::EffectTargetSelectionPurpose::DiscardPaymentV1 { .. }
                            | crate::effect::EffectTargetSelectionPurpose::WardCards { .. }
                            | crate::effect::EffectTargetSelectionPurpose::ExileOneFromGraveyard {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::ExileOneMatchingFromGraveyard {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::LinkedExileNonlandFromRevealedHand {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::DuressDiscard {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::DiscardBasicLandInstead {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::UndercityThroneCreature {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::LookTopTakeCreatureManaValueAtMostToHand {
                                ..
                            } => TargetSelectionPurposeV4::CardSelection,
                            crate::effect::EffectTargetSelectionPurpose::SelectObjectsV1 { rule, .. } => if rule.zone == Zone::Battlefield { TargetSelectionPurposeV4::PermanentSelection } else { TargetSelectionPurposeV4::CardSelection },
                            crate::effect::EffectTargetSelectionPurpose::SacrificeCreature {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::StandardChoosePermanentV1 {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::StandardSeparatePilesV1 {
                                ..
                            } => TargetSelectionPurposeV4::PermanentSelection,
                            crate::effect::EffectTargetSelectionPurpose::StandardBreachChoiceV1 {
                                ..
                            }
                            | crate::effect::EffectTargetSelectionPurpose::StandardDiscardToDrawV1 {
                                ..
                            } => TargetSelectionPurposeV4::CardSelection,
                            crate::effect::EffectTargetSelectionPurpose::CopyTarget { .. } => {
                                if state.thousand_year_storm_consumer_v1 {
                                    TargetSelectionPurposeV4::EffectTargets
                                } else { TargetSelectionPurposeV4::CardSelection }
                            }
                            crate::effect::EffectTargetSelectionPurpose::StandardCopyTargetV1 {
                                ..
                            } => TargetSelectionPurposeV4::EffectTargets,
                            crate::effect::EffectTargetSelectionPurpose::EternalV1 { choice } => {
                                choice.public_purpose()
                            }
                        },
                    })
                }
                crate::effect::PendingEffectChoice::ChooseBoolean {
                    player,
                    path,
                    default,
                    purpose,
                } => Ok(PendingEffectChoiceSemanticV4::Boolean {
                    player: (*player).into(),
                    structural_path: path.clone(),
                    default: *default,
                    purpose: match purpose {
                        crate::effect::EffectBooleanChoicePurpose::ShuffleLibrary { .. } => {
                            BooleanChoicePurposeV4::Shuffle
                        }
                        crate::effect::EffectBooleanChoicePurpose::CounterUnlessPaysGeneric {
                            ..
                        }
                        | crate::effect::EffectBooleanChoicePurpose::CounterUnlessPaysLife {
                            ..
                        }
                        | crate::effect::EffectBooleanChoicePurpose::CounterTargetUnlessPaysGeneric {
                            ..
                        } => BooleanChoicePurposeV4::PayCost,
                        crate::effect::EffectBooleanChoicePurpose::WardLife { .. }
                        | crate::effect::EffectBooleanChoicePurpose::PayManaThen { .. }
                        | crate::effect::EffectBooleanChoicePurpose::PayExileFromGraveyardThen {
                            ..
                        } => BooleanChoicePurposeV4::PayCost,
                        crate::effect::EffectBooleanChoicePurpose::CuratorPileV1 { .. } => {
                            if !curator {
                                return Err(RlContractError("Curator requires its distinct complete consumer".into()));
                            }
                            BooleanChoicePurposeV4::OptionalEffect
                        }
                        crate::effect::EffectBooleanChoicePurpose::AleshaRaidReturnV1
                        | crate::effect::EffectBooleanChoicePurpose::ExilePlay { .. }
                        | crate::effect::EffectBooleanChoicePurpose::SearchLibraryToBattlefieldTapped {
                            ..
                        }
                        | crate::effect::EffectBooleanChoicePurpose::LookAtTopMayRevealThen {
                            ..
                        }
                        | crate::effect::EffectBooleanChoicePurpose::StandardSacrificePileV1 {
                            ..
                        }
                        | crate::effect::EffectBooleanChoicePurpose::StandardMayBecomeEverflameV1 {
                            ..
                        } => BooleanChoicePurposeV4::OptionalEffect,
                    },
                }),
            }
        })
        .transpose()?;
    Ok(PendingEffectSemanticV4 {
        // A resolving stack item's source was already public as part of that
        // stack item. Reuse the same unconditional public source reference even
        // if the underlying card has since moved to a normally hidden zone.
        source: Some(stack_source_ref_conqueror_v49_fake_v50(
            state,
            &pending.resolving_item,
            accept_fishing,
            (accept_akroma, false, accept_hunter, accept_panda),
            false,
            accept_fake,
            prepared_scope,
            conqueror_proof,
        )?),
        controller: pending.resolving_item.controller.into(),
        choice,
    })
}

fn pending_cast_semantic_v2(
    state: &GameState,
    acting_player: PlayerId,
    p: &engine::PendingCast,
) -> Result<PendingCastSemanticV2> {
    engine::validate_pending_cast(state, p)
        .map_err(|error| RlContractError(format!("invalid pending cast: {error}")))?;
    // `sacrifice_chosen` is a frozen public binding whose name and flat
    // feature role mean exactly "sacrificed permanents". Escape reuses the
    // compatibility-named vector only in privileged serialized engine state.
    // Exposing graveyard-exile picks here would silently reinterpret the
    // existing V1 row/binding without the required public version bump. The
    // current value encoder also does not pool legal actions, so candidate
    // exclusion alone is not a Markov substitute; Escape remains gated from
    // current policy-training authority until the explicit successor lands.
    let source_def = &CARD_DEFS[state.objects.get(p.spell).card_def as usize];
    let object_cost_is_tap = p.is_flashback
        && source_def.flashback.as_ref().is_some_and(|flashback| {
            flashback.cost.iter().any(|component| {
                matches!(
                    component,
                    crate::card_def::CostComponent::TapUntappedControlledPermanent(_)
                        | crate::card_def::CostComponent::TapUntappedControlledPermanentsV1 { .. }
                )
            })
        });
    // An alternative cost's returned permanent or exiled hand card (Daze,
    // Force of Will) is not a sacrifice either.
    let object_cost_is_alternative = p.cast_mode == Some(engine::CastMode::Alternative)
        && source_def.alt_cost.is_some_and(|alt| {
            alt.components.iter().any(|component| {
                matches!(
                    component,
                    crate::card_def::CostComponent::ReturnControlledPermanentToOwnersHand(_)
                        | crate::card_def::CostComponent::ExileCardFromHandWithColorV1(_)
                        | crate::card_def::CostComponent::ExileCardsFromHandWithColorV1 { .. }
                        | crate::card_def::CostComponent::ReturnControlledPermanentsToOwnersHandV1 { .. }
                )
            })
        });
    // Retrace's discarded land card is not a sacrifice either.
    let object_cost_is_retrace = cfg!(feature = "eternal-fixtures")
        && crate::eternal_vintage_e7b_v1::pending_retrace(state, p);
    let private_etali_cost = acting_player != p.controller
        && crate::etali_primal_storm_receipts_v1::owns_pending_cast(state, p.spell);
    let sacrifice_chosen = if private_etali_cost
        || p.source_contract.cast_method == CastMethodV4::Escape
        || object_cost_is_tap
        || object_cost_is_alternative
        || object_cost_is_retrace
    {
        Vec::new()
    } else {
        visible_card_refs(state, &p.sacrifice_chosen, acting_player)?
    };
    Ok(PendingCastSemanticV2 {
        source: visible_card_ref(state, p.spell, acting_player)?,
        controller: p.controller.into(),
        chosen_targets: target_refs_visible(state, &p.targets_chosen, acting_player)?,
        is_flashback: p.is_flashback,
        cast_mode: p.cast_mode,
        additional_cost_discarded: match &p.additional_cost_discarded {
            Some(ids) if !private_etali_cost => Some(visible_card_refs(state, ids, acting_player)?),
            _ => None,
        },
        mode_chosen: p.mode_chosen,
        origin_zone: p.origin_zone,
        sacrifice_chosen,
        kicked: p.kicked,
        thornscape_white_kicker_v1: p.thornscape_white_kicker_v1,
    })
}

fn pending_activation_semantic_v2(
    state: &GameState,
    acting_player: PlayerId,
    p: &engine::PendingActivation,
) -> Result<PendingActivationSemanticV2> {
    engine::validate_pending_activation(state, p)
        .map_err(|error| RlContractError(format!("invalid pending activation: {error}")))?;
    let hide_object_cost = acting_player != p.controller
        && (crate::lathril_receipts_v1::pending_selected(state, p)
            || state.fiend_artisan_receipts_v1
                && crate::fiend_artisan_public_v1::pending_activation_selected(state, p)
            || engine::pending_martyr_reveal_v1(state));
    let object_cost_chosen = p
        .object_cost_chosen
        .iter()
        .filter(|_| !hide_object_cost)
        .map(|binding| binding.object)
        .collect::<Vec<_>>();
    Ok(PendingActivationSemanticV2 {
        source: visible_card_ref(state, p.source, acting_player)?,
        controller: p.controller.into(),
        ability_index: p.ability_index,
        chosen_targets: target_refs_visible(state, &p.targets_chosen, acting_player)?,
        cost_discard_paid: match &p.cost_discard_paid {
            Some(ids) => Some(visible_card_refs(state, ids, acting_player)?),
            None => None,
        },
        object_cost_chosen: visible_card_refs(state, &object_cost_chosen, acting_player)?,
        crew_finished: p.crew_finished,
        loyalty_x: p.loyalty_x,
        granted_ability: public_granted_ability(p.cauldron_grant),
    })
}

pub(crate) fn public_granted_ability(
    record: crate::cauldron_grants_v1::CauldronGrantRecordV1,
) -> Option<(CardStableRefV1, u16)> {
    record.0.map(|grant| {
        (
            CardStableRefV1 {
                arena_id: grant.donor.source.0,
                card_db_id: grant.donor.card_def,
                owner: grant.donor.owner.into(),
                controller: grant.donor.controller.into(),
                zone: grant.donor.zone,
                zone_change_count: grant.donor.zone_change_count,
            },
            grant.local_index,
        )
    })
}

fn pending_discard_semantic_end_turn_v68(
    state: &GameState,
    actor: PlayerId,
    p: &engine::PendingDiscard,
) -> Result<PendingDiscardSemanticV2> {
    if p.resume != engine::DiscardResume::TimeStopCleanupV1 {
        return pending_discard_semantic_v2(state, actor, p);
    }
    engine::time_stop_v1::validate_discard(state, p).map_err(RlContractError)?;
    Ok(PendingDiscardSemanticV2 {
        player: p.player.into(),
        count: p.count,
        resume_stage: DiscardResumeSemanticV2::TimeStopCleanupV68,
        resume_source: None,
    })
}

fn pending_discard_semantic_v2(
    state: &GameState,
    acting_player: PlayerId,
    p: &engine::PendingDiscard,
) -> Result<PendingDiscardSemanticV2> {
    engine::validate_pending_discard_binding(state, p)
        .map_err(|(_, error)| RlContractError(format!("invalid pending discard: {error}")))?;
    let (resume_stage, resume_source) = match &p.resume {
        engine::DiscardResume::TimeStopCleanupV1 => {
            return Err(RlContractError(
                "Time Stop cleanup is outside this frozen discard protocol".into(),
            ))
        }
        // The resolving ability itself stays on the public stack.
        engine::DiscardResume::None
        | engine::DiscardResume::FinishAbilityResolution { .. }
        | engine::DiscardResume::FinishEffectContinuation { .. } => {
            (DiscardResumeSemanticV2::None, None)
        }
        engine::DiscardResume::FinishCast { .. } => (DiscardResumeSemanticV2::FinishCast, None),
        engine::DiscardResume::FinishActivation { .. } => {
            (DiscardResumeSemanticV2::FinishActivation, None)
        }
        // These sources are the spell still resolving on the stack (608.2);
        // the choice remains inside that uninterrupted resolution, so they
        // keep the spell's public stack incarnation.
        engine::DiscardResume::FinishSpellResolution { source, .. } => (
            DiscardResumeSemanticV2::FinishSpellResolution,
            Some(detached_resolving_source_ref(
                state,
                *source,
                "pending discard spell resolution",
            )?),
        ),
        engine::DiscardResume::FinishOptionalCost {
            source,
            spell_resume,
            ..
        } => (
            DiscardResumeSemanticV2::FinishOptionalCost,
            match spell_resume {
                Some((resume_source, _)) => {
                    if resume_source != source {
                        return Err(RlContractError(
                            "pending discard optional-cost source binding mismatch".to_string(),
                        ));
                    }
                    Some(detached_resolving_source_ref(
                        state,
                        *source,
                        "pending discard optional cost",
                    )?)
                }
                None => visible_card_ref(state, *source, acting_player)?,
            },
        ),
    };
    Ok(PendingDiscardSemanticV2 {
        player: p.player.into(),
        count: p.count,
        resume_stage,
        resume_source,
    })
}

fn pending_optional_cost_semantic_v2(
    state: &GameState,
    acting_player: PlayerId,
    p: &engine::PendingOptionalCost,
) -> Result<PendingOptionalCostSemanticV2> {
    // MayPayCostThen is staged from a resolving public stack item after the
    // item was popped and before its deferred post-resolution zone move.
    let (source, spell_resume_source, spell_resume_zone) = match p.spell_resume {
        Some((resume_source, zone)) => {
            if resume_source != p.source {
                return Err(RlContractError(
                    "pending optional-cost source binding mismatch".to_string(),
                ));
            }
            let source = detached_resolving_source_ref(state, p.source, "pending optional cost")?;
            (Some(source.clone()), Some(source), Some(zone))
        }
        None => (
            visible_card_ref(state, p.source, acting_player)?,
            None,
            None,
        ),
    };
    Ok(PendingOptionalCostSemanticV2 {
        player: p.player.into(),
        source,
        discard_cards: p.discard,
        sacrifice_lands: p.sacrifice_lands,
        discard_payable: p.discard_payable,
        sacrifice_payable: p.sacrifice_payable,
        spell_resume_source,
        spell_resume_zone,
    })
}

fn pending_optional_cost_sacrifice_semantic_v2(
    state: &GameState,
    acting_player: PlayerId,
    p: &engine::PendingOptionalCostSacrifice,
) -> Result<PendingOptionalCostSacrificeSemanticV2> {
    // This is the same uninterrupted public resolving-source context carried
    // forward from PendingOptionalCost.
    let (source, spell_resume_source, spell_resume_zone) = match p.spell_resume {
        Some((resume_source, zone)) => {
            if resume_source != p.source {
                return Err(RlContractError(
                    "pending optional-cost sacrifice source binding mismatch".to_string(),
                ));
            }
            let source =
                detached_resolving_source_ref(state, p.source, "pending optional-cost sacrifice")?;
            (Some(source.clone()), Some(source), Some(zone))
        }
        None => (
            visible_card_ref(state, p.source, acting_player)?,
            None,
            None,
        ),
    };
    Ok(PendingOptionalCostSacrificeSemanticV2 {
        player: p.player.into(),
        source,
        remaining: p.remaining,
        chosen: visible_card_refs(state, &p.chosen, acting_player)?,
        spell_resume_source,
        spell_resume_zone,
    })
}

fn pending_spell_copy_semantic_v2(
    state: &GameState,
    acting_player: PlayerId,
    p: &engine::PendingSpellCopy,
) -> Result<PendingSpellCopySemanticV2> {
    let parent = engine::validate_pending_spell_copy(state, p)
        .map_err(|error| RlContractError(format!("invalid pending spell copy: {error}")))?;
    let mut inherited_targets = stack_target_refs(state, &parent)?;
    if inherited_targets.len() != 1 {
        return Err(RlContractError(
            "pending spell copy parent must project exactly one historical target".to_string(),
        ));
    }
    Ok(PendingSpellCopySemanticV2 {
        parent: visible_card_ref(state, p.resolving_source, acting_player)?,
        player: p.player.into(),
        inherited_target: inherited_targets.remove(0),
        stage: match p.stage {
            engine::SpellCopyStage::Payment => SpellCopyStageV2::Payment,
            engine::SpellCopyStage::Retarget => SpellCopyStageV2::Retarget,
            engine::SpellCopyStage::Target => SpellCopyStageV2::Target,
            engine::SpellCopyStage::Copy => {
                return Err(RlContractError(
                    "paid spell-copy option requires effect projection".into(),
                ));
            }
        },
        copy: p
            .copy_source
            .map(|id| visible_card_ref(state, id, acting_player))
            .transpose()?
            .flatten(),
    })
}

fn surface_context_v2(
    state: &GameState,
    surface: &crate::surface_v2::HarnessSurfaceV2,
    acting_player: PlayerId,
) -> Result<HarnessSurfaceContextV2> {
    let raw = surface.public_context();
    let current_stage = if raw.blockers.is_some() {
        SurfaceDecisionStageV2::DeclareBlockersForAttacker
    } else if raw.discard.is_some() {
        SurfaceDecisionStageV2::DiscardPick
    } else if let Some(optional) = raw.optional_cost.as_ref() {
        match optional.stage {
            crate::surface_v2::OptionalCostStagePublicV2::Use => {
                SurfaceDecisionStageV2::OptionalCostUse
            }
            crate::surface_v2::OptionalCostStagePublicV2::Which => {
                SurfaceDecisionStageV2::OptionalCostWhich
            }
        }
    } else {
        SurfaceDecisionStageV2::Priority
    };
    let private_blockers = match raw.blockers.as_ref() {
        Some(blockers) if acting_player == state.active_player.opponent() => {
            Some(private_blockers_context_v2(state, blockers)?)
        }
        _ => None,
    };
    let private_discard = match raw.discard.as_ref() {
        Some(discard) if acting_player == discard.player => Some(PrivateDiscardContextV2 {
            chosen: visible_card_refs(state, &discard.chosen, acting_player)?,
            remaining_choices: visible_card_refs(state, &discard.remaining_choices, acting_player)?,
            remaining_needed: discard.remaining_needed,
        }),
        _ => None,
    };
    let private_optional_cost = match raw.optional_cost.as_ref() {
        Some(optional) if acting_player == optional.player => Some(PrivateOptionalCostContextV2 {
            discard_payable: optional.discard_payable,
            sacrifice_payable: optional.sacrifice_payable,
            stage: match optional.stage {
                crate::surface_v2::OptionalCostStagePublicV2::Use => {
                    SurfaceDecisionStageV2::OptionalCostUse
                }
                crate::surface_v2::OptionalCostStagePublicV2::Which => {
                    SurfaceDecisionStageV2::OptionalCostWhich
                }
            },
        }),
        _ => None,
    };

    Ok(HarnessSurfaceContextV2 {
        engine_priority_version: raw.engine_priority_version,
        current_stage,
        combat_priority_spent: raw.combat_priority_spent,
        combat_priority_rearmed_by_stack_activity: state.stack.len()
            != raw.combat_priority_stack_len_seen,
        combat_priority_rearmed_by_mana_activity: state.engine.mana_ability_activations
            != raw.combat_priority_mana_count_seen,
        stack_grew_since_round_open: state.stack.len() > raw.round_opening_stack_len,
        mana_activity_since_round_open: state.engine.mana_ability_activations
            != raw.combat_round_opening_mana_count,
        stack_length_changed_since_observed: raw
            .last_seen_stack_len
            .map(|last_len| last_len != state.stack.len()),
        mana_activity_since_last_stack_change: state.engine.mana_ability_activations
            != raw.mana_count_at_last_stack_change,
        madness_cast_reprompt_source: match raw.madness_cast_reprompt_exemption {
            Some(source) => visible_card_ref(state, source, acting_player)?,
            None => None,
        },
        private_blockers,
        private_discard,
        private_optional_cost,
    })
}

fn private_blockers_context_v2(
    state: &GameState,
    blockers: &crate::surface_v2::BlockersReshapePublicV2,
) -> Result<PrivateBlockersContextV2> {
    Ok(PrivateBlockersContextV2 {
        current_attacker: blockers
            .current_attacker
            .map(|id| card_ref(state, id))
            .transpose()?,
        accumulated: blockers
            .accumulated
            .iter()
            .map(|(attacker, blocker)| {
                Ok((card_ref(state, *attacker)?, card_ref(state, *blocker)?))
            })
            .collect::<Result<Vec<_>>>()?,
        remaining: blockers
            .remaining
            .iter()
            .map(|(attacker, legal_blockers)| {
                Ok((
                    card_ref(state, *attacker)?,
                    legal_blockers
                        .iter()
                        .map(|&blocker| card_ref(state, blocker))
                        .collect::<Result<Vec<_>>>()?,
                ))
            })
            .collect::<Result<Vec<_>>>()?,
    })
}

fn stack_public_v1(state: &GameState) -> Result<Vec<StackItemPublicV1>> {
    state
        .stack
        .iter()
        .enumerate()
        .map(|(stack_index, item)| stack_item_public_v1(state, stack_index as u32, item))
        .collect()
}

fn stack_item_public_v1(
    state: &GameState,
    stack_index: u32,
    item: &StackItem,
) -> Result<StackItemPublicV1> {
    Ok(StackItemPublicV1 {
        stack_index,
        source: stack_source_ref(state, item)?,
        controller: item.controller.into(),
        targets: stack_target_refs(state, item)?,
        is_trigger_or_ability: item.kind != StackItemKind::Spell,
        is_flashback: item.is_flashback,
        mode_chosen: item.mode_chosen,
        madness_offer: item.madness_offer,
        kicked: item.kicked,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn stack_item_public_end_turn_v68(
    state: &GameState,
    viewer: PlayerId,
    position: u32,
    item: &StackItem,
) -> Result<StackItemPublicV2> {
    crate::engine::validated_stack_item_target_spec(item, state).map_err(RlContractError)?;
    stack_item_public_conqueror_v49_fake_v50(
        state,
        viewer,
        position,
        item,
        true,
        (true, true, true, true),
        (true, true),
        true,
        Some(CommonProjectionScopeV42::EndTurnV68),
        None,
    )
}
pub(crate) fn stack_item_public_genesis_wave_v69(
    state: &GameState,
    viewer: PlayerId,
    position: u32,
    item: &StackItem,
) -> Result<StackItemPublicV2> {
    crate::engine::validated_stack_item_target_spec(item, state).map_err(RlContractError)?;
    stack_item_public_conqueror_v49_fake_v50(
        state,
        viewer,
        position,
        item,
        true,
        (true, true, true, true),
        (true, true),
        true,
        Some(CommonProjectionScopeV42::GenesisWaveV69),
        None,
    )
}
pub(crate) fn stack_item_public_vivien_v70(
    state: &GameState,
    viewer: PlayerId,
    position: u32,
    item: &StackItem,
) -> Result<StackItemPublicV2> {
    crate::engine::validated_stack_item_target_spec(item, state).map_err(RlContractError)?;
    stack_item_public_conqueror_v49_fake_v50(
        state,
        viewer,
        position,
        item,
        true,
        (true, true, true, true),
        (true, true),
        true,
        Some(CommonProjectionScopeV42::VivienV70),
        None,
    )
}
pub(crate) fn stack_item_public_muldrotha_v71(
    state: &GameState,
    viewer: PlayerId,
    position: u32,
    item: &StackItem,
) -> Result<StackItemPublicV2> {
    crate::engine::validated_stack_item_target_spec(item, state).map_err(RlContractError)?;
    stack_item_public_conqueror_v49_fake_v50(
        state,
        viewer,
        position,
        item,
        true,
        (true, true, true, true),
        (true, true),
        true,
        Some(CommonProjectionScopeV42::MuldrothaV71),
        None,
    )
}
pub(crate) fn stack_item_public_tinybones_v72(
    state: &GameState,
    viewer: PlayerId,
    position: u32,
    item: &StackItem,
) -> Result<StackItemPublicV2> {
    crate::engine::validated_stack_item_target_spec(item, state).map_err(RlContractError)?;
    stack_item_public_conqueror_v49_fake_v50(
        state,
        viewer,
        position,
        item,
        true,
        (true, true, true, true),
        (true, true),
        true,
        Some(CommonProjectionScopeV42::TinybonesV72),
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn stack_public_conqueror_v49_fake_v50(
    state: &GameState,
    acting_player: PlayerId,
    accept_fishing: bool,
    accepted_sources: HistoricalSourcesV47,
    accept_divine: bool,
    accept_conqueror: bool,
    accept_fake: bool,
    prepared_scope: Option<CommonProjectionScopeV42>,
    conqueror_proof: Option<&crate::conqueror_public_v49::ValidatedStateV49<'_>>,
) -> Result<Vec<StackItemPublicV2>> {
    if let Some(proof) = conqueror_proof {
        proof.require_state(state)?;
    }

    state
        .stack
        .iter()
        .enumerate()
        .map(|(stack_index, item)| {
            stack_item_public_conqueror_v49_fake_v50(
                state,
                acting_player,
                stack_index as u32,
                item,
                accept_fishing,
                accepted_sources,
                (accept_divine, accept_conqueror),
                accept_fake,
                prepared_scope,
                conqueror_proof,
            )
        })
        .collect()
}

/// The ordinary projection of one completed stack item (engine tests).
#[cfg(test)]
pub(crate) fn stack_item_public_v2(
    state: &GameState,
    acting_player: PlayerId,
    stack_index: u32,
    item: &StackItem,
) -> Result<StackItemPublicV2> {
    crate::engine::validated_stack_item_target_spec(item, state)
        .map_err(|error| RlContractError(format!("invalid stack metadata: {error}")))?;
    stack_item_public_v2_from_frozen(state, acting_player, stack_index, item)
}

/// A pending targeted trigger's announcement: its prospective stack
/// instance, public item, target minimum, maximum and selected count.
pub(crate) type SpellbenchTriggerAnnouncementV2 = (String, StackItemPublicV2, u8, u8, usize);

pub(crate) fn spellbench_pending_trigger_public_v2(
    state: &GameState,
    actor: PlayerId,
) -> Result<Option<SpellbenchTriggerAnnouncementV2>> {
    let Some(item) = crate::engine::spellbench_pending_trigger_announcement(state, actor)
        .map_err(RlContractError)?
    else {
        return Ok(None);
    };
    let spec = item
        .v4
        .target_spec
        .ok_or_else(|| RlContractError("targeted announcement lost its specification".into()))?;
    // This path is protected by the pending-trigger prefix validator, not the
    // completed stack-item validator. Ordinary stack projection stays strict.
    let public = stack_item_public_v2_from_frozen(state, actor, state.stack.len() as u32, &item)?;
    Ok(Some((
        item.v4.stack_item_id.0.to_string(),
        public,
        crate::engine::target_min_count(spec),
        crate::engine::target_count(spec),
        item.targets.len(),
    )))
}

pub(crate) fn spellbench_pending_activation_public_v2(
    state: &GameState,
    actor: PlayerId,
) -> Result<Option<(String, StackItemPublicV2)>> {
    let Some(item) = crate::engine::spellbench_pending_activation_announcement(state, actor)
        .map_err(RlContractError)?
    else {
        return Ok(None);
    };
    // Exact pending-activation validation permits incomplete target prefixes.
    // Only the announcing actor may inspect a hand ability before disclosure.
    let public = stack_item_public_v2_from_frozen(state, actor, state.stack.len() as u32, &item)?;
    Ok(Some((item.v4.stack_item_id.0.to_string(), public)))
}

/// The ordinary V2 stack-item projection (every successor family off, as the
/// pinned Pauper observation projects it) from the item's frozen source and
/// target contracts, without the completed stack-item validator. Callers
/// either validated the completed item or ran the announcement's own prefix
/// validator.
pub(crate) fn stack_item_public_v2_from_frozen(
    state: &GameState,
    acting_player: PlayerId,
    stack_index: u32,
    item: &StackItem,
) -> Result<StackItemPublicV2> {
    if (item.kind == StackItemKind::Spell) != item.v4.cast_method.is_some() {
        return Err(RlContractError(
            "spell stack items require a cast method and abilities must not carry one".to_string(),
        ));
    }
    let targets = frozen_stack_target_refs(state, item)?;
    let counter_distribution =
        public_counter_distribution(item.inline_effect.as_ref(), targets.clone());
    Ok(StackItemPublicV2 {
        stack_index,
        source: frozen_stack_source_ref(state, item)?,
        controller: item.controller.into(),
        targets,
        stack_item_kind: item.kind.into(),
        is_copy: item.is_copy,
        is_flashback: item.is_flashback,
        mode_chosen: item.mode_chosen,
        madness_offer: item.madness_offer,
        kicked: item.kicked,
        thornscape_kickers_v1: public_thornscape_kickers_v1(item),
        cast_method: item.v4.cast_method,
        face_index: item.v4.face_index,
        x_value: item.v4.x_value,
        paid_cost_refs: stack_paid_cost_card_refs(state, item, acting_player)?,
        granted_ability: public_granted_ability(item.v4.cauldron_grant),
        counter_transfer: public_counter_transfer(
            state,
            item.inline_effect.as_ref(),
            item.v4.ability_source_contract,
        ),
        counter_distribution,
    })
}

#[allow(clippy::too_many_arguments)]
fn stack_item_public_conqueror_v49_fake_v50(
    state: &GameState,
    acting_player: PlayerId,
    stack_index: u32,
    item: &StackItem,
    accept_fishing: bool,
    accepted_sources: HistoricalSourcesV47,
    accepted_roots: (bool, bool),
    accept_fake: bool,
    prepared_scope: Option<CommonProjectionScopeV42>,
    conqueror_proof: Option<&crate::conqueror_public_v49::ValidatedStateV49<'_>>,
) -> Result<StackItemPublicV2> {
    if let Some(proof) = conqueror_proof {
        proof.require_state(state)?;
    }

    let (accept_divine, accept_conqueror) = accepted_roots;
    if (item.kind == StackItemKind::Spell) != item.v4.cast_method.is_some() {
        return Err(RlContractError(
            "spell stack items require a cast method and abilities must not carry one".to_string(),
        ));
    }
    let panda_target = if accepted_sources.3 {
        if matches!(
            prepared_scope,
            Some(
                CommonProjectionScopeV42::NextFiveV59
                    | CommonProjectionScopeV42::TinybonesV72
                    | CommonProjectionScopeV42::LilianaV73
                    | CommonProjectionScopeV42::ChandraV74
                    | CommonProjectionScopeV42::KaitoV75
            )
        ) {
            crate::panda_public_v47::original_target_reference_for_next_five(state, item)?
        } else {
            crate::panda_public_v47::original_target_reference(state, item)?
        }
    } else {
        None
    };
    let targets = if let Some(object) = panda_target {
        vec![TargetRefV1::Object { object }]
    } else if accept_divine
        && item.v4.source_contract.is_some_and(|source| {
            CARD_DEFS
                .get(usize::from(source.card_def))
                .is_some_and(|def| {
                    def.target_spec == crate::card_def::TargetSpec::KickerControlledCreatures
                })
        })
    {
        crate::divine_public_v44::finalized_target_refs_v44(state, item)?
    } else if accepted_sources.1 {
        match crate::faebloom_public_v43::original_target_reference(state, item)? {
            Some(object) => vec![TargetRefV1::Object { object }],
            None => stack_target_refs(state, item)?,
        }
    } else {
        stack_target_refs(state, item)?
    };
    // Reuse the authenticated announced targets. Rebuilding generic targets
    // would incorrectly consult a newer hidden incarnation even when this
    // stack root has no counter distribution.
    let counter_distribution =
        public_counter_distribution(item.inline_effect.as_ref(), targets.clone());
    Ok(StackItemPublicV2 {
        stack_index,
        source: stack_source_ref_conqueror_v49_fake_v50(
            state,
            item,
            accept_fishing,
            accepted_sources,
            accept_conqueror,
            accept_fake,
            prepared_scope,
            conqueror_proof,
        )?,
        controller: item.controller.into(),
        // Announced stack targets are public historical facts. Project the
        // frozen target contract rather than rebuilding a reference from a
        // potentially later incarnation currently reusing the same arena id.
        targets,
        stack_item_kind: item.kind.into(),
        is_copy: item.is_copy,
        is_flashback: item.is_flashback,
        mode_chosen: item.mode_chosen,
        madness_offer: item.madness_offer,
        kicked: item.kicked,
        thornscape_kickers_v1: public_thornscape_kickers_v1(item),
        cast_method: item.v4.cast_method,
        face_index: item.v4.face_index,
        x_value: item.v4.x_value,
        paid_cost_refs: stack_paid_cost_card_refs(state, item, acting_player)?,
        granted_ability: public_granted_ability(item.v4.cauldron_grant),
        counter_transfer: public_counter_transfer(
            state,
            item.inline_effect.as_ref(),
            item.v4.ability_source_contract,
        ),
        counter_distribution,
    })
}

fn public_thornscape_kickers_v1(item: &StackItem) -> Option<u8> {
    let kickers = item.v4.battlemage_kickers_v1;
    (!kickers.is_empty()).then_some(kickers.0)
}

/// Selected Crystal transport: derive the resolving identity from the real
/// owned continuation and captured producer, never its newer arena printing.
pub(crate) fn crystal_resolving_source_ref(
    state: &GameState,
    item: &StackItem,
) -> Result<CardStableRefV1> {
    crate::effect::crystal_prevention_v1::validate(state).map_err(RlContractError)?;
    let pending = state.engine.pending_effect.as_ref().ok_or_else(|| {
        RlContractError("Crystal resolving source lost its genuine continuation".into())
    })?;
    if pending.resolving_item != *item {
        return Err(RlContractError(
            "Crystal resolving source differs from its owned continuation".into(),
        ));
    }
    let positions: Vec<_> = state
        .stack
        .iter()
        .enumerate()
        .filter(|(_, row)| row.v4.stack_item_id == item.v4.stack_item_id)
        .collect();
    let [(ordinal, live)] = positions.as_slice() else {
        return Err(RlContractError(
            "Crystal resolving source lost its unique live owner".into(),
        ));
    };
    if **live != *item {
        return Err(RlContractError(
            "Crystal resolving source changed its published row".into(),
        ));
    }
    crate::engine::validated_stack_item_target_spec(item, state).map_err(RlContractError)?;
    let ordinal = u32::try_from(*ordinal)
        .map_err(|_| RlContractError("Crystal stack ordinal overflow".into()))?;
    if crate::equipment_damage_source_v4::has_publication(state, item.v4.stack_item_id) {
        // This producer authenticates original publication, departure or
        // preparation and its existing hidden/copied-source refusal.
        return crate::equipment_damage_source_v4::public_sources(state)
            .map_err(RlContractError)?
            .into_iter()
            .find(|row| row.stack_ordinal == ordinal)
            .map(|row| row.source)
            .ok_or_else(|| RlContractError("Crystal grant lost original public source".into()));
    }
    if crate::gorehorn_damage_v1::has_publication(state, item.v4.stack_item_id) {
        let row = crate::gorehorn_damage_v1::public_sources(state)
            .map_err(RlContractError)?
            .into_iter()
            .find(|row| row.stack_ordinal == ordinal)
            .ok_or_else(|| RlContractError("Crystal Raid lost original public source".into()))?;
        let captured = state
            .engine
            .event_history
            .scan_for_v1(&[EventKindV1::GorehornPublishedV1])
            .iter()
            .find_map(|event| match event {
                crate::event::CommittedEvent::GorehornPublishedV1 { publication }
                    if publication.item.v4.stack_item_id == item.v4.stack_item_id =>
                {
                    publication.item.v4.ability_source_contract
                }
                _ => None,
            })
            .ok_or_else(|| {
                RlContractError("Crystal Raid publication lost captured source".into())
            })?;
        if captured.source != item.source
            || captured.card_def != row.printed_card_db_id
            || PlayerSeatV1::from(captured.controller) != row.ability_controller
        {
            return Err(RlContractError(
                "Crystal Raid source differs from authenticated publication".into(),
            ));
        }
        return Ok(CardStableRefV1 {
            arena_id: captured.source.0,
            card_db_id: captured.card_def,
            owner: captured.owner.into(),
            controller: captured.controller.into(),
            zone: captured.zone,
            zone_change_count: captured.zone_change_count,
        });
    }
    crate::source_power_activation_v1::validate_item(state, item).map_err(RlContractError)?;
    let (source, card_def, owner, controller, zone, zone_change_count) = match item.kind {
        StackItemKind::Spell => {
            let s = item
                .v4
                .source_contract
                .ok_or_else(|| RlContractError("Crystal spell lost captured source".into()))?;
            (
                s.source,
                s.card_def,
                s.owner,
                s.controller,
                s.zone,
                s.zone_change_count,
            )
        }
        StackItemKind::ActivatedAbility | StackItemKind::TriggeredAbility => {
            let s = item
                .v4
                .ability_source_contract
                .ok_or_else(|| RlContractError("Crystal ability lost captured source".into()))?;
            crate::engine::validate_historical_ability_source_contract(state, s)
                .map_err(RlContractError)?;
            // Fixed/source-power validators above authenticate real payment
            // and captured facts while the printed source may be elsewhere.
            (
                s.source,
                s.card_def,
                s.owner,
                s.controller,
                s.zone,
                s.zone_change_count,
            )
        }
        StackItemKind::MadnessOffer => {
            return Err(RlContractError(
                "Madness is not a Crystal resolving program".into(),
            ))
        }
    };
    if source != item.source {
        return Err(RlContractError(
            "Crystal captured source changed arena identity".into(),
        ));
    }
    // Keep the predecessor copied-source boundary. This is refusal only:
    // the current object's definition never supplies the emitted identity.
    if state
        .objects
        .try_get(source)
        .is_none_or(|live| live.card_def != card_def || live.owner != owner)
    {
        return Err(RlContractError(
            "Crystal copied source needs separate historical transport".into(),
        ));
    }
    Ok(CardStableRefV1 {
        arena_id: source.0,
        card_db_id: card_def,
        owner: owner.into(),
        controller: controller.into(),
        zone,
        zone_change_count,
    })
}
pub(crate) fn akroma_crystal_resolving_source_ref_v40(
    state: &GameState,
    item: &StackItem,
) -> Result<CardStableRefV1> {
    akroma_crystal_resolving_source_ref_inner_v50(state, item, false)
}
pub(crate) fn akroma_crystal_resolving_source_ref_fake_scoped_v50(
    state: &GameState,
    item: &StackItem,
    accept_fake: bool,
) -> Result<CardStableRefV1> {
    if !accept_fake {
        return akroma_crystal_resolving_source_ref_v40(state, item);
    }
    akroma_crystal_resolving_source_ref_inner_v50(state, item, true)
}
fn akroma_crystal_resolving_source_ref_inner_v50(
    state: &GameState,
    item: &StackItem,
    accept_fake: bool,
) -> Result<CardStableRefV1> {
    if accept_fake {
        crate::fake_your_own_death_v50::public_v50::capture(state)?;
    }
    if !matches!(
        item.inline_effect.as_ref(),
        Some(crate::effect::EffectOp::StandardV1(
            crate::standard_cards_v1::StandardOpV1::SourceLastPowerDamageV1
        ))
    ) {
        return crystal_resolving_source_ref(state, item);
    }
    let pending = state.engine.pending_effect.as_ref().ok_or_else(|| {
        RlContractError("V40 historical Crystal source lacks genuine pending owner".into())
    })?;
    if pending.resolving_item != *item {
        return Err(RlContractError(
            "V40 historical Crystal source changed its pending owner".into(),
        ));
    }
    crate::effect::crystal_prevention_v1::validate(state).map_err(RlContractError)?;
    crate::source_power_activation_v1::validate_state(state).map_err(RlContractError)?;
    if accept_fake {
        akroma_historical_source_ref_fake_scoped_v50(state, item, true)
    } else {
        akroma_historical_source_ref_v40(state, item)
    }
}
pub(crate) fn akroma_historical_source_ref_v40(
    state: &GameState,
    item: &StackItem,
) -> Result<CardStableRefV1> {
    akroma_historical_source_ref_fake_scoped_v50(state, item, false)
}
fn akroma_historical_source_ref_fake_scoped_v50(
    state: &GameState,
    item: &StackItem,
    accept_fake: bool,
) -> Result<CardStableRefV1> {
    if accept_fake {
        crate::fake_your_own_death_v50::public_v50::capture(state)?;
    }
    if let Some(source) =
        crate::ajani_full_v42::lifecycle::historical_source(state, item).map_err(RlContractError)?
    {
        return Ok(source);
    }

    let live = state
        .stack
        .iter()
        .filter(|row| row.v4.stack_item_id == item.v4.stack_item_id)
        .collect::<Vec<_>>();
    if !matches!(live.as_slice(), [row] if *row == item) {
        return Err(RlContractError(
            "V40 historical source requires its genuine complete live row".into(),
        ));
    }
    if accept_fake {
        stack_source_ref_conqueror_v49_fake_v50(
            state,
            item,
            true,
            (true, false, false, false),
            false,
            true,
            None,
            None,
        )
    } else {
        stack_source_ref_union_v40(state, item, true, (true, false, false, false))
    }
}

/// Select each genuine source family independently; no transport rewrites another family's rows.
fn stack_source_ref_union_v40(
    state: &GameState,
    item: &StackItem,
    accept_fishing: bool,
    accepted_sources: HistoricalSourcesV47,
) -> Result<CardStableRefV1> {
    stack_source_ref_conqueror_v49(state, item, accept_fishing, accepted_sources, false)
}

fn stack_source_ref_conqueror_v49(
    state: &GameState,
    item: &StackItem,
    accept_fishing: bool,
    accepted_sources: HistoricalSourcesV47,
    accept_conqueror: bool,
) -> Result<CardStableRefV1> {
    stack_source_ref_conqueror_v49_fake_v50(
        state,
        item,
        accept_fishing,
        accepted_sources,
        accept_conqueror,
        false,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn stack_source_ref_conqueror_v49_fake_v50(
    state: &GameState,
    item: &StackItem,
    accept_fishing: bool,
    accepted_sources: HistoricalSourcesV47,
    accept_conqueror: bool,
    accept_fake: bool,
    prepared_scope: Option<CommonProjectionScopeV42>,
    conqueror_proof: Option<&crate::conqueror_public_v49::ValidatedStateV49<'_>>,
) -> Result<CardStableRefV1> {
    if let Some(proof) = conqueror_proof {
        proof.require_state(state)?;
    }

    let prepared_source = match prepared_scope {
        Some(CommonProjectionScopeV42::NextFiveV59) => {
            crate::next_five_observation_v59::stack_source_reference(state, item)?
        }
        Some(CommonProjectionScopeV42::CallV62) => {
            crate::call_observation_v62::stack_source_reference(state, item)?
        }
        Some(CommonProjectionScopeV42::MuldrothaV71) => {
            crate::muldrotha_observation_v71::stack_source_reference(state, item)?
        }
        Some(CommonProjectionScopeV42::TinybonesV72) => {
            crate::tinybones_observation_v72::stack_source_reference(state, item)?
        }
        Some(CommonProjectionScopeV42::LilianaV73) => {
            crate::liliana_observation_v73::stack_source_reference(state, item)?
        }
        Some(CommonProjectionScopeV42::ChandraV74) => {
            crate::chandra_observation_v74::stack_source_reference(state, item)?
        }
        Some(CommonProjectionScopeV42::KaitoV75) => {
            crate::kaito_observation_v75::stack_source_reference(state, item)?
        }
        Some(CommonProjectionScopeV42::VivienV70) => {
            crate::vivien_observation_v70::stack_source_reference(state, item)?
        }
        Some(CommonProjectionScopeV42::GenesisWaveV69) => {
            crate::genesis_wave_observation_v69::stack_source_reference(state, item)?
        }
        Some(CommonProjectionScopeV42::EndTurnV68) => {
            crate::end_turn_observation_v68::stack_source_reference(state, item)?
        }
        Some(CommonProjectionScopeV42::GraveyardReturnV61) => {
            crate::graveyard_return_observation_v61::stack_source_reference(state, item)?
        }
        Some(CommonProjectionScopeV42::PreparedV57) => {
            crate::prepared_observation_v57::stack_source_reference(state, item)?
        }
        _ => None,
    };
    if let Some(source) = prepared_source {
        return Ok(source);
    }
    if accept_fake {
        crate::fake_your_own_death_v50::public_v50::capture(state)?;
    } else {
        crate::fake_your_own_death_v50::public_v50::require_legacy_visible(state, None)?;
    }
    if accept_fake {
        if let Some(source) =
            crate::fake_your_own_death_v50::public_v50::stack_source_reference(state, item)?
        {
            return Ok(source);
        }
    }
    if accept_conqueror {
        let source = if let Some(proof) = conqueror_proof {
            proof.stack_source_reference(state, item)?
        } else {
            if matches!(
                prepared_scope,
                Some(
                    CommonProjectionScopeV42::NextFiveV59
                        | CommonProjectionScopeV42::TinybonesV72
                        | CommonProjectionScopeV42::LilianaV73
                        | CommonProjectionScopeV42::ChandraV74
                        | CommonProjectionScopeV42::KaitoV75
                )
            ) {
                crate::conqueror_public_v49::stack_source_reference_for_next_five(state, item)?
            } else {
                crate::conqueror_public_v49::stack_source_reference(state, item)?
            }
        };
        if let Some(source) = source {
            return Ok(source);
        }
    }
    let (accept_akroma, accept_faebloom, accept_hunter, accept_panda) = accepted_sources;
    if accept_panda {
        if let Some(source) = if matches!(
            prepared_scope,
            Some(
                CommonProjectionScopeV42::NextFiveV59
                    | CommonProjectionScopeV42::TinybonesV72
                    | CommonProjectionScopeV42::LilianaV73
                    | CommonProjectionScopeV42::ChandraV74
                    | CommonProjectionScopeV42::KaitoV75
            )
        ) {
            crate::panda_public_v47::stack_source_reference_for_next_five(state, item)?
        } else {
            crate::panda_public_v47::stack_source_reference(state, item)?
        } {
            return Ok(source);
        }
    }
    if accept_hunter {
        if let Some(source) =
            crate::high_society_hunter_public_v45::stack_source_reference(state, item)?
        {
            return Ok(source);
        }
    }
    if accept_faebloom {
        if let Some(source) = crate::faebloom_public_v43::stack_source_reference(state, item)? {
            return Ok(source);
        }
    }
    if accept_akroma
        && matches!(
            item.inline_effect.as_ref(),
            Some(crate::effect::EffectOp::StandardV1(
                crate::standard_cards_v1::StandardOpV1::SourceLastPowerDamageV1
            ))
        )
    {
        let live = state
            .stack
            .iter()
            .filter(|row| row.v4.stack_item_id == item.v4.stack_item_id)
            .collect::<Vec<_>>();
        if !matches!(live.as_slice(), [row] if *row == item) {
            return Err(RlContractError(
                "V40 captured Heartfire source requires its genuine complete live row".into(),
            ));
        }
        return heartfire_history_v1::captured_source_ref(state, item);
    }
    stack_source_ref_common_fishing_v39(state, item, accept_fishing)
}
fn stack_source_ref_common_fishing_v39(
    state: &GameState,
    item: &StackItem,
    accept_fishing: bool,
) -> Result<CardStableRefV1> {
    if accept_fishing {
        if let Some((source, face_down)) =
            crate::fishing_pole_v39::lifecycle::public_stack_source(state, item)
                .map_err(RlContractError)?
        {
            crate::engine::validated_stack_item_target_spec(item, state)
                .map_err(RlContractError)?;
            let card_db_id = match face_down {
                Some(disguised) => crate::card_def::card_id_by_name(if disguised {
                    "Face-down creature"
                } else {
                    "Face-down card"
                })
                .ok_or_else(|| {
                    RlContractError(
                        "Fishing historical hidden host requires its neutral sentinel".into(),
                    )
                })?,
                None => source.card_def,
            };
            return Ok(CardStableRefV1 {
                arena_id: source.source.0,
                card_db_id,
                owner: source.owner.into(),
                controller: source.controller.into(),
                zone: source.zone,
                zone_change_count: source.zone_change_count,
            });
        }
    }
    stack_source_ref(state, item)
}
fn stack_source_ref(state: &GameState, item: &StackItem) -> Result<CardStableRefV1> {
    crate::engine::validated_stack_item_target_spec(item, state)
        .map_err(|error| RlContractError(format!("invalid stack source metadata: {error}")))?;
    frozen_stack_source_ref(state, item)
}

pub(crate) fn public_pending_opponent_hand_source_v2(
    state: &GameState,
    actor: PlayerId,
) -> Result<Option<CardStableRefV1>> {
    if !state.hand_knowledge_by_name_v2 {
        return Ok(None);
    }
    let Some(pending) = &state.engine.pending_effect else {
        return Ok(None);
    };
    let item = &pending.resolving_item;
    if item
        .v4
        .ability_source_contract
        .is_some_and(|source| source.owner != actor && source.zone == Zone::Hand)
    {
        return stack_source_ref(state, item).map(Some);
    }
    Ok(None)
}

/// These two native draw producers carry public historical source contracts.
/// Read the authenticated contract, never a returned card's current hidden zone.
fn owned_draw_pending_source_ref(
    state: &GameState,
    pending: &crate::trigger::PendingTrigger,
) -> Result<Option<CardStableRefV1>> {
    use crate::eternal_cards_v1::owned_draws_v1::{denial, portent, standstill};
    if portent::bound(&pending.effect).is_none()
        && standstill::bound(&pending.effect).is_none()
        && denial::bound(&pending.effect).is_none()
    {
        return Ok(None);
    }
    crate::engine::validate_pending_trigger_identity(state, pending).map_err(RlContractError)?;
    if state
        .engine
        .pending_triggers
        .iter()
        .chain(
            state
                .pending_legend_rule_v1
                .iter()
                .flat_map(|legend| legend.waiting_triggers()),
        )
        .chain(dredge_waiting_triggers(state))
        .filter(|row| *row == pending)
        .count()
        != 1
    {
        return Err(RlContractError(
            "owned draw pending source lacks one native queue row".into(),
        ));
    }
    let (source, card_def, owner, controller, zone, generation) = if portent::bound(&pending.effect)
        .is_some()
    {
        let source = portent::pending_source(state, &pending.effect).map_err(RlContractError)?;
        (
            source.source,
            source.card_def,
            source.owner,
            source.controller,
            source.zone,
            source.zone_change_count,
        )
    } else if denial::bound(&pending.effect).is_some() {
        let source = denial::pending_source(state, &pending.effect).map_err(RlContractError)?;
        (
            source.source,
            source.card_def,
            source.owner,
            source.controller,
            source.zone,
            source.zone_change_count,
        )
    } else {
        let source = standstill::pending_source(state, &pending.effect).map_err(RlContractError)?;
        (
            source.source,
            source.card_def,
            source.owner,
            source.controller,
            source.zone,
            source.zone_change_count,
        )
    };
    Ok(Some(CardStableRefV1 {
        arena_id: source.0,
        card_db_id: card_def,
        owner: owner.into(),
        controller: controller.into(),
        zone,
        zone_change_count: generation,
    }))
}

pub(crate) fn dredge_waiting_triggers(
    state: &GameState,
) -> std::slice::Iter<'_, crate::trigger::PendingTrigger> {
    #[cfg(feature = "eternal-fixtures")]
    {
        crate::eternal_vintage_e7b_v1::dredge::waiting_triggers(state).iter()
    }
    #[cfg(not(feature = "eternal-fixtures"))]
    {
        let _ = state;
        [].iter()
    }
}

fn frozen_stack_source_ref(state: &GameState, item: &StackItem) -> Result<CardStableRefV1> {
    let (card_def, owner, controller, zone, zone_change_count) = match item.kind {
        StackItemKind::Spell => return card_ref(state, item.source),
        StackItemKind::TriggeredAbility if item.v4.source_contract.is_some() => {
            let contract = item.v4.source_contract.ok_or_else(|| {
                RlContractError("spell-sourced trigger lost its frozen producer".to_string())
            })?;
            (
                contract.card_def,
                contract.owner,
                contract.controller,
                contract.zone,
                contract.zone_change_count,
            )
        }
        StackItemKind::ActivatedAbility | StackItemKind::TriggeredAbility => {
            let contract = item.v4.ability_source_contract.ok_or_else(|| {
                RlContractError("ability stack source lost its frozen incarnation".to_string())
            })?;
            (
                contract.card_def,
                contract.owner,
                contract.controller,
                contract.zone,
                contract.zone_change_count,
            )
        }
        StackItemKind::MadnessOffer => {
            let contract = item.v4.madness_source_contract.ok_or_else(|| {
                RlContractError("Madness offer lost its frozen source incarnation".to_string())
            })?;
            (
                contract.card_def,
                contract.owner,
                contract.controller,
                contract.zone,
                contract.zone_change_count,
            )
        }
    };
    let historical = state.objects.try_get(item.source).ok_or_else(|| {
        RlContractError("ability stack source references an unknown arena object".to_string())
    })?;
    // A copy that left the battlefield (Phyrexian Metamorph) is its own
    // card again; its copied definition stays recorded for the incarnation.
    let same_card = historical.card_def == card_def
        || (cfg!(feature = "eternal-fixtures")
            && crate::standard_cards_v1::had_card_def(
                state,
                item.source,
                zone_change_count,
                card_def,
            ));
    let sampled_face = item.v4.ability_source_contract.and_then(|contract| {
        state
            .sampled_history_v1
            .ability_source_face(state, item, contract)
    });
    if (!same_card && sampled_face.is_none()) || historical.owner != owner {
        return Err(RlContractError(
            "ability stack source changed stable arena identity".to_string(),
        ));
    }
    Ok(CardStableRefV1 {
        arena_id: item.source.0,
        card_db_id: sampled_face
            .unwrap_or_else(|| projected_card_def(state, item.source, zone_change_count)),
        owner: owner.into(),
        controller: controller.into(),
        zone,
        zone_change_count,
    })
}

fn stack_target_refs(state: &GameState, item: &StackItem) -> Result<Vec<TargetRefV1>> {
    crate::engine::validated_stack_item_target_spec(item, state)
        .map_err(|error| RlContractError(format!("invalid stack target metadata: {error}")))?;
    frozen_stack_target_refs(state, item)
}

pub(crate) fn frozen_stack_target_refs(
    state: &GameState,
    item: &StackItem,
) -> Result<Vec<TargetRefV1>> {
    if crate::effect::thousand_year_storm_v1::owns_snapshot(state, item) {
        return crate::effect::thousand_year_storm_v1::targets::public_refs(state, item)
            .map_err(RlContractError);
    }
    if item.targets.len() != item.v4.target_contracts.len() {
        return Err(RlContractError(
            "stack target vector/contract length mismatch".to_string(),
        ));
    }
    item.targets
        .iter()
        .copied()
        .zip(item.v4.target_contracts.iter().copied())
        .enumerate()
        .map(|(slot, (target, contract))| {
            if contract.target() != target {
                return Err(RlContractError(
                    "stack target vector/contract identity mismatch".to_string(),
                ));
            }
            Ok(match contract {
                contract @ crate::state::StackTargetContractV4::StackItem { .. } => {
                    stack_item_target_ref_from_contract(state, contract)?
                }
                crate::state::StackTargetContractV4::Player(player) => TargetRefV1::Player {
                    player: player.into(),
                },
                crate::state::StackTargetContractV4::Object {
                    object,
                    card_def,
                    owner,
                    controller,
                    zone,
                    zone_change_count,
                    ..
                } => {
                    if usize::from(card_def) >= crate::card_def::CARD_DEFS.len() {
                        return Err(RlContractError(
                            "stack target contract references an unknown card definition"
                                .to_string(),
                        ));
                    }
                    let historical = state.objects.try_get(object).ok_or_else(|| {
                        RlContractError(
                            "stack target contract references an unknown arena object".to_string(),
                        )
                    })?;
                    let sampled_face =
                        crate::sampled_history_v1::object_target_face(state, item, slot, contract);
                    let same_card = historical.card_def == card_def
                        || sampled_face.is_some()
                        || (cfg!(feature = "eternal-fixtures")
                            && crate::standard_cards_v1::had_card_def(
                                state,
                                object,
                                zone_change_count,
                                card_def,
                            ));
                    if !same_card || historical.owner != owner {
                        return Err(RlContractError(
                            "stack target contract changed stable arena identity".to_string(),
                        ));
                    }
                    TargetRefV1::Object {
                        object: CardStableRefV1 {
                            arena_id: object.0,
                            card_db_id: sampled_face.unwrap_or_else(|| {
                                projected_card_def(state, object, zone_change_count)
                            }),
                            owner: owner.into(),
                            controller: controller.into(),
                            zone,
                            zone_change_count,
                        },
                    }
                }
            })
        })
        .collect()
}

pub(crate) fn target_ref(state: &GameState, target: Target) -> Result<TargetRefV1> {
    match target {
        Target::StackItem(id) => stack_item_target_ref(state, id),
        Target::Player(player) => Ok(TargetRefV1::Player {
            player: player.into(),
        }),
        Target::Object(object) => Ok(TargetRefV1::Object {
            object: card_ref(state, object)?,
        }),
    }
}

fn visible_projection_hash(observation: &ObservationV1) -> Result<u64> {
    #[derive(Serialize)]
    struct ObservationHashInput<'a> {
        schema_version: u32,
        kernel_version: &'a str,
        surface_version: u32,
        card_db_hash: u64,
        acting_player: PlayerSeatV1,
        step_index: u64,
        projection: &'a PublicObservationProjectionV1,
        own_hand: &'a [CardPrivateV1],
    }

    stable_hash_json(&ObservationHashInput {
        schema_version: observation.schema_version,
        kernel_version: &observation.kernel_version,
        surface_version: observation.surface_version,
        card_db_hash: observation.card_db_hash,
        acting_player: observation.acting_player,
        step_index: observation.step_index,
        projection: &observation.projection,
        own_hand: &observation.own_hand,
    })
}

fn visible_projection_hash_v2(observation: &ObservationV2) -> Result<u64> {
    #[cfg(test)]
    TEST_VISIBLE_PROJECTION_HASH_V2_CALLS.with(|calls| calls.set(calls.get().saturating_add(1)));

    #[derive(Serialize)]
    struct ObservationHashInput<'a> {
        schema_version: u32,
        kernel_version: &'a str,
        surface_version: u32,
        card_db_hash: u64,
        acting_player: PlayerSeatV1,
        step_index: u64,
        projection: &'a PublicObservationProjectionV2,
        own_hand: &'a [CardPrivateV1],
        known_library_cards: &'a [Vec<KnownLibraryCardV4>; 2],
        known_hand_cards: &'a [Vec<CardPrivateV1>; 2],
        #[serde(skip_serializing_if = "Vec::is_empty")]
        known_face_down_cards: &'a Vec<FaceDownCardKnowledgeV1>,
    }

    stable_hash_json(&ObservationHashInput {
        schema_version: observation.schema_version,
        kernel_version: &observation.kernel_version,
        surface_version: observation.surface_version,
        card_db_hash: observation.card_db_hash,
        acting_player: observation.acting_player,
        step_index: observation.step_index,
        projection: &observation.projection,
        own_hand: &observation.own_hand,
        known_library_cards: &observation.known_library_cards,
        known_hand_cards: &observation.known_hand_cards,
        known_face_down_cards: &observation.known_face_down_cards,
    })
}

fn visible_projection_hash_v5(observation: &ObservationV5) -> Result<u64> {
    #[cfg(test)]
    TEST_VISIBLE_PROJECTION_HASH_V5_CALLS.with(|calls| calls.set(calls.get().saturating_add(1)));

    #[derive(Serialize)]
    struct ObservationHashInput<'a> {
        schema_version: u32,
        kernel_version: &'a str,
        surface_version: u32,
        policy_surface_version: u32,
        card_db_hash: u64,
        acting_player: PlayerSeatV1,
        step_index: u64,
        physical_decision_id: u64,
        substep_index: u32,
        substep_count: u32,
        projection: &'a PublicObservationProjectionV5,
        own_hand: &'a [CardPrivateV1],
        known_library_cards: &'a [Vec<KnownLibraryCardV4>; 2],
        known_hand_cards: &'a [Vec<CardPrivateV1>; 2],
        #[serde(skip_serializing_if = "Vec::is_empty")]
        known_face_down_cards: &'a Vec<FaceDownCardKnowledgeV1>,
    }

    stable_hash_json(&ObservationHashInput {
        schema_version: observation.schema_version,
        kernel_version: &observation.kernel_version,
        surface_version: observation.surface_version,
        policy_surface_version: observation.policy_surface_version,
        card_db_hash: observation.card_db_hash,
        acting_player: observation.acting_player,
        step_index: observation.step_index,
        physical_decision_id: observation.physical_decision_id,
        substep_index: observation.substep_index,
        substep_count: observation.substep_count,
        projection: &observation.projection,
        own_hand: &observation.own_hand,
        known_library_cards: &observation.known_library_cards,
        known_hand_cards: &observation.known_hand_cards,
        known_face_down_cards: &observation.known_face_down_cards,
    })
}

pub(crate) fn for_each_mana_action(
    state: &GameState,
    player: PlayerId,
    actor: PlayerSeatV1,
    source: ObjectId,
    mut emit: impl FnMut(ActionSemanticV1, Action) -> Result<()>,
) -> Result<()> {
    let mut choices = engine::available_mana_ability_choices(player, source, state);
    let single_choice = choices.len() == 1;
    if let Some(candidates) = engine::two_object_mana_cost_candidates(state, player, source) {
        let pair_choices = engine::two_object_mana_cost_choices(state, player, source);
        for &choice in pair_choices.as_slice() {
            for (index, &first) in candidates.iter().enumerate() {
                for &second in &candidates[index + 1..] {
                    emit(
                        ActionSemanticV1::ActivateManaAbilityWithTwoCostTargetsV1 {
                            actor,
                            source: card_ref(state, source)?,
                            mana_choice: choice,
                            cost_targets: [card_ref(state, first)?, card_ref(state, second)?],
                        },
                        Action::ActivateManaAbilityWithTwoCostTargetsV1(
                            source,
                            choice,
                            [first, second],
                        ),
                    )?;
                }
            }
        }
        let granted = engine::granted_tap_mana_choices(state, source);
        choices.retain(|color| granted.contains(color));
    }
    for &choice in &choices {
        let cost_targets =
            engine::mana_ability_cost_targets_for_choice(player, source, choice, state);
        if cost_targets.is_empty() {
            emit(
                ActionSemanticV1::ActivateManaAbility {
                    actor,
                    source: card_ref(state, source)?,
                    mana_choice: Some(choice),
                    cost_target: None,
                },
                if single_choice {
                    Action::ActivateManaAbility(source)
                } else {
                    Action::ActivateManaAbilityChoice(source, choice)
                },
            )?;
        } else {
            for cost_target in cost_targets {
                emit(
                    ActionSemanticV1::ActivateManaAbility {
                        actor,
                        source: card_ref(state, source)?,
                        mana_choice: Some(choice),
                        cost_target: Some(card_ref(state, cost_target)?),
                    },
                    Action::ActivateManaAbilityWithCostTarget(source, choice, cost_target),
                )?;
            }
        }
    }
    Ok(())
}

fn push_action(
    out: &mut Vec<CoreSurfaceActionCandidateV1>,
    semantic: ActionSemanticV1,
    surface_action: SurfaceAction,
) -> Result<()> {
    out.push(CoreSurfaceActionCandidateV1 {
        semantic,
        surface_action,
    });
    Ok(())
}

fn ensure_unique_action_ids(actions: &[LegalActionCandidateV1]) -> Result<()> {
    let mut seen = BTreeSet::new();
    for action in actions {
        if !seen.insert(action.record.stable_id.clone()) {
            return Err(RlContractError(format!(
                "duplicate stable legal action id within one decision: {}",
                action.record.stable_id
            )));
        }
    }
    Ok(())
}

fn ensure_unique_policy_action_ids(actions: &[PolicyLegalActionCandidateV5]) -> Result<()> {
    let mut seen = BTreeSet::new();
    for action in actions {
        if !seen.insert(action.record.stable_id.clone()) {
            return Err(RlContractError(format!(
                "duplicate stable legal action id within one policy decision: {}",
                action.record.stable_id
            )));
        }
    }
    Ok(())
}

fn subsets(ids: &[ObjectId]) -> Result<Vec<Vec<ObjectId>>> {
    if ids.len() > MAX_SUBSET_OBJECTS {
        return Err(RlContractError(format!(
            "legal subset decision has {} candidates, exceeding fail-closed cap {MAX_SUBSET_OBJECTS}",
            ids.len()
        )));
    }
    let count = 1usize << ids.len();
    let mut out = Vec::with_capacity(count);
    for mask in 0..count {
        let mut picked = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            if (mask & (1usize << i)) != 0 {
                picked.push(id);
            }
        }
        out.push(picked);
    }
    Ok(out)
}

fn permutations(n: usize) -> Result<Vec<Vec<usize>>> {
    if n > MAX_TRIGGER_ORDER_OBJECTS {
        return Err(RlContractError(format!(
            "trigger order decision has {n} pending triggers, exceeding fail-closed cap {MAX_TRIGGER_ORDER_OBJECTS}"
        )));
    }
    let mut current: Vec<usize> = (0..n).collect();
    let mut out = Vec::new();
    permute_from(0, &mut current, &mut out);
    Ok(out)
}

fn permute_from(start: usize, current: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
    if start == current.len() {
        out.push(current.clone());
        return;
    }
    for i in start..current.len() {
        current.swap(start, i);
        permute_from(start + 1, current, out);
        current.swap(start, i);
    }
}

fn rng_below(rng: &mut SplitMix64, n: usize) -> usize {
    debug_assert!(n > 0);
    (rng.next_u64() % n as u64) as usize
}

pub(crate) fn stable_hash_json<T: Serialize>(value: &T) -> Result<u64> {
    let mut writer = Fnv1a64Writer::new();
    serde_json::to_writer(&mut writer, value)?;
    Ok(writer.finish())
}

#[cfg(test)]
thread_local! {
    static TEST_VISIBLE_PROJECTION_HASH_V2_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TEST_VISIBLE_PROJECTION_HASH_V5_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TEST_POLICY_V5_OBSERVATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TEST_POLICY_V5_STABLE_ACTIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_test_policy_v5_materialization_calls() {
    TEST_POLICY_V5_OBSERVATIONS.with(|calls| calls.set(0));
    TEST_POLICY_V5_STABLE_ACTIONS.with(|calls| calls.set(0));
}

#[cfg(test)]
pub(crate) fn test_policy_v5_materialization_calls() -> (u64, u64) {
    (
        TEST_POLICY_V5_OBSERVATIONS.with(std::cell::Cell::get),
        TEST_POLICY_V5_STABLE_ACTIONS.with(std::cell::Cell::get),
    )
}

#[cfg(test)]
pub(crate) fn reset_test_visible_projection_hash_calls() {
    TEST_VISIBLE_PROJECTION_HASH_V2_CALLS.with(|calls| calls.set(0));
    TEST_VISIBLE_PROJECTION_HASH_V5_CALLS.with(|calls| calls.set(0));
}

#[cfg(test)]
pub(crate) fn test_visible_projection_hash_calls() -> (u64, u64) {
    (
        TEST_VISIBLE_PROJECTION_HASH_V2_CALLS.with(std::cell::Cell::get),
        TEST_VISIBLE_PROJECTION_HASH_V5_CALLS.with(std::cell::Cell::get),
    )
}

struct Fnv1a64Writer(u64);

impl Fnv1a64Writer {
    const fn new() -> Self {
        Self(0xcbf29ce484222325)
    }

    const fn finish(self) -> u64 {
        self.0
    }
}

impl Write for Fnv1a64Writer {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = fnv1a64_continue(self.0, bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a64_continue(0xcbf29ce484222325, bytes)
}

fn fnv1a64_continue(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn write_jsonl_atomic<T: Serialize>(path: &Path, records: &[T]) -> Result<()> {
    write_atomic(path, |writer| {
        for record in records {
            serde_json::to_writer(&mut *writer, record)?;
            writer.write_all(b"\n")?;
        }
        Ok(())
    })
}

fn write_json_pretty_atomic(path: &Path, manifest: &RunManifestV1) -> Result<()> {
    write_atomic(path, |writer| {
        serde_json::to_writer_pretty(&mut *writer, manifest)?;
        writer.write_all(b"\n")?;
        Ok(())
    })
}

fn write_atomic(
    path: &Path,
    write_fn: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    let tmp = tmp_path(path);
    if tmp.exists() {
        fs::remove_file(&tmp)?;
    }
    {
        let file = File::create(&tmp)?;
        let mut writer = BufWriter::new(file);
        write_fn(&mut writer)?;
        writer.flush()?;
    }
    if path.exists() {
        fs::remove_file(path)?;
    }
    fs::rename(tmp, path)?;
    Ok(())
}

fn tmp_path(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    path.with_file_name(format!("{file_name}.tmp"))
}

#[allow(dead_code)]
fn _assert_game_object_is_visible_data(_: &GameObject) {}

#[cfg(test)]
mod policy_v5_artifact_tests {
    use super::*;
    use crate::card_def::card_id_by_name;
    use crate::policy_surface_v5::PolicySurfaceV5;
    use crate::state::{Counters, ObjectStateV4, Step};

    #[test]
    fn policy_v5_hashes_only_the_final_observation() {
        fn strip_flat_forbidden_fields(value: &mut serde_json::Value) {
            match value {
                serde_json::Value::Object(object) => {
                    object.remove("kernel_version");
                    object.remove("card_name");
                    object.remove("visible_projection_hash");
                    for child in object.values_mut() {
                        strip_flat_forbidden_fields(child);
                    }
                }
                serde_json::Value::Array(array) => {
                    for child in array {
                        strip_flat_forbidden_fields(child);
                    }
                }
                _ => {}
            }
        }

        let mut state = GameState::new_from_libraries(&[], &[], card_name, 77);
        let card_def = card_id_by_name("Voldaren Epicure").unwrap();
        let battlefield = state.objects.push(GameObject {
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
        state.players[0].battlefield.push(battlefield);
        let hand = state.objects.push(GameObject {
            card_def,
            name: "Voldaren Epicure".to_string(),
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
        state.players[0].hand.push(hand);
        let surface = PolicySurfaceV5::new();

        reset_test_visible_projection_hash_calls();
        let v2 = observe_v2(&state, surface.harness_surface(), PlayerId::P0, 0).unwrap();
        assert_ne!(v2.visible_projection_hash, 0);
        assert_eq!(test_visible_projection_hash_calls(), (1, 0));

        reset_test_visible_projection_hash_calls();
        let v5 = observe_policy_v5(&state, &surface, PlayerId::P0, 0, 0, 0, 1).unwrap();
        assert_ne!(v5.visible_projection_hash, 0);
        assert_eq!(test_visible_projection_hash_calls(), (0, 1));

        reset_test_visible_projection_hash_calls();
        let flat =
            observe_policy_v5_unhashed_for_flat_policy(&state, &surface, PlayerId::P0, 0, 0, 0, 1)
                .unwrap();
        assert_eq!(flat.visible_projection_hash, 0);
        assert_eq!(test_visible_projection_hash_calls(), (0, 0));
        assert_eq!(v5.kernel_version, KERNEL_VERSION);
        assert_eq!(
            v5.projection.surface.battlefield[0][0].card_name,
            "Voldaren Epicure"
        );
        assert_eq!(v5.own_hand[0].card_name, "Voldaren Epicure");
        assert!(flat.kernel_version.is_empty());
        assert!(flat.projection.surface.battlefield[0][0]
            .card_name
            .is_empty());
        assert!(flat.own_hand[0].card_name.is_empty());

        let mut full_semantics = serde_json::to_value(&v5).unwrap();
        let mut flat_semantics = serde_json::to_value(&flat).unwrap();
        strip_flat_forbidden_fields(&mut full_semantics);
        strip_flat_forbidden_fields(&mut flat_semantics);
        assert_eq!(flat_semantics, full_semantics);
    }

    #[test]
    fn streaming_stable_hash_matches_the_canonical_json_bytes() {
        let value = serde_json::json!({
            "array": [null, true, -17, "escaped\ntext"],
            "nested": {"unicode": "Black Lotus \u{1f3b4}"},
        });
        let canonical = serde_json::to_vec(&value).unwrap();
        assert_eq!(stable_hash_json(&value).unwrap(), fnv1a64(&canonical));
    }

    fn scan_records() -> Vec<PolicyEpisodeRecordV2> {
        scan_records_with_goaded_first_attacker(false)
    }

    /// With `goaded_first`, the first scanned attacker is goaded, so its step
    /// records the single legal answer (include) at index 0.
    fn scan_records_with_goaded_first_attacker(goaded_first: bool) -> Vec<PolicyEpisodeRecordV2> {
        let mut state = GameState::new_from_libraries(&[], &[], card_name, 77);
        state.step = Step::DeclareAttackers;
        state.active_player = PlayerId::P0;
        state.priority_player = PlayerId::P0;
        let card_def = card_id_by_name("Voldaren Epicure").unwrap();
        for _ in 0..3 {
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
        if goaded_first {
            let goaded = state.players[0].battlefield[0];
            let expires_at_turn = state.turn + 1;
            state.objects.get_mut(goaded).v4.goaded_by = vec![crate::state::GoadStateV4 {
                player: PlayerId::P1,
                expires_at_turn,
            }];
        }
        let selections: [usize; 3] = if goaded_first { [0, 0, 1] } else { [1, 0, 1] };
        let mut surface = PolicySurfaceV5::new();
        let mut records = vec![PolicyEpisodeRecordV2::Header {
            schema_version: POLICY_EPISODE_SCHEMA_VERSION,
            stream_safety: "policy_safe_model_visible_v5".to_string(),
            kernel_version: KERNEL_VERSION.to_string(),
            surface_version: H2_PREDICATE_VERSION,
            policy_surface_version: POLICY_SURFACE_VERSION,
            card_db_hash: KERNEL_CARDDB_HASH,
            matchup: "test".to_string(),
            episode_id: 0,
            episode_key: "test-0".to_string(),
            deck_identifiers: ["Burn".to_string(), "Burn".to_string()],
        }];
        for (step, selected_index) in selections.into_iter().enumerate() {
            let decision = surface.next_decision(&mut state).unwrap();
            let (substep_index, substep_count) = decision.substep();
            let observation = observe_policy_v5(
                &state,
                &surface,
                PlayerId::P0,
                step as u64,
                0,
                substep_index,
                substep_count,
            )
            .unwrap();
            let mut actions = legal_action_candidates_v5(&decision, &state).unwrap();
            if goaded_first && step == 0 {
                actions.retain(|action| {
                    matches!(
                        action.record.semantic,
                        ActionSemanticV1::ChooseAttackerInclusion { include: true, .. }
                    )
                });
                for (index, action) in actions.iter_mut().enumerate() {
                    action.record =
                        make_legal_action_v5(index as u32, action.record.semantic.clone(), None)
                            .unwrap();
                }
            }
            let selected_action_id = actions[selected_index].record.stable_id.clone();
            records.push(PolicyEpisodeRecordV2::Decision {
                schema_version: POLICY_EPISODE_SCHEMA_VERSION,
                episode_id: 0,
                step: step as u64,
                physical_decision_id: 0,
                substep_index,
                substep_count,
                acting_player: PlayerSeatV1::P0,
                observation: Box::new(observation),
                legal_actions: actions.iter().map(|action| action.record.clone()).collect(),
                selected_index: selected_index as u32,
                selected_action_id,
                reward: [0, 0],
            });
            surface
                .apply(&mut state, actions[selected_index].policy_action.clone())
                .unwrap();
        }
        records.push(PolicyEpisodeRecordV2::Terminal {
            schema_version: POLICY_EPISODE_SCHEMA_VERSION,
            episode_id: 0,
            terminal_outcome: TerminalOutcomeV1::Truncated,
            terminal_classification: TerminalClassificationV1::Truncated,
            terminal_code: TerminalSafeCodeV2::DecisionCap,
            winner: None,
            terminal_reward: [0, 0],
            policy_step_count: 3,
            physical_decision_count: 1,
        });
        records
    }

    #[test]
    fn artifact_grouping_fsm_rejects_outer_actor_count_history_and_partial_terminal_drift() {
        let valid = scan_records();
        validate_policy_episode_records(&valid).unwrap();

        let mut outer = valid.clone();
        let PolicyEpisodeRecordV2::Decision {
            physical_decision_id,
            ..
        } = &mut outer[1]
        else {
            unreachable!()
        };
        *physical_decision_id = 1;
        assert!(validate_policy_episode_records(&outer)
            .unwrap_err()
            .to_string()
            .contains("outer grouping fields"));

        let mut actor = valid.clone();
        let PolicyEpisodeRecordV2::Decision {
            acting_player,
            observation,
            ..
        } = &mut actor[2]
        else {
            unreachable!()
        };
        *acting_player = PlayerSeatV1::P1;
        observation.acting_player = PlayerSeatV1::P1;
        assert!(validate_policy_episode_records(&actor)
            .unwrap_err()
            .to_string()
            .contains("drifts actor"));

        let mut count = valid.clone();
        let PolicyEpisodeRecordV2::Decision {
            substep_count,
            observation,
            ..
        } = &mut count[2]
        else {
            unreachable!()
        };
        *substep_count = 4;
        observation.substep_count = 4;
        assert!(validate_policy_episode_records(&count)
            .unwrap_err()
            .to_string()
            .contains("frozen substep count"));

        let mut history = valid.clone();
        let PolicyEpisodeRecordV2::Decision { observation, .. } = &mut history[2] else {
            unreachable!()
        };
        observation
            .projection
            .policy_surface_context
            .private_combat_selection
            .as_mut()
            .unwrap()
            .selected
            .clear();
        observation.visible_projection_hash = visible_projection_hash_v5(observation).unwrap();
        assert!(validate_policy_episode_records(&history)
            .unwrap_err()
            .to_string()
            .contains("selected history drifted"));

        let partial = vec![valid[0].clone(), valid[1].clone(), valid[4].clone()];
        assert!(validate_policy_episode_records(&partial)
            .unwrap_err()
            .to_string()
            .contains("partial physical decision"));

        let mut wrong_header = valid.clone();
        let PolicyEpisodeRecordV2::Header {
            policy_surface_version,
            ..
        } = &mut wrong_header[0]
        else {
            unreachable!()
        };
        *policy_surface_version = 4;
        assert!(validate_policy_episode_records(&wrong_header)
            .unwrap_err()
            .to_string()
            .contains("header provenance mismatch"));

        let mut wrong_stage = valid.clone();
        let PolicyEpisodeRecordV2::Decision { observation, .. } = &mut wrong_stage[1] else {
            unreachable!()
        };
        observation.projection.policy_surface_context.current_stage = PolicySurfaceStageV5::Surface;
        observation
            .projection
            .policy_surface_context
            .private_combat_selection = None;
        observation.visible_projection_hash = visible_projection_hash_v5(observation).unwrap();
        assert!(validate_policy_episode_records(&wrong_stage)
            .unwrap_err()
            .to_string()
            .contains("surface-stage decision contains combat-scan payload"));

        let mut reversed = valid.clone();
        let PolicyEpisodeRecordV2::Decision {
            legal_actions,
            selected_index,
            selected_action_id,
            ..
        } = &mut reversed[1]
        else {
            unreachable!()
        };
        legal_actions.swap(0, 1);
        legal_actions[0].selected_index = 0;
        legal_actions[1].selected_index = 1;
        *selected_index = 0;
        *selected_action_id = legal_actions[0].stable_id.clone();
        assert!(validate_policy_episode_records(&reversed)
            .unwrap_err()
            .to_string()
            .contains("exact [include:false, include:true] pair"));
    }

    /// A scan step whose other answer has no legal completion (here a goaded
    /// attacker) records a single answer; it must still name the current
    /// candidate.
    #[test]
    fn a_single_forced_scan_answer_validates_only_when_bound_to_the_current_candidate() {
        let valid = scan_records_with_goaded_first_attacker(true);
        let PolicyEpisodeRecordV2::Decision { legal_actions, .. } = &valid[1] else {
            unreachable!()
        };
        assert_eq!(legal_actions.len(), 1);
        validate_policy_episode_records(&valid).unwrap();

        let mut wrong_candidate = valid.clone();
        let PolicyEpisodeRecordV2::Decision {
            observation,
            legal_actions,
            selected_action_id,
            ..
        } = &mut wrong_candidate[1]
        else {
            unreachable!()
        };
        let other = observation
            .projection
            .policy_surface_context
            .private_combat_selection
            .as_ref()
            .unwrap()
            .remaining_after_current[0]
            .clone();
        legal_actions[0] = make_legal_action_v5(
            0,
            ActionSemanticV1::ChooseAttackerInclusion {
                actor: PlayerSeatV1::P0,
                attacker: other,
                include: true,
            },
            None,
        )
        .unwrap();
        *selected_action_id = legal_actions[0].stable_id.clone();
        assert!(validate_policy_episode_records(&wrong_candidate)
            .unwrap_err()
            .to_string()
            .contains("single combat scan action must answer the current candidate"));
    }

    #[test]
    fn v5_constructor_rejects_legacy_aggregate_combat_semantics() {
        let records = scan_records();
        let PolicyEpisodeRecordV2::Decision { observation, .. } = &records[1] else {
            unreachable!()
        };
        let current = observation
            .projection
            .policy_surface_context
            .private_combat_selection
            .as_ref()
            .unwrap()
            .current_candidate
            .clone();
        assert!(make_legal_action_v5(
            0,
            ActionSemanticV1::DeclareAttackers {
                actor: PlayerSeatV1::P0,
                attackers: vec![current],
            },
            None,
        )
        .unwrap_err()
        .to_string()
        .contains("legacy aggregate combat semantic"));
    }
}

/// Glint Hawk's ETB `Decision::ChooseOptionalCost` (`return_permanent_
/// payable: true`, `discard_payable`/`sacrifice_payable` both false) is
/// never captured by `HarnessSurfaceV2`'s Discard/SacrificeLand-only
/// `OptionalCostReshape` (see `surface_v2.rs`'s reshape guard), so it
/// always reaches `core_surface_action_candidates_v1` as the raw engine
/// decision. Fix-round coverage for the bug where that function's match
/// only inspected `(discard_payable, sacrifice_payable)`, collided this
/// real decision with the reshape's own `(false, false)` "Use gate"
/// sentinel, and offered `Action::ChooseOptionalCostStage` candidates that
/// fail on application (that action is presentation-only, requiring a live
/// `OptionalCostReshape` this decision never has).
#[cfg(test)]
mod glint_hawk_optional_cost_tests {
    use super::*;
    use crate::card_def::card_id_by_name;
    use crate::state::{Counters, ObjectStateV4, Step};

    fn put_object(state: &mut GameState, name: &str, zone: Zone) -> ObjectId {
        let card_def = card_id_by_name(name).unwrap_or_else(|| panic!("{name} in CARD_DEFS"));
        let id = state.objects.push(GameObject {
            card_def,
            name: name.to_string(),
            owner: PlayerId::P0,
            controller: PlayerId::P0,
            zone,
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
        match zone {
            Zone::Hand => state.players[0].hand.push(id),
            Zone::Battlefield => state.players[0].battlefield.push(id),
            other => panic!("test helper does not construct objects in {other:?}"),
        }
        id
    }

    #[test]
    fn glint_hawk_etb_offers_decline_and_return_permanent_as_direct_actions() {
        let mut state = GameState::new_from_libraries(&[], &[], card_name, 0x476c_696e_7448_6177);
        state.step = Step::Main1;
        state.active_player = PlayerId::P0;
        state.priority_player = PlayerId::P0;

        let hawk = put_object(&mut state, "Glint Hawk", Zone::Hand);
        put_object(&mut state, "Ichor Wellspring", Zone::Battlefield);
        state.players[0].mana_pool[ManaColor::W.pool_index()] = 1;

        engine::step(&mut state, Action::CastSpell(hawk)).unwrap();
        let decision = loop {
            match engine::advance_until_decision(&mut state) {
                Decision::CastSpellOrPass { .. } => {
                    engine::step(&mut state, Action::Pass).unwrap();
                }
                other => break other,
            }
        };
        match &decision {
            Decision::ChooseOptionalCost {
                player,
                discard_payable,
                sacrifice_payable,
                return_permanent_payable,
            } => {
                assert_eq!(*player, PlayerId::P0);
                assert!(!discard_payable);
                assert!(!sacrifice_payable);
                assert!(return_permanent_payable);
            }
            other => panic!("expected ChooseOptionalCost, got {other:?}"),
        }

        let candidates =
            legal_action_candidates_v1(&SurfaceDecision::Decision(decision.clone()), &state)
                .unwrap();
        let choices: Vec<OptionalCostChoice> = candidates
            .iter()
            .map(|candidate| match &candidate.surface_action {
                SurfaceAction::Action(Action::ChooseOptionalCost(choice)) => *choice,
                other => panic!("expected a direct Action::ChooseOptionalCost, got {other:?}"),
            })
            .collect();
        assert_eq!(
            choices,
            vec![
                OptionalCostChoice::Decline,
                OptionalCostChoice::ReturnPermanent
            ],
            "exactly the decline and the return actions, in that order"
        );

        for candidate in &candidates {
            let SurfaceAction::Action(action) = candidate.surface_action.clone() else {
                panic!("expected a direct Action candidate");
            };
            let mut applied = state.clone();
            engine::step(&mut applied, action)
                .unwrap_or_else(|error| panic!("candidate action failed to apply: {error}"));
        }
    }
}

/// Delver of Secrets' upkeep "may reveal" decision reuses the fully generic
/// `Decision::ChooseEffectBoolean` surface (`effect::
/// EffectBooleanChoicePurpose::LookAtTopMayRevealThen`):
/// `core_surface_action_candidates_v1`'s `Decision::ChooseEffectBoolean` arm
/// already emits exactly `[false, true]` for every purpose, unconditionally
/// (see that arm's own doc on schema-v4's Boolean ordering convention), so
/// this new decision shape needed no new `ActionSemanticV1` variant and no
/// `flat_policy_v2.rs` change.
#[cfg(test)]
mod delver_of_secrets_reveal_tests {
    use super::*;
    use crate::card_def::card_id_by_name;
    use crate::state::{Counters, ObjectStateV4};

    fn put_battlefield(state: &mut GameState, name: &str) -> ObjectId {
        let card_def = card_id_by_name(name).unwrap_or_else(|| panic!("{name} in CARD_DEFS"));
        let id = state.objects.push(GameObject {
            card_def,
            name: name.to_string(),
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
        id
    }

    #[test]
    fn delver_reveal_offers_exactly_decline_and_reveal_and_each_applies() {
        // `GameState::new_from_libraries` starts every state at `Step::Untap`
        // on turn 1 (see its own doc); the test drives it forward through
        // Upkeep the same way the engine's own turn loop would, rather than
        // hand-setting `state.step`.
        let top = card_id_by_name("Glint Hawk").expect("Glint Hawk in CARD_DEFS");
        let mut state = GameState::new_from_libraries(&[top], &[], card_name, 1);
        put_battlefield(&mut state, "Delver of Secrets");

        let decision = loop {
            match engine::advance_until_decision(&mut state) {
                Decision::CastSpellOrPass { .. } => {
                    engine::step(&mut state, Action::Pass).unwrap();
                }
                other => break other,
            }
        };
        match &decision {
            Decision::ChooseEffectBoolean {
                player, default, ..
            } => {
                assert_eq!(*player, PlayerId::P0);
                assert_eq!(*default, Some(false));
            }
            other => panic!("expected ChooseEffectBoolean, got {other:?}"),
        }

        let candidates =
            legal_action_candidates_v1(&SurfaceDecision::Decision(decision.clone()), &state)
                .unwrap();
        let choices: Vec<bool> = candidates
            .iter()
            .map(|candidate| match &candidate.surface_action {
                SurfaceAction::Action(Action::ChooseEffectBoolean(value)) => *value,
                other => panic!("expected a direct Action::ChooseEffectBoolean, got {other:?}"),
            })
            .collect();
        assert_eq!(
            choices,
            vec![false, true],
            "exactly decline then reveal, in that order"
        );

        for candidate in &candidates {
            let SurfaceAction::Action(action) = candidate.surface_action.clone() else {
                panic!("expected a direct Action candidate");
            };
            let mut applied = state.clone();
            engine::step(&mut applied, action)
                .unwrap_or_else(|error| panic!("candidate action failed to apply: {error}"));
        }
    }
}

/// Fang Dragon's Adventure (Forktail Sweep, cast from hand) and its creature
/// face (cast from exile via `ObjectStateV4::on_adventure`) both reach the
/// RL surface through the existing `Decision::CastSpellOrPass` ->
/// `castable_spells` -> `ActionSemanticV1::CastSpell` -> `Action::
/// CastSpell(ObjectId)` path (`core_surface_action_candidates_v1`'s
/// `CastSpellOrPass` arm, unmodified): `engine::castable_spells` already
/// offers Fang Dragon's one stable `ObjectId` from either zone once it is
/// legal there, so neither new cast option needed a distinct action kind or
/// any `flat_policy_v2.rs` change.
#[cfg(test)]
mod adventure_and_monarch_rl_tests {
    use super::*;
    use crate::card_def::card_id_by_name;
    use crate::state::{Counters, ObjectStateV4, Step};

    fn put_object(state: &mut GameState, player: PlayerId, name: &str, zone: Zone) -> ObjectId {
        let card_def = card_id_by_name(name).unwrap_or_else(|| panic!("{name} in CARD_DEFS"));
        let id = state.objects.push(GameObject {
            card_def,
            name: name.to_string(),
            owner: player,
            controller: player,
            zone,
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
        match zone {
            Zone::Hand => state.players[player.index()].hand.push(id),
            Zone::Exile => state.exile.push(id),
            other => panic!("test helper does not construct objects in {other:?}"),
        }
        id
    }

    fn cast_spell_candidate_for(
        candidates: &[LegalActionCandidateV1],
        id: ObjectId,
    ) -> &LegalActionCandidateV1 {
        candidates
            .iter()
            .find(|candidate| {
                matches!(
                    candidate.surface_action,
                    SurfaceAction::Action(Action::CastSpell(candidate_id)) if candidate_id == id
                )
            })
            .unwrap_or_else(|| {
                panic!("expected a CastSpell({id:?}) candidate among {candidates:?}")
            })
    }

    #[test]
    fn forktail_sweep_adventure_cast_is_a_legal_action_candidate_from_hand() {
        let mut state = GameState::new_from_libraries(&[], &[], card_name, 0x4144_5645_4e54_5552);
        state.step = Step::Main1;
        state.active_player = PlayerId::P0;
        state.priority_player = PlayerId::P0;
        let fang_dragon = put_object(&mut state, PlayerId::P0, "Fang Dragon", Zone::Hand);
        // Exactly {1}{R}: only Forktail Sweep is payable.
        state.players[0].mana_pool[ManaColor::R.pool_index()] = 1;
        state.players[0].mana_pool[ManaColor::C.pool_index()] = 1;

        let decision = engine::advance_until_decision(&mut state);
        let candidates =
            legal_action_candidates_v1(&SurfaceDecision::Decision(decision), &state).unwrap();
        let cast_candidate = cast_spell_candidate_for(&candidates, fang_dragon);

        let SurfaceAction::Action(action) = cast_candidate.surface_action.clone() else {
            panic!("expected a direct Action candidate");
        };
        let mut applied = state.clone();
        engine::step(&mut applied, action)
            .unwrap_or_else(|error| panic!("candidate action failed to apply: {error}"));
        assert!(
            applied.stack.iter().any(|item| item.source == fang_dragon),
            "the adventure cast reached the stack"
        );
    }

    #[test]
    fn fang_dragon_exile_cast_is_a_legal_action_candidate_via_on_adventure() {
        let mut state = GameState::new_from_libraries(&[], &[], card_name, 0x4144_5645_4e54_5552);
        state.step = Step::Main1;
        state.active_player = PlayerId::P0;
        state.priority_player = PlayerId::P0;
        let fang_dragon = put_object(&mut state, PlayerId::P0, "Fang Dragon", Zone::Exile);
        state.objects.get_mut(fang_dragon).v4.on_adventure = true;
        // {5}{R}{R}: the printed creature cost.
        state.players[0].mana_pool[ManaColor::R.pool_index()] = 2;
        state.players[0].mana_pool[ManaColor::C.pool_index()] = 5;

        let decision = engine::advance_until_decision(&mut state);
        let candidates =
            legal_action_candidates_v1(&SurfaceDecision::Decision(decision), &state).unwrap();
        let cast_candidate = cast_spell_candidate_for(&candidates, fang_dragon);

        let SurfaceAction::Action(action) = cast_candidate.surface_action.clone() else {
            panic!("expected a direct Action candidate");
        };
        let mut applied = state.clone();
        engine::step(&mut applied, action)
            .unwrap_or_else(|error| panic!("candidate action failed to apply: {error}"));
        assert!(
            applied.stack.iter().any(|item| item.source == fang_dragon),
            "the exile cast reached the stack"
        );
    }

    #[cfg(feature = "standard-magezero-fixtures")]
    fn disguised_reference_fixture() -> (GameState, ObjectId, u16) {
        let mut state = GameState::new_from_libraries(&[], &[], card_name, 0xface);
        let source = put_object(&mut state, PlayerId::P0, "Delver of Secrets", Zone::Hand);
        state.players[0].hand.clear();
        state.players[0].battlefield.push(source);
        state.objects.get_mut(source).zone = Zone::Battlefield;
        let captured = state.objects.get(source).card_def;
        state.objects.get_mut(source).v4.face_down_v1 = Some(crate::state::FaceDownV1 {
            disguised: true,
            lookers: 1,
            hidden_by: None,
            hidden_by_source: None,
        });
        (state, source, captured)
    }

    #[test]
    #[cfg(feature = "standard-magezero-fixtures")]
    fn face_down_crew_payment_reference_masks_identity_and_preserves_revealed_history() {
        let (mut state, source, captured) = disguised_reference_fixture();
        let payment = PaidCostRefV4 {
            object: source,
            card_def: captured,
            owner: PlayerId::P0,
            controller: PlayerId::P0,
            zone: Zone::Battlefield,
            zone_change_count: 0,
            visible_to_mask: 3,
            power_lki: Some(2),
        };
        let sentinel = card_id_by_name("Face-down creature").unwrap();
        for actor in [PlayerId::P0, PlayerId::P1] {
            let projected = paid_cost_card_refs(&state, &[payment], actor);
            assert_eq!(projected[0].card_db_id, sentinel);
        }
        let own =
            known_face_down_cards_v1(&state, PlayerId::P0, ObservationTextModeV2::FullArtifact)
                .unwrap();
        assert_eq!(own[0].card_db_id, captured);
        assert!(known_face_down_cards_v1(
            &state,
            PlayerId::P1,
            ObservationTextModeV2::FullArtifact
        )
        .unwrap()
        .is_empty());
        crate::event::propose_and_commit(
            &mut state,
            crate::event::ProposedEvent::zone_change(source, Zone::Hand),
        );
        assert!(state.objects.get(source).v4.face_down_v1.is_none());
        // The paid reference is historical even if the arena slot later has
        // another printed identity. It must never follow the live definition.
        state.objects.get_mut(source).card_def = card_id_by_name("Mountain").unwrap();
        let projected = paid_cost_card_refs(&state, &[payment], PlayerId::P1);
        assert_eq!(projected[0].card_db_id, captured);
        assert_eq!(projected[0].zone_change_count, 0);
        assert_eq!(projected[0].zone, Zone::Battlefield);
    }

    #[test]
    #[cfg(feature = "standard-magezero-fixtures")]
    fn captured_disguise_stack_target_stays_hidden_after_resolution() {
        let (mut state, source, captured) = disguised_reference_fixture();
        state.objects.get_mut(source).zone = Zone::Stack;
        let contract = crate::state::StackTargetContractV4::StackItem {
            stack_item_id: crate::ids::StackItemId(91),
            source,
            card_def: captured,
            owner: PlayerId::P0,
            controller: PlayerId::P0,
            source_zone: Zone::Stack,
            source_zone_change_count: 0,
            kind: crate::state::StackItemKind::Spell,
        };
        let sentinel = card_id_by_name("Face-down creature").unwrap();
        for resolved in [false, true] {
            if resolved {
                let object = state.objects.get_mut(source);
                object.zone = Zone::Battlefield;
                object.zone_change_count = 1;
            }
            let TargetRefV1::StackItem {
                source: projected, ..
            } = stack_item_target_ref_from_contract(&state, contract).unwrap()
            else {
                panic!("expected a stack target");
            };
            assert_eq!(projected.card_db_id, sentinel);
            assert_eq!(projected.zone_change_count, 0);
            assert_eq!(projected.zone, Zone::Stack);
        }
        // A later, unrelated hidden incarnation cannot rewrite the captured
        // identity of the spell that was revealed when it left the battlefield.
        state.objects.get_mut(source).zone_change_count = 3;
        state.objects.get_mut(source).card_def = card_id_by_name("Mountain").unwrap();
        let TargetRefV1::StackItem {
            source: projected, ..
        } = stack_item_target_ref_from_contract(&state, contract).unwrap()
        else {
            panic!("expected a stack target");
        };
        assert_eq!(projected.card_db_id, captured);
    }

    #[cfg(feature = "standard-magezero-fixtures")]
    mod standard_face_down_public_refs {
        use super::*;
        use crate::event::{self, ProposedEvent};
        use crate::surface_v2::HarnessSurfaceV2;

        fn ready() -> GameState {
            let land = card_id_by_name("Island").unwrap();
            let mut state =
                GameState::new_from_libraries(&[land; 12], &[land; 12], card_name, 0x0fac_e002);
            state.active_player = PlayerId::P0;
            state.priority_player = PlayerId::P0;
            state.step = Step::Main1;
            state
        }

        fn next(state: &mut GameState) -> Decision {
            let decision = engine::advance_until_decision(state);
            assert!(!matches!(decision, Decision::Halted { .. }), "{decision:?}");
            decision
        }

        fn observe_opponent_and_restore(state: &GameState) -> ObservationV2 {
            let surface = HarnessSurfaceV2::new();
            let view = observe_v2(state, &surface, PlayerId::P1, 0).unwrap();
            let restored: GameState =
                serde_json::from_str(&serde_json::to_string(state).unwrap()).unwrap();
            assert_eq!(
                view,
                observe_v2(&restored, &surface, PlayerId::P1, 0).unwrap()
            );
            view
        }

        fn cast_disguised_bloom(state: &mut GameState) -> ObjectId {
            let bloom = put_object(state, PlayerId::P0, "Flourishing Bloom-Kin", Zone::Hand);
            state.players[0].mana_pool[ManaColor::C.pool_index()] = 3;
            engine::step(state, Action::CastSpell(bloom)).unwrap();
            let decision = next(state);
            if matches!(decision, Decision::ChooseCastMode { .. }) {
                engine::step(state, Action::ChooseCastMode(CastMode::Alternative)).unwrap();
                assert!(matches!(next(state), Decision::CastSpellOrPass { .. }));
            } else {
                assert!(matches!(decision, Decision::CastSpellOrPass { .. }));
            }
            assert!(state.engine.pending_cast.is_none());
            assert!(state.objects.get(bloom).v4.face_down_v1.is_some());
            assert_eq!(state.objects.get(bloom).zone, Zone::Stack);
            bloom
        }

        fn target_source(target: &TargetRefV1) -> &CardStableRefV1 {
            let TargetRefV1::StackItem { source, .. } = target else {
                panic!("expected an exact stack-item target: {target:?}");
            };
            source
        }

        #[test]
        fn opponent_counter_targets_and_announced_targets_mask_disguise_through_restore() {
            let mut state = ready();
            let bloom = cast_disguised_bloom(&mut state);
            let bloom_stack_id = state.stack.last().unwrap().v4.stack_item_id;
            let physical = state.objects.get(bloom).card_def;
            let generation = state.objects.get(bloom).zone_change_count;
            let sentinel = card_id_by_name("Face-down creature").unwrap();
            engine::step(&mut state, Action::Pass).unwrap();
            assert!(matches!(
                next(&mut state),
                Decision::CastSpellOrPass {
                    player: PlayerId::P1,
                    ..
                }
            ));
            let ertai = put_object(&mut state, PlayerId::P1, "Ertai Resurrected", Zone::Hand);
            state.players[1].mana_pool[ManaColor::U.pool_index()] = 1;
            state.players[1].mana_pool[ManaColor::B.pool_index()] = 1;
            state.players[1].mana_pool[ManaColor::C.pool_index()] = 2;
            engine::step(&mut state, Action::CastSpell(ertai)).unwrap();
            let mut chose_counter_mode = false;
            for _ in 0..8 {
                match next(&mut state) {
                    Decision::CastSpellOrPass { .. } => {
                        engine::step(&mut state, Action::Pass).unwrap()
                    }
                    Decision::ChooseTriggerMode { legal_modes, .. } => {
                        assert!(legal_modes.contains(&0));
                        engine::step(&mut state, Action::ChooseTriggerMode(0)).unwrap();
                        chose_counter_mode = true;
                        break;
                    }
                    other => panic!("expected Ertai's counter mode, got {other:?}"),
                }
            }
            assert!(chose_counter_mode, "Ertai's entry trigger did not arrive");
            let decision = next(&mut state);
            assert!(
                matches!(&decision, Decision::ChooseTargets { legal_targets, .. }
                if legal_targets.contains(&Target::StackItem(bloom_stack_id)))
            );
            let surface_decision = SurfaceDecision::Decision(decision);
            let candidates = legal_action_candidates_v1(&surface_decision, &state).unwrap();
            let restored: GameState =
                serde_json::from_str(&serde_json::to_string(&state).unwrap()).unwrap();
            assert_eq!(
                candidates,
                legal_action_candidates_v1(&surface_decision, &restored).unwrap()
            );
            let candidate = candidates.iter().find(|candidate| matches!(
                &candidate.surface_action,
                SurfaceAction::Action(Action::ChooseTarget(Target::StackItem(id))) if *id == bloom_stack_id
            )).unwrap();
            let ActionSemanticV1::ChooseTarget { target, .. } = &candidate.record.semantic else {
                panic!("counter target lacks its public target semantic");
            };
            assert_eq!(target_source(target).card_db_id, sentinel);
            assert_eq!(target_source(target).zone_change_count, generation);
            assert!(!serde_json::to_string(&candidate.record)
                .unwrap()
                .contains("Flourishing Bloom-Kin"));
            engine::step(
                &mut state,
                Action::ChooseTarget(Target::StackItem(bloom_stack_id)),
            )
            .unwrap();
            // Include the announcement boundary before the pending trigger is
            // placed, then the public target contract on the completed stack.
            let pending = observe_opponent_and_restore(&state);
            assert!(pending.known_face_down_cards.is_empty());
            assert!(!serde_json::to_string(&pending)
                .unwrap()
                .contains("Flourishing Bloom-Kin"));
            assert!(matches!(next(&mut state), Decision::CastSpellOrPass { .. }));
            let view = observe_opponent_and_restore(&state);
            let target = &view.projection.stack.last().unwrap().targets[0];
            assert_eq!(target_source(target).card_db_id, sentinel);
            assert_eq!(target_source(target).zone, Zone::Stack);
            assert_eq!(
                state.stack.last().unwrap().v4.target_contracts[0],
                crate::state::StackTargetContractV4::capture(
                    &state,
                    Target::StackItem(bloom_stack_id)
                )
            );

            // Counter the original in response: its revealed departure changes
            // public knowledge, while Ertai retains the old target generation.
            engine::counter_stack_item_by_id(&mut state, bloom_stack_id)
                .unwrap()
                .unwrap();
            assert_eq!(state.objects.get(bloom).zone, Zone::Graveyard);
            let view = observe_opponent_and_restore(&state);
            let target = &view.projection.stack.last().unwrap().targets[0];
            assert_eq!(target_source(target).card_db_id, physical);
            assert_eq!(target_source(target).zone, Zone::Stack);
            assert_eq!(target_source(target).zone_change_count, generation);
        }

        #[test]
        fn real_crew_payment_masks_identity_until_revealed_departure_with_restore() {
            let mut state = ready();
            let bloom = cast_disguised_bloom(&mut state);
            let stack_contract = crate::state::StackTargetContractV4::capture(
                &state,
                Target::StackItem(state.stack.last().unwrap().v4.stack_item_id),
            );
            for _ in 0..2 {
                engine::step(&mut state, Action::Pass).unwrap();
                assert!(matches!(next(&mut state), Decision::CastSpellOrPass { .. }));
            }
            assert!(state.stack.is_empty());
            assert_eq!(state.objects.get(bloom).zone, Zone::Battlefield);
            let physical = state.objects.get(bloom).card_def;
            let sentinel = card_id_by_name("Face-down creature").unwrap();
            assert_eq!(
                target_source(
                    &stack_item_target_ref_from_contract(&state, stack_contract).unwrap()
                )
                .card_db_id,
                sentinel
            );
            // A public counter lets the face-down 2/2 meet Bankbuster's crew 3.
            state.objects.get_mut(bloom).counters.plus1_plus1 = 1;
            let vehicle = put_object(&mut state, PlayerId::P0, "Reckoner Bankbuster", Zone::Hand);
            event::propose_and_commit(
                &mut state,
                ProposedEvent::zone_change(vehicle, Zone::Battlefield),
            );
            next(&mut state);
            engine::step(&mut state, Action::ActivateAbility(vehicle, 1)).unwrap();
            assert!(matches!(
                next(&mut state),
                Decision::ChooseEffectTargets { .. }
            ));
            engine::step(
                &mut state,
                Action::ChooseEffectTarget(Target::Object(bloom)),
            )
            .unwrap();
            assert!(matches!(
                next(&mut state),
                Decision::ChooseEffectTargets {
                    can_finish: true,
                    ..
                }
            ));
            engine::step(&mut state, Action::FinishEffectSelection).unwrap();
            assert!(matches!(next(&mut state), Decision::CastSpellOrPass { .. }));
            assert!(state.objects.get(bloom).tapped);
            let paid = state.stack.last().unwrap().v4.paid_cost_refs[0];
            assert_eq!(paid.object, bloom);
            assert_eq!(
                paid.card_def, physical,
                "rules validation keeps the physical identity"
            );
            let view = observe_opponent_and_restore(&state);
            assert_eq!(
                view.projection.stack.last().unwrap().paid_cost_refs[0].card_db_id,
                sentinel
            );
            assert!(view.known_face_down_cards.is_empty());
            assert!(!serde_json::to_string(&view)
                .unwrap()
                .contains("Flourishing Bloom-Kin"));

            event::propose_and_commit(&mut state, ProposedEvent::zone_change(bloom, Zone::Hand));
            assert!(state.objects.get(bloom).v4.face_down_v1.is_none());
            let view = observe_opponent_and_restore(&state);
            let public_paid = &view.projection.stack.last().unwrap().paid_cost_refs[0];
            assert_eq!(public_paid.card_db_id, physical);
            assert_eq!(public_paid.zone, Zone::Battlefield);
            assert_eq!(public_paid.zone_change_count, paid.zone_change_count);
            assert_eq!(state.stack.last().unwrap().v4.paid_cost_refs, vec![paid]);
        }
    }
}

#[cfg(all(
    test,
    feature = "limited-fdn-fixtures",
    not(feature = "standard-magezero-fixtures")
))]
mod crystal_resolving_source_ref_native84_tests {
    use super::*;
    use crate::engine::{self, Action, Decision};
    use crate::event::{ActiveReplacement, ReplacementEffectKind};
    use crate::policy_observation_v6::tests::put;

    #[test]
    fn actual_bolt_owned_menu_ref_uses_captured_contract_and_refuses_missing_or_foreign_owner_readonly_both_seats(
    ) {
        for receiver in [PlayerId::P0, PlayerId::P1] {
            let caster = receiver.opponent();
            let mut state = crate::policy_observation_v6::tests::ready_state_for(caster);
            state.step = crate::state::Step::Main1;
            let wall = put(&mut state, receiver, "Crystal Barricade", Zone::Battlefield);
            let target = put(&mut state, receiver, "Llanowar Elves", Zone::Battlefield);
            state.engine.next_replacement_id = 1;
            state.engine.active_replacements.push(ActiveReplacement {
                id: 1,
                source: wall,
                kind: ReplacementEffectKind::PreventNextDamage {
                    target: Target::Object(target),
                    remaining: 5,
                },
            });
            let bolt = put(&mut state, caster, "Lightning Bolt", Zone::Hand);
            state.players[caster.index()].mana_pool[crate::mana::ManaColor::R.pool_index()] = 1;
            engine::step(&mut state, Action::CastSpell(bolt)).unwrap();
            engine::step(&mut state, Action::ChooseTarget(Target::Object(target))).unwrap();
            let _ = engine::advance_until_decision(&mut state);
            for _ in 0..12 {
                let d = engine::advance_until_decision(&mut state);
                if matches!(d, Decision::ChooseEffectOption { player, .. } if player == receiver) {
                    break;
                }
                assert!(matches!(d, Decision::CastSpellOrPass { .. }), "{d:?}");
                engine::step(&mut state, Action::Pass).unwrap();
            }
            assert!(
                matches!(engine::advance_until_decision(&mut state), Decision::ChooseEffectOption { player, .. } if player == receiver)
            );
            let item = state
                .engine
                .pending_effect
                .as_ref()
                .unwrap()
                .resolving_item
                .clone();
            let captured = item.v4.source_contract.unwrap();
            let original = CardStableRefV1 {
                arena_id: captured.source.0,
                card_db_id: captured.card_def,
                owner: captured.owner.into(),
                controller: captured.controller.into(),
                zone: captured.zone,
                zone_change_count: captured.zone_change_count,
            };
            let restored: GameState =
                serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
            assert_eq!(
                crystal_resolving_source_ref(&state, &item).unwrap(),
                original
            );
            assert_eq!(
                crystal_resolving_source_ref(&restored, &item).unwrap(),
                original
            );
            for mode in 0..3 {
                let mut bad = restored.clone();
                let mut supplied = item.clone();
                match mode {
                    0 => supplied.source = target,
                    1 => bad.engine.pending_effect = None,
                    _ => bad
                        .stack
                        .retain(|row| row.v4.stack_item_id != item.v4.stack_item_id),
                }
                let bytes = serde_json::to_vec(&bad).unwrap();
                assert!(crystal_resolving_source_ref(&bad, &supplied).is_err());
                assert_eq!(bytes, serde_json::to_vec(&bad).unwrap());
            }
        }
    }
}

#[cfg(test)]
mod soul_counter_representation_v1_tests {
    use super::*;
    #[test]
    fn old_public_counter_shapes_refuse_visible_soul_instead_of_silently_dropping_it() {
        use crate::policy_observation_v6::tests::{put, ready_state_for};
        let mut state = ready_state_for(PlayerId::P0);
        let source = put(&mut state, PlayerId::P0, "Forest", Zone::Battlefield);
        assert!(public_card(&state, source).is_ok());
        assert!(public_card_v2(&state, source, ObservationTextModeV2::FullArtifact).is_ok());
        state.objects.get_mut(source).counters.soul = 3;
        let before = serde_json::to_vec(&state).unwrap();
        assert!(public_card(&state, source).is_err());
        assert!(public_card_v2(&state, source, ObservationTextModeV2::FullArtifact).is_err());
        assert_eq!(serde_json::to_vec(&state).unwrap(), before);
    }
}

#[cfg(all(
    test,
    feature = "limited-fdn-fixtures",
    not(feature = "standard-magezero-fixtures")
))]
#[test]
fn neutral_face_down_projection_does_not_select_hidden_tutelage_or_aberration() {
    use crate::policy_observation_v6::tests::put;
    let island = crate::card_def::card_id_by_name("Island").unwrap();
    for owner in [PlayerId::P0, PlayerId::P1] {
        let mut public_rows = None;
        for name in ["Forest", "Sphinx's Tutelage", "Consuming Aberration"] {
            let mut state =
                GameState::new_from_libraries(&[island; 8], &[island; 8], card_name, 110_467);
            let object = put(&mut state, owner, name, crate::state::Zone::Battlefield);
            // Explicit neutral native projection setup, not a claim that either
            // hidden printing has a legal paid disguise/manifest cast route.
            state.objects.get_mut(object).v4.face_down_v1 = Some(crate::state::FaceDownV1 {
                disguised: true,
                lookers: 1 << owner.index(),
                hidden_by: None,
                hidden_by_source: None,
            });
            assert!(
                !crate::continuous_characteristics_v1::printed_abilities_active(&state, object)
            );
            crate::optional_trigger_public_v1::validate_state_for_consumer(
                &state,
                false,
                crate::optional_trigger_public_v1::ConsumerV1::Legacy,
            )
            .unwrap();
            let rows = (
                public_card(&state, object).unwrap(),
                public_card_v2(&state, object, ObservationTextModeV2::FullArtifact).unwrap(),
            );
            if let Some(expected) = &public_rows {
                assert_eq!(&rows, expected);
            } else {
                public_rows = Some(rows);
            }
            state.objects.get_mut(object).v4.face_down_v1 = None;
            if name != "Forest" {
                assert!(require_legacy_public_counter_schema(&state, object).is_err());
                assert!(
                    crate::optional_trigger_public_v1::validate_state_for_consumer(
                        &state,
                        false,
                        crate::optional_trigger_public_v1::ConsumerV1::Legacy
                    )
                    .is_err()
                );
            } else {
                // The face-up reference is an ordinary supported land. The
                // hidden views above must erase even that type distinction.
                require_legacy_public_counter_schema(&state, object).unwrap();
                crate::optional_trigger_public_v1::validate_state_for_consumer(
                    &state,
                    false,
                    crate::optional_trigger_public_v1::ConsumerV1::Legacy,
                )
                .unwrap();
            }
        }
    }
}

#[cfg(all(
    test,
    feature = "limited-fdn-fixtures",
    not(feature = "standard-magezero-fixtures")
))]
mod borrowed_common_observation_v42_tests {
    use super::*;

    fn same_result(
        left: Result<PolicyObservationStorageV6>,
        right: Result<PolicyObservationStorageV6>,
    ) {
        match (left, right) {
            (Ok(left), Ok(right)) => assert_eq!(
                serde_json::to_vec(&left.into_legacy()).unwrap(),
                serde_json::to_vec(&right.into_legacy()).unwrap(),
            ),
            (Err(left), Err(right)) => assert_eq!(left.0, right.0),
            _ => panic!("borrowed construction and full construction disagree"),
        }
    }

    #[test]
    fn exact_request_reuses_only_public_storage_and_all_foreign_requests_fully_rebuild_both_seats()
    {
        for actor in [PlayerId::P0, PlayerId::P1] {
            let state = crate::extra_turn_v1::tests::ready(actor);
            let surface = PolicySurfaceV5::new();
            let legacy_frame = BorrowedCommonObservationV42::build(
                (CommonProjectionScopeV42::DivineV44, &state),
                &surface,
                actor,
                3,
                7,
                (0, 1),
            )
            .unwrap();
            assert!(!legacy_frame.matches(
                (CommonProjectionScopeV42::DivineV44, &state),
                &surface,
                actor,
                3,
                7,
                (0, 1),
            ));
            same_result(
                common_family_observation_storage_from_borrowed(
                    (CommonProjectionScopeV42::DivineV44, &state),
                    &surface,
                    actor,
                    3,
                    7,
                    (0, 1),
                    Some(&legacy_frame),
                ),
                common_family_observation_storage_scoped(
                    (CommonProjectionScopeV42::DivineV44, &state),
                    &surface,
                    actor,
                    3,
                    7,
                    (0, 1),
                ),
            );
            for scope in [
                CommonProjectionScopeV42::PreparedV57,
                CommonProjectionScopeV42::RavenousV51,
            ] {
                let frame = BorrowedCommonObservationV42::build(
                    (scope, &state),
                    &surface,
                    actor,
                    3,
                    7,
                    (0, 1),
                )
                .unwrap();
                assert!(frame.matches((scope, &state), &surface, actor, 3, 7, (0, 1)));
                let original = serde_json::to_vec(&state).unwrap();
                let restored: GameState = serde_json::from_slice(&original).unwrap();
                let mut foreign = restored.clone();
                foreign.players[actor.opponent().index()].life -= 1;
                let foreign_surface = surface.clone();
                let other_scope = if scope == CommonProjectionScopeV42::PreparedV57 {
                    CommonProjectionScopeV42::RavenousV51
                } else {
                    CommonProjectionScopeV42::PreparedV57
                };
                let requests = [
                    (scope, &state, &surface, actor, 3, 7, (0, 1)),
                    (scope, &restored, &surface, actor, 3, 7, (0, 1)),
                    (scope, &foreign, &surface, actor, 3, 7, (0, 1)),
                    (scope, &state, &foreign_surface, actor, 3, 7, (0, 1)),
                    (other_scope, &state, &surface, actor, 3, 7, (0, 1)),
                    (scope, &state, &surface, actor.opponent(), 3, 7, (0, 1)),
                    (scope, &state, &surface, actor, 4, 7, (0, 1)),
                    (scope, &state, &surface, actor, 3, 8, (0, 1)),
                    (scope, &state, &surface, actor, 3, 7, (1, 2)),
                    (scope, &state, &surface, actor, 3, 7, (0, 0)),
                ];
                for (index, (scope, world, surface, actor, step, physical, substep)) in
                    requests.into_iter().enumerate()
                {
                    assert_eq!(
                        frame.matches((scope, world), surface, actor, step, physical, substep),
                        index == 0
                    );
                    same_result(
                        common_family_observation_storage_from_borrowed(
                            (scope, world),
                            surface,
                            actor,
                            step,
                            physical,
                            substep,
                            Some(&frame),
                        ),
                        common_family_observation_storage_scoped(
                            (scope, world),
                            surface,
                            actor,
                            step,
                            physical,
                            substep,
                        ),
                    );
                    same_result(
                        common_family_observation_storage_from_borrowed(
                            (scope, world),
                            surface,
                            actor,
                            step,
                            physical,
                            substep,
                            None,
                        ),
                        common_family_observation_storage_scoped(
                            (scope, world),
                            surface,
                            actor,
                            step,
                            physical,
                            substep,
                        ),
                    );
                }
                assert_eq!(original, serde_json::to_vec(&state).unwrap());
            }
        }
    }
}
