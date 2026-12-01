//! Core game state. Every collection here is a `Vec` (or a fixed array) with
//! caller-controlled order; nothing is ever iterated via a `HashMap`, so two
//! states built from the same inputs serialize and hash identically (see
//! `state_hash` and the determinism test below).

use crate::card_def::TargetSpec;
use crate::ids::{Arena, ObjectId, PlayerId, StackItemId};
use crate::mana::ManaColor;
use crate::reveal_meaning_v3::{RevealKnowledgeV3, RevealV3};
use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};

pub const STARTING_LIFE: i32 = 20;

fn i16_is_zero(value: &i16) -> bool {
    *value == 0
}

fn u8_is_zero(value: &u8) -> bool {
    *value == 0
}

fn bool_is_false(value: &bool) -> bool {
    !*value
}

/// Exact diagnostic full-state hash contract written into privileged audit
/// artifacts. The algorithm is FNV-1a-64 over the compact UTF-8 JSON bytes of
/// `DiagnosticStateHashEnvelopeV8` below.
///
/// Changing the envelope, JSON representation, or digest algorithm requires a
/// new constant value and an audit-artifact schema bump. Policy artifacts do
/// not contain this privileged full-state diagnostic.
pub const DIAGNOSTIC_STATE_HASH_ALGORITHM: &str = "fnv1a64-serde-json-game-state-envelope-v8";
pub const DIAGNOSTIC_STATE_HASH_ENVELOPE_SCHEMA_VERSION: u32 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Zone {
    Library,
    Hand,
    Battlefield,
    Graveyard,
    Stack,
    Exile,
    /// Emblems, suspended cards, etc. Unused by the 132-card pool today but
    /// cheap to carry so the enum doesn't need to change later.
    Command,
}

/// Counter families required by the Pauper pool. Signed storage is deliberate:
/// effect validation may reject an underflow without first converting between
/// unrelated integer shapes. +1/+1 counters use i32 because a Hydra can
/// exceed i16 after fifteen landfall triggers. Hashes within the old range
/// retain the original representation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counters {
    pub plus1_plus1: i32,
    pub minus1_minus1: i16,
    pub minus0_minus1: i16,
    pub stun: i16,
    pub lore: i16,
    /// Oil counters (Evolving Adaptive). Omitted from serialization and the
    /// state hash while zero, so every earlier snapshot and hash is unchanged.
    #[serde(default, skip_serializing_if = "is_zero_i16")]
    pub oil: i16,
    #[serde(default, skip_serializing_if = "counter_i32_zero")]
    pub charge: i32,
    #[serde(default, skip_serializing_if = "counter_i32_zero")]
    pub net: i32,
    #[serde(default, skip_serializing_if = "counter_i32_zero")]
    pub bait: i32,
    /// Ravenous Amulet's counter family. Absent counters preserve every
    /// predecessor snapshot and hash; old public counter shapes refuse it.
    #[serde(default, skip_serializing_if = "counter_i32_zero")]
    pub soul: i32,
    #[serde(default, skip_serializing_if = "counter_i32_zero")]
    pub incubation: i32,
    /// Nine-Lives Familiar's revival counter. The absent/zero value preserves
    /// the historical snapshot and hash sequence exactly.
    #[serde(default, skip_serializing_if = "counter_i32_zero")]
    pub revival: i32,
    /// Banner of Kinship's distinct counter kind. Counter storage alone grants
    /// no consumer admission; zero retains every predecessor encoding.
    #[serde(default, skip_serializing_if = "counter_i32_zero")]
    pub fellowship: i32,
    /// Tinybones' distinct stash counters. Absent/zero retains old bytes and
    /// hashes; predecessor public counter rosters must explicitly refuse them.
    #[serde(default, skip_serializing_if = "counter_i32_zero")]
    pub stash: i32,
}

fn counter_i32_zero(value: &i32) -> bool {
    *value == 0
}

fn is_zero_i16(value: &i16) -> bool {
    *value == 0
}

impl Counters {
    /// Whether any counter of any kind is present.
    pub fn any(&self) -> bool {
        self.plus1_plus1 != 0
            || self.minus1_minus1 != 0
            || self.minus0_minus1 != 0
            || self.stun != 0
            || self.lore != 0
            || self.oil != 0
            || self.charge != 0
            || self.net != 0
            || self.bait != 0
            || self.soul != 0
            || self.incubation != 0
            || self.revival != 0
            || self.fellowship != 0
            || self.stash != 0
    }
}

pub(crate) fn hash_plus_one_counters<H: std::hash::Hasher>(count: i32, state: &mut H) {
    use std::hash::Hash;
    if let Ok(legacy) = i16::try_from(count) {
        legacy.hash(state);
    } else {
        b"wide_plus_one_counters_v1".hash(state);
        count.hash(state);
    }
}

impl std::hash::Hash for Counters {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        hash_plus_one_counters(self.plus1_plus1, state);
        self.minus1_minus1.hash(state);
        self.minus0_minus1.hash(state);
        self.stun.hash(state);
        self.lore.hash(state);
        if self.charge != 0 {
            b"charge_v1".hash(state);
            self.charge.hash(state);
        }
        if self.net != 0 {
            b"net_v1".hash(state);
            self.net.hash(state);
        }
        if self.bait != 0 {
            b"bait_v39".hash(state);
            self.bait.hash(state);
        }
        if self.oil != 0 {
            b"oil_counters_v1".hash(state);
            self.oil.hash(state);
        }
        if self.incubation != 0 {
            b"incubation_counters_v1".hash(state);
            self.incubation.hash(state);
        }
        if self.soul != 0 {
            b"soul_counters_v1".hash(state);
            self.soul.hash(state);
        }
        if self.revival != 0 {
            b"revival_counters_v1".hash(state);
            self.revival.hash(state);
        }
        if self.fellowship != 0 {
            b"fellowship_counters_v1".hash(state);
            self.fellowship.hash(state);
        }
        if self.stash != 0 {
            b"stash_counters_v1".hash(state);
            self.stash.hash(state);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ObjectLinkV4 {
    pub object: ObjectId,
    pub zone_change_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TriggerUseV1 {
    pub source: ObjectLinkV4,
    pub ability_index: u16,
    pub turn: u32,
    pub active_player: PlayerId,
    pub uses: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbilityKindV4 {
    Mana,
    Activated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AbilityUseV4 {
    pub ability_kind: AbilityKindV4,
    pub ability_index: u16,
    pub uses: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GoadStateV4 {
    pub player: PlayerId,
    /// First turn number at whose appropriate untap boundary this goad no
    /// longer applies. Duration stays explicit rather than being inferred
    /// from presence in the vector.
    pub expires_at_turn: u32,
}

/// Schema-v4 dynamic object substrate. Base colors, subtypes, and token
/// identity are materialized from the registry at object creation, rather
/// than assigning zero a meaning that would change when mechanics arrive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectStateV4 {
    /// Copiable Electroduplicate exceptions on this incarnation. Each instance
    /// adds haste and its own beginning-of-each-end-step sacrifice ability.
    #[serde(default, skip_serializing_if = "u32_is_zero")]
    pub copied_end_step_sacrifices_v1: u32,
    /// Copiable layer-1 Nightmare addition. Not a continuous subtype grant.
    #[serde(default, skip_serializing_if = "bool_is_false")]
    pub copied_nightmare_v1: bool,
    /// Native Banner choice for this exact incarnation, committed before entry
    /// observers. Zone-change reset erases it; absent snapshots stay unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kinship_type_v1: Option<crate::creature_types_v60::CreatureTypeV60>,
    pub is_token: bool,
    pub face_index: u8,
    pub effective_color_mask: u8,
    /// Sorted, unique `card_def::Subtype::stable_id()` values.
    pub effective_subtype_ids: Vec<u16>,
    /// Incarnation-local additive layer-4 effect with its creation timestamp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub added_subtype_v1: Option<(crate::card_def::Subtype, u64)>,
    pub chosen_color: Option<ManaColor>,
    pub entered_battlefield_turn: Option<u32>,
    /// Sorted by `(ability_kind, ability_index)`; absent abilities have zero uses.
    pub ability_uses_this_turn: Vec<AbilityUseV4>,
    /// Incarnation-local delayed effect. Control-changing effects must preserve
    /// this marker; only a zone change or the affected controller's next
    /// untap step consumes it.
    pub skip_next_untap: bool,
    /// Whether any currently marked damage was dealt by a source with
    /// deathtouch. This is cleared at cleanup and on every zone change.
    #[serde(default, skip_serializing_if = "bool_is_false")]
    pub deathtouch_damage: bool,
    /// Incarnation-local Lifelink keyword counters. This remains private v4
    /// state so the frozen public `Counters` shape does not change.
    #[serde(default, skip_serializing_if = "i16_is_zero")]
    pub lifelink_keyword_counters: i16,
    /// Sorted by `(player, expires_at_turn)`.
    pub goaded_by: Vec<GoadStateV4>,
    pub attached_to: Option<ObjectLinkV4>,
    pub exiled_by: Option<ObjectLinkV4>,
    pub ward_generic: u16,
    /// `None` means derive the ordinary one-blocker baseline (or Menace)
    /// from effective keywords; `Some` is a rules-effect override.
    pub minimum_blockers_override: Option<u8>,
    /// W/U/B/R/G/C bits naming the land types this object can landwalk.
    pub landwalk_mask: u8,
    /// Exact pre-stack incarnation and authorization route for a physical
    /// spell currently being cast or waiting on the stack. This is kept on
    /// the source object, independently of the mutable `StackItem`, so a
    /// restored stack record cannot coherently relabel Flashback as Normal
    /// (or vice versa) by changing only redundant stack fields. Every
    /// ordinary zone change clears it through `reset_for_zone_change`.
    pub spell_cast_origin: Option<SpellCastOriginV4>,
    /// Independently owned dynamic choices frozen only after a physical
    /// spell's costs commit. The stack item carries the same X and chosen
    /// creature reference; keeping this copy on the source incarnation lets
    /// restored state reject a unilateral rewrite of either value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finalized_cast_binding: Option<FinalizedCastBindingV1>,
    /// Cast-time choice owned by this exact physical source incarnation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variable_targeting_kicked: Option<bool>,
    /// Timestamp of entering the battlefield or becoming attached to a new host.
    /// Absent in legacy/default-profile states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_timestamp: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lifelink_counter_timestamp: Option<u64>,
    /// True iff this exact incarnation is a physical Adventure card sitting
    /// in exile after its Adventure spell resolved (Fang Dragon after
    /// Forktail Sweep resolves), granting its owner permission to cast the
    /// creature face straight from exile. Deliberately distinct from
    /// `face_index` (reserved for transform): an Adventure card never
    /// changes battlefield face, only its cast-from-exile eligibility.
    /// Cleared to `false` by every ordinary zone change
    /// (`reset_for_zone_change`), including the Exile -> Stack move of
    /// casting the creature itself; `engine::begin_cast_ex` and
    /// `engine::abort_cast` re-stamp it `true` across an aborted retry the
    /// same way `GameObject::plotted_turn` survives one, so only a zone
    /// change that is not itself this permission's own cast/retry cycle
    /// (i.e. actually leaving exile, or entering exile any other way) can
    /// make it stick at `false`. A card exiled by any other means never has
    /// this set.
    #[serde(default, skip_serializing_if = "bool_is_false")]
    pub on_adventure: bool,
    /// True iff this battlefield incarnation resolved from a spell cast for
    /// its warp cost (`card_def::AltCostCondition::WarpFromHand`). Read by
    /// its own end-step exile trigger and by "if that creature was cast for
    /// its warp cost" (Full Bore). Every zone change clears it.
    #[serde(default, skip_serializing_if = "bool_is_false")]
    pub warped_v1: bool,
    /// How many creatures convoked this spell (on the stack) or the spell
    /// this permanent resolved from (on the battlefield). Every zone change
    /// clears it; resolution carries it onto the permanent.
    #[serde(default, skip_serializing_if = "u8_is_zero")]
    pub convoked_creatures_v1: u8,
    /// True iff this battlefield incarnation was returned by unearth. It is
    /// exiled at the beginning of the next end step, and exiled instead if
    /// it would leave the battlefield any other way. Every zone change
    /// clears it.
    #[serde(default, skip_serializing_if = "bool_is_false")]
    pub unearthed_v1: bool,
    /// Impending's time counters. While any remain the permanent isn't a
    /// creature; its controller removes one at the beginning of each of
    /// their end steps. Every zone change clears them.
    #[serde(default, skip_serializing_if = "u8_is_zero")]
    pub time_counters_v1: u8,
    /// An Enduring card returned by its own dies trigger: "It's an
    /// enchantment" (not a creature). Every zone change clears it.
    #[serde(default, skip_serializing_if = "bool_is_false")]
    pub enduring_enchantment_v1: bool,
    /// Timestamp of the ability that made this incarnation its
    /// `CardDef::animation` creature (Mishra's Foundry). Cleared at cleanup
    /// (every animation lasts until end of turn) and by every zone change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub animation_timestamp: Option<u64>,
    /// Latest layer-7b base setting until cleanup, kept on this incarnation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporary_base_pt_v1: Option<(i16, i16, u64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creature_upgrade: Option<crate::standard_creatures_v1::CreatureUpgradeV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skrelv_grants_v1: Option<Vec<crate::standard_legends_v1::SkrelvGrantV1>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub melira_protection_v1: Option<Vec<AbilitySourceContractV4>>,
    /// True from this incarnation's battlefield entry until the next untap
    /// step. `entered_battlefield_turn` is a round number shared by both
    /// players' turns, so it cannot answer "entered this turn" (Mirrex).
    /// Only Standard builds set it, so other catalogs keep their bytes.
    #[serde(default, skip_serializing_if = "bool_is_false")]
    pub entered_battlefield_this_turn: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_down_v1: Option<FaceDownV1>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FaceDownV1 {
    pub disguised: bool,
    /// Seats with continuing permission to look at this hidden identity.
    pub lookers: u8,
    pub hidden_by: Option<ObjectLinkV4>,
    /// Public source identity at hideaway resolution, retained if the Cage leaves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_by_source: Option<AbilitySourceContractV4>,
}

impl Hash for ObjectStateV4 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.is_token.hash(state);
        self.face_index.hash(state);
        self.effective_color_mask.hash(state);
        self.effective_subtype_ids.hash(state);
        if let Some(addition) = self.added_subtype_v1 {
            "added-subtype/v1".hash(state);
            addition.hash(state);
        }
        self.chosen_color.hash(state);
        self.entered_battlefield_turn.hash(state);
        self.ability_uses_this_turn.hash(state);
        self.skip_next_untap.hash(state);
        self.deathtouch_damage.hash(state);
        self.lifelink_keyword_counters.hash(state);
        self.goaded_by.hash(state);
        self.attached_to.hash(state);
        self.exiled_by.hash(state);
        self.ward_generic.hash(state);
        self.minimum_blockers_override.hash(state);
        self.landwalk_mask.hash(state);
        self.spell_cast_origin.hash(state);
        self.finalized_cast_binding.hash(state);
        if let Some(kicked) = self.variable_targeting_kicked {
            "variable_targeting_kicked/v1".hash(state);
            kicked.hash(state);
        }
        self.on_adventure.hash(state);
        if let Some(timestamp) = self.layer_timestamp {
            "layer_timestamp/v1".hash(state);
            timestamp.hash(state);
        }
        if let Some(timestamp) = self.lifelink_counter_timestamp {
            "lifelink_counter_timestamp/v1".hash(state);
            timestamp.hash(state);
        }
        if self.warped_v1 {
            "warped/v1".hash(state);
        }
        if self.convoked_creatures_v1 != 0 {
            "convoked-creatures/v1".hash(state);
            self.convoked_creatures_v1.hash(state);
        }
        if self.unearthed_v1 {
            "unearthed/v1".hash(state);
        }
        if self.time_counters_v1 != 0 {
            "time-counters/v1".hash(state);
            self.time_counters_v1.hash(state);
        }
        if self.enduring_enchantment_v1 {
            "enduring-enchantment/v1".hash(state);
        }
        if let Some(grants) = &self.melira_protection_v1 {
            "melira_protection/v1".hash(state);
            grants.hash(state);
        }
        if let Some(grants) = &self.skrelv_grants_v1 {
            "skrelv_grants/v1".hash(state);
            grants.hash(state);
        }
        if let Some(setting) = self.temporary_base_pt_v1 {
            "temporary-base-pt/v1".hash(state);
            setting.hash(state);
        }
        if let Some(timestamp) = self.animation_timestamp {
            "animation_timestamp/v1".hash(state);
            timestamp.hash(state);
        }
        if let Some(upgrade) = &self.creature_upgrade {
            "creature_upgrade/v1".hash(state);
            upgrade.hash(state);
        }
        if self.entered_battlefield_this_turn {
            "entered_battlefield_this_turn/v1".hash(state);
        }
        if let Some(face_down) = self.face_down_v1 {
            "face_down/v1".hash(state);
            face_down.hash(state);
        }
        if let Some(chosen) = self.kinship_type_v1 {
            "kinship-type/v1".hash(state);
            chosen.hash(state);
        }
        if self.copied_end_step_sacrifices_v1 != 0 {
            "copied-end-step-sacrifices/v1".hash(state);
            self.copied_end_step_sacrifices_v1.hash(state);
        }
        if self.copied_nightmare_v1 {
            "copied-nightmare/v1".hash(state);
            self.copied_nightmare_v1.hash(state);
        }
    }
}

impl ObjectStateV4 {
    pub fn from_card_def(card_def: u16) -> ObjectStateV4 {
        let def = &crate::card_def::CARD_DEFS[card_def as usize];
        let mut subtype_ids: Vec<u16> = def
            .subtypes
            .iter()
            .map(|subtype| subtype.stable_id())
            .collect();
        if def.changeling {
            subtype_ids.extend(
                crate::card_def::Subtype::CREATURE_TYPES
                    .iter()
                    .map(|subtype| subtype.stable_id()),
            );
        }
        subtype_ids.sort_unstable();
        subtype_ids.dedup();
        ObjectStateV4 {
            copied_end_step_sacrifices_v1: 0,
            copied_nightmare_v1: false,
            kinship_type_v1: None,
            is_token: def.is_token,
            face_index: 0,
            effective_color_mask: crate::card_def::mana_colors_mask(def.colors),
            effective_subtype_ids: subtype_ids,
            added_subtype_v1: None,
            chosen_color: None,
            entered_battlefield_turn: None,
            ability_uses_this_turn: Vec::new(),
            skip_next_untap: false,
            deathtouch_damage: false,
            lifelink_keyword_counters: 0,
            goaded_by: Vec::new(),
            attached_to: None,
            exiled_by: None,
            ward_generic: match def.ward_cost {
                Some(crate::card_def::WardCostDef::Generic(amount)) => u16::from(amount),
                // Observations carry only generic Ward amounts.
                Some(
                    crate::card_def::WardCostDef::CollectEvidence(_)
                    | crate::card_def::WardCostDef::BackFacePayLife(_)
                    | crate::card_def::WardCostDef::PayLife(_)
                    | crate::card_def::WardCostDef::DiscardCard,
                )
                | None => 0,
            },
            minimum_blockers_override: None,
            landwalk_mask: 0,
            spell_cast_origin: None,
            finalized_cast_binding: None,
            variable_targeting_kicked: None,
            layer_timestamp: None,
            lifelink_counter_timestamp: None,
            on_adventure: false,
            warped_v1: false,
            convoked_creatures_v1: 0,
            unearthed_v1: false,
            time_counters_v1: 0,
            enduring_enchantment_v1: false,
            animation_timestamp: None,
            temporary_base_pt_v1: None,
            creature_upgrade: None,
            skrelv_grants_v1: None,
            melira_protection_v1: None,
            entered_battlefield_this_turn: false,
            face_down_v1: None,
        }
    }

    pub fn reset_for_zone_change(&mut self, card_def: u16, to_zone: Zone, turn: u32) {
        // A token copy of a nontoken card stays a token in every zone, so
        // the state-based action can make it cease to exist (111.7).
        let was_token = self.is_token;
        let base = ObjectStateV4::from_card_def(card_def);
        *self = base;
        self.is_token |= was_token;
        if to_zone == Zone::Battlefield {
            self.entered_battlefield_turn = Some(turn);
            self.entered_battlefield_this_turn = cfg!(feature = "standard-magezero-fixtures");
        }
    }

    pub fn note_ability_use(&mut self, ability_kind: AbilityKindV4, ability_index: u16) {
        let key = (ability_kind, ability_index);
        match self
            .ability_uses_this_turn
            .binary_search_by_key(&key, |entry| (entry.ability_kind, entry.ability_index))
        {
            Ok(index) => {
                self.ability_uses_this_turn[index].uses =
                    self.ability_uses_this_turn[index].uses.saturating_add(1);
            }
            Err(index) => self.ability_uses_this_turn.insert(
                index,
                AbilityUseV4 {
                    ability_kind,
                    ability_index,
                    uses: 1,
                },
            ),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameObject {
    /// Index into the (not-yet-built) card database.
    pub card_def: u16,
    /// Debug-only display name; not used for gameplay logic.
    pub name: String,
    pub owner: PlayerId,
    pub controller: PlayerId,
    pub zone: Zone,
    pub tapped: bool,
    pub summoning_sick: bool,
    pub damage: u32,
    pub counters: Counters,
    pub attachments: Vec<ObjectId>,
    pub v4: ObjectStateV4,
    /// Immutable provenance for a virtual spell-copy object. Physical cards
    /// and tokens always carry `None`; the spell-copy allocator is the only
    /// production path that creates `Some`. This lives on the arena object,
    /// rather than only on a mutable stack item flag, so a restored state
    /// cannot turn a physical card into a copy (or vice versa) by flipping a
    /// single redundant boolean.
    #[serde(default)]
    pub spell_copy_origin: Option<SpellCopyOriginV4>,
    /// `Some(turn)` iff this card was Plotted (`PlotAbility`) on kernel
    /// round `turn` -- set by `engine::plot_spell`, read by
    /// `engine::is_plotted_castable_now` (castable from exile for free at
    /// sorcery speed, but never the same turn it was plotted). `None` for
    /// every card that has never been Plotted. Only Highway Robbery in this
    /// pool has `CardDef::plot_cost`, so this is `None` for every other
    /// card for the whole game.
    pub plotted_turn: Option<u32>,
    /// How many times this object has ever changed zones (CR 400.7's own
    /// `zoneChangeCounter` concept, ported deliberately -- see `engine::
    /// legal_blockers_for`'s sibling doc mentioning the reference engine's
    /// version). Bumped once per `event::commit_zone_change` call for this
    /// id, regardless of which zones. Read by `engine::PlayPermission::
    /// zone_change_generation`: a permission snapshots this value the
    /// instant it's granted, and is only ever honored while the object's
    /// *current* count still matches -- any further zone change (playing
    /// the card through the permission, or anything else) silently voids
    /// it, structurally, without this module needing to remember to remove
    /// the stale entry.
    pub zone_change_count: u32,
}

impl Hash for GameObject {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.card_def.hash(state);
        self.name.hash(state);
        self.owner.hash(state);
        self.controller.hash(state);
        self.zone.hash(state);
        self.tapped.hash(state);
        self.summoning_sick.hash(state);
        if let Ok(legacy) = u16::try_from(self.damage) {
            legacy.hash(state);
        } else {
            b"wide_marked_damage_v1".hash(state);
            self.damage.hash(state);
        }
        self.counters.hash(state);
        self.attachments.hash(state);
        self.v4.hash(state);
        self.spell_copy_origin.hash(state);
        self.plotted_turn.hash(state);
        self.zone_change_count.hash(state);
    }
}

impl GameObject {
    fn new_in_library(card_def: u16, name: String, owner: PlayerId) -> GameObject {
        GameObject {
            card_def,
            name,
            owner,
            controller: owner,
            zone: Zone::Library,
            tapped: false,
            summoning_sick: false,
            damage: 0,
            counters: Counters::default(),
            attachments: Vec::new(),
            v4: ObjectStateV4::from_card_def(card_def),
            spell_copy_origin: None,
            plotted_turn: None,
            zone_change_count: 0,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DungeonStateV4 {
    pub dungeon_id: Option<u16>,
    pub room_id: Option<u16>,
    /// Sorted, unique stable dungeon ids.
    pub completed_dungeons: Vec<u16>,
}

pub const UNDERCITY_DUNGEON_ID_V1: u16 = 1;

/// Stable room identity for the one exact dungeon currently supported by
/// the Pauper pool. The numeric ids are also stored in `DungeonStateV4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UndercityRoomV1 {
    SecretEntrance,
    Forge,
    LostWell,
    Trap,
    Arena,
    Stash,
    Archives,
    Catacombs,
    ThroneOfTheDeadThree,
}

impl UndercityRoomV1 {
    pub const fn stable_id(self) -> u16 {
        match self {
            UndercityRoomV1::SecretEntrance => 1,
            UndercityRoomV1::Forge => 2,
            UndercityRoomV1::LostWell => 3,
            UndercityRoomV1::Trap => 4,
            UndercityRoomV1::Arena => 5,
            UndercityRoomV1::Stash => 6,
            UndercityRoomV1::Archives => 7,
            UndercityRoomV1::Catacombs => 8,
            UndercityRoomV1::ThroneOfTheDeadThree => 9,
        }
    }

    pub fn from_stable_id(id: u16) -> Option<Self> {
        Some(match id {
            1 => UndercityRoomV1::SecretEntrance,
            2 => UndercityRoomV1::Forge,
            3 => UndercityRoomV1::LostWell,
            4 => UndercityRoomV1::Trap,
            5 => UndercityRoomV1::Arena,
            6 => UndercityRoomV1::Stash,
            7 => UndercityRoomV1::Archives,
            8 => UndercityRoomV1::Catacombs,
            9 => UndercityRoomV1::ThroneOfTheDeadThree,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InitiativeTriggerKindV1 {
    CombatTransfer,
    VentureAfterTaking,
    VentureAtUpkeep,
    UndercityRoom(UndercityRoomV1),
    UndercityRoomBoundV1 {
        room: UndercityRoomV1,
        entered_at: usize,
    },
}

impl InitiativeTriggerKindV1 {
    pub(crate) fn undercity_room(self) -> Option<UndercityRoomV1> {
        match self {
            Self::UndercityRoom(room) | Self::UndercityRoomBoundV1 { room, .. } => Some(room),
            _ => None,
        }
    }
}

/// Self-indexed provenance for one global Initiative or Undercity trigger.
/// The matching committed marker and historical designation source must both
/// survive snapshot/restore unchanged before this binding can reach a stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InitiativeTriggerBindingV1 {
    pub history_index: u32,
    pub player: PlayerId,
    pub source: AbilitySourceContractV4,
    pub kind: InitiativeTriggerKindV1,
}

/// Self-indexed provenance for one engine-owned monarch end-step draw
/// trigger (306.3), bound the same way `InitiativeTriggerBindingV1` binds
/// the undercity trigger. `source` is whichever object most recently made
/// `player` the monarch (Azure Fleet Admiral's own `AbilitySourceContractV4`
/// for the ETB grant, or the attacking creature's for a combat-damage
/// transfer -- see `engine::EngineState::monarch_source`); unlike
/// Initiative's Avenging-Hunter-only source, this is never validated
/// against one fixed card name. There is only one monarch trigger kind, so
/// no `kind` field is carried. The crown itself can also change hands by
/// combat damage without this binding at all (306.4 does not use the
/// stack): `engine::deal_combat_damage` mutates `GameState::monarch`
/// directly for that case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MonarchTriggerBindingV1 {
    pub history_index: u32,
    pub player: PlayerId,
    pub source: AbilitySourceContractV4,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PlayerState {
    pub life: i32,
    /// Index 0 = TOP of library. Drawing removes index 0.
    pub library: Vec<ObjectId>,
    /// Insertion order, oldest first; order is player-visible info in traces.
    pub hand: Vec<ObjectId>,
    /// Insertion order (order a permanent entered), not board position.
    pub battlefield: Vec<ObjectId>,
    /// Order matters (top of graveyard, Karmic Guide-style effects, etc).
    /// Last element is the most-recently-added (top).
    pub graveyard: Vec<ObjectId>,
    /// [W, U, B, R, G, C].
    pub mana_pool: [u8; 6],
    #[serde(
        default,
        skip_serializing_if = "crate::mana::RestrictedManaPoolV1::is_empty"
    )]
    pub restricted_mana_pool: crate::mana::RestrictedManaPoolV1,
    pub has_lost: bool,
    pub lands_played_this_turn: u8,
    /// Set by `event::commit` when a `Draw` was attempted against an empty
    /// library. Checked (and turned into `has_lost`) by
    /// `trigger::sba_fixed_point` (rule 704.5c).
    pub drew_from_empty: bool,
    /// Cards successfully drawn since the current turn began (both
    /// players' counters reset together at every `Step::Untap`, matching
    /// the reference engine's `DrawNthCardWatcher`, which is a
    /// whole-game-scoped watcher whose backing map is cleared once per
    /// turn boundary). Used by `trigger::TriggerCondition::DrawNth`
    /// (Sneaky Snacker: "whenever you draw your third card in a turn").
    pub draws_this_turn: u32,
    pub spells_cast_this_turn: u16,
    pub dungeon: DungeonStateV4,
    /// Poison counters (122.1f), given by toxic combat damage. Absent on the
    /// wire and in hashes while zero, so states without poison keep their
    /// bytes.
    #[serde(default, skip_serializing_if = "PoisonCountersV1::is_zero")]
    pub poison_counters: PoisonCountersV1,
    #[serde(
        default,
        skip_serializing_if = "crate::standard_legends_v1::PoisonPreventionV1::is_false"
    )]
    pub poison_prevention_v1: crate::standard_legends_v1::PoisonPreventionV1,
    /// Exact life gained, life lost and tokens created this turn (XMage's
    /// `PlayerGainedLifeWatcher`, `PlayerLostLifeWatcher` and
    /// `CreatedTokenWatcher`), read only by the XMage graph encoder
    /// (`xmage_graph_v1`). Reset with `draws_this_turn`; absent on the wire
    /// and in hashes while zero.
    #[serde(default, skip_serializing_if = "TurnTalliesV1::is_zero")]
    pub turn_tallies_v1: TurnTalliesV1,
}

/// A player's per-turn life and token tallies. Changes no rule; hashes
/// nothing while zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnTalliesV1 {
    pub life_gained: u32,
    pub life_lost: u32,
    pub tokens_created: u32,
}

impl TurnTalliesV1 {
    pub fn is_zero(&self) -> bool {
        *self == Self::default()
    }

    /// Adds a life change; a nonpositive amount adds nothing.
    pub(crate) fn note_life(&mut self, gained: i64, lost: i64) {
        let add = |tally: &mut u32, amount: i64| {
            *tally = tally.saturating_add(u32::try_from(amount.max(0)).unwrap_or(u32::MAX));
        };
        add(&mut self.life_gained, gained);
        add(&mut self.life_lost, lost);
    }
}

impl Hash for TurnTalliesV1 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if !self.is_zero() {
            "turn_tallies/v1".hash(state);
            (self.life_gained, self.life_lost, self.tokens_created).hash(state);
        }
    }
}

/// A player's poison counter count. Hashes nothing while zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PoisonCountersV1(pub u16);

impl PoisonCountersV1 {
    pub fn is_zero(&self) -> bool {
        self.0 == 0
    }
}

impl Hash for PoisonCountersV1 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if self.0 != 0 {
            "poison_counters/v1".hash(state);
            self.0.hash(state);
        }
    }
}

impl PlayerState {
    fn new(life: i32) -> PlayerState {
        PlayerState {
            life,
            library: Vec::new(),
            hand: Vec::new(),
            battlefield: Vec::new(),
            graveyard: Vec::new(),
            mana_pool: [0; 6],
            restricted_mana_pool: Default::default(),
            has_lost: false,
            lands_played_this_turn: 0,
            drew_from_empty: false,
            draws_this_turn: 0,
            spells_cast_this_turn: 0,
            dungeon: DungeonStateV4::default(),
            poison_counters: PoisonCountersV1::default(),
            poison_prevention_v1: Default::default(),
            turn_tallies_v1: TurnTalliesV1::default(),
        }
    }
}

/// Steps the RL decision stream actually visits (see golden-trace `phase`
/// field). Untap/Cleanup are included even though the reference engine
/// rarely stops for priority there, since the kernel still transitions
/// through them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Step {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Target {
    Object(ObjectId),
    Player(PlayerId),
    /// An exact spell or ability stack incarnation, distinct from its source.
    StackItem(StackItemId),
}

/// Publicly distinguishable origin of a stack item. This is stamped by the
/// creation path, not inferred from card text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StackItemKind {
    Spell,
    ActivatedAbility,
    TriggeredAbility,
    MadnessOffer,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CastMethodV4 {
    #[default]
    Normal,
    Alternative,
    Flashback,
    Madness,
    Plotted,
    Escape,
    Bestow,
    /// The alternative-characteristics form-1 cast: either a real Omen card
    /// (Sagu Wildling) or an Adventure card's named spell (Fang Dragon's
    /// Forktail Sweep) -- see `card_def::OmenDef`/`AdventureDef`. Shared
    /// rather than split into a separate `Adventure` variant so this enum
    /// (encoded by the frozen `flat_policy_v2.rs`) gains no new discriminant;
    /// every consumer that dispatches on this tag further distinguishes the
    /// two by which of `CardDef::omen`/`CardDef::adventure` the resolving
    /// source actually carries (mutually exclusive per card).
    Omen,
}

/// Independently frozen route by which a physical spell's immediately
/// preceding incarnation was authorized to enter the stack. Exile routes
/// are deliberately distinct: ordinary impulse permission, Plot, and
/// Madness share a zone but never share a cost or departure contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpellCastRouteV4 {
    Hand,
    GraveyardFlashback,
    ExilePermission {
        holder: PlayerId,
        permission_zone_change_count: u32,
    },
    Plotted {
        plotted_turn: u32,
    },
    Madness,
    GraveyardEscape,
    /// Casting an Adventure card's creature face straight from exile while
    /// `ObjectStateV4::on_adventure` is set -- see that flag's doc. Always
    /// `CastMethodV4::Normal`, deliberately distinct from
    /// `ExilePermission`: this permission is derived from the card's own
    /// incarnation-local flag rather than a separately granted/expiring
    /// `engine::PlayPermission`, and a card exiled by any other means never
    /// carries it.
    AdventureExile,
    /// Casting a card from its owner's graveyard under a "you may cast this
    /// card from your graveyard" grant held by the Standard catalog's card
    /// module (Case of the Uneaten Feast), for the grant's exact graveyard
    /// incarnation.
    GraveyardPermissionV1 {
        holder: PlayerId,
        permission_zone_change_count: u32,
    },
    ResolvingEffectV1 {
        holder: PlayerId,
        maximum_mana_value: Option<u16>,
    },
    /// Mosswood Dreadknight grants only its Adventure form from this exact graveyard incarnation.
    GraveyardAdventure {
        holder: PlayerId,
        permission_zone_change_count: u32,
    },
    ExileFreePermission {
        holder: PlayerId,
        permission_zone_change_count: u32,
    },
    /// Casting the top card of its owner's library under Mystic Forge or
    /// Bolas's Citadel, for the exact library incarnation.
    LibraryPermissionV1 {
        holder: PlayerId,
        permission_zone_change_count: u32,
    },
    GreatwurmGraveyardV1 {
        holder: PlayerId,
        graveyard_generation: u32,
    },
    SphinxLoreFlashbackV1 {
        installation: u64,
        holder: PlayerId,
        graveyard_generation: u32,
    },
    OmniscienceHandV1 {
        options_history_index: u64,
        holder: PlayerId,
        hand_generation: u32,
    },
    MuldrothaGraveyardV1 {
        options_history_index: u64,
    },
    TinybonesExileV72 {
        play_history_index: u64,
    },
    BeamMeUpV1,
    SnapcasterFlashbackV1,
    RetraceV1,
    /// Breach's escape chosen on a card that also has its own escape cost.
    BreachEscapeV1,
}

impl SpellCastRouteV4 {
    pub(crate) fn is_escape(self) -> bool {
        matches!(self, Self::GraveyardEscape | Self::BreachEscapeV1)
    }
}

/// Incarnation-local cast provenance stored on the physical source object
/// and copied into its stack source contract. `finalized_method` remains
/// `None` while 601.2's choices and payments are pending, then is stamped
/// exactly once after the definition-derived cost successfully commits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpellCastOriginV4 {
    pub origin_zone: Zone,
    pub origin_zone_change_count: u32,
    pub route: SpellCastRouteV4,
    pub finalized_method: Option<CastMethodV4>,
}

/// Immutable provenance of a virtual spell-copy arena object. The parent
/// binding is historical: once the parent leaves the stack its live zone
/// generation may advance, while this record continues to identify exactly
/// which stack incarnation produced the copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpellCopyOriginV4 {
    pub parent: ObjectId,
    pub parent_card_def: u16,
    pub parent_owner: PlayerId,
    pub parent_controller: PlayerId,
    pub parent_stack_zone_change_count: u32,
    /// Whether the immediate parent arena object was itself a virtual copy.
    /// This redundant immutable bit lets descendants validate ancestry even
    /// after that parent has ceased and no stack item remains to carry an
    /// `is_copy` flag.
    pub parent_was_copy: bool,
    #[serde(
        default,
        skip_serializing_if = "crate::source_type_hexproof_v1::SourceTypeProjectionV1::is_empty"
    )]
    pub source_types_v1: crate::source_type_hexproof_v1::SourceTypeProjectionV1,
}

/// Exact source identity owned by a spell stack item. A triggered ability
/// created by that spell while it remains on the stack carries the same
/// contract as producer provenance; other abilities carry `None`. Every
/// spell, including a transient cast placeholder and a virtual copy, carries
/// `Some` captured after its source entered the stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StackSourceContractV4 {
    pub source: ObjectId,
    pub card_def: u16,
    pub owner: PlayerId,
    pub controller: PlayerId,
    pub zone: Zone,
    pub zone_change_count: u32,
    pub spell_copy_origin: Option<SpellCopyOriginV4>,
    pub spell_cast_origin: Option<SpellCastOriginV4>,
    pub cast_method: CastMethodV4,
    /// Duplicate of the source object's finalized dynamic cast choices.
    /// Pending placeholders and virtual copies retain `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finalized_cast_binding: Option<FinalizedCastBindingV1>,
}

impl StackSourceContractV4 {
    pub(crate) fn breach_escape(self) -> bool {
        self.spell_cast_origin
            .is_some_and(|o| o.route == SpellCastRouteV4::BreachEscapeV1)
    }
}

impl StackSourceContractV4 {
    pub fn capture(
        state: &GameState,
        source: ObjectId,
        cast_method: CastMethodV4,
    ) -> StackSourceContractV4 {
        let object = state.objects.get(source);
        StackSourceContractV4 {
            source,
            card_def: object.card_def,
            owner: object.owner,
            controller: object.controller,
            zone: object.zone,
            zone_change_count: object.zone_change_count,
            spell_copy_origin: object.spell_copy_origin,
            spell_cast_origin: object.v4.spell_cast_origin,
            cast_method,
            finalized_cast_binding: object.v4.finalized_cast_binding,
        }
    }
}

/// Exact exiled-card incarnation that owns a Madness offer on the stack.
/// This is deliberately separate from [`StackSourceContractV4`]: the latter
/// describes a spell after 601.2a has moved it to the stack, while a Madness
/// offer is a triggered ability whose physical source must remain in exile
/// until the offer is accepted or declined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MadnessOfferSourceContractV4 {
    pub source: ObjectId,
    pub card_def: u16,
    pub owner: PlayerId,
    pub controller: PlayerId,
    pub zone: Zone,
    pub zone_change_count: u32,
}

impl MadnessOfferSourceContractV4 {
    pub fn capture(state: &GameState, source: ObjectId) -> MadnessOfferSourceContractV4 {
        let object = state.objects.get(source);
        MadnessOfferSourceContractV4 {
            source,
            card_def: object.card_def,
            owner: object.owner,
            controller: object.controller,
            zone: object.zone,
            zone_change_count: object.zone_change_count,
        }
    }
}

/// Frozen source identity for a non-Madness triggered or activated ability.
/// The physical card may legally change zones, or even be cast again, while
/// the ability remains on the stack. This contract authenticates the
/// definition, owner, controller, zone, generation, and attachment at
/// creation without requiring the historical incarnation to remain live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AbilitySourceContractV4 {
    pub source: ObjectId,
    pub card_def: u16,
    pub owner: PlayerId,
    pub controller: PlayerId,
    pub zone: Zone,
    pub zone_change_count: u32,
    /// Exact host relation at trigger or activation creation. This is LKI,
    /// not a claim that the source remains attached while the ability waits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attached_to: Option<ObjectLinkV4>,
}

impl AbilitySourceContractV4 {
    pub fn capture(state: &GameState, source: ObjectId) -> AbilitySourceContractV4 {
        let object = state.objects.get(source);
        AbilitySourceContractV4 {
            source,
            card_def: object.card_def,
            owner: object.owner,
            controller: object.controller,
            zone: object.zone,
            zone_change_count: object.zone_change_count,
            attached_to: object.v4.attached_to,
        }
    }
}

/// One card exiled by an exact historical source incarnation and still
/// eligible for that incarnation's linked leave-the-battlefield return.
/// The source may move while its leave trigger waits, and the exiled arena
/// id may later represent a different incarnation, so both generations are
/// frozen independently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LinkedExileRecordV4 {
    pub source: AbilitySourceContractV4,
    pub exiled: ObjectId,
    pub exiled_card_def: u16,
    pub exiled_owner: PlayerId,
    pub exiled_zone_change_count: u32,
}

/// Historical identity of one object used to pay a cost. It belongs to the
/// stack incarnation and must not follow the arena object through later zone
/// changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PaidCostRefV4 {
    pub object: ObjectId,
    pub card_def: u16,
    pub owner: PlayerId,
    pub controller: PlayerId,
    /// Zone and generation immediately after the cost finished moving the
    /// object. These are historical provenance, not a live object lookup.
    pub zone: Zone,
    pub zone_change_count: u32,
    /// P0/P1 bitmask frozen at payment time. Public payment destinations are
    /// visible to both seats; hidden destinations retain only observers who
    /// actually knew that exact incarnation.
    pub visible_to_mask: u8,
    /// Last-known effective power for a cost that explicitly binds a chosen
    /// creature. Battlefield bindings are refreshed immediately before that
    /// exact incarnation leaves; hand-card bindings retain printed power.
    /// Other costs leave this absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_lki: Option<i32>,
}

/// Dynamic cast choices whose exact values must remain independently bound
/// to a physical spell's source incarnation. The optional creature reference
/// is used by additional costs that choose a controlled creature or reveal a
/// creature card from hand; its power is refreshed as LKI immediately before
/// that exact battlefield incarnation leaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinalizedCastBindingV1 {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub omniscience_cast_v1: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sphinx_lore_cast_v1: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub greatwurm_payment_v1: Option<u64>,
    pub x_value: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen_creature_cost: Option<PaidCostRefV4>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variable_targeting_kicked: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mandatory_additional_cost: Option<crate::engine::mandatory_cast_cost_v1::PaidV1>,
}

impl std::hash::Hash for FinalizedCastBindingV1 {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.x_value.hash(state);
        self.chosen_creature_cost.hash(state);
        if let Some(index) = self.greatwurm_payment_v1 {
            "greatwurm_payment/v1".hash(state);
            index.hash(state);
        }
        if let Some(choice) = self.mandatory_additional_cost {
            "mandatory_additional_cost/v1".hash(state);
            choice.hash(state);
        }
        if let Some(kicked) = self.variable_targeting_kicked {
            "variable_targeting_kicked/v1".hash(state);
            kicked.hash(state);
        }
        if let Some(index) = self.omniscience_cast_v1 {
            "omniscience_cast/v1".hash(state);
            index.hash(state);
        }
        if let Some(index) = self.sphinx_lore_cast_v1 {
            "sphinx_lore_cast/v1".hash(state);
            index.hash(state);
        }
    }
}

/// Historical contract for one announced stack target. Unlike the live
/// `Target` convenience vector, an object target freezes every field needed
/// to identify the exact CR 400.7 incarnation even if that arena id later
/// leaves and re-enters a zone before resolution. Stack observations project
/// this record, never the potentially newer live object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StackTargetContractV4 {
    Player(PlayerId),
    Object {
        object: ObjectId,
        card_def: u16,
        owner: PlayerId,
        controller: PlayerId,
        zone: Zone,
        zone_change_count: u32,
        #[serde(default)]
        spell_copy_origin: Option<SpellCopyOriginV4>,
    },
    StackItem {
        stack_item_id: StackItemId,
        source: ObjectId,
        card_def: u16,
        owner: PlayerId,
        controller: PlayerId,
        source_zone: Zone,
        source_zone_change_count: u32,
        kind: StackItemKind,
    },
}

impl StackTargetContractV4 {
    pub fn capture(state: &GameState, target: Target) -> StackTargetContractV4 {
        match target {
            Target::StackItem(stack_item_id) => {
                let item = state
                    .stack
                    .iter()
                    .find(|item| item.v4.stack_item_id == stack_item_id)
                    .expect("captured stack target exists");
                let (card_def, owner, source_zone, source_zone_change_count) =
                    if let Some(source) = item.v4.ability_source_contract {
                        (
                            source.card_def,
                            source.owner,
                            source.zone,
                            source.zone_change_count,
                        )
                    } else {
                        let source = item
                            .v4
                            .source_contract
                            .expect("spell stack target has provenance");
                        (
                            source.card_def,
                            source.owner,
                            Zone::Stack,
                            source.zone_change_count,
                        )
                    };
                StackTargetContractV4::StackItem {
                    stack_item_id,
                    source: item.source,
                    card_def,
                    owner,
                    controller: item.controller,
                    source_zone,
                    source_zone_change_count,
                    kind: item.kind,
                }
            }
            Target::Player(player) => StackTargetContractV4::Player(player),
            Target::Object(object) => {
                let live = state.objects.get(object);
                StackTargetContractV4::Object {
                    object,
                    card_def: live.card_def,
                    owner: live.owner,
                    controller: live.controller,
                    zone: live.zone,
                    zone_change_count: live.zone_change_count,
                    spell_copy_origin: live.spell_copy_origin,
                }
            }
        }
    }

    pub const fn target(self) -> Target {
        match self {
            StackTargetContractV4::StackItem { stack_item_id, .. } => {
                Target::StackItem(stack_item_id)
            }
            StackTargetContractV4::Player(player) => Target::Player(player),
            StackTargetContractV4::Object { object, .. } => Target::Object(object),
        }
    }
}

/// Validates immutable target provenance without asking whether the target is
/// still legal now. A later incarnation is an ordinary stale target and may
/// fizzle; a contract from the future, an impossible announcement zone, or a
/// same-incarnation zone disagreement is malformed state and must fail closed.
/// Controller is deliberately historical only: control can change without a
/// zone change, so comparing it with the live object would reject valid games.
pub fn stack_target_contract_is_structurally_valid(
    state: &GameState,
    spec: TargetSpec,
    target_index: usize,
    target: Target,
    contract: StackTargetContractV4,
) -> bool {
    stack_target_contract_shape(state, spec, target_index, target, contract, false)
}

/// Only a full native Storm snapshot can retain historical targets without
/// reading a later hidden printing. Owner, generation, kind and current stack
/// identity still use the ordinary structural checks below.
pub(crate) fn stack_target_contract_for_storm_snapshot(
    state: &GameState,
    spell: &StackItem,
    spec: TargetSpec,
    target_index: usize,
    target: Target,
    contract: StackTargetContractV4,
) -> bool {
    crate::effect::thousand_year_storm_v1::owns_snapshot(state, spell)
        && spell.targets.get(target_index) == Some(&target)
        && spell.v4.target_contracts.get(target_index) == Some(&contract)
        && stack_target_contract_shape(state, spec, target_index, target, contract, true)
}

pub(crate) fn stack_target_contract_for_sampled_snapshot(
    state: &GameState,
    item: &StackItem,
    spec: TargetSpec,
    slot: usize,
    target: Target,
    contract: StackTargetContractV4,
) -> bool {
    crate::sampled_history_v1::object_target_face(state, item, slot, contract).is_some()
        && stack_target_contract_shape(state, spec, slot, target, contract, true)
}

fn stack_target_contract_shape(
    state: &GameState,
    spec: TargetSpec,
    target_index: usize,
    target: Target,
    contract: StackTargetContractV4,
    historical_storm: bool,
) -> bool {
    if contract.target() != target {
        return false;
    }
    if let StackTargetContractV4::StackItem {
        stack_item_id,
        source,
        card_def,
        owner,
        source_zone_change_count,
        kind,
        ..
    } = contract
    {
        let allowed =
            matches!(spec, TargetSpec::StackObject)
                || (matches!(
                    spec,
                    TargetSpec::StackAbility | TargetSpec::UpToOneStackAbility
                ) && matches!(
                    kind,
                    StackItemKind::ActivatedAbility | StackItemKind::TriggeredAbility
                ))
                || (spec == TargetSpec::StandardV1(
                    crate::standard_cards_v1::StandardTargetV1::TriggeredAbilityOrColorlessSpellV1,
                ) && kind == StackItemKind::TriggeredAbility);
        return allowed
            && target_index == 0
            && stack_item_id.0 > 0
            && stack_item_id.0 <= state.engine.next_stack_item_id
            && state.objects.try_get(source).is_some_and(|live| {
                (live.card_def == card_def
                    || crate::standard_cards_v1::had_card_def(
                        state,
                        source,
                        source_zone_change_count,
                        card_def,
                    )
                    || historical_storm && live.zone_change_count > source_zone_change_count)
                    && live.owner == owner
                    && live.zone_change_count >= source_zone_change_count
            })
            && state
                .stack
                .iter()
                .find(|item| item.v4.stack_item_id == stack_item_id)
                .is_none_or(|_| StackTargetContractV4::capture(state, target) == contract);
    }
    if let TargetSpec::StandardV1(filter) = spec {
        if target_index >= usize::from(filter.counts().0) {
            return false;
        }
        let matches_kind = match &contract {
            StackTargetContractV4::Object { zone, .. } => {
                crate::standard_cards_v1::target_zone_allows(filter, *zone)
            }
            StackTargetContractV4::StackItem { .. } => false,
            StackTargetContractV4::Player(_) => {
                matches!(
                    filter,
                    crate::standard_cards_v1::StandardTargetV1::UpToTwoAnyTargets
                        | crate::standard_cards_v1::StandardTargetV1::OneOrTwoAnyTargetsV1
                        | crate::standard_cards_v1::StandardTargetV1::OneToThreeDistinctAnyTargetsV1
                        | crate::standard_cards_v1::StandardTargetV1::DividedTwoDamageAnyTargetsV1
                ) || filter.slot_kind(target_index) == Some(None)
                    || crate::eternal_cube_c1c_v1::targets::slot_takes_player(filter, target_index)
                    || crate::eternal_cube_c1b_v1::targets::slot_takes_player(filter, target_index)
                    || crate::eternal_cube_c9a_v1::targets::slot_takes_player(filter, target_index)
            }
        };
        if !matches_kind {
            return false;
        }
    }
    let shape_is_valid = matches!(spec, TargetSpec::StandardV1(_))
        || matches!(
            (spec, target_index, contract),
            (
                TargetSpec::KickerControlledCreatures,
                _,
                StackTargetContractV4::Object {
                    zone: Zone::Battlefield,
                    ..
                }
            )
        )
        || matches!(
            (spec, target_index, contract),
            (
                TargetSpec::ArtifactOrEnchantmentThenPlayer,
                0,
                StackTargetContractV4::Object {
                    zone: Zone::Battlefield,
                    ..
                }
            ) | (
                TargetSpec::ArtifactOrEnchantmentThenPlayer,
                1,
                StackTargetContractV4::Player(_)
            ) | (
                TargetSpec::CounterDistribution,
                _,
                StackTargetContractV4::Object {
                    zone: Zone::Battlefield,
                    ..
                }
            ) | (
                TargetSpec::AnyPlayer
                    | TargetSpec::AnyTarget
                    | TargetSpec::PlayerThenTheirCreature
                    | TargetSpec::TargetOpponent,
                0,
                StackTargetContractV4::Player(_),
            ) | (
                TargetSpec::UpToTwoPlayers,
                0 | 1,
                StackTargetContractV4::Player(_),
            ) | (
                TargetSpec::PlayerThenTheirCreature,
                1,
                StackTargetContractV4::Object {
                    zone: Zone::Battlefield,
                    ..
                },
            ) | (
                TargetSpec::AnyTarget
                    | TargetSpec::AnyPermanent
                    | TargetSpec::BluePermanent
                    | TargetSpec::RedPermanent
                    | TargetSpec::NonlandPermanent
                    | TargetSpec::Creature
                    | TargetSpec::CreatureOtherThanSource
                    | TargetSpec::NonlegendaryCreature
                    | TargetSpec::NonblackCreature
                    | TargetSpec::ArtifactPermanent
                    | TargetSpec::EnchantmentPermanent
                    | TargetSpec::ControlledCreature
                    | TargetSpec::UpToOneOtherControlledPermanent
                    | TargetSpec::OpponentControlledCreature
                    | TargetSpec::UpToOneTappedCreature
                    | TargetSpec::ControlledNoncreatureArtifactPermanent
                    | TargetSpec::CreatureWithStunCounter
                    | TargetSpec::LegendaryCreature
                    | TargetSpec::OpponentArtifactEnchantmentOrNonbasicLand
                    | TargetSpec::NoncreatureArtifactPermanent
                    | TargetSpec::Land
                    | TargetSpec::OpponentArtifactOrEnchantmentPermanent
                    | TargetSpec::ArtifactOrEnchantmentPermanent
                    | TargetSpec::AttackingOrBlockingCreature
                    | TargetSpec::AnotherArtifactOrCreature
                    | TargetSpec::AnotherCreatureOrPlaneswalker
                    | TargetSpec::CreatureOrPlaneswalker
                    | TargetSpec::ArtifactEnchantmentOrFlyingCreature
                    | TargetSpec::ArtifactEnchantmentOrCreaturePowerAtLeastFour
                    | TargetSpec::OpponentNonlandPermanent
                    | TargetSpec::CreaturePowerPlusToughnessAtMostFive
                    | TargetSpec::NonartifactCreature
                    | TargetSpec::UpToOneOtherCreature
                    | TargetSpec::AnotherAttackingCreature
                    | TargetSpec::ArtifactCreatureEnchantmentOrPlaneswalker
                    | TargetSpec::NonOutlawCreature
                    | TargetSpec::CreatureToughnessAtLeastFour
                    | TargetSpec::CreatureEnchantmentOrPlaneswalker
                    | TargetSpec::AnotherControlledCreature
                    | TargetSpec::AnotherControlledNonlandPermanent
                    | TargetSpec::ControlledCreatureWithSubtype(_)
                    | TargetSpec::AttackingCreatureWithSubtype(_)
                    | TargetSpec::ControlledPermanentWithAnySubtype(_)
                    | TargetSpec::AttackingCreature,
                0,
                StackTargetContractV4::Object {
                    zone: Zone::Battlefield,
                    ..
                },
            ) | (
                TargetSpec::TwoCreaturesWithDifferentControllers
                    | TargetSpec::UpToTwoCreatures
                    | TargetSpec::CreatureThenUpToOneAttachedEquipment
                    | TargetSpec::UpToTwoOtherCreaturesDifferentControllers
                    | TargetSpec::UpToTwoOtherControlledCreatures
                    | TargetSpec::ExactlyTwoArtifactPermanents
                    | TargetSpec::ControlledCreatureThenOpponentCreature
                    | TargetSpec::ControlledCreatureThenOpponentCreatureOrPlaneswalker,
                0 | 1,
                StackTargetContractV4::Object {
                    zone: Zone::Battlefield,
                    ..
                },
            ) | (
                TargetSpec::CreatureOrLandCardInGraveyard
                    | TargetSpec::CreatureCardInOwnGraveyard
                    | TargetSpec::NonlandPermanentCardInOwnGraveyardManaValueAtMost(_)
                    | TargetSpec::CreatureCardInOwnGraveyardManaValueAtMost(_)
                    | TargetSpec::CreatureCardInOwnGraveyardManaValueAtMostSourcePower
                    | TargetSpec::AnotherNonBearCreatureCardInOwnGraveyardManaValueAtMost(_)
                    | TargetSpec::PermanentCardInOwnGraveyard
                    | TargetSpec::CardInOwnGraveyardWithAnySubtype(_),
                0,
                StackTargetContractV4::Object {
                    zone: Zone::Graveyard,
                    ..
                },
            ) | (
                TargetSpec::UpToTwoCreatureCardsInOwnGraveyard,
                0 | 1,
                StackTargetContractV4::Object {
                    zone: Zone::Graveyard,
                    ..
                },
            ) | (
                TargetSpec::UpToTwoCardsInGraveyards | TargetSpec::UpToTwoCardsInSingleGraveyard,
                0 | 1,
                StackTargetContractV4::Object {
                    zone: Zone::Graveyard,
                    ..
                },
            ) | (
                TargetSpec::UpToOneCardInGraveyards | TargetSpec::CardInGraveyards,
                0,
                StackTargetContractV4::Object {
                    zone: Zone::Graveyard,
                    ..
                },
            ) | (
                TargetSpec::AnySpellOnStack
                    | TargetSpec::InstantSpellOnStack
                    | TargetSpec::BlueSpellOnStack
                    | TargetSpec::RedSpellOnStack
                    | TargetSpec::ArtifactOrEnchantmentSpellOnStack
                    | TargetSpec::SorcerySpellOnStack
                    | TargetSpec::NoncreatureSpellOnStack
                    | TargetSpec::CreatureSpellOnStack
                    | TargetSpec::ArtifactSpellOnStack
                    | TargetSpec::SpellManaValueAtMostControlledSubtypes { .. }
                    | TargetSpec::SpellYouDontControl
                    | TargetSpec::SpellWithManaValueV1(_),
                0,
                StackTargetContractV4::Object {
                    zone: Zone::Stack,
                    ..
                },
            )
        );
    if !shape_is_valid {
        return false;
    }
    let StackTargetContractV4::Object {
        object,
        card_def,
        owner,
        zone,
        zone_change_count,
        spell_copy_origin,
        ..
    } = contract
    else {
        return true;
    };
    state.objects.try_get(object).is_some_and(|live| {
        (live.card_def == card_def
            || crate::standard_cards_v1::had_card_def(state, object, zone_change_count, card_def)
            || historical_storm && live.zone_change_count > zone_change_count)
            && live.owner == owner
            && live.spell_copy_origin == spell_copy_origin
            && if spell_copy_origin.is_some() && zone == Zone::Stack {
                live.zone == Zone::Stack && zone_change_count == live.zone_change_count
            } else if spell_copy_origin.is_some() {
                // 707.10f: a resolved permanent spell copy is a token on the
                // battlefield. It keeps its immutable copy provenance. Its
                // constructors allocate it at generation zero on the stack,
                // so its one battlefield generation is one, and a token never
                // re-enters: a later live generation is an ordinary stale
                // target.
                zone == Zone::Battlefield
                    && zone_change_count == 1
                    && live.v4.is_token
                    && live.zone_change_count >= 1
                    && (live.zone_change_count != 1 || live.zone == Zone::Battlefield)
            } else {
                zone_change_count <= live.zone_change_count
                    && (zone_change_count != live.zone_change_count || zone == live.zone)
            }
    })
}

/// Cast/payment provenance that belongs to the stack incarnation, not the
/// underlying card object. Abilities use `cast_method: None`; spells always
/// carry an explicit method (ordinary casts are `Some(Normal)`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StackStateV4 {
    /// Private deterministic identity of this exact stack incarnation.
    /// Public stack and policy schemas deliberately continue to use their
    /// frozen positional representation.
    #[serde(default)]
    pub stack_item_id: StackItemId,
    pub cast_method: Option<CastMethodV4>,
    pub face_index: u8,
    pub x_value: u16,
    pub paid_cost_refs: Vec<PaidCostRefV4>,
    /// Exact source incarnation for a spell stack item, also copied onto a
    /// triggered ability produced by that spell before it leaves the stack.
    /// This is internal full-state provenance and intentionally does not
    /// alter public stack, observation, action, or policy schemas.
    #[serde(default)]
    pub source_contract: Option<StackSourceContractV4>,
    /// Exact exiled source incarnation for a Madness-offer triggered ability.
    /// `None` for spells and every other ability kind. Internal full-state
    /// provenance only; public observation/action/policy shapes are unchanged.
    #[serde(default)]
    pub madness_source_contract: Option<MadnessOfferSourceContractV4>,
    /// Target specification selected for this stack item (mode-aware for a
    /// spell, definition-owned for an activation). `None` only for untargeted
    /// abilities/triggers and the transient cast placeholder before 601.2c.
    #[serde(default)]
    pub target_spec: Option<crate::card_def::TargetSpec>,
    /// Announced targets in printed order with full historical identities.
    /// Kept internal to full state/snapshots; public wire shapes are unchanged.
    #[serde(default)]
    pub target_contracts: Vec<StackTargetContractV4>,
    /// Definition-owned index for an activated ability stack item. This is
    /// internal provenance used to validate its target specification at
    /// resolution; public stack/action schemas remain unchanged.
    #[serde(default)]
    pub activated_ability_index: Option<u8>,
    /// Exact hidden-zone source incarnation revealed for an activated
    /// ability. Ninjutsu freezes this link while the ability is on the
    /// stack; if that incarnation leaves the hand, resolution has no effect.
    /// Other abilities retain `None`.
    #[serde(default)]
    pub hidden_ability_source: Option<ObjectLinkV4>,
    /// Historical source incarnation for a definition-owned triggered or
    /// activated ability. Unlike a spell source, it need not remain live in
    /// its captured zone while the ability waits or resolves.
    #[serde(default)]
    pub ability_source_contract: Option<AbilitySourceContractV4>,
    /// Historical source that granted this ability: attached Equipment,
    /// an exiled activated-ability donor, or the host's earlier upgrading
    /// activation. `None` for printed, non-granted abilities and spells.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub granted_by: Option<AbilitySourceContractV4>,
    #[serde(
        default,
        skip_serializing_if = "crate::cauldron_grants_v1::CauldronGrantRecordV1::is_empty"
    )]
    pub cauldron_grant: crate::cauldron_grants_v1::CauldronGrantRecordV1,
    /// Physical source and text-producing card for a layer-3 ability.
    /// Public schemas refuse this unrepresented producer.
    #[serde(
        default,
        skip_serializing_if = "crate::full_text_v1::FullTextActivationRecordV1::is_empty"
    )]
    pub full_text_activation_v1: crate::full_text_v1::FullTextActivationRecordV1,
    /// Optional additional cost actually paid for this exact cast or the
    /// triggered ability produced by it. Internal cast provenance only;
    /// existing public stack schemas continue to expose the associated
    /// physical payments through `paid_cost_refs`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optional_additional_cost_paid: Option<crate::card_def::OptionalAdditionalCostDef>,
    #[serde(
        default,
        skip_serializing_if = "crate::eternal_premodern_p2b_v1::BattlemageKickersV1::is_empty"
    )]
    pub battlemage_kickers_v1: crate::eternal_premodern_p2b_v1::BattlemageKickersV1,
    /// Mana spent to cast this spell (CR 601.2h), recorded only for a
    /// definition with `CardDef::records_mana_spent` (Memory Deluge's "X is
    /// the amount of mana spent to cast this spell"). Zero, and absent from
    /// serialized state, for every other stack item.
    #[serde(default, skip_serializing_if = "ManaSpentV1::is_zero")]
    pub mana_spent: ManaSpentV1,
    /// Live ownership after the bounded paid look begins. Empty preserves old bytes and Hash.
    #[serde(default, skip_serializing_if = "SquadRallierStartedV1::is_empty")]
    pub squad_rallier_started_v1: SquadRallierStartedV1,
    #[serde(default, skip_serializing_if = "FrenziedGoblinStartedV1::is_empty")]
    pub frenzied_goblin_started_v1: FrenziedGoblinStartedV1,
    #[serde(default, skip_serializing_if = "FrenziedGoblinPublicationV1::is_empty")]
    pub frenzied_goblin_publication_v1: FrenziedGoblinPublicationV1,
    /// Empty contributes neither serialized bytes nor Hash input.
    #[serde(default, skip_serializing_if = "VampireGourmandStartedV1::is_empty")]
    pub vampire_gourmand_started_v1: VampireGourmandStartedV1,
    #[serde(default, skip_serializing_if = "GorehornPublishedV1::is_empty")]
    pub gorehorn_published_v1: GorehornPublishedV1,
    #[serde(default, skip_serializing_if = "DrakusethPublishedV76::is_empty")]
    pub drakuseth_published_v76: DrakusethPublishedV76,
    #[serde(default, skip_serializing_if = "CrystalPreventionStartedV1::is_empty")]
    pub crystal_prevention_started_v1: CrystalPreventionStartedV1,
    #[serde(default, skip_serializing_if = "FixedDamagePaidV3::is_empty")]
    pub fixed_damage_paid_v3: FixedDamagePaidV3,
    #[serde(default, skip_serializing_if = "EquipmentDamagePublishedV4::is_empty")]
    pub equipment_damage_published_v4: EquipmentDamagePublishedV4,
    /// Intrinsic started custody; absence preserves predecessor bytes and Hash input.
    #[serde(default, skip_serializing_if = "InspirationStartedV1::is_empty")]
    pub inspiration_started_v1: InspirationStartedV1,
    #[serde(default, skip_serializing_if = "HighSocietyHunterStartedV45::is_empty")]
    pub high_society_hunter_started_v45: HighSocietyHunterStartedV45,
    #[serde(default, skip_serializing_if = "BombardmentLkiV1::is_empty")]
    pub bombardment_lki_v1: BombardmentLkiV1,
    #[serde(default, skip_serializing_if = "VialMetamorphPaidV1::is_empty")]
    pub vial_metamorph_paid_v1: VialMetamorphPaidV1,
}

/// Native paid Vial index. Absence preserves the historical bytes and Hash.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct VialMetamorphPaidV1(pub(crate) Option<usize>);

impl VialMetamorphPaidV1 {
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}

impl Hash for VialMetamorphPaidV1 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(at) = self.0 {
            b"vial-metamorph-paid/v1".hash(state);
            at.hash(state);
        }
    }
}

/// Native paid Bombardment activations after the departure-LKI contract.
/// Older stack rows write neither serialized bytes nor a hash domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BombardmentPaidV1 {
    pub sacrifice_at: u32,
    pub move_at: u32,
    pub cost: PaidCostRefV4,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BombardmentLkiV1(pub Option<BombardmentPaidV1>);
impl BombardmentLkiV1 {
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}
impl Hash for BombardmentLkiV1 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(paid) = self.0 {
            b"bombardment-lki/v1".hash(state);
            paid.hash(state);
        }
    }
}

/// Empty writes no historical bytes or Hash domain. The pointer owns one
/// original Hunter publication after its real engine removal has started.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct HighSocietyHunterStartedV45(pub Option<u64>);
impl HighSocietyHunterStartedV45 {
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}
impl Hash for HighSocietyHunterStartedV45 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(index) = self.0 {
            "high-society-hunter-started/v45".hash(state);
            index.hash(state);
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct InspirationStartedV1(pub Option<u32>);
impl InspirationStartedV1 {
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}
impl Hash for InspirationStartedV1 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(index) = self.0 {
            "inspiration-started/v1".hash(state);
            index.hash(state);
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EquipmentDamagePublishedV4(pub Option<u32>);
impl EquipmentDamagePublishedV4 {
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}
impl Hash for EquipmentDamagePublishedV4 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(index) = self.0 {
            "equipment-damage-publication/v4".hash(state);
            index.hash(state);
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct GorehornPublishedV1(pub Option<u32>);
impl GorehornPublishedV1 {
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}
impl Hash for GorehornPublishedV1 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(index) = self.0 {
            "gorehorn-publication/v1".hash(state);
            index.hash(state);
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DrakusethPublishedV76(pub Option<u32>);
impl DrakusethPublishedV76 {
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}
impl Hash for DrakusethPublishedV76 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(index) = self.0 {
            "drakuseth-publication/v76".hash(state);
            index.hash(state);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SquadRallierStartedBindingV1 {
    pub stack_item_id: StackItemId,
    pub source: AbilitySourceContractV4,
    pub first_receipt_history_index: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SquadRallierStartedV1(pub Option<SquadRallierStartedBindingV1>);

impl SquadRallierStartedV1 {
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}

impl Hash for SquadRallierStartedV1 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(binding) = self.0 {
            "squad-rallier-started/v1".hash(state);
            binding.hash(state);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FrenziedGoblinStartedBindingV1 {
    pub stack_item_id: StackItemId,
    pub source: AbilitySourceContractV4,
    pub first_receipt_history_index: u32,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct FrenziedGoblinStartedV1(pub Option<FrenziedGoblinStartedBindingV1>);
impl FrenziedGoblinStartedV1 {
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}
impl Hash for FrenziedGoblinStartedV1 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(binding) = self.0 {
            "frenzied-goblin-started/v1".hash(state);
            binding.hash(state);
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct FrenziedGoblinPublicationV1(pub Option<u32>);
impl FrenziedGoblinPublicationV1 {
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}
impl Hash for FrenziedGoblinPublicationV1 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(index) = self.0 {
            "frenzied-goblin-publication/v1".hash(state);
            index.hash(state);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VampireGourmandStartedBindingV1 {
    pub stack_item_id: StackItemId,
    pub source: AbilitySourceContractV4,
    pub first_receipt_history_index: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct VampireGourmandStartedV1(pub Option<VampireGourmandStartedBindingV1>);

impl VampireGourmandStartedV1 {
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}

impl Hash for VampireGourmandStartedV1 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(binding) = self.0 {
            "vampire-gourmand-started/v1".hash(state);
            binding.hash(state);
        }
    }
}

/// Mana spent to cast a spell. Zero contributes nothing to the in-process
/// `Hash`, so stack items that never record it keep their prior
/// `GameState::state_hash`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CrystalPreventionStartedV1(pub Option<u32>);
impl CrystalPreventionStartedV1 {
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}
impl Hash for CrystalPreventionStartedV1 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(index) = self.0 {
            "crystal-prevention-started/v1".hash(state);
            index.hash(state);
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct FixedDamagePaidV3(pub Option<u32>);
impl FixedDamagePaidV3 {
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}
impl Hash for FixedDamagePaidV3 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(index) = self.0 {
            "fixed-damage-paid/v3".hash(state);
            index.hash(state);
        }
    }
}

/// Mana spent to cast a spell. Zero contributes nothing to the in-process
/// `Hash`, so stack items that never record it keep their prior
/// `GameState::state_hash`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ManaSpentV1(pub u16);

impl ManaSpentV1 {
    pub fn is_zero(&self) -> bool {
        self.0 == 0
    }
}

impl Hash for ManaSpentV1 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if self.0 != 0 {
            self.0.hash(state);
        }
    }
}

impl StackStateV4 {
    pub fn spell(cast_method: CastMethodV4) -> StackStateV4 {
        StackStateV4 {
            cast_method: Some(cast_method),
            ..StackStateV4::default()
        }
    }
}

/// Minimal stack entry: enough to represent "something is on the stack with
/// these targets." Resolution/effect semantics belong to the step layer.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StackItem {
    pub kind: StackItemKind,
    pub source: ObjectId,
    pub controller: PlayerId,
    pub targets: Vec<Target>,
    /// True iff this spell is a virtual copy rather than a physical card.
    /// Copies receive their own stable arena object so stack targeting never
    /// aliases the original spell, but they cease to exist instead of moving
    /// to a graveyard/exile when they resolve, fizzle, or are countered.
    /// Always false for abilities and ordinary cast spells.
    pub is_copy: bool,
    /// `Some` for a triggered ability or a non-mana activated ability
    /// (Masked Meower's, the Blood token's -- see `card_def::
    /// ActivatedAbilityDef`): an inline effect program that isn't looked
    /// up from a `CARD_DEFS` entry at resolution time. `None` for a spell,
    /// whose program is looked up from
    /// `card_def::CARD_DEFS[objects[source].card_def].spell_effect`
    /// instead.
    pub inline_effect: Option<crate::effect::EffectOp>,
    /// Cards discarded to pay this cast/activation's cost (Grab the Prize's
    /// additional cost or Cycling/typecycling's source), threaded through to
    /// `effect::ExecCtx::discarded` at resolution time.
    pub discarded: Vec<ObjectId>,
    /// True iff this spell was cast via flashback: on resolution, an
    /// instant/sorcery goes to exile instead of the graveyard (702.10e).
    pub is_flashback: bool,
    /// Which mode this cast chose, for a modal spell (`card_def::CardDef::
    /// mode2`): `0` = the card's primary `target_spec`/`spell_effect`, `1`
    /// = `mode2`. Always `0` for a non-modal card (`mode2 == None`), which
    /// is every card in this pool except the four Blast cards.
    pub mode_chosen: u8,
    /// True iff this item is a Madness triggered-ability offer (`card_def::
    /// CardDef::madness_cost`), not a normal spell/ability -- pushed by
    /// `engine::push_trigger_onto_stack` from a `trigger::PendingTrigger`
    /// whose own `is_madness_offer` is set (see that field's doc). Resolving
    /// this item (both players pass priority with it on top, same as any
    /// other stack object -- 117.5) is a real player decision
    /// (`engine::Decision::ChooseMadnessCast`: cast `source` for its madness
    /// cost, or let it go to the graveyard), not a fixed `EffectOp` program,
    /// so `inline_effect` is always `None` here and `engine::
    /// advance_until_decision`'s stack-resolution check special-cases this
    /// flag before ever calling `resolve_top_of_stack`. `false` for every
    /// other stack item (a spell, a normal triggered ability, or a non-mana
    /// activated ability).
    pub madness_offer: bool,
    /// True iff this stack item's own cast paid `card_def::CardDef::
    /// kicker_cost` (Goblin Bushwhacker). Cast-time metadata (CR 702.33/
    /// 601.2f), not a durable fact stored anywhere keyed by stable object
    /// id: `engine::finalize_cast` stamps it on the spell's own item;
    /// `engine::resolve_top_of_stack` copies it into that resolution's
    /// `effect::ExecCtx::kicked` and (via `EngineState::
    /// pending_kicked_source`) into the ETB trigger's own `trigger::
    /// PendingTrigger`, whose `engine::push_trigger_onto_stack` copies it
    /// again onto *that* trigger's stack item -- so by the time the
    /// trigger itself resolves, its own `ExecCtx::kicked` is correctly set,
    /// with nothing left over anywhere once both items have resolved.
    /// `false` for every other stack item (no other card in this pool has
    /// Kicker).
    pub kicked: bool,
    pub v4: StackStateV4,
}

/// One card identity an observer is entitled to know at a specific library
/// position. Knowledge is stored separately from the omniscient library order
/// so observations can project only the acting player's information without
/// leaking the opponent's private look/reorder choices.
///
/// `zone_change_count` binds the fact to this exact object incarnation. A card
/// that leaves and later returns to a library cannot accidentally resurrect an
/// older knowledge entry merely because the arena id is stable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LibraryKnowledgeEntry {
    pub position: u32,
    pub object: ObjectId,
    pub zone_change_count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HandKnowledgeEntry {
    pub object: ObjectId,
    pub zone_change_count: u32,
}

/// Counter-based, seedable, serializable PRNG (SplitMix64). Deterministic:
/// same seed and same call sequence always produce the same stream. The wire
/// shape is strict: exactly the one `state` member, unknown members rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn seed(seed: u64) -> SplitMix64 {
        SplitMix64 { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
}

/// The one-of game randomness representation, flattened at the historical
/// `rng` field position. Externally tagged so legacy states serialize the
/// exact `"rng"` key and v2 states the exact `"environment_randomization_v2"`
/// key. `Hash` is manual: the legacy arm delegates directly to the inner
/// `SplitMix64` with no enum discriminant, preserving the frozen hot-path
/// `state_hash` sequence; the v2 arm hashes an explicit discriminator plus
/// root and ordinals.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum GameRandomnessState {
    #[serde(rename = "rng")]
    Legacy(SplitMix64),
    #[serde(rename = "environment_randomization_v2")]
    EnvironmentV2(crate::environment_randomization_v2::GameEnvironmentRandomizationV2),
}

impl std::hash::Hash for GameRandomnessState {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            GameRandomnessState::Legacy(rng) => rng.hash(state),
            GameRandomnessState::EnvironmentV2(v2) => {
                state.write_u8(2);
                v2.hash(state);
            }
        }
    }
}

/// The unified library-shuffle error. Minimal and separate from the sealed
/// KDF error enum; the only automatic conversion is a KDF error into the
/// `Derivation` variant. Effect trust boundaries map this to `String`
/// explicitly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LibraryShuffleError {
    /// The owner is not exactly `PlayerId::P0` or `PlayerId::P1`.
    InvalidOwner,
    /// The owner's committed live-shuffle ordinal has no successor.
    ExhaustedOwnerOrdinal,
    /// The caller's owner does not match the token's owner.
    CallerOwnerMismatch,
    /// The token does not match the state (mode, root, ordinal, successor,
    /// expected RNG, or recomputed seed).
    TokenStateMismatch,
    /// The KDF rejected the derivation.
    Derivation(crate::environment_randomization_v2::EnvironmentRandomizationErrorV2),
    /// A partial (bottom-only) randomization in Spellbench neutral mode, which
    /// the observation journal cannot describe to the history tracker.
    SpellbenchNeutralPartialRandomization,
}

impl From<crate::environment_randomization_v2::EnvironmentRandomizationErrorV2>
    for LibraryShuffleError
{
    fn from(error: crate::environment_randomization_v2::EnvironmentRandomizationErrorV2) -> Self {
        LibraryShuffleError::Derivation(error)
    }
}

impl std::fmt::Display for LibraryShuffleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LibraryShuffleError::InvalidOwner => write!(f, "library shuffle: invalid owner"),
            LibraryShuffleError::ExhaustedOwnerOrdinal => {
                write!(f, "library shuffle: owner live-shuffle ordinal exhausted")
            }
            LibraryShuffleError::CallerOwnerMismatch => {
                write!(
                    f,
                    "library shuffle: caller owner does not match token owner"
                )
            }
            LibraryShuffleError::TokenStateMismatch => {
                write!(f, "library shuffle: token does not match state")
            }
            LibraryShuffleError::Derivation(error) => {
                write!(f, "library shuffle: derivation rejected: {error:?}")
            }
            LibraryShuffleError::SpellbenchNeutralPartialRandomization => {
                write!(
                    f,
                    "library shuffle: partial randomization in Spellbench neutral mode"
                )
            }
        }
    }
}

fn library_shuffle_owner(owner: PlayerId) -> Result<PlayerId, LibraryShuffleError> {
    if owner == PlayerId::P0 || owner == PlayerId::P1 {
        Ok(owner)
    } else {
        Err(LibraryShuffleError::InvalidOwner)
    }
}

fn physical_owner_v2_exact(
    owner: PlayerId,
) -> Result<crate::environment_randomization_v2::PhysicalOwnerV2, LibraryShuffleError> {
    use crate::environment_randomization_v2 as env2;
    if owner == PlayerId::P0 {
        Ok(env2::PhysicalOwnerV2::P0)
    } else if owner == PlayerId::P1 {
        Ok(env2::PhysicalOwnerV2::P1)
    } else {
        Err(LibraryShuffleError::InvalidOwner)
    }
}

/// The private per-mode authorization carried by a shuffle token. The legacy
/// arm snapshots the complete expected RNG; commit rechecks it in full.
#[derive(Debug)]
enum LibraryShuffleAuthorization {
    Legacy {
        expected_rng: SplitMix64,
    },
    EnvironmentV2 {
        pair_root: u64,
        ordinal: u64,
        next_ordinal: u64,
        derived_seed: u64,
    },
}

/// A preflighted library-shuffle authorization for either randomness mode.
/// Crate-private, neither `Clone` nor `Copy` nor serializable, single-use by
/// move. Obtainable only from `preflight_library_shuffle`; consumed only by
/// `commit_library_shuffle`, which revalidates every binding against the
/// state before any mutation. Tokens never enter any `EffectFrame` or
/// serialized state.
#[must_use]
#[derive(Debug)]
pub(crate) struct LibraryShuffleToken {
    owner: PlayerId,
    authorization: LibraryShuffleAuthorization,
}

/// The active player's turn in which an actual creature death occurred.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreatureDeathTurnV1 {
    pub turn: u32,
    pub active_player: PlayerId,
}

/// Each player's speed (Aetherdrift's Start your engines!), indexed by seat.
/// Zero means the player has no speed. `last_increase` stamps the turn in
/// which the active player's once-per-turn speed increase last happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeedV1 {
    pub speeds: [u8; 2],
    pub last_increase: Option<CreatureDeathTurnV1>,
    #[serde(default, skip_serializing_if = "speed_sources_empty")]
    pub sources: [Option<AbilitySourceContractV4>; 2],
}

fn speed_sources_empty(sources: &[Option<AbilitySourceContractV4>; 2]) -> bool {
    sources.iter().all(Option::is_none)
}

impl Hash for SpeedV1 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.speeds.hash(state);
        self.last_increase.hash(state);
        if !speed_sources_empty(&self.sources) {
            "speed-sources/v1".hash(state);
            self.sources.hash(state);
        }
    }
}

impl SpeedV1 {
    /// 702.179 (Max speed): a player's speed can't exceed four.
    pub const MAX: u8 = 4;
}

/// 700.14: which players descended (had a permanent card put into their
/// graveyard from anywhere) during `turn`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DescendedTurnV1 {
    pub turn: CreatureDeathTurnV1,
    pub players: [bool; 2],
}

/// 726: the game's day/night designation once a daybound or nightbound
/// permanent has appeared (absent before then).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DayNightV1 {
    Day,
    Night,
}

/// Exact history anchor for the opt-in first-life-gain trigger family.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LifeGainTurnV1 {
    pub turn: u32,
    pub active_player: PlayerId,
    pub history_index: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub captures: Vec<FirstLifeGainCaptureV1>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FirstLifeGainCaptureV1 {
    pub gain_history_index: usize,
    pub ability_index: u16,
    pub pending: crate::trigger::PendingTrigger,
}
/// One observer-scoped fact that `event_history` does not record: a look,
/// a reveal, a library rearrangement, a whole-library randomization, or the
/// public position of a library insertion or removal. `history_len` is the
/// length of `engine.event_history` when the fact was noted, so a reader can
/// interleave notes with committed events in their true order. Insertion and
/// removal notes are taken inside the zone change they belong to, before its
/// `ZoneChange` is appended, so such a note anchors to that event's index.
///
/// The journal is observation bookkeeping, never rules state: no rule,
/// trigger or policy reads it. Spellbench's v2 bridge exports it to its
/// trusted adapter, which projects it per viewer for `x_public_history_v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ObservationNoteKindV1 {
    /// Every observer's facts about `owner`'s library were cleared: a shuffle
    /// or another whole-library randomization. Always public.
    LibraryRandomized { owner: PlayerId },
    /// `observer` learned these exact library positions (top is 0).
    LibraryLooked {
        observer: PlayerId,
        owner: PlayerId,
        positions: Vec<(u32, ObjectId)>,
    },
    /// The top `ordered.len()` cards were rearranged. Only `revealed_to` know
    /// the result; everyone else knows only the count.
    LibraryReordered {
        owner: PlayerId,
        ordered: Vec<ObjectId>,
        revealed_to: Vec<PlayerId>,
    },
    /// A scry by `owner`: the owner knows both groups, everyone else knows
    /// only their sizes.
    LibraryScried {
        owner: PlayerId,
        retained_top: Vec<ObjectId>,
        ordered_bottom: Vec<ObjectId>,
    },
    /// One card of `owner`'s hand was revealed to `observer`.
    HandCardRevealed {
        observer: PlayerId,
        owner: PlayerId,
        object: ObjectId,
    },
    /// A card left `owner`'s library from this publicly determined position.
    LibraryRemoval { owner: PlayerId, position: u32 },
    /// A card entered `owner`'s library at this publicly determined position.
    LibraryInsertion { owner: PlayerId, position: u32 },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ObservationNoteV1 {
    pub history_len: usize,
    #[serde(flatten)]
    pub kind: ObservationNoteKindV1,
}

#[cfg(test)]
thread_local! {
    /// Test-only record of the source lines where one player learned hidden
    /// cards of the other player (library look or reveal, hand reveal, or a
    /// library reorder revealed to the opponent). Audits require each to be a
    /// reviewed site, marked `spellbench-public-reveal` or
    /// `spellbench-reviewed-look` at the call.
    static OPPONENT_HIDDEN_REVEAL_SITES_V1: std::cell::RefCell<
        std::collections::BTreeSet<(&'static str, &'static str, u32)>,
    > = Default::default();
}

#[cfg(test)]
fn note_opponent_reveal_site_v1(
    kind: &'static str,
    location: &'static std::panic::Location<'static>,
) {
    OPPONENT_HIDDEN_REVEAL_SITES_V1.with(|sites| {
        sites
            .borrow_mut()
            .insert((kind, location.file(), location.line()))
    });
}

/// Takes this thread's recorded opponent reveal sites as (kind, file, line)
/// (tests only).
#[cfg(test)]
pub(crate) fn take_opponent_reveal_sites_v1() -> Vec<(&'static str, &'static str, u32)> {
    OPPONENT_HIDDEN_REVEAL_SITES_V1
        .with(|sites| std::mem::take(&mut *sites.borrow_mut()))
        .into_iter()
        .collect()
}

/// Append-only journal of [`ObservationNoteV1`]. It is deliberately excluded
/// from equality, hashing and serialization, so every existing state hash,
/// snapshot and golden is unchanged and two states that differ only in what
/// was journalled compare equal.
#[derive(Debug, Clone, Default)]
pub struct ObservationJournalV1(
    Vec<ObservationNoteV1>,
    // Private exporter provenance, never part of notes(), snapshots or hashes.
    std::collections::BTreeMap<usize, (ObjectId, u8)>,
    // Damage attribution to an indexed public object at commit time. This
    // proves only its publicly visible owner, never its concealed printing.
    std::collections::BTreeMap<(usize, ObjectId), PlayerId>,
);

impl ObservationJournalV1 {
    pub fn notes(&self) -> &[ObservationNoteV1] {
        &self.0
    }

    pub(crate) fn visibility_v2(&self, event: usize, object: ObjectId) -> Option<u8> {
        self.1
            .get(&event)
            .filter(|(id, _)| *id == object)
            .map(|(_, mask)| *mask)
    }

    pub(crate) fn record_visibility_v2(&mut self, event: usize, object: ObjectId, mask: u8) {
        self.1.insert(event, (object, mask));
    }

    pub(crate) fn damage_public_owner_v3(
        &self,
        event: usize,
        object: ObjectId,
    ) -> Option<PlayerId> {
        self.2.get(&(event, object)).copied()
    }

    pub(crate) fn record_damage_public_owner_v3(
        &mut self,
        event: usize,
        object: ObjectId,
        owner: PlayerId,
    ) {
        self.2.insert((event, object), owner);
    }
}

impl PartialEq for ObservationJournalV1 {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for ObservationJournalV1 {}

/// `Hash` is manual (see the `impl Hash for GameState` block below this
/// struct): it must reproduce the exact pre-existing field-hash sequence for
/// a legacy P0-first state, the same discipline `starting_player`'s serde
/// attributes above already apply to JSON. A plain `#[derive(Hash)]` would
/// unconditionally fold the new `starting_player` field into every hash,
/// changing `state_hash()`'s output for every existing P0-first state, which
/// `legacy_randomization_bytes_are_sealed` below (a sealed golden byte/hash
/// artifact predating this field) catches immediately.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GameState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_turn_v1: Option<crate::extra_turn_v1::ExtraTurnStateV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creatures_attacked_turn_v1: Option<(u32, PlayerId, Vec<ObjectLinkV4>)>,

    pub objects: Arena<GameObject>,
    pub players: [PlayerState; 2],
    pub turn: u32,
    pub active_player: PlayerId,
    pub priority_player: PlayerId,
    /// The physical player who took the very first turn of the game. Read by
    /// the first-turn draw-skip (`engine.rs`'s `Step::Draw` arm) and the
    /// round-wraparound counter (`engine.rs`'s `advance_step`) instead of
    /// either site hardcoding `PlayerId::P0`. Set once at construction and
    /// never mutated afterward. Skipped on the wire whenever it is the
    /// legacy default (`PlayerId::P0`), via `skip_serializing_if` below, so
    /// every existing P0-first serialized `GameState`, diagnostic hash, and
    /// sealed golden byte artifact stays byte-identical; see
    /// `starting_player_is_p0_v1`/`default_starting_player_v1` and
    /// `P1-METAMORPHIC-AUDIT-DESIGN-V4.md` Section 1.2's bit-identity
    /// requirement.
    #[serde(
        default = "default_starting_player_v1",
        skip_serializing_if = "starting_player_is_p0_v1"
    )]
    pub starting_player: PlayerId,
    pub step: Step,
    pub stack: Vec<StackItem>,
    pub exile: Vec<ObjectId>,
    pub command: Vec<ObjectId>,
    /// The player who currently holds the initiative, if any.
    pub initiative: Option<PlayerId>,
    /// The player who currently holds the monarchy, if any (306). Added
    /// after the pre-existing fields above and defaulted on deserialize so
    /// an older serialized snapshot without it still loads as "no monarch".
    /// Deliberately unobserved by the frozen `flat_policy_v2` encoder this
    /// wave -- see `card_def::CardDef::cant_be_blocked_by_monarchs_creatures`
    /// and this crate's `rl` module doc.
    #[serde(default)]
    pub monarch: Option<PlayerId>,
    /// Observer x library-owner knowledge. Each inner vector is sorted by
    /// `position` and contains no duplicate positions or object incarnations.
    /// This is full engine state (and therefore snapshot/hash state), but RL
    /// observations expose only the row for the acting observer.
    pub library_knowledge: [[Vec<LibraryKnowledgeEntry>; 2]; 2],
    /// Observer x hand-owner identity knowledge. As with library knowledge,
    /// observation code may project only the acting observer's row.
    pub hand_knowledge: [[Vec<HandKnowledgeEntry>; 2]; 2],
    #[serde(flatten)]
    randomness: GameRandomnessState,
    /// Priority/stack/turn-structure bookkeeping and the propose-commit
    /// event log, all owned by the `engine`/`event`/`trigger` modules. See
    /// `engine::EngineState`.
    pub engine: crate::engine::EngineState,
    /// A choice within one simultaneous SBA pass, outside any resolution.
    /// Absence preserves all prior snapshot bytes and diagnostic hashes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_legend_rule_v1: Option<crate::legend_rule_v1::PendingLegendRuleV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planeswalkers_v1: Option<crate::planeswalker_v1::PlaneswalkersV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_uses_v1: Option<Vec<TriggerUseV1>>,
    /// An actual creature death in the current turn, including token deaths.
    /// The round counter alone cannot distinguish the two players' turns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creature_death_turn_v1: Option<CreatureDeathTurnV1>,
    /// Opt-in pregame state. Absent in every historical reset mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub london_mulligans_v1: Option<crate::london_mulligan_v1::LondonMulligansV1>,
    /// Last-known counters of permanents whose leave-the-battlefield
    /// abilities read them (Quirion Beastcaller, Unstoppable Slasher). Selected
    /// Standard abilities and soul-reading source incarnations
    /// record entries. Unused components retain predecessor absent bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counter_lki_v1: Option<Vec<CounterLkiV1>>,
    /// Power and toughness of departed Standard creatures, keyed by exact
    /// battlefield incarnation for intervening-if trigger comparisons.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creature_stats_lki_v1: Option<Vec<CreatureStatsLkiV1>>,
    /// Players who lost life this turn. Standard records its original ledger;
    /// Limited opts in only through an actual selected life-loss definition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub life_loss_turn_v1: Option<LifeLossTurnV1>,
    /// Creatures that can't attack or block while a source stays under
    /// someone's control. Only `standard-magezero-fixtures` builds record it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attack_block_restrictions_v1: Option<Vec<AttackBlockRestrictionV1>>,
    /// Absent until some player first gets speed, so every earlier state
    /// keeps its bytes and hashes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed_v1: Option<SpeedV1>,
    /// Absent until a daybound permanent first appears.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub day_night_v1: Option<DayNightV1>,
    /// Absent until some player first descends.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub descended_v1: Option<DescendedTurnV1>,
    /// Engine-only history. Absence preserves historical bytes and hashes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub life_gain_turn_v1: Option<LifeGainTurnV1>,
    /// Card state for the MageZero Standard catalog's own cards.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard_v1: Option<crate::standard_cards_v1::StandardStateV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legend_pending_v1: Option<Vec<crate::trigger::PendingTrigger>>,
    /// A successful nonempty attack declaration in the current turn.
    /// Absent in historical snapshots until a declaration is committed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attack_declaration_turn_v1: Option<AttackDeclarationTurnV1>,
    /// Event-time captures not yet published at a trigger-placement checkpoint.
    /// Kept separate from already ordered or target-suspended pending triggers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wildwood_waiting_v1: Option<Vec<crate::trigger::PendingTrigger>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raid_waiting_v1: Option<Vec<crate::trigger::PendingTrigger>>,
    /// Card state for the eternal catalog's own cards (energy counters).
    /// Absent until one of them needs it, so every earlier state keeps its
    /// bytes and hashes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eternal_v1: Option<crate::eternal_cards_v1::EternalStateV1>,
    /// Resolved Nine-Lives death triggers waiting for any future beginning of
    /// an end step. Absent until the first such schedule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nine_lives_delayed_v1: Option<Vec<NineLivesDelayedReturnV1>>,
    /// Native opening-hand action after London keeps, before turn one.
    /// Historical games and hands without this printing retain absence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leyline_opening_v1: Option<crate::leyline_axe_v1::OpeningV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) eternal_opening_v1: Option<crate::eternal_opening_v1::OpeningV1>,
    /// Layer-3 color-word text replacement records, captures, and derived
    /// token/animation colors (Alter Reality, issue #460). Absent whenever all
    /// lists are empty so games without the card keep identical bytes and hashes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_color_changes_v1: Option<crate::text_color_change_v1::TextColorChangesV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) coveted_jewel_draw_progress_v1:
        Option<crate::eternal_vintage_v1::JewelDrawProgressV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) paradoxical_outcome_draw_progress_v1:
        Option<crate::eternal_vintage_v1::paradoxical_outcome_v1::DrawProgressV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) eternal_owned_draw_progress_v1:
        Option<crate::eternal_cards_v1::owned_draws_v1::ProgressV1>,
    /// Native opening answers retired before the disposable belief rewrite.
    #[serde(skip)]
    pub(crate) leyline_sampled_history_v1:
        Option<crate::leyline_axe_v1::sampling::SampledHistoryV1>,
    /// Opt-in (issue #531): the other player reads a card leaving a hand by
    /// name, never by copy (see [`GameState::forget_departing_hand_object`]).
    /// Off in every historical session, whose rows, snapshot bytes and hashes
    /// are unchanged: trained policies and frozen studies saw the copy-level
    /// rows.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hand_departures_by_name_v1: bool,
    /// Opt-in (issue #567): add name-level reveals to the v1 departure rules.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) hand_knowledge_by_name_v2: bool,
    /// Opt-in public session contract (Limited schema 5): the policy
    /// observation reports shroud on permanents and players instead of
    /// refusing it. Absent (false) in every historical mode, so their bytes
    /// and hashes are unchanged. See `rl::enable_public_shroud_v1`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub public_shroud_v1: bool,
    /// Observer-scoped facts for observation projection only; see
    /// [`ObservationJournalV1`]. Not serialized, hashed or compared.
    #[serde(skip)]
    pub observation_journal: ObservationJournalV1,
    #[serde(skip)]
    pub(crate) reveal_meaning_v3: crate::reveal_meaning_v3::RevealJournalV3,
    /// Compact public name ledger carried only in reveal-v4 search worlds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) reveal_knowledge_v4: Option<[RevealKnowledgeV3; 2]>,
    #[serde(skip)]
    pub(crate) sampled_history_v1: crate::sampled_history_v1::CustodyV1,
    /// The declared Curator profile reveals the pile by name, without assigning
    /// its publicly shown cards to the controller's private library positions.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) curator_unordered_reveal_v1: bool,
    // Only the opaque owning search clone can detach a name-only arrival from
    // its native opponent hand slot. Serialized live checkpoints cannot mint it.
    #[serde(skip)]
    pub(crate) curator_sampled_hand_arrivals_v1: crate::curator_receipts_v1::SampledHandArrivalsV1,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) greatwurm_commit_receipts_v1: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) harvester_commit_receipts_v1: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) fiend_artisan_receipts_v1: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) etali_commit_receipts_v1: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) thousand_year_storm_consumer_v1: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NineLivesDelayedReturnV1 {
    pub source: AbilitySourceContractV4,
    pub graveyard: ObjectLinkV4,
    pub revival_counters: i32,
    pub created_after_history_len: u64,
}
impl Hash for NineLivesDelayedReturnV1 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.source.hash(state);
        self.graveyard.hash(state);
        self.revival_counters.hash(state);
        self.created_after_history_len.hash(state);
    }
}

/// The round counter and active seat together identify the declaring turn.
/// Only the active player can declare attackers in this two-player engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttackDeclarationTurnV1 {
    pub turn: u32,
    pub active_player: PlayerId,
}

/// Which players lost life during one turn (Hired Claw: "only if an
/// opponent has lost life this turn"). Stale once the turn moves on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LifeLossTurnV1 {
    pub turn: u32,
    pub active_player: PlayerId,
    pub players: [bool; 2],
}

/// "That creature can't attack or block for as long as you control
/// [source]" (Extraction Specialist). Active while both exact incarnations
/// are on the battlefield and `controller` still controls the source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttackBlockRestrictionV1 {
    pub creature: ObjectLinkV4,
    pub source: ObjectLinkV4,
    pub controller: PlayerId,
}

/// The counters one exact battlefield incarnation had as it left.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CounterLkiV1 {
    pub source: ObjectLinkV4,
    pub counters: Counters,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extras: Option<crate::standard_creatures_v1::CounterExtrasV1>,
}
impl Hash for CounterLkiV1 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.source.hash(state);
        self.counters.hash(state);
        if let Some(extras) = self.extras {
            "counter-lki-extras/v1".hash(state);
            extras.hash(state);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CreatureStatsLkiV1 {
    pub source: ObjectLinkV4,
    pub power: i32,
    pub toughness: i32,
}

impl GameState {
    /// Legacy round key until the selected extra-turn scheduler is installed.
    pub(crate) fn turn_key_v1(&self) -> u32 {
        self.extra_turn_v1
            .as_ref()
            .map_or(self.turn, |turn| turn.occurrence)
    }

    /// The turn in progress: `turn_key_v1()` with the active player. Both
    /// players' turns of one round share `turn_key_v1()` until the extra-turn
    /// scheduler is installed, so a record that means "this turn" is keyed by
    /// this pair, or is cleared when each turn begins, never by the round
    /// number alone.
    pub(crate) fn turn_id_v1(&self) -> (u32, PlayerId) {
        (self.turn_key_v1(), self.active_player)
    }

    pub(crate) fn own_turn_count_v1(&self, player: PlayerId) -> u32 {
        self.extra_turn_v1
            .as_ref()
            .map_or(self.turn, |turn| turn.own_turns_started[player.index()])
    }

    /// Counters `object`'s battlefield incarnation `zone_change_count` had
    /// when it left, or `None` if it had none (or was never recorded).
    pub fn counter_lki_for(&self, object: ObjectId, zone_change_count: u32) -> Option<Counters> {
        self.counter_lki_v1.as_ref()?.iter().find_map(|entry| {
            (entry.source.object == object && entry.source.zone_change_count == zone_change_count)
                .then_some(entry.counters)
        })
    }

    /// Reads one original source, refusing unknown or ambiguous departure
    /// data. A later battlefield incarnation never supplies the old count.
    pub(crate) fn soul_count_for_ability_source_v1(
        &self,
        source: AbilitySourceContractV4,
    ) -> Result<i32, String> {
        if source.zone != Zone::Battlefield {
            return Err("soul count source was not a battlefield incarnation".into());
        }
        let live = self
            .objects
            .try_get(source.source)
            .ok_or("soul source absent")?;
        if live.owner != source.owner || live.zone_change_count < source.zone_change_count {
            return Err("soul count source identity changed".into());
        }
        let count = if live.zone_change_count == source.zone_change_count {
            if live.zone != Zone::Battlefield {
                return Err("soul source changed zone without incarnation change".into());
            }
            live.counters.soul
        } else {
            let mut entries = self.counter_lki_v1.iter().flatten().filter(|entry| {
                entry.source.object == source.source
                    && entry.source.zone_change_count == source.zone_change_count
            });
            let count = entries
                .next()
                .ok_or("soul count missing original departure")?
                .counters
                .soul;
            if entries.next().is_some() {
                return Err("soul count duplicated original departure".into());
            }
            count
        };
        if count < 0 {
            return Err("negative source soul count".into());
        }
        Ok(count)
    }
}

/// Reproduces exactly the field-hash sequence `#[derive(Hash)]` produced
/// before `starting_player` existed, for every field except `starting_player`
/// itself, in the same declaration order. `starting_player` is folded in only
/// when it is not the legacy default (`PlayerId::P0`): a P0-first state
/// therefore hashes byte-for-byte identically to the pre-`starting_player`
/// code (see `legacy_randomization_bytes_are_sealed`'s sealed `state_hash_hex`
/// golden), while a P1-first state still hashes distinguishably from its
/// P0-first counterpart. Same discipline `GameRandomnessState`'s own manual
/// `Hash` impl already applies to its `Legacy` arm (no discriminant) versus
/// its `EnvironmentV2` arm (explicit discriminant).
impl Hash for GameState {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(extra) = &self.extra_turn_v1 {
            "extra-turn-v1".hash(state);
            extra.hash(state);
        }
        if let Some(attacked) = &self.creatures_attacked_turn_v1 {
            "creatures-attacked-turn-v1".hash(state);
            attacked.hash(state);
        }

        self.objects.hash(state);
        self.players.hash(state);
        self.turn.hash(state);
        self.active_player.hash(state);
        self.priority_player.hash(state);
        self.step.hash(state);
        self.stack.hash(state);
        self.exile.hash(state);
        self.command.hash(state);
        self.initiative.hash(state);
        self.monarch.hash(state);
        self.library_knowledge.hash(state);
        self.hand_knowledge.hash(state);
        self.randomness.hash(state);
        self.engine.hash(state);
        if self.starting_player != PlayerId::P0 {
            self.starting_player.hash(state);
        }
        if let Some(pending) = &self.pending_legend_rule_v1 {
            "legend-rule-v1".hash(state);
            pending.hash(state);
        }
        if let Some(planeswalkers) = &self.planeswalkers_v1 {
            "planeswalkers-v1".hash(state);
            planeswalkers.hash(state);
        }
        if let Some(uses) = &self.trigger_uses_v1 {
            "trigger-uses-v1".hash(state);
            uses.hash(state);
        }
        if let Some(death) = &self.creature_death_turn_v1 {
            "creature-death-turn-v1".hash(state);
            death.hash(state);
        }
        if let Some(pregame) = &self.london_mulligans_v1 {
            "london-mulligans-v1".hash(state);
            pregame.hash(state);
        }
        if let Some(lki) = &self.counter_lki_v1 {
            "counter-lki-v1".hash(state);
            lki.hash(state);
        }
        if let Some(lki) = &self.creature_stats_lki_v1 {
            "creature-stats-lki-v1".hash(state);
            lki.hash(state);
        }
        if let Some(loss) = &self.life_loss_turn_v1 {
            "life-loss-turn-v1".hash(state);
            loss.hash(state);
        }
        if let Some(restrictions) = &self.attack_block_restrictions_v1 {
            "attack-block-restrictions-v1".hash(state);
            restrictions.hash(state);
        }
        if let Some(speed) = &self.speed_v1 {
            "speed-v1".hash(state);
            speed.hash(state);
        }
        if let Some(day_night) = &self.day_night_v1 {
            "day-night-v1".hash(state);
            day_night.hash(state);
        }
        if let Some(descended) = &self.descended_v1 {
            "descended-v1".hash(state);
            descended.hash(state);
        }
        if let Some(pending) = &self.legend_pending_v1 {
            "legend_pending/v1".hash(state);
            pending.hash(state);
        }
        if let Some(history) = &self.life_gain_turn_v1 {
            "life-gain-turn-v1".hash(state);
            history.hash(state);
        }
        if let Some(standard) = &self.standard_v1 {
            "standard-v1".hash(state);
            standard.hash(state);
        }
        if let Some(history) = &self.attack_declaration_turn_v1 {
            "attack-declaration-turn-v1".hash(state);
            history.hash(state);
        }
        if let Some(waiting) = &self.wildwood_waiting_v1 {
            "wildwood-waiting-v1".hash(state);
            waiting.hash(state);
        }
        if let Some(waiting) = &self.raid_waiting_v1 {
            "raid-entry-waiting/v1".hash(state);
            waiting.hash(state);
        }
        if let Some(eternal) = &self.eternal_v1 {
            "eternal-v1".hash(state);
            eternal.hash(state);
        }
        if let Some(delayed) = &self.nine_lives_delayed_v1 {
            "nine-lives-delayed/v1".hash(state);
            delayed.hash(state);
        }
        if let Some(opening) = &self.leyline_opening_v1 {
            "leyline-opening/v1".hash(state);
            opening.hash(state);
        }
        if let Some(opening) = &self.eternal_opening_v1 {
            "eternal-opening/v1".hash(state);
            opening.hash(state);
        }
        if let Some(changes) = &self.text_color_changes_v1 {
            "text-color-changes/v1".hash(state);
            changes.hash(state);
        }
        if let Some(progress) = &self.coveted_jewel_draw_progress_v1 {
            "coveted-jewel-draw-progress/v1".hash(state);
            progress.hash(state);
        }
        if let Some(progress) = &self.paradoxical_outcome_draw_progress_v1 {
            "paradoxical-outcome-draw-progress/v1".hash(state);
            progress.hash(state);
        }
        if let Some(progress) = &self.eternal_owned_draw_progress_v1 {
            "eternal-owned-draw-progress/v1".hash(state);
            progress.hash(state);
        }
        if let Some(history) = &self.leyline_sampled_history_v1 {
            "leyline-sampled-opening/v1".hash(state);
            history.hash(state);
        }
        if self.hand_departures_by_name_v1 {
            "hand-departures-by-name/v1".hash(state);
        }
        if self.hand_knowledge_by_name_v2 {
            "hand-knowledge-by-name/v2".hash(state);
        }
        if let Some(knowledge) = &self.reveal_knowledge_v4 {
            "reveal-knowledge/v4".hash(state);
            knowledge.hash(state);
        }
        if self.public_shroud_v1 {
            "public-shroud/v1".hash(state);
        }
        if self.curator_unordered_reveal_v1 {
            "curator-unordered-reveal/v1".hash(state);
        }
        self.curator_sampled_hand_arrivals_v1.hash_if_sampled(state);
        self.sampled_history_v1.hash_if_sampled(state);
        if self.harvester_commit_receipts_v1 {
            "harvester-commit-receipts/v1".hash(state);
        }
        if self.etali_commit_receipts_v1 {
            "etali-primal-storm-commit-receipts/v1".hash(state);
        }
        if self.thousand_year_storm_consumer_v1 {
            "thousand-year-storm-consumer/v1".hash(state);
        }
        if self.greatwurm_commit_receipts_v1 {
            "greatwurm-commit-receipts/v1".hash(state);
        }
        if self.fiend_artisan_receipts_v1 {
            "fiend-artisan-receipts/v1".hash(state);
        }
    }
}

impl PaidCostRefV4 {
    pub fn capture(state: &GameState, object_id: ObjectId) -> PaidCostRefV4 {
        let object = state.objects.get(object_id);
        let visible_to_mask = match object.zone {
            Zone::Battlefield | Zone::Graveyard | Zone::Stack | Zone::Exile | Zone::Command => 0b11,
            Zone::Hand => [PlayerId::P0, PlayerId::P1]
                .into_iter()
                .filter(|&observer| {
                    observer == object.owner
                        || state
                            .known_hand_cards(observer, object.owner)
                            .iter()
                            .any(|entry| {
                                entry.object == object_id
                                    && entry.zone_change_count == object.zone_change_count
                            })
                })
                .fold(0, |mask, observer| mask | (1 << observer.index())),
            Zone::Library => [PlayerId::P0, PlayerId::P1]
                .into_iter()
                .filter(|&observer| {
                    state
                        .known_library_cards(observer, object.owner)
                        .iter()
                        .any(|entry| {
                            entry.object == object_id
                                && entry.zone_change_count == object.zone_change_count
                        })
                })
                .fold(0, |mask, observer| mask | (1 << observer.index())),
        };
        PaidCostRefV4 {
            object: object_id,
            card_def: object.card_def,
            owner: object.owner,
            controller: object.controller,
            zone: object.zone,
            zone_change_count: object.zone_change_count,
            visible_to_mask,
            power_lki: None,
        }
    }

    pub fn visible_to(self, observer: PlayerId) -> bool {
        self.visible_to_mask & (1 << observer.index()) != 0
    }
}

impl GameState {
    /// Raid reads declaration history, independent of surviving attackers,
    /// current controllers, drained events or the current combat object.
    pub fn player_attacked_this_turn_v1(&self, player: PlayerId) -> bool {
        self.attack_declaration_turn_v1.is_some_and(|history| {
            history.turn == self.turn_key_v1()
                && history.active_player == self.active_player
                && history.active_player == player
        })
    }

    pub fn player_lost_life_this_turn_v1(&self, player: PlayerId) -> bool {
        self.life_loss_turn_v1.is_some_and(|loss| {
            loss.turn == self.turn_key_v1()
                && loss.active_player == self.active_player
                && loss.players[player.index()]
        })
    }

    /// Records that `player` lost life now.
    #[cfg(any(
        feature = "standard-magezero-fixtures",
        feature = "limited-fdn-fixtures"
    ))]
    pub(crate) fn record_life_loss_v1(&mut self, player: PlayerId) {
        let mut players = if self.player_lost_life_this_turn_v1(player.opponent()) {
            let mut players = [false; 2];
            players[player.opponent().index()] = true;
            players
        } else {
            [false; 2]
        };
        players[player.index()] = true;
        self.life_loss_turn_v1 = Some(LifeLossTurnV1 {
            turn: self.turn_key_v1(),
            active_player: self.active_player,
            players,
        });
    }

    pub fn creatures_attacked_this_turn_v1(&self) -> u32 {
        self.creatures_attacked_turn_v1
            .as_ref()
            .filter(|(turn, active, _)| {
                *turn == self.turn_key_v1() && *active == self.active_player
            })
            .map_or(0, |(_, _, objects)| {
                u32::try_from(objects.len()).unwrap_or(u32::MAX)
            })
    }

    pub fn creature_died_this_turn_v1(&self) -> bool {
        self.creature_death_turn_v1.is_some_and(|death| {
            death.turn == self.turn_key_v1() && death.active_player == self.active_player
        })
    }

    /// Builds a fresh pre-game state from two post-shuffle library orders
    /// (index 0 = top, matching `GoldenTrace::opening_library`). Arena ids
    /// are assigned contiguously in library order, player 0 first, so the
    /// id assignment is fully determined by the two input vecs.
    pub fn new_from_libraries(
        lib0: &[u16],
        lib1: &[u16],
        names: impl Fn(u16) -> String,
        seed: u64,
    ) -> GameState {
        // Thin wrapper over the starting-player-aware core below, with the
        // exact pre-existing literal (`PlayerId::P0`) supplied structurally:
        // this function's own body and behavior are unchanged.
        Self::new_from_libraries_with_starting_player_v1(lib0, lib1, names, seed, PlayerId::P0)
    }

    /// Native reset for the explicit simultaneous graveyard ordering profile.
    /// Consumers that cannot represent its decision refuse this public mode.
    #[cfg(feature = "eternal-fixtures")]
    pub fn new_from_libraries_with_graveyard_order_v1(
        lib0: &[u16],
        lib1: &[u16],
        names: impl Fn(u16) -> String,
        seed: u64,
        starting_player: PlayerId,
    ) -> GameState {
        let mut state = Self::new_from_libraries_with_starting_player_v1(
            lib0,
            lib1,
            names,
            seed,
            starting_player,
        );
        state.engine.runtime_rules = crate::engine::RuntimeRulesV1::OWNER_ORDERED_GRAVEYARD_V1;
        state
    }

    /// Opt-in sibling of [`GameState::new_from_libraries`] taking an explicit
    /// starting player (`P1-METAMORPHIC-AUDIT-DESIGN-V4.md` Section 1.2, site
    /// 1 of the three coupled starting-player-authority sites). `starting_player`
    /// is the constructor's only extra input: it sets `active_player`,
    /// `priority_player`, and the new `starting_player` field to the same
    /// value, so all three stay consistent from the very first state. The
    /// other two coupled sites (`engine.rs`'s first-turn draw-skip and
    /// round-wraparound) read `state.starting_player` rather than a literal.
    /// `new_from_libraries` itself calls this with `PlayerId::P0`, so it is
    /// the exact pre-change literal reproduced structurally, not merely by
    /// convention.
    pub fn new_from_libraries_with_starting_player_v1(
        lib0: &[u16],
        lib1: &[u16],
        names: impl Fn(u16) -> String,
        seed: u64,
        starting_player: PlayerId,
    ) -> GameState {
        let mut objects = Arena::with_capacity(lib0.len() + lib1.len());
        let mut library0 = Vec::with_capacity(lib0.len());
        let mut library1 = Vec::with_capacity(lib1.len());

        for &card_def in lib0 {
            let id = objects.push(GameObject::new_in_library(
                card_def,
                names(card_def),
                PlayerId::P0,
            ));
            library0.push(id);
        }
        for &card_def in lib1 {
            let id = objects.push(GameObject::new_in_library(
                card_def,
                names(card_def),
                PlayerId::P1,
            ));
            library1.push(id);
        }

        let mut player0 = PlayerState::new(STARTING_LIFE);
        player0.library = library0;
        let mut player1 = PlayerState::new(STARTING_LIFE);
        player1.library = library1;

        let mut state = GameState {
            extra_turn_v1: None,
            objects,
            players: [player0, player1],
            turn: 1,
            active_player: starting_player,
            priority_player: starting_player,
            starting_player,
            step: Step::Untap,
            stack: Vec::new(),
            exile: Vec::new(),
            command: Vec::new(),
            initiative: None,
            monarch: None,
            library_knowledge: std::array::from_fn(|_| {
                std::array::from_fn(|_| Vec::<LibraryKnowledgeEntry>::new())
            }),
            hand_knowledge: std::array::from_fn(|_| {
                std::array::from_fn(|_| Vec::<HandKnowledgeEntry>::new())
            }),
            randomness: GameRandomnessState::Legacy(SplitMix64::seed(seed)),
            engine: crate::engine::EngineState::default(),
            pending_legend_rule_v1: None,
            planeswalkers_v1: None,
            trigger_uses_v1: None,
            creature_death_turn_v1: None,
            creatures_attacked_turn_v1: None,
            london_mulligans_v1: None,
            counter_lki_v1: None,
            creature_stats_lki_v1: None,
            life_loss_turn_v1: None,
            attack_block_restrictions_v1: None,
            speed_v1: None,
            day_night_v1: None,
            descended_v1: None,
            life_gain_turn_v1: None,
            standard_v1: None,
            legend_pending_v1: None,
            attack_declaration_turn_v1: None,
            wildwood_waiting_v1: None,
            raid_waiting_v1: None,
            eternal_v1: None,
            nine_lives_delayed_v1: None,
            leyline_opening_v1: None,
            eternal_opening_v1: None,
            text_color_changes_v1: None,
            coveted_jewel_draw_progress_v1: None,
            paradoxical_outcome_draw_progress_v1: None,
            eternal_owned_draw_progress_v1: None,
            leyline_sampled_history_v1: None,
            hand_departures_by_name_v1: false,
            hand_knowledge_by_name_v2: false,
            public_shroud_v1: false,
            observation_journal: ObservationJournalV1::default(),
            reveal_meaning_v3: Default::default(),
            reveal_knowledge_v4: None,
            sampled_history_v1: Default::default(),
            curator_unordered_reveal_v1: false,
            curator_sampled_hand_arrivals_v1: Default::default(),
            greatwurm_commit_receipts_v1: false,
            harvester_commit_receipts_v1: false,
            fiend_artisan_receipts_v1: false,
            etali_commit_receipts_v1: false,
            thousand_year_storm_consumer_v1: false,
        };
        crate::life_gain_turn_v1::initialize_for_pool(&mut state);
        crate::life_loss_turn_v1::initialize_for_catalog(&mut state);
        crate::ajani_full_v42::lifecycle::begin_turn(&mut state);
        state
    }

    /// Removes the top card of `player`'s library and puts it in hand.
    /// Returns `None` (no state change) if the library is empty.
    pub fn draw_card(&mut self, player: PlayerId) -> Option<ObjectId> {
        let id = {
            let ps = &mut self.players[player.index()];
            if ps.library.is_empty() {
                return None;
            }
            let id = ps.library.remove(0);
            ps.hand.push(id);
            id
        };
        self.transfer_library_knowledge_to_hand(player, 0, id);
        self.note_library_removal(player, 0);
        self.clear_object_relations(id);
        let turn = self.turn_key_v1();
        let new_generation = {
            let object = self.objects.get_mut(id);
            object.zone = Zone::Hand;
            object.zone_change_count += 1;
            object
                .v4
                .reset_for_zone_change(object.card_def, Zone::Hand, turn);
            object.zone_change_count
        };
        for observer in [PlayerId::P0, PlayerId::P1] {
            for entry in &mut self.hand_knowledge[observer.index()][player.index()] {
                if entry.object == id {
                    entry.zone_change_count = new_generation;
                }
            }
        }
        Some(id)
    }

    pub fn known_hand_cards(&self, observer: PlayerId, owner: PlayerId) -> &[HandKnowledgeEntry] {
        &self.hand_knowledge[observer.index()][owner.index()]
    }

    /// Appends one observer-scoped fact, anchored to the current length of
    /// `engine.event_history` (see [`ObservationNoteV1`]).
    pub(crate) fn note_observation(&mut self, kind: ObservationNoteKindV1) {
        if let ObservationNoteKindV1::LibraryRandomized { owner } = &kind {
            self.reveal_meaning_v3.shuffle(*owner);
        }
        let history_len = self.engine.event_history.len();
        self.observation_journal
            .0
            .push(ObservationNoteV1 { history_len, kind });
    }

    /// Shows one card already in hand to one observer. Under v2 the reveal
    /// proves at least one copy of the name, since it may be a repeat reveal.
    #[cfg_attr(test, track_caller)]
    pub fn reveal_hand_card(
        &mut self,
        observer: PlayerId,
        owner: PlayerId,
        object: ObjectId,
    ) -> Result<(), String> {
        self.record_hand_reveal(observer, owner, object, Some(1))
    }

    /// Records a visible arrival or a reveal that establishes this card is
    /// distinct from the other known cards of the same name.
    #[cfg_attr(test, track_caller)]
    pub(crate) fn reveal_distinct_hand_card(
        &mut self,
        observer: PlayerId,
        owner: PlayerId,
        object: ObjectId,
    ) -> Result<(), String> {
        self.record_hand_reveal(observer, owner, object, None)
    }

    /// Reveals an exact native move whose public evidence is supplied by the
    /// rule that performed it, rather than inferred from a generic reveal.
    #[cfg_attr(test, track_caller)]
    pub(crate) fn reveal_distinct_hand_card_with_meaning_v3(
        &mut self,
        observer: PlayerId,
        owner: PlayerId,
        object: ObjectId,
        meaning: crate::reveal_meaning_v3::RevealV3,
    ) -> Result<(), String> {
        self.record_hand_reveal_with_meaning_v3(observer, owner, object, None, meaning)
    }

    /// For simultaneous reveals, every shown card of a name uses the same
    /// lower bound. The group may overlap previously known cards.
    #[cfg_attr(test, track_caller)]
    pub(crate) fn record_hand_reveal(
        &mut self,
        observer: PlayerId,
        owner: PlayerId,
        object: ObjectId,
        minimum_named_copies: Option<usize>,
    ) -> Result<(), String> {
        self.record_hand_reveal_with_meaning_v3(
            observer,
            owner,
            object,
            minimum_named_copies,
            crate::reveal_meaning_v3::RevealV3::Present,
        )
    }

    #[cfg_attr(test, track_caller)]
    fn record_hand_reveal_with_meaning_v3(
        &mut self,
        observer: PlayerId,
        owner: PlayerId,
        object: ObjectId,
        minimum_named_copies: Option<usize>,
        meaning: crate::reveal_meaning_v3::RevealV3,
    ) -> Result<(), String> {
        #[cfg(test)]
        if observer != owner {
            note_opponent_reveal_site_v1("hand", std::panic::Location::caller());
        }
        let live = self
            .players
            .get(owner.index())
            .is_some_and(|player| player.hand.contains(&object));
        let Some(card) = self.objects.try_get(object) else {
            return Err(format!("cannot reveal missing hand object {object}"));
        };
        if !live || card.owner != owner || card.zone != Zone::Hand {
            return Err(format!("{object} is not a live card in {owner:?}'s hand"));
        }
        let zone_change_count = card.zone_change_count;
        let card_def = card.card_def;
        self.note_hand_reveal_v3(observer, owner, object, meaning);
        if observer == owner {
            // `own_hand` already carries the complete private hand. Keeping a
            // second copy would add no information and creates two facts that
            // future hand mutation would have to reconcile.
            return Ok(());
        }
        self.note_observation(ObservationNoteKindV1::HandCardRevealed {
            observer,
            owner,
            object,
        });
        if self.reveal_knowledge_v4.is_some() {
            return Ok(());
        }
        let entries = &mut self.hand_knowledge[observer.index()][owner.index()];
        if entries.iter().any(|entry| entry.object == object) {
            return Ok(());
        }
        if self.hand_knowledge_by_name_v2
            && minimum_named_copies.is_some_and(|minimum| {
                entries
                    .iter()
                    .filter(|entry| self.objects.get(entry.object).card_def == card_def)
                    .count()
                    >= minimum
            })
        {
            return Ok(());
        }
        entries.push(HandKnowledgeEntry {
            object,
            zone_change_count,
        });
        entries.sort_by_key(|entry| entry.object);
        Ok(())
    }

    fn transfer_library_knowledge_to_hand(
        &mut self,
        owner: PlayerId,
        position: usize,
        object: ObjectId,
    ) {
        if self.reveal_knowledge_v4.is_some() {
            return;
        }
        let generation = self.objects.get(object).zone_change_count;
        for observer in [PlayerId::P0, PlayerId::P1] {
            if observer == owner {
                continue;
            }
            if self.library_knowledge[observer.index()][owner.index()]
                .iter()
                .any(|entry| {
                    entry.position as usize == position
                        && entry.object == object
                        && entry.zone_change_count == generation
                })
            {
                let entries = &mut self.hand_knowledge[observer.index()][owner.index()];
                if !entries.iter().any(|entry| entry.object == object) {
                    entries.push(HandKnowledgeEntry {
                        object,
                        zone_change_count: generation,
                    });
                    entries.sort_by_key(|entry| entry.object);
                }
            }
        }
    }

    pub(crate) fn forget_hand_object(&mut self, object: ObjectId) {
        for observer in [PlayerId::P0, PlayerId::P1] {
            for owner in [PlayerId::P0, PlayerId::P1] {
                self.hand_knowledge[observer.index()][owner.index()]
                    .retain(|entry| entry.object != object);
            }
        }
    }

    /// Opts this game into name-level hand departures (issue #531, see
    /// [`GameState::forget_departing_hand_object`]). Meant for a new game:
    /// rows kept before the switch stay as the copy-level rule left them.
    pub fn enable_hand_departures_by_name_v1(&mut self) {
        self.hand_departures_by_name_v1 = true;
    }

    /// Enables name-level reveals and departures for a new game.
    pub fn enable_hand_knowledge_by_name_v2(&mut self) {
        self.hand_knowledge_by_name_v2 = true;
    }

    /// Updates the other player's rows as `object` leaves its owner's hand,
    /// before the object takes its new zone. `named` says whether the move
    /// shows the card to the other player (a public zone face up, or a
    /// revealed library position).
    ///
    /// The historical rule forgets only rows of this exact copy, so a row of
    /// a revealed copy outlives the departure of an unseen copy of its name.
    /// Under [`GameState::hand_departures_by_name_v1`] the other player
    /// reads the departure as the transcript shows it, by name: a named
    /// departure ends that player's row of this copy, or else one row of
    /// the same name (copies of one name in a hand look alike, so the known
    /// copy may be the one that left; names are unique per definition, see
    /// `card_def`'s duplicate-name test); a hidden departure ends every row,
    /// since any known card may be the one that left.
    pub(crate) fn forget_departing_hand_object(&mut self, object: ObjectId, named: bool) {
        if self.hand_departures_by_name_v1 || self.hand_knowledge_by_name_v2 {
            let (owner, card_def) = {
                let departing = self.objects.get(object);
                (departing.owner, departing.card_def)
            };
            let objects = &self.objects;
            for observer in [PlayerId::P0, PlayerId::P1] {
                if observer == owner {
                    continue;
                }
                let rows = &mut self.hand_knowledge[observer.index()][owner.index()];
                if !named {
                    rows.clear();
                    continue;
                }
                let ended = rows
                    .iter()
                    .position(|row| row.object == object)
                    .or_else(|| {
                        rows.iter()
                            .position(|row| objects.get(row.object).card_def == card_def)
                    });
                if let Some(index) = ended {
                    rows.remove(index);
                }
            }
        }
        self.forget_hand_object(object);
    }

    pub(crate) fn record_hand_departure_v3(&mut self, object: ObjectId, to: Zone, named: bool) {
        if !self.reveal_meaning_v3_enabled() {
            return;
        }
        let card = self.objects.get(object);
        if card.v4.is_token || card.spell_copy_origin.is_some() {
            return;
        }
        let owner = card.owner;
        let def = card.card_def;
        let name = crate::card_def::CARD_DEFS[usize::from(def)].name;
        let named = self
            .reveal_meaning_v3
            .departure(object, owner, name, to, named);
        if let Some(knowledge) = &mut self.reveal_knowledge_v4 {
            let observer = owner.opponent();
            knowledge[observer.index()].depart(owner, named.then_some(def), 1);
            self.bind_reveal_names_v4(observer, owner);
        }
    }

    pub(crate) fn reveal_meaning_v3_enabled(&self) -> bool {
        self.reveal_meaning_v3.enabled() || self.reveal_knowledge_v4.is_some()
    }

    pub(crate) fn note_hand_reveal_v3(
        &mut self,
        observer: PlayerId,
        owner: PlayerId,
        object: ObjectId,
        meaning: RevealV3,
    ) {
        if !self.reveal_meaning_v3_enabled() || matches!(meaning, RevealV3::Omit) {
            return;
        }
        let card = self.objects.get(object);
        if !card.v4.is_token && card.spell_copy_origin.is_none() {
            self.note_visible_hand_reveal_v3(observer, owner, [card.card_def].into_iter(), meaning);
        }
    }

    pub(crate) fn note_public_hand_reveal_group_v3(
        &mut self,
        owner: PlayerId,
        objects: impl IntoIterator<Item = ObjectId>,
        meaning: RevealV3,
    ) {
        if !self.reveal_meaning_v3_enabled() {
            return;
        }
        let definitions: Vec<_> = objects
            .into_iter()
            .map(|object| self.objects.get(object))
            .filter(|card| {
                card.owner == owner
                    && card.zone == Zone::Hand
                    && !card.v4.is_token
                    && card.spell_copy_origin.is_none()
            })
            .map(|card| card.card_def)
            .collect();
        for observer in [PlayerId::P0, PlayerId::P1] {
            self.note_visible_hand_reveal_v3(observer, owner, definitions.iter().copied(), meaning);
        }
    }

    fn note_visible_hand_reveal_v3(
        &mut self,
        observer: PlayerId,
        owner: PlayerId,
        definitions: impl Iterator<Item = u16> + Clone,
        meaning: RevealV3,
    ) {
        self.reveal_meaning_v3.reveal_group(
            observer,
            owner,
            definitions
                .clone()
                .map(|id| crate::card_def::CARD_DEFS[usize::from(id)].name),
            meaning,
        );
        if observer == owner {
            return;
        }
        if let Some(knowledge) = &mut self.reveal_knowledge_v4 {
            for name in definitions {
                meaning.apply(&mut knowledge[observer.index()], owner, name);
            }
            self.bind_reveal_names_v4(observer, owner);
        }
    }

    /// The legacy observation and sampler use object rows. Bind the public
    /// minima to deterministic representatives inside this sampled world.
    pub(crate) fn bind_reveal_names_v4(&mut self, observer: PlayerId, owner: PlayerId) {
        let Some(knowledge) = &self.reveal_knowledge_v4 else {
            return;
        };
        let mut hand = self.players[owner.index()].hand.clone();
        hand.sort_unstable();
        let mut rows = Vec::new();
        for (def, minimum) in knowledge[observer.index()].hand(owner) {
            for &object in hand
                .iter()
                .filter(|&&id| {
                    let card = self.objects.get(id);
                    card.card_def == def && !card.v4.is_token && card.spell_copy_origin.is_none()
                })
                .take(minimum)
            {
                rows.push(HandKnowledgeEntry {
                    object,
                    zone_change_count: self.objects.get(object).zone_change_count,
                });
            }
        }
        rows.sort_unstable_by_key(|entry| entry.object);
        self.hand_knowledge[observer.index()][owner.index()] = rows;
    }

    /// An effect or paid cost visibly shows one whole group at once. The
    /// legacy copy-bound ledger is updated in its original order.
    #[cfg_attr(test, track_caller)]
    pub(crate) fn reveal_public_hand_group_v3(
        &mut self,
        owner: PlayerId,
        objects: impl Iterator<Item = ObjectId> + Clone,
    ) -> Result<(), String> {
        use crate::reveal_meaning_v3::RevealV3;
        for object in objects.clone() {
            for observer in [PlayerId::P0, PlayerId::P1] {
                self.reveal_distinct_hand_card_with_meaning_v3(
                    observer,
                    owner,
                    object,
                    RevealV3::Omit,
                )?;
            }
        }
        self.note_public_hand_reveal_group_v3(owner, objects, RevealV3::Present);
        Ok(())
    }

    /// A card of `owner`'s hand has just left face down to a public zone
    /// (foretell), after its move was read by name. Under
    /// [`GameState::hand_departures_by_name_v1`] the other player cannot
    /// tell which card it was, so every row of that hand ends, as for any
    /// hidden departure. Off, nothing changes.
    pub(crate) fn forget_hand_after_face_down_departure_v1(&mut self, owner: PlayerId) {
        if self.hand_departures_by_name_v1 || self.hand_knowledge_by_name_v2 {
            self.hand_knowledge[owner.opponent().index()][owner.index()].clear();
        }
    }

    /// Clears exact identities another observer knew in `owner`'s hand.
    /// A private subset choice from the whole hand invalidates even facts
    /// about cards that remain: retaining them would reveal which hidden
    /// candidates were moved by elimination.
    pub(crate) fn clear_nonowner_hand_knowledge(&mut self, owner: PlayerId) {
        if self.reveal_knowledge_v4.is_some() {
            return;
        }
        for observer in [PlayerId::P0, PlayerId::P1] {
            if observer != owner {
                self.hand_knowledge[observer.index()][owner.index()].clear();
            }
        }
    }

    /// Clears zone-incarnation relations from the moving object and all
    /// reverse references to it. This is called before/while zone-change
    /// generation advances so an attachment or exile provenance link can
    /// never silently reconnect to a later incarnation.
    pub(crate) fn clear_object_relations(&mut self, object: ObjectId) {
        for (_, candidate) in self.objects.iter_mut() {
            candidate.attachments.retain(|&attached| attached != object);
            if candidate
                .v4
                .attached_to
                .is_some_and(|link| link.object == object)
            {
                candidate.v4.attached_to = None;
                let definition = &crate::card_def::CARD_DEFS[candidate.card_def as usize];
                if definition.bestow.is_some() {
                    let mut subtype_ids = definition
                        .subtypes
                        .iter()
                        .map(|subtype| subtype.stable_id())
                        .collect::<Vec<_>>();
                    subtype_ids.sort_unstable();
                    subtype_ids.dedup();
                    candidate.v4.effective_subtype_ids = subtype_ids;
                }
            }
            if candidate
                .v4
                .exiled_by
                .is_some_and(|link| link.object == object)
            {
                candidate.v4.exiled_by = None;
            }
        }
        let moving = self.objects.get_mut(object);
        moving.attachments.clear();
        moving.v4.attached_to = None;
        moving.v4.exiled_by = None;
        crate::standard_cards_v1::refresh_aegis_copies(self);
    }

    /// Checks the exact two-way attachment graph. Restored state must never
    /// accept a self-link or a dangling, stale, duplicate, or asymmetric relation.
    pub fn validate_attachment_relations(&self) -> Result<(), ObjectId> {
        for (id, object) in self.objects.iter() {
            if object.zone != Zone::Battlefield
                && (object.v4.attached_to.is_some() || !object.attachments.is_empty())
            {
                return Err(id);
            }
            if let Some(link) = object.v4.attached_to {
                let Some(host) = self.objects.try_get(link.object) else {
                    return Err(id);
                };
                // CR 301.5c, 301.6, 303.4d forbid self-links and attachment cycles.
                if link.object == id
                    || object.zone != Zone::Battlefield
                    || host.zone != Zone::Battlefield
                    || host.zone_change_count != link.zone_change_count
                    || host
                        .attachments
                        .iter()
                        .filter(|&&source| source == id)
                        .count()
                        != 1
                {
                    return Err(id);
                }
                let mut cursor = link.object;
                let mut steps = 0usize;
                let limit = self.objects.len();
                while let Some(next_link) = self
                    .objects
                    .try_get(cursor)
                    .and_then(|current| current.v4.attached_to)
                {
                    if next_link.object == id || steps >= limit {
                        return Err(id);
                    }
                    cursor = next_link.object;
                    steps += 1;
                }
            }
            for (index, &source) in object.attachments.iter().enumerate() {
                if object.attachments[..index].contains(&source) {
                    return Err(id);
                }
                let Some(attachment) = self.objects.try_get(source) else {
                    return Err(id);
                };
                if object.zone != Zone::Battlefield
                    || attachment.zone != Zone::Battlefield
                    || attachment.v4.attached_to
                        != Some(ObjectLinkV4 {
                            object: id,
                            zone_change_count: object.zone_change_count,
                        })
                {
                    return Err(source);
                }
            }
        }
        Ok(())
    }

    /// Reattaches one exact source incarnation to one exact host incarnation.
    /// The caller owns target legality; this helper owns only the generic
    /// two-way attachment contract.
    pub(crate) fn attach_object_exact(
        &mut self,
        source: ObjectId,
        source_zone_change_count: u32,
        target: ObjectId,
        target_zone_change_count: u32,
    ) -> Result<(), ObjectId> {
        self.validate_attachment_relations()?;
        if source == target {
            return Err(source);
        }
        let Some(source_live) = self.objects.try_get(source) else {
            return Err(source);
        };
        let Some(target_live) = self.objects.try_get(target) else {
            return Err(target);
        };
        if source_live.zone != Zone::Battlefield
            || source_live.zone_change_count != source_zone_change_count
            || target_live.zone != Zone::Battlefield
            || target_live.zone_change_count != target_zone_change_count
        {
            return Err(source);
        }
        if crate::progenitus_v1::attachment_forbidden(self, source, target) {
            return Err(source);
        }
        let host_link = ObjectLinkV4 {
            object: target,
            zone_change_count: target_zone_change_count,
        };
        let changed_host = source_live.v4.attached_to != Some(host_link);
        if (cfg!(feature = "limited-fdn-fixtures") || cfg!(feature = "standard-magezero-fixtures"))
            && changed_host
        {
            let timestamp = crate::engine::next_timestamp(self);
            self.objects.get_mut(source).v4.layer_timestamp = Some(timestamp);
        }
        for (_, candidate) in self.objects.iter_mut() {
            candidate.attachments.retain(|&attached| attached != source);
        }
        self.objects.get_mut(source).v4.attached_to = None;
        self.objects.get_mut(source).v4.attached_to = Some(ObjectLinkV4 {
            object: target,
            zone_change_count: target_zone_change_count,
        });
        let attachments = &mut self.objects.get_mut(target).attachments;
        attachments.push(source);
        attachments.sort_unstable();
        attachments.dedup();
        crate::standard_cards_v1::refresh_aegis_copies(self);
        if changed_host {
            crate::standard_cards_v1::aegis_attached(self, source, host_link);
            #[cfg(feature = "eternal-fixtures")]
            crate::eternal_cube_c9b_v1::after_attachment(self, target);
        }
        self.validate_attachment_relations()?;
        crate::fake_your_own_death_v50::return_aura::record_attachment(
            self,
            ObjectLinkV4 {
                object: source,
                zone_change_count: source_zone_change_count,
            },
            host_link,
        )
        .map_err(|_| source)?;
        if crate::doubling_season_v48::requires_successor(self) {
            crate::season_token_attachment_v48::record(
                self,
                crate::season_token_attachment_v48::JournalV48::AttachmentCommitted {
                    source: ObjectLinkV4 {
                        object: source,
                        zone_change_count: source_zone_change_count,
                    },
                    host: host_link,
                },
            );
        }
        Ok(())
    }

    /// Returns the acting observer's currently valid, position-sorted facts
    /// about `owner`'s library. Callers should not inspect a different
    /// observer's row while producing a perspective-limited observation.
    pub fn known_library_cards(
        &self,
        observer: PlayerId,
        owner: PlayerId,
    ) -> &[LibraryKnowledgeEntry] {
        &self.library_knowledge[observer.index()][owner.index()]
    }

    /// Records that `observer` looked at the first `count` cards of `owner`'s
    /// library in their current order. Existing knowledge below that prefix is
    /// retained because revealing a prefix does not randomize the rest.
    #[cfg_attr(test, track_caller)]
    pub fn reveal_library_top(&mut self, observer: PlayerId, owner: PlayerId, count: usize) {
        let count = count.min(self.players[owner.index()].library.len());
        #[cfg(test)]
        if observer != owner && count > 0 {
            note_opponent_reveal_site_v1("library", std::panic::Location::caller());
        }
        let mut entries = self.library_knowledge[observer.index()][owner.index()].clone();
        entries.retain(|entry| entry.position as usize >= count);
        for position in 0..count {
            let object = self.players[owner.index()].library[position];
            entries.push(LibraryKnowledgeEntry {
                position: position as u32,
                object,
                zone_change_count: self.objects.get(object).zone_change_count,
            });
        }
        entries.sort_by_key(|entry| entry.position);
        self.library_knowledge[observer.index()][owner.index()] = entries;
        let positions = (0..count)
            .map(|position| {
                (
                    position as u32,
                    self.players[owner.index()].library[position],
                )
            })
            .collect();
        self.note_observation(ObservationNoteKindV1::LibraryLooked {
            observer,
            owner,
            positions,
        });
    }

    /// Records one exact, publicly determined library position without
    /// revealing any identities above or below it. The caller must already
    /// have applied any insertion/removal position shifts.
    #[cfg_attr(test, track_caller)]
    pub(crate) fn reveal_library_position(
        &mut self,
        observer: PlayerId,
        owner: PlayerId,
        position: usize,
    ) {
        #[cfg(test)]
        if observer != owner {
            note_opponent_reveal_site_v1("library", std::panic::Location::caller());
        }
        let object = *self.players[owner.index()]
            .library
            .get(position)
            .expect("revealed library position must exist");
        let zone_change_count = self.objects.get(object).zone_change_count;
        let entries = &mut self.library_knowledge[observer.index()][owner.index()];
        entries.retain(|entry| {
            entry.position as usize != position
                && !(entry.object == object && entry.zone_change_count == zone_change_count)
        });
        entries.push(LibraryKnowledgeEntry {
            position: position as u32,
            object,
            zone_change_count,
        });
        entries.sort_by_key(|entry| entry.position);
        self.note_observation(ObservationNoteKindV1::LibraryLooked {
            observer,
            owner,
            positions: vec![(position as u32, object)],
        });
    }

    /// Reorders exactly the top `ordered.len()` cards. The supplied ids must
    /// be a permutation of the current prefix. Observers in `revealed_to`
    /// learn the resulting order; everyone else loses facts inside the
    /// changed prefix while retaining facts below it.
    #[cfg_attr(test, track_caller)]
    pub fn reorder_library_top(
        &mut self,
        owner: PlayerId,
        ordered: &[ObjectId],
        revealed_to: &[PlayerId],
    ) -> Result<(), String> {
        #[cfg(test)]
        if !ordered.is_empty() && revealed_to.iter().any(|&observer| observer != owner) {
            note_opponent_reveal_site_v1("reorder", std::panic::Location::caller());
        }
        let count = ordered.len();
        let library = &self.players[owner.index()].library;
        if count > library.len() {
            return Err(format!(
                "cannot reorder {count} cards in a library of {}",
                library.len()
            ));
        }
        let mut expected = library[..count].to_vec();
        let mut actual = ordered.to_vec();
        expected.sort_unstable();
        actual.sort_unstable();
        if actual != expected {
            return Err("reordered library prefix is not an exact permutation".to_string());
        }

        self.players[owner.index()].library[..count].copy_from_slice(ordered);
        for observer in [PlayerId::P0, PlayerId::P1] {
            let knows_result = revealed_to.contains(&observer);
            let entries = &mut self.library_knowledge[observer.index()][owner.index()];
            entries.retain(|entry| entry.position as usize >= count);
            if knows_result {
                for (position, &object) in ordered.iter().enumerate() {
                    entries.push(LibraryKnowledgeEntry {
                        position: position as u32,
                        object,
                        zone_change_count: self.objects.get(object).zone_change_count,
                    });
                }
                entries.sort_by_key(|entry| entry.position);
            }
        }
        self.note_observation(ObservationNoteKindV1::LibraryReordered {
            owner,
            ordered: ordered.to_vec(),
            revealed_to: revealed_to.to_vec(),
        });
        Ok(())
    }

    /// Atomically applies one private scry result to an exact, incarnation-
    /// bound library prefix. `retained_top` is top-to-bottom and
    /// `ordered_bottom` is shallow-to-deep (the last element becomes the
    /// physical bottom card). The untouched tail retains its order.
    ///
    /// Every validation runs before either the library or perspective-scoped
    /// knowledge changes. The owner learns the exact resulting retained top
    /// and ordered bottom. Other observers lose facts about an ambiguous
    /// multi-card private prefix while facts in the untouched tail shift up
    /// by the number of cards moved to the bottom. A one-card scry is
    /// deterministic once its public keep/bottom branch is known, so an
    /// observer's pre-existing exact fact for that card is preserved at its
    /// new position.
    ///
    /// This primitive intentionally emits no SCRY, SCRY_TO_BOTTOM, or SCRIED
    /// event. Full replacement/trigger event hooks remain deferred until a
    /// supported replacement or trigger observes them; callers must not
    /// synthesize a partial public event sequence around this private atomic
    /// transition. Higher-count scry also requires XMage-order bottom
    /// commitment before any retained-top ordering.
    pub(crate) fn apply_scry_result(
        &mut self,
        owner: PlayerId,
        expected_prefix: &[ObjectLinkV4],
        retained_top: &[ObjectId],
        ordered_bottom: &[ObjectId],
    ) -> Result<(), String> {
        let library = &self.players[owner.index()].library;
        let prefix_len = expected_prefix.len();
        if prefix_len > library.len() {
            return Err(format!(
                "scry prefix of {prefix_len} exceeds live library length {}",
                library.len()
            ));
        }
        for (position, expected) in expected_prefix.iter().enumerate() {
            if library[position] != expected.object {
                return Err("scry-bound library prefix changed order or identity".to_string());
            }
            let object = self.objects.try_get(expected.object).ok_or_else(|| {
                format!("scry-bound object {} no longer exists", expected.object.0)
            })?;
            if object.owner != owner
                || object.zone != Zone::Library
                || object.zone_change_count != expected.zone_change_count
            {
                return Err(format!(
                    "scry-bound object {} changed owner, zone, or incarnation",
                    expected.object.0
                ));
            }
        }

        let mut expected_objects = expected_prefix
            .iter()
            .map(|binding| binding.object)
            .collect::<Vec<_>>();
        let mut result_objects = retained_top
            .iter()
            .chain(ordered_bottom)
            .copied()
            .collect::<Vec<_>>();
        expected_objects.sort_unstable();
        result_objects.sort_unstable();
        if result_objects != expected_objects {
            return Err(
                "scry retained-top and ordered-bottom groups do not partition the bound prefix"
                    .to_string(),
            );
        }

        let library_len = library.len();
        let bottom_count = ordered_bottom.len();
        let untouched_tail = library[prefix_len..].to_vec();
        let mut result_library = Vec::with_capacity(library_len);
        result_library.extend_from_slice(retained_top);
        result_library.extend_from_slice(&untouched_tail);
        result_library.extend_from_slice(ordered_bottom);
        debug_assert_eq!(result_library.len(), library_len);

        let mut result_knowledge: [Vec<LibraryKnowledgeEntry>; 2] =
            std::array::from_fn(|_| Vec::new());
        for observer in [PlayerId::P0, PlayerId::P1] {
            let old = &self.library_knowledge[observer.index()][owner.index()];
            let updated = &mut result_knowledge[observer.index()];

            // Untouched-tail facts remain exact and simply move shallower by
            // one slot for every bound-prefix card moved to the bottom.
            updated.extend(old.iter().filter_map(|entry| {
                if entry.position as usize >= prefix_len {
                    Some(LibraryKnowledgeEntry {
                        position: entry.position - bottom_count as u32,
                        object: entry.object,
                        zone_change_count: entry.zone_change_count,
                    })
                } else {
                    None
                }
            }));

            if observer == owner {
                for (position, &object) in retained_top.iter().enumerate() {
                    updated.push(LibraryKnowledgeEntry {
                        position: position as u32,
                        object,
                        zone_change_count: self.objects.get(object).zone_change_count,
                    });
                }
                let bottom_start = library_len - bottom_count;
                for (offset, &object) in ordered_bottom.iter().enumerate() {
                    updated.push(LibraryKnowledgeEntry {
                        position: (bottom_start + offset) as u32,
                        object,
                        zone_change_count: self.objects.get(object).zone_change_count,
                    });
                }
            } else if prefix_len == 1 {
                // With one bound card, the public keep-vs-bottom branch fixes
                // its resulting position. Preserve the fact only if this
                // observer actually knew that exact original incarnation.
                let expected = expected_prefix[0];
                if old.iter().any(|entry| {
                    entry.position == 0
                        && entry.object == expected.object
                        && entry.zone_change_count == expected.zone_change_count
                }) {
                    updated.push(LibraryKnowledgeEntry {
                        position: if bottom_count == 1 {
                            (library_len - 1) as u32
                        } else {
                            0
                        },
                        object: expected.object,
                        zone_change_count: expected.zone_change_count,
                    });
                }
            }
            updated.sort_by_key(|entry| entry.position);
        }

        self.players[owner.index()].library = result_library;
        for observer in [PlayerId::P0, PlayerId::P1] {
            self.library_knowledge[observer.index()][owner.index()] =
                std::mem::take(&mut result_knowledge[observer.index()]);
        }
        self.note_observation(ObservationNoteKindV1::LibraryScried {
            owner,
            retained_top: retained_top.to_vec(),
            ordered_bottom: ordered_bottom.to_vec(),
        });
        Ok(())
    }

    /// Read-only preflight of one library shuffle in either randomness mode.
    /// Validates the owner exactly, snapshots the complete legacy RNG or
    /// derives the v2 substream for the owner's committed ordinal (checking
    /// the successor before derivation), and mutates nothing.
    pub(crate) fn preflight_library_shuffle(
        &self,
        owner: PlayerId,
    ) -> Result<LibraryShuffleToken, LibraryShuffleError> {
        use crate::environment_randomization_v2 as env2;
        let owner = library_shuffle_owner(owner)?;
        let authorization = match &self.randomness {
            GameRandomnessState::Legacy(rng) => {
                LibraryShuffleAuthorization::Legacy { expected_rng: *rng }
            }
            GameRandomnessState::EnvironmentV2(v2) => {
                let physical_owner = physical_owner_v2_exact(owner)?;
                let ordinal = v2.next_live_shuffle_ordinal(physical_owner);
                let next_ordinal = ordinal
                    .checked_add(1)
                    .ok_or(LibraryShuffleError::ExhaustedOwnerOrdinal)?;
                let derived_seed = env2::derive_environment_randomization_seed_v2(
                    v2.pair_environment_seed(),
                    physical_owner,
                    env2::ShufflePurposeV2::InGameLibraryShuffle,
                    ordinal,
                )?;
                LibraryShuffleAuthorization::EnvironmentV2 {
                    pair_root: v2.pair_environment_seed(),
                    ordinal,
                    next_ordinal,
                    derived_seed,
                }
            }
        };
        Ok(LibraryShuffleToken {
            owner,
            authorization,
        })
    }

    /// Token-validated commit of one library shuffle. Rechecks the caller
    /// owner, mode, and complete authorization against the state (legacy: the
    /// entire expected RNG; v2: root, the selected owner's committed ordinal,
    /// the checked successor, and a freshly derived seed) before any
    /// mutation, then computes the shuffled library and successor randomness
    /// locally and assigns library, randomness, and knowledge atomically.
    /// Only the selected owner's counter is checked, so P0 and P1 tokens
    /// preflighted from the same state commit in either order.
    pub(crate) fn commit_library_shuffle(
        &mut self,
        owner: PlayerId,
        token: LibraryShuffleToken,
    ) -> Result<(), LibraryShuffleError> {
        use crate::environment_randomization_v2 as env2;
        let owner = library_shuffle_owner(owner)?;
        if token.owner != owner {
            return Err(LibraryShuffleError::CallerOwnerMismatch);
        }
        match (&self.randomness, &token.authorization) {
            (
                GameRandomnessState::Legacy(rng),
                LibraryShuffleAuthorization::Legacy { expected_rng },
            ) => {
                if rng != expected_rng {
                    return Err(LibraryShuffleError::TokenStateMismatch);
                }
                let mut next_rng = *expected_rng;
                let mut library = self.players[owner.index()].library.clone();
                for i in (1..library.len()).rev() {
                    let j = (next_rng.next_u64() % (i as u64 + 1)) as usize;
                    library.swap(i, j);
                }
                self.players[owner.index()].library = library;
                self.randomness = GameRandomnessState::Legacy(next_rng);
                self.clear_library_knowledge(owner);
                Ok(())
            }
            (
                GameRandomnessState::EnvironmentV2(v2),
                LibraryShuffleAuthorization::EnvironmentV2 {
                    pair_root,
                    ordinal,
                    next_ordinal,
                    derived_seed,
                },
            ) => {
                let physical_owner = physical_owner_v2_exact(owner)?;
                if v2.pair_environment_seed() != *pair_root {
                    return Err(LibraryShuffleError::TokenStateMismatch);
                }
                let current = v2.next_live_shuffle_ordinal(physical_owner);
                if current != *ordinal {
                    return Err(LibraryShuffleError::TokenStateMismatch);
                }
                let expected_successor = current
                    .checked_add(1)
                    .ok_or(LibraryShuffleError::ExhaustedOwnerOrdinal)?;
                if expected_successor != *next_ordinal {
                    return Err(LibraryShuffleError::TokenStateMismatch);
                }
                let recomputed = env2::derive_environment_randomization_seed_v2(
                    *pair_root,
                    physical_owner,
                    env2::ShufflePurposeV2::InGameLibraryShuffle,
                    current,
                )?;
                if recomputed != *derived_seed {
                    return Err(LibraryShuffleError::TokenStateMismatch);
                }
                let mut library = self.players[owner.index()].library.clone();
                env2::shuffle_slice_in_place_v2(recomputed, &mut library);
                // Frozen local-computation rule: build the successor
                // randomness on a local clone of the validated current v2
                // state, then perform only infallible assignments.
                let mut successor_randomness = v2.clone();
                successor_randomness.set_live_shuffle_ordinal(physical_owner, expected_successor);
                self.players[owner.index()].library = library;
                self.randomness = GameRandomnessState::EnvironmentV2(successor_randomness);
                self.clear_library_knowledge(owner);
                Ok(())
            }
            _ => Err(LibraryShuffleError::TokenStateMismatch),
        }
    }

    /// The checked one-shot: preflight and commit one library shuffle in the
    /// state's randomness mode. Legacy states produce exactly the historical
    /// shuffle and RNG succession; v2 states consume exactly one owner
    /// ordinal. Fallible: callers must propagate the error. Crate-private
    /// because no external caller requires it; effect frames are the only
    /// consumers.
    /// Sample one public graveyard card without changing either zone order
    /// or library knowledge. Reuses the checked environment randomness
    /// transaction on a private projection and commits only its RNG state.
    pub(crate) fn random_graveyard_card_v1(
        &mut self,
        owner: PlayerId,
    ) -> Result<Option<ObjectId>, LibraryShuffleError> {
        let owner = library_shuffle_owner(owner)?;
        let cards = self.players[owner.index()]
            .graveyard
            .iter()
            .copied()
            .filter(|id| {
                let card = self.objects.get(*id);
                card.zone == Zone::Graveyard
                    && card.owner == owner
                    && !card.v4.is_token
                    && !crate::card_def::CARD_DEFS[card.card_def as usize].is_token
                    && card.spell_copy_origin.is_none()
            })
            .collect::<Vec<_>>();
        if cards.len() < 2 {
            return Ok(cards.first().copied());
        }
        let mut projected = self.clone();
        projected.players[owner.index()].library = cards;
        projected.shuffle_library(owner)?;
        let chosen = projected.players[owner.index()].library.first().copied();
        self.randomness = projected.randomness;
        Ok(chosen)
    }

    /// Sample one card in `owner`'s hand at random without changing any zone
    /// order or knowledge (Urza's Bauble). Same checked randomness
    /// transaction as `random_graveyard_card_v1`.
    pub(crate) fn random_hand_card_v1(
        &mut self,
        owner: PlayerId,
    ) -> Result<Option<ObjectId>, LibraryShuffleError> {
        let owner = library_shuffle_owner(owner)?;
        let cards = self.players[owner.index()]
            .hand
            .iter()
            .copied()
            .filter(|id| {
                let card = self.objects.get(*id);
                card.zone == Zone::Hand && card.owner == owner
            })
            .collect::<Vec<_>>();
        if cards.len() < 2 {
            return Ok(cards.first().copied());
        }
        let mut projected = self.clone();
        projected.players[owner.index()].library = cards;
        projected.shuffle_library(owner)?;
        let chosen = projected.players[owner.index()].library.first().copied();
        self.randomness = projected.randomness;
        Ok(chosen)
    }

    /// Sample up to `count` distinct cards of `owner`'s hand at random
    /// (Hymn to Tourach, Mind Twist), without changing any zone order. A
    /// hand of at most `count` cards yields all of them and consumes no
    /// randomness; otherwise one checked shuffle of the hand picks the first
    /// `count`, the same transaction as `random_hand_card_v1`.
    pub(crate) fn random_hand_cards_v1(
        &mut self,
        owner: PlayerId,
        count: usize,
    ) -> Result<Vec<ObjectId>, LibraryShuffleError> {
        let owner = library_shuffle_owner(owner)?;
        let cards = self.players[owner.index()]
            .hand
            .iter()
            .copied()
            .filter(|id| {
                let card = self.objects.get(*id);
                card.zone == Zone::Hand && card.owner == owner
            })
            .collect::<Vec<_>>();
        if cards.len() <= count {
            return Ok(cards);
        }
        let mut projected = self.clone();
        projected.players[owner.index()].library = cards;
        projected.shuffle_library(owner)?;
        let chosen = projected.players[owner.index()]
            .library
            .iter()
            .copied()
            .take(count)
            .collect();
        self.randomness = projected.randomness;
        Ok(chosen)
    }

    /// Flip a coin for `player` (Mana Crypt): true when they win the flip.
    /// Same checked randomness transaction as `random_hand_card_v1`, over a
    /// private two-entry projection; no zone or knowledge changes.
    pub(crate) fn flip_coin_v1(&mut self, player: PlayerId) -> Result<bool, LibraryShuffleError> {
        let player = library_shuffle_owner(player)?;
        let heads = ObjectId(0);
        let mut projected = self.clone();
        projected.players[player.index()].library = vec![heads, ObjectId(1)];
        projected.shuffle_library(player)?;
        let won = projected.players[player.index()].library.first() == Some(&heads);
        self.randomness = projected.randomness;
        Ok(won)
    }

    pub(crate) fn shuffle_library(&mut self, owner: PlayerId) -> Result<(), LibraryShuffleError> {
        let token = self.preflight_library_shuffle(owner)?;
        self.commit_library_shuffle(owner, token)
    }

    /// Randomizes only the bottom `count` cards. The same checked randomness
    /// transaction supplies both legacy and environment-v2 permutations;
    /// unrelated library positions and their known identities stay intact.
    pub(crate) fn randomize_library_bottom_v1(
        &mut self,
        owner: PlayerId,
        count: usize,
    ) -> Result<(), LibraryShuffleError> {
        let owner = library_shuffle_owner(owner)?;
        let len = self.players[owner.index()].library.len();
        let count = count.min(len);
        if count < 2 {
            return Ok(());
        }
        // The journal has no note for a bottom-only randomization, so the
        // Spellbench history tracker would keep stale position facts. No
        // Pauper board card reaches this; refuse rather than drift.
        if self.engine.spellbench_neutral_v1.choices {
            return Err(LibraryShuffleError::SpellbenchNeutralPartialRandomization);
        }
        let start = len - count;
        let mut staged = self.clone();
        staged.players[owner.index()].library =
            self.players[owner.index()].library[start..].to_vec();
        staged.shuffle_library(owner)?;
        self.players[owner.index()].library[start..]
            .copy_from_slice(&staged.players[owner.index()].library);
        self.randomness = staged.randomness;
        for observer in [PlayerId::P0, PlayerId::P1] {
            self.library_knowledge[observer.index()][owner.index()]
                .retain(|entry| (entry.position as usize) < start);
        }
        Ok(())
    }

    /// Randomizes only the top `count` cards (Triumph of Saint Katherine's
    /// pile), the counterpart of `randomize_library_bottom_v1`: the same
    /// checked randomness transaction, with every position fact in the
    /// randomized prefix dropped and deeper positions and their known
    /// identities intact.
    pub(crate) fn randomize_library_top_v1(
        &mut self,
        owner: PlayerId,
        count: usize,
    ) -> Result<(), LibraryShuffleError> {
        let owner = library_shuffle_owner(owner)?;
        let len = self.players[owner.index()].library.len();
        let count = count.min(len);
        if count < 2 {
            return Ok(());
        }
        // As for the bottom: the journal has no note for a partial
        // randomization, so refuse rather than drift.
        if self.engine.spellbench_neutral_v1.choices {
            return Err(LibraryShuffleError::SpellbenchNeutralPartialRandomization);
        }
        let mut staged = self.clone();
        staged.players[owner.index()].library =
            self.players[owner.index()].library[..count].to_vec();
        staged.shuffle_library(owner)?;
        self.players[owner.index()].library[..count]
            .copy_from_slice(&staged.players[owner.index()].library);
        self.randomness = staged.randomness;
        for observer in [PlayerId::P0, PlayerId::P1] {
            self.library_knowledge[observer.index()][owner.index()]
                .retain(|entry| (entry.position as usize) >= count);
        }
        Ok(())
    }

    /// Read-only shared view of the legacy RNG; `None` on an environment-v2
    /// state. There is deliberately no mutable RNG accessor: randomness
    /// advances only through the library-shuffle transaction. Same-module
    /// tests that genuinely need to perturb the RNG mutate the private enum
    /// directly.
    /// Offline certificate-invariance diagnostic. Returns a private copy only.
    #[cfg(any(test, feature = "experimental-burn-net8-packed-cuda-v1"))]
    pub(crate) fn diagnostic_certificate_rng_clone_v1(&self) -> Self {
        let mut copy = self.clone();
        match &mut copy.randomness {
            GameRandomnessState::Legacy(rng) => {
                rng.next_u64();
            }
            GameRandomnessState::EnvironmentV2(v2) => {
                use crate::environment_randomization_v2::{
                    GameEnvironmentRandomizationV2, PhysicalOwnerV2,
                };
                let mut changed = GameEnvironmentRandomizationV2::new(
                    v2.pair_environment_seed() ^ 0x5a5a_a5a5_1248_8421,
                );
                for owner in [PhysicalOwnerV2::P0, PhysicalOwnerV2::P1] {
                    changed.set_live_shuffle_ordinal(owner, v2.next_live_shuffle_ordinal(owner));
                }
                *v2 = changed;
            }
        }
        copy
    }

    /// Install an independent future stream on an already disposable analysis
    /// clone: additive V3 search and opt-in census future V2. Never derive
    /// `seed` from this state's real random stream.
    /// Preserve mode and past physical-owner shuffle counters.
    pub(crate) fn resample_future_randomness_for_search_v3(&mut self, seed: u64) {
        match &mut self.randomness {
            GameRandomnessState::Legacy(rng) => *rng = SplitMix64::seed(seed),
            GameRandomnessState::EnvironmentV2(v2) => {
                use crate::environment_randomization_v2::{
                    GameEnvironmentRandomizationV2, PhysicalOwnerV2,
                };
                let mut replacement = GameEnvironmentRandomizationV2::new(seed);
                for owner in [PhysicalOwnerV2::P0, PhysicalOwnerV2::P1] {
                    replacement
                        .set_live_shuffle_ordinal(owner, v2.next_live_shuffle_ordinal(owner));
                }
                *v2 = replacement;
            }
        }
    }

    pub fn legacy_rng(&self) -> Option<&SplitMix64> {
        match &self.randomness {
            GameRandomnessState::Legacy(rng) => Some(rng),
            GameRandomnessState::EnvironmentV2(_) => None,
        }
    }

    /// Read-only shared view of the environment-v2 randomness state; `None`
    /// on a legacy state.
    pub fn environment_randomization_v2(
        &self,
    ) -> Option<&crate::environment_randomization_v2::GameEnvironmentRandomizationV2> {
        match &self.randomness {
            GameRandomnessState::Legacy(_) => None,
            GameRandomnessState::EnvironmentV2(v2) => Some(v2),
        }
    }

    /// Explicit v2 constructor: identical zone construction to the legacy
    /// `new_from_libraries`, but the randomness state is the environment-v2
    /// pair root with both live-shuffle ordinals at zero and no generic RNG.
    /// The mode is never inferred: callers choose this constructor
    /// explicitly with libraries already shuffled by the v2 initial-shuffle
    /// substreams.
    pub fn new_from_libraries_environment_v2(
        library0: &[u16],
        library1: &[u16],
        card_name: impl Fn(u16) -> String,
        pair_environment_seed: u64,
    ) -> GameState {
        // Thin wrapper, same discipline as `new_from_libraries` above.
        Self::new_from_libraries_environment_v2_with_starting_player_v1(
            library0,
            library1,
            card_name,
            pair_environment_seed,
            PlayerId::P0,
        )
    }

    /// Opt-in sibling of [`GameState::new_from_libraries_environment_v2`]
    /// taking an explicit starting player. Composes the starting-player
    /// authority with the environment-randomization-v2 construction path, so
    /// a P1-first request against an envrand-v2 game does not silently fall
    /// back to P0-first (`P1-METAMORPHIC-AUDIT-DESIGN-V4.md` Section 1.2's
    /// downstream-assumption audit, first bullet).
    pub fn new_from_libraries_environment_v2_with_starting_player_v1(
        library0: &[u16],
        library1: &[u16],
        card_name: impl Fn(u16) -> String,
        pair_environment_seed: u64,
        starting_player: PlayerId,
    ) -> GameState {
        let mut state = GameState::new_from_libraries_with_starting_player_v1(
            library0,
            library1,
            card_name,
            0,
            starting_player,
        );
        state.randomness = GameRandomnessState::EnvironmentV2(
            crate::environment_randomization_v2::GameEnvironmentRandomizationV2::new(
                pair_environment_seed,
            ),
        );
        state
    }

    /// Clears all observers' facts about one library. Used for shuffles and
    /// other whole-library randomization; known-position insertions/removals
    /// instead shift every still-valid fact precisely.
    pub(crate) fn clear_library_knowledge(&mut self, owner: PlayerId) {
        for observer in [PlayerId::P0, PlayerId::P1] {
            self.library_knowledge[observer.index()][owner.index()].clear();
        }
        self.note_observation(ObservationNoteKindV1::LibraryRandomized { owner });
    }

    /// Updates position facts after a card at a publicly determined library
    /// position leaves. Top-card draws, mills, and impulse exile all use this
    /// exact shift operation.
    pub(crate) fn note_library_removal(&mut self, owner: PlayerId, position: usize) {
        self.note_observation(ObservationNoteKindV1::LibraryRemoval {
            owner,
            position: position as u32,
        });
        for observer in [PlayerId::P0, PlayerId::P1] {
            let entries = &mut self.library_knowledge[observer.index()][owner.index()];
            entries.retain(|entry| entry.position as usize != position);
            for entry in entries {
                if entry.position as usize > position {
                    entry.position -= 1;
                }
            }
        }
    }

    /// Updates exact position facts after an identity-hidden insertion at a
    /// known library position. The inserted card is not learned here, but
    /// every previously known card at or below the insertion remains known
    /// and shifts one slot deeper. A caller with explicit visibility may
    /// reveal the inserted prefix after the zone change commits.
    pub(crate) fn note_library_insertion(&mut self, owner: PlayerId, position: usize) {
        self.note_observation(ObservationNoteKindV1::LibraryInsertion {
            owner,
            position: position as u32,
        });
        for observer in [PlayerId::P0, PlayerId::P1] {
            for entry in &mut self.library_knowledge[observer.index()][owner.index()] {
                if entry.position as usize >= position {
                    entry.position = entry
                        .position
                        .checked_add(1)
                        .expect("a live library position fits u32");
                }
            }
        }
    }

    /// Placeholder zone transition (hand -> battlefield) used by tests and
    /// future step logic; no mana cost / land-drop accounting here.
    pub fn move_hand_to_battlefield(&mut self, player: PlayerId, id: ObjectId) -> bool {
        let ps = &mut self.players[player.index()];
        let Some(pos) = ps.hand.iter().position(|&h| h == id) else {
            return false;
        };
        ps.hand.remove(pos);
        ps.battlefield.push(id);
        self.record_hand_departure_v3(id, Zone::Battlefield, true);
        self.forget_departing_hand_object(id, true);
        self.clear_object_relations(id);
        let turn = self.turn_key_v1();
        let enters_battlefield_tapped = crate::card_def::CARD_DEFS
            [self.objects.get(id).card_def as usize]
            .enters_battlefield_tapped;
        let obj = self.objects.get_mut(id);
        obj.zone = Zone::Battlefield;
        obj.tapped = enters_battlefield_tapped;
        obj.summoning_sick = true;
        obj.damage = 0;
        obj.counters = Counters::default();
        obj.attachments.clear();
        obj.zone_change_count += 1;
        obj.v4
            .reset_for_zone_change(obj.card_def, Zone::Battlefield, turn);
        true
    }

    /// Fast in-process FNV-1a over Rust's derived `Hash`. This is used only for
    /// hot-path mutation/rollback checks and deliberately is not an artifact
    /// interchange contract; it may depend on target width and Rust hashing
    /// details.
    pub fn state_hash(&self) -> u64 {
        let mut hasher = Fnv1a64::new();
        self.hash(&mut hasher);
        hasher.finish()
    }

    /// Cross-platform privileged audit hash: FNV-1a-64 over deterministic
    /// compact JSON bytes for a versioned, full-state envelope. Struct field
    /// order, enum spellings, and stored `Vec`/array order are part of this
    /// versioned artifact contract.
    pub fn diagnostic_state_hash(&self) -> u64 {
        fnv1a64(&diagnostic_state_hash_bytes(self))
    }

    /// The exact frozen algorithm identity of `diagnostic_state_hash` for
    /// this state's randomness representation: the legacy v8 constant on a
    /// legacy state, the environment-v2 v9 constant on a v2 state.
    pub fn diagnostic_state_hash_algorithm(&self) -> &'static str {
        match &self.randomness {
            GameRandomnessState::Legacy(_) => DIAGNOSTIC_STATE_HASH_ALGORITHM,
            GameRandomnessState::EnvironmentV2(_) => DIAGNOSTIC_STATE_HASH_ALGORITHM_ENVIRONMENT_V2,
        }
    }
}

struct Fnv1a64 {
    state: u64,
}

impl Fnv1a64 {
    fn new() -> Fnv1a64 {
        Fnv1a64 {
            state: 0xcbf29ce484222325,
        }
    }
}

impl Hasher for Fnv1a64 {
    fn finish(&self) -> u64 {
        self.state
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.state ^= u64::from(byte);
            self.state = self.state.wrapping_mul(0x100000001b3);
        }
    }
}

#[derive(Serialize)]
struct DiagnosticStateHashEnvelopeV8<'a> {
    schema_version: u32,
    state: &'a GameState,
}

/// Separately typed v9 identity for environment-v2 states. Final Pauper-pool
/// Initiative, Undercity, Bestow, X, and chosen-cost bindings change the full
/// serialized state for both randomness modes, so legacy advances from v7 to
/// v8 and environment-v2 advances from v8 to v9.
pub const DIAGNOSTIC_STATE_HASH_ALGORITHM_ENVIRONMENT_V2: &str =
    "fnv1a64-serde-json-game-state-envelope-v9";
pub const DIAGNOSTIC_STATE_HASH_ENVELOPE_SCHEMA_VERSION_ENVIRONMENT_V2: u32 = 9;

#[derive(Serialize)]
struct DiagnosticStateHashEnvelopeV9<'a> {
    schema_version: u32,
    state: &'a GameState,
}

fn diagnostic_state_hash_bytes(state: &GameState) -> Vec<u8> {
    match &state.randomness {
        GameRandomnessState::Legacy(_) => serde_json::to_vec(&DiagnosticStateHashEnvelopeV8 {
            schema_version: DIAGNOSTIC_STATE_HASH_ENVELOPE_SCHEMA_VERSION,
            state,
        })
        .expect("GameState diagnostic hash envelope must serialize"),
        GameRandomnessState::EnvironmentV2(_) => {
            serde_json::to_vec(&DiagnosticStateHashEnvelopeV9 {
                schema_version: DIAGNOSTIC_STATE_HASH_ENVELOPE_SCHEMA_VERSION_ENVIRONMENT_V2,
                state,
            })
            .expect("GameState v9 diagnostic hash envelope must serialize")
        }
    }
}

/// `serde(default = ...)` for `GameState::starting_player`: reproduces the
/// legacy hardcoded-`P0` literal so a missing field on deserialize (every
/// pre-existing serialized state) resolves to the exact old behavior.
fn default_starting_player_v1() -> PlayerId {
    PlayerId::P0
}

/// `serde(skip_serializing_if = ...)` for `GameState::starting_player`: omits
/// the field from the wire entirely when it is the legacy default, so a
/// P0-first game serializes with exactly the pre-change byte sequence (no
/// new JSON key appears).
fn starting_player_is_p0_v1(starting_player: &PlayerId) -> bool {
    *starting_player == PlayerId::P0
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut state = 0xcbf29ce484222325;
    for &byte in bytes {
        state ^= u64::from(byte);
        state = state.wrapping_mul(0x100000001b3);
    }
    state
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_speed_source_bindings_preserve_the_legacy_encoding() {
        #[derive(Hash, Serialize)]
        struct LegacySpeed {
            speeds: [u8; 2],
            last_increase: Option<CreatureDeathTurnV1>,
        }
        let previous = LegacySpeed {
            speeds: [2, 3],
            last_increase: Some(CreatureDeathTurnV1 {
                turn: 5,
                active_player: PlayerId::P1,
            }),
        };
        let wire = serde_json::to_string(&previous).unwrap();
        let current: SpeedV1 = serde_json::from_str(&wire).unwrap();
        assert_eq!(serde_json::to_string(&current).unwrap(), wire);
        let mut old_hash = std::collections::hash_map::DefaultHasher::new();
        let mut new_hash = std::collections::hash_map::DefaultHasher::new();
        previous.hash(&mut old_hash);
        current.hash(&mut new_hash);
        assert_eq!(old_hash.finish(), new_hash.finish());
    }

    fn two_card_libraries() -> (Vec<u16>, Vec<u16>) {
        (vec![1, 2, 3], vec![4, 5, 6, 7])
    }

    fn debug_names(card_def: u16) -> String {
        format!("card-{card_def}")
    }

    #[test]
    fn new_from_libraries_assigns_ids_p0_first() {
        let (lib0, lib1) = two_card_libraries();
        let state = GameState::new_from_libraries(&lib0, &lib1, debug_names, 42);

        assert_eq!(state.objects.len(), 7);
        assert_eq!(
            state.players[0].library,
            vec![ObjectId(0), ObjectId(1), ObjectId(2)]
        );
        assert_eq!(
            state.players[1].library,
            vec![ObjectId(3), ObjectId(4), ObjectId(5), ObjectId(6)]
        );
        assert_eq!(state.objects.get(ObjectId(0)).card_def, 1);
        assert_eq!(state.objects.get(ObjectId(3)).card_def, 4);
    }

    #[test]
    fn draw_removes_top_of_library_and_appends_to_hand() {
        let (lib0, lib1) = two_card_libraries();
        let mut state = GameState::new_from_libraries(&lib0, &lib1, debug_names, 1);

        let drawn = state.draw_card(PlayerId::P0).unwrap();
        assert_eq!(drawn, ObjectId(0)); // was index 0 = top
        assert_eq!(state.players[0].library, vec![ObjectId(1), ObjectId(2)]);
        assert_eq!(state.players[0].hand, vec![ObjectId(0)]);
        assert_eq!(state.objects.get(ObjectId(0)).zone, Zone::Hand);

        let drawn2 = state.draw_card(PlayerId::P0).unwrap();
        assert_eq!(drawn2, ObjectId(1));
        assert_eq!(state.players[0].hand, vec![ObjectId(0), ObjectId(1)]);
    }

    #[test]
    fn library_knowledge_is_perspective_scoped_and_draw_shifts_positions() {
        let (lib0, lib1) = two_card_libraries();
        let mut state = GameState::new_from_libraries(&lib0, &lib1, debug_names, 1);

        state.reveal_library_top(PlayerId::P0, PlayerId::P0, 3);
        assert_eq!(
            state
                .known_library_cards(PlayerId::P0, PlayerId::P0)
                .iter()
                .map(|entry| (entry.position, entry.object))
                .collect::<Vec<_>>(),
            vec![(0, ObjectId(0)), (1, ObjectId(1)), (2, ObjectId(2))]
        );
        assert!(state
            .known_library_cards(PlayerId::P1, PlayerId::P0)
            .is_empty());

        assert_eq!(state.draw_card(PlayerId::P0), Some(ObjectId(0)));
        assert_eq!(
            state
                .known_library_cards(PlayerId::P0, PlayerId::P0)
                .iter()
                .map(|entry| (entry.position, entry.object))
                .collect::<Vec<_>>(),
            vec![(0, ObjectId(1)), (1, ObjectId(2))]
        );
    }

    #[test]
    fn reorder_reveals_only_to_named_observers_and_shuffle_clears_everyone() {
        let (lib0, lib1) = two_card_libraries();
        let mut state = GameState::new_from_libraries(&lib0, &lib1, debug_names, 7);
        state.reveal_library_top(PlayerId::P0, PlayerId::P0, 3);
        state.reveal_library_top(PlayerId::P1, PlayerId::P0, 3);

        state
            .reorder_library_top(
                PlayerId::P0,
                &[ObjectId(2), ObjectId(0), ObjectId(1)],
                &[PlayerId::P0],
            )
            .unwrap();
        assert_eq!(
            state.players[0].library,
            vec![ObjectId(2), ObjectId(0), ObjectId(1)]
        );
        assert_eq!(
            state
                .known_library_cards(PlayerId::P0, PlayerId::P0)
                .iter()
                .map(|entry| entry.object)
                .collect::<Vec<_>>(),
            vec![ObjectId(2), ObjectId(0), ObjectId(1)]
        );
        assert!(state
            .known_library_cards(PlayerId::P1, PlayerId::P0)
            .is_empty());

        state
            .shuffle_library(PlayerId::P0)
            .expect("legacy shuffle succeeds");
        assert!(state
            .known_library_cards(PlayerId::P0, PlayerId::P0)
            .is_empty());
        assert!(state
            .known_library_cards(PlayerId::P1, PlayerId::P0)
            .is_empty());
    }

    #[test]
    fn invalid_library_reorder_is_rejected_without_mutation() {
        let (lib0, lib1) = two_card_libraries();
        let mut state = GameState::new_from_libraries(&lib0, &lib1, debug_names, 1);
        let before = state.clone();
        assert!(state
            .reorder_library_top(PlayerId::P0, &[ObjectId(0), ObjectId(0)], &[PlayerId::P0])
            .is_err());
        assert_eq!(state, before);
    }

    #[test]
    fn draw_from_empty_library_is_none_and_noop() {
        let mut state = GameState::new_from_libraries(&[], &[1], debug_names, 1);
        assert_eq!(state.draw_card(PlayerId::P0), None);
        assert!(state.players[0].hand.is_empty());
    }

    #[test]
    fn object_id_stable_across_multiple_zone_moves() {
        let (lib0, lib1) = two_card_libraries();
        let mut state = GameState::new_from_libraries(&lib0, &lib1, debug_names, 7);

        let id = state.draw_card(PlayerId::P0).unwrap();
        assert_eq!(id, ObjectId(0));
        assert_eq!(state.objects.get(id).zone, Zone::Hand);

        let moved = state.move_hand_to_battlefield(PlayerId::P0, id);
        assert!(moved);
        assert_eq!(id, ObjectId(0)); // same id throughout: library -> hand -> battlefield
        assert_eq!(state.objects.get(id).zone, Zone::Battlefield);
        assert!(state.players[0].battlefield.contains(&id));
        assert!(!state.players[0].hand.contains(&id));
        assert!(!state.players[0].library.contains(&id));
    }

    /// A resolved permanent spell copy (707.10f): a token that entered the
    /// battlefield from the stack at generation one, keeping its origin.
    fn resolved_copy_token(state: &mut GameState) -> ObjectId {
        let parent = ObjectId(0);
        let token = ObjectId(1);
        state.players[PlayerId::P0.index()]
            .library
            .retain(|&object| object != token);
        state.players[PlayerId::P0.index()].battlefield.push(token);
        let parent_object = state.objects.get(parent).clone();
        let live = state.objects.get_mut(token);
        live.zone = Zone::Battlefield;
        live.zone_change_count = 1;
        live.v4.is_token = true;
        live.spell_copy_origin = Some(SpellCopyOriginV4 {
            parent,
            parent_card_def: live.card_def,
            parent_owner: parent_object.owner,
            parent_controller: parent_object.controller,
            parent_stack_zone_change_count: parent_object.zone_change_count,
            parent_was_copy: false,
            source_types_v1: Default::default(),
        });
        token
    }

    #[test]
    fn resolved_copy_token_battlefield_contract_is_exact_and_stale_after_it_leaves() {
        let (lib0, lib1) = two_card_libraries();
        let mut state = GameState::new_from_libraries(&lib0, &lib1, debug_names, 7);
        let token = resolved_copy_token(&mut state);
        let target = Target::Object(token);
        let contract = StackTargetContractV4::capture(&state, target);
        let valid = |state: &GameState, contract| {
            stack_target_contract_is_structurally_valid(
                state,
                TargetSpec::AnyTarget,
                0,
                target,
                contract,
            )
        };
        assert!(valid(&state, contract));

        // Forged: the stack generation named as a battlefield target.
        let StackTargetContractV4::Object {
            object,
            card_def,
            owner,
            controller,
            spell_copy_origin,
            ..
        } = contract
        else {
            panic!("an object contract");
        };
        let forged = |zone_change_count| StackTargetContractV4::Object {
            object,
            card_def,
            owner,
            controller,
            zone: Zone::Battlefield,
            zone_change_count,
            spell_copy_origin,
        };
        assert!(!valid(&state, forged(0)), "the stack generation");
        assert!(!valid(&state, forged(2)), "a future generation");

        // Forged: a different copy origin.
        let mut other_origin = spell_copy_origin.expect("a copy origin");
        other_origin.parent_stack_zone_change_count += 1;
        let mismatched = StackTargetContractV4::Object {
            object,
            card_def,
            owner,
            controller,
            zone: Zone::Battlefield,
            zone_change_count: 1,
            spell_copy_origin: Some(other_origin),
        };
        assert!(!valid(&state, mismatched), "a mismatched origin");

        // Not a token: copy provenance on a nontoken permanent.
        let mut nontoken = state.clone();
        nontoken.objects.get_mut(token).v4.is_token = false;
        assert!(!valid(&nontoken, contract), "a nontoken permanent");

        // After the token leaves the battlefield the contract is stale.
        let mut departed = state.clone();
        let live = departed.objects.get_mut(token);
        live.zone = Zone::Graveyard;
        live.zone_change_count = 2;
        assert!(valid(&departed, contract), "a stale target");
    }

    #[test]
    fn physical_target_contract_rejects_a_forged_copy_origin_in_a_later_generation() {
        let (lib0, lib1) = two_card_libraries();
        let mut state = GameState::new_from_libraries(&lib0, &lib1, debug_names, 7);
        let parent = ObjectId(0);
        let target = ObjectId(1);
        state.players[PlayerId::P0.index()]
            .library
            .retain(|&object| object != target);
        state.players[PlayerId::P0.index()].battlefield.push(target);
        state.objects.get_mut(target).zone = Zone::Battlefield;
        let contract = StackTargetContractV4::capture(&state, Target::Object(target));
        assert!(stack_target_contract_is_structurally_valid(
            &state,
            TargetSpec::AnyTarget,
            0,
            Target::Object(target),
            contract,
        ));

        state.objects.get_mut(target).zone_change_count += 1;
        assert!(stack_target_contract_is_structurally_valid(
            &state,
            TargetSpec::AnyTarget,
            0,
            Target::Object(target),
            contract,
        ));

        let parent_object = state.objects.get(parent).clone();
        state.objects.get_mut(target).spell_copy_origin = Some(SpellCopyOriginV4 {
            parent,
            parent_card_def: state.objects.get(target).card_def,
            parent_owner: parent_object.owner,
            parent_controller: parent_object.controller,
            parent_stack_zone_change_count: parent_object.zone_change_count,
            parent_was_copy: false,
            source_types_v1: Default::default(),
        });
        assert!(
            !stack_target_contract_is_structurally_valid(
                &state,
                TargetSpec::AnyTarget,
                0,
                Target::Object(target),
                contract,
            ),
            "copy provenance is immutable for the arena object, even across later generations"
        );
    }

    #[test]
    fn state_hash_is_deterministic_for_identical_sequences() {
        let (lib0, lib1) = two_card_libraries();
        let mut a = GameState::new_from_libraries(&lib0, &lib1, debug_names, 99);
        let mut b = GameState::new_from_libraries(&lib0, &lib1, debug_names, 99);

        a.draw_card(PlayerId::P0);
        a.draw_card(PlayerId::P1);
        b.draw_card(PlayerId::P0);
        b.draw_card(PlayerId::P1);

        assert_eq!(a, b);
        assert_eq!(a.state_hash(), b.state_hash());
        assert_eq!(a.diagnostic_state_hash(), b.diagnostic_state_hash());
    }

    /// Builds the canonical legacy capture state: the exact state the frozen
    /// diagnostic golden uses (two-card libraries, seed 99, one draw each).
    #[test]
    fn observation_journal_is_excluded_from_equality_hash_and_snapshots() {
        let mut journalled = legacy_capture_state();
        let plain = journalled.clone();
        let before = plain.observation_journal.notes().len();
        journalled.reveal_library_top(PlayerId::P1, PlayerId::P0, 1);
        journalled.library_knowledge = plain.library_knowledge.clone();
        journalled
            .observation_journal
            .record_damage_public_owner_v3(0, journalled.players[0].hand[0], PlayerId::P0);
        assert_eq!(journalled.observation_journal.notes().len(), before + 1);
        assert_eq!(journalled, plain);
        let hash = |state: &GameState| {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            state.hash(&mut hasher);
            hasher.finish()
        };
        assert_eq!(hash(&journalled), hash(&plain));
        assert_eq!(
            serde_json::to_string(&journalled).unwrap(),
            serde_json::to_string(&plain).unwrap()
        );
    }

    #[test]
    fn observation_journal_anchors_notes_to_the_event_history() {
        let mut state = legacy_capture_state();
        let top = state.players[0].library[0];
        let before = state.observation_journal.notes().len();
        state
            .engine
            .event_history
            .push(crate::event::CommittedEvent::UpkeepBegan {
                player: PlayerId::P0,
            });
        let anchor = state.engine.event_history.len();
        state.reveal_library_top(PlayerId::P1, PlayerId::P0, 1);
        state.clear_library_knowledge(PlayerId::P0);
        let notes = &state.observation_journal.notes()[before..];
        assert_eq!(notes.len(), 2);
        assert_eq!(notes[0].history_len, anchor);
        assert_eq!(
            notes[0].kind,
            ObservationNoteKindV1::LibraryLooked {
                observer: PlayerId::P1,
                owner: PlayerId::P0,
                positions: vec![(0, top)],
            }
        );
        assert_eq!(
            notes[1].kind,
            ObservationNoteKindV1::LibraryRandomized {
                owner: PlayerId::P0
            }
        );
        let wire = serde_json::to_value(&notes[1]).unwrap();
        assert_eq!(wire["kind"], "library_randomized");
        assert_eq!(wire["history_len"], anchor);
    }

    fn legacy_capture_state() -> GameState {
        let (lib0, lib1) = two_card_libraries();
        let mut state = GameState::new_from_libraries(&lib0, &lib1, debug_names, 99);
        state.draw_card(PlayerId::P0);
        state.draw_card(PlayerId::P1);
        state
    }

    /// Gate 1 of environment-v2 step 2: the sealed historical bytes. The
    /// captured v5 GameState JSON and diagnostic envelope remain immutable,
    /// while additive state fields may make the current serializer emit a
    /// successor representation. The historical JSON must still deserialize
    /// to the same semantic legacy state under defaults.
    #[test]
    fn legacy_randomization_bytes_are_sealed() {
        let artifact_text = crate::environment_randomization_v2::LEGACY_STATE_BYTES_V1;
        {
            use sha2::Digest as _;
            let mut hasher = sha2::Sha256::new();
            hasher.update(artifact_text.as_bytes());
            let observed = hasher
                .finalize()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            assert_eq!(
                observed,
                crate::environment_randomization_v2::LEGACY_STATE_BYTES_SHA256_V1,
                "sealed legacy-byte artifact does not match its pinned SHA-256"
            );
        }
        let artifact: serde_json::Value =
            serde_json::from_str(artifact_text).expect("decode legacy byte artifact");
        let object = artifact.as_object().expect("artifact is an object");
        let mut keys: Vec<&str> = object.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "diagnostic_envelope_json",
                "diagnostic_hash_hex",
                "schema",
                "state_hash_hex",
                "state_json",
            ],
            "sealed artifact must carry exactly the five frozen keys"
        );
        for key in object.keys() {
            assert!(
                object[key].is_string(),
                "sealed artifact value {key} must be a JSON string"
            );
        }
        assert_eq!(
            artifact["schema"].as_str().expect("schema"),
            "mtg-kernel-legacy-randomization-bytes/v1"
        );
        let historical_state_json = artifact["state_json"].as_str().expect("state_json");
        let restored: GameState =
            serde_json::from_str(historical_state_json).expect("historical state remains readable");
        assert_eq!(
            restored,
            legacy_capture_state(),
            "historical defaults no longer recover the canonical legacy state"
        );
        let historical_envelope =
            format!(r#"{{"schema_version":5,"state":{historical_state_json}}}"#);
        assert_eq!(
            historical_envelope,
            artifact["diagnostic_envelope_json"]
                .as_str()
                .expect("envelope json"),
            "sealed v5 diagnostic envelope bytes changed"
        );
        assert_eq!(
            format!("{:016x}", fnv1a64(historical_envelope.as_bytes())),
            artifact["diagnostic_hash_hex"].as_str().expect("hash hex"),
            "sealed v5 diagnostic hash changed"
        );
        assert_eq!(
            artifact["state_hash_hex"].as_str().expect("state hash hex"),
            "edb76411c96ff4ee",
            "sealed historical hot-path hash changed"
        );
        assert_eq!(
            artifact["diagnostic_hash_hex"].as_str().expect("hash hex"),
            "865030b60d413489"
        );
    }

    fn v2_capture_state(root: u64) -> GameState {
        let (lib0, lib1) = two_card_libraries();
        let mut state =
            GameState::new_from_libraries_environment_v2(&lib0, &lib1, debug_names, root);
        state.draw_card(PlayerId::P0);
        state.draw_card(PlayerId::P1);
        state
    }

    const V2_FRAGMENT_7: &str = "\"environment_randomization_v2\":{\"pair_environment_seed\":7,\"next_live_shuffle_ordinal\":[0,0]}";

    fn v2_json_with_randomness(fragment: &str) -> String {
        let v2_json = serde_json::to_string(&v2_capture_state(7)).expect("v2 serializes");
        assert!(
            v2_json.contains(V2_FRAGMENT_7),
            "compact [p0,p1] wire bytes must appear verbatim"
        );
        v2_json.replacen(V2_FRAGMENT_7, fragment, 1)
    }

    fn assert_rejected(json: &str, label: &str) {
        assert!(
            serde_json::from_str::<GameState>(json).is_err(),
            "{label} must be rejected"
        );
    }

    #[test]
    fn randomness_representation_rejects_hybrid_and_unknown_forms() {
        let legacy_json =
            serde_json::to_string(&legacy_capture_state()).expect("legacy state serializes");
        let rng_key = "\"rng\":";
        let rng_start = legacy_json.find(rng_key).expect("legacy rng key present");
        let rng_end = legacy_json[rng_start..]
            .find("},")
            .map(|offset| rng_start + offset + 1)
            .expect("legacy rng object terminates");
        let rng_fragment = &legacy_json[rng_start..rng_end];

        assert_rejected(
            &legacy_json.replacen(rng_fragment, &format!("{rng_fragment},{V2_FRAGMENT_7}"), 1),
            "both tags, legacy first",
        );
        assert_rejected(
            &legacy_json.replacen(rng_fragment, &format!("{V2_FRAGMENT_7},{rng_fragment}"), 1),
            "both tags, v2 first",
        );
        assert_rejected(
            &legacy_json.replacen(rng_fragment, &format!("{rng_fragment},{rng_fragment}"), 1),
            "duplicate legacy tag",
        );
        assert_rejected(
            &v2_json_with_randomness(&format!("{V2_FRAGMENT_7},{V2_FRAGMENT_7}")),
            "duplicate valid v2 tag",
        );
        // Duplicate v2 tags with two distinct valid payloads, both orders.
        const V2_FRAGMENT_7_ADVANCED: &str = "\"environment_randomization_v2\":{\"pair_environment_seed\":7,\"next_live_shuffle_ordinal\":[1,0]}";
        assert_rejected(
            &v2_json_with_randomness(&format!("{V2_FRAGMENT_7},{V2_FRAGMENT_7_ADVANCED}")),
            "distinct duplicate v2 tags, base first",
        );
        assert_rejected(
            &v2_json_with_randomness(&format!("{V2_FRAGMENT_7_ADVANCED},{V2_FRAGMENT_7}")),
            "distinct duplicate v2 tags, advanced first",
        );
        let v2_json = serde_json::to_string(&v2_capture_state(7)).expect("v2 serializes");
        assert_rejected(
            &v2_json.replacen(V2_FRAGMENT_7, &format!("{V2_FRAGMENT_7},{rng_fragment}"), 1),
            "v2 then legacy tag",
        );
        assert_rejected(
            &legacy_json.replacen(&format!("{rng_fragment},"), "", 1),
            "neither tag",
        );
        assert_rejected(
            &legacy_json.replacen(rng_fragment, &format!("{rng_fragment},\"garbage\":1"), 1),
            "unknown outer key after the randomness tag",
        );
        assert_rejected(
            &legacy_json.replacen(rng_fragment, &format!("\"garbage\":1,{rng_fragment}"), 1),
            "unknown outer key before the randomness tag",
        );
        assert_rejected(
            &v2_json_with_randomness(&format!("{V2_FRAGMENT_7},\"garbage\":1")),
            "unknown outer key after the v2 tag",
        );
        assert_rejected(
            &v2_json_with_randomness(&format!("\"garbage\":1,{V2_FRAGMENT_7}")),
            "unknown outer key before the v2 tag",
        );
        // The nested legacy RNG object is strict: exactly one `state` member.
        let padded_rng = rng_fragment.replacen('}', ",\"junk\":1}", 1);
        assert_rejected(
            &legacy_json.replacen(rng_fragment, &padded_rng, 1),
            "extra nested legacy RNG member",
        );
        assert_rejected(
            &v2_json_with_randomness("\"environment_randomization_v2\":null"),
            "null v2 payload",
        );
        assert_rejected(
            &legacy_json.replacen(rng_fragment, "\"rng\":null", 1),
            "null legacy payload",
        );
        assert!(serde_json::from_str::<GameState>(&legacy_json).is_ok());
        assert!(serde_json::from_str::<GameState>(&v2_json).is_ok());
    }

    #[test]
    fn v2_nested_serde_matrix() {
        for (fragment, label) in [
            (
                "\"environment_randomization_v2\":{\"next_live_shuffle_ordinal\":[0,0]}",
                "missing root",
            ),
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":7}",
                "missing ordinal array",
            ),
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":7,\"next_live_shuffle_ordinal\":[0,0],\"extra\":1}",
                "extra nested key",
            ),
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":7,\"next_live_shuffle_ordinal\":[]}",
                "ordinal array length 0",
            ),
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":7,\"next_live_shuffle_ordinal\":[0]}",
                "ordinal array length 1",
            ),
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":7,\"next_live_shuffle_ordinal\":[0,0,0]}",
                "ordinal array length 3",
            ),
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":7,\"next_live_shuffle_ordinal\":0}",
                "scalar in place of array",
            ),
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":7,\"next_live_shuffle_ordinal\":{}}",
                "object in place of array",
            ),
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":7,\"next_live_shuffle_ordinal\":null}",
                "null in place of array",
            ),
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":7,\"next_live_shuffle_ordinal\":[-1,0]}",
                "negative ordinal",
            ),
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":18446744073709551616,\"next_live_shuffle_ordinal\":[0,0]}",
                "root greater than u64",
            ),
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":-1,\"next_live_shuffle_ordinal\":[0,0]}",
                "negative root",
            ),
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":7,\"next_live_shuffle_ordinal\":[18446744073709551616,0]}",
                "ordinal greater than u64",
            ),
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":null,\"next_live_shuffle_ordinal\":[0,0]}",
                "null root",
            ),
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":7,\"pair_environment_seed\":7,\"next_live_shuffle_ordinal\":[0,0]}",
                "duplicate nested key",
            ),
        ] {
            assert_rejected(&v2_json_with_randomness(fragment), label);
        }

        // Serialized extremes: root u64::MAX round-trips; stored ordinal
        // u64::MAX deserializes and only preflight rejects it.
        let max_root = v2_json_with_randomness(
            "\"environment_randomization_v2\":{\"pair_environment_seed\":18446744073709551615,\"next_live_shuffle_ordinal\":[0,0]}",
        );
        let state: GameState = serde_json::from_str(&max_root).expect("root u64::MAX is legal");
        assert_eq!(
            state
                .environment_randomization_v2()
                .expect("v2")
                .pair_environment_seed(),
            u64::MAX
        );
    }

    #[test]
    fn v2_exhausted_and_near_exhausted_ordinals() {
        use crate::environment_randomization_v2 as env2;
        let exhausted_json = v2_json_with_randomness(
            "\"environment_randomization_v2\":{\"pair_environment_seed\":7,\"next_live_shuffle_ordinal\":[18446744073709551615,0]}",
        );
        let exhausted: GameState =
            serde_json::from_str(&exhausted_json).expect("stored ordinal u64::MAX deserializes");
        let before_json = serde_json::to_string(&exhausted).expect("serializes");
        let before_state_hash = exhausted.state_hash();
        let before_diag = exhausted.diagnostic_state_hash();
        assert_eq!(
            exhausted
                .preflight_library_shuffle(PlayerId::P0)
                .map(|_| ()),
            Err(LibraryShuffleError::ExhaustedOwnerOrdinal),
            "exhausted ordinal must fail at preflight"
        );
        assert_eq!(
            serde_json::to_string(&exhausted).expect("serializes"),
            before_json,
            "failed preflight must be byte-exact nonmutating"
        );
        assert_eq!(exhausted.state_hash(), before_state_hash);
        assert_eq!(exhausted.diagnostic_state_hash(), before_diag);
        // P1 remains fully usable while P0 is exhausted.
        let mut usable = exhausted.clone();
        let token = usable
            .preflight_library_shuffle(PlayerId::P1)
            .expect("P1 preflight");
        usable
            .commit_library_shuffle(PlayerId::P1, token)
            .expect("P1 commit");

        // max-minus-one advances to max exactly once, then exhausts.
        let near_json = v2_json_with_randomness(
            "\"environment_randomization_v2\":{\"pair_environment_seed\":7,\"next_live_shuffle_ordinal\":[18446744073709551614,0]}",
        );
        let mut near: GameState = serde_json::from_str(&near_json).expect("deserializes");
        let token = near
            .preflight_library_shuffle(PlayerId::P0)
            .expect("max-minus-one preflight");
        near.commit_library_shuffle(PlayerId::P0, token)
            .expect("max-minus-one commit");
        assert_eq!(
            near.environment_randomization_v2()
                .expect("v2")
                .next_live_shuffle_ordinal(env2::PhysicalOwnerV2::P0),
            u64::MAX
        );
        assert_eq!(
            near.preflight_library_shuffle(PlayerId::P0).map(|_| ()),
            Err(LibraryShuffleError::ExhaustedOwnerOrdinal)
        );
    }

    #[test]
    fn v2_variant_and_counters_survive_clone_and_serde() {
        use crate::environment_randomization_v2::PhysicalOwnerV2;
        let mut state = v2_capture_state(940_001);
        let token = state
            .preflight_library_shuffle(PlayerId::P1)
            .expect("preflight succeeds on v2");
        state
            .commit_library_shuffle(PlayerId::P1, token)
            .expect("commit succeeds");
        let cloned = state.clone();
        assert_eq!(state, cloned);
        let json = serde_json::to_string(&state).expect("v2 serializes");
        let restored: GameState = serde_json::from_str(&json).expect("v2 deserializes");
        assert_eq!(state, restored);
        let v2 = restored
            .environment_randomization_v2()
            .expect("restored state is v2");
        assert_eq!(v2.next_live_shuffle_ordinal(PhysicalOwnerV2::P0), 0);
        assert_eq!(v2.next_live_shuffle_ordinal(PhysicalOwnerV2::P1), 1);
        assert_eq!(v2.pair_environment_seed(), 940_001);
    }

    /// Serialized bytes, hot hash, and diagnostic hash of one state, taken
    /// before an expected-failure transaction attempt.
    fn state_fingerprint(state: &GameState) -> (String, u64, u64) {
        (
            serde_json::to_string(state).expect("state serializes"),
            state.state_hash(),
            state.diagnostic_state_hash(),
        )
    }

    fn assert_fingerprint_unchanged(
        state: &GameState,
        fingerprint: &(String, u64, u64),
        label: &str,
    ) {
        assert_eq!(
            serde_json::to_string(state).expect("state serializes"),
            fingerprint.0,
            "{label} must leave serialized bytes identical"
        );
        assert_eq!(
            state.state_hash(),
            fingerprint.1,
            "{label} must leave the hot state hash identical"
        );
        assert_eq!(
            state.diagnostic_state_hash(),
            fingerprint.2,
            "{label} must leave the diagnostic hash identical"
        );
    }

    #[test]
    fn library_shuffle_transaction_adversarial() {
        use crate::environment_randomization_v2 as env2;
        let mut state = v2_capture_state(31);
        let stale = state
            .preflight_library_shuffle(PlayerId::P0)
            .expect("first preflight");
        let fresh = state
            .preflight_library_shuffle(PlayerId::P0)
            .expect("second preflight at same ordinal");
        match &fresh.authorization {
            LibraryShuffleAuthorization::EnvironmentV2 { derived_seed, .. } => {
                assert_eq!(
                    *derived_seed,
                    env2::derive_environment_randomization_seed_v2(
                        31,
                        env2::PhysicalOwnerV2::P0,
                        env2::ShufflePurposeV2::InGameLibraryShuffle,
                        0,
                    )
                    .expect("module derivation"),
                    "preflight seed must equal the module KDF"
                );
            }
            LibraryShuffleAuthorization::Legacy { .. } => panic!("v2 token expected"),
        }
        state
            .commit_library_shuffle(PlayerId::P0, fresh)
            .expect("fresh commit");
        let fingerprint = state_fingerprint(&state);
        assert_eq!(
            state.commit_library_shuffle(PlayerId::P0, stale),
            Err(LibraryShuffleError::TokenStateMismatch),
            "stale token must fail after the ordinal advanced"
        );
        assert_fingerprint_unchanged(&state, &fingerprint, "replayed stale token");

        // Cross-root transplant.
        let donor = v2_capture_state(31);
        let transplant = donor
            .preflight_library_shuffle(PlayerId::P1)
            .expect("donor preflight");
        let mut other_root = v2_capture_state(32);
        let fingerprint = state_fingerprint(&other_root);
        assert_eq!(
            other_root.commit_library_shuffle(PlayerId::P1, transplant),
            Err(LibraryShuffleError::TokenStateMismatch),
            "cross-root transplant must fail"
        );
        assert_fingerprint_unchanged(&other_root, &fingerprint, "cross-root transplant");

        // Wrong caller owner.
        let token = donor
            .preflight_library_shuffle(PlayerId::P0)
            .expect("owner preflight");
        let mut donor_mut = donor.clone();
        let fingerprint = state_fingerprint(&donor_mut);
        assert_eq!(
            donor_mut.commit_library_shuffle(PlayerId::P1, token),
            Err(LibraryShuffleError::CallerOwnerMismatch)
        );
        assert_fingerprint_unchanged(&donor_mut, &fingerprint, "wrong caller owner");

        // Cross-mode in both directions.
        let legacy = legacy_capture_state();
        let legacy_token = legacy
            .preflight_library_shuffle(PlayerId::P0)
            .expect("legacy preflight");
        let mut v2_state = v2_capture_state(31);
        let fingerprint = state_fingerprint(&v2_state);
        assert_eq!(
            v2_state.commit_library_shuffle(PlayerId::P0, legacy_token),
            Err(LibraryShuffleError::TokenStateMismatch)
        );
        assert_fingerprint_unchanged(&v2_state, &fingerprint, "legacy token on v2 state");
        let v2_token = v2_state
            .preflight_library_shuffle(PlayerId::P0)
            .expect("v2 preflight");
        let mut legacy_mut = legacy.clone();
        let fingerprint = state_fingerprint(&legacy_mut);
        assert_eq!(
            legacy_mut.commit_library_shuffle(PlayerId::P0, v2_token),
            Err(LibraryShuffleError::TokenStateMismatch)
        );
        assert_fingerprint_unchanged(&legacy_mut, &fingerprint, "v2 token on legacy state");
    }

    #[test]
    fn library_shuffle_rejects_invalid_owner_nonmutating() {
        for mut state in [legacy_capture_state(), v2_capture_state(45)] {
            let fingerprint = state_fingerprint(&state);
            for forged in [PlayerId(2), PlayerId(255)] {
                assert_eq!(
                    state.preflight_library_shuffle(forged).map(|_| ()),
                    Err(LibraryShuffleError::InvalidOwner),
                    "preflight must reject PlayerId({forged:?}) exactly"
                );
                assert_eq!(
                    state.shuffle_library(forged),
                    Err(LibraryShuffleError::InvalidOwner)
                );
                let token = state
                    .preflight_library_shuffle(PlayerId::P0)
                    .expect("honest preflight");
                assert_eq!(
                    state.commit_library_shuffle(forged, token),
                    Err(LibraryShuffleError::InvalidOwner),
                    "commit must reject a forged owner before any indexing"
                );
                assert_fingerprint_unchanged(&state, &fingerprint, "invalid owner");
            }
        }
    }

    #[test]
    fn library_shuffle_rejects_tampered_and_stale_tokens_nonmutating() {
        let mut state = v2_capture_state(46);
        let fingerprint = state_fingerprint(&state);
        let honest = state
            .preflight_library_shuffle(PlayerId::P0)
            .expect("honest preflight");
        let (pair_root, ordinal, next_ordinal, derived_seed) = match honest.authorization {
            LibraryShuffleAuthorization::EnvironmentV2 {
                pair_root,
                ordinal,
                next_ordinal,
                derived_seed,
            } => (pair_root, ordinal, next_ordinal, derived_seed),
            LibraryShuffleAuthorization::Legacy { .. } => panic!("v2 token expected"),
        };
        for (tampered, label) in [
            (
                LibraryShuffleAuthorization::EnvironmentV2 {
                    pair_root,
                    ordinal,
                    next_ordinal: next_ordinal + 1,
                    derived_seed,
                },
                "successor tamper",
            ),
            (
                LibraryShuffleAuthorization::EnvironmentV2 {
                    pair_root,
                    ordinal,
                    next_ordinal,
                    derived_seed: derived_seed ^ 1,
                },
                "derived-seed tamper",
            ),
            (
                LibraryShuffleAuthorization::EnvironmentV2 {
                    pair_root,
                    ordinal: ordinal + 1,
                    next_ordinal: next_ordinal + 1,
                    derived_seed,
                },
                "future-ordinal tamper",
            ),
            (
                LibraryShuffleAuthorization::EnvironmentV2 {
                    pair_root: pair_root ^ 1,
                    ordinal,
                    next_ordinal,
                    derived_seed,
                },
                "root tamper",
            ),
        ] {
            let forged_token = LibraryShuffleToken {
                owner: PlayerId::P0,
                authorization: tampered,
            };
            assert_eq!(
                state.commit_library_shuffle(PlayerId::P0, forged_token),
                Err(LibraryShuffleError::TokenStateMismatch),
                "{label} must fail"
            );
            assert_fingerprint_unchanged(&state, &fingerprint, label);
        }

        // Stale legacy RNG: the RNG advances between preflight and commit.
        let mut legacy = legacy_capture_state();
        let token = legacy
            .preflight_library_shuffle(PlayerId::P0)
            .expect("legacy preflight");
        match &mut legacy.randomness {
            GameRandomnessState::Legacy(rng) => {
                rng.next_u64();
            }
            GameRandomnessState::EnvironmentV2(_) => panic!("capture state is legacy"),
        }
        let fingerprint = state_fingerprint(&legacy);
        assert_eq!(
            legacy.commit_library_shuffle(PlayerId::P0, token),
            Err(LibraryShuffleError::TokenStateMismatch),
            "a stale legacy RNG snapshot must fail the complete-RNG recheck"
        );
        assert_fingerprint_unchanged(&legacy, &fingerprint, "stale legacy RNG");
    }

    #[test]
    fn v2_commit_applies_module_permutation_and_scopes_knowledge() {
        use crate::environment_randomization_v2 as env2;
        let mut state = v2_capture_state(59);
        state.reveal_library_top(PlayerId::P0, PlayerId::P0, 1);
        state.reveal_library_top(PlayerId::P1, PlayerId::P0, 1);
        state.reveal_library_top(PlayerId::P1, PlayerId::P1, 1);
        let p1_own_knowledge =
            state.library_knowledge[PlayerId::P1.index()][PlayerId::P1.index()].clone();
        let original = state.players[PlayerId::P0.index()].library.clone();
        let derived = env2::derive_environment_randomization_seed_v2(
            59,
            env2::PhysicalOwnerV2::P0,
            env2::ShufflePurposeV2::InGameLibraryShuffle,
            0,
        )
        .expect("module derivation");
        let mut expected = original.clone();
        env2::shuffle_slice_in_place_v2(derived, &mut expected);
        state
            .shuffle_library(PlayerId::P0)
            .expect("v2 one-shot shuffle");
        assert_eq!(
            state.players[PlayerId::P0.index()].library,
            expected,
            "commit must apply exactly the module permutation for the committed ordinal"
        );
        for observer in [PlayerId::P0, PlayerId::P1] {
            assert!(
                state.library_knowledge[observer.index()][PlayerId::P0.index()].is_empty(),
                "a shuffle must clear every observer's facts about the shuffled library"
            );
        }
        assert_eq!(
            state.library_knowledge[PlayerId::P1.index()][PlayerId::P1.index()],
            p1_own_knowledge,
            "the other owner's library knowledge must survive"
        );
        let v2 = state.environment_randomization_v2().expect("v2 state");
        assert_eq!(
            v2.next_live_shuffle_ordinal(env2::PhysicalOwnerV2::P0),
            1,
            "exactly one P0 ordinal consumed"
        );
        assert_eq!(
            v2.next_live_shuffle_ordinal(env2::PhysicalOwnerV2::P1),
            0,
            "a P0 commit must not move P1's counter"
        );
    }

    #[test]
    fn legacy_one_shot_matches_historical_shuffle_exactly() {
        let mut transactional = legacy_capture_state();
        let mut manual = legacy_capture_state();
        assert_eq!(transactional, manual);
        transactional
            .shuffle_library(PlayerId::P0)
            .expect("legacy one-shot succeeds");
        // Historical algorithm replayed by hand on the twin state.
        {
            let mut rng = *manual.legacy_rng().expect("legacy");
            let library = &mut manual.players[PlayerId::P0.index()].library;
            for i in (1..library.len()).rev() {
                let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                library.swap(i, j);
            }
            manual.randomness = GameRandomnessState::Legacy(rng);
            manual.clear_library_knowledge(PlayerId::P0);
        }
        assert_eq!(transactional, manual, "legacy behavior must be exact");
        assert_eq!(transactional.state_hash(), manual.state_hash());
    }

    #[test]
    fn v2_owner_tokens_commit_in_either_order() {
        let base = v2_capture_state(77);
        let mut forward = base.clone();
        let p0 = forward.preflight_library_shuffle(PlayerId::P0).expect("p0");
        let p1 = forward.preflight_library_shuffle(PlayerId::P1).expect("p1");
        forward
            .commit_library_shuffle(PlayerId::P0, p0)
            .expect("p0 first");
        forward
            .commit_library_shuffle(PlayerId::P1, p1)
            .expect("p1 second");
        let mut reverse = base.clone();
        let p0 = reverse.preflight_library_shuffle(PlayerId::P0).expect("p0");
        let p1 = reverse.preflight_library_shuffle(PlayerId::P1).expect("p1");
        reverse
            .commit_library_shuffle(PlayerId::P1, p1)
            .expect("p1 first");
        reverse
            .commit_library_shuffle(PlayerId::P0, p0)
            .expect("p0 second");
        assert_eq!(forward, reverse, "owner commits must commute");
        assert_eq!(forward.state_hash(), reverse.state_hash());
    }

    #[test]
    fn v2_short_libraries_advance_and_clear_knowledge() {
        use crate::environment_randomization_v2::PhysicalOwnerV2;
        for target_len in [0_usize, 1] {
            let mut state = v2_capture_state(88);
            while state.players[PlayerId::P0.index()].library.len() > target_len {
                state.players[PlayerId::P0.index()].library.pop();
            }
            if let Some(&object) = state.players[PlayerId::P0.index()].library.first() {
                for observer in [PlayerId::P0, PlayerId::P1] {
                    state.library_knowledge[observer.index()][PlayerId::P0.index()].push(
                        LibraryKnowledgeEntry {
                            position: 0,
                            object,
                            zone_change_count: state.objects.get(object).zone_change_count,
                        },
                    );
                }
            }
            let token = state
                .preflight_library_shuffle(PlayerId::P0)
                .expect("short-library preflight");
            state
                .commit_library_shuffle(PlayerId::P0, token)
                .expect("short-library commit");
            assert_eq!(
                state
                    .environment_randomization_v2()
                    .expect("v2")
                    .next_live_shuffle_ordinal(PhysicalOwnerV2::P0),
                1,
                "length-{target_len} shuffle must consume exactly one ordinal"
            );
            for observer in [PlayerId::P0, PlayerId::P1] {
                assert!(
                    state.library_knowledge[observer.index()][PlayerId::P0.index()].is_empty(),
                    "length-{target_len} shuffle must clear knowledge"
                );
            }
        }
    }

    #[test]
    fn v2_diagnostic_envelope_and_hash_sensitivity() {
        let base = v2_capture_state(11);
        let bytes = diagnostic_state_hash_bytes(&base);
        assert!(bytes.starts_with(b"{\"schema_version\":9,\"state\":{"));
        assert_eq!(
            DIAGNOSTIC_STATE_HASH_ALGORITHM_ENVIRONMENT_V2,
            "fnv1a64-serde-json-game-state-envelope-v9"
        );
        assert_eq!(
            DIAGNOSTIC_STATE_HASH_ENVELOPE_SCHEMA_VERSION_ENVIRONMENT_V2,
            9
        );
        let text = String::from_utf8(bytes).expect("ascii envelope");
        assert!(text.contains("\"environment_randomization_v2\":"));
        assert!(!text.contains("\"rng\":"));
        assert_ne!(
            legacy_capture_state().state_hash(),
            base.state_hash(),
            "legacy and v2 randomness must hash distinctly in the hot hash"
        );

        // Root, P0 ordinal, and P1 ordinal each independently change BOTH
        // the hot state hash and the diagnostic hash.
        let base_json = serde_json::to_string(&v2_capture_state(11)).expect("serializes");
        let fragment_11 = "\"environment_randomization_v2\":{\"pair_environment_seed\":11,\"next_live_shuffle_ordinal\":[0,0]}";
        assert!(base_json.contains(fragment_11));
        for (replacement, label) in [
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":12,\"next_live_shuffle_ordinal\":[0,0]}",
                "root",
            ),
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":11,\"next_live_shuffle_ordinal\":[1,0]}",
                "p0 ordinal",
            ),
            (
                "\"environment_randomization_v2\":{\"pair_environment_seed\":11,\"next_live_shuffle_ordinal\":[0,1]}",
                "p1 ordinal",
            ),
        ] {
            let variant: GameState =
                serde_json::from_str(&base_json.replacen(fragment_11, replacement, 1))
                    .expect("variant deserializes");
            assert_ne!(
                base.state_hash(),
                variant.state_hash(),
                "{label} must change the hot state hash"
            );
            assert_ne!(
                base.diagnostic_state_hash(),
                variant.diagnostic_state_hash(),
                "{label} must change the diagnostic hash"
            );
        }
    }

    #[test]
    fn diagnostic_state_hash_algorithm_dispatches_per_representation() {
        assert_eq!(
            legacy_capture_state().diagnostic_state_hash_algorithm(),
            "fnv1a64-serde-json-game-state-envelope-v8",
            "legacy states report the v8 algorithm"
        );
        assert_eq!(
            v2_capture_state(3).diagnostic_state_hash_algorithm(),
            "fnv1a64-serde-json-game-state-envelope-v9",
            "environment-v2 states report the v9 algorithm"
        );
    }

    #[test]
    fn diagnostic_state_hash_contract_and_golden_value_are_frozen() {
        let (lib0, lib1) = two_card_libraries();
        let mut state = GameState::new_from_libraries(&lib0, &lib1, debug_names, 99);
        state.draw_card(PlayerId::P0);
        state.draw_card(PlayerId::P1);

        assert_eq!(
            DIAGNOSTIC_STATE_HASH_ALGORITHM,
            "fnv1a64-serde-json-game-state-envelope-v8"
        );
        assert_eq!(DIAGNOSTIC_STATE_HASH_ENVELOPE_SCHEMA_VERSION, 8);
        assert!(
            diagnostic_state_hash_bytes(&state).starts_with(b"{\"schema_version\":8,\"state\":{")
        );
        assert_eq!(state.diagnostic_state_hash(), 0x3313_5945_dcb9_4ed1);
    }

    /// Draws to different players don't interact, so interleaving order
    /// across players is unobservable in the resulting state. This is the
    /// flip side of the "no unordered-map iteration" invariant: the only
    /// state each draw touches is `players[p].{library,hand}` and the
    /// touched object, so two draws to distinct players commute.
    #[test]
    fn state_hash_is_order_independent_across_distinct_players() {
        let (lib0, lib1) = two_card_libraries();
        let mut a = GameState::new_from_libraries(&lib0, &lib1, debug_names, 99);
        let mut b = GameState::new_from_libraries(&lib0, &lib1, debug_names, 99);

        a.draw_card(PlayerId::P0);
        a.draw_card(PlayerId::P1);
        b.draw_card(PlayerId::P1);
        b.draw_card(PlayerId::P0);

        assert_eq!(a, b);
        assert_eq!(a.state_hash(), b.state_hash());
    }

    #[test]
    fn state_hash_detects_a_genuine_state_difference() {
        let (lib0, lib1) = two_card_libraries();
        let mut a = GameState::new_from_libraries(&lib0, &lib1, debug_names, 99);
        let mut b = GameState::new_from_libraries(&lib0, &lib1, debug_names, 99);

        a.draw_card(PlayerId::P0);
        b.draw_card(PlayerId::P0);
        b.draw_card(PlayerId::P0); // b has one extra card drawn

        assert_ne!(a, b);
        assert_ne!(a.state_hash(), b.state_hash());
        assert_ne!(a.diagnostic_state_hash(), b.diagnostic_state_hash());
    }

    #[test]
    fn diagnostic_state_hash_includes_rng_and_pending_source_contract() {
        let (lib0, lib1) = two_card_libraries();
        let mut state = GameState::new_from_libraries(&lib0, &lib1, debug_names, 99);
        let initial = state.diagnostic_state_hash();
        match &mut state.randomness {
            GameRandomnessState::Legacy(rng) => {
                rng.next_u64();
            }
            GameRandomnessState::EnvironmentV2(_) => panic!("capture state is legacy"),
        }
        assert_ne!(
            state.diagnostic_state_hash(),
            initial,
            "RNG state is privileged full state"
        );

        let spell = state.players[0].library[0];
        let source_contract = StackSourceContractV4::capture(&state, spell, CastMethodV4::Normal);
        state.engine.pending_cast = Some(crate::engine::PendingCast {
            omniscience_v1: None,
            greatwurm_v1: None,
            sphinx_lore_v1: None,
            spell,
            source_contract,
            controller: PlayerId::P0,
            target_spec: crate::card_def::TargetSpec::None,
            targets_chosen: Vec::new(),
            target_contracts: Vec::new(),
            target_selection_finished: false,
            is_flashback: false,
            cast_mode: Some(crate::engine::CastMode::Normal),
            additional_cost_discarded: Some(Vec::new()),
            mode_chosen: Some(0),
            origin_zone: Zone::Hand,
            sacrifice_chosen: Vec::new(),
            kicked: Some(false),
            optional_additional_cost_paid: Some(false),
            optional_additional_cost_chosen: Vec::new(),
            optional_additional_cost_selection_finished: false,
            wide_x_value_v59: None,
            x_value: Some(0),
            chosen_creature_cost_zone: None,
            chosen_creature_cost: None,
            convoke_chosen: Vec::new(),
            convoke_finished: false,
            escape_exile_finished_v1: false,
            graveyard_cost_first_v1: None,
            hand_free_cast_v1: None,
            thornscape_white_kicker_v1: None,
            mandatory_additional_cost: None,
        });
        let ordinary_contract = state.diagnostic_state_hash();
        state
            .engine
            .pending_cast
            .as_mut()
            .unwrap()
            .source_contract
            .zone_change_count += 1;
        assert_ne!(
            state.diagnostic_state_hash(),
            ordinary_contract,
            "the diagnostic full-state envelope must not skip the pending source contract"
        );
    }

    #[test]
    fn rng_stream_is_deterministic_per_seed() {
        let mut r1 = SplitMix64::seed(12345);
        let mut r2 = SplitMix64::seed(12345);
        for _ in 0..10 {
            assert_eq!(r1.next_u64(), r2.next_u64());
        }

        let mut r3 = SplitMix64::seed(6789);
        assert_ne!(r1.next_u64(), r3.next_u64());
    }
}

#[cfg(test)]
mod soul_counter_storage_v1_tests {
    use super::*;
    use std::hash::{Hash, Hasher};

    #[derive(Default)]
    struct Bytes(Vec<u8>);
    impl Hasher for Bytes {
        fn finish(&self) -> u64 {
            0
        }
        fn write(&mut self, bytes: &[u8]) {
            self.0.extend_from_slice(bytes);
        }
    }
    fn bytes(counters: Counters) -> Vec<u8> {
        let mut out = Bytes::default();
        counters.hash(&mut out);
        out.0
    }
    #[test]
    fn absent_soul_preserves_original_counter_json_and_ten_zero_hash_bytes() {
        let original = r#"{"plus1_plus1":0,"minus1_minus1":0,"minus0_minus1":0,"stun":0,"lore":0}"#;
        let counters: Counters = serde_json::from_str(original).unwrap();
        assert_eq!(counters.soul, 0);
        assert_eq!(serde_json::to_string(&counters).unwrap(), original);
        assert_eq!(bytes(counters), vec![0; 10]);
        assert!(!counters.any());
    }
    #[test]
    fn absent_revival_preserves_counter_json_and_hash_while_positive_value_roundtrips() {
        let legacy = r#"{"plus1_plus1":0,"minus1_minus1":0,"minus0_minus1":0,"stun":0,"lore":0}"#;
        let empty: Counters = serde_json::from_str(legacy).unwrap();
        assert_eq!(serde_json::to_string(&empty).unwrap(), legacy);
        assert_eq!(bytes(empty), vec![0; 10]);
        let revival = Counters {
            revival: 8,
            ..Default::default()
        };
        assert!(revival.any());
        assert_eq!(serde_json::to_value(revival).unwrap()["revival"], 8);
        assert_ne!(bytes(revival), bytes(empty));
        assert_eq!(
            serde_json::from_slice::<Counters>(&serde_json::to_vec(&revival).unwrap()).unwrap(),
            revival
        );
    }
    #[test]
    fn sparse_stash_preserves_absent_counter_bytes_and_distinct_restorable_count() {
        let legacy = r#"{"plus1_plus1":0,"minus1_minus1":0,"minus0_minus1":0,"stun":0,"lore":0}"#;
        let empty: Counters = serde_json::from_str(legacy).unwrap();
        assert_eq!(serde_json::to_string(&empty).unwrap(), legacy);
        assert_eq!(bytes(empty), vec![0; 10]);
        assert_eq!(empty.stash, 0);
        let stash = Counters {
            stash: i32::MAX,
            ..Default::default()
        };
        assert!(stash.any());
        assert_ne!(bytes(stash), bytes(empty));
        assert_ne!(
            bytes(stash),
            bytes(Counters {
                stash: i32::MAX - 1,
                ..Default::default()
            })
        );
        assert_eq!(
            serde_json::from_slice::<Counters>(&serde_json::to_vec(&stash).unwrap()).unwrap(),
            stash
        );
    }
    #[test]
    fn soul_is_a_distinct_restorable_hashed_counter_and_zone_change_clears_it() {
        use crate::policy_observation_v6::tests::{put, ready_state_for};
        let mut state = ready_state_for(PlayerId::P0);
        let source = put(&mut state, PlayerId::P0, "Forest", Zone::Battlefield);
        state.objects.get_mut(source).counters.soul = 3;
        let counters = state.objects.get(source).counters;
        assert!(counters.any());
        assert_ne!(bytes(counters), bytes(Counters::default()));
        let other = Counters {
            soul: 2,
            ..Default::default()
        };
        assert_ne!(bytes(counters), bytes(other));
        let mut restored: GameState =
            serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
        assert_eq!(restored.objects.get(source).counters.soul, 3);
        for branch in [&mut state, &mut restored] {
            crate::event::propose_and_commit(
                branch,
                crate::event::ProposedEvent::zone_change(source, Zone::Hand),
            );
            assert_eq!(branch.objects.get(source).counters, Counters::default());
        }
        assert_eq!(
            serde_json::to_vec(&state).unwrap(),
            serde_json::to_vec(&restored).unwrap()
        );
    }

    #[test]
    fn original_soul_departures_remain_distinct_from_returned_incarnations_both_seats() {
        use crate::event::{propose_and_commit, ProposedEvent};
        use crate::policy_observation_v6::tests::{put, ready_state_for};
        for actor in [PlayerId::P0, PlayerId::P1] {
            let mut state = ready_state_for(actor);
            // Counter/LKI operands only, not a printed Forest ability.
            let source = put(&mut state, actor, "Forest", Zone::Battlefield);
            state.objects.get_mut(source).counters.soul = 5;
            let original = AbilitySourceContractV4::capture(&state, source);
            assert_eq!(state.soul_count_for_ability_source_v1(original), Ok(5));
            propose_and_commit(&mut state, ProposedEvent::zone_change(source, Zone::Hand));
            assert_eq!(state.objects.get(source).counters.soul, 0);
            assert_eq!(state.soul_count_for_ability_source_v1(original), Ok(5));
            propose_and_commit(
                &mut state,
                ProposedEvent::zone_change(source, Zone::Battlefield),
            );
            state.objects.get_mut(source).counters.soul = 9;
            let returned = AbilitySourceContractV4::capture(&state, source);
            assert_ne!(returned.zone_change_count, original.zone_change_count);
            assert_eq!(state.soul_count_for_ability_source_v1(original), Ok(5));
            assert_eq!(state.soul_count_for_ability_source_v1(returned), Ok(9));
            propose_and_commit(&mut state, ProposedEvent::zone_change(source, Zone::Hand));
            let restored: GameState =
                serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
            for branch in [&state, &restored] {
                assert_eq!(branch.soul_count_for_ability_source_v1(original), Ok(5));
                assert_eq!(branch.soul_count_for_ability_source_v1(returned), Ok(9));
            }
        }
    }

    #[test]
    fn unused_zero_soul_keeps_lki_absent_and_unknown_or_duplicate_departure_refuses_readonly() {
        use crate::event::{propose_and_commit, ProposedEvent};
        use crate::policy_observation_v6::tests::{put, ready_state_for};
        let actor = PlayerId::P0;
        let mut state = ready_state_for(actor);
        let source = put(&mut state, actor, "Forest", Zone::Battlefield);
        let original = AbilitySourceContractV4::capture(&state, source);
        assert_eq!(state.soul_count_for_ability_source_v1(original), Ok(0));
        propose_and_commit(&mut state, ProposedEvent::zone_change(source, Zone::Hand));
        assert!(state.counter_lki_v1.is_none());
        let before = state.clone();
        assert!(state.soul_count_for_ability_source_v1(original).is_err());
        assert_eq!(state, before);
        propose_and_commit(
            &mut state,
            ProposedEvent::zone_change(source, Zone::Battlefield),
        );
        state.objects.get_mut(source).counters.soul = 3;
        let next = AbilitySourceContractV4::capture(&state, source);
        propose_and_commit(&mut state, ProposedEvent::zone_change(source, Zone::Hand));
        let entry = state.counter_lki_v1.as_ref().unwrap()[0];
        state.counter_lki_v1.as_mut().unwrap().push(entry);
        let before = state.clone();
        assert!(state.soul_count_for_ability_source_v1(next).is_err());
        assert_eq!(state, before);
    }
}

fn u32_is_zero(value: &u32) -> bool {
    *value == 0
}
