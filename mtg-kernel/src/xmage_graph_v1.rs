//! A port of MageZero's XMage graph state encoder (`StateEncoder.processState`,
//! `WillWroble/mage` branch `graph-encoder`) onto the kernel's `GameState`.
//!
//! [`encode_decision_v1`] builds, for the state in which one policy decision is
//! encoded, exactly what `LabeledStateWriter` writes for one state: node ids
//! (`indexFor(hash64(name))`), node values, child/parent edges in local indices
//! with hashed labels, and the candidate node of every legal action in the
//! order the policy scores them, plus the decision type (`ActionEncoder.
//! ActionType` ordinal). The contract is `docs/entities-faithful-port-spec.md`.
//!
//! The Java semantics kept exactly: one node per UUID key; an entity node is a
//! type-named node with a `name` leaf; a leaf is shared by name
//! (`stringToUUID(name)`) and a numeric leaf by `name@num`; one label per
//! (parent, child), a later put overwriting the earlier; local indices follow
//! sorted UUID order (`UUID.compareTo`, signed). The order of the `addNode` /
//! `addFeature` calls follows the Java methods, so label overwrites agree.
//!
//! Where the kernel has XMage's concept the string is XMage's (types, step
//! names, counter names, mana symbols, keyword rule texts, card names,
//! `Cast X` / `Play X`). Where it has no text, a deterministic substitute keeps
//! XMage's sharing: an ability's name is `card#kind index` (spec §2), an effect
//! leaf is the `Debug` text of its `EffectOp` (one leaf per effect of a
//! sequence), a cost leaf the `Debug` text of its `CostComponent`, a static rule
//! its `CardDef` field name with a `field:value` leaf.

use std::collections::HashMap;
use std::fmt::Write as _;

use crate::card_def::{CardDef, CardType, CostComponent, Keywords, Subtype, TargetSpec, CARD_DEFS};
use crate::engine::{self, Action, Decision};
use crate::ids::{ObjectId, PlayerId, StackItemId};
use crate::mana::{Cost, ManaColor, Pip};
use crate::policy_surface_v5::{PolicyActionV5, PolicyDecisionV5, PolicySurfaceV5};
use crate::rl::{ActionSemanticV1, CorePolicyActionCandidateV1};
use crate::state::{GameState, StackItem, StackItemKind, Step, Target, Zone};
use crate::surface::{SurfaceAction, SurfaceDecision};

/// A literal feature string with its hash, computed once per call site.
macro_rules! lit {
    ($s:literal) => {{
        static FEAT: std::sync::LazyLock<Feat> = std::sync::LazyLock::new(|| Feat::of($s));
        (*FEAT, $s)
    }};
}

// ---------------------------------------------------------------- hashing ---

const GLOBAL_SEED: u64 = 0x9E37_79B1_85EB_CA87;
const TABLE_SIZE: i64 = i32::MAX as i64;

/// `StateEncoder.mix64`.
pub fn mix64(z: u64) -> u64 {
    let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// `StateEncoder.hash64`: the UTF-8 bytes, little-endian 8-byte words.
pub fn hash64(s: &str) -> u64 {
    let data = s.as_bytes();
    let mut h = mix64(GLOBAL_SEED ^ (data.len() as u64).wrapping_mul(GLOBAL_SEED));
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let k = u64::from_le_bytes(chunk.try_into().expect("eight bytes"));
        h ^= mix64(k);
        h = h
            .rotate_left(27)
            .wrapping_mul(GLOBAL_SEED)
            .wrapping_add(0x1656_67B1_9E37_79F9);
    }
    let mut k = 0u64;
    for (i, &b) in chunks.remainder().iter().enumerate() {
        k ^= u64::from(b) << (8 * i);
    }
    h ^= mix64(k);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^ (h >> 33)
}

/// `StateEncoder.indexFor` (Java `long` arithmetic, so `Long.MIN_VALUE` keeps
/// its sign).
pub fn index_for(h: u64) -> i32 {
    let mut h = h as i64;
    if h < 0 {
        h = h.wrapping_neg();
    }
    (h % TABLE_SIZE) as i32
}

/// The id XMage stores for a leaf name or edge label (`vocab.feature_id`).
pub fn feature_id(s: &str) -> i32 {
    index_for(hash64(s))
}

/// Java `String.hashCode` (UTF-16 code units).
fn java_string_hash(s: &str) -> i32 {
    s.encode_utf16()
        .fold(0i32, |h, c| h.wrapping_mul(31).wrapping_add(i32::from(c)))
}

/// A `java.util.UUID`; the derived order is `UUID.compareTo` (signed most-,
/// then least-significant bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct JavaUuid {
    msb: i64,
    lsb: i64,
}

impl JavaUuid {
    /// `StateEncoder.stringToUUID`.
    pub fn of(s: &str) -> Self {
        let h = hash64(s);
        JavaUuid {
            msb: h as i64,
            lsb: mix64(h) as i64,
        }
    }

    /// `new UUID(0, text.hashCode())`.
    fn of_java_hash(s: &str) -> Self {
        JavaUuid {
            msb: 0,
            lsb: i64::from(java_string_hash(s)),
        }
    }

    /// `UUID.toString`.
    fn java_string(self) -> String {
        let (m, l) = (self.msb as u64, self.lsb as u64);
        format!(
            "{:08x}-{:04x}-{:04x}-{:04x}-{:012x}",
            m >> 32,
            (m >> 16) & 0xffff,
            m & 0xffff,
            l >> 48,
            l & 0xffff_ffff_ffff
        )
    }
}

fn game_root_id() -> JavaUuid {
    JavaUuid::of("GameRootId")
}
fn stop_choosing_id() -> JavaUuid {
    JavaUuid::of_java_hash("stop choosing flag")
}
fn pass_ability_id() -> JavaUuid {
    JavaUuid::of_java_hash("Pass")
}

// ------------------------------------------------------------------ graph ---

/// `FeatureGraph.Node.Type`, with the root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NodeType {
    Player,
    Zone,
    StackObject,
    Permanent,
    Card,
    Ability,
}

impl NodeType {
    fn name(self) -> &'static str {
        match self {
            NodeType::Player => "PLAYER",
            NodeType::Zone => "ZONE",
            NodeType::StackObject => "STACK_OBJECT",
            NodeType::Permanent => "PERMANENT",
            NodeType::Card => "CARD",
            NodeType::Ability => "ABILITY",
        }
    }

    fn feat(self) -> Feat {
        match self {
            NodeType::Player => lit!("PLAYER").0,
            NodeType::Zone => lit!("ZONE").0,
            NodeType::StackObject => lit!("STACK_OBJECT").0,
            NodeType::Permanent => lit!("PERMANENT").0,
            NodeType::Card => lit!("CARD").0,
            NodeType::Ability => lit!("ABILITY").0,
        }
    }
}

/// A feature string hashed once: its id and its leaf key (`stringToUUID`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Feat {
    id: i32,
    key: JavaUuid,
}

impl Feat {
    fn of(s: &str) -> Self {
        let h = hash64(s);
        Feat {
            id: index_for(h),
            key: JavaUuid {
                msb: h as i64,
                lsb: mix64(h) as i64,
            },
        }
    }
}

/// `stringToUUID` of formatted text, through a reused buffer.
fn key_fmt(args: std::fmt::Arguments<'_>) -> JavaUuid {
    thread_local! {
        static SCRATCH: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    }
    SCRATCH.with(|scratch| {
        let mut s = scratch.borrow_mut();
        s.clear();
        let _ = s.write_fmt(args);
        JavaUuid::of(&s)
    })
}

/// The id of an edge label; the frequent ones are hashed once.
fn label_id(edge: &str) -> i32 {
    match edge {
        "NONE" => lit!("NONE").0.id,
        "name" => lit!("name").0.id,
        "static" => lit!("static").0.id,
        other => feature_id(other),
    }
}

/// A `HashMap` hasher for keys that are already uniform hashes.
#[derive(Default)]
struct UuidHasher(u64);

impl std::hash::Hasher for UuidHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    }
    fn write_i64(&mut self, v: i64) {
        self.0 = (self.0.rotate_left(29) ^ v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

type UuidMap<V> = HashMap<JavaUuid, V, std::hash::BuildHasherDefault<UuidHasher>>;

struct Node {
    key: JavaUuid,
    id: i32,
    value: i32,
    /// `HashMap<UUID, String>` in Java: one label per child (node index,
    /// label id), later puts win.
    children: Vec<(u32, i32)>,
}

/// `FeatureGraph` plus `StateEncoder`'s `addNode` / `addFeature`.
struct Builder {
    index: UuidMap<u32>,
    nodes: Vec<Node>,
    /// Debug only: each node's Java `Node.name`, each label id's text.
    names: Option<(Vec<String>, HashMap<i32, String>)>,
    /// The last parent looked up (most edges share it with the one before).
    last_parent: Option<(JavaUuid, u32)>,
}

impl Builder {
    fn new(debug: bool) -> Self {
        let mut g = Builder {
            index: UuidMap::default(),
            nodes: Vec::with_capacity(1024),
            names: debug.then(|| (Vec::new(), HashMap::new())),
            last_parent: None,
        };
        // `new Node("root", 0, 0)`: id 0, which dataset.TYPE_IDS maps to ROOT.
        g.insert(game_root_id(), 0, 0, "root");
        g
    }

    fn contains(&self, key: JavaUuid) -> bool {
        self.index.contains_key(&key)
    }

    fn insert(&mut self, key: JavaUuid, id: i32, value: i32, name: &str) -> u32 {
        let i = self.nodes.len() as u32;
        self.index.insert(key, i);
        self.nodes.push(Node {
            key,
            id,
            value,
            children: Vec::new(),
        });
        if let Some((names, _)) = &mut self.names {
            names.push(name.to_string());
        }
        i
    }

    fn link(&mut self, parent: JavaUuid, child: u32, edge: &str) {
        let parent = match self.last_parent {
            Some((key, i)) if key == parent => i,
            _ => match self.index.get(&parent) {
                Some(&i) => {
                    self.last_parent = Some((parent, i));
                    i
                }
                // Java logs a missing parent and drops the edge.
                None => return,
            },
        };
        let label = label_id(edge);
        if let Some((_, labels)) = &mut self.names {
            labels.entry(label).or_insert_with(|| edge.to_string());
        }
        let children = &mut self.nodes[parent as usize].children;
        if let Some(slot) = children.iter_mut().find(|(c, _)| *c == child) {
            slot.1 = label;
        } else {
            children.push((child, label));
        }
    }

    /// `addFeature(name, id, parentId, edge)` with the name's id given:
    /// true iff the node is new.
    fn feature_id_key(
        &mut self,
        name: &str,
        id: i32,
        key: JavaUuid,
        parent: JavaUuid,
        edge: &str,
    ) -> bool {
        let (child, new) = match self.index.get(&key) {
            Some(&i) => (i, false),
            None => (self.insert(key, id, 0, name), true),
        };
        self.link(parent, child, edge);
        new
    }

    /// `addFeature(name, parentId, edge)` for a pre-hashed name.
    fn feat(&mut self, (f, name): (Feat, &str), parent: JavaUuid, edge: &str) {
        self.feature_id_key(name, f.id, f.key, parent, edge);
    }

    /// `addFeature(name, parentId)`.
    fn feature(&mut self, name: &str, parent: JavaUuid) {
        self.feat((Feat::of(name), name), parent, "NONE");
    }

    /// A pre-hashed leaf: `addFeature` or `addNumericFeature`.
    fn leaf(&mut self, leaf: &Leaf, parent: JavaUuid, edge: &str) {
        match leaf.numeric {
            Some(value) => self.numeric_key(&leaf.text, leaf.id, value, leaf.key, parent),
            None => {
                self.feature_id_key(&leaf.text, leaf.id, leaf.key, parent, edge);
            }
        }
    }

    /// `addNumericFeature(name, num, parentId)` with the leaf key given.
    fn numeric_key(&mut self, name: &str, id: i32, num: i32, key: JavaUuid, parent: JavaUuid) {
        let child = match self.index.get(&key) {
            Some(&i) => i,
            None => self.insert(key, id, num, name),
        };
        self.link(parent, child, "NONE");
    }

    /// `addNumericFeature(name, num, parentId)`.
    fn numeric(&mut self, name: &str, num: i32, parent: JavaUuid) {
        let key = key_fmt(format_args!("{name}@{num}"));
        let id = if self.contains(key) {
            0
        } else {
            feature_id(name)
        };
        self.numeric_key(name, id, num, key, parent);
    }

    /// `addNode(type, name, id, parentId, edge)`.
    fn node(
        &mut self,
        ty: NodeType,
        name: &str,
        key: JavaUuid,
        parent: JavaUuid,
        edge: &str,
    ) -> bool {
        if let Some(&i) = self.index.get(&key) {
            self.link(parent, i, edge);
            return false;
        }
        self.node_feat(ty, (Feat::of(name), name), key, parent, edge)
    }

    /// `addNode` with a pre-hashed name; the name is hashed only if new.
    fn node_feat(
        &mut self,
        ty: NodeType,
        name: (Feat, &str),
        key: JavaUuid,
        parent: JavaUuid,
        edge: &str,
    ) -> bool {
        if !self.feature_id_key(ty.name(), ty.feat().id, key, parent, edge) {
            return false;
        }
        self.feat(name, key, "name");
        true
    }
}

// ----------------------------------------------------------------- output ---

/// `ActionEncoder.ActionType`, in ordinal order (`/row` column 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionTypeV1 {
    Priority = 0,
    ChooseNum = 1,
    Blank = 2,
    ChooseTarget = 3,
    MakeChoice = 4,
    ChooseUse = 5,
}

impl DecisionTypeV1 {
    pub fn name(self) -> &'static str {
        match self {
            DecisionTypeV1::Priority => "PRIORITY",
            DecisionTypeV1::ChooseNum => "CHOOSE_NUM",
            DecisionTypeV1::Blank => "BLANK",
            DecisionTypeV1::ChooseTarget => "CHOOSE_TARGET",
            DecisionTypeV1::MakeChoice => "MAKE_CHOICE",
            DecisionTypeV1::ChooseUse => "CHOOSE_USE",
        }
    }
}

/// What one legal action is scored on. XMage keeps CHOOSE_USE visits in the
/// row (`useFalseVisits`, `useTrueVisits`), not on a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateV1 {
    Node(u32),
    UseFalse,
    UseTrue,
}

/// One state as `LabeledStateWriter` writes it, with the candidates of the
/// session's legal actions in their scoring order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XmageGraphV1 {
    pub ids: Vec<i32>,
    pub values: Vec<i32>,
    pub edge_child: Vec<i32>,
    pub edge_parent: Vec<i32>,
    pub edge_label: Vec<i32>,
    pub decision_type: DecisionTypeV1,
    pub candidates: Vec<CandidateV1>,
    /// Only when asked: each node's Java `Node.name` and each edge's label.
    pub debug: Option<XmageGraphDebugV1>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XmageGraphDebugV1 {
    pub node_names: Vec<String>,
    pub edge_labels: Vec<String>,
    pub actions: Vec<String>,
}

// ---------------------------------------------------------------- decision ---

/// The deciding player's choices in the action in progress
/// (`PlayerHistory`): XMage clears them at every priority.
#[derive(Default)]
struct Micro {
    targets: Vec<TargetKey>,
    choices: Vec<String>,
    uses: Vec<bool>,
    nums: Vec<i32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TargetKey {
    Object(ObjectId),
    Player(PlayerId),
    Stack(StackItemId),
    Stop,
}

impl From<Target> for TargetKey {
    fn from(t: Target) -> Self {
        match t {
            Target::Object(o) => TargetKey::Object(o),
            Target::Player(p) => TargetKey::Player(p),
            Target::StackItem(s) => TargetKey::Stack(s),
        }
    }
}

/// Combat as XMage would show it mid-declaration: XMage declares each
/// attacker (blocker) as soon as it is decided. Replaceable by the combat
/// branch's per-creature decisions.
#[derive(Default)]
struct CombatOverlay {
    /// Attackers already declared in the scan, with their defender.
    attacking: Vec<(ObjectId, TargetKey)>,
    blocks: Vec<(ObjectId, ObjectId)>,
    passed: Vec<ObjectId>,
}

struct DecisionInfo {
    ty: DecisionTypeV1,
    text: String,
    source: Option<ObjectId>,
    /// Option kind for MAKE_CHOICE / CHOOSE_NUM option nodes.
    option_kind: &'static str,
}

/// Today's attacker/blocker inclusion scan as XMage's one-creature-at-a-time
/// target choice (`selectAttackersOneAtATime` / `selectBlockersOneAtATime`):
/// the decision, its micro history and the creatures already declared.
fn combat_inclusion_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    decision: &PolicyDecisionV5,
    micro: &mut Micro,
    overlay: &mut CombatOverlay,
) -> Option<DecisionInfo> {
    let blocks = surface
        .harness_public_context()
        .blockers
        .map(|b| b.accumulated)
        .unwrap_or_default();
    overlay.blocks.extend(blocks);
    let (answered, selected) = surface.combat_scan_progress_v1().unwrap_or((&[], &[]));
    match decision {
        PolicyDecisionV5::AttackerInclusion {
            player, attacker, ..
        } => {
            for &id in answered {
                micro.targets.push(if selected.contains(&id) {
                    TargetKey::Player(player.opponent())
                } else {
                    TargetKey::Stop
                });
            }
            let defender = TargetKey::Player(player.opponent());
            overlay
                .attacking
                .extend(selected.iter().map(|&a| (a, defender)));
            overlay.passed.extend_from_slice(answered);
            Some(DecisionInfo {
                ty: DecisionTypeV1::ChooseTarget,
                text: "attack with: {this} ?:Choose a target:player, planeswalker, or battle to attack"
                    .into(),
                source: Some(*attacker),
                option_kind: "",
            })
        }
        PolicyDecisionV5::BlockerInclusion {
            attacker, blocker, ..
        } => {
            for &id in answered {
                micro.targets.push(if selected.contains(&id) {
                    TargetKey::Object(*attacker)
                } else {
                    TargetKey::Stop
                });
            }
            overlay
                .blocks
                .extend(selected.iter().map(|&b| (b, *attacker)));
            overlay.passed.extend_from_slice(answered);
            let _ = state;
            Some(DecisionInfo {
                ty: DecisionTypeV1::ChooseTarget,
                text:
                    "choose which creature to block for {this}:Choose a target:attacking creature"
                        .into(),
                source: Some(*blocker),
                option_kind: "",
            })
        }
        // XMage combat (`CombatDecisionsV1::Xmage`): the same one-creature-at-a-time
        // target choices, the answers so far read from the scan.
        PolicyDecisionV5::AttackerTarget { attacker, .. } => {
            let progress = surface.xmage_attack_progress_v1()?;
            for &(id, defender) in &progress.decided {
                micro
                    .targets
                    .push(defender.map_or(TargetKey::Stop, TargetKey::from));
                overlay.passed.push(id);
                if let Some(d) = defender {
                    overlay.attacking.push((id, d.into()));
                }
            }
            Some(DecisionInfo {
                ty: DecisionTypeV1::ChooseTarget,
                text: "attack with: {this} ?:Choose a target:player, planeswalker, or battle to attack"
                    .into(),
                source: Some(*attacker),
                option_kind: "",
            })
        }
        PolicyDecisionV5::BlockerTarget { blocker, .. } => {
            let progress = surface.xmage_block_progress_v1()?;
            for &(id, attacker) in &progress.decided {
                micro
                    .targets
                    .push(attacker.map_or(TargetKey::Stop, TargetKey::Object));
                overlay.passed.push(id);
                if let Some(a) = attacker {
                    overlay.blocks.push((id, a));
                }
            }
            Some(DecisionInfo {
                ty: DecisionTypeV1::ChooseTarget,
                text:
                    "choose which creature to block for {this}:Choose a target:attacking creature"
                        .into(),
                source: Some(*blocker),
                option_kind: "",
            })
        }
        PolicyDecisionV5::Surface(_) => None,
    }
}

fn card_name(state: &GameState, id: ObjectId) -> &str {
    state
        .objects
        .try_get(id)
        .map_or("Null", |o| o.name.as_str())
}

/// The substitute for the rules text of the ability an object is using now
/// (XMage `source.getRule()`): `card#spell`, `card#activated i`,
/// `card#triggered`, by what the kernel has pending or on the stack.
fn rule_sub(state: &GameState, id: ObjectId) -> String {
    let name = card_name(state, id);
    if let Some(a) = state
        .engine
        .pending_activation
        .as_ref()
        .filter(|a| a.source == id)
    {
        return format!("{name}#activated{}", a.ability_index);
    }
    if state
        .engine
        .pending_cast
        .as_ref()
        .is_some_and(|c| c.spell == id)
    {
        return format!("{name}#spell");
    }
    let item = state
        .engine
        .pending_effect
        .as_ref()
        .map(|p| &p.resolving_item)
        .filter(|i| i.source == id)
        .or_else(|| state.stack.iter().rev().find(|i| i.source == id));
    match item {
        Some(item) => stack_rule_sub(state, item),
        None => name.to_string(),
    }
}

fn stack_rule_sub(state: &GameState, item: &StackItem) -> String {
    let name = card_name(state, item.source);
    match item.kind {
        StackItemKind::Spell => format!("{name}#spell"),
        StackItemKind::ActivatedAbility => format!(
            "{name}#activated{}",
            item.v4.activated_ability_index.unwrap_or(0)
        ),
        StackItemKind::TriggeredAbility => format!("{name}#triggered"),
        StackItemKind::MadnessOffer => format!("{name}#madness"),
    }
}

/// The deciding player's partial progress through the cast, activation or
/// effect in progress (spec §2a).
fn pending_micro(state: &GameState, surface: &PolicySurfaceV5, actor: PlayerId, micro: &mut Micro) {
    if let Some(cast) = state
        .engine
        .pending_cast
        .as_ref()
        .filter(|c| c.controller == actor)
    {
        if let Some(mode) = cast.cast_mode {
            micro.choices.push(format!("{mode:?}"));
        }
        if let Some(kicked) = cast.kicked {
            micro.uses.push(kicked);
        }
        if let Some(mode) = cast.mode_chosen {
            micro.nums.push(i32::from(mode));
        }
        micro
            .targets
            .extend(cast.targets_chosen.iter().map(|&t| TargetKey::from(t)));
        micro
            .targets
            .extend(cast.sacrifice_chosen.iter().map(|&o| TargetKey::Object(o)));
        if let Some(discarded) = &cast.additional_cost_discarded {
            micro
                .targets
                .extend(discarded.iter().map(|&o| TargetKey::Object(o)));
        }
    }
    if let Some(act) = state
        .engine
        .pending_activation
        .as_ref()
        .filter(|a| a.controller == actor)
    {
        micro
            .targets
            .extend(act.targets_chosen.iter().map(|&t| TargetKey::from(t)));
        micro.targets.extend(
            act.object_cost_chosen
                .iter()
                .map(|b| TargetKey::Object(b.object)),
        );
        if let Some(discarded) = &act.cost_discard_paid {
            micro
                .targets
                .extend(discarded.iter().map(|&o| TargetKey::Object(o)));
        }
    }
    if let Some(crate::effect::PendingEffectChoice::SelectTargets {
        player, selected, ..
    }) = state
        .engine
        .pending_effect
        .as_ref()
        .and_then(|p| p.choice.as_ref())
    {
        if *player == actor {
            micro
                .targets
                .extend(selected.iter().map(|c| TargetKey::from(c.target)));
        }
    }
    let context = surface.harness_public_context();
    if let Some(discard) = context.discard.filter(|d| d.player == actor) {
        micro
            .targets
            .extend(discard.chosen.iter().map(|&o| TargetKey::Object(o)));
    }
    if context
        .optional_cost
        .is_some_and(|o| o.stage == crate::surface_v2::OptionalCostStagePublicV2::Which)
    {
        micro.uses.push(true);
    }
}

fn target_spec_text(state: &GameState, source: ObjectId) -> String {
    let spec = state
        .engine
        .pending_cast
        .as_ref()
        .filter(|c| c.spell == source)
        .map(|c| c.target_spec)
        .or_else(|| {
            state
                .engine
                .pending_activation
                .as_ref()
                .filter(|a| a.source == source)
                .map(|a| a.target_spec)
        });
    spec.map_or_else(|| "target".to_string(), |s| format!("{s:?}"))
}

fn classify(state: &GameState, decision: &Decision) -> DecisionInfo {
    use DecisionTypeV1 as T;
    let info = |ty, text: String, source: Option<ObjectId>, option_kind| DecisionInfo {
        ty,
        text,
        source,
        option_kind,
    };
    let target = |source: ObjectId, name: String| {
        info(
            T::ChooseTarget,
            format!("{}:Choose a target:{name}", rule_sub(state, source)),
            Some(source),
            "",
        )
    };
    let use_ = |kind: &str, source: ObjectId| {
        info(
            T::ChooseUse,
            format!("{kind}:{}", rule_sub(state, source)),
            Some(source),
            "",
        )
    };
    let choice = |kind: &'static str, source: Option<ObjectId>| {
        let text = source.map_or_else(
            || kind.to_string(),
            |s| format!("{kind}:{}", rule_sub(state, s)),
        );
        info(T::MakeChoice, text, None, kind)
    };
    match decision {
        Decision::CastSpellOrPass { .. } => info(T::Priority, "priority".into(), None, ""),
        Decision::ChooseTargets { spell, .. }
        | Decision::ChooseVariableCastTargets { spell, .. } => {
            target(*spell, target_spec_text(state, *spell))
        }
        Decision::ChooseCostTargets {
            source, cost_kind, ..
        } => target(*source, format!("{cost_kind:?}")),
        Decision::ChooseEffectTargets { source, .. } => {
            let purpose = match state
                .engine
                .pending_effect
                .as_ref()
                .and_then(|p| p.choice.as_ref())
            {
                Some(crate::effect::PendingEffectChoice::SelectTargets { purpose, .. }) => {
                    target_purpose_text(purpose)
                }
                _ => "target".into(),
            };
            target(*source, purpose)
        }
        Decision::ChooseAttackTarget { attacker, .. } => info(
            T::ChooseTarget,
            "attack with: {this} ?:Choose a target:player, planeswalker, or battle to attack"
                .into(),
            Some(*attacker),
            "",
        ),
        Decision::Discard { .. } => {
            let source = state
                .engine
                .pending_discard
                .as_ref()
                .and_then(|d| match &d.resume {
                    engine::DiscardResume::FinishCast {
                        source_contract, ..
                    } => Some(source_contract.source),
                    engine::DiscardResume::FinishActivation { source, .. } => Some(*source),
                    _ => None,
                });
            let rule = source.map_or_else(|| "Null".into(), |s| rule_sub(state, s));
            info(
                T::ChooseTarget,
                format!("{rule}:Choose a target:card to discard"),
                source,
                "",
            )
        }
        Decision::ChooseLegendPermanent { .. } => info(
            T::ChooseTarget,
            "Null:Choose a target:legend to keep".into(),
            None,
            "",
        ),
        Decision::ChooseLondonBottom { .. } => info(
            T::ChooseTarget,
            "Null:Choose a target:card to put on the bottom".into(),
            None,
            "",
        ),
        Decision::ChooseLondonMulligan { .. } => {
            info(T::ChooseUse, "Mulligan Hand?".into(), None, "")
        }
        Decision::ChooseKicker { spell, .. } | Decision::ChooseVariableCastKicker { spell, .. } => {
            use_("Kicker", *spell)
        }
        Decision::ChooseMadnessCast { card, .. } => use_("Madness", *card),
        Decision::ChooseSpellCopyRetarget { copy, .. } => use_("ChooseNewTargets", *copy),
        Decision::ChooseEffectBoolean {
            source, purpose, ..
        } => use_(&boolean_purpose_text(purpose), *source),
        Decision::ChooseOptionalCost { .. } => info(T::ChooseUse, "OptionalCost".into(), None, ""),
        Decision::ChooseCastMode { spell, .. } => choice("CastMode", Some(*spell)),
        Decision::ChooseSpellMode { spell, .. } => choice("SpellMode", Some(*spell)),
        Decision::ChooseTriggerMode { source, .. } => choice("TriggerMode", Some(*source)),
        Decision::ChooseEffectOption { source, .. } => choice("EffectOption", Some(*source)),
        Decision::ChooseSpellCopyPayment { spell, .. } => choice("SpellCopyPayment", Some(*spell)),
        Decision::ChooseCombatDamageRange { source, .. } => {
            choice("CombatDamageRange", Some(*source))
        }
        Decision::ChooseFullRangeCastXValueV59 { spell, .. } => info(
            T::ChooseNum,
            format!("choose num for {}", rule_sub(state, *spell)),
            None,
            "Number",
        ),
        Decision::ChooseEntryColorV36 { .. } => choice("Color", None),
        Decision::ChooseEntryCreatureTypeV1 { .. } => choice("CreatureType", None),
        Decision::ChooseMeddlingMageNameV1 { .. } => choice("CardName", None),
        Decision::OrderTriggers { .. } => choice("TriggerOrder", None),
        Decision::DeclareAttackers { .. } => choice("Attackers", None),
        Decision::DeclareBlockers { .. } => choice("Blockers", None),
        _ => choice("Choice", None),
    }
}

// ---------------------------------------------------------------- strings ---

fn step_name(step: Step) -> &'static str {
    match step {
        Step::Untap => "UNTAP",
        Step::Upkeep => "UPKEEP",
        Step::Draw => "DRAW",
        Step::Main1 => "PRECOMBAT_MAIN",
        Step::BeginCombat => "BEGIN_COMBAT",
        Step::DeclareAttackers => "DECLARE_ATTACKERS",
        Step::DeclareBlockers => "DECLARE_BLOCKERS",
        Step::CombatDamage => "COMBAT_DAMAGE",
        Step::EndCombat => "END_COMBAT",
        Step::Main2 => "POSTCOMBAT_MAIN",
        Step::End => "END_TURN",
        Step::Cleanup => "CLEANUP",
    }
}

const CARD_TYPES: [CardType; 8] = [
    CardType::Land,
    CardType::Creature,
    CardType::Instant,
    CardType::Sorcery,
    CardType::Artifact,
    CardType::Enchantment,
    CardType::Planeswalker,
    CardType::Kindred,
];

/// XMage's `CardType` constant names.
fn card_type_name(t: CardType) -> String {
    format!("{t:?}").to_uppercase()
}

fn is_permanent_type(t: CardType) -> bool {
    matches!(
        t,
        CardType::Land
            | CardType::Creature
            | CardType::Artifact
            | CardType::Enchantment
            | CardType::Planeswalker
    )
}

/// XMage's `SubType` constant name: the kernel's variant in SCREAMING_SNAKE
/// case, without the kernel's `AllCaps` spelling twin.
fn subtype_name(s: Subtype) -> String {
    let debug = format!("{s:?}");
    let debug = debug.strip_suffix("AllCaps").unwrap_or(&debug);
    let mut out = String::new();
    for (i, c) in debug.chars().enumerate() {
        if c.is_uppercase() && i > 0 {
            out.push('_');
        }
        out.extend(c.to_uppercase());
    }
    out
}

fn color_symbol(c: ManaColor) -> &'static str {
    match c {
        ManaColor::W => "W",
        ManaColor::U => "U",
        ManaColor::B => "B",
        ManaColor::R => "R",
        ManaColor::G => "G",
        ManaColor::C => "C",
    }
}

/// The `ManaCost.getText()` of each part of a cost, as XMage parses it.
fn mana_symbols(cost: &Cost, printed_card_cost: bool) -> Vec<String> {
    let mut out = Vec::new();
    if cost.generic > 0 || (printed_card_cost && cost.pips.is_empty() && cost.x_count == 0) {
        out.push(format!("{{{}}}", cost.generic));
    }
    if cost.x_count > 0 {
        out.push("{X}".repeat(usize::from(cost.x_count)));
    }
    for pip in cost.pips {
        out.push(match *pip {
            Pip::Colored(c) => format!("{{{}}}", color_symbol(c)),
            Pip::Hybrid(a, b) => format!("{{{}/{}}}", color_symbol(a), color_symbol(b)),
            Pip::Phyrexian(c) | Pip::PhyrexianAnyColor(c) => format!("{{{}/P}}", color_symbol(c)),
        });
    }
    out
}

fn mana_value(cost: &Cost) -> i32 {
    i32::from(cost.generic) + cost.pips.len() as i32
}

/// `Cost.getText()` where the kernel's component is XMage's, else its `Debug`.
fn cost_text(c: &CostComponent) -> String {
    match c {
        CostComponent::Tap => "{T}".into(),
        CostComponent::SacrificeSelf => "sacrifice {this}".into(),
        CostComponent::ExileSelf => "exile {this}".into(),
        CostComponent::PayLife(n) => format!("pay {n} life"),
        other => format!("{other:?}"),
    }
}

/// XMage's keyword abilities: (kernel bit, `getRule()` after `cleanString`,
/// one shared instance).
const KEYWORDS: [(Keywords, &str, bool); 21] = [
    (Keywords::FLYING, "flying", true),
    (Keywords::REACH, "reach", true),
    (Keywords::HASTE, "haste", true),
    (Keywords::VIGILANCE, "vigilance", true),
    (Keywords::TRAMPLE, "trample", true),
    (Keywords::FIRST_STRIKE, "first strike", true),
    (Keywords::DOUBLE_STRIKE, "double strike", true),
    (Keywords::DEATHTOUCH, "deathtouch", true),
    (
        Keywords::MENACE,
        "menace (This creature can't be blocked except by two or more creatures.)",
        false,
    ),
    (Keywords::DEFENDER, "defender", true),
    (Keywords::LIFELINK, "lifelink", true),
    (Keywords::HEXPROOF, "hexproof", true),
    (Keywords::INDESTRUCTIBLE, "indestructible", true),
    (Keywords::PROTECTION_FROM_MONOCOLORED, "protection from monocolored", false),
    (Keywords::ISLANDWALK, "islandwalk", false),
    (Keywords::FLASH, "Flash", true),
    (Keywords::CANT_BE_BLOCKED, "{this} can't be blocked.", false),
    (
        Keywords::TOXIC_1,
        "toxic 1 (Players dealt combat damage by this creature also get a poison counter.)",
        false,
    ),
    (Keywords::SHROUD, "shroud", true),
    (Keywords::PROTECTION_FROM_EVERYTHING, "protection from everything", false),
    (
        Keywords::INFECT,
        "infect (This creature deals damage to creatures in the form of -1/-1 counters and to players in the form of poison counters.)",
        true,
    ),
];

/// One leaf per effect: a sequence is its effects (XMage's `Mode.getEffects`).
fn effect_leaves(op: Option<crate::effect::EffectOp>, out: &mut Vec<String>) {
    match op {
        Some(crate::effect::EffectOp::Sequence(ops)) => {
            for op in ops {
                effect_leaves(Some(op), out);
            }
        }
        Some(op) => out.push(format!("{op:?}")),
        None => {}
    }
}

fn counters(c: &crate::state::Counters) -> [(&'static str, i32); 14] {
    [
        ("+1/+1", c.plus1_plus1),
        ("-1/-1", i32::from(c.minus1_minus1)),
        ("-0/-1", i32::from(c.minus0_minus1)),
        ("stun", i32::from(c.stun)),
        ("lore", i32::from(c.lore)),
        ("oil", i32::from(c.oil)),
        ("charge", c.charge),
        ("net", c.net),
        ("bait", c.bait),
        ("soul", c.soul),
        ("incubation", c.incubation),
        ("revival", c.revival),
        ("fellowship", c.fellowship),
        ("stash", c.stash),
    ]
}

// --------------------------------------------------------------- abilities ---

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AbKind {
    Static,
    Activated,
    Triggered,
}

/// The zone an ability works in (`Ability.getZone()`); `Any` is `Zone.ALL`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AbZone {
    Any,
    In(Zone),
}

/// A leaf with its id and key hashed once: plain (`addFeature`) or numeric
/// (`addNumericFeature`, keyed `text@value`).
struct Leaf {
    text: Box<str>,
    id: i32,
    key: JavaUuid,
    numeric: Option<i32>,
}

impl Leaf {
    fn plain(text: &str) -> Self {
        let f = Feat::of(text);
        Leaf {
            text: text.into(),
            id: f.id,
            key: f.key,
            numeric: None,
        }
    }

    fn numeric(text: &str, value: i32) -> Self {
        Leaf {
            text: text.into(),
            id: feature_id(text),
            key: key_fmt(format_args!("{text}@{value}")),
            numeric: Some(value),
        }
    }
}

/// What decides an ability's `CanActivate` / `UsedAlready`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Act {
    None,
    /// Cast from hand or exile.
    Spell,
    /// Flashback / escape, from the graveyard.
    GraveyardCast,
    Land,
    Plot,
    Mana,
    Activated(u8),
    Trigger(usize),
}

/// One XMage ability of a card definition, reduced to its hashed leaves in
/// `processAbility` order (mana value and symbols, costs, effects, others).
struct AbT {
    /// The object-specific key is `stringToUUID("ability:<object>:<tag>")`,
    /// or `singleton` for XMage's shared keyword instances.
    tag: Box<str>,
    singleton: Option<JavaUuid>,
    name: Leaf,
    kind: AbKind,
    zone: AbZone,
    /// Spell / play-land abilities (cast from graveyard or exile by permission).
    hand_cast: bool,
    leaves: Vec<Leaf>,
    mana_ability: bool,
    act: Act,
}

/// One ability of one object: its template, key and live flags.
struct AbI<'t> {
    key: JavaUuid,
    t: &'t AbT,
    can_activate: bool,
    used_already: bool,
}

/// A card definition's static encoding (per face and object name): the
/// `processCard` leaves and every ability but the keywords, built once.
struct CardT {
    /// The object name the ability names were built with.
    name: String,
    def_name: Leaf,
    /// `PermanentType` (if any), then the printed types.
    types: Vec<Leaf>,
    printed_mask: u8,
    subtypes: Vec<Leaf>,
    mana_value: Leaf,
    symbols: Vec<Leaf>,
    /// Changeling, static rules, casts.
    head: Vec<AbT>,
    /// The primary mana ability's colors.
    mana: Vec<AbT>,
    /// A chosen color's mana ability, for colors outside `mana`.
    chosen_mana: Vec<(ManaColor, AbT)>,
    /// Further mana abilities, activated and triggered abilities.
    tail: Vec<AbT>,
}

thread_local! {
    static TEMPLATES: std::cell::RefCell<HashMap<(u16, u8), std::rc::Rc<CardT>>> =
        std::cell::RefCell::new(HashMap::new());
    /// Off only in tests: every template is rebuilt from the card definition.
    static TEMPLATE_CACHE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

fn ab_key(id: ObjectId, tag: &str) -> JavaUuid {
    key_fmt(format_args!("ability:{}:{tag}", id.0))
}

/// The ability keys a priority action names.
fn spell_key(state: &GameState, id: ObjectId) -> JavaUuid {
    let o = state.objects.get(id);
    let def = &CARD_DEFS[o.card_def as usize];
    if def.is_land {
        return ab_key(id, "play");
    }
    if o.zone == Zone::Graveyard {
        if def.flashback.is_some() {
            return ab_key(id, "flashback");
        }
        if def.escape.is_some() {
            return ab_key(id, "escape");
        }
    }
    ab_key(id, "spell")
}

/// The colors of a definition's primary (tap-for-one) mana ability.
fn primary_mana_colors(def: &CardDef) -> Vec<ManaColor> {
    if !def.mana_ability_choices.is_empty() {
        return def.mana_ability_choices.to_vec();
    }
    if (def.mana_ability)().is_some() {
        return def.produces_mana.to_vec();
    }
    Vec::new()
}

fn mana_key(id: ObjectId, color: ManaColor) -> JavaUuid {
    key_fmt(format_args!(
        "ability:{}:mana:{}",
        id.0,
        color_symbol(color)
    ))
}

/// An ability while its template is built: its leaves as text.
struct AbB {
    tag: String,
    name: String,
    kind: AbKind,
    zone: AbZone,
    hand_cast: bool,
    mana: Option<(Cost, bool)>,
    costs: Vec<String>,
    effects: Vec<String>,
    leaves: Vec<String>,
    mana_ability: bool,
    act: Act,
}

impl AbB {
    fn new(tag: impl Into<String>, name: String, kind: AbKind, zone: AbZone) -> Self {
        AbB {
            tag: tag.into(),
            name,
            kind,
            zone,
            hand_cast: false,
            mana: None,
            costs: Vec::new(),
            effects: Vec::new(),
            leaves: Vec::new(),
            mana_ability: false,
            act: Act::None,
        }
    }

    /// Hashes the leaves, in `processAbility` order.
    fn done(self) -> AbT {
        let mut leaves = Vec::new();
        if let Some((cost, printed)) = &self.mana {
            leaves.push(Leaf::numeric("ManaValue", mana_value(cost)));
            leaves.extend(mana_symbols(cost, *printed).iter().map(|s| Leaf::plain(s)));
        }
        for text in self.costs.iter().chain(&self.effects).chain(&self.leaves) {
            leaves.push(Leaf::plain(text));
        }
        AbT {
            tag: self.tag.into(),
            singleton: None,
            name: Leaf::plain(&self.name),
            kind: self.kind,
            zone: self.zone,
            hand_cast: self.hand_cast,
            leaves,
            mana_ability: self.mana_ability,
            act: self.act,
        }
    }
}

/// XMage's keyword abilities, in `KEYWORDS` order.
fn keyword_abilities() -> &'static [AbT] {
    static TABLE: std::sync::LazyLock<Vec<AbT>> = std::sync::LazyLock::new(|| {
        KEYWORDS
            .iter()
            .map(|&(_, text, singleton)| {
                let mut ab = AbB::new(text, text.to_string(), AbKind::Static, AbZone::Any).done();
                ab.singleton = singleton.then(|| JavaUuid::of(&format!("ability:keyword:{text}")));
                ab
            })
            .collect()
    });
    &TABLE
}

/// The current-type leaves, in `CARD_TYPES` order.
fn card_type_leaves() -> &'static [Leaf] {
    static TABLE: std::sync::LazyLock<Vec<Leaf>> = std::sync::LazyLock::new(|| {
        CARD_TYPES
            .iter()
            .map(|&t| Leaf::plain(&card_type_name(t)))
            .collect()
    });
    &TABLE
}

/// A subtype's leaf (XMage's `SubType` constant name).
fn subtype_leaf(s: Subtype) -> &'static Leaf {
    static TABLE: std::sync::LazyLock<Vec<Option<Leaf>>> = std::sync::LazyLock::new(|| {
        (0..=u16::from(u8::MAX) * 4)
            .map(|id| Subtype::from_stable_id(id).map(|s| Leaf::plain(&subtype_name(s))))
            .collect()
    });
    TABLE
        .get(usize::from(s.stable_id()))
        .and_then(Option::as_ref)
        .expect("subtype ids are below 1021")
}

/// The static encoding of a card definition shown with `face`, whose
/// ability names use the object name `name`.
fn card_template(card_def: u16, face: u8, name: &str) -> CardT {
    let def = &CARD_DEFS[card_def as usize];
    let types = def.types_for_face(face);
    let mut type_leaves = Vec::new();
    if types.iter().copied().any(is_permanent_type) {
        type_leaves.push(Leaf::plain("PermanentType"));
    }
    type_leaves.extend(types.iter().map(|&t| Leaf::plain(&card_type_name(t))));
    let mut head = Vec::new();
    if def.changeling {
        head.push(AbB::new(
            "changeling",
            "Changeling (This card is every creature type.)".into(),
            AbKind::Static,
            AbZone::Any,
        ));
    }
    for (field, value) in static_rules(def) {
        let mut ab = AbB::new(field, field.to_string(), AbKind::Static, AbZone::Any);
        ab.leaves.push(format!("{field}:{value}"));
        head.push(ab);
    }

    // spell / land / alternative casts
    if def.is_land {
        let mut ab = AbB::new(
            "play",
            format!("Play {}", def.name),
            AbKind::Activated,
            AbZone::In(Zone::Hand),
        );
        ab.hand_cast = true;
        ab.act = Act::Land;
        head.push(ab);
    } else if def.is_castable() {
        let mut spell = AbB::new(
            "spell",
            format!("Cast {}", def.name),
            AbKind::Activated,
            AbZone::In(Zone::Hand),
        );
        spell.hand_cast = true;
        spell.mana = Some((def.cost, true));
        if let Some(extra) = def.additional_cost {
            spell.costs.extend(extra.iter().map(cost_text));
        }
        if !def.types.iter().copied().any(is_permanent_type) || def.attachment.is_some() {
            let modes = 1
                + u8::from(def.mode2.is_some())
                + u8::from(def.mode3.is_some())
                + def.additional_modes.len() as u8;
            for mode in 0..modes {
                if let Some(spec) = def
                    .printed_mode_target(mode, false)
                    .filter(|t| *t != TargetSpec::None)
                {
                    spell.effects.push(format!("Target:{spec:?}"));
                }
                effect_leaves(def.printed_mode_effect(mode), &mut spell.effects);
            }
        }
        spell.act = Act::Spell;
        let effects = spell.effects.clone();
        head.push(spell);
        for (tag, label, costs) in [
            (
                "flashback",
                "Flashback",
                def.flashback.as_ref().map(|f| f.cost),
            ),
            ("escape", "Escape", def.escape.as_ref().map(|e| e.cost)),
        ] {
            let Some(costs) = costs else { continue };
            let mut ab = AbB::new(
                tag,
                format!(
                    "{label} {}",
                    costs
                        .iter()
                        .map(cost_text_or_mana)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                AbKind::Activated,
                AbZone::In(Zone::Graveyard),
            );
            for c in costs {
                match c {
                    CostComponent::Mana(cost) => ab.mana = Some((*cost, false)),
                    other => ab.costs.push(cost_text(other)),
                }
            }
            ab.effects = effects.clone();
            ab.act = Act::GraveyardCast;
            head.push(ab);
        }
        if let Some(plot) = def.plot_cost {
            let mut ab = AbB::new(
                "plot",
                format!("Plot {}", mana_symbols(&plot, false).concat()),
                AbKind::Activated,
                AbZone::In(Zone::Hand),
            );
            ab.mana = Some((plot, false));
            ab.act = Act::Plot;
            head.push(ab);
        }
    }

    // mana abilities
    let mana_ability = |color: ManaColor| {
        let basic = def.mana_ability_def.is_none();
        let text = if basic {
            format!("{{T}}: Add {{{}}}.", color_symbol(color))
        } else {
            format!("{name}#mana:{}", color_symbol(color))
        };
        let mut ab = AbB::new(
            format!("mana:{}", color_symbol(color)),
            text,
            AbKind::Activated,
            AbZone::In(Zone::Battlefield),
        );
        if basic {
            ab.costs.push("{T}".into());
        } else if let Some(m) = def.mana_ability_def {
            ab.leaves.push(format!("{m:?}"));
        }
        ab.mana_ability = true;
        ab.act = Act::Mana;
        ab.done()
    };
    let primary = primary_mana_colors(def);
    let mana = primary.iter().map(|&c| mana_ability(c)).collect();
    let chosen_mana = if def.mana_ability_includes_chosen_color {
        ManaColor::ALL
            .into_iter()
            .filter(|c| !primary.contains(c))
            .map(|c| (c, mana_ability(c)))
            .collect()
    } else {
        Vec::new()
    };
    let mut tail = Vec::new();
    for (n, extra) in def.additional_mana_abilities.iter().enumerate() {
        for &color in extra.colors {
            let mut ab = AbB::new(
                format!("mana:{}", color_symbol(color)),
                format!("{name}#mana{n}:{}", color_symbol(color)),
                AbKind::Activated,
                AbZone::In(Zone::Battlefield),
            );
            ab.mana = Some((extra.mana_cost, false));
            ab.leaves.push(format!("{:?}", extra.ability));
            ab.mana_ability = true;
            ab.act = Act::Mana;
            tail.push(ab);
        }
    }
    for extra in def.restricted_mana_abilities {
        for &color in extra.colors {
            let mut ab = AbB::new(
                format!("mana:{}", color_symbol(color)),
                format!("{name}#restrictedmana:{}", color_symbol(color)),
                AbKind::Activated,
                AbZone::In(Zone::Battlefield),
            );
            ab.leaves.push(format!("{:?}", extra.restriction));
            ab.mana_ability = true;
            ab.act = Act::Mana;
            tail.push(ab);
        }
    }

    // activated abilities
    for (i, a) in def.activated_abilities.iter().enumerate() {
        let mut ab = AbB::new(
            format!("act{i}"),
            format!("{name}#activated{i}"),
            AbKind::Activated,
            AbZone::In(a.activation_zone),
        );
        for c in a.cost {
            match c {
                CostComponent::Mana(cost) => ab.mana = Some((*cost, false)),
                other => ab.costs.push(cost_text(other)),
            }
        }
        if a.target_spec != TargetSpec::None {
            ab.effects.push(format!("Target:{:?}", a.target_spec));
        }
        effect_leaves(Some((a.effect)()), &mut ab.effects);
        if a.sorcery_speed_only {
            ab.leaves.push("ActivateAsSorcery".into());
        }
        ab.act = Act::Activated(i as u8);
        tail.push(ab);
    }

    // triggered abilities
    for (i, t) in crate::trigger::triggers_for(card_def).iter().enumerate() {
        let mut ab = AbB::new(
            format!("trig{i}"),
            format!("{name}#triggered{i}"),
            AbKind::Triggered,
            AbZone::In(t.home_zone),
        );
        ab.leaves.push(format!("{:?}", t.condition));
        effect_leaves(Some((t.effect)()), &mut ab.effects);
        ab.act = Act::Trigger(i);
        tail.push(ab);
    }

    let mana_value = Leaf::numeric("ManaValue", i32::from(def.mana_value));
    let symbols = if def.is_land {
        Vec::new()
    } else {
        mana_symbols(&def.cost, true)
            .iter()
            .map(|s| Leaf::plain(s))
            .collect()
    };
    CardT {
        name: name.to_string(),
        def_name: Leaf::plain(def.name),
        types: type_leaves,
        printed_mask: crate::card_def::mana_colors_mask(def.colors_for_face(face)),
        subtypes: def
            .subtypes_for_face(face)
            .iter()
            .map(|&s| Leaf::plain(&subtype_name(s)))
            .collect(),
        mana_value,
        symbols,
        head: head.into_iter().map(AbB::done).collect(),
        mana,
        chosen_mana,
        tail: tail.into_iter().map(AbB::done).collect(),
    }
}

/// What each player could activate right now (`canActivate`), from the
/// engine's own priority-action lists.
#[derive(Default)]
struct Activations {
    castable: Vec<ObjectId>,
    lands: Vec<ObjectId>,
    plots: Vec<ObjectId>,
    mana: Vec<ObjectId>,
    activated: Vec<(ObjectId, u8)>,
}

impl Activations {
    fn of(state: &GameState, p: PlayerId) -> Self {
        Activations {
            castable: engine::castable_spells(p, state),
            lands: engine::land_drop_candidates(p, state),
            plots: engine::plot_action_candidates(p, state),
            mana: engine::available_mana_abilities(p, state),
            activated: engine::available_activatable_abilities(p, state),
        }
    }
}

/// Static rule fields of a definition (spec §2 "Static"): one ABILITY per
/// field, named by the field, with a `field:value` leaf.
fn static_rules(def: &CardDef) -> Vec<(&'static str, String)> {
    let mut out: Vec<(&'static str, String)> = Vec::new();
    let mut push = |field: &'static str, value: Option<String>| {
        if let Some(value) = value {
            out.push((field, value));
        }
    };
    push("ward_cost", def.ward_cost.map(|w| format!("{w:?}")));
    push(
        "alt_cost",
        def.alt_cost.map(|a| {
            let costs: Vec<String> = a.components.iter().map(cost_text).collect();
            format!("{}|{:?}", costs.join(","), a.condition)
        }),
    );
    push(
        "as_enters_choose_color_other_than",
        def.as_enters_choose_color_other_than
            .map(|c| color_symbol(c).to_string()),
    );
    push(
        "bestow",
        def.bestow.as_ref().map(|b| {
            format!(
                "{}|{:?}",
                mana_symbols(&b.cost, false).concat(),
                b.target_spec
            )
        }),
    );
    push(
        "enters_battlefield_tapped",
        def.enters_battlefield_tapped.then(String::new),
    );
    push(
        "enters_battlefield_tapped_unless",
        def.enters_battlefield_tapped_unless
            .map(|e| format!("{e:?}")),
    );
    push("equipment", def.equipment.map(|e| format!("{e:?}")));
    push(
        "generic_cost_reduction",
        def.generic_cost_reduction.map(|g| format!("{g:?}")),
    );
    push(
        "kicker_cost",
        def.kicker_cost.map(|c| mana_symbols(&c, false).concat()),
    );
    push(
        "madness_cost",
        def.madness_cost.map(|c| mana_symbols(&c, false).concat()),
    );
    push(
        "omen",
        def.omen.as_ref().map(|o| {
            let mut effects = Vec::new();
            effect_leaves(Some((o.effect)()), &mut effects);
            format!(
                "{}|{:?}|{:?}|{}",
                mana_symbols(&o.cost, false).concat(),
                o.types,
                o.target_spec,
                effects.join(";")
            )
        }),
    );
    push(
        "saga",
        def.saga.as_ref().map(|s| {
            let mut effects = Vec::new();
            for chapter in s.chapter_effects {
                effect_leaves(Some(chapter()), &mut effects);
            }
            effects.join(";")
        }),
    );
    push(
        "transform_face",
        def.transform_face.as_ref().map(|f| f.name.to_string()),
    );
    push(
        "spell_cannot_be_countered",
        def.spell_cannot_be_countered.then(String::new),
    );
    push(
        "minimum_blockers",
        (def.minimum_blockers > 1).then(|| def.minimum_blockers.to_string()),
    );
    push(
        "combat_static_rules",
        (def.combat_static_rules != crate::card_def::CombatStaticRulesDef::NONE)
            .then(|| format!("{:?}", def.combat_static_rules)),
    );
    push("delve", def.delve.then(String::new));
    push(
        "static_self_boost",
        engine::static_self_boost_for(def.name).map(|b| {
            format!(
                "{}/{}{}",
                b.power,
                b.toughness,
                if b.grant_haste { "+haste" } else { "" }
            )
        }),
    );
    out
}

// ----------------------------------------------------------------- encoder ---

struct Enc<'a> {
    s: &'a GameState,
    g: Builder,
    decider: PlayerId,
    can: [Activations; 2],
    micro: Micro,
    overlay: CombatOverlay,
}

fn object_key(id: ObjectId) -> JavaUuid {
    key_fmt(format_args!("object:{}", id.0))
}
fn player_key(p: PlayerId) -> JavaUuid {
    key_fmt(format_args!("player:{}", p.0))
}
fn stack_key(id: StackItemId) -> JavaUuid {
    key_fmt(format_args!("stack:{}", id.0))
}
fn player_name(p: PlayerId) -> &'static str {
    if p == PlayerId::P0 {
        "PlayerA"
    } else {
        "PlayerB"
    }
}
fn zone_key(zone: &str, p: PlayerId) -> JavaUuid {
    // `stringToUUID(GRAVEYARD_ID + parentId.toString())`
    JavaUuid::of(&format!(
        "{}{}",
        JavaUuid::of(zone).java_string(),
        player_key(p).java_string()
    ))
}

impl<'a> Enc<'a> {
    fn def(&self, id: ObjectId) -> &'static CardDef {
        &CARD_DEFS[self.s.objects.get(id).card_def as usize]
    }

    /// The cached static encoding of an object's definition, face and name.
    fn template(&self, id: ObjectId) -> std::rc::Rc<CardT> {
        let o = self.s.objects.get(id);
        let key = (o.card_def, o.v4.face_index);
        let cached = TEMPLATE_CACHE.with(|on| on.get());
        if cached {
            let hit = TEMPLATES.with(|t| t.borrow().get(&key).cloned());
            if let Some(t) = hit.filter(|t| t.name == o.name) {
                return t;
            }
        }
        let t = std::rc::Rc::new(card_template(o.card_def, o.v4.face_index, &o.name));
        if cached {
            TEMPLATES.with(|map| map.borrow_mut().insert(key, t.clone()));
        }
        t
    }

    /// Every XMage ability of an object, with its key and live flags.
    fn abilities<'t>(&self, id: ObjectId, t: &'t CardT) -> Vec<AbI<'t>> {
        let s = self.s;
        let o = s.objects.get(id);
        let def = self.def(id);
        let controller = if o.zone == Zone::Battlefield || o.zone == Zone::Stack {
            o.controller
        } else {
            o.owner
        };
        let can = &self.can[controller.index()];
        let keywords = if o.zone == Zone::Battlefield {
            engine::effective_keywords(s, id, Keywords(KEYWORDS.iter().fold(0, |m, k| m | k.0 .0)))
        } else {
            def.keywords_for_face(o.v4.face_index)
        };
        let turn = s.turn_key_v1();
        let instance = |ab: &'t AbT| AbI {
            key: ab.singleton.unwrap_or_else(|| ab_key(id, &ab.tag)),
            t: ab,
            can_activate: match ab.act {
                Act::Spell => o.zone != Zone::Graveyard && can.castable.contains(&id),
                Act::GraveyardCast => o.zone == Zone::Graveyard && can.castable.contains(&id),
                Act::Land => can.lands.contains(&id),
                Act::Plot => can.plots.contains(&id),
                Act::Mana => can.mana.contains(&id),
                Act::Activated(i) => can.activated.contains(&(id, i)),
                Act::None | Act::Trigger(_) => false,
            },
            used_already: match ab.act {
                Act::Trigger(i) => s.trigger_uses_v1.as_ref().is_some_and(|uses| {
                    uses.iter().any(|u| {
                        u.source.object == id
                            && u.source.zone_change_count == o.zone_change_count
                            && usize::from(u.ability_index) == i
                            && u.turn == turn
                            && u.uses > 0
                    })
                }),
                _ => false,
            },
        };
        let mut out: Vec<AbI<'t>> = keyword_abilities()
            .iter()
            .zip(KEYWORDS)
            .filter(|(_, (bit, _, _))| keywords.has(*bit))
            .map(|(ab, _)| instance(ab))
            .collect();
        out.extend(t.head.iter().map(instance));
        out.extend(t.mana.iter().map(instance));
        if def.mana_ability_includes_chosen_color {
            if let Some(chosen) = o.v4.chosen_color {
                out.extend(
                    t.chosen_mana
                        .iter()
                        .filter(|(c, _)| *c == chosen)
                        .map(|(_, ab)| instance(ab)),
                );
            }
        }
        out.extend(t.tail.iter().map(instance));
        out
    }

    /// `processAbility` / `processActivatedAbility` / `processTriggeredAbility`.
    fn process_ability(&mut self, ab: &AbI<'_>) {
        let k = ab.key;
        for leaf in &ab.t.leaves {
            self.g.leaf(leaf, k, "NONE");
        }
        match ab.t.kind {
            AbKind::Activated => {
                if ab.t.mana_ability {
                    self.g.feat(lit!("ManaAbility"), k, "NONE");
                }
                if ab.can_activate {
                    self.g.feat(lit!("CanActivate"), k, "NONE");
                }
            }
            AbKind::Triggered => {
                if ab.used_already {
                    self.g.feat(lit!("UsedAlready"), k, "NONE");
                }
            }
            AbKind::Static => {}
        }
    }

    /// `addNode(ABILITY, …)`: true iff new.
    fn ability_node(&mut self, ab: &AbI<'_>, parent: JavaUuid) -> bool {
        let name = &ab.t.name;
        self.g.node_feat(
            NodeType::Ability,
            (
                Feat {
                    id: name.id,
                    key: name.key,
                },
                &name.text,
            ),
            ab.key,
            parent,
            "NONE",
        )
    }

    fn add_ability(&mut self, ab: &AbI<'_>, parent: JavaUuid) {
        self.ability_node(ab, parent);
        self.process_ability(ab);
    }

    /// `processCard`: the card's own (printed) characteristics.
    fn process_card(&mut self, id: ObjectId, parent: JavaUuid) {
        let t = self.template(id);
        let o = self.s.objects.get(id);
        for (counter, n) in counters(&o.counters) {
            if n != 0 {
                self.g.numeric(counter, n, parent);
            }
        }
        for leaf in &t.types {
            self.g.leaf(leaf, parent, "static");
        }
        let mask = if o.zone == Zone::Battlefield {
            o.v4.effective_color_mask
        } else {
            t.printed_mask
        };
        self.colors(mask, parent, "NONE");
        for leaf in &t.subtypes {
            self.g.leaf(leaf, parent, "static");
        }
        self.g.leaf(&t.mana_value, parent, "NONE");
        for leaf in &t.symbols {
            self.g.leaf(leaf, parent, "NONE");
        }
    }

    fn colors(&mut self, mask: u8, parent: JavaUuid, edge: &str) {
        let has = |c: ManaColor| mask & crate::card_def::mana_color_mask(c) != 0;
        let named = [
            (ManaColor::R, lit!("RedCard")),
            (ManaColor::W, lit!("WhiteCard")),
            (ManaColor::B, lit!("BlackCard")),
            (ManaColor::G, lit!("GreenCard")),
            (ManaColor::U, lit!("BlueCard")),
        ];
        let mut count = 0;
        for (c, leaf) in named {
            if has(c) {
                count += 1;
                self.g.feat(leaf, parent, edge);
            }
        }
        if count == 0 {
            self.g.feat(lit!("ColorlessCard"), parent, edge);
        }
        if count > 1 {
            self.g.feat(lit!("MultiColored"), parent, edge);
        }
    }

    /// `processCardInZone`.
    fn process_card_in_zone(&mut self, id: ObjectId, zone: Zone, parent: JavaUuid) {
        self.process_card(id, parent);
        let t = self.template(id);
        let abilities = self.abilities(id, &t);
        let here = |ab: &AbI<'_>| ab.t.zone == AbZone::Any || ab.t.zone == AbZone::In(zone);
        for kind in [AbKind::Static, AbKind::Activated, AbKind::Triggered] {
            for ab in abilities.iter().filter(|ab| ab.t.kind == kind && here(ab)) {
                self.add_ability(ab, parent);
            }
        }
        if matches!(zone, Zone::Graveyard | Zone::Exile) {
            for ab in abilities.iter().filter(|ab| ab.t.hand_cast) {
                self.add_ability(ab, parent);
            }
        }
    }

    /// `processPermBattlefield`.
    fn process_permanent(&mut self, id: ObjectId, player: PlayerId, parent: JavaUuid) {
        let s = self.s;
        let o = s.objects.get(id);
        let def = self.def(id);
        self.process_card_in_zone(id, Zone::Battlefield, parent);
        let t = self.template(id);
        self.g.leaf(&t.def_name, parent, "static");
        if o.tapped {
            self.g.feat(lit!("Tapped"), parent, "NONE");
        }
        for (i, card_type) in CARD_TYPES.into_iter().enumerate() {
            if engine::object_has_type(s, id, card_type) {
                self.g.leaf(&card_type_leaves()[i], parent, "NONE");
            }
        }
        if def.changeling {
            for &st in def.subtypes_for_face(o.v4.face_index) {
                self.g.leaf(subtype_leaf(st), parent, "NONE");
            }
        } else {
            for st in engine::effective_subtype_ids(s, id)
                .into_iter()
                .filter_map(Subtype::from_stable_id)
            {
                self.g.leaf(subtype_leaf(st), parent, "NONE");
            }
        }
        self.colors(
            crate::card_def::mana_colors_mask(def.colors),
            parent,
            "static",
        );
        // every ability of the permanent (the zone's ones are already there)
        for ab in self.abilities(id, &t) {
            if self.ability_node(&ab, parent) {
                self.process_ability(&ab);
            }
        }
        for &attached in &o.attachments {
            if s.objects
                .try_get(attached)
                .is_some_and(|a| a.zone == Zone::Battlefield)
            {
                let name = card_name(s, attached);
                self.g.node(
                    NodeType::Permanent,
                    &name,
                    object_key(attached),
                    parent,
                    "attachment",
                );
            }
        }
        // linked exile ("exile until"): CardUtil.getExileZoneId(source, zcc)
        let linked: Vec<ObjectId> = s
            .engine
            .linked_exile_records
            .iter()
            .filter(|r| r.source.source == id && r.source.zone_change_count == o.zone_change_count)
            .map(|r| r.exiled)
            .collect();
        if !linked.is_empty() {
            let key = linked_zone_key(id, o.zone_change_count);
            let zone_name = format!("{} - Exile", def.name);
            if self
                .g
                .node(NodeType::Zone, &zone_name, key, parent, "exiled")
            {
                self.process_exile_cards(&linked, key);
            }
        }
        if engine::object_has_type(s, id, CardType::Creature) {
            if o.summoning_sick {
                self.g.feat(lit!("SummoningSick"), parent, "NONE");
            }
            if engine::can_attack(s, id) {
                self.g.feat(lit!("CanAttack"), parent, "NONE");
            }
            if !o.tapped {
                self.g.feat(lit!("CanBlock"), parent, "NONE");
            }
            if self.overlay.passed.contains(&id) {
                self.g.feat(lit!("PassedInCombat"), parent, "NONE");
            }
            let declaring = self
                .overlay
                .attacking
                .iter()
                .find(|(a, _)| *a == id)
                .map(|&(_, d)| d);
            if s.engine.combat.attackers.contains(&id) || declaring.is_some() {
                self.g.feat(lit!("Attacking"), parent, "NONE");
                let defender = declaring.unwrap_or_else(|| {
                    crate::attack_target_v1::attacked_planeswalker(s, id)
                        .map_or(TargetKey::Player(o.controller.opponent()), |pw| {
                            TargetKey::Object(pw.object)
                        })
                });
                self.process_target(defender, player, parent, "defender");
                let mut blockers: Vec<ObjectId> = s
                    .engine
                    .combat
                    .blocked_by
                    .iter()
                    .filter(|(a, _)| *a == id)
                    .flat_map(|(_, b)| b.iter().copied())
                    .collect();
                blockers.extend(
                    self.overlay
                        .blocks
                        .iter()
                        .filter(|(_, a)| *a == id)
                        .map(|(b, _)| *b),
                );
                for blocker in blockers {
                    let name = card_name(s, blocker);
                    self.g.node(
                        NodeType::Permanent,
                        &name,
                        object_key(blocker),
                        parent,
                        "blocker",
                    );
                }
            }
            self.g.numeric("Damage", o.damage as i32, parent);
            self.g
                .numeric("Power", engine::effective_power(s, id), parent);
            self.g
                .numeric("Toughness", engine::effective_toughness(s, id), parent);
        }
    }

    /// `processTarget`.
    fn process_target(
        &mut self,
        target: TargetKey,
        _player: PlayerId,
        parent: JavaUuid,
        edge: &str,
    ) {
        let s = self.s;
        match target {
            TargetKey::Object(o) => {
                let Some(obj) = s.objects.try_get(o) else {
                    return;
                };
                let ty = if obj.zone == Zone::Battlefield {
                    NodeType::Permanent
                } else {
                    NodeType::Card
                };
                self.g.node(ty, &obj.name, object_key(o), parent, edge);
            }
            TargetKey::Player(p) => {
                self.g.node(
                    NodeType::Player,
                    player_name(p),
                    player_key(p),
                    parent,
                    edge,
                );
            }
            TargetKey::Stack(id) => {
                if let Some(item) = s.stack.iter().find(|i| i.v4.stack_item_id == id) {
                    let name = stack_object_name(s, item);
                    self.g
                        .node(NodeType::StackObject, &name, stack_key(id), parent, edge);
                }
            }
            TargetKey::Stop => {}
        }
    }

    fn process_exile_cards(&mut self, cards: &[ObjectId], parent: JavaUuid) {
        for &c in cards {
            let name = card_name(self.s, c);
            self.g
                .node(NodeType::Card, &name, object_key(c), parent, "NONE");
            self.process_card_in_zone(c, Zone::Exile, object_key(c));
        }
    }

    /// `processExile`: the main zone, then each linked zone.
    fn process_exile(&mut self, parent: JavaUuid) {
        let s = self.s;
        let linked: Vec<(ObjectId, u32, ObjectId)> = s
            .engine
            .linked_exile_records
            .iter()
            .filter(|r| {
                s.objects
                    .try_get(r.exiled)
                    .is_some_and(|o| o.zone == Zone::Exile)
            })
            .map(|r| (r.source.source, r.source.zone_change_count, r.exiled))
            .collect();
        let main: Vec<ObjectId> = s
            .exile
            .iter()
            .copied()
            .filter(|c| !linked.iter().any(|l| l.2 == *c))
            .collect();
        let main_key = JavaUuid::of("ExileZone:Permanent");
        self.g.node(
            NodeType::Zone,
            "Permanent - Exile",
            main_key,
            parent,
            "NONE",
        );
        self.process_exile_cards(&main, main_key);
        let mut sources: Vec<(ObjectId, u32)> = linked.iter().map(|l| (l.0, l.1)).collect();
        sources.dedup();
        for (source, zcc) in sources {
            let key = linked_zone_key(source, zcc);
            let name = format!(
                "{} - Exile",
                CARD_DEFS[s.objects.get(source).card_def as usize].name
            );
            self.g.node(NodeType::Zone, &name, key, parent, "NONE");
            let cards: Vec<ObjectId> = linked
                .iter()
                .filter(|l| (l.0, l.1) == (source, zcc))
                .map(|l| l.2)
                .collect();
            self.process_exile_cards(&cards, key);
        }
    }

    /// `processMicroDecisions` (only the deciding player has a history).
    fn process_micro(&mut self, p: PlayerId, parent: JavaUuid) {
        if p != self.decider {
            return;
        }
        let micro = std::mem::take(&mut self.micro);
        let mut counts: Vec<(TargetKey, i32)> = Vec::new();
        for &t in &micro.targets {
            let count = match counts.iter_mut().find(|(k, _)| *k == t) {
                Some((_, n)) => {
                    *n += 1;
                    *n
                }
                None => {
                    counts.push((t, 1));
                    1
                }
            };
            if t == TargetKey::Stop {
                // processTarget adds nothing for STOP_CHOOSING
                continue;
            }
            self.process_target(t, p, parent, &format!("TARGET@{count}"));
        }
        for (i, choice) in micro.choices.iter().enumerate() {
            self.g.numeric(choice, i as i32, parent);
        }
        for (i, used) in micro.uses.iter().enumerate() {
            self.g
                .numeric(if *used { "true" } else { "false" }, i as i32, parent);
        }
        for (i, num) in micro.nums.iter().enumerate() {
            self.g.numeric(&num.to_string(), i as i32, parent);
        }
        self.micro = micro;
    }

    /// `processPlayer`.
    fn process_player(&mut self, p: PlayerId) {
        let s = self.s;
        let k = player_key(p);
        let ps = &s.players[p.index()];
        let activating = s
            .engine
            .pending_cast
            .as_ref()
            .is_some_and(|c| c.controller == p)
            || s.engine
                .pending_activation
                .as_ref()
                .is_some_and(|a| a.controller == p);
        if activating {
            self.g.feat(lit!("Activating"), k, "NONE");
        }
        self.process_micro(p, k);
        self.g.node(
            NodeType::Ability,
            "PassAbility",
            pass_ability_id(),
            k,
            "NONE",
        );
        if s.active_player == p {
            self.g.feat(lit!("IsActivePlayer"), k, "NONE");
        }
        if self.decider == p {
            self.g.feat(lit!("IsDecisionPlayer"), k, "NONE");
        }
        self.g.numeric("LifeTotal", ps.life, k);
        if s.active_player == p && ps.lands_played_this_turn == 0 {
            self.g.feat(lit!("CanPlayLand"), k, "NONE");
        }
        self.g.numeric("LibrarySize", ps.library.len() as i32, k);
        if ps.poison_counters.0 > 0 {
            self.g.numeric("poison", i32::from(ps.poison_counters.0), k);
        }
        self.process_mana_pool(p, k);

        let gy = zone_key("GraveyardId", p);
        self.g.node(NodeType::Zone, "Graveyard", gy, k, "NONE");
        self.g
            .numeric("GraveyardSize", ps.graveyard.len() as i32, gy);
        for &c in &ps.graveyard {
            self.g
                .node(NodeType::Card, &card_name(s, c), object_key(c), gy, "NONE");
            self.process_card_in_zone(c, Zone::Graveyard, object_key(c));
        }

        let hand = zone_key("HandId", p);
        self.g.node(NodeType::Zone, "Hand", hand, k, "NONE");
        self.g.numeric("HandSize", ps.hand.len() as i32, k);
        // perfectInfo: both hands (MageZero's hide_opponent_hand cuts one later)
        for &c in &ps.hand {
            self.g.node(
                NodeType::Card,
                &card_name(s, c),
                object_key(c),
                hand,
                "NONE",
            );
            self.process_card_in_zone(c, Zone::Hand, object_key(c));
        }
        // What the decider knows beyond XMage's view, as net-8's observation
        // has it: the opponent's revealed hand cards (a `revealed` pointer
        // from their player, which hide_opponent_hand keeps, and a
        // `Revealed` leaf), and either player's known library cards (a
        // `library` pointer and their position from the top).
        if p != self.decider {
            for entry in s.known_hand_cards(self.decider, p) {
                let c = entry.object;
                if ps.hand.contains(&c) && s.objects.get(c).zone_change_count == entry.zone_change_count {
                    self.g.node(NodeType::Card, &card_name(s, c), object_key(c), k, "revealed");
                    self.g.feature("Revealed", object_key(c));
                }
            }
        }
        for entry in s.known_library_cards(self.decider, p) {
            let c = entry.object;
            if ps.library.get(entry.position as usize) == Some(&c)
                && s.objects.get(c).zone_change_count == entry.zone_change_count
            {
                self.g.node(NodeType::Card, &card_name(s, c), object_key(c), k, "library");
                self.process_card_in_zone(c, Zone::Library, object_key(c));
                self.g.numeric("LibraryPosition", entry.position as i32, object_key(c));
            }
        }

        let cz = zone_key("CommandZoneId", p);
        self.g.node(NodeType::Zone, "CommandZone", cz, k, "NONE");

        // processWatchers
        self.g
            .numeric("SpellsCastThisTurn", i32::from(ps.spells_cast_this_turn), k);
        let t = ps.turn_tallies_v1;
        self.g
            .numeric("LifeGainedThisTurn", t.life_gained as i32, k);
        self.g.numeric("LifeLostThisTurn", t.life_lost as i32, k);
        self.g
            .numeric("TokensCreatedThisTurn", t.tokens_created as i32, k);

        let bf = zone_key("BattlefieldId", p);
        self.g.node(NodeType::Zone, "Battlefield", bf, k, "NONE");
        let permanents: Vec<ObjectId> = ps
            .battlefield
            .iter()
            .copied()
            .filter(|&id| s.objects.get(id).controller == p)
            .chain(
                s.players[p.opponent().index()]
                    .battlefield
                    .iter()
                    .copied()
                    .filter(|&id| s.objects.get(id).controller == p),
            )
            .collect();
        self.g
            .numeric("BattlefieldSize", permanents.len() as i32, bf);
        for id in permanents {
            self.g.node(
                NodeType::Permanent,
                &card_name(s, id),
                object_key(id),
                bf,
                "NONE",
            );
            self.process_permanent(id, p, object_key(id));
        }
    }

    /// `processManaPool`: the pool, then each conditional mana.
    fn process_mana_pool(&mut self, p: PlayerId, k: JavaUuid) {
        let ps = &self.s.players[p.index()];
        let pool = ps.mana_pool;
        self.process_mana(&pool, "", k);
        let mut conditional: Vec<(String, [u8; 6])> = Vec::new();
        for unit in &ps.restricted_mana_pool.0 {
            let condition = format!("_{:?}", unit.restriction);
            let i = match conditional.iter().position(|(c, _)| *c == condition) {
                Some(i) => i,
                None => {
                    conditional.push((condition, [0; 6]));
                    conditional.len() - 1
                }
            };
            conditional[i].1[unit.color.pool_index()] += 1;
        }
        for (condition, pool) in conditional {
            self.process_mana(&pool, &condition, k);
        }
    }

    /// `processMana` over a `[W, U, B, R, G, C]` pool.
    fn process_mana(&mut self, pool: &[u8; 6], condition: &str, k: JavaUuid) {
        for (name, index) in [
            ("GreenMana", 4),
            ("RedMana", 3),
            ("BlueMana", 1),
            ("WhiteMana", 0),
            ("BlackMana", 2),
            ("ColorlessMana", 5),
        ] {
            let value = i32::from(pool[index]);
            if condition.is_empty() {
                self.g.numeric(name, value, k);
            } else {
                self.g.numeric(&format!("{name}{condition}"), value, k);
            }
        }
    }

    /// `processStack` / `processStackObject`, top of the stack first.
    fn process_stack(&mut self) {
        let s = self.s;
        let stack_zone = JavaUuid::of("StackId");
        self.g
            .numeric("StackSize", s.stack.len() as i32, stack_zone);
        for (depth, item) in s.stack.iter().rev().enumerate() {
            let k = stack_key(item.v4.stack_item_id);
            let name = stack_object_name(s, item);
            self.g
                .node(NodeType::StackObject, &name, k, stack_zone, "NONE");
            self.g.numeric("Depth", depth as i32 + 1, k);
            if item.controller == self.decider {
                self.g.feat(lit!("isController"), k, "NONE");
            }
            if s.objects.try_get(item.source).is_some()
                && self.g.node(
                    NodeType::Card,
                    &card_name(s, item.source),
                    object_key(item.source),
                    k,
                    "NONE",
                )
            {
                let zone = s.objects.get(item.source).zone;
                self.process_card_in_zone(item.source, zone, object_key(item.source));
            }
            self.g.feature(&stack_rule_sub(s, item), k);
            // a spell being cast shows the targets chosen so far
            let pending = s.engine.pending_cast.as_ref().filter(|c| {
                c.spell == item.source
                    && item.kind == StackItemKind::Spell
                    && item.targets.is_empty()
            });
            let targets: Vec<Target> =
                pending.map_or_else(|| item.targets.clone(), |c| c.targets_chosen.clone());
            for (i, &t) in targets.iter().enumerate() {
                self.process_target(TargetKey::from(t), self.decider, k, &format!("TARGET@{i}"));
            }
            self.g.numeric("Kicks", i32::from(item.kicked), k);
            if let Some(paid) = &item.v4.optional_additional_cost_paid {
                self.g.numeric(&format!("{paid:?}_CostTag"), 1, k);
            }
            let def = &CARD_DEFS[s.objects.get(item.source).card_def as usize];
            if item.kind == StackItemKind::Spell && def.cost.x_count > 0 {
                self.g.numeric("X_CostTag", i32::from(item.v4.x_value), k);
            }
            let modes = 1
                + usize::from(def.mode2.is_some())
                + usize::from(def.mode3.is_some())
                + def.additional_modes.len();
            if item.kind == StackItemKind::Spell && modes > 1 {
                let mut effects = Vec::new();
                effect_leaves(def.printed_mode_effect(item.mode_chosen), &mut effects);
                for e in effects {
                    self.g.feature(&e, k);
                }
            }
            let x = if item.kind == StackItemKind::Spell && def.cost.x_count > 0 {
                i32::from(item.v4.x_value)
            } else {
                0
            };
            self.g.numeric("XValue", x, k);
        }
    }
}

fn linked_zone_key(source: ObjectId, zcc: u32) -> JavaUuid {
    JavaUuid::of(&format!("ExileZone:{}:{zcc}", source.0))
}

fn cost_text_or_mana(c: &CostComponent) -> String {
    match c {
        CostComponent::Mana(cost) => mana_symbols(cost, false).concat(),
        other => cost_text(other),
    }
}

/// `StackObject.toString()`: a spell is its spell ability's `Cast X`.
fn stack_object_name(s: &GameState, item: &StackItem) -> String {
    match item.kind {
        StackItemKind::Spell => format!("Cast {}", card_name(s, item.source)),
        _ => stack_rule_sub(s, item),
    }
}

/// The candidate a legal action is scored on, as a graph key, a use answer,
/// or an option node of a choice decision.
enum CandKey {
    Key(JavaUuid),
    UseFalse,
    UseTrue,
    Option(Vec<OptionLeaf>),
}

enum CandidateKey {
    Node(JavaUuid),
    Use(CandidateV1),
}

enum OptionLeaf {
    Plain(String),
    Numeric(&'static str, i32),
    /// An edge from the option to an object's node (which trigger an order
    /// puts where: without it every order option looks alike).
    Points(ObjectId, String),
}

fn target_cand(t: Target) -> CandKey {
    CandKey::Key(match t {
        Target::Object(o) => object_key(o),
        Target::Player(p) => player_key(p),
        Target::StackItem(s) => stack_key(s),
    })
}

fn use_cand(value: bool) -> CandKey {
    if value {
        CandKey::UseTrue
    } else {
        CandKey::UseFalse
    }
}

fn candidate(state: &GameState, ty: DecisionTypeV1, c: &CorePolicyActionCandidateV1) -> CandKey {
    use ActionSemanticV1 as S;
    let action = match &c.policy_action {
        PolicyActionV5::Surface(SurfaceAction::Action(a)) => Some(a),
        _ => None,
    };
    match (&c.policy_action, &c.semantic) {
        (PolicyActionV5::ChooseAttackerInclusion { actor, include, .. }, _) => {
            return if *include {
                CandKey::Key(player_key(actor.opponent()))
            } else {
                CandKey::Key(stop_choosing_id())
            };
        }
        (
            PolicyActionV5::ChooseBlockerInclusion {
                attacker, include, ..
            },
            _,
        ) => {
            return CandKey::Key(if *include {
                object_key(*attacker)
            } else {
                stop_choosing_id()
            });
        }
        (PolicyActionV5::ChooseAttackerTarget { defender, .. }, _) => {
            return defender.map_or(CandKey::Key(stop_choosing_id()), target_cand);
        }
        (PolicyActionV5::ChooseBlockerTarget { attacker, .. }, _) => {
            return CandKey::Key(attacker.map_or_else(stop_choosing_id, object_key));
        }
        _ => {}
    }
    match (action, &c.semantic) {
        (Some(Action::Pass), _) => CandKey::Key(pass_ability_id()),
        (Some(Action::PlayLand(o)) | Some(Action::CastSpell(o)), _) => {
            CandKey::Key(spell_key(state, *o))
        }
        (Some(Action::PlotSpell(o)), _) => CandKey::Key(ab_key(*o, "plot")),
        (Some(Action::ActivateAbility(o, i)), _) => CandKey::Key(ab_key(*o, &format!("act{i}"))),
        (Some(Action::ActivateManaAbilityChoice(o, color)), _)
        | (Some(Action::ActivateManaAbilityWithCostTarget(o, color, _)), _)
        | (Some(Action::ActivateManaAbilityWithTwoCostTargetsV1(o, color, _)), _) => {
            CandKey::Key(mana_key(*o, *color))
        }
        (Some(Action::ActivateManaAbility(o)), _) => {
            let def = &CARD_DEFS[state.objects.get(*o).card_def as usize];
            let color = primary_mana_colors(def).first().copied().or_else(|| {
                state
                    .objects
                    .get(*o)
                    .v4
                    .chosen_color
                    .filter(|_| def.mana_ability_includes_chosen_color)
            });
            CandKey::Key(mana_key(*o, color.unwrap_or(ManaColor::C)))
        }
        (
            Some(
                Action::ChooseTarget(t)
                | Action::ChooseEffectTarget(t)
                | Action::ChooseAttackTarget(t),
            ),
            _,
        ) => target_cand(*t),
        (
            Some(
                Action::ChooseCostTarget(o)
                | Action::ChooseLondonBottom(o)
                | Action::ChooseLegendPermanent(o),
            ),
            _,
        ) => CandKey::Key(object_key(*o)),
        (Some(Action::FinishEffectSelection), _) => CandKey::Key(stop_choosing_id()),
        (Some(Action::Discard(cards)), _) => CandKey::Key(
            cards
                .first()
                .map_or_else(stop_choosing_id, |&o| object_key(o)),
        ),
        (_, S::ChooseDivineTargetV44 { target, .. }) => {
            CandKey::Key(object_key(ObjectId(target.arena_id)))
        }
        (_, S::FinishDivineTargetsV44 { .. }) => CandKey::Key(stop_choosing_id()),
        _ if ty == DecisionTypeV1::ChooseUse => match &c.semantic {
            S::ChooseKicker { pay: v, .. }
            | S::ChooseDivineKickerV44 { pay: v, .. }
            | S::ChooseEffectBoolean { value: v, .. }
            | S::ChooseOptionalCostUse { use_cost: v, .. }
            | S::ChooseSpellCopyRetarget {
                change_target: v, ..
            }
            | S::ChooseMadnessCast { cast_it: v, .. }
            | S::ChooseLondonMulligan { mulligan: v, .. } => use_cand(*v),
            _ => match action {
                Some(Action::ChooseOptionalCostStage(v)) => use_cand(*v),
                Some(Action::ChooseOptionalCost(choice)) => {
                    use_cand(*choice != engine::OptionalCostChoice::Decline)
                }
                _ => CandKey::UseFalse,
            },
        },
        _ => CandKey::Option(option_leaves(state, &c.semantic)),
    }
}

/// A value's `Debug` variant name: the text before its fields, so a leaf
/// built from it is the same in every game (the fields hold object ids, zone
/// change counts, fingerprints and paths, which would make every leaf new).
fn variant_name(value: &impl std::fmt::Debug) -> String {
    let debug = format!("{value:?}");
    let end = debug.find([' ', '{', '(']).unwrap_or(debug.len());
    debug[..end].to_string()
}

/// What an effect's target choice is for: its kind, plus the stable fields
/// that say which step of it this is.
fn target_purpose_text(purpose: &crate::effect::EffectTargetSelectionPurpose) -> String {
    use crate::effect::EffectTargetSelectionPurpose as P;
    match purpose {
        P::ScryLibrary { stage, .. } => format!("ScryLibrary:{}", variant_name(stage)),
        P::PutHandCardOnLibraryTop { remaining, .. } => format!("PutHandCardOnLibraryTop:{remaining}"),
        other => variant_name(other),
    }
}

/// What an effect's yes/no choice is for: its kind, plus the amount to pay
/// when it is a counter-unless-paid.
fn boolean_purpose_text(purpose: &crate::effect::EffectBooleanChoicePurpose) -> String {
    use crate::effect::EffectBooleanChoicePurpose as P;
    match purpose {
        P::CounterUnlessPaysGeneric { generic, .. } | P::CounterTargetUnlessPaysGeneric { generic, .. } => {
            format!("{}:{generic}", variant_name(purpose))
        }
        other => variant_name(other),
    }
}

/// An option of a choice with no XMage head (spec §7.2): its kind and value.
fn option_leaves(state: &GameState, semantic: &ActionSemanticV1) -> Vec<OptionLeaf> {
    use ActionSemanticV1 as S;
    use OptionLeaf::{Numeric, Plain};
    let color_name = |c: ManaColor| {
        match c {
            ManaColor::W => "White",
            ManaColor::U => "Blue",
            ManaColor::B => "Black",
            ManaColor::R => "Red",
            ManaColor::G => "Green",
            ManaColor::C => "Colorless",
        }
        .to_string()
    };
    match semantic {
        S::ChooseCastMode { mode, .. } => {
            vec![Plain("CastMode".into()), Plain(format!("{mode:?}"))]
        }
        S::ChooseSpellMode {
            source, mode_index, ..
        } => {
            let mut out = vec![
                Plain("Mode".into()),
                Numeric("Mode", i32::from(*mode_index)),
            ];
            if let Some(o) = state.objects.try_get(ObjectId(source.arena_id)) {
                let mut effects = Vec::new();
                effect_leaves(
                    CARD_DEFS[o.card_def as usize].printed_mode_effect(*mode_index),
                    &mut effects,
                );
                out.extend(effects.into_iter().map(Plain));
            }
            out
        }
        S::ChooseEffectOption { option_index, .. } => {
            let mut out = vec![
                Plain("EffectOption".into()),
                Numeric("Option", i32::from(*option_index)),
            ];
            if let Some(crate::effect::PendingEffectChoice::ChooseOption { options, .. }) = state
                .engine
                .pending_effect
                .as_ref()
                .and_then(|p| p.choice.as_ref())
            {
                if let Some(op) = options.get(usize::from(*option_index)) {
                    let mut effects = Vec::new();
                    effect_leaves(Some(op.clone()), &mut effects);
                    out.extend(effects.into_iter().map(Plain));
                }
            }
            out
        }
        S::ChooseEffectColor { color, .. }
        | S::ChooseEntryColorV36 { color, .. }
        | S::ChooseTextColorWordV1 { color, .. } => {
            vec![Plain("Color".into()), Plain(color_name(*color))]
        }
        S::ChooseEffectNumber { number, .. } => {
            vec![Plain("Number".into()), Numeric("Number", *number)]
        }
        S::ChooseFullRangeCastXValueV59 { x_value, .. } => {
            vec![
                Plain("Number".into()),
                Numeric("Number", i32::from(*x_value)),
            ]
        }
        S::ChooseOptionalCostWhich { choice, .. } => {
            vec![Plain("OptionalCost".into()), Plain(format!("{choice:?}"))]
        }
        S::ChooseSpellCopyPayment { pay, .. } => {
            vec![Plain("SpellCopyPayment".into()), Plain(pay.to_string())]
        }
        S::ChooseCombatDamageRange { upper_half, .. } => {
            vec![
                Plain("CombatDamageRange".into()),
                Plain(format!("upper_half:{upper_half}")),
            ]
        }
        S::ChooseEntryCreatureTypeV60 { creature_type, .. } => {
            vec![
                Plain("CreatureType".into()),
                Plain(format!("{creature_type:?}")),
            ]
        }
        S::ChooseMeddlingMageNameV1 { option_text, .. } => {
            vec![Plain("CardName".into()), Plain(option_text.clone())]
        }
        S::OrderTriggers {
            order,
            pending_sources,
            ..
        } => {
            let mut leaves = vec![Plain("TriggerOrder".into()), Plain(format!("{order:?}"))];
            leaves.extend(order.iter().enumerate().filter_map(|(position, &k)| {
                let source = pending_sources.get(k)?;
                Some(OptionLeaf::Points(ObjectId(source.arena_id), format!("TriggerOrder@{position}")))
            }));
            leaves
        }
        S::DeclareAttackers { attackers, .. } => vec![
            Plain("Attackers".into()),
            Plain(format!(
                "{:?}",
                attackers.iter().map(|a| a.arena_id).collect::<Vec<_>>()
            )),
        ],
        S::DeclareBlockersForAttacker { blockers, .. } => vec![
            Plain("Blockers".into()),
            Plain(format!(
                "{:?}",
                blockers.iter().map(|a| a.arena_id).collect::<Vec<_>>()
            )),
        ],
        other => vec![Plain("Choice".into()), Plain(format!("{other:?}"))],
    }
}

/// Encodes the state in which `actor` makes `decision`, with `candidates`
/// (the session's legal actions, in scoring order). `debug` keeps node names.
pub(crate) fn encode_decision_v1(
    state: &GameState,
    surface: &PolicySurfaceV5,
    actor: PlayerId,
    decision: &PolicyDecisionV5,
    candidates: &[CorePolicyActionCandidateV1],
    debug: bool,
) -> XmageGraphV1 {
    let mut micro = Micro::default();
    let mut overlay = CombatOverlay::default();
    pending_micro(state, surface, actor, &mut micro);
    let mut info = combat_inclusion_v1(state, surface, decision, &mut micro, &mut overlay)
        .unwrap_or_else(|| match decision {
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(d)) => classify(state, d),
            _ => DecisionInfo {
                ty: DecisionTypeV1::MakeChoice,
                text: "Blockers".into(),
                source: None,
                option_kind: "Blockers",
            },
        });
    // the optional-cost reshape's second stage picks which cost (spec §3)
    if candidates
        .iter()
        .any(|c| matches!(c.semantic, ActionSemanticV1::ChooseOptionalCostWhich { .. }))
    {
        info.ty = DecisionTypeV1::MakeChoice;
        info.option_kind = "OptionalCost";
    }
    let mut enc = Enc {
        s: state,
        g: Builder::new(debug),
        decider: actor,
        can: [
            Activations::of(state, PlayerId::P0),
            Activations::of(state, PlayerId::P1),
        ],
        micro,
        overlay,
    };
    let root = game_root_id();

    // processState
    enc.g.feature(step_name(state.step), root);
    let turn = 2 * (state.turn.max(1) - 1)
        + if state.active_player == state.starting_player {
            1
        } else {
            2
        };
    enc.g.numeric("TurnNumber", turn as i32, root);
    enc.g.feature(info.ty.name(), root);
    enc.g.feature(&info.text, root);
    enc.g.node(
        NodeType::Card,
        "StopChoosing",
        stop_choosing_id(),
        root,
        "NONE",
    );
    let exile = JavaUuid::of("ExileId");
    enc.g.node(NodeType::Zone, "Exile", exile, root, "NONE");
    enc.process_exile(exile);
    for p in [actor, actor.opponent()] {
        enc.g.node(
            NodeType::Player,
            player_name(p),
            player_key(p),
            root,
            "NONE",
        );
        enc.process_player(p);
    }
    enc.g.node(
        NodeType::Zone,
        "Stack",
        JavaUuid::of("StackId"),
        root,
        "NONE",
    );
    enc.process_stack();

    // candidates; library cards offered by a choice are XMage's option pile
    let keys: Vec<CandKey> = candidates
        .iter()
        .map(|c| candidate(state, info.ty, c))
        .collect();
    for key in &keys {
        if let CandKey::Key(k) = key {
            if !enc.g.contains(*k) {
                if let Some(id) = (0..state.objects.len() as u32)
                    .map(ObjectId)
                    .find(|&o| object_key(o) == *k)
                {
                    let name = card_name(state, id);
                    if enc.g.node(NodeType::Card, &name, *k, root, "OptionPile") {
                        enc.process_card(id, *k);
                    }
                }
            }
        }
    }
    if let Some(source) = info.source.filter(|&s| state.objects.try_get(s).is_some()) {
        enc.g.node(
            NodeType::Card,
            &card_name(state, source),
            object_key(source),
            root,
            "DecisionSource",
        );
    }

    // option nodes of a choice decision, under its source (else the player)
    let option_parent = |g: &Builder| {
        let source = match decision {
            PolicyDecisionV5::Surface(SurfaceDecision::Decision(d)) => decision_source(d),
            _ => None,
        };
        source
            .map(object_key)
            .or_else(|| {
                state
                    .stack
                    .iter()
                    .find(|i| source.is_some_and(|s| i.source == s))
                    .map(|i| stack_key(i.v4.stack_item_id))
            })
            .filter(|k| g.contains(*k))
            .unwrap_or_else(|| player_key(actor))
    };
    let parent = option_parent(&enc.g);
    let mut resolved = Vec::with_capacity(keys.len());
    for (i, key) in keys.into_iter().enumerate() {
        resolved.push(match key {
            CandKey::Key(k) => CandidateKey::Node(k),
            CandKey::UseFalse => CandidateKey::Use(CandidateV1::UseFalse),
            CandKey::UseTrue => CandidateKey::Use(CandidateV1::UseTrue),
            CandKey::Option(leaves) => {
                let k = JavaUuid::of(&format!("option:{i}"));
                let kind = match leaves.first() {
                    Some(OptionLeaf::Plain(kind)) => kind.clone(),
                    _ => info.option_kind.to_string(),
                };
                enc.g.node(NodeType::Ability, &kind, k, parent, "NONE");
                for leaf in leaves.iter().skip(1) {
                    match leaf {
                        OptionLeaf::Plain(s) => enc.g.feature(s, k),
                        OptionLeaf::Numeric(n, v) => enc.g.numeric(n, *v, k),
                        OptionLeaf::Points(o, edge) => enc.process_target(TargetKey::Object(*o), actor, k, edge),
                    }
                }
                CandidateKey::Node(k)
            }
        });
    }

    // GraphArrays: sorted UUID order
    let g = &enc.g;
    let mut order: Vec<u32> = (0..g.nodes.len() as u32).collect();
    order.sort_unstable_by_key(|&i| g.nodes[i as usize].key);
    let mut local = vec![0i32; order.len()];
    for (position, &i) in order.iter().enumerate() {
        local[i as usize] = position as i32;
    }
    let edges: usize = g.nodes.iter().map(|n| n.children.len()).sum();
    let mut out = XmageGraphV1 {
        ids: Vec::with_capacity(order.len()),
        values: Vec::with_capacity(order.len()),
        edge_child: Vec::with_capacity(edges),
        edge_parent: Vec::with_capacity(edges),
        edge_label: Vec::with_capacity(edges),
        decision_type: info.ty,
        candidates: Vec::with_capacity(candidates.len()),
        debug: None,
    };
    let mut names = Vec::new();
    let mut labels = Vec::new();
    for (position, &i) in order.iter().enumerate() {
        let node = &g.nodes[i as usize];
        out.ids.push(node.id);
        out.values.push(node.value);
        if let Some((node_names, label_text)) = &g.names {
            names.push(node_names[i as usize].clone());
            labels.extend(node.children.iter().map(|(_, l)| label_text[l].clone()));
        }
        for &(child, label) in &node.children {
            out.edge_child.push(local[child as usize]);
            out.edge_parent.push(position as i32);
            out.edge_label.push(label);
        }
    }
    for key in &resolved {
        out.candidates.push(match key {
            CandidateKey::Use(answer) => *answer,
            // every key was given a node above; a miss would be an encoder bug
            CandidateKey::Node(k) => CandidateV1::Node(
                g.index
                    .get(k)
                    .map_or(u32::MAX, |&i| local[i as usize] as u32),
            ),
        });
    }
    if debug {
        out.debug = Some(XmageGraphDebugV1 {
            node_names: names,
            edge_labels: labels,
            actions: candidates
                .iter()
                .map(|c| format!("{:?}", c.semantic))
                .collect(),
        });
    }
    out
}

/// Net-8's per-decision encoding (the FlatV4 scoring build plus the FlatV4
/// tensorizer fill), with reused buffers: the baseline the sample bin times
/// this encoder against.
#[derive(Default)]
pub struct FlatV4BaselineV1 {
    encoder: crate::flat_policy_v4::FlatDecisionEncoderV4,
    objects: Vec<crate::flat_policy_v2::FlatObjectCoreV2>,
    relations: Vec<crate::flat_policy_v2::FlatRelationV2>,
    object_subtypes: Vec<crate::flat_policy_v2::FlatObjectSubtypeV2>,
    ability_uses: Vec<crate::flat_policy_v2::FlatObjectAbilityUseV2>,
    goads: Vec<crate::flat_policy_v2::FlatObjectGoadV2>,
    completed_dungeons: Vec<crate::flat_policy_v2::FlatCompletedDungeonV2>,
    effect_subtype_changes: Vec<crate::flat_policy_v2::FlatEffectSubtypeChangeV2>,
    context_path_elements: Vec<crate::flat_policy_v2::FlatContextPathElementV2>,
    actions: Vec<crate::flat_policy_v2::FlatScorerActionCoreV2>,
    action_refs: Vec<crate::flat_policy_v2::FlatScorerActionRefV2>,
    tensorizer: crate::native_flat_tensorizer_v4::NativeFlatTensorizerV4,
    tensor: crate::native_flat_tensorizer_v4::NativeFlatDecisionTensorV4,
}

impl FlatV4BaselineV1 {
    pub fn encode(
        &mut self,
        session: &crate::rl_session::FastActorSessionV1,
    ) -> Result<(), String> {
        let crate::rl_session::FastActorResponseV1::Decision(expected) = session.current_response()
        else {
            return Err("no current decision".into());
        };
        let decision = session
            .encode_current_flat_scoring_decision_owned_v4(
                expected,
                &mut self.encoder,
                &mut crate::flat_policy_v2::FlatScoringOwnedBuffersV2 {
                    objects: &mut self.objects,
                    relations: &mut self.relations,
                    object_subtypes: &mut self.object_subtypes,
                    ability_uses: &mut self.ability_uses,
                    goads: &mut self.goads,
                    completed_dungeons: &mut self.completed_dungeons,
                    effect_subtype_changes: &mut self.effect_subtype_changes,
                    context_path_elements: &mut self.context_path_elements,
                    actions: &mut self.actions,
                    action_refs: &mut self.action_refs,
                },
            )
            .map_err(|e| format!("{e:?}"))?;
        let view = crate::flat_policy_v4::FlatScoringDecisionViewV4::new(
            crate::flat_policy_v2::FlatScoringDecisionViewV2::new(
                &decision.globals,
                &self.objects,
                &self.relations,
                &self.object_subtypes,
                &self.ability_uses,
                &self.goads,
                &self.completed_dungeons,
                &self.effect_subtype_changes,
                &self.context_path_elements,
                &self.actions,
                &self.action_refs,
            ),
            &decision.extensions,
        );
        self.tensorizer
            .fill(view, &mut self.tensor)
            .map_err(|e| format!("{e:?}"))
    }
}

/// Each ABILITY node the encoder gives an object in any zone, as
/// `name | leaves` (the coverage listing of the sample bin).
pub fn describe_abilities_v1(state: &GameState, object: ObjectId) -> Vec<String> {
    let enc = Enc {
        s: state,
        g: Builder::new(false),
        decider: PlayerId::P0,
        can: Default::default(),
        micro: Micro::default(),
        overlay: CombatOverlay::default(),
    };
    let t = enc.template(object);
    enc.abilities(object, &t)
        .iter()
        .map(|ab| {
            let mut leaves: Vec<String> =
                ab.t.leaves
                    .iter()
                    .map(|leaf| match leaf.numeric {
                        Some(value) => format!("{}={value}", leaf.text),
                        None => leaf.text.to_string(),
                    })
                    .collect();
            if ab.t.mana_ability {
                leaves.push("ManaAbility".into());
            }
            let zone = match ab.t.zone {
                AbZone::Any => "any zone".to_string(),
                AbZone::In(z) => format!("{z:?}"),
            };
            format!(
                "{} ({:?}, {zone}) | {}",
                ab.t.name.text,
                ab.t.kind,
                leaves.join(" ; ")
            )
        })
        .collect()
}

fn decision_source(d: &Decision) -> Option<ObjectId> {
    match d {
        Decision::ChooseTargets { spell, .. }
        | Decision::ChooseCastMode { spell, .. }
        | Decision::ChooseKicker { spell, .. }
        | Decision::ChooseSpellMode { spell, .. }
        | Decision::ChooseSpellCopyPayment { spell, .. }
        | Decision::ChooseFullRangeCastXValueV59 { spell, .. }
        | Decision::ChooseVariableCastTargets { spell, .. }
        | Decision::ChooseVariableCastKicker { spell, .. } => Some(*spell),
        Decision::ChooseCostTargets { source, .. }
        | Decision::ChooseTriggerMode { source, .. }
        | Decision::ChooseEffectOption { source, .. }
        | Decision::ChooseEffectTargets { source, .. }
        | Decision::ChooseEffectBoolean { source, .. }
        | Decision::ChooseCombatDamageRange { source, .. } => Some(*source),
        Decision::ChooseSpellCopyRetarget { copy, .. } => Some(*copy),
        Decision::ChooseMadnessCast { card, .. } => Some(*card),
        Decision::ChooseAttackTarget { attacker, .. } => Some(*attacker),
        _ => None,
    }
}

// ------------------------------------------------------------------ render ---

impl XmageGraphV1 {
    /// A readable dump: the node tree from ROOT (an entity's subtree printed
    /// once), then the candidates with their actions. Needs `debug`.
    pub fn render_text(&self) -> String {
        let Some(debug) = &self.debug else {
            return "no debug names (encode with debug = true)\n".into();
        };
        let n = self.ids.len();
        let mut children: Vec<Vec<(usize, &str)>> = vec![Vec::new(); n];
        let mut has_parent = vec![false; n];
        for e in 0..self.edge_child.len() {
            let (c, p) = (self.edge_child[e] as usize, self.edge_parent[e] as usize);
            children[p].push((c, debug.edge_labels[e].as_str()));
            has_parent[c] = true;
        }
        let is_leaf = |i: usize| children[i].is_empty() && !is_type_name(&debug.node_names[i]);
        let display = |i: usize| -> String {
            let name = &debug.node_names[i];
            if is_type_name(name) {
                let own = children[i]
                    .iter()
                    .find(|(_, l)| *l == "name" || *l == "static")
                    .map(|(c, _)| debug.node_names[*c].as_str())
                    .unwrap_or("");
                format!("{name} \"{own}\" #{i}")
            } else if self.values[i] != 0 || name.contains('@') {
                format!("{name}={} ", self.values[i]).trim_end().to_string()
            } else {
                name.clone()
            }
        };
        let mut cand_of: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (a, c) in self.candidates.iter().enumerate() {
            if let CandidateV1::Node(i) = c {
                if (*i as usize) < n {
                    cand_of[*i as usize].push(a);
                }
            }
        }
        let mut out = String::new();
        let root = (0..n)
            .find(|&i| self.ids[i] == 0 && !has_parent[i])
            .unwrap_or(0);
        let mut seen = vec![false; n];
        fn walk(
            i: usize,
            depth: usize,
            out: &mut String,
            seen: &mut [bool],
            children: &[Vec<(usize, &str)>],
            display: &dyn Fn(usize) -> String,
            is_leaf: &dyn Fn(usize) -> bool,
            cand_of: &[Vec<usize>],
        ) {
            seen[i] = true;
            let mut leaves = Vec::new();
            for &(c, label) in &children[i] {
                if is_leaf(c) && label != "name" {
                    leaves.push(if label == "NONE" {
                        display(c)
                    } else {
                        format!("{label}:{}", display(c))
                    });
                }
            }
            if !leaves.is_empty() {
                let _ = writeln!(out, "{}  [{}]", "  ".repeat(depth), leaves.join(", "));
            }
            for &(c, label) in &children[i] {
                if is_leaf(c) {
                    continue;
                }
                let mark = if cand_of[c].is_empty() {
                    String::new()
                } else {
                    format!("  <== candidate {:?}", cand_of[c])
                };
                let edge = if label == "NONE" {
                    String::new()
                } else {
                    format!("-{label}-> ")
                };
                if seen[c] {
                    let _ = writeln!(
                        out,
                        "{}{edge}(see {}){mark}",
                        "  ".repeat(depth + 1),
                        display(c)
                    );
                } else {
                    let _ = writeln!(out, "{}{edge}{}{mark}", "  ".repeat(depth + 1), display(c));
                    walk(c, depth + 1, out, seen, children, display, is_leaf, cand_of);
                }
            }
        }
        let _ = writeln!(
            out,
            "ROOT #{root}  decision type {}",
            self.decision_type.name()
        );
        walk(
            root, 0, &mut out, &mut seen, &children, &display, &is_leaf, &cand_of,
        );
        let _ = writeln!(out, "\ncandidates (action order):");
        for (a, c) in self.candidates.iter().enumerate() {
            let target = match c {
                CandidateV1::Node(i) if (*i as usize) < n => display(*i as usize),
                CandidateV1::Node(_) => "MISSING NODE".into(),
                CandidateV1::UseFalse => "UseFalse (row)".into(),
                CandidateV1::UseTrue => "UseTrue (row)".into(),
            };
            let _ = writeln!(out, "  [{a}] {target}  <- {}", debug.actions[a]);
        }
        let _ = writeln!(out, "\n{} nodes, {} edges", n, self.edge_child.len());
        out
    }

    /// The arrays of one `LabeledStateWriter` record as JSON (candidates
    /// sorted by local index as the writer sorts them; use answers in `row`).
    pub fn to_record_json(&self) -> serde_json::Value {
        let mut nodes: Vec<u32> = self
            .candidates
            .iter()
            .filter_map(|c| match c {
                CandidateV1::Node(i) => Some(*i),
                _ => None,
            })
            .collect();
        nodes.sort_unstable();
        nodes.dedup();
        serde_json::json!({
            "indices": self.ids,
            "values": self.values,
            "edge_child": self.edge_child,
            "edge_parent": self.edge_parent,
            "edge_label": self.edge_label,
            "policy_node": nodes,
            "action_type": self.decision_type as i32,
        })
    }
}

fn is_type_name(name: &str) -> bool {
    matches!(
        name,
        "root" | "PLAYER" | "ZONE" | "STACK_OBJECT" | "PERMANENT" | "CARD" | "ABILITY"
    )
}

#[cfg(test)]
mod original_v1;

#[cfg(test)]
mod tests {
    use super::*;

    /// An effect purpose's leaf is its kind plus stable fields: the same for
    /// two scries that differ only in the objects and fingerprints involved.
    #[test]
    fn purpose_leaves_leave_out_object_ids_and_fingerprints() {
        use crate::effect::{EffectBooleanChoicePurpose as B, EffectTargetSelectionPurpose as P, ScrySelectionStage};
        let scry = |fingerprint: u64, len: u32| P::ScryLibrary {
            player: PlayerId::P0,
            requested_count: 2,
            original_library_len: len,
            original_prefix: Vec::new(),
            stage: ScrySelectionStage::ChooseBottomSubset,
            stage_fingerprint: fingerprint,
            canonical_path: vec![len as u16],
        };
        assert_eq!(target_purpose_text(&scry(1, 40)), "ScryLibrary:ChooseBottomSubset");
        assert_eq!(target_purpose_text(&scry(1, 40)), target_purpose_text(&scry(99, 33)));
        assert_eq!(variant_name(&B::ShuffleLibrary { player: PlayerId::P1 }), "ShuffleLibrary");
        assert_eq!(variant_name(&ScrySelectionStage::ChooseBottomSubset), "ChooseBottomSubset");
    }

    /// `vocab.feature_id` (magezero `graph-encoder-test` at `ee6876b`) on
    /// these strings: empty, under, exactly and over eight bytes, multi-byte.
    const FEATURE_IDS: [(&str, i32); 26] = [
        ("", 1614623469),
        ("a", 517053214),
        ("name", 1391785934),
        ("NONE", 1899612498),
        ("Tapped", 1358050940),
        ("Power", 1478604633),
        ("PERMANENT", 11906542),
        ("ABILITY", 1229966541),
        ("PlayerA", 1041462975),
        ("PlayerB", 1404957988),
        ("PRECOMBAT_MAIN", 148331029),
        ("{T}: Add {G}.", 1006815371),
        ("Cast Lightning Bolt", 489918496),
        ("LifeTotal", 142245513),
        ("+1/+1", 521059290),
        ("{R}", 1127171266),
        ("IsDecisionPlayer", 1947300738),
        ("exactly8", 2010832905),
        ("nine char", 1547536494),
        ("TARGET@1", 240751648),
        ("Lórien Revealed", 1452262886),
        ("Élan—vital ✓", 1543972834),
        ("日本語のカード名", 1177390744),
        (
            "menace (This creature can't be blocked except by two or more creatures.)",
            531148739,
        ),
        ("StopChoosing", 2144963772),
        ("Black Mage's Rod", 1992435194),
    ];

    #[test]
    fn xmage_graph_hash_matches_magezero_feature_id() {
        for (s, id) in FEATURE_IDS {
            assert_eq!(feature_id(s), id, "{s}");
        }
    }

    #[test]
    fn xmage_graph_java_uuid_helpers() {
        assert_eq!(java_string_hash("Pass"), 2480177);
        assert_eq!(java_string_hash("stop choosing flag"), -1358093478);
        assert_eq!(java_string_hash("日本"), 835047);
        let pass = pass_ability_id();
        assert_eq!(pass.java_string(), "00000000-0000-0000-0000-00000025d831");
        assert_eq!(
            stop_choosing_id().java_string(),
            "00000000-0000-0000-ffff-ffffaf0d235a"
        );
        // UUID.compareTo is signed: a negative most-significant long sorts first.
        let neg = JavaUuid { msb: -1, lsb: 0 };
        assert!(
            neg < pass
                && pass
                    < JavaUuid {
                        msb: 1,
                        lsb: i64::MIN
                    }
        );
    }

    /// Zero tallies are absent from the wire, so earlier snapshots keep their bytes.
    #[test]
    fn xmage_graph_turn_tallies_absent_while_zero() {
        let session = crate::rl_session::FastActorSessionV1::reset(1, 2, 8);
        let mut player = session.game_state().players[0].clone();
        assert!(!serde_json::to_string(&player)
            .unwrap()
            .contains("turn_tallies_v1"));
        player.turn_tallies_v1.note_life(2, -1);
        assert_eq!(player.turn_tallies_v1.life_gained, 2);
        assert_eq!(player.turn_tallies_v1.life_lost, 0);
        assert!(serde_json::to_string(&player)
            .unwrap()
            .contains("turn_tallies_v1"));
    }

    /// Random games between runtime decks: every decision encodes, every
    /// candidate is a node of its graph (or a use answer), the graph has
    /// MageZero's root and both players.
    #[test]
    fn xmage_graph_random_games_encode_every_decision() {
        use crate::rl_session::{FastActorResponseV1, FastActorSessionV1};
        let mut seed = 0x5eed_u64;
        let mut seen_types = std::collections::BTreeSet::new();
        for (game, decks) in [["Elves", "Rally"], ["Faeries", "Burn"], ["CawGates", "Spy"]]
            .into_iter()
            .enumerate()
        {
            let mut session =
                FastActorSessionV1::reset_with_decks_and_limits_flat_action_v2_environment_v2(
                    game as u64 + 1,
                    game as u64 + 11,
                    400,
                    40_000,
                    decks.map(String::from),
                )
                .unwrap();
            let mut steps = 0;
            while let FastActorResponseV1::Decision(d) = session.current_response() {
                let g = session.xmage_graph_v1(true).unwrap();
                let n = g.ids.len();
                assert_eq!(g.candidates.len(), d.legal_action_count as usize);
                assert_eq!(g.ids.iter().filter(|&&id| id == 0).count(), 1, "one root");
                let names = &g.debug.as_ref().unwrap().node_names;
                assert!(
                    names.iter().any(|s| s == "PlayerA") && names.iter().any(|s| s == "PlayerB")
                );
                assert!(g
                    .edge_child
                    .iter()
                    .chain(&g.edge_parent)
                    .all(|&i| (i as usize) < n));
                for c in &g.candidates {
                    match c {
                        CandidateV1::Node(i) => assert!((*i as usize) < n),
                        _ => assert_eq!(g.decision_type, DecisionTypeV1::ChooseUse),
                    }
                }
                seen_types.insert(g.decision_type as i32);
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let pick = ((seed >> 33) % u64::from(d.legal_action_count)) as u32;
                session.step(d.episode_id, d.step, pick).unwrap();
                steps += 1;
                if steps > 1500 {
                    break;
                }
            }
        }
        assert!(
            seen_types.contains(&0) && seen_types.contains(&3),
            "{seen_types:?}"
        );
    }

    fn assert_same_as_original(
        g: &XmageGraphV1,
        o: &super::original_v1::XmageGraphV1,
        decision: usize,
    ) {
        use super::original_v1::CandidateV1 as Old;
        assert_eq!(g.ids, o.ids, "ids, decision {decision}");
        assert_eq!(g.values, o.values, "values, decision {decision}");
        assert_eq!(
            g.edge_child, o.edge_child,
            "edge_child, decision {decision}"
        );
        assert_eq!(
            g.edge_parent, o.edge_parent,
            "edge_parent, decision {decision}"
        );
        assert_eq!(
            g.edge_label, o.edge_label,
            "edge_label, decision {decision}"
        );
        assert_eq!(
            g.decision_type as i32, o.decision_type as i32,
            "type, decision {decision}"
        );
        let old: Vec<CandidateV1> = o
            .candidates
            .iter()
            .map(|c| match c {
                Old::Node(i) => CandidateV1::Node(*i),
                Old::UseFalse => CandidateV1::UseFalse,
                Old::UseTrue => CandidateV1::UseTrue,
            })
            .collect();
        assert_eq!(g.candidates, old, "candidates, decision {decision}");
        let (d, od) = (g.debug.as_ref().unwrap(), o.debug.as_ref().unwrap());
        assert_eq!(d.node_names, od.node_names, "names, decision {decision}");
        assert_eq!(d.edge_labels, od.edge_labels, "labels, decision {decision}");
        assert_eq!(d.actions, od.actions, "actions, decision {decision}");
    }

    /// Every decision of seeded random games (XMage combat) encodes exactly
    /// as the original string-building encoder (`original_v1`) encodes it,
    /// and the cached per-definition templates give exactly what templates
    /// rebuilt from the card definitions give.
    #[test]
    fn xmage_graph_cached_encoder_matches_the_original() {
        use crate::rl_session::{FastActorResponseV1, FastActorSessionV1};
        let mut seed = 0x7e57_u64;
        let mut decisions = 0;
        for (game, decks) in [
            ["Spy", "Rally"],
            ["Terror", "Elves"],
            ["Faeries", "Wildfire"],
        ]
        .into_iter()
        .enumerate()
        {
            let mut session =
                FastActorSessionV1::reset_with_decks_and_limits_flat_action_v2_environment_v2(
                    game as u64 + 1,
                    game as u64 + 201,
                    400,
                    40_000,
                    decks.map(String::from),
                )
                .unwrap();
            session
                .set_combat_decisions_v1(crate::policy_surface_v5::CombatDecisionsV1::Xmage)
                .unwrap();
            while let FastActorResponseV1::Decision(d) = session.current_response() {
                let cached = session.xmage_graph_v1(true).unwrap();
                let (state, surface, actor, decision, candidates) =
                    session.xmage_graph_inputs_for_test_v1();
                let original = super::original_v1::encode_decision_v1(
                    state, surface, actor, decision, candidates, true,
                );
                assert_same_as_original(&cached, &original, decisions);
                TEMPLATE_CACHE.with(|on| on.set(false));
                let rebuilt = session.xmage_graph_v1(true).unwrap();
                TEMPLATE_CACHE.with(|on| on.set(true));
                assert_eq!(cached, rebuilt, "decision {decisions}");
                assert_eq!(session.xmage_graph_v1(false).unwrap().ids, cached.ids);
                decisions += 1;
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let pick = ((seed >> 33) % u64::from(d.legal_action_count)) as u32;
                session.step(d.episode_id, d.step, pick).unwrap();
                if decisions > 2000 {
                    break;
                }
            }
        }
        assert!(decisions > 300, "{decisions}");
    }
}
