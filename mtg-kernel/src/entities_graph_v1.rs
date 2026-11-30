//! The FlatV4 decision tensor as MageZero's entities graph
//! ([`crate::entities_net_v1`]), with leaves taken from the tensor's own
//! features, so the entities net sees what net-8 sees.
//!
//! - **Objects**: a PERMANENT (battlefield), STACK_OBJECT (stack) or CARD
//!   (any other zone) node. Each nonzero feature column is a leaf (row =
//!   column, value = feature), and the card id is its name leaf.
//! - **Actions**: one ABILITY node per legal action, the policy's candidate.
//!   It hangs from its source object (containment, as XMage's abilities hang
//!   from their card), or from the deciding player when it has none (as
//!   XMage's Pass). Its nonzero explicit feature columns are its leaves; its
//!   other references (targets, attackers, blockers, ...) are pointer edges
//!   to their objects, labelled by role. The action digest is left out.
//! - **Players**: the deciding player (with the `IsDecisionPlayer` leaf) and
//!   the opponent, each with its block of state columns as leaves.
//! - **ROOT**: the remaining state columns (phase, active and priority
//!   player, combat, engine and surface stages). The state digest is left out.
//! - **Relations** between objects are pointer edges from source to target,
//!   labelled by role.

use crate::entities_net_v1::{
    ConfigV1, EntityGraphV1, ABILITY, CARD, EDGE_NAME, EDGE_NONE, LEAF, PERMANENT, PLAYER, ROOT,
    STACK_OBJECT,
};
use crate::native_flat_tensorizer_v2::{
    NativeFlatDecisionTensorV2, NATIVE_FLAT_ACTION_EXPLICIT_FEATURE_DIM_V2 as ACTION_DIM,
    NATIVE_FLAT_ACTION_FEATURE_DIM_V2 as ACTION_ROW, NATIVE_FLAT_ACTION_REF_FEATURE_DIM_V2 as REF_DIM,
    NATIVE_FLAT_EDGE_FEATURE_DIM_V2 as EDGE_DIM, NATIVE_FLAT_OBJECT_FEATURE_DIM_V2 as OBJECT_DIM,
};

/// State head layout (`encode_state_head_reusing_v2`): phase and the three
/// relative players, two 20-wide player blocks (self, then opponent), then
/// the globals up to the 96-wide digest.
const PLAYER_START: usize = 21;
const PLAYER_WIDTH: usize = 20;
const STATE_HEAD: usize = 123;
const ZONE_START: usize = 6;
const ZONE_BATTLEFIELD: usize = 2;
const ZONE_STACK: usize = 4;
const RELATION_ROLES: usize = 14;
const REF_ROLES: usize = 10;
const REF_SOURCE: usize = 0;

const OBJECT_ROW: usize = 0;
const ACTION_LEAF_ROW: usize = OBJECT_ROW + OBJECT_DIM;
const PLAYER_ROW: usize = ACTION_LEAF_ROW + ACTION_DIM;
const ROOT_ROW: usize = PLAYER_ROW + PLAYER_WIDTH;
pub const DECISION_ROW: usize = ROOT_ROW + STATE_HEAD - 2 * PLAYER_WIDTH;
const CARD_ROW: usize = DECISION_ROW + 1;
/// Card ids at or above this share row 0's card leaf.
pub const CARD_VOCAB: usize = 4096;
pub const LEAF_VOCAB: usize = CARD_ROW + CARD_VOCAB;

const RELATION_LABEL: u16 = 2;
const REF_LABEL: u16 = RELATION_LABEL + RELATION_ROLES as u16;
pub const EDGE_VOCAB: usize = REF_LABEL as usize + REF_ROLES;

/// The P2-1 recipe over this vocabulary.
pub fn p2_config_v1() -> ConfigV1 {
    ConfigV1::p2_v1(LEAF_VOCAB, EDGE_VOCAB, DECISION_ROW)
}

/// [`p2_config_v1`] without leaf dropout and with capped policy logits
/// (`ConfigV1::p2_capped_v1`).
pub fn p2_capped_config_v1() -> ConfigV1 {
    ConfigV1::p2_capped_v1(LEAF_VOCAB, EDGE_VOCAB, DECISION_ROW)
}

/// A recipe by name: `p2` or `p2-capped`.
pub fn recipe_config_v1(name: &str) -> Result<ConfigV1, String> {
    match name {
        "p2" => Ok(p2_config_v1()),
        "p2-capped" => Ok(p2_capped_config_v1()),
        other => Err(format!("unknown entities recipe {other:?} (p2 or p2-capped)")),
    }
}

fn argmax(row: &[f32]) -> usize {
    (0..row.len()).fold(0, |best, i| if row[i] > row[best] { i } else { best })
}

struct Builder(EntityGraphV1);

impl Builder {
    fn node(&mut self, kind: u8) -> u32 {
        let g = &mut self.0;
        g.node_type.push(kind);
        g.leaf_row.push(0);
        g.leaf_value.push(0.0);
        (g.node_type.len() - 1) as u32
    }

    fn leaf(&mut self, parent: u32, row: usize, value: f32, label: u16) {
        let leaf = self.node(LEAF);
        let g = &mut self.0;
        g.leaf_row[leaf as usize] = row as u32;
        g.leaf_value[leaf as usize] = value;
        g.edges.push((leaf, parent, label));
    }

    /// One leaf per nonzero column.
    fn leaves(&mut self, parent: u32, first_row: usize, columns: &[f32]) {
        for (c, &v) in columns.iter().enumerate() {
            if v != 0.0 {
                self.leaf(parent, first_row + c, v, EDGE_NONE);
            }
        }
    }
}

pub(crate) fn graph_of_tensor_v1(t: &NativeFlatDecisionTensorV2) -> Result<EntityGraphV1, String> {
    let objects = t.object_card_ids.len();
    let actions = t.action_features.len() / ACTION_ROW;
    if t.state.len() < STATE_HEAD || t.object_features.len() != objects * OBJECT_DIM || actions == 0 {
        return Err("entities graph: malformed decision tensor".into());
    }
    let mut b = Builder(EntityGraphV1::default());

    let root = b.node(ROOT);
    b.leaves(root, ROOT_ROW, &t.state[..PLAYER_START]);
    let after = PLAYER_START + 2 * PLAYER_WIDTH;
    b.leaves(root, ROOT_ROW + PLAYER_START, &t.state[after..STATE_HEAD]);
    let players = [b.node(PLAYER), b.node(PLAYER)];
    for (k, &p) in players.iter().enumerate() {
        let start = PLAYER_START + k * PLAYER_WIDTH;
        b.leaves(p, PLAYER_ROW, &t.state[start..start + PLAYER_WIDTH]);
    }
    b.leaf(players[0], DECISION_ROW, 0.0, EDGE_NONE);

    let object_nodes: Vec<u32> = (0..objects)
        .map(|i| {
            let row = &t.object_features[i * OBJECT_DIM..(i + 1) * OBJECT_DIM];
            let kind = match argmax(&row[ZONE_START..ZONE_START + 7]) {
                ZONE_BATTLEFIELD => PERMANENT,
                ZONE_STACK => STACK_OBJECT,
                _ => CARD,
            };
            let node = b.node(kind);
            b.leaves(node, OBJECT_ROW, row);
            let card = t.object_card_ids[i];
            if card > 0 {
                let card = if (card as usize) < CARD_VOCAB { card as usize } else { 0 };
                b.leaf(node, CARD_ROW + card, 0.0, EDGE_NAME);
            }
            node
        })
        .collect();

    for k in 0..t.edge_source_indices.len() {
        let (s, d) = (t.edge_source_indices[k] as usize, t.edge_target_indices[k] as usize);
        if s >= objects || d >= objects {
            return Err("entities graph: edge out of range".into());
        }
        let role = argmax(&t.edge_features[k * EDGE_DIM..k * EDGE_DIM + RELATION_ROLES]);
        b.0.edges.push((object_nodes[d], object_nodes[s], RELATION_LABEL + role as u16));
    }

    let action_nodes: Vec<u32> = (0..actions)
        .map(|a| {
            let node = b.node(ABILITY);
            b.leaves(node, ACTION_LEAF_ROW, &t.action_features[a * ACTION_ROW..a * ACTION_ROW + ACTION_DIM]);
            node
        })
        .collect();
    let mut sourced = vec![false; actions];
    for k in 0..t.action_ref_action_indices.len() {
        let (a, o) = (t.action_ref_action_indices[k] as usize, t.action_ref_node_indices[k] as usize);
        if a >= actions || o >= objects {
            return Err("entities graph: action reference out of range".into());
        }
        let role = argmax(&t.action_ref_features[k * REF_DIM..k * REF_DIM + REF_ROLES]);
        if role == REF_SOURCE && !sourced[a] {
            sourced[a] = true;
            b.0.edges.push((action_nodes[a], object_nodes[o], EDGE_NONE));
        } else {
            b.0.edges.push((object_nodes[o], action_nodes[a], REF_LABEL + role as u16));
        }
    }
    for a in (0..actions).filter(|&a| !sourced[a]) {
        b.0.edges.push((action_nodes[a], players[0], EDGE_NONE));
    }
    b.0.candidates = action_nodes;
    Ok(b.0)
}
