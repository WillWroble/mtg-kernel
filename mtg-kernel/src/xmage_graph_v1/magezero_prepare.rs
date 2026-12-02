//! MageZero's preprocessing of one state (`dataset.py` of `WillWroble/magezero`
//! at `ee6876b`), as the GPU server's `entity_net.prepare` runs it:
//! `node_types`, `H5Graphs.hide_opponent_hand`, then
//! `flatten_zones(mode="entities")`, the candidates following their nodes.
//! Every step is the Python's, mask for mask: nodes keep their order, and the
//! edges come out in the order the Python concatenates them, so `NetGraph`
//! receives the same arrays from either side
//! (`scripts/xmage_graph_prepare_parity_v1.py` checks it).

use super::{feature_id, NodeType};
use std::sync::LazyLock;

/// `model.NodeType` values.
const ROOT: i8 = 0;
const PLAYER: i8 = 1;
const ZONE: i8 = 2;
const STACK_OBJECT: i8 = 3;
const PERMANENT: i8 = 4;
const CARD: i8 = 5;
const ABILITY: i8 = 6;
const LEAF: i8 = 7;

/// The ids `dataset.py` compares against.
struct Ids {
    types: [(i32, i8); 6],
    name: i32,
    none: i32,
    zone: i32,
    owner: i32,
    is_decision_player: i32,
    hand: i32,
    exile: i32,
    /// `FLAT_ZONES`
    flat_zones: [i32; 4],
}

static IDS: LazyLock<Ids> = LazyLock::new(|| Ids {
    types: [
        (NodeType::Player.feat().id, PLAYER),
        (NodeType::Zone.feat().id, ZONE),
        (NodeType::StackObject.feat().id, STACK_OBJECT),
        (NodeType::Permanent.feat().id, PERMANENT),
        (NodeType::Card.feat().id, CARD),
        (NodeType::Ability.feat().id, ABILITY),
    ],
    name: feature_id("name"),
    none: feature_id("NONE"),
    zone: feature_id("zone"),
    owner: feature_id("owner"),
    is_decision_player: feature_id("IsDecisionPlayer"),
    hand: feature_id("Hand"),
    exile: feature_id("Exile"),
    flat_zones: ["Battlefield", "Hand", "Graveyard", "CommandZone"].map(feature_id),
});

/// One state as `NetGraph` takes it after MageZero's preprocessing: local
/// edge indices, and the candidates as indices of the kept nodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedGraphV1 {
    pub ids: Vec<i32>,
    pub values: Vec<i32>,
    pub node_type: Vec<i8>,
    pub edge_child: Vec<i32>,
    pub edge_parent: Vec<i32>,
    pub edge_label: Vec<i32>,
    pub candidates: Vec<i32>,
}

/// `dataset.node_types` of one id: the root's id is 0, a typed node's the
/// hash of its type name, every other node is a leaf.
fn node_type(id: i32) -> i8 {
    if id == 0 {
        return ROOT;
    }
    IDS.types
        .iter()
        .find(|&&(type_id, _)| type_id == id)
        .map_or(LEAF, |&(_, t)| t)
}

/// Each node's new index once `keep` is applied (`np.cumsum(keep) - 1`).
fn local(keep: &[bool]) -> Vec<usize> {
    keep.iter()
        .scan(0usize, |kept, &k| {
            *kept += usize::from(k);
            Some(kept.wrapping_sub(1))
        })
        .collect()
}

/// The elements of `x` that `keep` marks.
fn kept<T: Copy>(x: &[T], keep: &[bool]) -> Vec<T> {
    x.iter()
        .zip(keep)
        .filter(|(_, &k)| k)
        .map(|(&x, _)| x)
        .collect()
}

/// An edge: (child, parent, label).
type Edge = (usize, usize, i32);

/// MageZero's preprocessing of one raw state (`LabeledStateWriter`'s
/// arrays, `candidates` the policy's candidate nodes).
pub fn prepare_v1(
    ids: &[i32],
    values: &[i32],
    edge_child: &[i32],
    edge_parent: &[i32],
    edge_label: &[i32],
    candidates: &[i32],
) -> Result<PreparedGraphV1, String> {
    let n = ids.len();
    if values.len() != n || edge_parent.len() != edge_child.len() || edge_label.len() != edge_child.len() {
        return Err("an x-graph's arrays differ in length".into());
    }
    let index = |i: i32| {
        usize::try_from(i)
            .ok()
            .filter(|&i| i < n)
            .ok_or("an x-graph index is not one of its nodes")
    };
    let edges = edge_child
        .iter()
        .zip(edge_parent)
        .zip(edge_label)
        .map(|((&c, &p), &l)| Ok((index(c)?, index(p)?, l)))
        .collect::<Result<Vec<Edge>, &str>>()?;
    let candidates = candidates
        .iter()
        .map(|&c| index(c))
        .collect::<Result<Vec<_>, _>>()?;
    let t: Vec<i8> = ids.iter().map(|&id| node_type(id)).collect();
    let (ids, values, t, edges, candidates) =
        hide_opponent_hand(ids, values, &t, &edges, &candidates);
    flatten_entities(&ids, &values, &t, &edges, &candidates)
}

type Graph = (Vec<i32>, Vec<i32>, Vec<i8>, Vec<Edge>, Vec<usize>);

/// `H5Graphs.hide_opponent_hand`: the cards of the hand of the player
/// without IsDecisionPlayer are cut from it, and every node then
/// unreachable from the root goes; candidates always stay.
fn hide_opponent_hand(
    ids: &[i32],
    values: &[i32],
    t: &[i8],
    edges: &[Edge],
    candidates: &[usize],
) -> Graph {
    let n = ids.len();
    let mut decider = vec![false; n];
    let mut hand = vec![false; n];
    for &(c, p, _) in edges {
        decider[p] |= ids[c] == IDS.is_decision_player;
        hand[p] |= ids[c] == IDS.hand && t[p] == ZONE;
    }
    let mut hidden = vec![false; n];
    for &(c, p, _) in edges {
        hidden[c] |= hand[c] && t[p] == PLAYER && !decider[p];
    }
    let mut keep: Vec<bool> = t.iter().map(|&t| t == ROOT).collect();
    for &c in candidates {
        keep[c] = true;
    }
    let open: Vec<bool> = edges
        .iter()
        .map(|&(c, p, _)| !(hidden[p] && t[c] == CARD))
        .collect();
    loop {
        let mut grew = false;
        for (&(c, p, _), &open) in edges.iter().zip(&open) {
            if open && keep[p] && !keep[c] {
                keep[c] = true;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    let at = local(&keep);
    let edges = edges
        .iter()
        .zip(&open)
        .filter(|&(&(_, p, _), &open)| open && keep[p])
        .map(|(&(c, p, l), _)| (at[c], at[p], l))
        .collect();
    (
        kept(ids, &keep),
        kept(values, &keep),
        kept(t, &keep),
        edges,
        candidates.iter().map(|&c| at[c]).collect(),
    )
}

/// `dataset.flatten_zones` with mode "entities" on one state.
fn flatten_entities(
    ids: &[i32],
    values: &[i32],
    t: &[i8],
    edges: &[Edge],
    candidates: &[usize],
) -> Result<PreparedGraphV1, String> {
    let n = ids.len();
    let id = &*IDS;
    // Each player's own zones go: what a zone held hangs from its PLAYER, a
    // card or permanent gets the zone's name leaf as a child.
    let named = |&(c, _, l): &Edge| t[c] == LEAF && l == id.name;
    let mut zone = vec![false; n];
    for e @ &(c, p, _) in edges {
        zone[p] |= named(e) && t[p] == ZONE && id.flat_zones.contains(&ids[c]);
    }
    let mut owner = vec![None; n];
    for &(c, p, _) in edges {
        if zone[c] && t[p] == PLAYER {
            owner[c] = Some(p);
        }
    }
    for (zone, owner) in zone.iter_mut().zip(&owner) {
        *zone &= owner.is_some();
    }
    let mut zone_name = vec![None; n];
    for e @ &(c, p, _) in edges {
        if zone[p] && named(e) {
            zone_name[p] = Some(c);
        }
    }
    let mut flat: Vec<Edge> = edges
        .iter()
        .filter(|&e @ &(c, p, _)| !(zone[p] && named(e)) && !zone[c])
        .map(|&(c, p, l)| {
            (
                c,
                if zone[p] {
                    owner[p].expect("a flattened zone's owner")
                } else {
                    p
                },
                l,
            )
        })
        .collect();
    flat.extend(edges.iter().filter_map(|&(c, p, _)| match zone_name[p] {
        Some(name) if zone[p] && t[c] != LEAF => Some((name, c, id.zone)),
        _ => None,
    }));

    // "entities": containment edges between internal nodes are cut except a
    // card's, permanent's or stack object's own abilities; the deciding
    // player's IsDecisionPlayer leaf becomes a child of what it held (label
    // "owner"), a card in exile gets the Exile zone's name leaf (label "zone").
    let mut dec_leaf = vec![None; n];
    let mut exile = vec![None; n];
    for &(c, p, l) in &flat {
        if ids[c] == id.is_decision_player {
            dec_leaf[p] = Some(c);
        }
        if t[p] == ZONE && l == id.name && ids[c] == id.exile {
            exile[p] = Some(c);
        }
    }
    let contain = |l: i32| l == id.none;
    let piles: Vec<(usize, usize)> = flat
        .iter()
        .filter_map(|&(c, p, l)| {
            exile[p]
                .filter(|_| contain(l) && t[c] == ZONE)
                .map(|name| (c, name))
        })
        .collect();
    for (pile, name) in piles {
        exile[pile] = Some(name);
    }
    let held = |&(c, p, l): &Edge| t[p] == PLAYER && t[c] != LEAF && contain(l);
    let own =
        |&(c, p, _): &Edge| t[c] == ABILITY && matches!(t[p], CARD | PERMANENT | STACK_OBJECT);
    let cut = |e @ &(c, _, l): &Edge| t[c] != LEAF && contain(l) && !own(e);
    let mut out: Vec<Edge> = flat.iter().filter(|e| !cut(e)).copied().collect();
    out.extend(flat.iter().filter_map(|e @ &(c, p, _)| {
        dec_leaf[p]
            .filter(|_| held(e))
            .map(|leaf| (leaf, c, id.owner))
    }));
    out.extend(flat.iter().filter_map(|&(c, p, l)| {
        exile[p]
            .filter(|_| contain(l) && t[c] == CARD)
            .map(|name| (name, c, id.zone))
    }));

    let keep: Vec<bool> = zone.iter().map(|&z| !z).collect();
    if candidates.iter().any(|&c| !keep[c]) {
        return Err("a policy candidate was flattened away".into());
    }
    let at = local(&keep);
    let index = |i: usize| at[i] as i32;
    Ok(PreparedGraphV1 {
        ids: kept(ids, &keep),
        values: kept(values, &keep),
        node_type: kept(t, &keep),
        edge_child: out.iter().map(|&(c, _, _)| index(c)).collect(),
        edge_parent: out.iter().map(|&(_, p, _)| index(p)).collect(),
        edge_label: out.iter().map(|&(_, _, l)| l).collect(),
        candidates: candidates.iter().map(|&c| index(c)).collect(),
    })
}
