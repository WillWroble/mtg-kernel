//! FlatV8 (`native_flat_tensorizer_v8.rs`) on real sessions: every FlatV8
//! tensor is the FlatV7 tensor with the include column appended, the include
//! bit is set exactly on the `include: true` rows of inclusion decisions, the
//! pairing relation has one row per pending block of the observation, and
//! the converted net (every new coordinate +0) scores every decision, London
//! pregame and blocker declarations with pending pairs included, exactly as
//! FlatV7. Also the Rust and Python blocker parity fixture.

use super::*;
use crate::native_flat_tensorizer_v2::NativeFlatDecisionTensorV2;
use crate::rl::ActionSemanticV1;
use crate::runtime_decks::runtime_deck_by_id;
use crate::sideboard_play_policy_v1::FrozenPlayPolicyV1;
use PauperMulliganModeV1::Learned;

const SEED: u64 = 0x5eed_0008;
const V7_WIDTH: usize = 195;
const V8_WIDTH: usize = 196;

fn session_v1(london: bool, starting: PlayerId, decks: [&str; 2]) -> FastActorSessionV1 {
    let card_ids = decks.map(|id| runtime_deck_by_id(id).unwrap().card_ids.to_vec());
    let labels = decks.map(str::to_owned);
    if london {
        FastActorSessionV1::reset_pauper_london_v1(
            7,
            SEED,
            4096,
            4096 * 128,
            labels,
            card_ids,
            starting,
            [Learned, Learned],
        )
        .unwrap()
    } else {
        FastActorSessionV1::reset_with_explicit_decks_and_limits_flat_action_v3_environment_v2_with_starting_player_v1(
            7, SEED, 4096, 4096 * 128, labels, card_ids, starting,
        )
        .unwrap()
    }
}

fn v8_policy() -> FrozenPlayPolicyV1 {
    FrozenPlayPolicyV1::training_fixture_v4()
        .into_flat_v8_v1()
        .unwrap()
}

fn v7_policy() -> FrozenPlayPolicyV1 {
    FrozenPlayPolicyV1::training_fixture_v4()
        .into_flat_v7_transfer_v1()
        .unwrap()
}

/// The pending blocks the observation shows: accumulated pairs, then the
/// current attacker's selected blockers at a blocker-inclusion decision.
fn observed_pending_blocks_v1(observation: &serde_json::Value) -> usize {
    let projection = &observation["projection"];
    let accumulated = projection["surface_context"]["private_blockers"]["accumulated"]
        .as_array()
        .map_or(0, Vec::len);
    let selection = &projection["policy_surface_context"]["private_combat_selection"];
    let selected = if selection["attacker"].is_null() {
        0
    } else {
        selection["selected"].as_array().map_or(0, Vec::len)
    };
    accumulated + selected
}

struct ScoredV1 {
    tensor: NativeFlatDecisionTensorV2,
    pairs: Vec<i64>,
    logits: Vec<u32>,
    value: u32,
}

fn score_v8(policy: &mut FrozenPlayPolicyV1, session: &FastActorSessionV1) -> ScoredV1 {
    let scores = policy.score_fast_session_v1(session).unwrap();
    ScoredV1 {
        tensor: policy
            .last_scored_training_tensor_v4()
            .unwrap()
            .common
            .clone(),
        pairs: policy.last_scored_pairing_v8().unwrap().to_vec(),
        logits: scores.logits.iter().map(|x| x.to_bits()).collect(),
        value: scores.value.to_bits(),
    }
}

/// Plays a session to its end, checking each decision: every attacker is
/// included, and every other decision, blocks among them, is the sampled
/// choice of a third (FlatV8) policy, so blocks spread over attackers and
/// accumulate. Returns (decisions, include rows, decisions with a pairing
/// relation).
fn check_game_v1(
    mut session: FastActorSessionV1,
    cases: &mut Vec<serde_json::Value>,
) -> (usize, usize, usize) {
    let mut v7 = v7_policy();
    let mut v8 = v8_policy();
    let mut chooser = v8_policy();
    chooser.reset_sampling_v1([SEED, SEED + 1]);
    let (mut decisions, mut include_rows, mut pairing_decisions) = (0, 0, 0);
    for _ in 0..4000 {
        let FastActorResponseV1::Decision(d) = session.current_response() else {
            break;
        };
        let old = v7.score_fast_session_v1(&session).unwrap();
        let old_tensor = v7.last_scored_training_tensor_v4().unwrap().common.clone();
        let new = score_v8(&mut v8, &session);
        // Function preservation: the converted net scores FlatV8 as FlatV7.
        assert_eq!(
            old.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            new.logits
        );
        assert_eq!(old.value.to_bits(), new.value);
        // Every tensor but the action rows is V7's; each row is V7's plus
        // the include bit.
        let semantics = session.diagnostic_current_action_semantics().unwrap();
        let mut stripped = new.tensor.clone();
        stripped.action_features = new
            .tensor
            .action_features
            .chunks_exact(V8_WIDTH)
            .flat_map(|row| row[..V7_WIDTH].iter().copied())
            .collect();
        assert_eq!(stripped, old_tensor);
        for (row, semantic) in new
            .tensor
            .action_features
            .chunks_exact(V8_WIDTH)
            .zip(&semantics)
        {
            let include = matches!(
                semantic,
                ActionSemanticV1::ChooseAttackerInclusion { include: true, .. }
                    | ActionSemanticV1::ChooseBlockerInclusion { include: true, .. }
            );
            assert_eq!(row[V7_WIDTH], f32::from(u8::from(include)));
            include_rows += usize::from(include);
        }
        // One pairing row per pending block, of two distinct object nodes.
        let (observation, _) = session.diagnostic_current_decision_input_v4(d).unwrap();
        let observation_json = serde_json::to_value(&observation).unwrap();
        assert_eq!(
            new.pairs.len() / 2,
            observed_pending_blocks_v1(&observation_json)
        );
        let objects = new.tensor.object_card_ids.len() as i64;
        for pair in new.pairs.chunks_exact(2) {
            assert!(pair[0] != pair[1] && pair.iter().all(|&node| (0..objects).contains(&node)));
        }
        if !new.pairs.is_empty() {
            pairing_decisions += 1;
            // Up to two fixture cases of each kind: a block for an earlier
            // attacker of the declaration, a gang block, a single block.
            let kind = if observation_json["projection"]["surface_context"]["private_blockers"]
                ["accumulated"]
                .as_array()
                .is_some_and(|pairs| !pairs.is_empty())
            {
                "accumulated"
            } else if new.pairs.len() > 2 {
                "multiple"
            } else {
                "single"
            };
            let same_kind = cases.iter().filter(|case| case["kind"] == kind).count();
            // Known hand cards are left out: the FlatV4 Python reference
            // encodes them in observation order and the Rust tensorizer in
            // canonical order (`canonical_known_hand_cards`), a FlatV4
            // difference outside FlatV8.
            let no_known_hands =
                observation_json["known_hand_cards"]
                    .as_array()
                    .is_some_and(|seats| {
                        seats
                            .iter()
                            .all(|cards| cards.as_array().is_some_and(Vec::is_empty))
                    });
            if no_known_hands && same_kind < 2 {
                let mut case = parity_case_v1(&session, d, &new);
                case["kind"] = serde_json::json!(kind);
                cases.push(case);
            }
        }
        decisions += 1;
        let include = semantics.iter().position(|semantic| {
            matches!(
                semantic,
                ActionSemanticV1::ChooseAttackerInclusion { include: true, .. }
            )
        });
        let selected = match include {
            Some(index) => index as u32,
            None => chooser.select_with_training_tensor_v4(&session).unwrap().0,
        };
        session.step(d.episode_id, d.step, selected).unwrap();
    }
    (decisions, include_rows, pairing_decisions)
}

/// The actor-visible observation, the menu and the Rust FlatV8 tensors of
/// the current decision, for the Python parity test.
fn parity_case_v1(
    session: &FastActorSessionV1,
    d: FastActorDecisionV1,
    scored: &ScoredV1,
) -> serde_json::Value {
    let (mut observation, semantics) = session.diagnostic_current_decision_input_v4(d).unwrap();
    observation.visible_projection_hash = 0;
    let actions: Vec<_> = semantics
        .iter()
        .enumerate()
        .map(|(index, semantic)| {
            serde_json::json!({
                "schema_version": 5,
                "selected_index": index,
                "stable_id": format!("legal-action-v5:v8-fixture-{index}"),
                "display_text": null,
                "semantic": semantic,
            })
        })
        .collect();
    let t = &scored.tensor;
    serde_json::json!({
        "observation": observation,
        "legal_actions": actions,
        "tensor": {
            "state": t.state,
            "object_features": t.object_features,
            "object_card_ids": t.object_card_ids,
            "object_groups": t.object_groups,
            "object_node_ids": t.object_node_ids,
            "edge_features": t.edge_features,
            "edge_source_indices": t.edge_source_indices,
            "edge_target_indices": t.edge_target_indices,
            "action_features": t.action_features,
            "action_ref_features": t.action_ref_features,
            "action_ref_card_ids": t.action_ref_card_ids,
            "action_ref_action_indices": t.action_ref_action_indices,
            "action_ref_node_indices": t.action_ref_node_indices,
            "pairing_node_indices": scored.pairs,
        },
    })
}

/// FlatV8 on real games, with and without London: tensors, include bits,
/// pairing rows and function preservation at every decision, with blocker
/// declarations that have pending pairs among them. The blocker parity
/// fixture shared with `python/tests/test_features_v11.py` holds the first
/// pairing decisions; `MTG_KERNEL_WRITE_FLAT_V8_FIXTURE=1` rewrites it,
/// otherwise it must match byte for byte.
#[test]
fn flat_v8_tensors_include_bits_and_pairs_match_the_sessions() {
    let mut cases = Vec::new();
    let mut totals = (0, 0, 0);
    for (london, starting, decks) in [
        (false, PlayerId::P0, ["Elves", "Affinity"]),
        (false, PlayerId::P1, ["Elves", "Elves"]),
        (false, PlayerId::P0, ["CawGates", "Rally"]),
        (false, PlayerId::P1, ["Rally", "Elves"]),
        (false, PlayerId::P0, ["Affinity", "Faeries"]),
        (false, PlayerId::P1, ["Elves", "CawGates"]),
        (false, PlayerId::P0, ["Rally", "Rally"]),
        (false, PlayerId::P1, ["Affinity", "Elves"]),
        (false, PlayerId::P0, ["Faeries", "Elves"]),
        (false, PlayerId::P1, ["CawGates", "CawGates"]),
        (false, PlayerId::P0, ["Terror", "Rally"]),
        (false, PlayerId::P1, ["Elves", "Rally"]),
        (false, PlayerId::P0, ["Affinity", "Affinity"]),
        (false, PlayerId::P1, ["Rally", "CawGates"]),
        (false, PlayerId::P0, ["Elves", "Terror"]),
        (true, PlayerId::P0, ["Burn", "Elves"]),
    ] {
        let (decisions, include_rows, pairing) =
            check_game_v1(session_v1(london, starting, decks), &mut cases);
        totals = (
            totals.0 + decisions,
            totals.1 + include_rows,
            totals.2 + pairing,
        );
    }
    assert!(totals.0 > 100, "{totals:?}");
    assert!(totals.1 > 0, "{totals:?}");
    assert!(
        totals.2 > 0,
        "no blocker decision with a pending block: {totals:?}"
    );
    let fixture = serde_json::to_vec_pretty(&serde_json::json!({
        "schema": "flat-policy-v8-blocker-parity-fixture-1",
        "feature_contract_digest": crate::native_flat_tensorizer_v8::FEATURE_CONTRACT_DIGEST_V8,
        "cases": cases,
    }))
    .unwrap();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../data/flat_policy_v8/blocker_parity_fixture_v1.json");
    if std::env::var("MTG_KERNEL_WRITE_FLAT_V8_FIXTURE").is_ok_and(|value| value.trim() == "1") {
        std::fs::write(&path, &fixture).unwrap();
    }
    assert_eq!(std::fs::read(&path).unwrap(), fixture);
}

/// The converted net with its new coordinates made live: the include column
/// of `action_encoder.0.weight` and the whole pairing path take small
/// deterministic values, so the include bit and the relation move outputs.
fn live_v8_policy() -> FrozenPlayPolicyV1 {
    let mut policy = v8_policy();
    let mut parameters = policy.training_parameters_v3();
    let mut state = 0x9e37_79b9u32;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.4
    };
    for parameter in &mut parameters {
        if parameter.name == "action_encoder.0.weight" {
            let columns = parameter.shape[1];
            for row in parameter.values.chunks_exact_mut(columns) {
                row[V7_WIDTH] = next();
            }
        } else if parameter.name.starts_with("pairing_encoder.") {
            parameter
                .values
                .iter_mut()
                .for_each(|value| *value = next());
        }
    }
    policy.replace_training_parameters_v3(&parameters).unwrap();
    policy
}

/// The W4 capture's reference forward (`diagnostic_last_hidden_v1`, collab
/// LANES/w4-combat-20261030/STEP-C-DESIGN.md section 5) gives ordinary
/// scoring's logits and value bit for bit at every decision, for a V4 net
/// and for a FlatV8 net whose include column and pairing path are live, and
/// its hidden widths follow the scored rows. FlatV7 is refused.
#[test]
fn w4_hidden_capture_equals_scoring_for_v4_and_v8() {
    let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let hidden = crate::native_policy_value_net_v1::HIDDEN_DIM_V1;
    let mut v4 = FrozenPlayPolicyV1::training_fixture_v4();
    let mut live = live_v8_policy();
    let mut preserving = v8_policy();
    let (mut decisions, mut paired, mut moved) = (0, 0, 0);
    for (starting, decks) in [
        (PlayerId::P0, ["Elves", "Affinity"]),
        (PlayerId::P1, ["Elves", "Elves"]),
        (PlayerId::P0, ["CawGates", "Rally"]),
        (PlayerId::P1, ["Rally", "Elves"]),
        (PlayerId::P0, ["Affinity", "Faeries"]),
        (PlayerId::P1, ["Elves", "CawGates"]),
    ] {
        let mut session = session_v1(false, starting, decks);
        let mut chooser = v8_policy();
        chooser.reset_sampling_v1([SEED, SEED + 2]);
        for _ in 0..4000 {
            let FastActorResponseV1::Decision(d) = session.current_response() else {
                break;
            };
            for policy in [&mut v4, &mut live] {
                let scores = policy.score_fast_session_v1(&session).unwrap();
                let (reference, capture) = policy.diagnostic_last_hidden_v1(None).unwrap();
                assert_eq!(bits(&scores.logits), bits(&reference.logits));
                assert_eq!(scores.value.to_bits(), reference.value.to_bits());
                assert_eq!(capture.state_hidden.len(), hidden);
                assert_eq!(capture.scorer_hidden.len(), scores.logits.len() * hidden);
            }
            if !live.last_scored_pairing_v8().unwrap().is_empty() {
                paired += 1;
                let old = preserving.score_fast_session_v1(&session).unwrap();
                let new = live.score_fast_session_v1(&session).unwrap();
                moved += usize::from(old.value.to_bits() != new.value.to_bits());
            }
            decisions += 1;
            let semantics = session.diagnostic_current_action_semantics().unwrap();
            let include = semantics.iter().position(|semantic| {
                matches!(
                    semantic,
                    ActionSemanticV1::ChooseAttackerInclusion { include: true, .. }
                )
            });
            let selected = match include {
                Some(index) => index as u32,
                None => chooser.select_with_training_tensor_v4(&session).unwrap().0,
            };
            session.step(d.episode_id, d.step, selected).unwrap();
        }
    }
    assert!(decisions > 100, "{decisions}");
    // The relation path is live at decisions with pending blocks.
    assert!(paired > 0 && moved > 0, "{paired} {moved}");

    let mut v7 = v7_policy();
    let session = session_v1(false, PlayerId::P0, ["Elves", "Affinity"]);
    v7.score_fast_session_v1(&session).unwrap();
    assert!(v7.diagnostic_last_hidden_v1(None).is_err());
}

/// Combat style by player (`set_combat_decisions_by_player_v1`): P0 is asked
/// XMage's questions and P1 the legacy ones, each when it answers (attacks
/// by the attacker's controller, blocks by the defender), so a net-8 seat
/// keeps its legacy questions beside an XMage seat; net-8 scores both and
/// the games end without a fail-closed halt.
#[test]
fn combat_style_by_player_asks_each_seat_its_own_questions() {
    use crate::policy_surface_v5::{CombatDecisionsV1, PolicyDecisionV5};
    let mut v8 = v8_policy();
    let mut chooser = v8_policy();
    chooser.reset_sampling_v1([SEED, SEED + 1]);
    let (mut xmage, mut legacy) = ([0; 2], [0; 2]);
    for (starting, decks) in [
        (PlayerId::P0, ["Elves", "Affinity"]),
        (PlayerId::P1, ["Rally", "Elves"]),
        (PlayerId::P0, ["Affinity", "Faeries"]),
        (PlayerId::P1, ["Elves", "Rally"]),
    ] {
        let mut session = session_v1(false, starting, decks);
        session
            .set_combat_decisions_by_player_v1([CombatDecisionsV1::Xmage, CombatDecisionsV1::Legacy])
            .unwrap();
        for _ in 0..4000 {
            let FastActorResponseV1::Decision(d) = session.current_response() else {
                break;
            };
            score_v8(&mut v8, &session);
            match &session.current.as_ref().unwrap().origin_decision {
                PolicyDecisionV5::AttackerTarget { player, .. } => {
                    assert_eq!(*player, PlayerId::P0, "XMage attack asked of the legacy seat");
                    xmage[0] += 1;
                }
                PolicyDecisionV5::BlockerTarget { player, .. } => {
                    assert_eq!(*player, PlayerId::P0, "XMage block asked of the legacy seat");
                    xmage[1] += 1;
                }
                PolicyDecisionV5::AttackerInclusion { player, .. } => {
                    assert_eq!(*player, PlayerId::P1, "legacy attack asked of the XMage seat");
                    legacy[0] += 1;
                }
                PolicyDecisionV5::BlockerInclusion { player, .. } => {
                    assert_eq!(*player, PlayerId::P1, "legacy block asked of the XMage seat");
                    legacy[1] += 1;
                }
                _ => {}
            }
            let selected = chooser.select_with_training_tensor_v4(&session).unwrap().0;
            session.step(d.episode_id, d.step, selected).unwrap();
        }
        let FastActorResponseV1::Terminal(terminal) = session.current_response() else {
            panic!("game did not end");
        };
        assert!(!terminal.terminal_reason.contains("fail_closed"), "{}", terminal.terminal_reason);
    }
    assert!(
        xmage.iter().all(|&n| n > 0) && legacy.iter().all(|&n| n > 0),
        "every style of every declaration was asked: xmage {xmage:?}, legacy {legacy:?}"
    );
}

/// XMage combat (`CombatDecisionsV1::Xmage`) on real games: net-8 (FlatV8)
/// scores every attack and block decision at its unchanged widths, every
/// option of one decision is a distinct row (features with its references),
/// and the games end without a fail-closed halt.
#[test]
fn flat_v8_scores_xmage_combat_decisions_with_distinct_option_rows() {
    use crate::policy_surface_v5::PolicyDecisionV5;
    let mut v8 = v8_policy();
    let mut chooser = v8_policy();
    chooser.reset_sampling_v1([SEED, SEED + 1]);
    let (mut attacks, mut blocks, mut no_blocks) = (0, 0, 0);
    for (starting, decks) in [
        (PlayerId::P0, ["Elves", "Affinity"]),
        (PlayerId::P1, ["Rally", "Elves"]),
        (PlayerId::P0, ["Affinity", "Faeries"]),
        (PlayerId::P1, ["Elves", "Rally"]),
    ] {
        let mut session = session_v1(false, starting, decks);
        session
            .set_combat_decisions_v1(crate::policy_surface_v5::CombatDecisionsV1::Xmage)
            .unwrap();
        for _ in 0..4000 {
            let FastActorResponseV1::Decision(d) = session.current_response() else {
                break;
            };
            let scored = score_v8(&mut v8, &session);
            let origin = &session.current.as_ref().unwrap().origin_decision;
            if matches!(
                origin,
                PolicyDecisionV5::AttackerTarget { .. } | PolicyDecisionV5::BlockerTarget { .. }
            ) {
                let t = &scored.tensor;
                let actions = t.action_features.len() / V8_WIDTH;
                let refs = t.action_ref_action_indices.len();
                let ref_width = t.action_ref_features.len() / refs.max(1);
                let rows: std::collections::BTreeSet<Vec<i64>> = (0..actions)
                    .map(|action| {
                        let mut row: Vec<i64> = t.action_features
                            [action * V8_WIDTH..(action + 1) * V8_WIDTH]
                            .iter()
                            .map(|x| i64::from(x.to_bits()))
                            .collect();
                        for r in 0..refs {
                            if t.action_ref_action_indices[r] as usize == action {
                                row.push(t.action_ref_node_indices[r]);
                                row.push(t.action_ref_card_ids[r]);
                                row.extend(
                                    t.action_ref_features[r * ref_width..(r + 1) * ref_width]
                                        .iter()
                                        .map(|x| i64::from(x.to_bits())),
                                );
                            }
                        }
                        row
                    })
                    .collect();
                assert_eq!(rows.len(), actions, "indistinct options at {origin:?}");
                match origin {
                    PolicyDecisionV5::AttackerTarget { .. } => attacks += 1,
                    PolicyDecisionV5::BlockerTarget { options, .. } => {
                        blocks += 1;
                        no_blocks += usize::from(options.contains(&None) && options.len() > 1);
                    }
                    _ => unreachable!(),
                }
            }
            let selected = chooser.select_with_training_tensor_v4(&session).unwrap().0;
            session.step(d.episode_id, d.step, selected).unwrap();
        }
        let FastActorResponseV1::Terminal(terminal) = session.current_response() else {
            panic!("game did not end");
        };
        assert!(
            !terminal.terminal_reason.contains("fail_closed"),
            "{}",
            terminal.terminal_reason
        );
    }
    assert!(
        attacks > 0 && blocks > 0 && no_blocks > 0,
        "{attacks} {blocks} {no_blocks}"
    );
}
