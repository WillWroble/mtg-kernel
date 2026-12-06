//! `CombatDecisionsV1::Xmage`: attacks attacker by attacker and blocks
//! blocker by blocker, committed through the same H2 and engine aggregates
//! as the inclusion scans.

use super::*;
use crate::card_def::card_id_by_name;
use crate::rl::{card_name, legal_action_candidates_v5, ActionSemanticV1};
use crate::state::{Counters, GameObject, ObjectStateV4, Step, Zone};

fn creature(state: &mut GameState, controller: PlayerId) -> ObjectId {
    let card_def = card_id_by_name("Voldaren Epicure").unwrap();
    let id = state.objects.push(GameObject {
        card_def,
        name: "Voldaren Epicure".to_string(),
        owner: controller,
        controller,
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
    // Battlefield order is the reverse of id order, so asking by id is not
    // the engine's own order.
    state.players[controller.index()].battlefield.insert(0, id);
    id
}

/// P0 attacks with `minimums.len()` creatures (each with that minimum
/// blocker count) into `blockers` untapped P1 creatures.
fn block_state(minimums: &[usize], blockers: usize) -> (GameState, Vec<ObjectId>, Vec<ObjectId>) {
    let mut state = GameState::new_from_libraries(&[], &[], card_name, 91);
    state.active_player = PlayerId::P0;
    state.step = Step::DeclareBlockers;
    state.priority_player = PlayerId::P1;
    let attackers: Vec<ObjectId> = minimums
        .iter()
        .map(|&minimum| {
            let id = creature(&mut state, PlayerId::P0);
            state.objects.get_mut(id).v4.minimum_blockers_override = Some(minimum as u8);
            id
        })
        .collect();
    state.engine.combat.attackers_declared = true;
    state.engine.combat.attackers = attackers.clone();
    state.engine.combat.blockers_declared = false;
    let blockers = (0..blockers)
        .map(|_| creature(&mut state, PlayerId::P1))
        .collect();
    (state, attackers, blockers)
}

fn xmage_surface() -> PolicySurfaceV5 {
    let mut surface = PolicySurfaceV5::new();
    surface
        .set_combat_decisions_v1(CombatDecisionsV1::Xmage)
        .unwrap();
    surface
}

/// Answers every XMage block decision from `assignment` until the engine
/// has the declaration, which it has right after the last answer; returns
/// the decisions asked and the surface.
fn run_xmage_blocks(
    state: &mut GameState,
    assignment: &dyn Fn(ObjectId) -> Option<ObjectId>,
) -> (Vec<PolicyDecisionV5>, PolicySurfaceV5) {
    let mut surface = xmage_surface();
    let mut asked = Vec::new();
    while !state.engine.combat.blockers_declared {
        let decision = surface.next_decision(state).unwrap();
        let PolicyDecisionV5::BlockerTarget { blocker, .. } = decision else {
            panic!("expected a blocker target decision, got {decision:?}");
        };
        asked.push(decision);
        surface
            .apply(
                state,
                PolicyActionV5::ChooseBlockerTarget {
                    actor: PlayerId::P1,
                    blocker,
                    attacker: assignment(blocker),
                },
            )
            .unwrap();
    }
    (asked, surface)
}

/// The same declaration asked attacker by attacker (the inclusion scans),
/// up to the decision after it. H2 sends the engine these blocks only at
/// that next decision when its last queued attackers have no unassigned
/// blocker left, so the declaration is compared there.
fn run_legacy_blocks(state: &mut GameState, assignment: &dyn Fn(ObjectId) -> Option<ObjectId>) {
    let mut surface = PolicySurfaceV5::new();
    loop {
        match surface.next_decision(state).unwrap() {
            PolicyDecisionV5::BlockerInclusion {
                attacker, blocker, ..
            } => surface
                .apply(
                    state,
                    PolicyActionV5::ChooseBlockerInclusion {
                        actor: PlayerId::P1,
                        attacker,
                        blocker,
                        include: assignment(blocker) == Some(attacker),
                    },
                )
                .unwrap(),
            _ => return,
        }
    }
}

/// Every engine-legal completion's existence, by brute force: the oracle
/// the options are checked against.
fn has_legal_completion(
    state: &GameState,
    attackers: &[ObjectId],
    blockers: &[ObjectId],
    prefix: &[Option<ObjectId>],
) -> bool {
    let choices: Vec<Option<ObjectId>> = std::iter::once(None)
        .chain(attackers.iter().copied().map(Some))
        .collect();
    let free = blockers.len() - prefix.len();
    (0..choices.len().pow(free as u32)).any(|mut code| {
        let mut all = prefix.to_vec();
        for _ in 0..free {
            all.push(choices[code % choices.len()]);
            code /= choices.len();
        }
        let blocks: Vec<(ObjectId, ObjectId)> = blockers
            .iter()
            .zip(&all)
            .filter_map(|(b, a)| a.map(|a| (*b, a)))
            .collect();
        engine::validate_declare_blockers(state, &blocks).is_ok()
    })
}

#[test]
fn xmage_blocks_ask_each_blocker_by_id_offering_its_attackers_and_no_block() {
    let (mut state, attackers, mut blockers) = block_state(&[1, 1], 3);
    blockers.sort_unstable();
    let (asked, _) = run_xmage_blocks(&mut state, &|b| (b == blockers[1]).then_some(attackers[1]));
    assert_eq!(asked.len(), 3);
    for (index, decision) in asked.iter().enumerate() {
        assert_eq!(
            *decision,
            PolicyDecisionV5::BlockerTarget {
                player: PlayerId::P1,
                blocker: blockers[index],
                options: vec![None, Some(attackers[0]), Some(attackers[1])],
                candidate_index: index as u32,
                candidate_count: 3,
            }
        );
    }
    assert_eq!(
        state.engine.combat.blocked_by,
        vec![(attackers[1], vec![blockers[1]])]
    );
}

#[test]
fn xmage_block_options_are_exactly_the_answers_with_a_legal_completion() {
    for minimums in [[1, 1], [2, 1], [2, 2], [3, 1], [3, 2], [4, 1]] {
        let (state, attackers, mut blockers) = block_state(&minimums, 3);
        blockers.sort_unstable();
        // Walk every reachable prefix.
        let mut pending = vec![(state, xmage_surface(), Vec::<Option<ObjectId>>::new())];
        while let Some((mut state, mut surface, prefix)) = pending.pop() {
            if state.engine.combat.blockers_declared {
                continue;
            }
            let PolicyDecisionV5::BlockerTarget { options, .. } =
                surface.next_decision(&mut state).unwrap()
            else {
                panic!("expected a blocker target decision");
            };
            let expected: Vec<Option<ObjectId>> = std::iter::once(None)
                .chain(attackers.iter().copied().map(Some))
                .filter(|option| {
                    let mut next = prefix.clone();
                    next.push(*option);
                    has_legal_completion(&state, &attackers, &blockers, &next)
                })
                .collect();
            assert_eq!(options, expected, "minimums {minimums:?} prefix {prefix:?}");
            for option in options {
                let (mut state, mut surface, mut prefix) =
                    (state.clone(), surface.clone(), prefix.clone());
                surface
                    .apply(
                        &mut state,
                        PolicyActionV5::ChooseBlockerTarget {
                            actor: PlayerId::P1,
                            blocker: blockers[prefix.len()],
                            attacker: option,
                        },
                    )
                    .unwrap();
                prefix.push(option);
                pending.push((state, surface, prefix));
            }
        }
    }
}

#[test]
fn xmage_menace_attacker_is_never_left_with_exactly_one_blocker() {
    let (mut state, attackers, mut blockers) = block_state(&[2, 1], 2);
    blockers.sort_unstable();
    let menace = attackers[0];
    let mut surface = xmage_surface();
    let first = surface.next_decision(&mut state).unwrap();
    assert!(
        matches!(&first, PolicyDecisionV5::BlockerTarget { options, .. }
        if *options == vec![None, Some(menace), Some(attackers[1])])
    );
    surface
        .apply(
            &mut state,
            PolicyActionV5::ChooseBlockerTarget {
                actor: PlayerId::P1,
                blocker: blockers[0],
                attacker: Some(menace),
            },
        )
        .unwrap();
    // Only the menace attacker keeps the first block legal: a single option,
    // still asked (the inclusion scans' convention for a forced answer).
    let second = surface.next_decision(&mut state).unwrap();
    assert!(
        matches!(&second, PolicyDecisionV5::BlockerTarget { options, .. }
        if *options == vec![Some(menace)])
    );
    let refused = PolicyActionV5::ChooseBlockerTarget {
        actor: PlayerId::P1,
        blocker: blockers[1],
        attacker: None,
    };
    let before = state.clone();
    assert_eq!(
        surface.clone().apply(&mut state, refused).unwrap_err(),
        "combat option does not keep a legal declaration"
    );
    assert_eq!(state, before);
    let actions = legal_action_candidates_v5(&second, &state).unwrap();
    assert_eq!(actions.len(), 1);
    surface
        .apply(&mut state, actions[0].policy_action.clone())
        .unwrap();
    // Both blockers on the menace attacker (the engine keeps its own order
    // of an attacker's blockers; the declaration is the same set).
    let mut blocked_by = state.engine.combat.blocked_by.clone();
    blocked_by.iter_mut().for_each(|(_, b)| b.sort());
    assert_eq!(blocked_by, vec![(menace, vec![blockers[0], blockers[1]])]);
}

#[test]
fn xmage_no_block_for_every_blocker_declares_no_blocks() {
    let (mut state, _, _) = block_state(&[1, 2], 3);
    let (asked, _) = run_xmage_blocks(&mut state, &|_| None);
    assert_eq!(asked.len(), 3);
    assert!(state.engine.combat.blockers_declared);
    assert!(state.engine.combat.blocked_by.is_empty());
}

#[test]
fn xmage_blocks_reach_the_engine_as_the_equivalent_attacker_major_answers() {
    let (initial, attackers, mut blockers) = block_state(&[1, 2, 1], 3);
    blockers.sort_unstable();
    let choices: Vec<Option<ObjectId>> = std::iter::once(None)
        .chain(attackers.iter().copied().map(Some))
        .collect();
    let mut compared = 0;
    for code in 0..choices.len().pow(3) {
        let assignment: Vec<Option<ObjectId>> = (0..3)
            .map(|i| choices[code / choices.len().pow(i) % choices.len()])
            .collect();
        let blocks: Vec<(ObjectId, ObjectId)> = blockers
            .iter()
            .zip(&assignment)
            .filter_map(|(b, a)| a.map(|a| (*b, a)))
            .collect();
        if engine::validate_declare_blockers(&initial, &blocks).is_err() {
            continue;
        }
        let of = |b: ObjectId| assignment[blockers.binary_search(&b).unwrap()];
        let (mut xmage, mut legacy) = (initial.clone(), initial.clone());
        let (_, mut surface) = run_xmage_blocks(&mut xmage, &of);
        surface.next_decision(&mut xmage).unwrap();
        run_legacy_blocks(&mut legacy, &of);
        assert_eq!(xmage, legacy, "assignment {assignment:?}");
        compared += 1;
    }
    assert!(compared > 10);
}

#[test]
fn xmage_block_progress_carries_the_current_decided_and_remaining_blockers() {
    let (mut state, attackers, mut blockers) = block_state(&[1, 1], 3);
    blockers.sort_unstable();
    let mut surface = xmage_surface();
    surface.next_decision(&mut state).unwrap();
    surface
        .apply(
            &mut state,
            PolicyActionV5::ChooseBlockerTarget {
                actor: PlayerId::P1,
                blocker: blockers[0],
                attacker: Some(attackers[1]),
            },
        )
        .unwrap();
    surface.next_decision(&mut state).unwrap();
    assert_eq!(
        surface.xmage_block_progress_v1(),
        Some(XmageCombatProgressV1 {
            current: blockers[1],
            decided: vec![(blockers[0], Some(attackers[1]))],
            remaining: vec![blockers[2]],
        })
    );
    assert_eq!(surface.xmage_attack_progress_v1(), None);
    let context = surface.privileged_scan_context().unwrap();
    assert_eq!(
        context.current_stage,
        PolicySurfaceStageV5::BlockerInclusion
    );
    assert_eq!(
        context.private_combat_selection,
        Some(PrivateCombatSelectionIdsV5 {
            attacker: None,
            candidate_index: 1,
            candidate_count: 3,
            selected: vec![blockers[0]],
            current_candidate: blockers[1],
            remaining_after_current: vec![blockers[2]],
        })
    );
}

#[test]
fn xmage_block_semantics_distinguish_every_option_with_inclusion_rows() {
    let (mut state, attackers, mut blockers) = block_state(&[1, 1], 1);
    blockers.sort_unstable();
    let mut surface = xmage_surface();
    let decision = surface.next_decision(&mut state).unwrap();
    let actions = legal_action_candidates_v5(&decision, &state).unwrap();
    let semantics: Vec<_> = actions.iter().map(|a| a.record.semantic.clone()).collect();
    let refs: Vec<_> = semantics
        .iter()
        .map(|s| match s {
            ActionSemanticV1::ChooseBlockerInclusion {
                attacker,
                blocker,
                include,
                ..
            } => (attacker.arena_id, blocker.arena_id, *include),
            other => panic!("expected blocker inclusion, got {other:?}"),
        })
        .collect();
    let b = blockers[0].0;
    assert_eq!(
        refs,
        vec![
            (b, b, false),
            (attackers[0].0, b, true),
            (attackers[1].0, b, true)
        ]
    );
}

fn attack_state(count: usize) -> (GameState, Vec<ObjectId>) {
    let mut state = GameState::new_from_libraries(&[], &[], card_name, 91);
    state.step = Step::DeclareAttackers;
    state.active_player = PlayerId::P0;
    state.priority_player = PlayerId::P0;
    state.engine.combat.attackers_declared = false;
    let attackers = (0..count)
        .map(|_| creature(&mut state, PlayerId::P0))
        .collect();
    (state, attackers)
}

#[test]
fn xmage_attacks_ask_each_attacker_by_id_and_declare_the_same_aggregate() {
    let (initial, mut attackers) = attack_state(3);
    attackers.sort_unstable();
    let player = Target::Player(PlayerId::P1);
    let (mut state, mut surface) = (initial.clone(), xmage_surface());
    for (index, attacker) in attackers.iter().copied().enumerate() {
        let decision = surface.next_decision(&mut state).unwrap();
        assert_eq!(
            decision,
            PolicyDecisionV5::AttackerTarget {
                player: PlayerId::P0,
                attacker,
                options: vec![None, Some(player)],
                candidate_index: index as u32,
                candidate_count: 3,
            }
        );
        let actions = legal_action_candidates_v5(&decision, &state).unwrap();
        assert!(matches!(
            actions[0].record.semantic,
            ActionSemanticV1::ChooseAttackerInclusion { include: false, .. }
        ));
        assert!(matches!(
            actions[1].record.semantic,
            ActionSemanticV1::ChooseAttackerInclusion { include: true, .. }
        ));
        if index == 1 {
            assert_eq!(
                surface.xmage_attack_progress_v1(),
                Some(XmageCombatProgressV1 {
                    current: attacker,
                    decided: vec![(attackers[0], Some(player))],
                    remaining: vec![attackers[2]],
                })
            );
        }
        surface
            .apply(
                &mut state,
                actions[usize::from(index != 1)].policy_action.clone(),
            )
            .unwrap();
    }
    // Asked by id, declared in the engine's eligible order (here the
    // reverse of id order), as the inclusion scan declares them.
    assert!(state.engine.combat.attackers_declared);
    assert_eq!(
        state.engine.combat.attackers,
        vec![attackers[2], attackers[0]]
    );
    let (mut legacy, mut surface) = (initial, PolicySurfaceV5::new());
    while !legacy.engine.combat.attackers_declared {
        let PolicyDecisionV5::AttackerInclusion { attacker, .. } =
            surface.next_decision(&mut legacy).unwrap()
        else {
            panic!("expected attacker inclusion");
        };
        surface
            .apply(
                &mut legacy,
                PolicyActionV5::ChooseAttackerInclusion {
                    actor: PlayerId::P0,
                    attacker,
                    include: attacker != attackers[1],
                },
            )
            .unwrap();
    }
    assert_eq!(state, legacy);
}

#[test]
fn legacy_combat_decisions_keep_the_inclusion_scans() {
    let (mut state, _, _) = block_state(&[1], 2);
    let mut surface = PolicySurfaceV5::new();
    assert_eq!(surface.combat_decisions_by_player_v1(), [CombatDecisionsV1::Legacy; 2]);
    assert!(matches!(
        surface.next_decision(&mut state).unwrap(),
        PolicyDecisionV5::BlockerInclusion { .. }
    ));
    // The style cannot change during a scan.
    assert!(surface
        .set_combat_decisions_v1(CombatDecisionsV1::Xmage)
        .is_err());
}
