//! Plays seeded uniform-random games between the nine runtime decks through
//! the training session API and writes a readable XMage-graph dump
//! (`xmage_graph_v1`) of the first decision of each kind:
//!
//!   xmage_graph_samples_v1 <out-dir> [games] [seed] [json-dir] [prepared-jsonl]
//!
//! `json-dir`, when given, also receives each sample's `LabeledStateWriter`
//! arrays as JSON (for checking against MageZero's `dataset.py`).
//! `prepared-jsonl`, when given, receives one line per decision of every
//! game: its raw graph and candidates as the x-graph learner's row holds them
//! and the kernel's MageZero preprocessing of it (`xmage_graph_v1::prepare_v1`),
//! for `scripts/xmage_graph_prepare_parity_v1.py`.

use mtg_kernel::expanded_deck_training_v1::x_learner_v1::XGraphRowV1;
use mtg_kernel::policy_surface_v5::CombatDecisionsV1;
use mtg_kernel::rl_session::{FastActorResponseV1, FastActorSessionV1};
use mtg_kernel::xmage_graph_v1::{CandidateV1, DecisionTypeV1, XmageGraphV1};
use std::io::Write as _;

const DECKS: [&str; 9] = [
    "Wildfire", "Rally", "Affinity", "Elves", "Spy", "Burn", "Terror", "CawGates", "Faeries",
];

/// The sample kinds, in output order.
const KINDS: [&str; 6] = [
    "priority_spell_and_ability",
    "target_mid_multi_target",
    "attackers_mid_declaration",
    "blockers",
    "yes_no",
    "choose_option_or_mode",
];

fn next(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Whether the deciding player has already chosen a target of the spell,
/// ability or effect it is choosing targets for.
fn target_already_chosen(state: &mtg_kernel::state::GameState) -> bool {
    let engine = &state.engine;
    engine
        .pending_cast
        .as_ref()
        .is_some_and(|c| !c.targets_chosen.is_empty())
        || engine
            .pending_activation
            .as_ref()
            .is_some_and(|a| !a.targets_chosen.is_empty())
        || matches!(
            engine.pending_effect.as_ref().and_then(|p| p.choice.as_ref()),
            Some(mtg_kernel::effect::PendingEffectChoice::SelectTargets { selected, .. }) if !selected.is_empty()
        )
}

/// Which sample kind this decision is, if any.
fn kind_of(graph: &XmageGraphV1, state: &mtg_kernel::state::GameState) -> Option<usize> {
    let debug = graph.debug.as_ref()?;
    let has = |needle: &str| debug.actions.iter().any(|a| a.starts_with(needle));
    let passed = debug.node_names.iter().any(|n| n == "PassedInCombat");
    match graph.decision_type {
        DecisionTypeV1::Priority if has("CastSpell") && has("ActivateAbility") => Some(0),
        // combat mid-declaration: an earlier attacker (blocker) was already decided
        DecisionTypeV1::ChooseTarget if has("ChooseAttackerTarget") || has("ChooseAttackerInclusion") => {
            passed.then_some(2)
        }
        DecisionTypeV1::ChooseTarget if has("ChooseBlockerTarget") || has("ChooseBlockerInclusion") => {
            passed.then_some(3)
        }
        DecisionTypeV1::ChooseTarget
            if (has("ChooseTarget") || has("ChooseEffectTarget"))
                && target_already_chosen(state) =>
        {
            Some(1)
        }
        DecisionTypeV1::ChooseUse if !has("ChooseLondonMulligan") => Some(4),
        DecisionTypeV1::MakeChoice | DecisionTypeV1::ChooseNum => Some(5),
        _ => None,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_dir = args.get(1).expect(
        "usage: xmage_graph_samples_v1 <out-dir> [games] [seed] [json-dir] [prepared-jsonl]",
    );
    let games: u64 = args.get(2).map_or(200, |a| a.parse().expect("games"));
    let mut seed: u64 = args.get(3).map_or(1, |a| a.parse().expect("seed"));
    let json_dir = args.get(4).filter(|dir| !dir.is_empty());
    let mut prepared_out = args
        .get(5)
        .map(|path| std::io::BufWriter::new(std::fs::File::create(path).expect("prepared-jsonl")));
    std::fs::create_dir_all(out_dir).expect("out dir");
    let mut found: [Option<String>; 6] = Default::default();
    let mut decisions = 0u64;
    let mut baseline = mtg_kernel::xmage_graph_v1::FlatV4BaselineV1::default();
    // (this encoder, net-8's step that produced the decision + FlatV4 build and fill), µs
    let mut timings: Vec<(f64, f64)> = Vec::new();
    let mut flat_failures = 0u64;
    for game in 0..games {
        let decks = [
            DECKS[(next(&mut seed) % 9) as usize].to_string(),
            DECKS[(next(&mut seed) % 9) as usize].to_string(),
        ];
        let mut session =
            FastActorSessionV1::reset_with_decks_and_limits_flat_action_v2_environment_v2(
                game + 1,
                next(&mut seed),
                2_000,
                200_000,
                decks.clone(),
            )
            .expect("reset");
        // Will's combat, the standard for new runs (spec §7).
        session
            .set_combat_decisions_v1(CombatDecisionsV1::Xmage)
            .expect("XMage combat");
        let mut step_us = 0.0;
        while let FastActorResponseV1::Decision(decision) = session.current_response() {
            decisions += 1;
            let clock = std::time::Instant::now();
            let timed = session.xmage_graph_v1(false).expect("a current decision");
            let graph_us = clock.elapsed().as_secs_f64() * 1e6;
            std::hint::black_box(&timed);
            if let Some(out) = prepared_out.as_mut() {
                let row = XGraphRowV1::of_v1(&timed);
                let p = row.prepared_v1().expect("MageZero preprocessing");
                let line = serde_json::json!({
                    "decision_type": row.decision_type,
                    "raw": {"ids": row.ids, "values": row.values, "edge_child": row.edge_child,
                        "edge_parent": row.edge_parent, "edge_label": row.edge_label,
                        "candidates": row.server_candidates_v1().expect("candidates")},
                    "prepared": {"ids": p.ids, "values": p.values, "node_type": p.node_type,
                        "edge_child": p.edge_child, "edge_parent": p.edge_parent,
                        "edge_label": p.edge_label, "candidates": p.candidates},
                });
                writeln!(out, "{line}").expect("write prepared-jsonl");
            }
            let clock = std::time::Instant::now();
            let flat = baseline.encode(&session);
            let flat_us = clock.elapsed().as_secs_f64() * 1e6;
            match flat {
                Ok(()) => timings.push((graph_us, step_us + flat_us)),
                Err(error) => {
                    flat_failures += 1;
                    if flat_failures == 1 {
                        eprintln!(
                            "FlatV4 encode refused a decision (excluded from timing): {error}"
                        );
                    }
                }
            }
            let graph = session.xmage_graph_v1(true).expect("a current decision");
            assert_eq!(graph.ids, timed.ids, "debug names change no ids");
            check(&graph);
            if let Some(kind) =
                kind_of(&graph, session.game_state()).filter(|&k| found[k].is_none())
            {
                let header = format!(
                    "# {}: game {} ({} vs {}), turn {}, step {:?}, deciding seat {:?}\n\n",
                    KINDS[kind],
                    game + 1,
                    decks[0],
                    decks[1],
                    session.game_state().turn,
                    session.game_state().step,
                    decision.acting_player,
                );
                let text = format!("{header}{}", graph.render_text());
                std::fs::write(format!("{out_dir}/{}.txt", KINDS[kind]), &text).expect("write");
                if let Some(dir) = json_dir {
                    std::fs::create_dir_all(dir).expect("json dir");
                    std::fs::write(
                        format!("{dir}/{}.json", KINDS[kind]),
                        graph.to_record_json().to_string(),
                    )
                    .expect("write json");
                }
                found[kind] = Some(text);
            }
            let pick = (next(&mut seed) % u64::from(decision.legal_action_count)) as u32;
            let clock = std::time::Instant::now();
            session
                .step(decision.episode_id, decision.step, pick)
                .expect("step");
            step_us = clock.elapsed().as_secs_f64() * 1e6;
        }
        if found.iter().all(Option::is_some) && decisions >= 2_000 {
            break;
        }
    }
    write_ability_listing(out_dir);
    println!("{decisions} decisions encoded");
    for (kind, sample) in KINDS.iter().zip(&found) {
        println!(
            "{kind}: {}",
            if sample.is_some() {
                "written"
            } else {
                "NOT FOUND"
            }
        );
    }
    let stats = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        let mean = values.iter().sum::<f64>() / values.len().max(1) as f64;
        let p99 = values.get(values.len() * 99 / 100).copied().unwrap_or(0.0);
        (mean, p99)
    };
    let (mut graph, mut net8): (Vec<f64>, Vec<f64>) = timings.into_iter().unzip();
    let (graph_mean, graph_p99) = stats(&mut graph);
    let (net8_mean, net8_p99) = stats(&mut net8);
    println!(
        "{}",
        serde_json::json!({
            "decisions": graph.len(),
            "flatv4_refused_decisions": flat_failures,
            "release_build": !cfg!(debug_assertions),
            "xmage_graph_encode_us": {"mean": graph_mean, "p99": graph_p99},
            "net8_step_plus_flatv4_encode_us": {"mean": net8_mean, "p99": net8_p99},
            "ratio_mean": graph_mean / net8_mean,
            "ratio_p99": graph_p99 / net8_p99,
        })
    );
}

/// The ABILITY nodes of every card of the nine decks (coverage listing).
fn write_ability_listing(out_dir: &str) {
    let mut cards = std::collections::BTreeMap::new();
    for pair in DECKS.chunks(2) {
        let decks = [
            pair[0].to_string(),
            pair.get(1).unwrap_or(&pair[0]).to_string(),
        ];
        let session =
            FastActorSessionV1::reset_with_decks_and_limits_flat_action_v2_environment_v2(
                1, 1, 8, 8, decks,
            )
            .expect("reset");
        let state = session.game_state();
        for player in &state.players {
            for &id in player.library.iter().chain(&player.hand) {
                let name = state.objects.get(id).name.clone();
                cards.entry(name).or_insert_with(|| {
                    mtg_kernel::xmage_graph_v1::describe_abilities_v1(state, id)
                });
            }
        }
    }
    let mut text = format!(
        "# ABILITY nodes of the {} cards of the nine runtime decks\n",
        cards.len()
    );
    for (name, abilities) in &cards {
        text.push_str(&format!("\n{name}\n"));
        if abilities.is_empty() {
            text.push_str("  (no abilities)\n");
        }
        for ability in abilities {
            text.push_str(&format!("  {ability}\n"));
        }
    }
    std::fs::write(format!("{out_dir}/abilities_by_card.txt"), text).expect("write listing");
}

/// Every candidate is a node of the graph or a use answer; edges are local.
fn check(graph: &XmageGraphV1) {
    let n = graph.ids.len() as i32;
    assert!(graph.ids.contains(&0), "a root");
    assert!(graph
        .edge_child
        .iter()
        .chain(&graph.edge_parent)
        .all(|&i| (0..n).contains(&i)));
    for c in &graph.candidates {
        if let CandidateV1::Node(i) = c {
            assert!((*i as i32) < n, "candidate node missing");
        }
    }
}
