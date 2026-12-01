//! Engine contract of the search opponent (CODEX #521 C1, C2, C5): an absent
//! pin changes no serialized byte, every consumer but the public collector
//! refuses a search episode, the deck-format marker on 60/15 decks changes
//! nothing there, and the run receipt binds the frozen identities.
use super::*;

fn deck(id: &str) -> ExpandedDeckListV1 {
    let registration = crate::sideboard::checked_in_pauper_registered_deck_by_id_v1(id).unwrap();
    let cards = registration.registered_configuration();
    ExpandedDeckListV1 {
        label: id.into(),
        mainboard: cards.mainboard().to_vec(),
        sideboard: cards.sideboard().to_vec(),
    }
}

fn pin(path: &str, sha256: &str) -> PinnedFileV1 {
    PinnedFileV1 {
        path: path.into(),
        sha256: sha256.into(),
    }
}

fn g115() -> ExpandedModelSourceV1 {
    ExpandedModelSourceV1 {
        play_import: pin("b-descriptor-windows.json", &"6c".repeat(32)),
        feature_transfer: FrozenPlayObservationTransferV3 {
            expected_feature_contract_digest: "c4".repeat(32),
            expected_feature_encoding_digest: "27".repeat(32),
        },
        checkpoint: Some(pin("checkpoint.json", G115_CHECKPOINT_SHA256)),
        s_learner: None,
        w_learner: None,
        e_learner: None,
        x_learner: None,
    }
}

fn episode(search: bool) -> ExpandedEpisodeV1 {
    let decks = [deck("Affinity"), deck("Terror")];
    ExpandedEpisodeV1 {
        id: "search-contract".into(),
        seed: 18_295_962_125_787_485_905,
        starting_player: 1,
        learner_seat: 0,
        opponent: Some(g115()),
        opponent_kind: None,
        opponent_search: search.then(|| {
            pin(
                "d3-search-descriptor-reviewed.json",
                REVIEWED_DESCRIPTOR_SHA256,
            )
        }),
        registered: decks.clone(),
        selected: decks,
        postboard: false,
        max_physical_decisions: 40_000,
        max_policy_steps: 80_000,
        max_stack_objects: None,
        runtime_rules: None,
        combat_decisions: Default::default(),
        reset: None,
        opening: None,
        mulligan_modes: None,
        priority_windows: None,
        london_keep_offset: None,
        deck_format: None,
    }
}

#[test]
fn absent_search_pin_keeps_every_serialized_byte() {
    let plain = episode(false);
    let bytes = serde_json::to_vec(&plain).unwrap();
    assert!(!String::from_utf8(bytes.clone())
        .unwrap()
        .contains("opponent_search"));
    let back: ExpandedEpisodeV1 = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(serde_json::to_vec(&back).unwrap(), bytes);
    let pinned = serde_json::to_vec(&episode(true)).unwrap();
    let back: ExpandedEpisodeV1 = serde_json::from_slice(&pinned).unwrap();
    assert_eq!(serde_json::to_vec(&back).unwrap(), pinned);
    assert!(back.opponent_search.is_some());
}

#[test]
fn only_the_public_collector_admits_a_search_episode() {
    let plain = episode(false);
    assert!(plain.configurations().is_ok());
    assert!(plain.configurations_for_public_collector_v1().is_ok());
    let search = episode(true);
    assert_eq!(
        search.configurations().unwrap_err(),
        "search opponent is admitted only by the public-feature collector"
    );
    assert!(search.configurations_for_public_collector_v1().is_ok());
    let mut orphan = episode(true);
    orphan.opponent = None;
    assert_eq!(
        orphan.configurations_for_public_collector_v1().unwrap_err(),
        "search opponent requires an explicit opponent model"
    );
}

/// Review finding 2 at the search episode's own admission: the deck-format
/// marker on these 60/15 decks admits the same configurations as without it;
/// only a deck of another size, which the marker admits, is refused here.
#[test]
fn deck_format_marker_on_60_15_decks_admits_the_search_episode_unchanged() {
    let plain = episode(true);
    let mut marked = episode(true);
    marked.deck_format = Some(crate::sideboard::DeckFormatV1::Limited40V1);
    let a = plain.configurations_for_public_collector_v1().unwrap();
    let b = marked.configurations_for_public_collector_v1().unwrap();
    for seat in 0..2 {
        assert_eq!(a[seat].mainboard(), b[seat].mainboard());
        assert_eq!(a[seat].sideboard(), b[seat].sideboard());
        assert_eq!(a[seat].mainboard_sha256_v1(), b[seat].mainboard_sha256_v1());
    }
    let mut forty = marked.clone();
    for list in forty.registered.iter_mut().chain(forty.selected.iter_mut()) {
        list.mainboard.truncate(40);
    }
    assert_eq!(
        forty.configurations_for_public_collector_v1().unwrap_err(),
        crate::expanded_deck_training_v1::SEARCH_OPPONENT_DECK_SIZE_REFUSAL_V1
    );
    forty.opponent_search = None;
    assert!(forty.configurations_for_public_collector_v1().is_ok());
}

#[test]
fn run_receipt_binds_frozen_identities_and_is_absent_for_ordinary_runs() {
    let config = |episodes: Vec<ExpandedEpisodeV1>| Config {
        source: g115(),
        updates: vec![episodes],
        inputs_enabled: false,
        learning_rate: 1e-4,
        value_coefficient: 0.5,
        gamma: 1.0,
        lambda: 0.9,
        gpu_ordinal: 1,
        max_chunk_substeps: 128,
        projection_mode: ProjectionMode::StateOnly,
        entropy_coefficient: 0.0,
        ppo: None,
    };
    assert!(run_receipt(&config(vec![episode(false)]), "c", 0..1)
        .unwrap()
        .is_none());
    let receipt = run_receipt(&config(vec![episode(false), episode(true)]), "c", 0..1)
        .unwrap()
        .unwrap();
    assert_eq!(receipt["descriptor_sha256"], REVIEWED_DESCRIPTOR_SHA256);
    assert_eq!(
        receipt["opponent_checkpoint_sha256"],
        G115_CHECKPOINT_SHA256
    );
    assert_eq!(
        receipt["scheduled_search_episode_ids"],
        json!(["search-contract"])
    );
    assert_eq!(
        receipt["invocation_search_episode_ids"],
        json!(["search-contract"])
    );
    // A run stopping after the first of two updates lists both scheduled
    // search episodes but plays only the first.
    let mut later = episode(true);
    later.id = "search-contract-later".into();
    let mut two = config(vec![episode(true)]);
    two.updates.push(vec![later]);
    let partial = run_receipt(&two, "c", 0..1).unwrap().unwrap();
    assert_eq!(
        partial["scheduled_search_episode_ids"],
        json!(["search-contract", "search-contract-later"])
    );
    assert_eq!(
        partial["invocation_search_episode_ids"],
        json!(["search-contract"])
    );
    assert_eq!(partial["invocation_updates"], json!([0, 1]));
    assert!(run_receipt(&two, "c", 0..3).is_err());
    assert_eq!(
        receipt["build"]["git_head"],
        env!("MTG_KERNEL_BUILD_GIT_HEAD")
    );
    assert_eq!(receipt["executable_sha256"].as_str().unwrap().len(), 64);
    let mut other = episode(true);
    other.opponent_search = Some(pin("other.json", &"00".repeat(32)));
    assert!(run_receipt(&config(vec![other]), "c", 0..1).is_err());
    let mut other = episode(true);
    other.opponent = Some(ExpandedModelSourceV1 {
        checkpoint: None,
        ..g115()
    });
    assert!(run_receipt(&config(vec![other]), "c", 0..1).is_err());
}
