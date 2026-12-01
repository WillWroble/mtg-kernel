//! Training under the no-state-digest contract (lane
//! `no-digest-training-20261023`, DESIGN.md v2 section 5): the resolver, the
//! run-start conversion, continuation admission, the replay boundary, the
//! caches, and a converted run that collects, updates and resumes through
//! the driver with the per-forward check on. The train state's own checks
//! (compact equivalence, candidate refusal, worker MXCSR) are in
//! `native_policy_train_step_v1::no_state_digest_tests`.

use super::*;
use crate::expanded_deck_training_v1::loaded_source_cache_v1::{
    bypassed_for_test_v1, clear_for_test_v1, matches_for_test_v1,
};
use crate::expanded_deck_training_v1::{
    execute_v1, initialize_any_math_v1, load_expanded_inference_any_math_v1,
    load_expanded_update_inference_v1, loaded_source_cache_v1, ordered_update_preparation,
    ordinary_checkpoint_schema_v1, publish_json, trajectory_generation_v1, validate_trajectory,
    verify_collection_opponent_sources_v1, write_synthetic_fresh_source_with_parameters_v1,
    CollectionSamplerV1, ExpandedDeckListV1, ExpandedEpisodeV1, ExpandedLossSelectionV1,
    ExpandedTrainingCommandV1, ExpandedTrajectoryV1, ExpandedUpdateBackendV1, LineBUpdateOptionsV1,
    OptimizerMaskV1, UpdateBackwardExecutionV1, DEFAULT_MAX_PREPARED_TENSOR_MEBIBYTES,
    GAE_ADVANTAGE_VALUE_LOSS_IDENTITY_V1,
};
use crate::native_expanded_training_run_v1::{
    run_native_expanded_training_v1, ExpandedOpponentAssignmentV1, ExpandedRunIterationV1,
    NativeExpandedTrainingRunV1, ScheduledExpandedEpisodeV1,
};
use crate::native_flat_tensorizer_v4::NativeFlatDecisionTensorV4;
use crate::sideboard_play_policy_v1::{
    FrozenPlayObservationTransferV3, FRESH_FEATURE_IDENTITY_V3, FRESH_FEATURE_IDENTITY_V4,
};
use std::path::PathBuf;

const DIGEST: std::ops::Range<usize> = STATE_DIGEST_COLUMNS_V1;

/// One invariant violation written into a snapshot.
type SnapshotEditV1 = fn(&mut NativePolicyValueTrainSnapshotV1);

/// One edit of the 1,403-wide conversion artifact's document.
type ArtifactEditV1 = fn(&mut Value);

/// Runs `body` on a 64 MiB thread. The nested converted and base loaders
/// keep several policies in each unoptimized debug frame, beyond the default
/// test thread's stack; release frames are far smaller.
fn on_large_stack(body: fn()) {
    let run = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(body)
        .unwrap();
    if let Err(payload) = run.join() {
        std::panic::resume_unwind(payload);
    }
}

fn temp_root(label: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "no-state-digest-training-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    root.canonicalize().unwrap()
}

/// A fresh-initialization source (V4) without a checkpoint.
fn fresh_source(root: &Path) -> ExpandedModelSourceV1 {
    let identity = FRESH_FEATURE_IDENTITY_V4;
    let descriptor =
        write_synthetic_fresh_source_with_parameters_v1(&root.join("source"), identity, |_| {});
    let bytes = serde_json::to_vec(&descriptor).unwrap();
    let path = root.join("descriptor.json");
    fs::write(&path, &bytes).unwrap();
    ExpandedModelSourceV1 {
        play_import: PinnedFileV1 {
            path,
            sha256: sha(&bytes),
        },
        feature_transfer: FrozenPlayObservationTransferV3 {
            expected_feature_contract_digest: identity.feature_contract_digest.into(),
            expected_feature_encoding_digest: identity.feature_encoding_digest.into(),
        },
        checkpoint: None,
        s_learner: None,
        w_learner: None,
        e_learner: None,
        x_learner: None,
    }
}

/// An ordinary GAE checkpoint of `policy` holding `snapshot`, with
/// `input_contract` and its digest when given.
fn checkpoint_of(
    policy: &FrozenPlayPolicyV1,
    snapshot: &NativePolicyValueTrainSnapshotV1,
    input_contract: Option<InputContractRecordV1>,
) -> ExpandedCheckpointV1 {
    let identity = policy.feature_identity_v1();
    let as_bits = |rows: &[crate::native_policy_value_net_v1::NativeNamedParameterV1]| {
        rows.iter().map(ParameterBitsV1::from_native).collect()
    };
    ExpandedCheckpointV1 {
        card_semantics: None,
        schema: ordinary_checkpoint_schema_v1(policy.identity_v1()).into(),
        feature_contract_digest: match &input_contract {
            Some(_) => converted_contract_digest_v1(identity.feature_contract_digest),
            None => identity.feature_contract_digest.into(),
        },
        feature_encoding_digest: identity.feature_encoding_digest.into(),
        card_db_hash: format!("{KERNEL_CARDDB_HASH:016x}"),
        source_import: policy.identity_v1().clone(),
        state_sha256: hex(&snapshot.state_sha256_v1().unwrap()),
        e_supported: None,
        soft_q: None,
        search_targets: None,
        ex1: None,
        adam_step: snapshot.adam_step,
        scorer_bias_anchor_bits: snapshot.scorer_bias_anchor_bits,
        parameters: as_bits(&snapshot.parameters),
        first_moments: as_bits(&snapshot.first_moments),
        second_moments: as_bits(&snapshot.second_moments),
        trajectories: Vec::new(),
        loss_identity: GAE_ADVANTAGE_VALUE_LOSS_IDENTITY_V1.into(),
        gamma_bits: Some(1.0_f32.to_bits()),
        gae_lambda_bits: Some(0.9_f32.to_bits()),
        entropy_coefficient_bits: Some(0.0_f32.to_bits()),
        exploration: None,
        learning_rate_bits: 0.0003_f32.to_bits(),
        value_coefficient_bits: 0.5_f32.to_bits(),
        registry_transfer: None,
        archive_distillation: None,
        training_math: TrainingMathV1::PlatformLibm,
        input_contract,
    }
}

fn tensor_mut<'a>(
    rows: &'a mut [crate::native_policy_value_net_v1::NativeNamedParameterV1],
    name: &str,
) -> &'a mut Vec<f32> {
    &mut rows
        .iter_mut()
        .find(|parameter| parameter.name == name)
        .unwrap()
        .values
}

/// `source` with a published checkpoint whose parameters, every moment
/// (the digest columns included) and Adam step have moved.
fn with_trained_checkpoint(root: &Path, source: &ExpandedModelSourceV1) -> ExpandedModelSourceV1 {
    let (policy, state) = initialize_any_math_v1(source).unwrap();
    let mut snapshot = state.snapshot_v1().unwrap();
    snapshot.adam_step = 5;
    for list in [&mut snapshot.first_moments, &mut snapshot.second_moments] {
        for (index, value) in tensor_mut(list, STATE_ENCODER_WEIGHT)
            .iter_mut()
            .enumerate()
        {
            *value = 1.0e-4 * (1 + index % 13) as f32;
        }
    }
    tensor_mut(&mut snapshot.parameters, STATE_ENCODER_WEIGHT)[5] += 0.03125;
    tensor_mut(&mut snapshot.first_moments, "value_head.0.bias")[2] = f32::from_bits(1);
    let saved = checkpoint_of(&policy, &snapshot, None);
    let directory = root.join("parent");
    fs::create_dir_all(&directory).unwrap();
    ExpandedModelSourceV1 {
        checkpoint: Some(publish_json(&directory, "checkpoint.json", &saved).unwrap()),
        ..source.clone()
    }
}

/// Converts `source` into `out_dir` and returns the outputs and the
/// converted source.
fn convert(
    root: &Path,
    source: &ExpandedModelSourceV1,
    out_dir: &str,
) -> (NoStateDigestOutputsV1, ExpandedModelSourceV1) {
    let path = root.join(format!("{out_dir}-source.json"));
    fs::write(&path, serde_json::to_vec(source).unwrap()).unwrap();
    let outputs = convert_no_state_digest_v1(&path, &root.join(out_dir)).unwrap();
    let converted: ExpandedModelSourceV1 = read_pinned(&outputs.source).unwrap();
    (outputs, converted)
}

/// The loader's refusal of `source`.
fn refusal(source: &ExpandedModelSourceV1) -> String {
    match initialize_any_math_v1(source) {
        Ok(_) => panic!("the loader admitted the source"),
        Err(error) => error,
    }
}

fn columns(values: &[f32]) -> Vec<u32> {
    values
        .chunks_exact(STATE_ENCODER_INPUT_V1)
        .flat_map(|row| row[DIGEST].iter().map(|v| v.to_bits()))
        .collect()
}

fn kept(values: &[f32]) -> Vec<u32> {
    values
        .chunks_exact(STATE_ENCODER_INPUT_V1)
        .flat_map(|row| {
            row[..DIGEST.start]
                .iter()
                .chain(&row[DIGEST.end..])
                .map(|v| v.to_bits())
        })
        .collect()
}

#[test]
fn the_resolver_admits_exactly_the_whole_pairs_and_their_own_conversions() {
    let cards = format!("{KERNEL_CARDDB_HASH:016x}");
    let pin = PinnedFileV1 {
        path: "conversion.json".into(),
        sha256: "c".repeat(64),
    };
    let record = InputContractRecordV1::of_conversion_v1(pin.clone());
    for identity in [FRESH_FEATURE_IDENTITY_V3, FRESH_FEATURE_IDENTITY_V4] {
        let base = identity.feature_contract_digest;
        let encoding = identity.feature_encoding_digest;
        let plain = resolve_contract_v1(base, encoding, &cards, None).unwrap();
        assert_eq!(plain.generation, identity.generation);
        assert_eq!(plain.effective, EffectiveContractV1::None);
        let converted = converted_contract_digest_v1(base);
        let resolved = resolve_contract_v1(&converted, encoding, &cards, Some(&record)).unwrap();
        // A converted V4 identity dispatches as V4.
        assert_eq!(resolved.generation, identity.generation);
        assert_eq!(resolved.base_contract_digest, base);
        assert_eq!(resolved.base_encoding_digest, encoding);
        assert_eq!(
            resolved.input_contract_digest_v1(),
            Some(converted.as_str())
        );
        // The marker and the digest only together.
        assert!(resolve_contract_v1(&converted, encoding, &cards, None).is_err());
        assert!(resolve_contract_v1(base, encoding, &cards, Some(&record)).is_err());
        assert!(resolve_contract_v1(&converted, encoding, "0", Some(&record)).is_err());
        let mut other = record.clone();
        other.state_digest_columns = [123, 218];
        assert!(resolve_contract_v1(&converted, encoding, &cards, Some(&other)).is_err());
        other = record.clone();
        other.contract = "no-state-digest-v2".into();
        assert!(resolve_contract_v1(&converted, encoding, &cards, Some(&other)).is_err());
    }
    // Never across generations.
    let v3 = converted_contract_digest_v1(FRESH_FEATURE_IDENTITY_V3.feature_contract_digest);
    assert!(resolve_contract_v1(
        &v3,
        FRESH_FEATURE_IDENTITY_V4.feature_encoding_digest,
        &cards,
        Some(&record)
    )
    .is_err());
}

/// The run-start conversion keeps the Adam step, gauge anchor, training math
/// and every kept bit of the parameters and both moments, zeroes exactly the
/// digest columns, agrees with the 1,403-wide artifact, and its receipt
/// describes the converted optimizer state. A tampered artifact is refused,
/// and the loaded-source cache never holds the converted source.
#[test]
fn conversion_keeps_the_optimizer_and_every_kept_bit() {
    on_large_stack(conversion_keeps_the_optimizer_and_every_kept_bit_v1);
}

fn conversion_keeps_the_optimizer_and_every_kept_bit_v1() {
    let root = temp_root("conversion");
    let parent = with_trained_checkpoint(&root, &fresh_source(&root));
    let (outputs, converted) = convert(&root, &parent, "conversion");
    let (base_policy, base_state) = initialize_any_math_v1(&parent).unwrap();
    let (policy, state) = initialize_any_math_v1(&converted).unwrap();
    let base = base_state.snapshot_v1().unwrap();
    let after = state.snapshot_v1().unwrap();
    assert_eq!(after.adam_step, 5);
    assert_eq!(after.adam_step, base.adam_step);
    assert_eq!(after.scorer_bias_anchor_bits, base.scorer_bias_anchor_bits);
    assert_eq!(state.training_math_v1(), base_state.training_math_v1());
    assert_eq!(state.no_state_digest_columns_v1(), Some(DIGEST));
    for (a, b) in [
        (&after.parameters, &base.parameters),
        (&after.first_moments, &base.first_moments),
        (&after.second_moments, &base.second_moments),
    ] {
        for (x, y) in a.iter().zip(b) {
            if x.name == STATE_ENCODER_WEIGHT {
                assert_eq!(kept(&x.values), kept(&y.values));
                assert!(columns(&x.values).iter().all(|bits| *bits == 0));
                assert!(columns(&y.values).iter().any(|bits| *bits != 0));
            } else {
                assert_eq!(x, y);
            }
        }
    }
    assert_eq!(
        policy.input_contract_v1(),
        Some(outputs.record.converted.feature_contract_digest.as_str())
    );
    assert_eq!(
        policy.input_contract_conversion_v1(),
        Some(&outputs.conversion)
    );
    assert_eq!(
        policy.actual_model_identity_v1().model_parameter_sha256,
        outputs.record.converted.model_parameter_sha256
    );
    assert_eq!(
        base_policy
            .actual_model_identity_v1()
            .model_parameter_sha256,
        outputs.record.base.model_parameter_sha256
    );
    // The receipt describes the converted state, not the base one.
    let (_, identity) = super::super::load_expanded_inference_v1(&converted).unwrap();
    assert_eq!(
        identity.state_sha256,
        hex(&after.state_sha256_v1().unwrap())
    );
    assert_ne!(identity.state_sha256, hex(&base.state_sha256_v1().unwrap()));
    // Cached under the load's own per-forward check setting.
    let bytes = read_pinned_bytes(&converted.play_import).unwrap();
    with_check_for_test_v1(false, || {
        initialize_any_math_v1(&converted).unwrap();
        assert!(loaded_source_cache_v1::lookup_v1(&converted, &bytes, None)
            .unwrap()
            .is_some());
    });
    // The narrow artifact, edited and republished with its enclosing pins:
    // a kept bit, any tensor's shape (the 1,403-wide state encoder included)
    // and its identity members are all checked.
    let tampered = |name: &str, edit: fn(&mut Value)| {
        let mut document: Value =
            read_pinned(outputs.converted_checkpoint.as_ref().unwrap()).unwrap();
        edit(&mut document);
        let directory = root.join("tampered").join(name);
        fs::create_dir_all(&directory).unwrap();
        let mut record = outputs.record.clone();
        record.converted_checkpoint =
            Some(publish_json(&directory, "checkpoint.json", &document).unwrap());
        let import = NoStateDigestImportV1 {
            schema: IMPORT_SCHEMA_V1.into(),
            base_play_import: parent.play_import.clone(),
            conversion: publish_json(&directory, "conversion.json", &record).unwrap(),
        };
        ExpandedModelSourceV1 {
            play_import: publish_json(&directory, "import.json", &import).unwrap(),
            ..converted.clone()
        }
    };
    fn tensor<'a>(document: &'a mut Value, list: &str, name: &str) -> &'a mut Value {
        document[list]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|entry| entry["name"] == name)
            .unwrap()
    }
    // An unchanged republication is admitted.
    initialize_any_math_v1(&tampered("unchanged", |_| {})).unwrap();
    let cases: [(&str, ArtifactEditV1, &str); 9] = [
        (
            "kept-bit",
            |d| {
                tensor(d, "first_moments", STATE_ENCODER_WEIGHT)["values"][3] =
                    Value::from(1.0e-3_f32.to_bits())
            },
            "converted checkpoint differs from the converted state",
        ),
        (
            "weight-flat",
            |d| tensor(d, "parameters", STATE_ENCODER_WEIGHT)["shape"] = serde_json::json!([1]),
            "converted checkpoint tensor shape differs",
        ),
        (
            "weight-padded",
            |d| {
                tensor(d, "parameters", STATE_ENCODER_WEIGHT)["shape"][1] =
                    Value::from(STATE_ENCODER_INPUT_V1)
            },
            "converted checkpoint tensor shape differs",
        ),
        (
            "moment-shape",
            |d| {
                tensor(d, "second_moments", STATE_ENCODER_WEIGHT)["shape"] =
                    serde_json::json!([1_403, 64])
            },
            "converted checkpoint tensor shape differs",
        ),
        (
            "other-shape",
            |d| tensor(d, "parameters", "value_head.2.bias")["shape"] = serde_json::json!([1, 1]),
            "converted checkpoint tensor shape differs",
        ),
        (
            "schema",
            |d| d["schema"] = Value::from("mtg-kernel-expanded-deck-checkpoint/v1"),
            "the converted checkpoint's schema, encoding or card database differs",
        ),
        (
            "encoding",
            |d| {
                d["feature_encoding_digest"] =
                    Value::from(FRESH_FEATURE_IDENTITY_V3.feature_encoding_digest)
            },
            "the converted checkpoint's schema, encoding or card database differs",
        ),
        (
            "cards",
            |d| d["card_db_hash"] = Value::from("0000000000000000"),
            "the converted checkpoint's schema, encoding or card database differs",
        ),
        (
            "contract",
            |d| d["input_contract"]["state_digest_columns"] = serde_json::json!([123, 218]),
            "the converted checkpoint names another base state or optimizer",
        ),
    ];
    for (name, edit, expected) in cases {
        assert_eq!(refusal(&tampered(name, edit)), expected, "{name}");
    }
    // A missing identity member is refused by the artifact's reader.
    for (name, member) in [
        ("no-schema", "schema"),
        ("no-encoding", "feature_encoding_digest"),
        ("no-cards", "card_db_hash"),
    ] {
        let source = tampered(name, |_| {});
        let conversion: NoStateDigestConversionV1 = read_pinned(
            &read_pinned::<NoStateDigestImportV1>(&source.play_import)
                .unwrap()
                .conversion,
        )
        .unwrap();
        let pin = conversion.converted_checkpoint.clone().unwrap();
        let mut document: Value = read_pinned(&pin).unwrap();
        document.as_object_mut().unwrap().remove(member);
        // Republish the edited artifact through the record and the import.
        let directory = pin.path.parent().unwrap();
        let mut record = conversion.clone();
        record.converted_checkpoint =
            Some(publish_json(directory, "checkpoint-edited.json", &document).unwrap());
        let import = NoStateDigestImportV1 {
            schema: IMPORT_SCHEMA_V1.into(),
            base_play_import: parent.play_import.clone(),
            conversion: publish_json(directory, "conversion-repinned.json", &record).unwrap(),
        };
        let source = ExpandedModelSourceV1 {
            play_import: publish_json(directory, "import-repinned.json", &import).unwrap(),
            ..converted.clone()
        };
        assert!(
            refusal(&source).contains(member),
            "{name}: {}",
            refusal(&source)
        );
    }
    fs::remove_dir_all(root).unwrap();
}

/// A continuation admits only a checkpoint of this exact conversion with +0.0
/// W/m/v digest columns and no -0.0 bias, and an ordinary source refuses a
/// converted checkpoint.
#[test]
fn continuation_admits_only_this_conversion_with_clean_columns() {
    on_large_stack(continuation_admits_only_this_conversion_with_clean_columns_v1);
}

fn continuation_admits_only_this_conversion_with_clean_columns_v1() {
    let root = temp_root("continuation");
    let parent = with_trained_checkpoint(&root, &fresh_source(&root));
    let (outputs, converted) = convert(&root, &parent, "conversion-a");
    let (_, other) = convert(&root, &parent, "conversion-b");
    assert_ne!(converted.play_import, other.play_import);
    let (policy, state) = initialize_any_math_v1(&converted).unwrap();
    let record = policy_contract_record_v1(&policy).unwrap().unwrap();
    assert_eq!(record.conversion, outputs.conversion);
    // A trained continuation: moved kept parameters, moments and step.
    let mut trained = state.snapshot_v1().unwrap();
    trained.adam_step += 1;
    tensor_mut(&mut trained.parameters, STATE_ENCODER_WEIGHT)[7] -= 0.0625;
    tensor_mut(&mut trained.second_moments, STATE_ENCODER_WEIGHT)[300] = 2.0e-5;
    let directory = root.join("trained");
    fs::create_dir_all(&directory).unwrap();
    let publish = |name: &str, saved: &ExpandedCheckpointV1| ExpandedModelSourceV1 {
        checkpoint: Some(publish_json(&directory, name, saved).unwrap()),
        ..converted.clone()
    };
    let saved = checkpoint_of(&policy, &trained, Some(record.clone()));
    let continuation = publish("checkpoint.json", &saved);
    let (resumed_policy, resumed) = initialize_any_math_v1(&continuation).unwrap();
    assert_eq!(resumed.snapshot_v1().unwrap(), trained);
    assert_eq!(resumed.no_state_digest_columns_v1(), Some(DIGEST));
    assert_eq!(
        policy_contract_record_v1(&resumed_policy).unwrap(),
        Some(record.clone())
    );
    // Through the update's loader with its input binding.
    let identity =
        super::super::load_expanded_update_inference_v1(&continuation, &[], 0.0003, 0.5).unwrap();
    assert_eq!(identity.state_sha256, saved.state_sha256);
    assert!(
        super::super::load_expanded_update_inference_v1(&continuation, &[], 0.0001, 0.5).is_err()
    );

    // The same checkpoint through the ordinary import, and through another
    // conversion of the same import.
    let ordinary = ExpandedModelSourceV1 {
        play_import: parent.play_import.clone(),
        ..continuation.clone()
    };
    assert_eq!(
        refusal(&ordinary),
        "record and model no-state-digest contracts differ"
    );
    let crossed = ExpandedModelSourceV1 {
        play_import: other.play_import.clone(),
        ..continuation.clone()
    };
    assert_eq!(
        refusal(&crossed),
        "the checkpoint belongs to another no-state-digest conversion"
    );
    // An unconverted checkpoint through the converted import.
    let (base_policy, base_state) = initialize_any_math_v1(&parent).unwrap();
    let mut unconverted = base_state.snapshot_v1().unwrap();
    unconverted.adam_step += 1;
    let plain = publish(
        "unconverted.json",
        &checkpoint_of(&base_policy, &unconverted, None),
    );
    assert_eq!(
        refusal(&plain),
        "an unconverted checkpoint does not continue a no-state-digest source"
    );
    // An explicit null member is not absence: refused, as the strict reader
    // refused the then unknown member.
    let mut document =
        serde_json::to_value(checkpoint_of(&base_policy, &unconverted, None)).unwrap();
    assert!(document.get("input_contract").is_none());
    assert!(serde_json::from_value::<ExpandedCheckpointV1>(document.clone()).is_ok());
    document["input_contract"] = Value::Null;
    assert!(serde_json::from_value::<ExpandedCheckpointV1>(document.clone()).is_err());
    let null_member = ExpandedModelSourceV1 {
        checkpoint: Some(publish_json(&directory, "null-member.json", &document).unwrap()),
        ..parent.clone()
    };
    assert!(
        refusal(&null_member).contains("null"),
        "{}",
        refusal(&null_member)
    );
    // The marker with the base digest.
    let mut relabelled = saved.clone();
    relabelled.feature_contract_digest = base_policy
        .feature_identity_v1()
        .feature_contract_digest
        .into();
    assert_eq!(
        refusal(&publish("relabelled.json", &relabelled)),
        "successor feature identity differs from its no-state-digest contract"
    );
    // Dirty columns and a -0.0 bias, never repaired.
    let cases: [(&str, SnapshotEditV1, &str); 5] = [
        (
            "w.json",
            |s| tensor_mut(&mut s.parameters, STATE_ENCODER_WEIGHT)[130] = 0.25,
            "no-state-digest contract: a stored state-digest parameter column is not +0.0",
        ),
        (
            "w-negative-zero.json",
            |s| tensor_mut(&mut s.parameters, STATE_ENCODER_WEIGHT)[1_499 + 200] = -0.0,
            "no-state-digest contract: a stored state-digest parameter column is not +0.0",
        ),
        (
            "m.json",
            |s| tensor_mut(&mut s.first_moments, STATE_ENCODER_WEIGHT)[123] = -0.0,
            "no-state-digest contract: a stored state-digest first moment column is not +0.0",
        ),
        (
            "v.json",
            |s| tensor_mut(&mut s.second_moments, STATE_ENCODER_WEIGHT)[218] = 1.0e-9,
            "no-state-digest contract: a stored state-digest second moment column is not +0.0",
        ),
        (
            "bias.json",
            |s| tensor_mut(&mut s.parameters, STATE_ENCODER_BIAS)[4] = -0.0,
            "a state encoder bias of -0.0 has no exact no-state-digest conversion",
        ),
    ];
    for (name, mutate, expected) in cases {
        let mut dirty = trained.clone();
        mutate(&mut dirty);
        let source = publish(name, &checkpoint_of(&policy, &dirty, Some(record.clone())));
        assert_eq!(refusal(&source), expected, "{name}");
    }
    fs::remove_dir_all(root).unwrap();
}

/// A base that cannot train (here a fresh registry-transfer source) keeps
/// the inference-only install that predates training: it converts and loads
/// for inference with the contract, and the training loader refuses it
/// before loading anything else.
#[test]
fn inference_only_bases_keep_the_converted_inference_install() {
    on_large_stack(inference_only_bases_keep_the_converted_inference_install_v1);
}

fn inference_only_bases_keep_the_converted_inference_install_v1() {
    let root = temp_root("inference-only");
    let fixture =
        crate::expanded_deck_training_v1::fresh_registry_transfer_source::tests::fixture();
    let (outputs, converted) = convert(&root, &fixture.source, "conversion");
    assert!(outputs.converted_checkpoint.is_none());
    let (policy, identity) = super::super::load_expanded_inference_v1(&converted).unwrap();
    assert_eq!(
        policy.input_contract_v1(),
        Some(outputs.record.converted.feature_contract_digest.as_str())
    );
    assert_eq!(
        identity.model.model_parameter_sha256,
        outputs.record.converted.model_parameter_sha256
    );
    // No training records: the contract names no conversion.
    assert_eq!(policy.input_contract_conversion_v1(), None);
    assert_eq!(
        refusal(&converted),
        "this no-state-digest source's base is inference-only and does not train"
    );
    drop(fixture);
    fs::remove_dir_all(root).unwrap();
}

/// A published continuation of `converted`: moved kept parameters, moments
/// and step, under its contract member.
fn with_continuation(
    root: &Path,
    converted: &ExpandedModelSourceV1,
    name: &str,
) -> ExpandedModelSourceV1 {
    let (policy, state) = initialize_any_math_v1(converted).unwrap();
    let mut trained = state.snapshot_v1().unwrap();
    trained.adam_step += 1;
    tensor_mut(&mut trained.parameters, STATE_ENCODER_WEIGHT)[9] += 0.125;
    tensor_mut(&mut trained.first_moments, STATE_ENCODER_WEIGHT)[400] = -3.0e-4;
    let record = policy_contract_record_v1(&policy).unwrap();
    let directory = root.join(name);
    fs::create_dir_all(&directory).unwrap();
    ExpandedModelSourceV1 {
        checkpoint: Some(
            publish_json(
                &directory,
                "checkpoint.json",
                &checkpoint_of(&policy, &trained, record),
            )
            .unwrap(),
        ),
        ..converted.clone()
    }
}

/// Two loads agree exactly: state, model, contract, conversion, check model
/// and receipt.
fn assert_same_converted_load(
    actual: &(FrozenPlayPolicyV1, NativePolicyValueTrainStateV1),
    expected: &(FrozenPlayPolicyV1, NativePolicyValueTrainStateV1),
    source: &ExpandedModelSourceV1,
) {
    let ((policy, state), (expected_policy, expected_state)) = (actual, expected);
    assert_eq!(
        state.snapshot_v1().unwrap(),
        expected_state.snapshot_v1().unwrap()
    );
    assert_eq!(state.training_math_v1(), expected_state.training_math_v1());
    assert_eq!(
        state.no_state_digest_columns_v1(),
        expected_state.no_state_digest_columns_v1()
    );
    assert_eq!(
        policy.actual_model_identity_v1(),
        expected_policy.actual_model_identity_v1()
    );
    assert_eq!(policy.identity_v1(), expected_policy.identity_v1());
    assert_eq!(
        policy.input_contract_v1(),
        expected_policy.input_contract_v1()
    );
    assert_eq!(
        policy.input_contract_conversion_v1(),
        expected_policy.input_contract_conversion_v1()
    );
    assert_eq!(
        policy.no_state_digest_check_v1(),
        expected_policy.no_state_digest_check_v1()
    );
    assert_eq!(
        super::super::inference_identity_v1(source, policy, state).unwrap(),
        super::super::inference_identity_v1(source, expected_policy, expected_state).unwrap()
    );
    policy.duplicate_loaded_v1().unwrap();
}

/// The loaded-source cache serves converted run starts and continuations:
/// a hit equals a full load, binds the update's inputs, matches only the
/// per-forward check setting it loaded under, and a changed or missing
/// input fails a hit with the full load's error.
#[test]
fn converted_loads_are_served_exactly_by_the_loaded_source_cache() {
    on_large_stack(converted_loads_are_served_exactly_by_the_loaded_source_cache_v1);
}

fn converted_loads_are_served_exactly_by_the_loaded_source_cache_v1() {
    let root = temp_root("loaded-cache");
    let parent = with_trained_checkpoint(&root, &fresh_source(&root));
    let (outputs, converted) = convert(&root, &parent, "conversion");
    let continuation = with_continuation(&root, &converted, "continuation");
    let base_descriptor: super::super::ExpandedFreshInitializationSourceV1 =
        read_pinned(&parent.play_import).unwrap();
    for check in [false, true] {
        with_check_for_test_v1(check, || {
            for source in [&converted, &continuation] {
                let full = bypassed_for_test_v1(|| initialize_any_math_v1(source)).unwrap();
                assert_eq!(full.0.no_state_digest_check_v1(), check);
                let first = initialize_any_math_v1(source).unwrap();
                let before = matches_for_test_v1();
                let second = initialize_any_math_v1(source).unwrap();
                assert_eq!(matches_for_test_v1(), before + 1, "a converted hit");
                assert_same_converted_load(&first, &full, source);
                assert_same_converted_load(&second, &full, source);
            }
        });
    }
    with_check_for_test_v1(false, || {
        // An entry kept under the check is not served without it.
        let before = matches_for_test_v1();
        let (policy, _) = initialize_any_math_v1(&continuation).unwrap();
        assert!(!policy.no_state_digest_check_v1());
        assert!(
            matches_for_test_v1() <= before + 1,
            "at most the base's own hit"
        );
        // The update's input binding, on a hit as on a full load.
        let load = |learning_rate: f32| {
            load_expanded_update_inference_v1(&continuation, &[], learning_rate, 0.5)
        };
        let full = bypassed_for_test_v1(|| load(0.0003)).unwrap();
        let before = matches_for_test_v1();
        assert_eq!(load(0.0003).unwrap(), full);
        assert_eq!(matches_for_test_v1(), before + 1);
        let full = bypassed_for_test_v1(|| load(0.0001)).unwrap_err();
        let before = matches_for_test_v1();
        assert_eq!(load(0.0001).unwrap_err(), full);
        assert_eq!(matches_for_test_v1(), before + 1);
        assert_eq!(full, "checkpoint inputs or optimizer settings differ");
        // A run start with update inputs loads in full, with its result.
        let load = || load_expanded_update_inference_v1(&converted, &[], 0.0003, 0.5);
        assert_eq!(load(), bypassed_for_test_v1(load));

        // Every input of a converted load: a changed or missing file fails a
        // hit with exactly the full load's error.
        let files = [
            (
                &converted,
                outputs.converted_checkpoint.clone().unwrap().path,
            ),
            (&converted, outputs.conversion.path.clone()),
            (&continuation, outputs.conversion.path.clone()),
            (&continuation, parent.play_import.path.clone()),
            (&continuation, base_descriptor.parameters.path.clone()),
            (&continuation, base_descriptor.initialization.path.clone()),
            (&continuation, parent.checkpoint.clone().unwrap().path),
            (&continuation, continuation.checkpoint.clone().unwrap().path),
        ];
        for (source, path) in files {
            let reference = initialize_any_math_v1(source).unwrap();
            let original = fs::read(&path).unwrap();
            let mut changed = original.clone();
            changed[original.len() / 2] ^= 1;
            for (label, bytes) in [("changed", Some(changed)), ("missing", None)] {
                match bytes {
                    Some(bytes) => fs::write(&path, bytes).unwrap(),
                    None => fs::remove_file(&path).unwrap(),
                }
                let full = bypassed_for_test_v1(|| refusal(source));
                let before = matches_for_test_v1();
                let cached = refusal(source);
                assert_eq!(
                    matches_for_test_v1(),
                    before + 1,
                    "{label} {}",
                    path.display()
                );
                assert_eq!(cached, full, "{label} {}", path.display());
                fs::write(&path, &original).unwrap();
            }
            let before = matches_for_test_v1();
            let restored = initialize_any_math_v1(source).unwrap();
            assert_eq!(matches_for_test_v1(), before + 1);
            assert_same_converted_load(&restored, &reference, source);
        }
    });
    fs::remove_dir_all(root).unwrap();
}

/// A converted opponent whose base trains is verified at the collection
/// boundary and then served by the process opponent cache, like an ordinary
/// one: a hit equals a full load, matches only its per-forward check
/// setting, and a changed input fails the boundary check.
#[test]
fn converted_opponents_are_verified_and_served_exactly_by_the_opponent_cache() {
    on_large_stack(converted_opponents_are_verified_and_served_exactly_by_the_opponent_cache_v1);
}

fn converted_opponents_are_verified_and_served_exactly_by_the_opponent_cache_v1() {
    let root = temp_root("opponent-cache");
    let parent = with_trained_checkpoint(&root, &fresh_source(&root));
    let (outputs, converted) = convert(&root, &parent, "conversion");
    let continuation = with_continuation(&root, &converted, "continuation");
    for source in [&converted, &continuation] {
        let episodes = vec![episode("opponent", 2_026_102_401, Some(source.clone()))];
        assert_eq!(
            verify_collection_opponent_sources_v1(&episodes).unwrap(),
            vec![source.clone()]
        );
        with_check_for_test_v1(false, || {
            let (first, _) =
                ordered_update_preparation::load_opponent_cached_v1(source, true).unwrap();
            let (second, hit) =
                ordered_update_preparation::load_opponent_cached_v1(source, true).unwrap();
            assert!(hit);
            let full =
                bypassed_for_test_v1(|| load_expanded_inference_any_math_v1(source)).unwrap();
            for loaded in [&first, &second] {
                assert_eq!(loaded.behavior.identity, full.1);
                assert_eq!(
                    loaded.policy.actual_model_identity_v1(),
                    full.0.actual_model_identity_v1()
                );
                assert_eq!(
                    loaded.policy.input_contract_v1(),
                    full.0.input_contract_v1()
                );
                assert_eq!(
                    loaded.policy.input_contract_conversion_v1(),
                    full.0.input_contract_conversion_v1()
                );
                assert!(!loaded.policy.no_state_digest_check_v1());
            }
        });
        with_check_for_test_v1(true, || {
            let (loaded, hit) =
                ordered_update_preparation::load_opponent_cached_v1(source, true).unwrap();
            assert!(
                !hit,
                "an entry kept without the check is not served with it"
            );
            assert!(loaded.policy.no_state_digest_check_v1());
        });
    }
    // A changed input fails the boundary check, as it fails a full load.
    let episodes = vec![episode("opponent", 2_026_102_401, Some(converted.clone()))];
    for path in [
        outputs.converted_checkpoint.clone().unwrap().path,
        outputs.conversion.path.clone(),
        parent.checkpoint.clone().unwrap().path,
    ] {
        let original = fs::read(&path).unwrap();
        let mut changed = original.clone();
        changed[original.len() / 2] ^= 1;
        fs::write(&path, changed).unwrap();
        assert!(verify_collection_opponent_sources_v1(&episodes).is_err());
        assert!(bypassed_for_test_v1(|| load_expanded_inference_any_math_v1(&converted)).is_err());
        fs::write(&path, &original).unwrap();
    }
    assert_eq!(
        verify_collection_opponent_sources_v1(&episodes).unwrap(),
        vec![converted.clone()]
    );
    fs::remove_dir_all(root).unwrap();
}

/// `parent` with a published phase-1 archive-distillation checkpoint over
/// its checkpoint: the parent's optimizer state, moved parameters. Its full
/// load reads the named parent.
fn with_phase1_checkpoint(root: &Path, parent: &ExpandedModelSourceV1) -> ExpandedModelSourceV1 {
    use crate::expanded_deck_training_v1::archive_distillation_v1::{
        ArchiveDistillationArmV1, ArchiveDistillationProvenanceV1, PHASE1_LOSS_IDENTITY_V1,
    };
    let parent_pin = parent.checkpoint.clone().unwrap();
    let parent_saved: ExpandedCheckpointV1 = read_pinned(&parent_pin).unwrap();
    // A phase-1 checkpoint: the parent's optimizer state, moved parameters.
    let (policy, state) = initialize_any_math_v1(parent).unwrap();
    let mut snapshot = state.snapshot_v1().unwrap();
    tensor_mut(&mut snapshot.parameters, "value_head.2.bias")[0] += 0.0625;
    let mut phase1 = checkpoint_of(&policy, &snapshot, None);
    phase1.loss_identity = PHASE1_LOSS_IDENTITY_V1.into();
    phase1.gamma_bits = None;
    phase1.gae_lambda_bits = None;
    phase1.entropy_coefficient_bits = None;
    phase1.learning_rate_bits = 1e-4_f32.to_bits();
    phase1.value_coefficient_bits = 0.0_f32.to_bits();
    let pin = |name: &str, fill: char| PinnedFileV1 {
        path: root.join(name),
        sha256: fill.to_string().repeat(64),
    };
    phase1.archive_distillation = Some(ArchiveDistillationProvenanceV1 {
        method: "spy-archive-distillation-phase1-v1".into(),
        lineage: "r1".into(),
        arm: ArchiveDistillationArmV1::Uniform,
        parent: parent_pin.clone(),
        parent_state_sha256: parent_saved.state_sha256.clone(),
        games: pin("games.jsonl", 'd'),
        archive_sources: vec![pin("ARCHIVE.jsonl", '5')],
        bank: pin("bank.json", 'e'),
        bank_rows_sha256: "f".repeat(64),
        anchor_sha256: "1".repeat(64),
        steps: 1,
        learning_rate_bits: 1e-4_f32.to_bits(),
        phase1_state_sha256: "2".repeat(64),
        runtime_commit: "test".into(),
        cell: None,
        update_scope: Default::default(),
        rules_pathway: None,
    });
    let directory = root.join("phase1");
    fs::create_dir_all(&directory).unwrap();
    ExpandedModelSourceV1 {
        checkpoint: Some(publish_json(&directory, "checkpoint.json", &phase1).unwrap()),
        ..parent.clone()
    }
}

/// A converted source over a phase-1 archive-distillation base checkpoint
/// (whose full load reads its named parent) is never served by either
/// cache: its run start and its continuation load in full every time, the
/// collection boundary leaves it to the full loader, and a corrupted or
/// deleted parent is refused exactly as a full load refuses it.
#[test]
fn archive_distillation_bases_always_load_in_full() {
    on_large_stack(archive_distillation_bases_always_load_in_full_v1);
}

fn archive_distillation_bases_always_load_in_full_v1() {
    let root = temp_root("archive-base");
    let parent = with_trained_checkpoint(&root, &fresh_source(&root));
    let parent_pin = parent.checkpoint.clone().unwrap();
    let base = with_phase1_checkpoint(&root, &parent);
    initialize_any_math_v1(&base).unwrap();
    let (_, converted) = convert(&root, &base, "conversion");
    let continuation = with_continuation(&root, &converted, "continuation");
    let corrupt = |action: &str| {
        let original = fs::read(&parent_pin.path).unwrap();
        match action {
            "changed" => {
                let mut changed = original.clone();
                changed[original.len() / 2] ^= 1;
                fs::write(&parent_pin.path, changed).unwrap();
            }
            _ => fs::remove_file(&parent_pin.path).unwrap(),
        }
        original
    };
    with_check_for_test_v1(false, || {
        for source in [&converted, &continuation] {
            let bytes = read_pinned_bytes(&source.play_import).unwrap();
            let reference = initialize_any_math_v1(source).unwrap();
            let before = matches_for_test_v1();
            let again = initialize_any_math_v1(source).unwrap();
            assert_eq!(matches_for_test_v1(), before, "no cache served it");
            assert_same_converted_load(&again, &reference, source);
            assert!(loaded_source_cache_v1::lookup_v1(source, &bytes, None)
                .unwrap()
                .is_none());
            // The collection boundary leaves it to the full loader.
            let episodes = vec![episode("archive", 2_026_102_501, Some(source.clone()))];
            let verified = verify_collection_opponent_sources_v1(&episodes).unwrap();
            assert!(verified.is_empty());
            let opponents = || super::super::OpponentCacheV1::for_collection(verified.clone());
            opponents().load(source).unwrap();
            // An unverified full load: the collection cache alone holds the
            // model, and charges it.
            let mut collection = opponents();
            let loaded = collection.load(source).unwrap();
            let model_bytes =
                super::super::opponent_cache_diagnostics_v1::model_bytes_v1(&loaded.policy).1;
            let expected = super::super::collection_entry_standalone_charge_v1(loaded);
            assert!(model_bytes > 0);
            assert_eq!(collection.charged_bytes, expected);
            drop(collection);
            // An unverifiable source: serial replay loads it through the
            // process cache, which cannot re-verify it and keeps nothing, so
            // the replay cache alone holds the model, and charges it.
            let process =
                &super::super::opponent_cache_diagnostics_v1::counters_v1().process_opponent;
            let unverifiable_before = process.not_kept_unverifiable.get();
            let mut replay = super::super::OpponentCacheV1::for_replay_v1();
            let replayed = replay.load(source).unwrap();
            let expected = super::super::collection_entry_standalone_charge_v1(replayed);
            assert!(process.not_kept_unverifiable.get() > unverifiable_before);
            assert!(!super::super::ordered_update_preparation::holds_source_v1(
                source
            ));
            assert_eq!(replay.charged_bytes, expected);
            drop(replay);
            for action in ["changed", "missing"] {
                let original = corrupt(action);
                let full = bypassed_for_test_v1(|| refusal(source));
                assert_eq!(refusal(source), full, "{action}");
                let opponent = match opponents().load(source) {
                    Ok(_) => panic!("{action}: the opponent loaded"),
                    Err(error) => error,
                };
                let full_opponent =
                    match bypassed_for_test_v1(|| load_expanded_inference_any_math_v1(source)) {
                        Ok(_) => panic!("{action}: the full opponent load succeeded"),
                        Err(error) => error,
                    };
                assert_eq!(opponent, full_opponent, "{action}");
                fs::write(&parent_pin.path, &original).unwrap();
            }
            assert_same_converted_load(
                &initialize_any_math_v1(source).unwrap(),
                &reference,
                source,
            );
        }
    });
    fs::remove_dir_all(root).unwrap();
}

/// The full opponent load's error for `source`.
fn opponent_refusal(source: &ExpandedModelSourceV1) -> String {
    match bypassed_for_test_v1(|| load_expanded_inference_any_math_v1(source)) {
        Ok(_) => panic!("the full opponent load succeeded"),
        Err(error) => error,
    }
}

/// A prepared update's opponent cache hit rereads every file a full load
/// reads and compares the verified bytes: the entry holds exactly those
/// files, a hit equals a full load, a changed or deleted file is a miss
/// whose load refuses with exactly the full load's error, and the restored
/// bytes are served again. Fresh, trained, converted run start and
/// continuation sources alike.
#[test]
fn prepared_opponent_hits_reverify_every_file_a_full_load_reads() {
    on_large_stack(prepared_opponent_hits_reverify_every_file_a_full_load_reads_v1);
}

fn prepared_opponent_hits_reverify_every_file_a_full_load_reads_v1() {
    let root = temp_root("opponent-revalidate");
    let fresh = fresh_source(&root);
    let trained = with_trained_checkpoint(&root, &fresh);
    let (outputs, converted) = convert(&root, &trained, "conversion");
    let continuation = with_continuation(&root, &converted, "continuation");
    let descriptor: super::super::ExpandedFreshInitializationSourceV1 =
        read_pinned(&fresh.play_import).unwrap();
    let fresh_files = vec![
        fresh.play_import.path.clone(),
        descriptor.initialization.path.clone(),
        descriptor.parameters.path.clone(),
    ];
    let trained_files = [
        fresh_files.clone(),
        vec![trained.checkpoint.clone().unwrap().path],
    ]
    .concat();
    let base_files = [
        vec![
            converted.play_import.path.clone(),
            outputs.conversion.path.clone(),
        ],
        trained_files.clone(),
    ]
    .concat();
    let cases = [
        (&fresh, fresh_files),
        (&trained, trained_files),
        (
            &converted,
            [
                base_files.clone(),
                vec![outputs.converted_checkpoint.clone().unwrap().path],
            ]
            .concat(),
        ),
        (
            &continuation,
            [
                base_files,
                vec![continuation.checkpoint.clone().unwrap().path],
            ]
            .concat(),
        ),
    ];
    let load = |source: &ExpandedModelSourceV1| {
        ordered_update_preparation::load_opponent_cached_v1(source, true)
    };
    with_check_for_test_v1(false, || {
        for (source, files) in cases {
            // The entry keeps exactly the pinned files a full load reads.
            let mut kept: Vec<PathBuf> = super::super::opponent_cache_pins_v1(source)
                .unwrap()
                .unwrap()
                .into_iter()
                .map(|file| file.pin.path)
                .collect();
            kept.sort();
            let mut expected = files.clone();
            expected.sort();
            assert_eq!(kept, expected);
            let full =
                bypassed_for_test_v1(|| load_expanded_inference_any_math_v1(source)).unwrap();
            load(source).unwrap();
            let (hit_load, hit) = load(source).unwrap();
            assert!(hit);
            assert_eq!(hit_load.behavior.identity, full.1);
            assert_eq!(
                hit_load.policy.actual_model_identity_v1(),
                full.0.actual_model_identity_v1()
            );
            assert_eq!(
                hit_load.policy.input_contract_v1(),
                full.0.input_contract_v1()
            );
            for path in &files {
                let original = fs::read(path).unwrap();
                let mut changed = original.clone();
                changed[original.len() / 2] ^= 1;
                for (label, bytes) in [("changed", Some(changed)), ("missing", None)] {
                    match bytes {
                        Some(bytes) => fs::write(path, bytes).unwrap(),
                        None => fs::remove_file(path).unwrap(),
                    }
                    let error = match load(source) {
                        Ok(_) => panic!("{label} {}: a hit served it", path.display()),
                        Err(error) => error,
                    };
                    assert_eq!(
                        error,
                        opponent_refusal(source),
                        "{label} {}",
                        path.display()
                    );
                    fs::write(path, &original).unwrap();
                }
                let (restored, hit) = load(source).unwrap();
                assert!(hit, "restored {}", path.display());
                assert_eq!(restored.behavior.identity, full.1);
            }
        }
    });
    fs::remove_dir_all(root).unwrap();
}

/// An unconverted phase-1 archive-distillation opponent (whose full load
/// reads its named parent) stays out of the opponent cache: the collection
/// boundary leaves it to the full loader, a prepared update never keeps it,
/// and a changed or deleted parent is refused on both paths exactly as a
/// full load refuses it.
#[test]
fn archive_distillation_opponents_always_load_in_full() {
    on_large_stack(archive_distillation_opponents_always_load_in_full_v1);
}

fn archive_distillation_opponents_always_load_in_full_v1() {
    let root = temp_root("archive-opponent");
    let parent = with_trained_checkpoint(&root, &fresh_source(&root));
    let parent_pin = parent.checkpoint.clone().unwrap();
    let phase1 = with_phase1_checkpoint(&root, &parent);
    let episodes = vec![episode("archive", 2_026_102_401, Some(phase1.clone()))];
    with_check_for_test_v1(false, || {
        let verified = verify_collection_opponent_sources_v1(&episodes).unwrap();
        assert!(verified.is_empty());
        assert!(super::super::opponent_cache_pins_v1(&phase1)
            .unwrap()
            .is_none());
        let full = bypassed_for_test_v1(|| load_expanded_inference_any_math_v1(&phase1)).unwrap();
        for _ in 0..2 {
            let (loaded, hit) =
                ordered_update_preparation::load_opponent_cached_v1(&phase1, true).unwrap();
            assert!(!hit);
            assert_eq!(loaded.behavior.identity, full.1);
        }
        assert!(!ordered_update_preparation::holds_source_v1(&phase1));
        let opponents = || super::super::OpponentCacheV1::for_collection(verified.clone());
        opponents().load(&phase1).unwrap();
        let original = fs::read(&parent_pin.path).unwrap();
        let mut changed = original.clone();
        changed[original.len() / 2] ^= 1;
        for (label, bytes) in [("changed", Some(changed)), ("missing", None)] {
            match bytes {
                Some(bytes) => fs::write(&parent_pin.path, bytes).unwrap(),
                None => fs::remove_file(&parent_pin.path).unwrap(),
            }
            let full = opponent_refusal(&phase1);
            let prepared = match ordered_update_preparation::load_opponent_cached_v1(&phase1, true)
            {
                Ok(_) => panic!("{label}: the prepared opponent loaded"),
                Err(error) => error,
            };
            assert_eq!(prepared, full, "{label}");
            let collected = match opponents().load(&phase1) {
                Ok(_) => panic!("{label}: the collection opponent loaded"),
                Err(error) => error,
            };
            assert_eq!(collected, full, "{label}");
            // The boundary still leaves it to the full loader.
            fs::write(&parent_pin.path, &original).unwrap();
            assert!(verify_collection_opponent_sources_v1(&episodes)
                .unwrap()
                .is_empty());
        }
    });
    fs::remove_dir_all(root).unwrap();
}

/// A continuation over a verified base starts from the base cache's
/// installed base policy: it equals a full load under both check settings,
/// a loaded-source hit and the collection boundary pass the base checks by
/// comparing bytes, an entry serves only its own check setting, and a
/// changed or deleted base file (conversion record, base import,
/// initialization manifest, parameters, base checkpoint) sends the load to
/// the full path, which refuses with exactly its own error.
#[test]
fn converted_bases_are_served_exactly_by_the_base_cache() {
    on_large_stack(converted_bases_are_served_exactly_by_the_base_cache_v1);
}

fn converted_bases_are_served_exactly_by_the_base_cache_v1() {
    let hits = base_cache_v1::hits_for_test_v1;
    let root = temp_root("base-cache");
    let parent = with_trained_checkpoint(&root, &fresh_source(&root));
    let (outputs, converted) = convert(&root, &parent, "conversion");
    let first = with_continuation(&root, &converted, "first");
    let second = with_continuation(&root, &converted, "second");
    let base_descriptor: super::super::ExpandedFreshInitializationSourceV1 =
        read_pinned(&parent.play_import).unwrap();
    // Without the run start entry `with_continuation` kept.
    base_cache_v1::clear_for_test_v1();
    for check in [false, true] {
        with_check_for_test_v1(check, || {
            clear_for_test_v1();
            // A full load of one continuation keeps the installed base.
            // An entry kept under the other setting is not served.
            let full = bypassed_for_test_v1(|| initialize_any_math_v1(&first)).unwrap();
            assert_eq!(full.0.no_state_digest_check_v1(), check);
            let before = hits();
            let loaded = initialize_any_math_v1(&first).unwrap();
            assert_eq!(hits(), before);
            assert_same_converted_load(&loaded, &full, &first);
            // Another continuation starts from it, exactly.
            let full = bypassed_for_test_v1(|| initialize_any_math_v1(&second)).unwrap();
            let before = hits();
            let from_base = initialize_any_math_v1(&second).unwrap();
            assert_eq!(hits(), before + 1, "a base cache hit");
            assert_same_converted_load(&from_base, &full, &second);
            // Its loaded-source hit and the collection boundary compare
            // the base bytes instead of hashing them.
            let (before, matches) = (hits(), matches_for_test_v1());
            assert_same_converted_load(&initialize_any_math_v1(&second).unwrap(), &full, &second);
            assert_eq!((hits(), matches_for_test_v1()), (before + 1, matches + 1));
            let episodes = vec![episode("base", 2_026_102_601, Some(second.clone()))];
            let before = hits();
            assert_eq!(
                verify_collection_opponent_sources_v1(&episodes).unwrap(),
                vec![second.clone()]
            );
            assert_eq!(hits(), before + 1);
        });
    }
    with_check_for_test_v1(false, || {
        // Every base file: a changed or deleted copy is a miss, and the
        // full path refuses with its own error.
        let files = [
            outputs.conversion.path.clone(),
            parent.play_import.path.clone(),
            base_descriptor.initialization.path.clone(),
            base_descriptor.parameters.path.clone(),
            parent.checkpoint.clone().unwrap().path,
        ];
        for path in files {
            clear_for_test_v1();
            let reference = initialize_any_math_v1(&second).unwrap();
            let original = fs::read(&path).unwrap();
            let mut changed = original.clone();
            changed[original.len() / 2] ^= 1;
            for (label, bytes) in [("changed", Some(changed)), ("missing", None)] {
                match bytes {
                    Some(bytes) => fs::write(&path, bytes).unwrap(),
                    None => fs::remove_file(&path).unwrap(),
                }
                let full = bypassed_for_test_v1(|| refusal(&first));
                clear_for_test_v1();
                let before = hits();
                assert_eq!(refusal(&first), full, "{label} {}", path.display());
                assert_eq!(hits(), before, "{label} {}", path.display());
                fs::write(&path, &original).unwrap();
            }
            // The restored bytes are served from the base again.
            clear_for_test_v1();
            let before = hits();
            let restored = initialize_any_math_v1(&second).unwrap();
            assert_eq!(hits(), before + 1);
            assert_same_converted_load(&restored, &reference, &second);
        }
    });
    fs::remove_dir_all(root).unwrap();
}

/// A base file replaced by an oversized file or by a non-regular one (a
/// directory at its path) is a base cache miss that reads none of it, and
/// the full path refuses with exactly its own error.
#[test]
fn base_cache_misses_unread_oversized_and_non_regular_replacements() {
    on_large_stack(base_cache_misses_unread_oversized_and_non_regular_replacements_v1);
}

fn base_cache_misses_unread_oversized_and_non_regular_replacements_v1() {
    let hits = base_cache_v1::hits_for_test_v1;
    let read = base_cache_v1::bytes_read_for_test_v1;
    let root = temp_root("base-cache-bounds");
    let parent = with_trained_checkpoint(&root, &fresh_source(&root));
    let (outputs, converted) = convert(&root, &parent, "conversion");
    let first = with_continuation(&root, &converted, "first");
    let base_descriptor: super::super::ExpandedFreshInitializationSourceV1 =
        read_pinned(&parent.play_import).unwrap();
    let checkpoint = parent.checkpoint.clone().unwrap().path;
    let verified: u64 = [
        &outputs.conversion.path,
        &parent.play_import.path,
        &base_descriptor.initialization.path,
        &base_descriptor.parameters.path,
        &checkpoint,
    ]
    .iter()
    .map(|path| fs::metadata(path).unwrap().len())
    .sum();
    with_check_for_test_v1(false, || {
        clear_for_test_v1();
        initialize_any_math_v1(&first).unwrap();
        let cases = [
            (checkpoint.clone(), "oversized"),
            (checkpoint.clone(), "directory"),
            (base_descriptor.parameters.path.clone(), "directory"),
        ];
        for (path, kind) in cases {
            let original = fs::read(&path).unwrap();
            if kind == "oversized" {
                let mut bigger = original.clone();
                bigger.resize(original.len() + (4 << 20), b' ');
                fs::write(&path, bigger).unwrap();
            } else {
                fs::remove_file(&path).unwrap();
                fs::create_dir(&path).unwrap();
            }
            let full = bypassed_for_test_v1(|| refusal(&first));
            clear_for_test_v1();
            let (before_hits, before_read) = (hits(), read());
            assert_eq!(refusal(&first), full, "{kind} {}", path.display());
            assert_eq!(hits(), before_hits, "{kind} {}", path.display());
            assert!(
                read() - before_read < verified,
                "{kind} {}: the cache read the replacement",
                path.display()
            );
            if kind == "directory" {
                fs::remove_dir(&path).unwrap();
            }
            fs::write(&path, &original).unwrap();
        }
        clear_for_test_v1();
        let before = hits();
        initialize_any_math_v1(&first).unwrap();
        assert_eq!(hits(), before + 1, "the restored base is served again");
    });
    fs::remove_dir_all(root).unwrap();
}

/// The base cache serves the archive-parent status the full probe parsed
/// from the same verified bytes: a collection boundary check on an
/// unchanged archive base answers as the full probe does without probing
/// again, a changed base checkpoint misses with the uncached error, and a
/// learner and two opponents, three separate conversions, are all served
/// without evicting one another or probing their bases again.
#[test]
fn base_cache_serves_archive_status_and_keeps_three_conversions() {
    on_large_stack(base_cache_serves_archive_status_and_keeps_three_conversions_v1);
}

fn base_cache_serves_archive_status_and_keeps_three_conversions_v1() {
    let (hits, probes) = (base_cache_v1::hits_for_test_v1, probes_for_test_v1);
    let root = temp_root("base-cache-status");
    let parent = with_trained_checkpoint(&root, &fresh_source(&root));
    let phase1 = with_phase1_checkpoint(&root, &parent);
    let (_, archive) = convert(&root, &phase1, "conversion-archive");
    let (_, learner) = convert(&root, &parent, "conversion-learner");
    let (_, opponent_b) = convert(&root, &parent, "conversion-b");
    let (_, opponent_c) = convert(&root, &parent, "conversion-c");
    let continuation = with_continuation(&root, &learner, "continuation");
    let verify = |source: &ExpandedModelSourceV1| {
        verify_collection_opponent_sources_v1(&[episode(
            "status",
            2_026_102_701,
            Some(source.clone()),
        )])
    };
    with_check_for_test_v1(false, || {
        clear_for_test_v1();
        base_cache_v1::clear_for_test_v1();
        // The archive base: a full load keeps its status.
        initialize_any_math_v1(&archive).unwrap();
        let full_probes = probes();
        let full = bypassed_for_test_v1(|| verify(&archive)).unwrap();
        assert!(probes() > full_probes, "the uncached boundary probes");
        let (before_hits, before_probes) = (hits(), probes());
        assert_eq!(verify(&archive).unwrap(), full);
        assert!(full.is_empty(), "an archive base keeps its full load");
        assert_eq!((hits(), probes()), (before_hits + 1, before_probes));
        // A changed base checkpoint misses, with the uncached error.
        let path = phase1.checkpoint.clone().unwrap().path;
        let original = fs::read(&path).unwrap();
        let mut changed = original.clone();
        changed[original.len() / 2] ^= 1;
        fs::write(&path, changed).unwrap();
        let full = bypassed_for_test_v1(|| verify(&archive)).unwrap_err();
        let before_hits = hits();
        assert_eq!(verify(&archive).unwrap_err(), full);
        assert_eq!(hits(), before_hits);
        fs::write(&path, &original).unwrap();
        // Restored, it is served again without a probe.
        let before_probes = probes();
        assert!(verify(&archive).unwrap().is_empty());
        assert_eq!(probes(), before_probes);

        // A learner and two opponents, three conversions of one base.
        for source in [&learner, &opponent_b, &opponent_c, &continuation] {
            initialize_any_math_v1(source).unwrap();
        }
        let full = bypassed_for_test_v1(|| initialize_any_math_v1(&continuation)).unwrap();
        let (before_hits, before_probes) = (hits(), probes());
        for opponent in [&opponent_b, &opponent_c] {
            assert_eq!(verify(opponent).unwrap(), vec![opponent.clone()]);
        }
        clear_for_test_v1();
        let served = initialize_any_math_v1(&continuation).unwrap();
        assert_same_converted_load(&served, &full, &continuation);
        assert_eq!(hits(), before_hits + 3, "every conversion is still held");
        assert_eq!(probes(), before_probes, "and none is probed again");
    });
    fs::remove_dir_all(root).unwrap();
}

/// A continuation checkpoint with an explicit `"archive_distillation": null`
/// loads in full (its typed member is absent), and the collection boundary
/// classifies it by the raw probe of its verified bytes alike whether the
/// caches are warm or bypassed.
#[test]
fn explicit_null_archive_member_classifies_alike_warm_and_bypassed() {
    on_large_stack(explicit_null_archive_member_classifies_alike_warm_and_bypassed_v1);
}

fn explicit_null_archive_member_classifies_alike_warm_and_bypassed_v1() {
    let root = temp_root("null-archive");
    let parent = with_trained_checkpoint(&root, &fresh_source(&root));
    let (_, converted) = convert(&root, &parent, "conversion");
    let (policy, state) = initialize_any_math_v1(&converted).unwrap();
    let mut trained = state.snapshot_v1().unwrap();
    trained.adam_step += 1;
    let record = policy_contract_record_v1(&policy).unwrap();
    let mut document = serde_json::to_value(checkpoint_of(&policy, &trained, record)).unwrap();
    document["archive_distillation"] = Value::Null;
    let directory = root.join("null-member");
    fs::create_dir_all(&directory).unwrap();
    let continuation = ExpandedModelSourceV1 {
        checkpoint: Some(publish_json(&directory, "checkpoint.json", &document).unwrap()),
        ..converted.clone()
    };
    let episodes = vec![episode("null", 2_026_102_801, Some(continuation.clone()))];
    with_check_for_test_v1(false, || {
        let full =
            bypassed_for_test_v1(|| verify_collection_opponent_sources_v1(&episodes)).unwrap();
        assert!(full.is_empty(), "the raw probe sees the member");
        // Both full loaders admit the checkpoint, and warm the caches.
        bypassed_for_test_v1(|| initialize_any_math_v1(&continuation)).unwrap();
        initialize_any_math_v1(&continuation).unwrap();
        initialize_any_math_v1(&continuation).unwrap();
        assert_eq!(
            verify_collection_opponent_sources_v1(&episodes).unwrap(),
            full
        );
    });
    fs::remove_dir_all(root).unwrap();
}

fn list(id: &str) -> ExpandedDeckListV1 {
    let registration = crate::sideboard::checked_in_pauper_registered_deck_by_id_v1(id).unwrap();
    let cards = registration.registered_configuration();
    ExpandedDeckListV1 {
        label: id.into(),
        mainboard: cards.mainboard().to_vec(),
        sideboard: cards.sideboard().to_vec(),
    }
}

fn episode(id: &str, seed: u64, opponent: Option<ExpandedModelSourceV1>) -> ExpandedEpisodeV1 {
    let decks = [list("Affinity"), list("Terror")];
    ExpandedEpisodeV1 {
        id: id.into(),
        seed,
        starting_player: 0,
        learner_seat: 0,
        opponent,
        opponent_kind: None,
        opponent_search: None,
        registered: decks.clone(),
        selected: decks,
        postboard: false,
        max_physical_decisions: 100_000,
        max_policy_steps: 1_000_000,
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

fn gae() -> ExpandedLossSelectionV1 {
    ExpandedLossSelectionV1::GaeAdvantageValueV1 {
        gamma: 1.0,
        lambda: 0.9,
        entropy_coefficient: 0.0,
        pregame_advantage: crate::expanded_deck_training_v1::PregameAdvantageV1::default(),
    }
}

fn run_config(
    initial_source: &ExpandedModelSourceV1,
    workers: usize,
    output_directory: PathBuf,
) -> NativeExpandedTrainingRunV1 {
    let scheduled = |iteration: u64, opponent| ScheduledExpandedEpisodeV1 {
        episode: episode(
            &format!("converted-iter-{iteration}"),
            2_026_102_311 + iteration,
            None,
        ),
        opponent,
    };
    NativeExpandedTrainingRunV1 {
        card_semantics: None,
        schema: "mtg-kernel-native-expanded-training-run/v1".into(),
        initial_source: initial_source.clone(),
        opponents: vec![],
        iterations: vec![
            ExpandedRunIterationV1 {
                episodes: vec![scheduled(0, ExpandedOpponentAssignmentV1::Current)],
            },
            ExpandedRunIterationV1 {
                episodes: vec![scheduled(1, ExpandedOpponentAssignmentV1::Initial)],
            },
        ],
        record_format: Default::default(),
        record_envelope: Default::default(),
        verified_reads: Default::default(),
        learning_rate: 0.0003,
        value_coefficient: 0.5,
        update_backend: ExpandedUpdateBackendV1::Cpu,
        loss_selection: gae(),
        update_backward_execution: UpdateBackwardExecutionV1::Sequential,
        collection_workers: workers,
        preparation_workers: workers,
        max_non_natural_episode_fraction: 0.0,
        max_prepared_tensor_mebibytes: DEFAULT_MAX_PREPARED_TENSOR_MEBIBYTES,
        max_trajectory_batch_mebibytes:
            crate::expanded_deck_training_v1::DEFAULT_MAX_TRAJECTORY_BATCH_MEBIBYTES,
        collection_sampler: CollectionSamplerV1::Legacy,
        training_math: TrainingMathV1::PlatformLibm,
        line_b: None,
        e_supported: None,
        soft_q: None,
        search_targets: None,
        ex1: None,
        record_process_cpu: false,
        chain_ledger: None,
        trajectory_format: Default::default(),
        output_directory,
    }
}

fn read_value(pin: &Value) -> Value {
    let pin: PinnedFileV1 = serde_json::from_value(pin.clone()).unwrap();
    read_pinned(&pin).unwrap()
}

/// End to end, on real games with the per-forward check on: an unconverted
/// parent update (whose records carry no contract member), its conversion, a
/// refused mixed-contract collection, and a converted two-iteration run
/// through the driver, resumed after its first iteration and revalidated,
/// whose parallel collection (a current-self fork) and prepared update
/// equal a serial collection and update bit for bit. Every record carries
/// the contract; tampered rows, markers and an auxiliary update are refused;
/// the prepared opponent cache re-resolves a hit.
#[test]
fn a_converted_run_collects_updates_and_resumes_under_the_per_forward_check() {
    on_large_stack(converted_run_end_to_end_v1);
}

fn converted_run_end_to_end_v1() {
    std::env::set_var("MTG_KERNEL_NO_STATE_DIGEST_CHECK", "1");
    let root = temp_root("run");
    let base = fresh_source(&root);

    // An unconverted parent update: real moments, no contract member.
    let collection = execute_v1(ExpandedTrainingCommandV1::Collect {
        source: base.clone(),
        episodes: vec![episode("parent-0", 2_026_102_301, None)],
        max_non_natural_episode_fraction: 0.0,
        collection_sampler: CollectionSamplerV1::Legacy,
        training_math: TrainingMathV1::PlatformLibm,
        ex1: None,
        output_directory: root.join("parent-collect"),
    })
    .unwrap();
    let trajectories: Vec<PinnedFileV1> =
        serde_json::from_value(collection["trajectories"].clone()).unwrap();
    let update = execute_v1(ExpandedTrainingCommandV1::Update {
        card_semantics: None,
        source: base.clone(),
        trajectories: trajectories.clone(),
        learning_rate: 0.0003,
        value_coefficient: 0.5,
        update_backend: ExpandedUpdateBackendV1::Cpu,
        update_backward_execution: UpdateBackwardExecutionV1::Sequential,
        loss_selection: gae(),
        line_b: None,
        training_math: TrainingMathV1::PlatformLibm,
        record_format: crate::expanded_deck_training_v1::CheckpointRecordFormatV1::V1,
        output_directory: root.join("parent-update"),
    })
    .unwrap();
    for path in [
        root.join("parent-collect/collection.json"),
        trajectories[0].path.clone(),
        root.join("parent-update/update.json"),
        root.join("parent-update/checkpoint.json"),
    ] {
        let text = fs::read_to_string(&path).unwrap();
        assert!(!text.contains("input_contract"), "{}", path.display());
    }
    let parent = ExpandedModelSourceV1 {
        checkpoint: Some(serde_json::from_value(update["checkpoint"].clone()).unwrap()),
        ..base.clone()
    };
    let (outputs, converted) = convert(&root, &parent, "conversion");
    let converted_digest = outputs.record.converted.feature_contract_digest.clone();
    let record_value = serde_json::to_value(InputContractRecordV1::of_conversion_v1(
        outputs.conversion.clone(),
    ))
    .unwrap();

    // Mixed learner and opponent contracts are refused.
    let error = execute_v1(ExpandedTrainingCommandV1::Collect {
        source: converted.clone(),
        episodes: vec![episode("mixed", 2_026_102_302, Some(parent.clone()))],
        max_non_natural_episode_fraction: 0.0,
        collection_sampler: CollectionSamplerV1::Legacy,
        training_math: TrainingMathV1::PlatformLibm,
        ex1: None,
        output_directory: root.join("mixed"),
    })
    .unwrap_err();
    assert_eq!(
        error,
        "learner and opponent use different no-state-digest contracts"
    );

    // The converted run: parallel collection and prepared updates, resumed
    // after its first iteration, then revalidated as a completed prefix.
    let parallel = run_config(&converted, 2, root.join("run-parallel"));
    let first = run_native_expanded_training_v1(&parallel, Some(1)).unwrap();
    assert_eq!(first["completed_iterations"], 1);
    let finished = run_native_expanded_training_v1(&parallel, None).unwrap();
    assert_eq!(finished["complete"], true);
    let revalidated = run_native_expanded_training_v1(&parallel, None).unwrap();
    assert_eq!(revalidated, finished);
    // The serial collection and update reach the same state and model; only
    // the checkpoint files differ, by the trajectory paths they name.
    let serial = run_config(&converted, 1, root.join("run-serial"));
    let serial_result = run_native_expanded_training_v1(&serial, None).unwrap();
    for field in ["state_sha256", "model", "adam_step"] {
        assert_eq!(
            serial_result["actual_identity"][field],
            finished["actual_identity"][field]
        );
    }
    assert_eq!(finished["actual_identity"]["adam_step"], 1 + 2);

    // Every record carries the contract.
    let manifest: Value =
        serde_json::from_slice(&fs::read(root.join("run-parallel/run.json")).unwrap()).unwrap();
    assert_eq!(manifest["input_contract"], record_value);
    assert_eq!(
        manifest["feature_contract_digest"],
        converted_digest.as_str()
    );
    assert_eq!(
        manifest["feature_encoding_digest"],
        FRESH_FEATURE_IDENTITY_V4.feature_encoding_digest
    );
    let mut converted_trajectory = None;
    for receipt in finished["iterations"].as_array().unwrap() {
        let receipt = read_value(receipt);
        let collection = read_value(&receipt["collection"]);
        assert_eq!(collection["input_contract"], record_value);
        for pin in collection["trajectories"].as_array().unwrap() {
            let pin: PinnedFileV1 = serde_json::from_value(pin.clone()).unwrap();
            let trajectory: ExpandedTrajectoryV1 = read_pinned(&pin).unwrap();
            assert_eq!(trajectory.feature_contract_digest, converted_digest);
            assert_eq!(
                serde_json::to_value(trajectory.input_contract.as_ref().unwrap()).unwrap(),
                record_value
            );
            assert_eq!(
                trajectory_generation_v1(&trajectory),
                FreshLineageGenerationV1::V4
            );
            converted_trajectory = Some(trajectory);
        }
        let update = read_value(&receipt["update"]);
        assert_eq!(update["input_contract"], record_value);
        let checkpoint: ExpandedCheckpointV1 = read_pinned(
            &serde_json::from_value::<PinnedFileV1>(update["checkpoint"].clone()).unwrap(),
        )
        .unwrap();
        assert_eq!(checkpoint.feature_contract_digest, converted_digest);
        assert_eq!(
            serde_json::to_value(checkpoint.input_contract.as_ref().unwrap()).unwrap(),
            record_value
        );
    }

    // Tampered rows and markers are refused by validation.
    let trajectory = converted_trajectory.unwrap();
    validate_trajectory(&trajectory).unwrap();
    let mut document = serde_json::to_value(&trajectory).unwrap();
    document["input_contract"] = Value::Null;
    assert!(serde_json::from_value::<ExpandedTrajectoryV1>(document.clone()).is_err());
    document.as_object_mut().unwrap().remove("input_contract");
    assert!(serde_json::from_value::<ExpandedTrajectoryV1>(document).is_ok());
    for bits in [1_u32, 0x8000_0000] {
        let mut tampered = trajectory.clone();
        tampered.decisions[0].tensor.state[150] = bits;
        assert_eq!(
            validate_trajectory(&tampered).unwrap_err(),
            "no-state-digest contract: a stored state-digest input is not +0.0"
        );
    }
    let mut unmarked = trajectory.clone();
    unmarked.input_contract = None;
    assert!(validate_trajectory(&unmarked).is_err());
    let mut relabelled = trajectory.clone();
    relabelled.feature_contract_digest = FRESH_FEATURE_IDENTITY_V4.feature_contract_digest.into();
    assert!(validate_trajectory(&relabelled).is_err());

    // The replay boundary: a stored row reproduces under the contract; -0.0
    // or nonzero digest inputs are refused; other stored-tensor readers and
    // diagnostic forwards keep the contract's refusal.
    // The last trajectory's opponent is the run's initial (run-start
    // converted) source.
    let (mut initial, _) = initialize_any_math_v1(&converted).unwrap();
    let row = trajectory
        .decisions
        .iter()
        .find(|decision| decision.actor != trajectory.episode.learner_seat)
        .expect("the episode has opponent rows");
    let common = row.tensor.tensor();
    for (bits, admitted) in [(0_u32, true), (0x8000_0000, false), (0x3f80_0000, false)] {
        let mut tensor = common.clone();
        tensor.state[DIGEST.start + 7] = f32::from_bits(bits);
        match initial.score_replay_tensor_v1(FreshLineageGenerationV1::V4, tensor, &[]) {
            Ok(scores) => {
                assert!(admitted, "{bits:#x}");
                assert_eq!(
                    scores
                        .logits
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    row.logits
                );
                assert_eq!(scores.value.to_bits(), row.value);
            }
            Err(error) => {
                assert!(!admitted, "{bits:#x}");
                assert_eq!(
                    error,
                    "no-state-digest contract: a stored state-digest input is not +0.0"
                );
            }
        }
    }
    let tensor = NativeFlatDecisionTensorV4 { common };
    assert!(initial.score_training_tensor_v4(&tensor).is_err());
    assert!(initial.diagnostic_forward_v4(&tensor).is_err());

    // The prepared opponent cache re-resolves a hit's contract.
    let (_, first_hit) =
        ordered_update_preparation::load_opponent_cached_v1(&converted, true).unwrap();
    let (loaded, hit) =
        ordered_update_preparation::load_opponent_cached_v1(&converted, true).unwrap();
    assert!(hit || first_hit);
    assert_eq!(
        loaded.policy.input_contract_v1(),
        Some(converted_digest.as_str())
    );
    assert_eq!(
        loaded.behavior.identity.model.feature_contract_digest,
        converted_digest
    );

    // Only the ordinary CPU update: an auxiliary (line (b)) update is refused.
    let error = execute_v1(ExpandedTrainingCommandV1::Update {
        card_semantics: None,
        source: converted.clone(),
        trajectories: vec![PinnedFileV1 {
            path: root.join("unused.json"),
            sha256: "0".repeat(64),
        }],
        learning_rate: 0.0003,
        value_coefficient: 0.5,
        update_backend: ExpandedUpdateBackendV1::Cpu,
        update_backward_execution: UpdateBackwardExecutionV1::Sequential,
        loss_selection: gae(),
        line_b: Some(LineBUpdateOptionsV1 {
            optimizer_mask: OptimizerMaskV1::LineBHeadOnlyV1,
            teacher: None,
        }),
        training_math: TrainingMathV1::PlatformLibm,
        record_format: crate::expanded_deck_training_v1::CheckpointRecordFormatV1::V1,
        output_directory: root.join("line-b"),
    })
    .unwrap_err();
    assert_eq!(
        error,
        "the no-state-digest contract admits only the ordinary CPU update"
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn projection_refuses_converted_update_run_and_fork_before_publication() {
    on_large_stack(projection_refuses_converted_paths_v1);
}

fn projection_refuses_converted_paths_v1() {
    use crate::expanded_deck_training_v1::card_semantics_e1::{
        fixture_table_v1, fixture_update_v1, load_run_initial_v1, tool_json_v1,
    };
    let root = temp_root("projection-refusals");
    let initial = fresh_source(&root);
    let parent = with_trained_checkpoint(&root, &initial);
    let (_, converted) = convert(&root, &parent, "conversion");
    let semantics = fixture_table_v1(&root);
    let (policy, state) = initialize_any_math_v1(&converted).unwrap();
    assert!(policy.input_contract_v1().is_some());
    assert!(state.loaded_card_semantics.is_none());
    let output = root.join("update");
    assert_eq!(
        execute_v1(fixture_update_v1(&converted, &semantics, output.clone())).unwrap_err(),
        "card semantics requires an ordinary 33-tensor learner"
    );
    assert!(!output.exists());
    assert_eq!(
        load_run_initial_v1(
            &converted,
            TrainingMathV1::PlatformLibm,
            &mut Some(semantics.load_v1().unwrap())
        )
        .unwrap_err(),
        "card semantics requires an ordinary 33-tensor learner"
    );

    let mut config = run_config(&converted, 1, root.join("run"));
    config.card_semantics = Some(semantics.clone());
    assert_eq!(
        run_native_expanded_training_v1(&config, Some(1)).unwrap_err(),
        "card semantics requires an ordinary input contract"
    );
    assert!(!config.output_directory.exists());

    // The run-start source points at the ordinary base checkpoint, whose
    // metadata contains neither a transfer nor an input-contract section.
    let output = root.join("fork");
    assert_eq!(
        tool_json_v1(
            &serde_json::json!({"mode":"fork-import",
        "source":converted, "initial_source":initial, "tokens":[1],
        "card_semantics":semantics, "output_directory":output})
            .to_string()
        )
        .unwrap_err(),
        "fork-import requires an ordinary input contract without registry transfer"
    );
    assert!(!output.exists());

    // A correctly hashed converted continuation can carry a section that
    // inference ignores. Flag-off run admission must reject it before iter 0.
    // Main's converted run start is the ordinary source's training load
    // (`load_initial_for_run_v1`), so the refusal is that admission's.
    let snapshot = state.snapshot_v1().unwrap();
    let mut saved = checkpoint_of(
        &policy,
        &snapshot,
        policy_contract_record_v1(&policy).unwrap(),
    );
    saved.card_semantics = Some(semantics.load_v1().unwrap().section_v1());
    saved.state_sha256 =
        crate::native_policy_train_step_v1::card_projection_e1::checkpoint_hash_v1(
            &snapshot.state_sha256_v1().unwrap(),
            saved.card_semantics.as_ref(),
        )
        .unwrap();
    let enabled = ExpandedModelSourceV1 {
        checkpoint: Some(publish_json(&root, "enabled-converted.json", &saved).unwrap()),
        ..converted
    };
    initialize_any_math_v1(&enabled).unwrap();
    let config = run_config(&enabled, 1, root.join("off-run"));
    assert_eq!(
        run_native_expanded_training_v1(&config, Some(1)).unwrap_err(),
        "card semantics checkpoint requires card_semantics config (export for flag-off training)"
    );
    assert!(!config.output_directory.join("run.json").exists());
    assert!(!config.output_directory.join("iterations").exists());
    fs::remove_dir_all(root).unwrap();
}

/// End-to-end test for `no-digests-v1` (omitting both state and action
/// SHA-512 digests): converts a trained checkpoint (narrowing state_encoder to
/// 1,403 and action_encoder to 163), refuses mixed contracts, runs a full
/// two-iteration parallel + resumed run with per-forward parity checking
/// against the unconverted weights, verifies serial/parallel bit identity,
/// verifies all stored state and action digest features are +0.0 bits, and
/// refuses tampered action-digest inputs or weights.
#[test]
fn no_digests_run_collects_updates_resumes_and_refuses_tampering() {
    on_large_stack(no_digests_run_end_to_end_v1);
}

fn no_digests_run_end_to_end_v1() {
    let root = temp_root("no-digests-run");
    let base = fresh_source(&root);
    let collection = execute_v1(ExpandedTrainingCommandV1::Collect {
        source: base.clone(),
        episodes: vec![episode("parent-0", 2_026_112_301, None)],
        max_non_natural_episode_fraction: 0.0,
        collection_sampler: CollectionSamplerV1::Legacy,
        training_math: TrainingMathV1::PlatformLibm,
        ex1: None,
        output_directory: root.join("parent-collect"),
    })
    .unwrap();
    let trajectories: Vec<PinnedFileV1> =
        serde_json::from_value(collection["trajectories"].clone()).unwrap();
    let update = execute_v1(ExpandedTrainingCommandV1::Update {
        source: base.clone(),
        trajectories,
        learning_rate: 0.0003,
        value_coefficient: 0.5,
        update_backend: ExpandedUpdateBackendV1::Cpu,
        update_backward_execution: UpdateBackwardExecutionV1::Sequential,
        loss_selection: gae(),
        line_b: None,
        training_math: TrainingMathV1::PlatformLibm,
        record_format: crate::expanded_deck_training_v1::CheckpointRecordFormatV1::V1,
        output_directory: root.join("parent-update"),
        card_semantics: None,
    })
    .unwrap();
    let parent = ExpandedModelSourceV1 {
        checkpoint: Some(serde_json::from_value(update["checkpoint"].clone()).unwrap()),
        ..base.clone()
    };
    let parent_path = root.join("parent-source.json");
    fs::write(&parent_path, serde_json::to_vec(&parent).unwrap()).unwrap();

    // Convert under no-digests-v1 and also under no-state-digest-v1 to check separation.
    let outputs = convert_no_digests_v1(&parent_path, &root.join("conv-no-digests")).unwrap();
    assert_eq!(outputs.record.contract, CONTRACT_NO_DIGESTS_V1);
    assert_eq!(
        outputs.record.action_digest_columns,
        Some([ACTION_DIGEST_COLUMNS_V1.start, ACTION_DIGEST_COLUMNS_V1.end])
    );
    let converted: ExpandedModelSourceV1 =
        serde_json::from_slice(&fs::read(&outputs.source.path).unwrap()).unwrap();
    let (_, state_only_converted) = convert(&root, &parent, "conv-state-only");

    // Mixing no-digests-v1 with either unconverted or no-state-digest-v1 is refused.
    for other in [&parent, &state_only_converted] {
        let error = execute_v1(ExpandedTrainingCommandV1::Collect {
            source: converted.clone(),
            episodes: vec![episode("mixed", 2_026_112_302, Some(other.clone()))],
            max_non_natural_episode_fraction: 0.0,
            collection_sampler: CollectionSamplerV1::Legacy,
            training_math: TrainingMathV1::PlatformLibm,
            ex1: None,
            output_directory: root.join(format!(
                "mixed-{}",
                if std::ptr::eq(other, &parent) {
                    "plain"
                } else {
                    "state-only"
                }
            )),
        })
        .unwrap_err();
        assert_eq!(
            error,
            "learner and opponent use different no-state-digest contracts"
        );
    }

    // Run 2 iterations (parallel + resume vs serial) with per-forward parity check enabled.
    with_check_for_test_v1(true, || {
        let parallel = run_config(&converted, 2, root.join("run-parallel"));
        let first = run_native_expanded_training_v1(&parallel, Some(1)).unwrap();
        assert_eq!(first["completed_iterations"], 1);
        let finished = run_native_expanded_training_v1(&parallel, None).unwrap();
        assert_eq!(finished["complete"], true);
        let serial = run_config(&converted, 1, root.join("run-serial"));
        let serial_result = run_native_expanded_training_v1(&serial, None).unwrap();
        for field in ["state_sha256", "model", "adam_step"] {
            assert_eq!(
                serial_result["actual_identity"][field],
                finished["actual_identity"][field]
            );
        }
        assert_eq!(finished["actual_identity"]["adam_step"], 3);
    });

    // Every stored trajectory row carries +0.0 bits in both state and action digest columns,
    // and tampering any action-digest input bit is refused on replay and validation.
    let traj_path =
        root.join("run-parallel/iterations/000000/attempt-000000/collect/episode-0000.json");
    let trajectory: ExpandedTrajectoryV1 =
        serde_json::from_slice(&fs::read(&traj_path).unwrap()).unwrap();
    assert_eq!(
        trajectory
            .input_contract
            .as_ref()
            .map(|c| c.contract.as_str()),
        Some(CONTRACT_NO_DIGESTS_V1)
    );
    let action_width = crate::native_flat_tensorizer_v2::NATIVE_FLAT_ACTION_FEATURE_DIM_V2;
    for decision in &trajectory.decisions {
        assert!(decision.tensor.state[STATE_DIGEST_COLUMNS_V1]
            .iter()
            .all(|bits| *bits == 0));
        for row in decision.tensor.action_features.chunks_exact(action_width) {
            assert!(row[ACTION_DIGEST_COLUMNS_V1].iter().all(|bits| *bits == 0));
        }
    }
    let (initial_policy, _) = super::super::load_expanded_inference_v1(&converted).unwrap();
    assert!(initial_policy.action_digest_off_v1());
    let common = trajectory.decisions[0].tensor.tensor();
    for bad_bits in [0x8000_0000_u32, 0x3f80_0000_u32] {
        let mut tampered = common.clone();
        tampered.action_features[ACTION_DIGEST_COLUMNS_V1.start + 5] = f32::from_bits(bad_bits);
        let err = initial_policy
            .score_replay_tensor_v1(FreshLineageGenerationV1::V4, tampered, &[])
            .unwrap_err();
        assert_eq!(
            err,
            "no-digests contract: a stored action-digest input is not +0.0"
        );
        let mut bad_decisions = trajectory.decisions.clone();
        bad_decisions[0].tensor.action_features[ACTION_DIGEST_COLUMNS_V1.start + 5] = bad_bits;
        assert_eq!(
            check_trajectory_rows_v1(&bad_decisions, true).unwrap_err(),
            "no-digests contract: a stored action-digest input is not +0.0"
        );
    }

    // Tampered action-digest weight column in a saved checkpoint is refused.
    let ckpt_path =
        root.join("run-parallel/iterations/000000/attempt-000000/update/checkpoint.json");
    let mut saved: ExpandedCheckpointV1 =
        serde_json::from_slice(&fs::read(&ckpt_path).unwrap()).unwrap();
    assert!(check_saved_columns_v1(&saved).is_ok());
    let a_weight = saved
        .parameters
        .iter_mut()
        .find(|p| p.name == ACTION_ENCODER_WEIGHT)
        .unwrap();
    a_weight.values[ACTION_DIGEST_COLUMNS_V1.start] = 1.0_f32.to_bits();
    assert!(check_saved_columns_v1(&saved)
        .unwrap_err()
        .contains("action-digest parameter column is not +0.0"));

    fs::remove_dir_all(root).unwrap();
}
