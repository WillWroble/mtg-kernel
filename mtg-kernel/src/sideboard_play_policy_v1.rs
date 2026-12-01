//! Explicit, inference-only transfer of a frozen Net8 export into the card lane.
//!
//! This is a research adapter, not a Store loader or continuation authority.
//! Original export and Store bytes stay untouched. The caller independently
//! pins the export and its source registry; the receipt declares the changed
//! card database and the preserved card-id prefix. Appended embedding rows are
//! retained exactly as exported and are not claimed to have been trained.

use crate::card_def::KERNEL_CARDDB_HASH;
#[cfg(feature = "gameplay-decision-trace-v1")]
mod trace_capture_v1;

use crate::fast_sampler::{
    FastCategoricalScratch, WideCategoricalScratchV1, FAST_CATEGORICAL_MAX_ACTIONS,
    FAST_CATEGORICAL_SAMPLER_VERSION, WIDE_CATEGORICAL_MAX_ACTIONS_V1,
    WIDE_CATEGORICAL_SAMPLER_VERSION_V1,
};
use crate::flat_policy_v2::{
    FlatCompletedDungeonV2, FlatContextPathElementV2, FlatDecisionEncoderV2,
    FlatEffectSubtypeChangeV2, FlatGlobalsV2, FlatObjectAbilityUseV2, FlatObjectCoreV2,
    FlatObjectGoadV2, FlatObjectSubtypeV2, FlatRelationV2, FlatScorerActionCoreV2,
    FlatScorerActionRefV2, FlatScoringDecisionViewV2, FlatScoringOwnedBuffersV2,
};
use crate::flat_policy_v3::{
    FlatDecisionEncoderV3, FlatScoringDecisionViewV3, FlatScoringExtensionsV3,
};
use crate::flat_policy_v4::{
    FlatDecisionEncoderV4, FlatScoringDecisionViewV4, FlatScoringExtensionsV4,
};
use crate::native_checkpoint_inference_v1::encoded_decision_view_v1;
use crate::native_flat_tensorizer_v2::{NativeFlatDecisionTensorV2, NativeFlatTensorizerV2};
use crate::native_flat_tensorizer_v3::{
    encoded_decision_view_v3, NativeFlatDecisionTensorV3, NativeFlatTensorizerV3,
    FEATURES_SOURCE_SHA256_V3, FEATURE_CONTRACT_DIGEST_V3, FEATURE_DESCRIPTOR_SHA256_V3,
    FEATURE_ENCODING_DIGEST_V3, FEATURE_REGISTRY_VERSION_V3, FEATURE_SCHEMA_VERSION_V3,
};
use crate::native_flat_tensorizer_v4::{
    encoded_decision_view_v4, NativeFlatDecisionTensorV4, NativeFlatTensorizerV4,
    FEATURES_SOURCE_SHA256_V4, FEATURE_CONTRACT_DIGEST_V4, FEATURE_DESCRIPTOR_SHA256_V4,
    FEATURE_ENCODING_DIGEST_V4, FEATURE_REGISTRY_VERSION_V4, FEATURE_SCHEMA_VERSION_V4,
};
use crate::native_policy_train_step_v1::native_train_state_parameter_layout_v1;
use crate::native_policy_value_net_v1::{
    ForwardActivationModeV1, NativeNamedParameterV1, NativePolicyValueForwardScratchV1,
    NativePolicyValueModelConfigV1, NativePolicyValueNetV1, NativePolicyValueNetWideV1,
    CARD_EMBEDDING_DIM_V1, CARD_VOCAB_SIZE_V1, FEATURE_CONTRACT_DIGEST_V1,
    FEATURE_ENCODING_DIGEST_V1, MODEL_ARCHITECTURE_VERSION_V1, MODEL_CONFIG_FINGERPRINT_V1,
    PARAMETER_COUNT_V1,
};
use crate::paired_bo1_harness_v1::{
    PairedBo1PolicyInputV1, PairedBo1PolicyV1, PlayPolicyGenerationV1,
};
use crate::rl::PlayerSeatV1;
use crate::rl_session::{
    FastActorResponseV1, FastActorSessionV1, RlSessionError, RlSessionErrorCode,
};
use crate::state::SplitMix64;
use crate::training_math_v1::TrainingMathV1;
use crate::unclamped_softmax_sampler_v1::{
    UnclampedSoftmaxScratchV1, UNCLAMPED_SOFTMAX_MAX_ACTIONS_V1,
    UNCLAMPED_SOFTMAX_SAMPLER_VERSION_V1,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

mod origin;
#[cfg(any(test, feature = "experimental-burn-net8-packed-cuda-v1"))]
pub(crate) mod own_registration;
#[cfg(any(test, feature = "experimental-burn-net8-packed-cuda-v1"))]
pub(crate) mod public_inputs;
pub mod registry_evolution_v1;
#[cfg(any(
    test,
    feature = "experimental-burn-net8-packed-cuda-v1",
    feature = "viewer-recording-v1"
))]
pub(crate) mod search_leaf_v4;
#[cfg(any(test, feature = "experimental-burn-net8-packed-cuda-v1"))]
pub(crate) mod stack_inputs;
#[cfg(test)]
mod wide_model_tests;
pub use origin::{
    FreshPlayPolicyIdentityV1, PlayPolicyOriginV1, TransferredFreshPlayPolicyIdentityV1,
    FRESH_PLAY_INITIALIZATION_SCHEMA_V1, TRANSFERRED_FRESH_PLAY_SCHEMA_V1,
};

const DESTINATION_REGISTRY: &[u8] = include_bytes!("../../data/cards_v1.json");
const EXPORT_SCHEMA: &str = "mtg-kernel-native-inference-export/v1";
const PARAMETER_ENCODING: &str = "native-train-state-parameters-section-f32le/v1";
const EXPORT_VALIDATION: &str =
    "full-store-chain-checkpoint-payload-and-inference-validated-by-exporter";
const PARAMETER_BYTES: usize = PARAMETER_COUNT_V1 * 4;

/// Independent input pins. Obtain source registry bytes from the exporter's
/// exact Git commit and retain them alongside this manifest. The registry SHA
/// binds that explicit compatibility evidence, not an inferred current checkout.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenPlayPolicyImportV1 {
    pub export_directory: PathBuf,
    pub expected_metadata_sha256: String,
    pub expected_model_parameter_sha256: String,
    pub source_run_path: PathBuf,
    pub source_registry_path: PathBuf,
    pub expected_source_registry_sha256: String,
    pub source_registry_git_commit: String,
    pub expected_destination_card_db_hash: String,
}

/// Required opt-in pins for the successor feature mapping. The source export
/// is still read with its original strict contract by `load_v1`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct FrozenPlayObservationTransferV3 {
    pub expected_feature_contract_digest: String,
    pub expected_feature_encoding_digest: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct FrozenPlayObservationReceiptV3 {
    pub schema: String,
    pub source_feature_contract_digest: String,
    pub source_feature_encoding_digest: String,
    pub destination: FrozenPlayObservationTransferV3,
    pub features_source_sha256: String,
    pub feature_descriptor_sha256: String,
    pub semantics: String,
}

/// Evidence of weight identity and the explicitly changed environment. This
/// receipt gives no optimizer/resume authority and no cross-deck strength claim.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FrozenPlayPolicyIdentityV1 {
    pub schema: String,
    pub source_export_schema: String,
    pub source_metadata_sha256: String,
    pub weights_sha256: String,
    pub model_parameter_sha256: String,
    pub source_run_sha256: String,
    pub source_generation: u64,
    pub source_git_commit: String,
    pub source_card_db_hash: String,
    pub destination_card_db_hash: String,
    pub source_registry_sha256: String,
    pub destination_registry_sha256: String,
    pub source_card_count: usize,
    pub destination_card_count: usize,
    pub source_training_deck_ids: Vec<String>,
    pub namespace_rule: String,
    pub appended_rows: String,
    pub feature_contract_digest: String,
    pub feature_encoding_digest: String,
    pub sampler_identity: String,
    pub reader_revalidated_store_chain: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_successor: Option<FrozenPlayObservationReceiptV3>,
}

/// Identity of the parameters actually installed for inference. The separate
/// frozen import receipt remains ancestry after a successor update.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PlayModelIdentityV1 {
    pub schema: String,
    /// Flattened named-layout parameter values as binary32 little-endian,
    /// matching the frozen export's parameter-section hash semantics.
    pub weights_sha256: String,
    pub model_parameter_sha256: String,
    pub embedding_table_sha256: String,
    pub feature_contract_digest: String,
    pub feature_encoding_digest: String,
    pub card_db_hash: String,
}

#[derive(Debug, Clone)]
pub struct FrozenPlayDecisionScoresV1 {
    pub logits: Vec<f32>,
    pub value: f32,
}

/// Caller-owned storage for the row-cached form of
/// [`FrozenPlayPolicyV1::score_replay_tensor_ref_v1`]: a forward scratch and
/// the exact row cache of the model last scored with it. One per replay
/// worker; nothing in it is shared between threads.
#[derive(Default)]
pub(crate) struct ReplayForwardRowsV1 {
    scratch: NativePolicyValueForwardScratchV1,
    /// The model `rows` was filled by. Holding it keeps its allocation alive,
    /// so its address identifies its parameters for as long as the rows
    /// exist: a policy whose parameters are replaced while this shares its
    /// model moves to a new allocation (`Arc::make_mut`), never to rows
    /// computed with the old values.
    model: Option<std::sync::Arc<NativePolicyValueNetV1>>,
    rows: crate::native_policy_value_net_v1::ForwardRowCacheV1,
}

/// The input contract a stored tensor replays under
/// (`FrozenPlayPolicyV1::forward_replay_view_v1`).
#[derive(Clone, Copy)]
enum ReplayForwardPathV1 {
    V3,
    V4,
    V8,
}

impl ReplayForwardRowsV1 {
    /// The scratch and `model`'s row cache, emptied first when its rows were
    /// filled by another model.
    fn bind_v1(
        &mut self,
        model: &std::sync::Arc<NativePolicyValueNetV1>,
    ) -> (
        &mut NativePolicyValueForwardScratchV1,
        &mut crate::native_policy_value_net_v1::ForwardRowCacheV1,
    ) {
        let held = self
            .model
            .as_ref()
            .is_some_and(|held| std::sync::Arc::ptr_eq(held, model));
        if !held {
            self.rows = Default::default();
            self.model = Some(std::sync::Arc::clone(model));
        }
        (&mut self.scratch, &mut self.rows)
    }

    /// Each row layer's rows served and rows computed since the rows were
    /// last emptied (`ForwardRowCacheV1::counts_v1`).
    #[cfg(test)]
    pub(crate) fn counts_v1(&self) -> [(u64, u64); 5] {
        self.rows.counts_v1()
    }
}

/// The only input to the model is the existing actor-relative flat projection.
/// This type exposes immutable copied embeddings, never mutable play weights.
pub struct FrozenPlayPolicyV1 {
    model: std::sync::Arc<NativePolicyValueNetV1>,
    forward_scratch: NativePolicyValueForwardScratchV1,
    /// Exact per-row forward cache for `model`, made on first use (boxed: it
    /// must not grow this struct, which moves by value) and dropped when the
    /// parameters are replaced.
    row_cache: Option<Box<crate::native_policy_value_net_v1::ForwardRowCacheV1>>,
    embeddings: Vec<f32>,
    identity: PlayPolicyOriginV1,
    encoder: FlatDecisionEncoderV2,
    owned: OwnedScoringV1,
    tensorizer: NativeFlatTensorizerV2,
    tensor: NativeFlatDecisionTensorV2,
    sampler: FastCategoricalScratch,
    seat_rng: [SplitMix64; 2],
    sampling_initialized: bool,
    #[cfg(feature = "gameplay-decision-trace-v1")]
    trace: Option<crate::gameplay_trace_v1::TraceHandle>,
    #[cfg(feature = "gameplay-decision-trace-v1")]
    trace_draw: Option<serde_json::Value>,
    #[cfg(feature = "gameplay-decision-trace-v1")]
    trace_draw_count: [u64; 2],
    successor: Option<FrozenPlaySuccessorStateV3>,
    /// Fresh-lineage (V4 contract) sibling of `successor`, independent and
    /// additive: both fields are per-instance, runtime-dispatched, and
    /// validated against digests from two different compiled modules
    /// (`native_flat_tensorizer_v3::FEATURE_CONTRACT_DIGEST_V3` vs
    /// `native_flat_tensorizer_v4::FEATURE_CONTRACT_DIGEST_V4`), so both can
    /// coexist in the same binary and even the same `FrozenPlayPolicyV1`
    /// instance without either affecting the other. `None` for every
    /// checkpoint constructed today; no existing caller ever sets this to
    /// `Some`, matching item 16's "reachable, not yet wired to any caller"
    /// scope.
    fresh_successor: Option<FrozenPlayFreshSuccessorStateV1>,
    /// Line (b) learner collection sampler (`unclamped_softmax_sampler_v1`).
    /// `None` (the legacy samplers above) for every constructed policy;
    /// only an explicit collection mode sets it, and collection forks keep
    /// it. Every draw still consumes exactly one `next_u64` of the acting
    /// seat's stream.
    collection_sampler: Option<UnclampedSoftmaxScratchV1>,
    /// Search-only forward (`ForwardActivationModeV1::FastSearchTanh`).
    /// Off for every constructed policy; only a search driver that asks for
    /// it turns it on, and collection forks keep it.
    fast_search_forward: bool,
    /// The run's training math (`training_math_v1`): which tanh every
    /// ordinary forward of this policy uses. Platform libm for every
    /// constructed policy; a checkpoint that records the portable math, or
    /// a command that runs under it, sets it, and collection forks keep it.
    training_math: TrainingMathV1,
    /// Exact prediction cache (`inference_cache_v1.rs`). None unless a
    /// search driver attaches one; collection forks share it.
    inference_cache: Option<crate::inference_cache_v1::PolicyCacheV1>,
    inference_key: Vec<u8>,
    /// Passive call probe for viewer captures; never shared by forks.
    inference_probe: Option<crate::inference_cache_v1::ProbeV1>,
    /// This net's host copy for the exact GPU inference service, made on
    /// first use by a collector thread with a client (`gpu_exact_v1`).
    #[cfg(feature = "gpu-exact-v1")]
    gpu_exact: crate::gpu_exact_v1::service::PolicySlotV1,
    /// This net's name on the PyTorch GPU server (`net8_remote_v1`), made
    /// on first use when `MTG_NET8_SERVER` is set.
    #[cfg(unix)]
    net8_remote: crate::net8_remote_v1::SlotV1,
    /// The no-state-digest input contract (`no_state_digest_v1`), or None
    /// for the original inputs. Forks keep it.
    input_contract: Option<InputContractV1>,
    /// `MTG_KERNEL_NO_STATE_DIGEST_CHECK=1`: the unconverted model. Every
    /// forward is compared, bit for bit, with its forward on the same
    /// (zero-digest) inputs. Forks keep it.
    no_digest_check: Option<Box<NativePolicyValueNetV1>>,
    /// Native S (`s_transformer_v1`, W5 XS) in place of the net-8 forward,
    /// on a plain FlatV4 policy shell: the shell's encoder, tensorizer,
    /// samplers and RNG streams are used unchanged, and every V4 forward of
    /// this policy (collection, replay checks, search priors and rollouts)
    /// is S's. None unless `install_s_model_v1` sets it; forks keep it.
    s_model: Option<std::sync::Arc<crate::s_transformer_v1::SModelV1>>,
    /// A search role of an S policy (`fork_for_search_v1`): the V4
    /// tensorization skips the state digest, whose 96 features S never reads
    /// (`s_transformer_v1::STATE_KEEP_V1`), so S's outputs are unchanged.
    /// Search roles record no tensor; collection and replay keep the digest.
    /// Forks keep it.
    s_state_digest_off: bool,
    /// The capacity-experiment wide net (`kernel-policy-value-net-8w128`,
    /// collab LANES/w128-20261113) in place of the net-8 forward, on a plain
    /// FlatV4 policy shell as native S is: the shell's encoder, tensorizer,
    /// samplers and RNG streams are used unchanged, and every V4 forward of
    /// this policy (collection and the update's replay checks) is the wide
    /// net's, under the platform libm (the wide net has no other math). None
    /// unless `install_wide_model_v1` sets it; forks keep it.
    w_model: Option<std::sync::Arc<NativePolicyValueNetWideV1>>,
    /// MageZero's entities net (`entities_net_v1`, `e_learner_v1`) in place
    /// of the net-8 forward, on a plain FlatV4 policy shell as the wide net
    /// is: every V4 forward reads the tensor as an entities graph. None unless
    /// `install_entities_model_v1` sets it; forks keep it.
    e_model: Option<std::sync::Arc<crate::entities_net_v1::EntitiesNetV1>>,
    /// MageZero's entity net on XMage graphs (`x_learner_v1`), on its GPU
    /// server, on a plain FlatV4 policy shell: this policy then decides only
    /// through `select_xgraph_v1`. None unless `install_xgraph_model_v1`
    /// sets it; forks keep it.
    x_model: Option<std::sync::Arc<crate::expanded_deck_training_v1::x_learner_v1::XModelV1>>,
}

/// An installed no-state-digest / no-digests input contract (`no_state_digest_v1`).
#[derive(Clone, Debug)]
struct InputContractV1 {
    /// The converted feature contract digest.
    digest: String,
    /// The zeroed state-digest input columns of `state_encoder.0.weight`.
    columns: std::ops::Range<usize>,
    /// The state encoder's input width.
    input_width: usize,
    /// Optional zeroed action-digest input columns of `action_encoder.0.weight`
    /// and its input width (`no-digests-v1`).
    action_columns: Option<(std::ops::Range<usize>, usize)>,
    /// The conversion record of a training source, which its training
    /// records name; None until a loader binds it.
    conversion: Option<crate::expanded_deck_training_v1::PinnedFileV1>,
    /// With the check model: its original state-digest columns, row by row,
    /// which every parameter replacement puts back into it.
    original_columns: Option<Vec<f32>>,
    /// With the check model under `no-digests-v1`: its original action-digest
    /// columns, row by row.
    original_action_columns: Option<Vec<f32>>,
}

#[derive(Default)]
struct FrozenPlaySuccessorStateV3 {
    encoder: FlatDecisionEncoderV3,
    extensions: FlatScoringExtensionsV3,
    tensorizer: NativeFlatTensorizerV3,
    tensor: NativeFlatDecisionTensorV3,
    sampler: WideCategoricalScratchV1,
}

#[derive(Default)]
struct FrozenPlayFreshSuccessorStateV1 {
    encoder: FlatDecisionEncoderV4,
    extensions: FlatScoringExtensionsV4,
    tensorizer: NativeFlatTensorizerV4,
    tensor: NativeFlatDecisionTensorV4,
    sampler: WideCategoricalScratchV1,
    /// FlatV7 (`native_flat_tensorizer_v7.rs`): set only by the explicit
    /// V4-to-V7 transfer (`into_flat_v7_transfer_v1`); forks and sampling
    /// resets keep it. The V7 tensors share `tensor`'s storage.
    flat_v7: bool,
    tensorizer_v7: crate::native_flat_tensorizer_v7::NativeFlatTensorizerV7,
    /// FlatV8 (`native_flat_tensorizer_v8.rs`): set only by the V8 inclusion
    /// conversion (`into_flat_v8_v1`); forks and sampling resets keep it. The
    /// V8 tensors (196-wide action rows) share `tensor`'s storage, beside
    /// their pairing relation.
    flat_v8: bool,
    tensorizer_v8: crate::native_flat_tensorizer_v8::NativeFlatTensorizerV8,
    pairing: Vec<i64>,
}

impl FrozenPlayFreshSuccessorStateV1 {
    /// A fresh state of the same feature contract.
    fn fresh_like_v1(&self) -> Self {
        Self {
            flat_v7: self.flat_v7,
            flat_v8: self.flat_v8,
            ..Self::default()
        }
    }
}

/// Structural, not just numeric, identity gate for `fresh_successor`:
/// callers must bind it only to `FEATURE_CONTRACT_DIGEST_V4`/
/// `FEATURE_ENCODING_DIGEST_V4` (the fresh-lineage generation), never to
/// `FEATURE_CONTRACT_DIGEST_V3`/`FEATURE_ENCODING_DIGEST_V3` (the frozen
/// V3 generation) or any other generation's constants, mirroring the
/// non-relabeling discipline `expanded_deck_training_v1.rs`'s
/// `identity_valid`/`frozen_feature_identity_cannot_be_relabelled_as_successor`
/// already establishes for the V1-vs-V3 pair. This is new, additive code:
/// `identity_valid` itself is untouched.
pub(crate) fn fresh_successor_identity_valid_v1(
    feature_contract_digest: &str,
    feature_encoding_digest: &str,
) -> Result<(), String> {
    require(
        feature_contract_digest == FEATURE_CONTRACT_DIGEST_V4
            && feature_encoding_digest == FEATURE_ENCODING_DIGEST_V4,
        "fresh_successor feature identity must be the V4 fresh-lineage contract, never V3's",
    )
}

/// Exactly the two compiled fresh-lineage feature-contract generations that
/// `fresh_initialization_source.rs` and `expanded_deck_training_v1.rs` admit,
/// matched as a whole four-field tuple so a mixed tuple (say, a V3 contract
/// digest paired with a V4 encoding digest) can never pass by having each
/// field independently equal "V3 or V4". Mirrors `RuntimeContractGenerationV1`
/// (`phase1_agent_v1/package.rs`), applied to this crate's other fresh-lineage
/// axis; not a new idiom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FreshLineageGenerationV1 {
    V3,
    V4,
}

/// Single canonical whole-tuple classifier, reused by every reader of a
/// fresh-lineage source/target descriptor (the Rust fresh-initialization
/// reader and the successor identity gates), so the V3/V4 arms never drift
/// out of sync between call sites.
pub(crate) fn fresh_lineage_generation_v1(
    feature_contract_digest: &str,
    feature_encoding_digest: &str,
    features_source_sha256: &str,
    feature_descriptor_sha256: &str,
) -> Result<FreshLineageGenerationV1, String> {
    match (
        feature_contract_digest,
        feature_encoding_digest,
        features_source_sha256,
        feature_descriptor_sha256,
    ) {
        (
            FEATURE_CONTRACT_DIGEST_V3,
            FEATURE_ENCODING_DIGEST_V3,
            FEATURES_SOURCE_SHA256_V3,
            FEATURE_DESCRIPTOR_SHA256_V3,
        ) => Ok(FreshLineageGenerationV1::V3),
        (
            FEATURE_CONTRACT_DIGEST_V4,
            FEATURE_ENCODING_DIGEST_V4,
            FEATURES_SOURCE_SHA256_V4,
            FEATURE_DESCRIPTOR_SHA256_V4,
        ) => Ok(FreshLineageGenerationV1::V4),
        _ => Err(
            "fresh-lineage feature identity matches neither the compiled V3 nor V4 contract".into(),
        ),
    }
}

/// The full bundle of one generation's independently-versioned feature
/// identities, grouped so a stamping call site can never mix a field from
/// one compiled module (`native_flat_tensorizer_v3`) with a field from the
/// other (`native_flat_tensorizer_v4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FreshFeatureIdentityV1 {
    pub(crate) generation: FreshLineageGenerationV1,
    pub(crate) feature_schema_version: &'static str,
    pub(crate) feature_registry_version: &'static str,
    pub(crate) feature_contract_digest: &'static str,
    pub(crate) feature_encoding_digest: &'static str,
    pub(crate) features_source_sha256: &'static str,
    pub(crate) feature_descriptor_sha256: &'static str,
}

pub(crate) const FRESH_FEATURE_IDENTITY_V3: FreshFeatureIdentityV1 = FreshFeatureIdentityV1 {
    generation: FreshLineageGenerationV1::V3,
    feature_schema_version: FEATURE_SCHEMA_VERSION_V3,
    feature_registry_version: FEATURE_REGISTRY_VERSION_V3,
    feature_contract_digest: FEATURE_CONTRACT_DIGEST_V3,
    feature_encoding_digest: FEATURE_ENCODING_DIGEST_V3,
    features_source_sha256: FEATURES_SOURCE_SHA256_V3,
    feature_descriptor_sha256: FEATURE_DESCRIPTOR_SHA256_V3,
};

pub(crate) const FRESH_FEATURE_IDENTITY_V4: FreshFeatureIdentityV1 = FreshFeatureIdentityV1 {
    generation: FreshLineageGenerationV1::V4,
    feature_schema_version: FEATURE_SCHEMA_VERSION_V4,
    feature_registry_version: FEATURE_REGISTRY_VERSION_V4,
    feature_contract_digest: FEATURE_CONTRACT_DIGEST_V4,
    feature_encoding_digest: FEATURE_ENCODING_DIGEST_V4,
    features_source_sha256: FEATURES_SOURCE_SHA256_V4,
    feature_descriptor_sha256: FEATURE_DESCRIPTOR_SHA256_V4,
};

/// FlatV7 (Pauper London mulligans v1): the V4 tensor generation (same
/// shapes, forward family and in-game tensors) under its own feature
/// identity, which adds London pregame rows. Reached only through the
/// explicit V4-to-V7 transfer; the generation alone never distinguishes V7,
/// its digests do.
pub(crate) const FRESH_FEATURE_IDENTITY_V7: FreshFeatureIdentityV1 = FreshFeatureIdentityV1 {
    generation: FreshLineageGenerationV1::V4,
    feature_schema_version: crate::native_flat_tensorizer_v7::FEATURE_SCHEMA_VERSION_V7,
    feature_registry_version: crate::native_flat_tensorizer_v7::FEATURE_REGISTRY_VERSION_V7,
    feature_contract_digest: crate::native_flat_tensorizer_v7::FEATURE_CONTRACT_DIGEST_V7,
    feature_encoding_digest: crate::native_flat_tensorizer_v7::FEATURE_ENCODING_DIGEST_V7,
    features_source_sha256: crate::native_flat_tensorizer_v7::FEATURES_SOURCE_SHA256_V7,
    feature_descriptor_sha256: crate::native_flat_tensorizer_v7::FEATURE_DESCRIPTOR_SHA256_V7,
};

/// FlatV8 (the V8 inclusion contract, collab LANES/w4-combat-20261030/
/// DESIGN.md v5.1, section 5): FlatV7 plus the include column and the pairing
/// relation, scored by the V8 inclusion net. Of the V4 generation family, but
/// its tensors are its own shapes: the generation alone never distinguishes
/// V8, its digests do, and every V4 reader refuses its action width.
pub(crate) const FRESH_FEATURE_IDENTITY_V8: FreshFeatureIdentityV1 = FreshFeatureIdentityV1 {
    generation: FreshLineageGenerationV1::V4,
    feature_schema_version: crate::native_flat_tensorizer_v8::FEATURE_SCHEMA_VERSION_V8,
    feature_registry_version: crate::native_flat_tensorizer_v8::FEATURE_REGISTRY_VERSION_V8,
    feature_contract_digest: crate::native_flat_tensorizer_v8::FEATURE_CONTRACT_DIGEST_V8,
    feature_encoding_digest: crate::native_flat_tensorizer_v8::FEATURE_ENCODING_DIGEST_V8,
    features_source_sha256: crate::native_flat_tensorizer_v8::FEATURES_SOURCE_SHA256_V8,
    feature_descriptor_sha256: crate::native_flat_tensorizer_v8::FEATURE_DESCRIPTOR_SHA256_V8,
};

/// Computes the two byte-identity hashes `from_fresh_initialization_generation_v1`
/// verifies against a caller-declared identity: the flattened parameter-value
/// SHA256 (`initial_weights_sha256`) and the named layout SHA256
/// (`parameter_layout_sha256`). Factored out so the constructor's
/// verification and a test's synthetic-fixture construction share exactly
/// one computation, never two independently maintained copies.
fn fresh_parameter_evidence_v1(
    parameters: &[NativeNamedParameterV1],
) -> Result<(String, String), String> {
    let expected: Vec<_> = native_train_state_parameter_layout_v1().collect();
    require(
        parameters.len() == expected.len(),
        "fresh parameter tensor count differs",
    )?;
    // Fields are in canonical sorted order; names are frozen ASCII and
    // shapes/offsets are integers. No trailing newline enters the digest.
    #[derive(Serialize)]
    struct Layout<'a> {
        byte_count: usize,
        byte_offset: usize,
        name: &'a str,
        ordinal: usize,
        shape: &'a [usize],
    }
    let mut offset = 0usize;
    let mut layout = Vec::with_capacity(parameters.len());
    let mut weights = Sha256::new();
    for (ordinal, (parameter, (name, shape))) in parameters.iter().zip(expected).enumerate() {
        require(
            parameter.name == name && parameter.shape.as_slice() == shape,
            "fresh named parameter layout differs",
        )?;
        let byte_count = parameter
            .values
            .len()
            .checked_mul(4)
            .ok_or("parameter byte count overflow")?;
        layout.push(Layout {
            byte_count,
            byte_offset: offset,
            name,
            ordinal,
            shape,
        });
        offset = offset
            .checked_add(byte_count)
            .ok_or("parameter byte offset overflow")?;
        for value in &parameter.values {
            weights.update(value.to_bits().to_le_bytes());
        }
    }
    require(
        offset == PARAMETER_BYTES,
        "fresh parameter payload byte count differs",
    )?;
    Ok((
        format!("{:x}", weights.finalize()),
        hash(&serde_json::to_vec(&layout).map_err(|e| e.to_string())?),
    ))
}

impl FrozenPlayPolicyV1 {
    /// Shared validation for both fresh-lineage generations: exact feature
    /// identity tuple (against the caller-selected compiled generation),
    /// installed Net8 layout, weights hash and origin metadata. Neither
    /// `from_fresh_initialization_v1` nor `from_fresh_initialization_v4`
    /// duplicates this; they differ only in which compiled constants they
    /// pass in and which successor slot the result activates.
    fn from_fresh_initialization_generation_v1(
        model: NativePolicyValueNetV1,
        identity: FreshPlayPolicyIdentityV1,
        feature_identity: FreshFeatureIdentityV1,
    ) -> Result<(NativePolicyValueNetV1, Vec<f32>, PlayPolicyOriginV1), String> {
        identity.validate_v1()?;
        require(
            model.config_v1() == NativePolicyValueModelConfigV1::contract_v1()
                && identity.destination_card_db_hash == format!("{KERNEL_CARDDB_HASH:016x}")
                && identity.destination_registry_sha256 == hash(DESTINATION_REGISTRY)
                && identity.destination_card_count == crate::card_def::CARD_DEFS.len()
                && identity.feature_contract_digest == feature_identity.feature_contract_digest
                && identity.feature_encoding_digest == feature_identity.feature_encoding_digest
                && identity.features_source_sha256 == feature_identity.features_source_sha256
                && identity.feature_descriptor_sha256 == feature_identity.feature_descriptor_sha256,
            "fresh initialization does not bind this runtime and Net8 layout",
        )?;
        model.validate_parameters_v1().map_err(|e| e.to_string())?;
        let parameters = model.parameter_snapshot_v1();
        let (weights_sha256, parameter_layout_sha256) = fresh_parameter_evidence_v1(&parameters)?;
        require(
            identity.initial_weights_sha256 == weights_sha256
                && identity.initial_model_parameter_sha256 == model.parameter_manifest_sha256_v1()
                && identity.parameter_layout_sha256 == parameter_layout_sha256,
            "fresh initial parameter bytes or layout identity differs",
        )?;
        let embeddings = parameters
            .iter()
            .find(|p| p.name == "card_embedding.weight")
            .ok_or("embedding tensor absent")?
            .values
            .clone();
        let origin = PlayPolicyOriginV1::fresh_initialization_v1(identity)?;
        Ok((model, embeddings, origin))
    }

    /// Construct a V3 scorer from actual sampled initialization bytes. This
    /// validates installed state and metadata, not the Python producer's seed
    /// execution. The pinned artifact loader separately validates that evidence.
    pub(crate) fn from_fresh_initialization_v1(
        model: NativePolicyValueNetV1,
        identity: FreshPlayPolicyIdentityV1,
    ) -> Result<Self, String> {
        let (model, embeddings, identity) = Self::from_fresh_initialization_generation_v1(
            model,
            identity,
            FRESH_FEATURE_IDENTITY_V3,
        )?;
        Ok(Self {
            model: std::sync::Arc::new(model),
            embeddings,
            identity,
            encoder: FlatDecisionEncoderV2::default(),
            owned: OwnedScoringV1::default(),
            forward_scratch: NativePolicyValueForwardScratchV1::default(),
            row_cache: Default::default(),
            tensorizer: NativeFlatTensorizerV2::new(),
            tensor: NativeFlatDecisionTensorV2::default(),
            sampler: FastCategoricalScratch::default(),
            collection_sampler: None,
            fast_search_forward: false,
            input_contract: None,
            no_digest_check: None,
            s_model: None,
            s_state_digest_off: false,
            w_model: None,
            e_model: None,
            x_model: None,
            training_math: TrainingMathV1::PlatformLibm,
            inference_cache: None,
            inference_key: Vec::new(),
            inference_probe: None,
            #[cfg(feature = "gpu-exact-v1")]
            gpu_exact: Default::default(),
            #[cfg(unix)]
            net8_remote: Default::default(),
            seat_rng: [SplitMix64::seed(0), SplitMix64::seed(0)],
            sampling_initialized: false,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace: None,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_draw: None,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_draw_count: [0; 2],
            successor: Some(FrozenPlaySuccessorStateV3::default()),
            fresh_successor: None,
        })
    }

    /// V4 sibling of `from_fresh_initialization_v1`: the same validated Net8
    /// layout/weights/origin contract, but the identity's feature tuple must
    /// match the compiled V4 fresh-lineage constants (never V3's), and the
    /// constructed policy activates `fresh_successor`, never `successor`.
    /// Explicitly wires in the already-built `fresh_successor_identity_valid_v1`
    /// gate rather than reimplementing its check.
    pub(crate) fn from_fresh_initialization_v4(
        model: NativePolicyValueNetV1,
        identity: FreshPlayPolicyIdentityV1,
    ) -> Result<Self, String> {
        let (model, embeddings, identity) = Self::from_fresh_initialization_generation_v1(
            model,
            identity,
            FRESH_FEATURE_IDENTITY_V4,
        )?;
        fresh_successor_identity_valid_v1(
            identity.feature_contract_digest_v1(),
            identity.feature_encoding_digest_v1(),
        )?;
        Ok(Self {
            model: std::sync::Arc::new(model),
            embeddings,
            identity,
            encoder: FlatDecisionEncoderV2::default(),
            owned: OwnedScoringV1::default(),
            forward_scratch: NativePolicyValueForwardScratchV1::default(),
            row_cache: Default::default(),
            tensorizer: NativeFlatTensorizerV2::new(),
            tensor: NativeFlatDecisionTensorV2::default(),
            sampler: FastCategoricalScratch::default(),
            collection_sampler: None,
            fast_search_forward: false,
            input_contract: None,
            no_digest_check: None,
            s_model: None,
            s_state_digest_off: false,
            w_model: None,
            e_model: None,
            x_model: None,
            training_math: TrainingMathV1::PlatformLibm,
            inference_cache: None,
            inference_key: Vec::new(),
            inference_probe: None,
            #[cfg(feature = "gpu-exact-v1")]
            gpu_exact: Default::default(),
            #[cfg(unix)]
            net8_remote: Default::default(),
            seat_rng: [SplitMix64::seed(0), SplitMix64::seed(0)],
            sampling_initialized: false,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace: None,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_draw: None,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_draw_count: [0; 2],
            successor: None,
            fresh_successor: Some(FrozenPlayFreshSuccessorStateV1::default()),
        })
    }

    /// Single accessor for every site that stamps a feature-contract identity
    /// (trajectories, checkpoints, inference identities) from the actually
    /// loaded policy. No call site should ever hand-pick a hardcoded V3 (or
    /// V4) constant independently of what this policy's generation actually
    /// is; item 3's mitigation against a silent V4-encoded/V3-labeled
    /// mislabel is that every stamping site instead reads this.
    pub(crate) fn feature_identity_v1(&self) -> FreshFeatureIdentityV1 {
        if let Some(fresh) = &self.fresh_successor {
            if fresh.flat_v8 {
                FRESH_FEATURE_IDENTITY_V8
            } else if fresh.flat_v7 {
                FRESH_FEATURE_IDENTITY_V7
            } else {
                FRESH_FEATURE_IDENTITY_V4
            }
        } else {
            // Also the correct default for the plain V3 successor and for
            // any policy with neither successor active: this crate's fresh-
            // lineage trainer/collector never constructs the latter, and it
            // matches this accessor's pre-existing hardcoded-V3 behavior.
            FRESH_FEATURE_IDENTITY_V3
        }
    }

    /// Explicit construction from the independently verified registry-transfer
    /// envelope. The old import loader is unchanged and cannot select this path.
    pub(crate) fn from_registry_transfer_v1(
        transfer: &crate::phase1_registry_transfer_v1::VerifiedRegistryTransferV1,
        envelope_sha256: &str,
    ) -> Result<Self, String> {
        require(
            envelope_sha256.len() == 64
                && envelope_sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                && transfer.request_v1().destination_card_db_hash
                    == format!("{KERNEL_CARDDB_HASH:016x}")
                && transfer.request_v1().destination_registry_sha256 == hash(DESTINATION_REGISTRY),
            "registry transfer does not bind this runtime",
        )?;
        let model = transfer.model_v1().clone();
        let embeddings = model
            .parameter_snapshot_v1()
            .into_iter()
            .find(|p| p.name == "card_embedding.weight")
            .ok_or("embedding tensor absent")?
            .values;
        let mut identity = transfer.source_import_v1().clone();
        // Source export fields remain ancestry. Destination fields describe
        // the actual installed registry; actual_model_identity_v1 owns weights.
        identity.schema = "mtg-kernel-registry-transferred-play/v1".into();
        identity.destination_registry_sha256 =
            transfer.request_v1().destination_registry_sha256.clone();
        identity.destination_card_db_hash = transfer.request_v1().destination_card_db_hash.clone();
        identity.destination_card_count = transfer.receipt_v1().cards.len();
        identity.namespace_rule = transfer.receipt_v1().mapping_rule.clone();
        identity.appended_rows = format!(
            "{}; envelope_sha256={envelope_sha256}",
            transfer.receipt_v1().initializer
        );
        Ok(Self {
            model: std::sync::Arc::new(model),
            embeddings,
            identity: identity.into(),
            encoder: FlatDecisionEncoderV2::default(),
            owned: OwnedScoringV1::default(),
            forward_scratch: NativePolicyValueForwardScratchV1::default(),
            row_cache: Default::default(),
            tensorizer: NativeFlatTensorizerV2::new(),
            tensor: NativeFlatDecisionTensorV2::default(),
            sampler: FastCategoricalScratch::default(),
            collection_sampler: None,
            fast_search_forward: false,
            input_contract: None,
            no_digest_check: None,
            s_model: None,
            s_state_digest_off: false,
            w_model: None,
            e_model: None,
            x_model: None,
            training_math: TrainingMathV1::PlatformLibm,
            inference_cache: None,
            inference_key: Vec::new(),
            inference_probe: None,
            #[cfg(feature = "gpu-exact-v1")]
            gpu_exact: Default::default(),
            #[cfg(unix)]
            net8_remote: Default::default(),
            seat_rng: [SplitMix64::seed(0), SplitMix64::seed(0)],
            sampling_initialized: false,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace: None,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_draw: None,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_draw_count: [0; 2],
            successor: Some(FrozenPlaySuccessorStateV3::default()),
            fresh_successor: None,
        })
    }

    /// Explicit construction from a verified fresh-origin registry-transfer
    /// candidate. Nests the original fresh ancestry unchanged; the wrapper's
    /// own destination fields describe the current runtime, not the original
    /// import's stale ones. Does not call `from_fresh_initialization_v1`: it
    /// correctly requires the input identity's own destination fields to
    /// already match this runtime, which a pre-transfer fresh identity (still
    /// describing the OLD registry) does not have.
    pub(crate) fn from_fresh_registry_transfer_v1(
        transfer: &crate::phase1_registry_transfer_v1::FreshVerifiedRegistryTransferV1,
        envelope_sha256: &str,
    ) -> Result<Self, String> {
        require(
            envelope_sha256.len() == 64
                && envelope_sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                && transfer.request_v1().destination_card_db_hash
                    == format!("{KERNEL_CARDDB_HASH:016x}")
                && transfer.request_v1().destination_registry_sha256 == hash(DESTINATION_REGISTRY),
            "registry transfer does not bind this runtime",
        )?;
        let model = transfer.model_v1().clone();
        let embeddings = model
            .parameter_snapshot_v1()
            .into_iter()
            .find(|p| p.name == "card_embedding.weight")
            .ok_or("embedding tensor absent")?
            .values;
        let identity = TransferredFreshPlayPolicyIdentityV1 {
            schema: TRANSFERRED_FRESH_PLAY_SCHEMA_V1.into(),
            original: transfer.source_import_v1().clone(),
            destination_registry_sha256: transfer.request_v1().destination_registry_sha256.clone(),
            destination_card_db_hash: transfer.request_v1().destination_card_db_hash.clone(),
            destination_card_count: transfer.receipt_v1().cards.len(),
            transfer_envelope_sha256: envelope_sha256.into(),
        };
        Ok(Self {
            model: std::sync::Arc::new(model),
            embeddings,
            identity: PlayPolicyOriginV1::transferred_fresh_v1(identity)?,
            encoder: FlatDecisionEncoderV2::default(),
            owned: OwnedScoringV1::default(),
            forward_scratch: NativePolicyValueForwardScratchV1::default(),
            row_cache: Default::default(),
            tensorizer: NativeFlatTensorizerV2::new(),
            tensor: NativeFlatDecisionTensorV2::default(),
            sampler: FastCategoricalScratch::default(),
            collection_sampler: None,
            fast_search_forward: false,
            input_contract: None,
            no_digest_check: None,
            s_model: None,
            s_state_digest_off: false,
            w_model: None,
            e_model: None,
            x_model: None,
            training_math: TrainingMathV1::PlatformLibm,
            inference_cache: None,
            inference_key: Vec::new(),
            inference_probe: None,
            #[cfg(feature = "gpu-exact-v1")]
            gpu_exact: Default::default(),
            #[cfg(unix)]
            net8_remote: Default::default(),
            seat_rng: [SplitMix64::seed(0), SplitMix64::seed(0)],
            sampling_initialized: false,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace: None,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_draw: None,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_draw_count: [0; 2],
            successor: Some(FrozenPlaySuccessorStateV3::default()),
            fresh_successor: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn training_fixture_v3() -> Self {
        let model =
            NativePolicyValueNetV1::runner_fixed_v1(NativePolicyValueModelConfigV1::contract_v1())
                .unwrap();
        let parameters = model.parameter_snapshot_v1();
        let embeddings = parameters
            .iter()
            .find(|p| p.name == "card_embedding.weight")
            .unwrap()
            .values
            .clone();
        let mut policy = Self {
            model: std::sync::Arc::new(model),
            embeddings,
            identity: FrozenPlayPolicyIdentityV1 {
                schema: "test-only-import-ancestry".into(),
                source_export_schema: EXPORT_SCHEMA.into(),
                source_metadata_sha256: "a".repeat(64),
                weights_sha256: String::new(),
                model_parameter_sha256: String::new(),
                source_run_sha256: "b".repeat(64),
                source_generation: 7,
                source_git_commit: "1".repeat(40),
                source_card_db_hash: format!("{KERNEL_CARDDB_HASH:016x}"),
                destination_card_db_hash: format!("{KERNEL_CARDDB_HASH:016x}"),
                source_registry_sha256: "c".repeat(64),
                destination_registry_sha256: hash(DESTINATION_REGISTRY),
                source_card_count: crate::card_def::CARD_DEFS.len(),
                destination_card_count: crate::card_def::CARD_DEFS.len(),
                source_training_deck_ids: vec!["Rally".into(), "Rally".into()],
                namespace_rule: "test fixture".into(),
                appended_rows: "test fixture".into(),
                feature_contract_digest: FEATURE_CONTRACT_DIGEST_V3.into(),
                feature_encoding_digest: FEATURE_ENCODING_DIGEST_V3.into(),
                sampler_identity: FAST_CATEGORICAL_SAMPLER_VERSION.into(),
                reader_revalidated_store_chain: false,
                observation_successor: None,
            }
            .into(),
            encoder: FlatDecisionEncoderV2::default(),
            owned: OwnedScoringV1::default(),
            forward_scratch: NativePolicyValueForwardScratchV1::default(),
            row_cache: Default::default(),
            tensorizer: NativeFlatTensorizerV2::new(),
            tensor: NativeFlatDecisionTensorV2::default(),
            sampler: FastCategoricalScratch::default(),
            collection_sampler: None,
            fast_search_forward: false,
            input_contract: None,
            no_digest_check: None,
            s_model: None,
            s_state_digest_off: false,
            w_model: None,
            e_model: None,
            x_model: None,
            training_math: TrainingMathV1::PlatformLibm,
            inference_cache: None,
            inference_key: Vec::new(),
            inference_probe: None,
            #[cfg(feature = "gpu-exact-v1")]
            gpu_exact: Default::default(),
            #[cfg(unix)]
            net8_remote: Default::default(),
            seat_rng: [SplitMix64::seed(0), SplitMix64::seed(0)],
            sampling_initialized: false,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace: None,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_draw: None,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_draw_count: [0; 2],
            successor: Some(FrozenPlaySuccessorStateV3::default()),
            fresh_successor: None,
        };
        let installed = policy.actual_model_identity_v1();
        let PlayPolicyOriginV1::Imported(identity) = &mut policy.identity else {
            unreachable!("test fixture constructed an imported origin")
        };
        identity.weights_sha256 = installed.weights_sha256;
        identity.model_parameter_sha256 = installed.model_parameter_sha256;
        policy
    }

    /// V4 sibling of `training_fixture_v3`: same "Imported" weight-provenance
    /// origin (weight ancestry and feature-contract generation are
    /// independent axes, as `training_fixture_v3` itself already establishes
    /// by pairing an `Imported` origin with the wide V3 `successor`), but
    /// activates `fresh_successor`, not `successor`, with V4 digests.
    #[cfg(test)]
    pub(crate) fn training_fixture_v4() -> Self {
        let model =
            NativePolicyValueNetV1::runner_fixed_v1(NativePolicyValueModelConfigV1::contract_v1())
                .unwrap();
        let parameters = model.parameter_snapshot_v1();
        let embeddings = parameters
            .iter()
            .find(|p| p.name == "card_embedding.weight")
            .unwrap()
            .values
            .clone();
        let mut policy = Self {
            model: std::sync::Arc::new(model),
            embeddings,
            identity: FrozenPlayPolicyIdentityV1 {
                schema: "test-only-import-ancestry".into(),
                source_export_schema: EXPORT_SCHEMA.into(),
                source_metadata_sha256: "a".repeat(64),
                weights_sha256: String::new(),
                model_parameter_sha256: String::new(),
                source_run_sha256: "b".repeat(64),
                source_generation: 7,
                source_git_commit: "1".repeat(40),
                source_card_db_hash: format!("{KERNEL_CARDDB_HASH:016x}"),
                destination_card_db_hash: format!("{KERNEL_CARDDB_HASH:016x}"),
                source_registry_sha256: "c".repeat(64),
                destination_registry_sha256: hash(DESTINATION_REGISTRY),
                source_card_count: crate::card_def::CARD_DEFS.len(),
                destination_card_count: crate::card_def::CARD_DEFS.len(),
                source_training_deck_ids: vec!["Rally".into(), "Rally".into()],
                namespace_rule: "test fixture".into(),
                appended_rows: "test fixture".into(),
                feature_contract_digest: FEATURE_CONTRACT_DIGEST_V4.into(),
                feature_encoding_digest: FEATURE_ENCODING_DIGEST_V4.into(),
                sampler_identity: WIDE_CATEGORICAL_SAMPLER_VERSION_V1.into(),
                reader_revalidated_store_chain: false,
                observation_successor: None,
            }
            .into(),
            encoder: FlatDecisionEncoderV2::default(),
            owned: OwnedScoringV1::default(),
            forward_scratch: NativePolicyValueForwardScratchV1::default(),
            row_cache: Default::default(),
            tensorizer: NativeFlatTensorizerV2::new(),
            tensor: NativeFlatDecisionTensorV2::default(),
            sampler: FastCategoricalScratch::default(),
            collection_sampler: None,
            fast_search_forward: false,
            input_contract: None,
            no_digest_check: None,
            s_model: None,
            s_state_digest_off: false,
            w_model: None,
            e_model: None,
            x_model: None,
            training_math: TrainingMathV1::PlatformLibm,
            inference_cache: None,
            inference_key: Vec::new(),
            inference_probe: None,
            #[cfg(feature = "gpu-exact-v1")]
            gpu_exact: Default::default(),
            #[cfg(unix)]
            net8_remote: Default::default(),
            seat_rng: [SplitMix64::seed(0), SplitMix64::seed(0)],
            sampling_initialized: false,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace: None,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_draw: None,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_draw_count: [0; 2],
            successor: None,
            fresh_successor: Some(FrozenPlayFreshSuccessorStateV1::default()),
        };
        let installed = policy.actual_model_identity_v1();
        let PlayPolicyOriginV1::Imported(identity) = &mut policy.identity else {
            unreachable!("test fixture constructed an imported origin")
        };
        identity.weights_sha256 = installed.weights_sha256;
        identity.model_parameter_sha256 = installed.model_parameter_sha256;
        policy
    }

    pub fn load_v1(input: &FrozenPlayPolicyImportV1) -> Result<Self, String> {
        let metadata_bytes = read_bounded(&input.export_directory.join("metadata.json"), 65_536)?;
        require(
            hash(&metadata_bytes) == input.expected_metadata_sha256,
            "export metadata SHA differs",
        )?;
        let metadata: Value = serde_json::from_slice(&metadata_bytes).map_err(|e| e.to_string())?;
        require(
            string(&metadata, "/schema")? == EXPORT_SCHEMA,
            "export schema differs",
        )?;
        require(
            string(&metadata, "/parameter_encoding")? == PARAMETER_ENCODING,
            "parameter encoding differs",
        )?;
        require(
            number(&metadata, "/parameter_byte_count")? == PARAMETER_BYTES as u64,
            "parameter count differs",
        )?;
        for (path, expected) in [
            ("/architecture_identity", MODEL_ARCHITECTURE_VERSION_V1),
            ("/model_config_fingerprint", MODEL_CONFIG_FINGERPRINT_V1),
            ("/feature_contract_digest", FEATURE_CONTRACT_DIGEST_V1),
            ("/feature_encoding_digest", FEATURE_ENCODING_DIGEST_V1),
            ("/source_validation", EXPORT_VALIDATION),
        ] {
            require(
                string(&metadata, path)? == expected,
                &format!("inference contract differs: {path}"),
            )?;
        }
        require(
            string(&metadata, "/identity/model_parameter_sha256")?
                == input.expected_model_parameter_sha256,
            "independent model identity differs",
        )?;
        require(
            string(&metadata, "/source/checkpoint/expected_model_sha256")?
                == input.expected_model_parameter_sha256,
            "export source model identity differs",
        )?;
        require(
            string(&metadata, "/exporter_build/source_git_commit")?
                == input.source_registry_git_commit,
            "registry provenance does not name exporter commit",
        )?;
        require(
            input.expected_destination_card_db_hash == format!("{KERNEL_CARDDB_HASH:016x}"),
            "destination card database differs from the intended transfer",
        )?;

        let source_run_bytes = read_bounded(&input.source_run_path, 1_048_576)?;
        let source_run_sha = string(&metadata, "/identity/loaded_run_sha256")?;
        require(
            hash(&source_run_bytes) == source_run_sha,
            "source run SHA differs from export",
        )?;
        let source_run: Value =
            serde_json::from_slice(&source_run_bytes).map_err(|e| e.to_string())?;
        require(
            string(&source_run, "/contracts/model/architecture_identity")?
                == MODEL_ARCHITECTURE_VERSION_V1,
            "source run model architecture differs",
        )?;
        require(
            string(&source_run, "/contracts/tensorizer/feature_contract_digest")?
                == FEATURE_CONTRACT_DIGEST_V1
                && string(&source_run, "/contracts/tensorizer/feature_encoding_digest")?
                    == FEATURE_ENCODING_DIGEST_V1,
            "source run feature contracts differ",
        )?;

        let source_registry_bytes = read_bounded(&input.source_registry_path, 4_194_304)?;
        require(
            hash(&source_registry_bytes) == input.expected_source_registry_sha256,
            "source registry SHA differs",
        )?;
        let source_registry: Value =
            serde_json::from_slice(&source_registry_bytes).map_err(|e| e.to_string())?;
        let destination_registry: Value =
            serde_json::from_slice(DESTINATION_REGISTRY).map_err(|e| e.to_string())?;
        let (source_card_count, destination_card_count) =
            validate_card_namespace(&source_registry, &destination_registry)?;

        let raw = read_bounded(
            &input.export_directory.join("parameters.f32le"),
            PARAMETER_BYTES,
        )?;
        require(raw.len() == PARAMETER_BYTES, "parameter byte count differs")?;
        let weights_sha = hash(&raw);
        require(
            weights_sha == string(&metadata, "/parameter_section_sha256")?,
            "parameter SHA differs",
        )?;
        let parameters = decode_parameters(&raw)?;
        let embeddings = parameters
            .iter()
            .find(|p| p.name == "card_embedding.weight")
            .ok_or("card embedding tensor missing")?
            .values
            .clone();
        let mut model =
            NativePolicyValueNetV1::runner_fixed_v1(NativePolicyValueModelConfigV1::contract_v1())
                .map_err(|e| format!("model construction: {e:?}"))?;
        model
            .replace_parameter_snapshot_v1(&parameters)
            .map_err(|e| format!("parameter validation: {e:?}"))?;
        require(
            model.parameter_manifest_sha256_v1() == input.expected_model_parameter_sha256,
            "named-parameter digest differs",
        )?;
        let training_decks = source_run
            .pointer("/environment/deck_ids")
            .and_then(Value::as_array)
            .ok_or("source run deck ids missing")?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| "invalid source deck id".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let identity = FrozenPlayPolicyIdentityV1 {
            schema: "mtg-kernel-frozen-sideboard-play-transfer/v1".into(),
            source_export_schema: EXPORT_SCHEMA.into(),
            source_metadata_sha256: input.expected_metadata_sha256.clone(),
            weights_sha256: weights_sha,
            model_parameter_sha256: input.expected_model_parameter_sha256.clone(),
            source_run_sha256: source_run_sha.into(),
            source_generation: number(&metadata, "/identity/loaded_generation")?,
            source_git_commit: input.source_registry_git_commit.clone(),
            source_card_db_hash: string(&source_run, "/environment/card_db_hash_u64_hex")?.into(),
            destination_card_db_hash: format!("{KERNEL_CARDDB_HASH:016x}"),
            source_registry_sha256: input.expected_source_registry_sha256.clone(),
            destination_registry_sha256: hash(DESTINATION_REGISTRY),
            source_card_count,
            destination_card_count,
            source_training_deck_ids: training_decks,
            namespace_rule: "card-token=id+1; original registry entries identical except deck membership; append-only".into(),
            appended_rows: "unchanged exported rows; no training or strength claim for appended cards".into(),
            feature_contract_digest: FEATURE_CONTRACT_DIGEST_V1.into(),
            feature_encoding_digest: FEATURE_ENCODING_DIGEST_V1.into(),
            sampler_identity: FAST_CATEGORICAL_SAMPLER_VERSION.into(),
            reader_revalidated_store_chain: false,
            observation_successor: None,
        };
        Ok(Self {
            model: std::sync::Arc::new(model),
            embeddings,
            identity: identity.into(),
            encoder: FlatDecisionEncoderV2::default(),
            owned: OwnedScoringV1::default(),
            forward_scratch: NativePolicyValueForwardScratchV1::default(),
            row_cache: Default::default(),
            tensorizer: NativeFlatTensorizerV2::new(),
            tensor: NativeFlatDecisionTensorV2::default(),
            sampler: FastCategoricalScratch::default(),
            collection_sampler: None,
            fast_search_forward: false,
            input_contract: None,
            no_digest_check: None,
            s_model: None,
            s_state_digest_off: false,
            w_model: None,
            e_model: None,
            x_model: None,
            training_math: TrainingMathV1::PlatformLibm,
            inference_cache: None,
            inference_key: Vec::new(),
            inference_probe: None,
            #[cfg(feature = "gpu-exact-v1")]
            gpu_exact: Default::default(),
            #[cfg(unix)]
            net8_remote: Default::default(),
            seat_rng: [SplitMix64::seed(0), SplitMix64::seed(0)],
            sampling_initialized: false,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace: None,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_draw: None,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_draw_count: [0; 2],
            successor: None,
            fresh_successor: None,
        })
    }

    pub fn load_feature_transfer_v3(
        input: &FrozenPlayPolicyImportV1,
        transfer: &FrozenPlayObservationTransferV3,
    ) -> Result<Self, String> {
        require(
            transfer.expected_feature_contract_digest == FEATURE_CONTRACT_DIGEST_V3
                && transfer.expected_feature_encoding_digest == FEATURE_ENCODING_DIGEST_V3,
            "explicit V3 destination feature identity differs",
        )?;
        let mut policy = Self::load_v1(input)?;
        let PlayPolicyOriginV1::Imported(identity) = &mut policy.identity else {
            return Err("legacy observation transfer requires imported ancestry".into());
        };
        identity.observation_successor = Some(FrozenPlayObservationReceiptV3 {
            schema: "mtg-kernel-frozen-play-observation-transfer/v3".into(),
            source_feature_contract_digest: FEATURE_CONTRACT_DIGEST_V1.into(),
            source_feature_encoding_digest: FEATURE_ENCODING_DIGEST_V1.into(),
            destination: transfer.clone(),
            features_source_sha256: FEATURES_SOURCE_SHA256_V3.into(),
            feature_descriptor_sha256: FEATURE_DESCRIPTOR_SHA256_V3.into(),
            semantics: "rich V6 / flat V3 revision 3; exact public historical sources, chooser-only unordered library candidates, typed object-cost prefixes, private chosen-creature branch, visible refreshed paid power, and exact pending/queued Ward-to-targeter payment bindings; unchanged imported weights and dimensions; source inference transfer only, no learned competence claim".into(),
        });
        identity.feature_contract_digest = FEATURE_CONTRACT_DIGEST_V3.into();
        identity.feature_encoding_digest = FEATURE_ENCODING_DIGEST_V3.into();
        policy.successor = Some(FrozenPlaySuccessorStateV3::default());
        Ok(policy)
    }

    pub fn identity_v1(&self) -> &PlayPolicyOriginV1 {
        &self.identity
    }

    /// A fork for a search role: [`Self::fork_for_collection_v3`], and for an
    /// S policy without the state digest (`s_state_digest_off`). The search
    /// reads only S's logits and value, which the digest never reaches.
    pub(crate) fn fork_for_search_v1(&self) -> Result<Self, String> {
        let mut fork = self.fork_for_collection_v3()?;
        fork.s_state_digest_off = self.s_model.is_some() && s_search_digest_skip_v1();
        Ok(fork)
    }

    /// Whether this policy's V4 tensorization skips the state digest.
    #[cfg(test)]
    pub(crate) fn s_state_digest_off_v1(&self) -> bool {
        self.s_state_digest_off
    }

    /// A private CPU collector with the same installed weights and ancestry.
    /// Encoders, tensors, samplers and RNG streams start fresh, rather than
    /// sharing mutable inference state or carrying a previous episode forward.
    /// The collector must reset physical-seat sampling before its first action.
    pub(crate) fn fork_for_collection_v3(&self) -> Result<Self, String> {
        require(
            self.successor.is_some() || self.fresh_successor.is_some(),
            "parallel collection requires explicit successor features",
        )?;
        Ok(Self {
            model: std::sync::Arc::clone(&self.model),
            embeddings: self.embeddings.clone(),
            identity: self.identity.clone(),
            encoder: FlatDecisionEncoderV2::default(),
            owned: OwnedScoringV1::default(),
            forward_scratch: NativePolicyValueForwardScratchV1::default(),
            row_cache: Default::default(),
            tensorizer: NativeFlatTensorizerV2::new(),
            tensor: NativeFlatDecisionTensorV2::default(),
            sampler: FastCategoricalScratch::default(),
            collection_sampler: self
                .collection_sampler
                .as_ref()
                .map(|_| UnclampedSoftmaxScratchV1::default()),
            fast_search_forward: self.fast_search_forward,
            input_contract: self.input_contract.clone(),
            no_digest_check: self.no_digest_check.clone(),
            s_model: self.s_model.clone(),
            s_state_digest_off: self.s_state_digest_off,
            w_model: self.w_model.clone(),
            e_model: self.e_model.clone(),
            x_model: self.x_model.clone(),
            training_math: self.training_math,
            inference_cache: self.inference_cache.clone(),
            inference_key: Vec::new(),
            inference_probe: None,
            #[cfg(feature = "gpu-exact-v1")]
            gpu_exact: Default::default(),
            #[cfg(unix)]
            net8_remote: Default::default(),
            seat_rng: [SplitMix64::seed(0), SplitMix64::seed(0)],
            sampling_initialized: false,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace: None,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_draw: None,
            #[cfg(feature = "gameplay-decision-trace-v1")]
            trace_draw_count: [0; 2],
            successor: self
                .successor
                .is_some()
                .then(FrozenPlaySuccessorStateV3::default),
            fresh_successor: self
                .fresh_successor
                .as_ref()
                .map(FrozenPlayFreshSuccessorStateV1::fresh_like_v1),
        })
    }

    /// This policy without its successor features, as `load_v1` alone returns
    /// one, so `fork_for_collection_v3` refuses it. For tests of how a caller
    /// treats a policy that cannot be forked.
    #[cfg(test)]
    pub(crate) fn without_successor_features_for_test_v1(mut self) -> Self {
        self.successor = None;
        self.fresh_successor = None;
        self
    }

    /// The explicit V4-to-V7 same-shape transfer (FlatV7, design
    /// docs/design/pauper_london_mulligans_v1.md, sections 5 and 6), as V3 to
    /// V4 was: the installed V4 parameters unchanged, scored under the V7
    /// identity. In-game decisions score exactly as under V4; only London
    /// pregame rows are new. Refused for every other generation, an already
    /// transferred policy and the no-state-digest contract.
    pub(crate) fn into_flat_v7_transfer_v1(mut self) -> Result<Self, String> {
        require(
            self.s_model.is_none(),
            "this operation is net-8's; a policy with native S refuses it",
        )?;
        require(
            self.w_model.is_none(),
            "this operation is net-8's; a policy with the wide net (net-8w128) refuses it",
        )?;
        require(
            self.successor.is_none() && self.input_contract.is_none(),
            "the V4-to-V7 transfer requires a V4 policy with its original inputs",
        )?;
        let fresh = self
            .fresh_successor
            .as_mut()
            .ok_or("the V4-to-V7 transfer requires a V4 fresh-lineage policy")?;
        require(
            !fresh.flat_v7 && !fresh.flat_v8,
            "the policy already has the V7 identity",
        )?;
        *fresh = FrozenPlayFreshSuccessorStateV1 {
            flat_v7: true,
            ..FrozenPlayFreshSuccessorStateV1::default()
        };
        Ok(self)
    }

    /// The V8 inclusion conversion of a V4 (or FlatV7) fresh-lineage policy
    /// (collab LANES/w4-combat-20261030/DESIGN.md v5.1, section 5): its net
    /// becomes the V8 inclusion net with every new coordinate +0, which
    /// computes the same function (the pairing path's first layer is also +0
    /// here; a converted checkpoint, restored next, supplies the seeded
    /// draws, `native_policy_train_step_v1::v8_inclusion_v1`), and it scores
    /// FlatV8 rows. Refused for every other generation, an already converted
    /// policy and the no-state-digest contract.
    pub(crate) fn into_flat_v8_v1(mut self) -> Result<Self, String> {
        require(
            self.s_model.is_none(),
            "this operation is net-8's; a policy with native S refuses it",
        )?;
        require(
            self.w_model.is_none(),
            "this operation is net-8's; a policy with the wide net (net-8w128) refuses it",
        )?;
        require(
            self.successor.is_none()
                && self.input_contract.is_none()
                && self.no_digest_check.is_none(),
            "the V8 conversion requires a V4 policy with its original inputs",
        )?;
        let fresh = self
            .fresh_successor
            .as_mut()
            .ok_or("the V8 conversion requires a V4 fresh-lineage policy")?;
        require(!fresh.flat_v8, "the policy already has the V8 identity")?;
        *fresh = FrozenPlayFreshSuccessorStateV1 {
            flat_v8: true,
            ..FrozenPlayFreshSuccessorStateV1::default()
        };
        self.model = std::sync::Arc::new(
            (*self.model)
                .clone()
                .into_v8_inclusion_v1(vec![
                    0.0;
                    crate::native_policy_value_net_v1::HIDDEN_DIM_V1
                        * crate::native_policy_value_net_v1::v8_inclusion_v1::V8_PAIRING_INPUT_DIM_V1
                ])
                .map_err(|e| e.to_string())?,
        );
        // Cached predictions and rows belong to the old net.
        self.inference_cache = None;
        self.inference_probe = None;
        self.row_cache = Default::default();
        #[cfg(feature = "gpu-exact-v1")]
        self.gpu_exact.clear();
        #[cfg(unix)]
        self.net8_remote.clear();
        Ok(self)
    }

    /// The pairing relation of the decision the V8 scorer last scored.
    pub(crate) fn last_scored_pairing_v8(&self) -> Result<&[i64], String> {
        self.fresh_successor
            .as_ref()
            .filter(|fresh| fresh.flat_v8)
            .map(|fresh| fresh.pairing.as_slice())
            .ok_or_else(|| "the pairing relation requires the V8 scorer".into())
    }

    /// The `f32` values `duplicate_loaded_v1` copies: the embedding table and
    /// any boxed no-state-digest check model. The duplicate shares the model
    /// and any S model or wide net (`Arc`), so their weights are not copied
    /// (`loaded_source_profile_v1`).
    pub(crate) fn owned_f32_len_v1(&self) -> usize {
        self.embeddings.len()
            + self
                .no_digest_check
                .as_ref()
                .map_or(0, |model| model.owned_f32_len_v1())
    }

    /// The net-8 model this policy shares with its duplicates and forks: its
    /// allocation's address, which tells live shared models apart, and the
    /// `f32` values it holds. Any installed S model or wide net is reported
    /// separately in [`Self::shared_models_f32_v1`].
    pub(crate) fn shared_model_f32_v1(&self) -> (usize, usize) {
        (
            std::sync::Arc::as_ptr(&self.model) as usize,
            self.model.owned_f32_len_v1(),
        )
    }

    /// Every shared model allocation held by this policy: its base net-8
    /// model and any installed native S model or wide net, each as
    /// `(allocation_identity, f32_len)`.
    pub(crate) fn shared_models_f32_v1(&self) -> [(usize, usize); 2] {
        let extra = if let Some(s_model) = &self.s_model {
            (
                std::sync::Arc::as_ptr(s_model) as usize,
                s_model.owned_f32_len_v1(),
            )
        } else if let Some(w_model) = &self.w_model {
            (
                std::sync::Arc::as_ptr(w_model) as usize,
                w_model.owned_f32_len_v1(),
            )
        } else {
            (0, 0)
        };
        [self.shared_model_f32_v1(), extra]
    }

    /// An exact duplicate of a policy in the state its loader returned it:
    /// no sampling started and no collection sampler, search forward,
    /// prediction cache, probe or trace attached. Anything else is refused.
    /// For such a policy every field `fork_for_collection_v3` resets already
    /// holds its constructed value, so the fork equals the original.
    pub(crate) fn duplicate_loaded_v1(&self) -> Result<Self, String> {
        require(
            !self.sampling_initialized
                && self.collection_sampler.is_none()
                && !self.fast_search_forward
                && self.inference_cache.is_none()
                && self.inference_key.is_empty()
                && self.inference_probe.is_none(),
            "only a policy in its loaded state can be duplicated",
        )?;
        #[cfg(feature = "gameplay-decision-trace-v1")]
        require(
            self.trace.is_none() && self.trace_draw.is_none() && self.trace_draw_count == [0; 2],
            "only a policy in its loaded state can be duplicated",
        )?;
        self.fork_for_collection_v3()
    }

    /// Private continuation with unchanged physical-seat RNG positions.
    /// The caller must bind this fork to a confirmed engine step; this does
    /// not reconstruct an engine state or authorize a continuation workload.
    pub(crate) fn fork_for_continuation_v1(&self) -> Result<Self, String> {
        require(
            self.sampling_initialized,
            "continuation requires initialized sampling",
        )?;
        let mut fork = self.fork_for_collection_v3()?;
        fork.seat_rng = self.seat_rng;
        #[cfg(feature = "gameplay-decision-trace-v1")]
        {
            fork.trace_draw_count = self.trace_draw_count;
        }
        fork.sampling_initialized = true;
        Ok(fork)
    }

    /// The same continuation fork with only its private sampler streams
    /// reseeded. In particular, do not reset caches through reset_for_game.
    pub(crate) fn fork_for_seeded_continuation_v1(&self, seeds: [u64; 2]) -> Result<Self, String> {
        let mut fork = self.fork_for_continuation_v1()?;
        fork.seat_rng = seeds.map(SplitMix64::seed);
        #[cfg(feature = "gameplay-decision-trace-v1")]
        {
            fork.trace_draw_count = [0; 2];
        }
        Ok(fork)
    }

    /// Switch this policy's own decisions to the line (b) collection
    /// sampler. Collection forks inherit it; opponents never do.
    pub(crate) fn enable_unclamped_collection_sampler_v1(&mut self) {
        self.collection_sampler = Some(UnclampedSoftmaxScratchV1::default());
    }

    /// Score with the search-only fast forward from now on (and in forks).
    /// Outputs differ from the ordinary forward only in the last bits of
    /// each tanh; ordinary play, training and evaluation never set this.
    pub(crate) fn enable_fast_search_forward_v1(&mut self) {
        self.set_fast_search_forward_v1(true);
    }

    /// Frozen-root reconstruction uses ordinary play before the search driver
    /// restores its explicitly declared activation mode.
    pub(crate) fn set_fast_search_forward_v1(&mut self, enabled: bool) {
        self.fast_search_forward = enabled;
    }

    /// The activation every ordinary forward of this policy uses: the
    /// search-only fast forward when a search driver turned it on, else the
    /// training math's tanh.
    fn forward_mode_v1(&self) -> ForwardActivationModeV1 {
        if self.fast_search_forward {
            ForwardActivationModeV1::FastSearchTanh
        } else {
            self.training_math.forward_activation_v1()
        }
    }

    pub(crate) fn training_math_v1(&self) -> TrainingMathV1 {
        self.training_math
    }

    /// Score with `math`'s tanh from now on (and in forks): the policy
    /// forwards of collection and the update's replay checks.
    pub(crate) fn set_training_math_v1(&mut self, math: TrainingMathV1) {
        self.training_math = math;
    }

    /// A fork that plays another seat as a frozen policy: its declared
    /// production sampler, never the learner's collection mode.
    pub(crate) fn with_legacy_collection_sampler_v1(mut self) -> Self {
        self.collection_sampler = None;
        self
    }

    /// The collection sampler identity when the line (b) mode is active.
    pub(crate) fn collection_sampler_identity_v1(&self) -> Option<&'static str> {
        self.collection_sampler
            .as_ref()
            .map(|_| UNCLAMPED_SOFTMAX_SAMPLER_VERSION_V1)
    }

    /// Active runtime capability, separate from the historical import receipt.
    /// Narrow decisions still execute the frozen sampler verbatim. Both wide
    /// generations (V3's `successor` and V4's `fresh_successor`) share the
    /// same wide sampler identity and action bound.
    pub fn runtime_sampler_identity_v1(&self) -> &'static str {
        if self.collection_sampler.is_some() {
            UNCLAMPED_SOFTMAX_SAMPLER_VERSION_V1
        } else if self.successor.is_some() || self.fresh_successor.is_some() {
            WIDE_CATEGORICAL_SAMPLER_VERSION_V1
        } else {
            FAST_CATEGORICAL_SAMPLER_VERSION
        }
    }

    pub fn runtime_sampler_max_actions_v1(&self) -> usize {
        if self.collection_sampler.is_some() {
            UNCLAMPED_SOFTMAX_MAX_ACTIONS_V1
        } else if self.successor.is_some() || self.fresh_successor.is_some() {
            WIDE_CATEGORICAL_MAX_ACTIONS_V1
        } else {
            FAST_CATEGORICAL_MAX_ACTIONS
        }
    }

    /// The contract digest `actual_model_identity_v1` reports: the installed
    /// input contract's, else the import's. A FlatV7 or FlatV8 transfer keeps
    /// the import's (V4) digest here; its effective identity is
    /// `feature_identity_v1`.
    pub(crate) fn model_feature_contract_digest_v1(&self) -> &str {
        self.input_contract.as_ref().map_or_else(
            || self.identity.feature_contract_digest_v1(),
            |contract| contract.digest.as_str(),
        )
    }

    pub fn actual_model_identity_v1(&self) -> PlayModelIdentityV1 {
        if let Some(x_model) = &self.x_model {
            let architecture = crate::expanded_deck_training_v1::x_learner_v1::X_ARCHITECTURE_V1;
            return PlayModelIdentityV1 {
                schema: "mtg-kernel-actual-play-model/v1".into(),
                weights_sha256: x_model.state_v1().to_owned(),
                model_parameter_sha256: format!("{:x}", Sha256::digest(architecture.as_bytes())),
                embedding_table_sha256: x_model.state_v1().to_owned(),
                feature_contract_digest: self.model_feature_contract_digest_v1().to_owned(),
                feature_encoding_digest: self.identity.feature_encoding_digest_v1().to_owned(),
                card_db_hash: self.identity.destination_card_db_hash_v1().to_owned(),
            };
        }
        if let Some(e_model) = &self.e_model {
            let weights = format!("{:x}", Sha256::digest(
                e_model.values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
            ));
            let manifest = format!("{:x}", Sha256::digest(
                format!("{}\n{:?}", crate::expanded_deck_training_v1::e_learner_v1::E_ARCHITECTURE_V1, e_model.config())
                    .as_bytes(),
            ));
            return PlayModelIdentityV1 {
                schema: "mtg-kernel-actual-play-model/v1".into(),
                weights_sha256: weights.clone(),
                model_parameter_sha256: manifest,
                embedding_table_sha256: weights,
                feature_contract_digest: self.model_feature_contract_digest_v1().to_owned(),
                feature_encoding_digest: self.identity.feature_encoding_digest_v1().to_owned(),
                card_db_hash: self.identity.destination_card_db_hash_v1().to_owned(),
            };
        }
        if let Some(s_model) = &self.s_model {
            return PlayModelIdentityV1 {
                schema: "mtg-kernel-actual-play-model/v1".into(),
                weights_sha256: s_model.parameter_sha256_v1(),
                model_parameter_sha256: s_model.manifest_sha256_v1(),
                embedding_table_sha256: s_model.card_table_sha256_v1(),
                feature_contract_digest: self.model_feature_contract_digest_v1().to_owned(),
                feature_encoding_digest: self.identity.feature_encoding_digest_v1().to_owned(),
                card_db_hash: self.identity.destination_card_db_hash_v1().to_owned(),
            };
        }
        if let Some(w_model) = &self.w_model {
            let mut weights = Sha256::new();
            let mut embeddings = Sha256::new();
            w_model.visit_parameters_wide_v1(|name, _, values| {
                for value in values {
                    let bytes = value.to_bits().to_le_bytes();
                    weights.update(bytes);
                    if name == "card_embedding.weight" {
                        embeddings.update(bytes);
                    }
                }
            });
            return PlayModelIdentityV1 {
                schema: "mtg-kernel-actual-play-model/v1".into(),
                weights_sha256: format!("{:x}", weights.finalize()),
                model_parameter_sha256: w_model.parameter_manifest_sha256_wide_v1(),
                embedding_table_sha256: format!("{:x}", embeddings.finalize()),
                feature_contract_digest: self.model_feature_contract_digest_v1().to_owned(),
                feature_encoding_digest: self.identity.feature_encoding_digest_v1().to_owned(),
                card_db_hash: self.identity.destination_card_db_hash_v1().to_owned(),
            };
        }
        let mut weights = Sha256::new();
        let mut embeddings = Sha256::new();
        self.model.visit_parameters_v1(|name, _, values| {
            for value in values {
                let bytes = value.to_bits().to_le_bytes();
                weights.update(bytes);
                if name == "card_embedding.weight" {
                    embeddings.update(bytes);
                }
            }
        });
        PlayModelIdentityV1 {
            schema: "mtg-kernel-actual-play-model/v1".into(),
            weights_sha256: format!("{:x}", weights.finalize()),
            model_parameter_sha256: self.model.parameter_manifest_sha256_v1(),
            embedding_table_sha256: format!("{:x}", embeddings.finalize()),
            feature_contract_digest: self.model_feature_contract_digest_v1().to_owned(),
            feature_encoding_digest: self.identity.feature_encoding_digest_v1().to_owned(),
            card_db_hash: self.identity.destination_card_db_hash_v1().to_owned(),
        }
    }

    /// Crate-only warm-start bridge. The caller owns the successor checkpoint
    /// identity; the original import receipt continues to describe the source.
    /// Independent train model with already validated parameters and derived
    /// inference weights. Avoid a snapshot conversion and second installation.
    pub(crate) fn training_model_v3(&self) -> NativePolicyValueNetV1 {
        assert!(
            self.s_model.is_none(),
            "training_model_v3 is net-8's; a policy with native S has no net-8 training model"
        );
        assert!(
            self.w_model.is_none(),
            "training_model_v3 is net-8's; a policy with the wide net has no net-8 training model"
        );
        (*self.model).clone()
    }

    pub(crate) fn training_parameters_v3(&self) -> Vec<NativeNamedParameterV1> {
        assert!(
            self.s_model.is_none(),
            "training_parameters_v3 is net-8's; a policy with native S has no net-8 parameters"
        );
        assert!(
            self.w_model.is_none(),
            "training_parameters_v3 is net-8's; a policy with the wide net has no net-8 parameters"
        );
        self.model.parameter_snapshot_v1()
    }

    /// Installs the no-state-digest input contract (`no_state_digest_v1`):
    /// the state-digest `columns` of `state_encoder.0.weight` (whose input
    /// width must be `input_width`) become zero, and the tensorizers stop
    /// hashing the state and give zero digest features. `contract_digest`
    /// becomes the model's feature contract digest. With `check`, the
    /// unconverted model is kept and every forward is compared with it.
    pub(crate) fn apply_no_state_digest_v1(
        &mut self,
        contract_digest: String,
        columns: std::ops::Range<usize>,
        input_width: usize,
        check: bool,
    ) -> Result<(), String> {
        self.apply_input_contract_v1(contract_digest, columns, input_width, None, check)
    }

    /// Installs the no-digests input contract (`no-digests-v1`): zeros both the
    /// state-digest columns of `state_encoder.0.weight` and the action-digest
    /// columns of `action_encoder.0.weight`, stopping both state and action
    /// SHA-512 hashing in the tensorizers.
    pub(crate) fn apply_no_digests_v1(
        &mut self,
        contract_digest: String,
        state_columns: std::ops::Range<usize>,
        state_input_width: usize,
        action_columns: std::ops::Range<usize>,
        action_input_width: usize,
        check: bool,
    ) -> Result<(), String> {
        self.apply_input_contract_v1(
            contract_digest,
            state_columns,
            state_input_width,
            Some((action_columns, action_input_width)),
            check,
        )
    }

    fn apply_input_contract_v1(
        &mut self,
        contract_digest: String,
        columns: std::ops::Range<usize>,
        input_width: usize,
        action: Option<(std::ops::Range<usize>, usize)>,
        check: bool,
    ) -> Result<(), String> {
        require(
            self.s_model.is_none(),
            "this operation is net-8's; a policy with native S refuses it",
        )?;
        require(
            self.w_model.is_none(),
            "this operation is net-8's; a policy with the wide net (net-8w128) refuses it",
        )?;
        require(
            self.input_contract.is_none(),
            "the no-state-digest contract is already installed",
        )?;
        let mut parameters = self.model.parameter_snapshot_v1();
        let weight = parameters
            .iter_mut()
            .find(|parameter| parameter.name == "state_encoder.0.weight")
            .ok_or("state encoder weight is missing")?;
        let &[rows, width] = weight.shape.as_slice() else {
            return Err("state encoder weight is not a matrix".into());
        };
        require(
            width == input_width
                && columns.start < columns.end
                && columns.end <= width
                && weight.values.len() == rows * width,
            "state encoder weight shape differs",
        )?;
        let original_columns = check.then(|| {
            weight
                .values
                .chunks_exact(width)
                .flat_map(|row| row[columns.clone()].iter().copied())
                .collect::<Vec<f32>>()
        });
        for row in weight.values.chunks_exact_mut(width) {
            row[columns.clone()].fill(0.0);
        }
        let bias = parameters
            .iter()
            .find(|parameter| parameter.name == "state_encoder.0.bias")
            .ok_or("state encoder bias is missing")?;
        require(
            bias.values.len() == rows && no_negative_zero_v1(&bias.values),
            "a state encoder bias of -0.0 has no exact no-state-digest conversion",
        )?;
        let mut original_action_columns = None;
        if let Some((ref action_columns, action_input_width)) = action {
            let a_weight = parameters
                .iter_mut()
                .find(|parameter| parameter.name == "action_encoder.0.weight")
                .ok_or("action encoder weight is missing")?;
            let &[a_rows, a_width] = a_weight.shape.as_slice() else {
                return Err("action encoder weight is not a matrix".into());
            };
            require(
                a_width == action_input_width
                    && action_columns.start < action_columns.end
                    && action_columns.end <= a_width
                    && a_weight.values.len() == a_rows * a_width,
                "action encoder weight shape differs",
            )?;
            original_action_columns = check.then(|| {
                a_weight
                    .values
                    .chunks_exact(a_width)
                    .flat_map(|row| row[action_columns.clone()].iter().copied())
                    .collect::<Vec<f32>>()
            });
            for row in a_weight.values.chunks_exact_mut(a_width) {
                row[action_columns.clone()].fill(0.0);
            }
            let a_bias = parameters
                .iter()
                .find(|parameter| parameter.name == "action_encoder.0.bias")
                .ok_or("action encoder bias is missing")?;
            require(
                a_bias.values.len() == a_rows && no_negative_zero_v1(&a_bias.values),
                "an action encoder bias of -0.0 has no exact no-digests conversion",
            )?;
        }
        let unconverted = check.then(|| Box::new((*self.model).clone()));
        std::sync::Arc::make_mut(&mut self.model)
            .replace_parameter_snapshot_v1(&parameters)
            .map_err(|e| e.to_string())?;
        // Cached predictions and rows belong to the old parameters.
        self.inference_cache = None;
        self.inference_probe = None;
        self.row_cache = Default::default();
        #[cfg(feature = "gpu-exact-v1")]
        self.gpu_exact.clear();
        self.input_contract = Some(InputContractV1 {
            digest: contract_digest,
            columns,
            input_width,
            action_columns: action,
            conversion: None,
            original_columns,
            original_action_columns,
        });
        self.no_digest_check = unconverted;
        Ok(())
    }

    /// Whether the installed input contract also omits per-action digests
    /// (`no-digests-v1`).
    pub(crate) fn action_digest_off_v1(&self) -> bool {
        self.input_contract
            .as_ref()
            .is_some_and(|contract| contract.action_columns.is_some())
    }

    /// The converted feature contract digest when the no-state-digest
    /// contract is installed.
    pub(crate) fn input_contract_v1(&self) -> Option<&str> {
        self.input_contract
            .as_ref()
            .map(|contract| contract.digest.as_str())
    }

    /// Binds the conversion record a training source pinned to the installed
    /// contract, once; training records name it.
    pub(crate) fn bind_input_contract_conversion_v1(
        &mut self,
        conversion: crate::expanded_deck_training_v1::PinnedFileV1,
    ) -> Result<(), String> {
        let contract = self
            .input_contract
            .as_mut()
            .ok_or("no no-state-digest contract is installed")?;
        require(
            contract.conversion.is_none(),
            "the no-state-digest conversion is already bound",
        )?;
        contract.conversion = Some(conversion);
        Ok(())
    }

    /// Whether the per-forward check model (`MTG_KERNEL_NO_STATE_DIGEST_CHECK`)
    /// is kept: the caches tag converted entries with it.
    pub(crate) fn no_state_digest_check_v1(&self) -> bool {
        self.no_digest_check.is_some()
    }

    /// The conversion record bound to the installed contract.
    pub(crate) fn input_contract_conversion_v1(
        &self,
    ) -> Option<&crate::expanded_deck_training_v1::PinnedFileV1> {
        self.input_contract
            .as_ref()
            .and_then(|contract| contract.conversion.as_ref())
    }

    pub(crate) fn replace_training_parameters_v3(
        &mut self,
        parameters: &[NativeNamedParameterV1],
    ) -> Result<(), String> {
        require(
            self.s_model.is_none(),
            "this operation is net-8's; a policy with native S refuses it",
        )?;
        require(
            self.w_model.is_none(),
            "this operation is net-8's; a policy with the wide net (net-8w128) refuses it",
        )?;
        require(
            self.successor.is_some() || self.fresh_successor.is_some(),
            "training requires explicit successor features",
        )?;
        // Under the no-state-digest contract the parameters must already hold
        // its invariants (never repaired here), and the check model follows
        // them with its original digest columns.
        let check_model = match &self.input_contract {
            None => None,
            Some(contract) => {
                let weight = parameters
                    .iter()
                    .find(|parameter| parameter.name == "state_encoder.0.weight")
                    .ok_or("state encoder weight is missing")?;
                require(
                    weight.shape.len() == 2
                        && weight.shape[1] == contract.input_width
                        && weight.values.len() == weight.shape[0] * contract.input_width,
                    "state encoder weight shape differs",
                )?;
                require(
                    crate::native_policy_train_step_v1::columns_are_positive_zero_v1(
                        &weight.values,
                        contract.input_width,
                        contract.columns.clone(),
                    ),
                    "no-state-digest contract: a state-digest weight column is not +0.0",
                )?;
                let bias = parameters
                    .iter()
                    .find(|parameter| parameter.name == "state_encoder.0.bias")
                    .ok_or("state encoder bias is missing")?;
                require(
                    no_negative_zero_v1(&bias.values),
                    "a state encoder bias of -0.0 has no exact no-state-digest conversion",
                )?;
                if let Some((ref action_columns, action_width)) = contract.action_columns {
                    let a_weight = parameters
                        .iter()
                        .find(|parameter| parameter.name == "action_encoder.0.weight")
                        .ok_or("action encoder weight is missing")?;
                    require(
                        a_weight.shape.len() == 2
                            && a_weight.shape[1] == action_width
                            && a_weight.values.len() == a_weight.shape[0] * action_width,
                        "action encoder weight shape differs",
                    )?;
                    require(
                        crate::native_policy_train_step_v1::columns_are_positive_zero_v1(
                            &a_weight.values,
                            action_width,
                            action_columns.clone(),
                        ),
                        "no-digests contract: an action-digest weight column is not +0.0",
                    )?;
                    let a_bias = parameters
                        .iter()
                        .find(|parameter| parameter.name == "action_encoder.0.bias")
                        .ok_or("action encoder bias is missing")?;
                    require(
                        no_negative_zero_v1(&a_bias.values),
                        "an action encoder bias of -0.0 has no exact no-digests conversion",
                    )?;
                }
                match (&self.no_digest_check, &contract.original_columns) {
                    (Some(check), Some(original)) => {
                        let mut restored = parameters.to_vec();
                        let weight = restored
                            .iter_mut()
                            .find(|parameter| parameter.name == "state_encoder.0.weight")
                            .ok_or("state encoder weight is missing")?;
                        let span = contract.columns.len();
                        require(
                            original.len() * contract.input_width == weight.values.len() * span,
                            "no-state-digest check columns differ in shape",
                        )?;
                        for (row, columns) in weight
                            .values
                            .chunks_exact_mut(contract.input_width)
                            .zip(original.chunks_exact(span))
                        {
                            row[contract.columns.clone()].copy_from_slice(columns);
                        }
                        if let Some((ref action_columns, action_width)) = contract.action_columns {
                            let original_action = contract
                                .original_action_columns
                                .as_ref()
                                .ok_or("no-state-digest check model is incomplete")?;
                            let a_weight = restored
                                .iter_mut()
                                .find(|parameter| parameter.name == "action_encoder.0.weight")
                                .ok_or("action encoder weight is missing")?;
                            let a_span = action_columns.len();
                            require(
                                original_action.len() * action_width
                                    == a_weight.values.len() * a_span,
                                "no-digests check action columns differ in shape",
                            )?;
                            for (row, cols) in a_weight
                                .values
                                .chunks_exact_mut(action_width)
                                .zip(original_action.chunks_exact(a_span))
                            {
                                row[action_columns.clone()].copy_from_slice(cols);
                            }
                        }
                        let mut model = (**check).clone();
                        model
                            .replace_parameter_snapshot_v1(&restored)
                            .map_err(|e| e.to_string())?;
                        Some(Box::new(model))
                    }
                    (None, None) => None,
                    _ => return Err("no-state-digest check model is incomplete".into()),
                }
            }
        };
        std::sync::Arc::make_mut(&mut self.model)
            .replace_parameter_snapshot_v1(parameters)
            .map_err(|e| e.to_string())?;
        if check_model.is_some() {
            self.no_digest_check = check_model;
        }
        // A cached prediction, cached rows and a probe namespace belong to the
        // old parameters.
        self.inference_cache = None;
        self.inference_probe = None;
        self.row_cache = Default::default();
        #[cfg(feature = "gpu-exact-v1")]
        self.gpu_exact.clear();
        // Replacement validates the whole model before committing. Copy the
        // installed table so sideboard inputs cannot retain ancestral rows.
        self.model.visit_parameters_v1(|name, _, values| {
            if name == "card_embedding.weight" {
                self.embeddings = values.to_vec();
            }
        });
        Ok(())
    }

    /// Read-only replay of an actor-visible training tensor against the
    /// installed model. This does not consume either physical seat's RNG.
    pub(crate) fn score_training_tensor_v3(
        &self,
        tensor: &NativeFlatDecisionTensorV3,
    ) -> Result<FrozenPlayDecisionScoresV1, String> {
        require(
            self.successor.is_some(),
            "training requires explicit successor features",
        )?;
        require(
            self.input_contract.is_none(),
            "stored tensors are not scored under the no-state-digest contract",
        )?;
        self.forward_training_tensor_v3(tensor)
    }

    fn forward_training_tensor_v3(
        &self,
        tensor: &NativeFlatDecisionTensorV3,
    ) -> Result<FrozenPlayDecisionScoresV1, String> {
        let output = self
            .model
            .forward_feature_transfer_v3_mode(
                encoded_decision_view_v3(tensor),
                self.training_math.forward_activation_v1(),
            )
            .map_err(|e| e.to_string())?;
        Ok(FrozenPlayDecisionScoresV1 {
            logits: output.logits,
            value: output.value,
        })
    }

    /// V4 sibling of `score_training_tensor_v3`.
    pub(crate) fn score_training_tensor_v4(
        &self,
        tensor: &NativeFlatDecisionTensorV4,
    ) -> Result<FrozenPlayDecisionScoresV1, String> {
        require(
            self.fresh_successor.is_some(),
            "training requires explicit V4 successor features",
        )?;
        require(
            self.input_contract.is_none(),
            "stored tensors are not scored under the no-state-digest contract",
        )?;
        self.forward_training_tensor_v4(tensor)
    }

    /// The update's replay of one stored training tensor of `generation`, its
    /// single scoring boundary for the serial and prepared paths. Without the
    /// no-state-digest contract this is exactly `score_training_tensor_v3` or
    /// `_v4`. Under it, the calling thread must be in the pinned MXCSR state
    /// and every state-digest input must be +0.0 (bits 0; -0.0 is refused
    /// too), since zero weight columns would hide a nonzero input in the
    /// forward but not in the weight gradient. Other readers of stored
    /// tensors keep the contract's refusal.
    pub(crate) fn score_replay_tensor_v1(
        &self,
        generation: FreshLineageGenerationV1,
        common: NativeFlatDecisionTensorV2,
        pairing: &[i64],
    ) -> Result<FrozenPlayDecisionScoresV1, String> {
        self.score_replay_tensor_ref_v1(generation, &common, pairing, None)
    }

    /// [`Self::score_replay_tensor_v1`] of a borrowed tensor. With `rows`,
    /// net-8's forward goes through that storage's exact row cache, as
    /// collection's forward does (`cached_forward_v1`): the same checks in
    /// the same order, the same errors and the same output, bit for bit.
    /// Consecutive decisions of a game repeat most of their rows, which are
    /// then copied instead of computed. The cached forward is the one that
    /// produced the stored outputs, so it is for rows that another forward
    /// checks as well; without `rows` this is the reference forward. Native S
    /// has no row cache, and `MTG_KERNEL_ROW_CACHE=0` turns it off: both
    /// take the reference forward.
    pub(crate) fn score_replay_tensor_ref_v1(
        &self,
        generation: FreshLineageGenerationV1,
        common: &NativeFlatDecisionTensorV2,
        pairing: &[i64],
        rows: Option<&mut ReplayForwardRowsV1>,
    ) -> Result<FrozenPlayDecisionScoresV1, String> {
        // FlatV8 (`into_flat_v8_v1`): its own tensors and pairing relation,
        // scored by the V8 inclusion net; every other policy has no relation.
        if self
            .fresh_successor
            .as_ref()
            .is_some_and(|fresh| fresh.flat_v8)
        {
            require(
                generation == FreshLineageGenerationV1::V4 && self.input_contract.is_none(),
                "FlatV8 replays are of the V4 generation without input contract",
            )?;
            return self.forward_replay_view_v1(
                ReplayForwardPathV1::V8,
                crate::native_flat_tensorizer_v8::encoded_decision_view_v8(common, pairing),
                rows,
            );
        }
        require(
            pairing.is_empty(),
            "only a FlatV8 policy replays a pairing relation",
        )?;
        // With no contract, exactly `score_training_tensor_v3` or `_v4`.
        match generation {
            FreshLineageGenerationV1::V3 => require(
                self.successor.is_some(),
                "training requires explicit successor features",
            )?,
            FreshLineageGenerationV1::V4 => require(
                self.fresh_successor.is_some(),
                "training requires explicit V4 successor features",
            )?,
        }
        if let Some(contract) = &self.input_contract {
            crate::deterministic_math_v1::verify_pinned_mxcsr_state_v1()
                .map_err(|e| format!("no-state-digest contract: {e:?}"))?;
            require(
                common
                    .state
                    .get(contract.columns.clone())
                    .is_some_and(|digest| digest.iter().all(|value| value.to_bits() == 0)),
                "no-state-digest contract: a stored state-digest input is not +0.0",
            )?;
            if let Some((ref action_columns, _)) = contract.action_columns {
                let row_width = crate::native_flat_tensorizer_v2::NATIVE_FLAT_ACTION_FEATURE_DIM_V2;
                require(
                    common.action_features.len().is_multiple_of(row_width)
                        && common.action_features.chunks_exact(row_width).all(|row| {
                            row.get(action_columns.clone())
                                .is_some_and(|digest| digest.iter().all(|v| v.to_bits() == 0))
                        }),
                    "no-digests contract: a stored action-digest input is not +0.0",
                )?;
            }
        }
        let view =
            crate::expanded_deck_training_v1::encoded_decision_view_generic_v1(common, generation);
        match generation {
            FreshLineageGenerationV1::V3 => {
                self.forward_replay_view_v1(ReplayForwardPathV1::V3, view, rows)
            }
            FreshLineageGenerationV1::V4 => {
                // As `forward_training_tensor_v4`: native S scores V4 rows.
                if let Some(e_model) = &self.e_model {
                    return entities_scores_v1(e_model, common);
                }
                if let Some(s_model) = &self.s_model {
                    let (logits, value) = s_model.score_tensor_v1(common)?;
                    return Ok(FrozenPlayDecisionScoresV1 { logits, value });
                }
                // And so does the wide net.
                if let Some(w_model) = &self.w_model {
                    return self.wide_forward_v1(w_model, view);
                }
                self.forward_replay_view_v1(ReplayForwardPathV1::V4, view, rows)
            }
        }
    }

    /// Net-8's forward of one stored tensor's `view` under `path`'s input
    /// contract: the reference forward (`forward_training_tensor_v3`, `_v4`
    /// and the FlatV8 replay), or with `rows` the same forward through the
    /// exact row cache.
    fn forward_replay_view_v1(
        &self,
        path: ReplayForwardPathV1,
        view: crate::native_policy_value_net_v1::NativeEncodedDecisionViewV1<'_>,
        rows: Option<&mut ReplayForwardRowsV1>,
    ) -> Result<FrozenPlayDecisionScoresV1, String> {
        let mode = self.training_math.forward_activation_v1();
        if let Some(rows) = rows.filter(|_| row_cache_enabled_v1()) {
            let config = match path {
                ReplayForwardPathV1::V3 => self.model.feature_transfer_config_v3(),
                ReplayForwardPathV1::V4 => self.model.feature_transfer_config_v4(),
                ReplayForwardPathV1::V8 => self.model.feature_transfer_config_v8(),
            };
            let (scratch, rows) = rows.bind_v1(&self.model);
            let output = self
                .model
                .forward_rows_cached_with_scratch_v1(view, config, scratch, rows, mode)
                .map_err(|e| e.to_string())?;
            return Ok(FrozenPlayDecisionScoresV1 {
                logits: output.logits.to_vec(),
                value: output.value,
            });
        }
        let output = match path {
            ReplayForwardPathV1::V3 => self.model.forward_feature_transfer_v3_mode(view, mode),
            ReplayForwardPathV1::V4 => self.model.forward_feature_transfer_v4_mode(view, mode),
            ReplayForwardPathV1::V8 => self.model.forward_feature_transfer_v8_mode(view, mode),
        }
        .map_err(|e| e.to_string())?;
        Ok(FrozenPlayDecisionScoresV1 {
            logits: output.logits,
            value: output.value,
        })
    }

    fn forward_training_tensor_v4(
        &self,
        tensor: &NativeFlatDecisionTensorV4,
    ) -> Result<FrozenPlayDecisionScoresV1, String> {
        if let Some(e_model) = &self.e_model {
            return entities_scores_v1(e_model, &tensor.common);
        }
        if let Some(s_model) = &self.s_model {
            let (logits, value) = s_model.score_tensor_v1(&tensor.common)?;
            return Ok(FrozenPlayDecisionScoresV1 { logits, value });
        }
        if let Some(w_model) = &self.w_model {
            return self.wide_forward_v1(w_model, encoded_decision_view_v4(tensor));
        }
        let output = self
            .model
            .forward_feature_transfer_v4_mode(
                encoded_decision_view_v4(tensor),
                self.training_math.forward_activation_v1(),
            )
            .map_err(|e| e.to_string())?;
        Ok(FrozenPlayDecisionScoresV1 {
            logits: output.logits,
            value: output.value,
        })
    }

    /// Borrow the input retained by the immediately preceding V3 scoring call.
    /// Recording callers must use it before any subsequent score or reset.
    /// This accessor performs no encoding, forward pass, or random sampling.
    pub(crate) fn last_scored_training_tensor_v3(
        &self,
    ) -> Result<&NativeFlatDecisionTensorV3, String> {
        self.successor
            .as_ref()
            .map(|state| &state.tensor)
            .ok_or_else(|| "native capture requires the V3 scorer".into())
    }

    /// The last scored decision's action records, in tensor row order: what
    /// the canonical action JSON (the action digest's message) is built from.
    #[cfg(test)]
    pub(crate) fn last_scored_actions_for_test_v1(
        &self,
    ) -> (
        &[crate::flat_policy_v2::FlatScorerActionCoreV2],
        &[FlatScorerActionRefV2],
    ) {
        (&self.owned.actions, &self.owned.action_refs)
    }

    /// V4 sibling of `last_scored_training_tensor_v3`.
    pub(crate) fn last_scored_training_tensor_v4(
        &self,
    ) -> Result<&NativeFlatDecisionTensorV4, String> {
        self.fresh_successor
            .as_ref()
            .map(|state| &state.tensor)
            .ok_or_else(|| "native capture requires the V4 scorer".into())
    }

    /// The installed model (read-only), for measurement-only forwards.
    #[cfg(feature = "experimental-burn-net8-packed-cuda-v1")]
    pub(crate) fn diagnostic_model_v1(&self) -> &NativePolicyValueNetV1 {
        &self.model
    }

    /// Measurement only (W4 combat diagnostics): the reference forward of the
    /// last decision the V4 or FlatV8 scorer scored, under `model` (the
    /// installed one when None), with its state and scorer hidden. FlatV8
    /// takes its own 196-wide rows and pairing relation. Uses the scoring
    /// call's activation mode; the caller compares the output with that
    /// call's scores.
    // The test lives in flat_v8_tests, which the limited builds leave out.
    #[cfg(any(
        all(test, not(feature = "limited-fdn-fixtures")),
        feature = "experimental-burn-net8-packed-cuda-v1"
    ))]
    pub(crate) fn diagnostic_last_hidden_v1(
        &self,
        model: Option<&NativePolicyValueNetV1>,
    ) -> Result<
        (
            FrozenPlayDecisionScoresV1,
            crate::native_policy_value_net_v1::NativeHiddenCaptureV1,
        ),
        String,
    > {
        require(
            self.input_contract.is_none(),
            "hidden capture is not defined under the no-state-digest contract",
        )?;
        require(
            self.s_model.is_none(),
            "hidden capture is net-8's; a policy with native S refuses it",
        )?;
        require(
            self.w_model.is_none(),
            "hidden capture is net-8's; a policy with the wide net refuses it",
        )?;
        let fresh = self
            .fresh_successor
            .as_ref()
            .ok_or("native capture requires the V4 scorer")?;
        require(!fresh.flat_v7, "hidden capture is not defined for FlatV7")?;
        let model = model.unwrap_or(&self.model);
        let (output, capture) = if fresh.flat_v8 {
            model
                .forward_feature_transfer_v8_hidden_v1(
                    crate::native_flat_tensorizer_v8::encoded_decision_view_v8(
                        &fresh.tensor.common,
                        &fresh.pairing,
                    ),
                    self.forward_mode_v1(),
                )
                .map_err(|e| format!("V8 hidden capture: {e:?}"))?
        } else {
            model
                .forward_feature_transfer_v4_hidden_v1(
                    encoded_decision_view_v4(&fresh.tensor),
                    self.forward_mode_v1(),
                )
                .map_err(|e| format!("V4 hidden capture: {e:?}"))?
        };
        Ok((
            FrozenPlayDecisionScoresV1 {
                logits: output.logits,
                value: output.value,
            },
            capture,
        ))
    }

    pub(crate) fn select_with_training_tensor_v3(
        &mut self,
        session: &FastActorSessionV1,
    ) -> Result<(u32, FrozenPlayDecisionScoresV1, NativeFlatDecisionTensorV3), String> {
        require(
            self.successor.is_some(),
            "training requires explicit successor features",
        )?;
        let FastActorResponseV1::Decision(decision) = session.current_response() else {
            return Err("cannot collect a terminal decision".into());
        };
        let scores = self.score_fast_session_v1(session)?;
        let selected = self.sample_scores(
            &scores.logits,
            decision.acting_player,
            decision.legal_action_count,
        )?;
        let tensor = self
            .successor
            .as_ref()
            .ok_or("missing successor tensor")?
            .tensor
            .clone();
        Ok((selected, scores, tensor))
    }

    /// V4 sibling of `select_with_training_tensor_v3`, for a policy with an
    /// active `fresh_successor`. The scoring/sampling path itself
    /// (`score_fast_session_v1`, `sample_scores`) is shared and already
    /// dispatches on the active successor; only the returned tensor type
    /// and the successor this reads from differ.
    pub(crate) fn select_with_training_tensor_v4(
        &mut self,
        session: &FastActorSessionV1,
    ) -> Result<(u32, FrozenPlayDecisionScoresV1, NativeFlatDecisionTensorV4), String> {
        self.select_with_training_tensor_offset_v4(session, None)
    }

    /// [`Self::select_with_training_tensor_v4`] with an optional London keep
    /// offset (`london_keep_offset_v1`): the draw uses the offset logits, the
    /// returned scores stay the raw scorer output. `None` is exactly the
    /// plain selection.
    pub(crate) fn select_with_training_tensor_offset_v4(
        &mut self,
        session: &FastActorSessionV1,
        london_keep_offset: Option<
            crate::expanded_deck_training_v1::london_keep_offset_v1::OffsetVectorV1,
        >,
    ) -> Result<(u32, FrozenPlayDecisionScoresV1, NativeFlatDecisionTensorV4), String> {
        require(
            self.fresh_successor.is_some(),
            "training requires explicit V4 successor features",
        )?;
        let FastActorResponseV1::Decision(decision) = session.current_response() else {
            return Err("cannot collect a terminal decision".into());
        };
        let scores = self.score_fast_session_v1(session)?;
        let tensor = self
            .fresh_successor
            .as_ref()
            .ok_or("missing fresh successor tensor")?
            .tensor
            .clone();
        let adjusted = match london_keep_offset {
            Some(offset) => {
                crate::expanded_deck_training_v1::london_keep_offset_v1::offset_logits_v1(
                    &scores.logits,
                    &tensor.common.state,
                    &tensor.common.action_features,
                    &offset,
                )?
            }
            None => None,
        };
        // An adjusted row is drawn from the unclamped sampler so the draw is
        // the softmax of exactly the logits the update trains on.
        let selected = self.sample_scores_with_v1(
            adjusted.as_deref().unwrap_or(&scores.logits),
            decision.acting_player,
            decision.legal_action_count,
            adjusted.is_some(),
        )?;
        Ok((selected, scores, tensor))
    }
    pub fn embedding_rows_v1(&self) -> &[f32] {
        &self.embeddings
    }
    pub const fn embedding_dim_v1(&self) -> usize {
        CARD_EMBEDDING_DIM_V1
    }

    /// Kernel card ids map to embedding tokens by adding one. Token zero is
    /// the fixed padding/unknown row; all ids must exist in this destination.
    pub fn card_embedding_v1(&self, card_id: u16) -> Result<&[f32], String> {
        require(
            usize::from(card_id) < self.identity.destination_card_count_v1(),
            "card id outside destination registry",
        )?;
        let start = (usize::from(card_id) + 1) * CARD_EMBEDDING_DIM_V1;
        Ok(&self.embeddings[start..start + CARD_EMBEDDING_DIM_V1])
    }

    /// Exact draw-state oracle for executor tests; no production API or work.
    #[cfg(test)]
    pub(crate) fn sampling_stream_snapshot_for_test_v1(&self) -> Vec<u8> {
        serde_json::to_vec(&self.seat_rng).expect("per-seat RNG state serializes")
    }

    pub fn reset_sampling_v1(&mut self, seeds: [u64; 2]) {
        self.seat_rng = [SplitMix64::seed(seeds[0]), SplitMix64::seed(seeds[1])];
        #[cfg(feature = "gameplay-decision-trace-v1")]
        {
            self.trace_draw_count = [0; 2];
        }
        self.sampling_initialized = true;
        self.encoder = FlatDecisionEncoderV2::default();
        self.owned = OwnedScoringV1::default();
        self.tensorizer = NativeFlatTensorizerV2::new();
        self.tensor = NativeFlatDecisionTensorV2::default();
        if let Some(successor) = &mut self.successor {
            let sampler = std::mem::take(&mut successor.sampler);
            *successor = FrozenPlaySuccessorStateV3 {
                sampler,
                ..FrozenPlaySuccessorStateV3::default()
            };
        }
        if let Some(fresh) = &mut self.fresh_successor {
            let sampler = std::mem::take(&mut fresh.sampler);
            *fresh = FrozenPlayFreshSuccessorStateV1 {
                sampler,
                ..fresh.fresh_like_v1()
            };
        }
    }

    /// The observation digest (`inference_cache_v1::observation_digest_v1`)
    /// of the encoded view the last successful `score_fast_session_v1` call
    /// forwarded, rebuilt from the tensor it left in place. Measurement only;
    /// call it right after that score. Native S and wide models refuse.
    pub(crate) fn last_observation_digest_v1(&self) -> Result<String, String> {
        use crate::inference_cache_v1::{observation_digest_v1, ForwardPathV1};
        require(
            self.s_model.is_none() && self.w_model.is_none(),
            "observation digest: native S and wide models are not supported",
        )?;
        Ok(if let Some(successor) = &self.successor {
            observation_digest_v1(
                ForwardPathV1::TransferV3,
                &encoded_decision_view_v3(&successor.tensor),
            )
        } else if let Some(fresh) = &self.fresh_successor {
            if fresh.flat_v8 {
                observation_digest_v1(
                    ForwardPathV1::TransferV8,
                    &crate::native_flat_tensorizer_v8::encoded_decision_view_v8(
                        &fresh.tensor.common,
                        &fresh.pairing,
                    ),
                )
            } else if fresh.flat_v7 {
                observation_digest_v1(
                    ForwardPathV1::TransferV7,
                    &crate::native_flat_tensorizer_v7::encoded_decision_view_v7(
                        &fresh.tensor.common,
                    ),
                )
            } else {
                observation_digest_v1(
                    ForwardPathV1::TransferV4,
                    &encoded_decision_view_v4(&fresh.tensor),
                )
            }
        } else {
            observation_digest_v1(ForwardPathV1::Flat, &encoded_decision_view_v1(&self.tensor))
        })
    }

    /// Scores only the actor-visible projection generated by the session.
    pub fn score_fast_session_v1(
        &mut self,
        session: &FastActorSessionV1,
    ) -> Result<FrozenPlayDecisionScoresV1, String> {
        let FastActorResponseV1::Decision(decision) = session.current_response() else {
            return Err("cannot score a terminal session".into());
        };
        if let Some(successor) = &mut self.successor {
            let span =
                crate::search_profile_v1::span(crate::search_profile_v1::Bucket::PolicyEncode);
            let encoded = session
                .encode_current_flat_scoring_decision_owned_v3(
                    decision,
                    &mut successor.encoder,
                    &mut self.owned.buffers(),
                )
                .map_err(|e| format!("V3 actor-visible encoding: {e:?}; decision={decision:?}"))?;
            self.owned.globals = encoded.globals;
            successor.extensions = encoded.extensions;
            drop(span);
            return self
                .score_owned()
                .map_err(|error| format!("{error}; decision={decision:?}"));
        }
        if let Some(fresh) = &mut self.fresh_successor {
            let span =
                crate::search_profile_v1::span(crate::search_profile_v1::Bucket::PolicyEncode);
            let encoded = session
                .encode_current_flat_scoring_decision_owned_v4(
                    decision,
                    &mut fresh.encoder,
                    &mut self.owned.buffers(),
                )
                .map_err(|e| format!("V4 actor-visible encoding: {e:?}; decision={decision:?}"))?;
            self.owned.globals = encoded.globals;
            fresh.extensions = encoded.extensions;
            drop(span);
            return self
                .score_owned()
                .map_err(|error| format!("{error}; decision={decision:?}"));
        }
        let span = crate::search_profile_v1::span(crate::search_profile_v1::Bucket::PolicyEncode);
        let encoded = session
            .encode_current_flat_scoring_decision_owned_v2(
                decision,
                &mut self.encoder,
                &mut self.owned.buffers(),
            )
            .map_err(|e| format!("actor-visible encoding: {e:?}; decision={decision:?}"))?;
        self.owned.globals = encoded.globals;
        drop(span);
        self.score_owned()
    }

    /// Test-only cost split of one V3 `score_fast_session_v1` call:
    /// (encode, tensorize, forward) seconds.
    #[cfg(test)]
    pub(crate) fn profile_score_phases_v3(&mut self, session: &FastActorSessionV1) -> [f64; 8] {
        use std::time::Instant;
        let FastActorResponseV1::Decision(decision) = session.current_response() else {
            panic!("terminal");
        };
        let mode = self.forward_mode_v1();
        let state_digest = self.input_contract.is_none();
        let action_digest = !self.action_digest_off_v1();
        let successor = self.successor.as_mut().expect("V3 policy");
        successor.tensorizer.set_state_digest_v1(state_digest);
        successor.tensorizer.set_action_digest_v1(action_digest);
        let t0 = Instant::now();
        let encoded = session
            .encode_current_flat_scoring_decision_owned_v3(
                decision,
                &mut successor.encoder,
                &mut self.owned.buffers(),
            )
            .unwrap();
        self.owned.globals = encoded.globals;
        successor.extensions = encoded.extensions;
        let t1 = Instant::now();
        successor
            .tensorizer
            .fill(
                FlatScoringDecisionViewV3::new(self.owned.view(), &successor.extensions),
                &mut successor.tensor,
            )
            .unwrap();
        let t2 = Instant::now();
        let out = self
            .model
            .forward_feature_transfer_v3_mode(encoded_decision_view_v3(&successor.tensor), mode)
            .unwrap();
        std::hint::black_box(out);
        let t3 = Instant::now();
        // Same tensor again, weights now hot in cache: the best case for
        // batching positions on CPU.
        for _ in 0..4 {
            std::hint::black_box(
                self.model
                    .forward_feature_transfer_v3_mode(
                        encoded_decision_view_v3(&successor.tensor),
                        mode,
                    )
                    .unwrap(),
            );
        }
        let t4 = Instant::now();
        let v = encoded_decision_view_v3(&successor.tensor);
        let rows = [
            v.object_features.len() / crate::native_policy_value_net_v1::OBJECT_FEATURE_DIM_V1,
            v.edge_features.len() / crate::native_policy_value_net_v1::EDGE_FEATURE_DIM_V1,
            v.action_ref_features.len()
                / crate::native_policy_value_net_v1::ACTION_REF_FEATURE_DIM_V1,
            v.action_features.len() / crate::native_policy_value_net_v1::ACTION_FEATURE_DIM_V1,
        ];
        [
            (t1 - t0).as_secs_f64(),
            (t2 - t1).as_secs_f64(),
            (t3 - t2).as_secs_f64(),
            (t4 - t3).as_secs_f64() / 4.0,
            rows[0] as f64,
            rows[1] as f64,
            rows[2] as f64,
            rows[3] as f64,
        ]
    }

    /// Diagnostic only: the V4 tensor filled by the most recent
    /// `score_fast_session_v1` call on a fresh-lineage (V4) policy.
    pub(crate) fn diagnostic_last_v4_tensor(&self) -> Option<&NativeFlatDecisionTensorV4> {
        self.fresh_successor.as_ref().map(|fresh| &fresh.tensor)
    }

    /// Diagnostic only: run the frozen V4 forward on an edited copy of a
    /// tensor (for input-ablation tests). Does not touch sampling state.
    pub(crate) fn diagnostic_forward_v4(
        &mut self,
        tensor: &NativeFlatDecisionTensorV4,
    ) -> Result<FrozenPlayDecisionScoresV1, String> {
        if let Some(e_model) = &self.e_model {
            return entities_scores_v1(e_model, &tensor.common);
        }
        if let Some(s_model) = &self.s_model {
            let (logits, value) = s_model.score_tensor_v1(&tensor.common)?;
            return Ok(FrozenPlayDecisionScoresV1 { logits, value });
        }
        if let Some(w_model) = &self.w_model {
            return self.wide_forward_v1(w_model, encoded_decision_view_v4(tensor));
        }
        require(
            self.input_contract.is_none(),
            "diagnostic forwards are not defined under the no-state-digest contract",
        )?;
        let output = self
            .model
            .forward_feature_transfer_v4_mode(
                encoded_decision_view_v4(tensor),
                self.training_math.forward_activation_v1(),
            )
            .map_err(|e| format!("diagnostic V4 forward: {e:?}"))?;
        Ok(FrozenPlayDecisionScoresV1 {
            logits: output.logits,
            value: output.value,
        })
    }

    pub fn select_fast_session_v1(&mut self, session: &FastActorSessionV1) -> Result<u32, String> {
        let FastActorResponseV1::Decision(decision) = session.current_response() else {
            return Err("cannot select from a terminal session".into());
        };
        let scores = self.score_fast_session_v1(session)?;
        let span = crate::search_profile_v1::span(crate::search_profile_v1::Bucket::PolicySample);
        let selected = self.sample_scores(
            &scores.logits,
            decision.acting_player,
            decision.legal_action_count,
        )?;
        drop(span);
        #[cfg(feature = "gameplay-decision-trace-v1")]
        self.capture_trace_v1(session, decision, selected, &scores);
        Ok(selected)
    }

    /// Ordinary-only comparison surface. The existing scorer and deployed
    /// sampler execute once; copied scores are passive diagnostic output.
    pub(crate) fn select_ordinary_comparison_v1(
        &mut self,
        session: &FastActorSessionV1,
    ) -> Result<(u32, FrozenPlayDecisionScoresV1), String> {
        self.validate_ensemble_member_v1()?;
        let FastActorResponseV1::Decision(decision) = session.current_response() else {
            return Err("cannot select from a terminal session".into());
        };
        let scores = self.score_fast_session_v1(session)?;
        let selected = self.sample_scores(
            &scores.logits,
            decision.acting_player,
            decision.legal_action_count,
        )?;
        Ok((selected, scores))
    }

    /// This first ensemble supports only the unchanged V4 deployed sampler.
    /// It does not create a trainable or search-capable policy wrapper.
    pub(crate) fn validate_ensemble_member_v1(&self) -> Result<(), String> {
        require(
            self.fresh_successor.is_some()
                && self.successor.is_none()
                && self.collection_sampler.is_none()
                && !self.fast_search_forward,
            "ensemble members require ordinary V4 scoring and the deployed wide sampler",
        )?;
        fresh_successor_identity_valid_v1(
            self.identity.feature_contract_digest_v1(),
            self.identity.feature_encoding_digest_v1(),
        )?;
        #[cfg(feature = "gameplay-decision-trace-v1")]
        require(
            self.trace.is_none(),
            "ensemble comparisons refuse legacy trace capture",
        )?;
        Ok(())
    }

    /// Commitment to both live seat streams, read without advancing either.
    pub(crate) fn ordinary_sampling_commitment_v1(&self) -> String {
        format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&self.seat_rng).expect("seat RNG serializes"))
        )
    }

    /// Draw once from an already validated Q64 mixture. This advances the
    /// same live stream as ordinary selection, without sampling either member.
    pub(crate) fn sample_ordinary_ensemble_v1(
        &mut self,
        masses: &[u128],
        seat: PlayerSeatV1,
        legal_count: u32,
    ) -> Result<u32, String> {
        self.validate_ensemble_member_v1()?;
        require(
            self.sampling_initialized,
            "reset both policy seeds before a game",
        )?;
        require(
            masses.len() == legal_count as usize
                && !masses.is_empty()
                && masses.len() <= WIDE_CATEGORICAL_MAX_ACTIONS_V1,
            "ensemble and legal action counts differ",
        )?;
        let total = masses
            .iter()
            .try_fold(0_u128, |sum, mass| sum.checked_add(*mass));
        require(
            total == Some(1_u128 << 64),
            "ensemble masses must sum to Q64",
        )?;
        let index = match seat {
            PlayerSeatV1::P0 => 0,
            PlayerSeatV1::P1 => 1,
        };
        let seed = self.seat_rng[index].next_u64();
        let draw = u128::from(crate::fast_sampler::splitmix64_first(seed));
        let mut cumulative = 0_u128;
        for (action, mass) in masses.iter().enumerate() {
            cumulative += mass;
            if cumulative > draw {
                return u32::try_from(action).map_err(|e| e.to_string());
            }
        }
        Err("ensemble inverse CDF is not total".into())
    }

    /// One actual forward and sampler draw; no legacy trace receipt is armed.
    #[cfg(feature = "viewer-recording-v1")]
    pub(crate) fn select_viewer_receipt_v1(
        &mut self,
        session: &FastActorSessionV1,
    ) -> Result<(u32, FrozenPlayDecisionScoresV1, Vec<String>), String> {
        if self.collection_sampler.is_some() || self.trace.is_some() {
            return Err("viewer capture requires the frozen sampler without a legacy trace".into());
        }
        let FastActorResponseV1::Decision(decision) = session.current_response() else {
            return Err("cannot select from a terminal session".into());
        };
        let scores = self.score_fast_session_v1(session)?;
        let selected = self.sample_scores(
            &scores.logits,
            decision.acting_player,
            decision.legal_action_count,
        )?;
        let width = scores.logits.len();
        let masses = if let Some(fresh) = &self.fresh_successor {
            fresh.sampler.last_masses_v1(width)
        } else if let Some(successor) = &self.successor {
            successor.sampler.last_masses_v1(width)
        } else {
            self.sampler.last_masses_v1(width)
        }
        .iter()
        .map(u128::to_string)
        .collect();
        Ok((selected, scores, masses))
    }

    fn score_owned(&mut self) -> Result<FrozenPlayDecisionScoresV1, String> {
        use crate::inference_cache_v1::ForwardPathV1;
        require(
            self.x_model.is_none(),
            "an x-graph policy decides only through select_xgraph_v1",
        )?;
        if self.e_model.is_some() {
            return self.score_owned_e_v1();
        }
        if self.s_model.is_some() {
            return self.score_owned_s_v1();
        }
        if self.w_model.is_some() {
            return self.score_owned_w_v1();
        }
        if self.input_contract.is_some() {
            // Zeroed and removed digest columns agree only in the pinned
            // environment (round to nearest, no flush-to-zero, no
            // denormals-are-zero), so check it before any forward or cache.
            crate::deterministic_math_v1::verify_pinned_mxcsr_state_v1()
                .map_err(|e| format!("no-state-digest contract: {e:?}"))?;
        }
        let mode = self.forward_mode_v1();
        let state_digest = self.input_contract.is_none();
        let action_digest = !self.action_digest_off_v1();
        let (path, view) = if let Some(successor) = &mut self.successor {
            successor.tensorizer.set_state_digest_v1(state_digest);
            successor.tensorizer.set_action_digest_v1(action_digest);
            successor
                .tensorizer
                .fill(
                    FlatScoringDecisionViewV3::new(self.owned.view(), &successor.extensions),
                    &mut successor.tensor,
                )
                .map_err(|e| format!("V3 visible tensorization: {e:?}"))?;
            (
                ForwardPathV1::TransferV3,
                encoded_decision_view_v3(&successor.tensor),
            )
        } else if let Some(fresh) = &mut self.fresh_successor {
            if fresh.flat_v8 {
                fresh.tensorizer_v8.set_state_digest_v1(state_digest);
                fresh.tensorizer_v8.set_action_digest_v1(action_digest);
                fresh
                    .tensorizer_v8
                    .fill(
                        FlatScoringDecisionViewV4::new(self.owned.view(), &fresh.extensions),
                        &mut fresh.tensor.common,
                        &mut fresh.pairing,
                    )
                    .map_err(|e| format!("V8 visible tensorization: {e:?}"))?;
                (
                    ForwardPathV1::TransferV8,
                    crate::native_flat_tensorizer_v8::encoded_decision_view_v8(
                        &fresh.tensor.common,
                        &fresh.pairing,
                    ),
                )
            } else if fresh.flat_v7 {
                fresh.tensorizer_v7.set_state_digest_v1(state_digest);
                fresh.tensorizer_v7.set_action_digest_v1(action_digest);
                fresh
                    .tensorizer_v7
                    .fill(
                        FlatScoringDecisionViewV4::new(self.owned.view(), &fresh.extensions),
                        &mut fresh.tensor.common,
                    )
                    .map_err(|e| format!("V7 visible tensorization: {e:?}"))?;
                (
                    ForwardPathV1::TransferV7,
                    crate::native_flat_tensorizer_v7::encoded_decision_view_v7(
                        &fresh.tensor.common,
                    ),
                )
            } else {
                fresh.tensorizer.set_state_digest_v1(state_digest);
                fresh.tensorizer.set_action_digest_v1(action_digest);
                fresh
                    .tensorizer
                    .fill(
                        FlatScoringDecisionViewV4::new(self.owned.view(), &fresh.extensions),
                        &mut fresh.tensor,
                    )
                    .map_err(|e| format!("V4 visible tensorization: {e:?}"))?;
                (
                    ForwardPathV1::TransferV4,
                    encoded_decision_view_v4(&fresh.tensor),
                )
            }
        } else {
            let span =
                crate::search_profile_v1::span(crate::search_profile_v1::Bucket::PolicyTensorize);
            self.tensorizer.set_state_digest_v1(state_digest);
            self.tensorizer.set_action_digest_v1(action_digest);
            self.tensorizer
                .fill(self.owned.view(), &mut self.tensor)
                .map_err(|e| format!("visible tensorization: {e:?}"))?;
            drop(span);
            (ForwardPathV1::Flat, encoded_decision_view_v1(&self.tensor))
        };
        // With MTG_NET8_SERVER set, net-8 scores on the PyTorch GPU server
        // (not bit-exact: the update then trains there too).
        #[cfg(unix)]
        if path != ForwardPathV1::TransferV8 {
            if let Some(scored) = crate::net8_remote_v1::collector_score_v1(&mut self.net8_remote, &self.model, &view) {
                let (logits, value) = scored?;
                let scores = FrozenPlayDecisionScoresV1 { logits, value };
                require(
                    scores.logits.len() == self.owned.actions.len()
                        && !scores.logits.is_empty()
                        && scores.logits.iter().all(|x| x.is_finite())
                        && scores.value.is_finite(),
                    "invalid frozen inference output",
                )?;
                return Ok(scores);
            }
        }
        // The exact GPU service gives the CPU forward's bits, so a collector
        // thread with a client may take it; caches and probes keep the CPU
        // path so their counters stay meaningful.
        #[cfg(feature = "gpu-exact-v1")]
        let gpu = (mode == ForwardActivationModeV1::LibmTanh
            && self.inference_cache.is_none()
            && self.inference_probe.is_none())
        .then(|| {
            crate::gpu_exact_v1::service::collector_forward_v1(
                &mut self.gpu_exact,
                &self.model,
                path,
                view,
            )
        })
        .flatten();
        #[cfg(not(feature = "gpu-exact-v1"))]
        let gpu: Option<Result<FrozenPlayDecisionScoresV1, String>> = None;
        let scores = match gpu {
            #[cfg(feature = "gpu-exact-v1")]
            Some(output) => output.map(|o| FrozenPlayDecisionScoresV1 {
                logits: o.logits,
                value: o.value,
            })?,
            #[cfg(not(feature = "gpu-exact-v1"))]
            Some(scores) => scores?,
            None => cached_forward_v1(
                &self.model,
                &mut self.forward_scratch,
                self.row_cache.get_or_insert_with(Default::default),
                self.inference_cache.as_ref(),
                &mut self.inference_key,
                self.inference_probe.as_mut(),
                path,
                mode,
                view,
            )?,
        };
        if let Some(unconverted) = &self.no_digest_check {
            let reference = uncached_forward_v1(
                unconverted,
                &mut NativePolicyValueForwardScratchV1::default(),
                path,
                mode,
                view,
            )?;
            check_converted_scores_v1(&reference, &scores)?;
        }
        require(
            scores.logits.len() == self.owned.actions.len()
                && !scores.logits.is_empty()
                && scores.logits.iter().all(|x| x.is_finite())
                && scores.value.is_finite(),
            "invalid frozen inference output",
        )?;
        Ok(scores)
    }

    /// `score_owned` under native S: the plain V4 tensorization (state digest
    /// included, which S drops itself), then S's forward, through the
    /// prediction cache when one is attached.
    fn score_owned_s_v1(&mut self) -> Result<FrozenPlayDecisionScoresV1, String> {
        let s_model = self.s_model.clone().ok_or("native S is not installed")?;
        let fresh = self
            .fresh_successor
            .as_mut()
            .ok_or("native S requires the V4 scorer")?;
        fresh
            .tensorizer
            .set_state_digest_v1(!self.s_state_digest_off);
        fresh
            .tensorizer
            .fill(
                FlatScoringDecisionViewV4::new(self.owned.view(), &fresh.extensions),
                &mut fresh.tensor,
            )
            .map_err(|e| format!("V4 visible tensorization: {e:?}"))?;
        let scores = cached_s_forward_v1(
            &s_model,
            &fresh.tensor,
            #[cfg(feature = "gpu-exact-v1")]
            &mut self.gpu_exact,
            self.inference_cache.as_ref(),
            &mut self.inference_key,
            self.inference_probe.as_mut(),
        )?;
        require(
            scores.logits.len() == self.owned.actions.len()
                && !scores.logits.is_empty()
                && scores.logits.iter().all(|x| x.is_finite())
                && scores.value.is_finite(),
            "invalid native S output",
        )?;
        Ok(scores)
    }

    /// Installs native S (the `s_model` field) on a plain FlatV4 policy (not
    /// FlatV7 or FlatV8, no no-state-digest contract or check model) before
    /// any prediction cache or probe is attached. A cache attached later is
    /// keyed by S's parameters.
    pub(crate) fn install_s_model_v1(
        &mut self,
        model: std::sync::Arc<crate::s_transformer_v1::SModelV1>,
    ) -> Result<(), String> {
        require(
            self.fresh_successor
                .as_ref()
                .is_some_and(|fresh| !fresh.flat_v7 && !fresh.flat_v8),
            "native S runs on a plain FlatV4 policy",
        )?;
        require(
            self.input_contract.is_none() && self.no_digest_check.is_none(),
            "native S reads the FlatV4 inputs without the no-state-digest contract",
        )?;
        require(
            self.inference_cache.is_none() && self.inference_probe.is_none(),
            "install native S before attaching a prediction cache or probe",
        )?;
        require(self.s_model.is_none(), "native S is already installed")?;
        require(
            self.w_model.is_none(),
            "native S and the wide net exclude each other",
        )?;
        self.s_model = Some(model);
        self.row_cache = Default::default();
        #[cfg(feature = "gpu-exact-v1")]
        self.gpu_exact.clear();
        Ok(())
    }

    /// Native S's model when installed: every V4 forward of this policy is
    /// then S's, which reads no training math.
    pub(crate) fn s_model_v1(&self) -> Option<&crate::s_transformer_v1::SModelV1> {
        self.s_model.as_deref()
    }

    /// Native S's model when this policy's replay of a V4 row without a
    /// pairing relation (`score_replay_tensor_ref_v1`) is exactly S's forward
    /// of the stored tensor: S on a V4 policy that is not FlatV8, without the
    /// no-state-digest contract.
    pub(crate) fn s_plain_v4_replay_v1(&self) -> Option<&crate::s_transformer_v1::SModelV1> {
        let plain = self
            .fresh_successor
            .as_ref()
            .is_some_and(|fresh| !fresh.flat_v8)
            && self.input_contract.is_none();
        self.s_model.as_deref().filter(|_| plain)
    }

    /// Installs the wide net (`w_model`) on a plain FlatV4 policy, with
    /// native S's preconditions (fresh-initialization FlatV4 shell, not FlatV7
    /// or FlatV8, no no-state-digest contract or check model, before any
    /// prediction cache or probe), under the platform libm and the ordinary
    /// forward. A cache attached later is keyed by the wide parameters.
    pub(crate) fn install_wide_model_v1(
        &mut self,
        model: std::sync::Arc<NativePolicyValueNetWideV1>,
    ) -> Result<(), String> {
        require(
            self.fresh_successor
                .as_ref()
                .is_some_and(|fresh| !fresh.flat_v7 && !fresh.flat_v8),
            "the wide net runs on a plain FlatV4 policy",
        )?;
        require(
            self.input_contract.is_none() && self.no_digest_check.is_none(),
            "the wide net reads the FlatV4 inputs without the no-state-digest contract",
        )?;
        require(
            self.inference_cache.is_none() && self.inference_probe.is_none(),
            "install the wide net before attaching a prediction cache or probe",
        )?;
        require(
            self.s_model.is_none(),
            "native S and the wide net exclude each other",
        )?;
        require(self.w_model.is_none(), "the wide net is already installed")?;
        require(
            self.training_math.is_platform_libm() && !self.fast_search_forward,
            "the wide net runs under the platform libm with the ordinary forward only",
        )?;
        self.w_model = Some(model);
        self.row_cache = Default::default();
        Ok(())
    }

    /// Whether the wide net is installed (every V4 forward is then its).
    pub(crate) fn has_wide_model_v1(&self) -> bool {
        self.w_model.is_some()
    }

    /// The wide net when installed: every V4 forward of this policy is then
    /// the wide net's.
    #[cfg(test)]
    pub(crate) fn wide_model_v1(&self) -> Option<&NativePolicyValueNetWideV1> {
        self.w_model.as_deref()
    }

    /// The wide net's V4 forward of `view`: the reference rows
    /// (`forward_feature_transfer_v4_wide_v1`, platform libm), which the wide
    /// train step's tape forward reproduces bit for bit. Refused under any
    /// other math or the search-only fast forward, which the wide net lacks.
    fn wide_forward_v1(
        &self,
        model: &NativePolicyValueNetWideV1,
        view: crate::native_policy_value_net_v1::NativeEncodedDecisionViewV1<'_>,
    ) -> Result<FrozenPlayDecisionScoresV1, String> {
        require(
            self.training_math.is_platform_libm() && !self.fast_search_forward,
            "the wide net runs under the platform libm with the ordinary forward only",
        )?;
        let output = model
            .forward_feature_transfer_v4_wide_v1(view)
            .map_err(|e| format!("explicit V4 wide feature transfer: {e:?}"))?;
        Ok(FrozenPlayDecisionScoresV1 {
            logits: output.logits,
            value: output.value,
        })
    }

    /// `score_owned` under the wide net: the plain V4 tensorization, then the
    /// wide forward, through the prediction cache when one is attached.
    /// `score_owned` under the entities net: the plain V4 tensorization,
    /// then the entities forward (no prediction cache).
    fn score_owned_e_v1(&mut self) -> Result<FrozenPlayDecisionScoresV1, String> {
        let e_model = self.e_model.clone().ok_or("the entities net is not installed")?;
        let fresh = self
            .fresh_successor
            .as_mut()
            .ok_or("the entities net requires the V4 scorer")?;
        fresh
            .tensorizer
            .fill(
                FlatScoringDecisionViewV4::new(self.owned.view(), &fresh.extensions),
                &mut fresh.tensor,
            )
            .map_err(|e| format!("V4 visible tensorization: {e:?}"))?;
        let scores = entities_scores_v1(&e_model, &fresh.tensor.common)?;
        require(
            scores.logits.len() == self.owned.actions.len(),
            "entities net scored a different action count",
        )?;
        Ok(scores)
    }

    /// Installs the entities net on a plain FlatV4 policy, before any
    /// prediction cache or probe is attached.
    pub(crate) fn install_entities_model_v1(
        &mut self,
        model: std::sync::Arc<crate::entities_net_v1::EntitiesNetV1>,
    ) -> Result<(), String> {
        require(
            self.fresh_successor
                .as_ref()
                .is_some_and(|fresh| !fresh.flat_v7 && !fresh.flat_v8)
                && self.input_contract.is_none()
                && self.no_digest_check.is_none()
                && self.inference_cache.is_none()
                && self.inference_probe.is_none()
                && self.s_model.is_none()
                && self.w_model.is_none()
                && self.e_model.is_none(),
            "the entities net installs once, alone, on a plain FlatV4 policy without a cache",
        )?;
        self.e_model = Some(model);
        self.row_cache = Default::default();
        Ok(())
    }

    /// Installs the x-graph net on a plain FlatV4 policy, before any
    /// prediction cache or probe is attached.
    pub(crate) fn install_xgraph_model_v1(
        &mut self,
        model: std::sync::Arc<crate::expanded_deck_training_v1::x_learner_v1::XModelV1>,
    ) -> Result<(), String> {
        require(
            self.fresh_successor
                .as_ref()
                .is_some_and(|fresh| !fresh.flat_v7 && !fresh.flat_v8)
                && self.input_contract.is_none()
                && self.no_digest_check.is_none()
                && self.inference_cache.is_none()
                && self.inference_probe.is_none()
                && self.s_model.is_none()
                && self.w_model.is_none()
                && self.e_model.is_none()
                && self.x_model.is_none(),
            "the x-graph net installs once, alone, on a plain FlatV4 policy without a cache",
        )?;
        self.x_model = Some(model);
        Ok(())
    }

    /// With the x-graph net installed, the session's decision as MageZero's
    /// XMage graph, scored on the GPU server (batched with the other
    /// collection threads' decisions) and drawn by this policy's sampler
    /// from the acting seat's stream, as every policy's draw is: the draw,
    /// the scores (in the session's candidate order) and the graph. None
    /// without it.
    pub(crate) fn select_xgraph_v1(
        &mut self,
        session: &FastActorSessionV1,
    ) -> Result<
        Option<(u32, FrozenPlayDecisionScoresV1, crate::expanded_deck_training_v1::x_learner_v1::XGraphRowV1)>,
        String,
    > {
        let Some(model) = self.x_model.clone() else {
            return Ok(None);
        };
        let FastActorResponseV1::Decision(decision) = session.current_response() else {
            return Err("cannot collect a terminal decision".into());
        };
        let graph = crate::expanded_deck_training_v1::x_learner_v1::XGraphRowV1::of_v1(
            &session.xmage_graph_v1(false).ok_or("no decision to encode")?,
        );
        let (logits, value) = model.score_v1(&graph)?;
        let selected = self.sample_scores(&logits, decision.acting_player, decision.legal_action_count)?;
        Ok(Some((selected, FrozenPlayDecisionScoresV1 { logits, value }, graph)))
    }

    fn score_owned_w_v1(&mut self) -> Result<FrozenPlayDecisionScoresV1, String> {
        let w_model = self
            .w_model
            .clone()
            .ok_or("the wide net is not installed")?;
        let fresh = self
            .fresh_successor
            .as_mut()
            .ok_or("the wide net requires the V4 scorer")?;
        fresh
            .tensorizer
            .fill(
                FlatScoringDecisionViewV4::new(self.owned.view(), &fresh.extensions),
                &mut fresh.tensor,
            )
            .map_err(|e| format!("V4 visible tensorization: {e:?}"))?;
        require(
            self.training_math.is_platform_libm() && !self.fast_search_forward,
            "the wide net runs under the platform libm with the ordinary forward only",
        )?;
        let scores = cached_w_forward_v1(
            &w_model,
            &fresh.tensor,
            self.inference_cache.as_ref(),
            &mut self.inference_key,
            self.inference_probe.as_mut(),
        )?;
        require(
            scores.logits.len() == self.owned.actions.len()
                && !scores.logits.is_empty()
                && scores.logits.iter().all(|x| x.is_finite())
                && scores.value.is_finite(),
            "invalid frozen inference output",
        )?;
        Ok(scores)
    }

    /// Shares a worker's prediction cache with this policy (and its later
    /// collection forks), keyed by the installed parameters' digest.
    pub(crate) fn attach_inference_cache_v1(
        &mut self,
        cache: &crate::inference_cache_v1::SharedV1,
    ) -> Result<(), String> {
        self.inference_cache = Some(crate::inference_cache_v1::PolicyCacheV1 {
            cache: cache.clone(),
            model: self.inference_model_v1()?,
        });
        Ok(())
    }

    /// The cache's model namespace: the installed parameters' digest (for
    /// native S, a digest of its family, config and parameters).
    fn inference_model_v1(&self) -> Result<[u8; 32], String> {
        if let Some(s_model) = &self.s_model {
            return Ok(s_model.cache_namespace_v1());
        }
        let digest = self.actual_model_identity_v1().weights_sha256;
        let mut model = [0u8; 32];
        for (i, byte) in model.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&digest[2 * i..2 * i + 2], 16).map_err(|e| e.to_string())?;
        }
        Ok(model)
    }

    /// Turns the passive scoring-call probe on or off (viewer captures).
    #[cfg(any(test, feature = "viewer-recording-v1"))]
    pub(crate) fn set_inference_probe_v1(&mut self, on: bool) -> Result<(), String> {
        self.inference_probe = if on {
            Some(crate::inference_cache_v1::ProbeV1 {
                model: self.inference_model_v1()?,
                calls: 0,
                last: None,
            })
        } else {
            None
        };
        Ok(())
    }

    /// The scoring call made since the last take, if any. More than one call
    /// in between, or a disabled probe, is an error.
    #[cfg(any(test, feature = "viewer-recording-v1"))]
    pub(crate) fn take_inference_call_v1(
        &mut self,
    ) -> Result<Option<crate::inference_cache_v1::CallEventV1>, String> {
        let probe = self
            .inference_probe
            .as_mut()
            .ok_or("inference probe is off")?;
        let calls = std::mem::take(&mut probe.calls);
        if calls > 1 {
            return Err("several scoring calls for one decision".into());
        }
        Ok(probe.last.take())
    }

    pub(crate) fn inference_cache_v1(&self) -> Option<&crate::inference_cache_v1::SharedV1> {
        self.inference_cache.as_ref().map(|c| &c.cache)
    }

    /// The exact masses (summing to 2**64) of the sampler `sample_scores`
    /// would use for `logits`, without drawing. The unclamped collection
    /// sampler has no integer masses and is refused.
    pub fn deployed_masses_v1(&mut self, logits: &[f32]) -> Result<Vec<u128>, String> {
        if self.collection_sampler.is_some() {
            return Err(
                "deployed masses are not defined for the unclamped collection sampler".into(),
            );
        }
        let masses = if let Some(successor) = &mut self.successor {
            successor.sampler.apportion(logits)
        } else if let Some(fresh) = &mut self.fresh_successor {
            fresh.sampler.apportion(logits)
        } else {
            self.sampler.apportion(logits)
        }
        .map_err(|e| e.to_string())?;
        Ok(masses.to_vec())
    }

    fn sample_scores(
        &mut self,
        logits: &[f32],
        seat: PlayerSeatV1,
        legal_count: u32,
    ) -> Result<u32, String> {
        self.sample_scores_with_v1(logits, seat, legal_count, false)
    }

    /// [`Self::sample_scores`] with `force_unclamped`: draw this row from the
    /// unclamped softmax sampler whatever the policy's own sampler is (the
    /// London keep offset's adjusted rows). The seat stream advances by
    /// exactly one draw either way.
    fn sample_scores_with_v1(
        &mut self,
        logits: &[f32],
        seat: PlayerSeatV1,
        legal_count: u32,
        force_unclamped: bool,
    ) -> Result<u32, String> {
        require(
            self.sampling_initialized,
            "reset both policy seeds before a game",
        )?;
        require(
            logits.len() == legal_count as usize,
            "scorer and legal action counts differ",
        )?;
        let index = match seat {
            PlayerSeatV1::P0 => 0,
            PlayerSeatV1::P1 => 1,
        };
        #[cfg(feature = "gameplay-decision-trace-v1")]
        let before = self
            .trace
            .as_ref()
            .map(|_| serde_json::to_value(self.seat_rng[index]).unwrap());
        let seed = self.seat_rng[index].next_u64();
        #[cfg(feature = "gameplay-decision-trace-v1")]
        {
            let ordinal = self.trace_draw_count[index];
            self.trace_draw_count[index] = ordinal.saturating_add(1);
            if let Some(before) = before {
                let hash = |bytes: &[u8]| format!("{:x}", sha2::Sha256::digest(bytes));
                self.trace_draw = Some(serde_json::json!({"seat":seat,"draw_ordinal":ordinal,
                    "state_commitment_encoding":"sha256-compact-json-SplitMix64/v1",
                    "u64_commitment_encoding":"sha256-u64le/v1",
                    "before_sha256":hash(&serde_json::to_vec(&before).unwrap()),
                    "after_sha256":hash(&serde_json::to_vec(&self.seat_rng[index]).unwrap()),
                    "sampler_seed_sha256":hash(&seed.to_le_bytes()),
                    "inverse_cdf_draw_sha256":hash(&crate::fast_sampler::splitmix64_first(seed).to_le_bytes())}));
            }
        }
        if force_unclamped {
            let selected = UnclampedSoftmaxScratchV1::default()
                .sample(logits, seed)
                .map_err(|e| e.to_string())?;
            return u32::try_from(selected).map_err(|e| e.to_string());
        }
        if let Some(unclamped) = &mut self.collection_sampler {
            // The seat-stream output is the draw itself: never reseeded.
            let selected = unclamped.sample(logits, seed).map_err(|e| e.to_string())?;
            return u32::try_from(selected).map_err(|e| e.to_string());
        }
        let selected = if let Some(successor) = &mut self.successor {
            successor.sampler.sample(logits, seed)
        } else if let Some(fresh) = &mut self.fresh_successor {
            fresh.sampler.sample(logits, seed)
        } else {
            self.sampler.sample(logits, seed)
        }
        .map_err(|e| e.to_string())?;
        u32::try_from(selected).map_err(|e| e.to_string())
    }
}

/// Whether no value is -0.0. The forward starts each first-layer sum at its
/// bias and adds the inputs in order; a sum can only be -0.0 if it starts at
/// -0.0 (an exact cancellation rounds to +0.0), and adding the zeroed
/// columns' +0.0 would turn it into +0.0 where removing them would not.
/// With no -0.0 bias the zeroed and the removed columns agree bit for bit.
pub(crate) fn no_negative_zero_v1(values: &[f32]) -> bool {
    values.iter().all(|value| value.to_bits() != 0x8000_0000)
}

/// `MTG_KERNEL_NO_STATE_DIGEST_CHECK`: the converted scores must equal the
/// unconverted model's on the same input, bit for bit.
fn check_converted_scores_v1(
    reference: &FrozenPlayDecisionScoresV1,
    scores: &FrozenPlayDecisionScoresV1,
) -> Result<(), String> {
    require(
        reference.logits.len() == scores.logits.len()
            && reference
                .logits
                .iter()
                .zip(&scores.logits)
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && reference.value.to_bits() == scores.value.to_bits(),
        "no-state-digest check: converted forward differs from the unconverted one",
    )
}

/// One forward of `model` on `view` with no cache of any kind.
fn uncached_forward_v1(
    model: &NativePolicyValueNetV1,
    scratch: &mut NativePolicyValueForwardScratchV1,
    path: crate::inference_cache_v1::ForwardPathV1,
    mode: ForwardActivationModeV1,
    view: crate::native_policy_value_net_v1::NativeEncodedDecisionViewV1<'_>,
) -> Result<FrozenPlayDecisionScoresV1, String> {
    use crate::inference_cache_v1::ForwardPathV1;
    let output = match path {
        ForwardPathV1::TransferV3 => model
            .forward_feature_transfer_v3_with_scratch_v1(view, scratch, mode)
            .map_err(|e| format!("explicit V3 frozen feature transfer: {e:?}"))?,
        ForwardPathV1::TransferV4 => model
            .forward_feature_transfer_v4_with_scratch_v1(view, scratch, mode)
            .map_err(|e| format!("explicit V4 frozen feature transfer: {e:?}"))?,
        ForwardPathV1::TransferV7 => model
            .forward_feature_transfer_v7_with_scratch_v1(view, scratch, mode)
            .map_err(|e| format!("explicit V7 frozen feature transfer: {e:?}"))?,
        ForwardPathV1::TransferV8 => model
            .forward_feature_transfer_v8_with_scratch_v1(view, scratch, mode)
            .map_err(|e| format!("explicit V8 inclusion forward: {e:?}"))?,
        ForwardPathV1::Flat => model
            .forward_with_scratch_v1(view, scratch, mode)
            .map_err(|e| format!("frozen scalar inference: {e:?}"))?,
    };
    Ok(FrozenPlayDecisionScoresV1 {
        logits: output.logits.to_vec(),
        value: output.value,
    })
}

/// One forward through the worker's prediction cache when one is attached:
/// a hit returns the stored owned output of an identical input; a miss runs
/// the declared forward and stores its output. Without a cache this is the
/// plain forward.
#[allow(clippy::too_many_arguments)]
fn cached_forward_v1(
    model: &NativePolicyValueNetV1,
    scratch: &mut NativePolicyValueForwardScratchV1,
    rows: &mut crate::native_policy_value_net_v1::ForwardRowCacheV1,
    cache: Option<&crate::inference_cache_v1::PolicyCacheV1>,
    key: &mut Vec<u8>,
    probe: Option<&mut crate::inference_cache_v1::ProbeV1>,
    path: crate::inference_cache_v1::ForwardPathV1,
    mode: ForwardActivationModeV1,
    view: crate::native_policy_value_net_v1::NativeEncodedDecisionViewV1<'_>,
) -> Result<FrozenPlayDecisionScoresV1, String> {
    use crate::inference_cache_v1::{hash_v1, write_key_v1, CallOutcomeV1, ForwardPathV1};
    use crate::search_profile_v1::{span, Bucket};
    let hash = cache.map(|c| {
        let _span = span(Bucket::CacheKey);
        write_key_v1(key, &c.model, path, mode, &view);
        hash_v1(key)
    });
    // A probe without a cache still keys the input, so identical inputs can
    // be grouped; the forward below is the same either way.
    if let (None, Some(p)) = (cache, probe.as_deref()) {
        write_key_v1(key, &p.model, path, mode, &view);
    }
    let mut outcome = CallOutcomeV1::Uncached;
    if let (Some(c), Some(hash)) = (cache, hash) {
        let _span = span(Bucket::CacheLookup);
        let mut guard = c.cache.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((logits, value)) = guard.get(hash, key) {
            if let Some(p) = probe {
                p.record(CallOutcomeV1::Hit, key, Some(guard.bytes()));
            }
            return Ok(FrozenPlayDecisionScoresV1 { logits, value });
        }
        guard.count_forward();
        outcome = CallOutcomeV1::Miss;
    }
    let span_forward = span(Bucket::PolicyForward);
    // The row cache is exact; MTG_KERNEL_ROW_CACHE=0 turns it off.
    let output = if row_cache_enabled_v1() {
        let (config, what) = match path {
            ForwardPathV1::TransferV3 => (
                model.feature_transfer_config_v3(),
                "explicit V3 frozen feature transfer",
            ),
            ForwardPathV1::TransferV4 => (
                model.feature_transfer_config_v4(),
                "explicit V4 frozen feature transfer",
            ),
            ForwardPathV1::TransferV7 => (
                model.feature_transfer_config_v7(),
                "explicit V7 frozen feature transfer",
            ),
            ForwardPathV1::TransferV8 => (
                model.feature_transfer_config_v8(),
                "explicit V8 inclusion forward",
            ),
            ForwardPathV1::Flat => (model.config_v1(), "frozen scalar inference"),
        };
        model
            .forward_rows_cached_with_scratch_v1(view, config, scratch, rows, mode)
            .map_err(|e| format!("{what}: {e:?}"))?
    } else {
        match path {
            ForwardPathV1::TransferV3 => model
                .forward_feature_transfer_v3_with_scratch_v1(view, scratch, mode)
                .map_err(|e| format!("explicit V3 frozen feature transfer: {e:?}"))?,
            ForwardPathV1::TransferV4 => model
                .forward_feature_transfer_v4_with_scratch_v1(view, scratch, mode)
                .map_err(|e| format!("explicit V4 frozen feature transfer: {e:?}"))?,
            ForwardPathV1::TransferV7 => model
                .forward_feature_transfer_v7_with_scratch_v1(view, scratch, mode)
                .map_err(|e| format!("explicit V7 frozen feature transfer: {e:?}"))?,
            ForwardPathV1::TransferV8 => model
                .forward_feature_transfer_v8_with_scratch_v1(view, scratch, mode)
                .map_err(|e| format!("explicit V8 inclusion forward: {e:?}"))?,
            ForwardPathV1::Flat => model
                .forward_with_scratch_v1(view, scratch, mode)
                .map_err(|e| format!("frozen scalar inference: {e:?}"))?,
        }
    };
    drop(span_forward);
    if let (Some(c), Some(hash)) = (cache, hash) {
        // Only well-formed outputs are stored; the caller still validates.
        if output.logits.iter().all(|x| x.is_finite()) && output.value.is_finite() {
            let _span = span(Bucket::CacheLookup);
            c.cache.lock().unwrap_or_else(|p| p.into_inner()).insert(
                hash,
                key,
                output.logits,
                output.value,
            );
        }
    }
    if let Some(p) = probe {
        let bytes = cache.map(|c| c.cache.lock().unwrap_or_else(|p| p.into_inner()).bytes());
        p.record(outcome, key, bytes);
    }
    Ok(FrozenPlayDecisionScoresV1 {
        logits: output.logits.to_vec(),
        value: output.value,
    })
}

#[cfg(test)]
thread_local! {
    /// Tests only: whether this thread's search forks skip S's state digest
    /// (on, as in production), so a test can run both paths and compare.
    pub(crate) static S_SEARCH_DIGEST_SKIP_V1: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

fn s_search_digest_skip_v1() -> bool {
    #[cfg(test)]
    {
        S_SEARCH_DIGEST_SKIP_V1.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        true
    }
}

/// [`cached_forward_v1`] for the wide net: the same key (namespace = the
/// wide parameters' digest, the V4 path, the platform libm activation) and
/// the same hit, miss and probe accounting.
fn cached_w_forward_v1(
    model: &NativePolicyValueNetWideV1,
    tensor: &NativeFlatDecisionTensorV4,
    cache: Option<&crate::inference_cache_v1::PolicyCacheV1>,
    key: &mut Vec<u8>,
    probe: Option<&mut crate::inference_cache_v1::ProbeV1>,
) -> Result<FrozenPlayDecisionScoresV1, String> {
    use crate::inference_cache_v1::{hash_v1, write_key_v1, CallOutcomeV1, ForwardPathV1};
    let mode = ForwardActivationModeV1::LibmTanh;
    let view = encoded_decision_view_v4(tensor);
    let hash = cache.map(|c| {
        write_key_v1(key, &c.model, ForwardPathV1::TransferV4, mode, &view);
        hash_v1(key)
    });
    if let (None, Some(p)) = (cache, probe.as_deref()) {
        write_key_v1(key, &p.model, ForwardPathV1::TransferV4, mode, &view);
    }
    let mut outcome = CallOutcomeV1::Uncached;
    if let (Some(c), Some(hash)) = (cache, hash) {
        let mut guard = c.cache.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((logits, value)) = guard.get(hash, key) {
            if let Some(p) = probe {
                p.record(CallOutcomeV1::Hit, key, Some(guard.bytes()));
            }
            return Ok(FrozenPlayDecisionScoresV1 { logits, value });
        }
        guard.count_forward();
        outcome = CallOutcomeV1::Miss;
    }
    let output = model
        .forward_feature_transfer_v4_wide_v1(view)
        .map_err(|e| format!("explicit V4 wide feature transfer: {e:?}"))?;
    if let (Some(c), Some(hash)) = (cache, hash) {
        if output.logits.iter().all(|x| x.is_finite()) && output.value.is_finite() {
            c.cache.lock().unwrap_or_else(|p| p.into_inner()).insert(
                hash,
                key,
                &output.logits,
                output.value,
            );
        }
    }
    if let Some(p) = probe {
        let bytes = cache.map(|c| c.cache.lock().unwrap_or_else(|p| p.into_inner()).bytes());
        p.record(outcome, key, bytes);
    }
    Ok(FrozenPlayDecisionScoresV1 {
        logits: output.logits,
        value: output.value,
    })
}

/// [`cached_forward_v1`] for native S: the same key (namespace = S's
/// parameter digest, the V4 path, a fixed activation byte since S has one
/// arithmetic) and the same hit, miss and probe accounting.
fn cached_s_forward_v1(
    model: &std::sync::Arc<crate::s_transformer_v1::SModelV1>,
    tensor: &NativeFlatDecisionTensorV4,
    #[cfg(feature = "gpu-exact-v1")] gpu_exact: &mut crate::gpu_exact_v1::service::PolicySlotV1,
    cache: Option<&crate::inference_cache_v1::PolicyCacheV1>,
    key: &mut Vec<u8>,
    probe: Option<&mut crate::inference_cache_v1::ProbeV1>,
) -> Result<FrozenPlayDecisionScoresV1, String> {
    use crate::inference_cache_v1::{hash_v1, write_key_v1, CallOutcomeV1, ForwardPathV1};
    let mode = ForwardActivationModeV1::KernelDeterministicTanh;
    let view = encoded_decision_view_v4(tensor);
    let hash = cache.map(|c| {
        write_key_v1(key, &c.model, ForwardPathV1::TransferV4, mode, &view);
        hash_v1(key)
    });
    if let (None, Some(p)) = (cache, probe.as_deref()) {
        write_key_v1(key, &p.model, ForwardPathV1::TransferV4, mode, &view);
    }
    let mut outcome = CallOutcomeV1::Uncached;
    if let (Some(c), Some(hash)) = (cache, hash) {
        let mut guard = c.cache.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((logits, value)) = guard.get(hash, key) {
            if let Some(p) = probe {
                p.record(CallOutcomeV1::Hit, key, Some(guard.bytes()));
            }
            return Ok(FrozenPlayDecisionScoresV1 { logits, value });
        }
        guard.count_forward();
        outcome = CallOutcomeV1::Miss;
    }
    #[cfg(feature = "gpu-exact-v1")]
    let gpu = probe
        .is_none()
        .then(|| {
            crate::gpu_exact_v1::service::collector_s_forward_v1(
                gpu_exact,
                model,
                crate::s_transformer_v1::SInputV1::of_tensor_v1(&tensor.common),
            )
        })
        .flatten();
    #[cfg(not(feature = "gpu-exact-v1"))]
    let gpu: Option<Result<(Vec<f32>, f32), String>> = None;
    let (logits, value) = match gpu {
        Some(output) => output?,
        None => model.score_tensor_v1(&tensor.common)?,
    };
    if let (Some(c), Some(hash)) = (cache, hash) {
        if logits.iter().all(|x| x.is_finite()) && value.is_finite() {
            c.cache
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(hash, key, &logits, value);
        }
    }
    if let Some(p) = probe {
        let bytes = cache.map(|c| c.cache.lock().unwrap_or_else(|p| p.into_inner()).bytes());
        p.record(outcome, key, bytes);
    }
    Ok(FrozenPlayDecisionScoresV1 { logits, value })
}

impl FrozenPlayPolicyV1 {
    /// Score and sample exactly once using the legacy arithmetic and seat RNG.
    /// The BO3 recorder captures probabilities from these actual sampled logits.
    pub(crate) fn select_paired_with_scores_v1(
        &mut self,
        input: &PairedBo1PolicyInputV1<'_>,
    ) -> Result<(u32, FrozenPlayDecisionScoresV1), RlSessionError> {
        let decision = input.decision();
        if let Some(successor) = &mut self.successor {
            let encoded = input
                .encode_scoring_owned_v3(&mut successor.encoder, &mut self.owned.buffers())
                .map_err(|e| {
                    policy_error(format!(
                        "V3 actor-visible encoding: {e:?}; decision={decision:?}"
                    ))
                })?;
            self.owned.globals = encoded.globals;
            successor.extensions = encoded.extensions;
        } else if let Some(fresh) = &mut self.fresh_successor {
            let encoded = input
                .encode_scoring_owned_v4(&mut fresh.encoder, &mut self.owned.buffers())
                .map_err(|e| {
                    policy_error(format!(
                        "V4 actor-visible encoding: {e:?}; decision={decision:?}"
                    ))
                })?;
            self.owned.globals = encoded.globals;
            fresh.extensions = encoded.extensions;
        } else {
            let encoded = input
                .encode_scoring_owned_v2(&mut self.encoder, &mut self.owned.buffers())
                .map_err(|e| {
                    policy_error(format!(
                        "actor-visible encoding: {e:?}; decision={decision:?}"
                    ))
                })?;
            self.owned.globals = encoded.globals;
        }
        let scores = self
            .score_owned()
            .map_err(|error| policy_error(format!("{error}; decision={decision:?}")))?;
        let selected = self
            .sample_scores(
                &scores.logits,
                decision.acting_player,
                decision.legal_action_count,
            )
            .map_err(policy_error)?;
        #[cfg(feature = "gameplay-decision-trace-v1")]
        self.capture_trace_v1(input.session_for_trace_v1(), decision, selected, &scores);
        Ok((selected, scores))
    }
}

impl PairedBo1PolicyV1 for FrozenPlayPolicyV1 {
    fn uses_observation_successor_v3(&self) -> bool {
        self.successor.is_some() || self.fresh_successor.is_some()
    }
    fn feature_generation_v1(&self) -> PlayPolicyGenerationV1 {
        if self.fresh_successor.is_some() {
            PlayPolicyGenerationV1::V4
        } else if self.successor.is_some() {
            PlayPolicyGenerationV1::V3
        } else {
            PlayPolicyGenerationV1::V2
        }
    }
    fn reset_for_game_v1(&mut self, policy_seeds: [u64; 2]) -> Result<(), RlSessionError> {
        self.reset_sampling_v1(policy_seeds);
        Ok(())
    }

    fn select_action_v1(
        &mut self,
        input: PairedBo1PolicyInputV1<'_>,
    ) -> Result<u32, RlSessionError> {
        self.select_paired_with_scores_v1(&input)
            .map(|(selected, _)| selected)
    }
}

fn policy_error(message: String) -> RlSessionError {
    RlSessionError {
        code: RlSessionErrorCode::StaleEnvironmentBinding,
        message: format!("frozen sideboard play policy: {message}"),
    }
}

fn validate_card_namespace(source: &Value, destination: &Value) -> Result<(usize, usize), String> {
    let source = source
        .get("cards")
        .and_then(Value::as_array)
        .ok_or("source cards missing")?;
    let destination = destination
        .get("cards")
        .and_then(Value::as_array)
        .ok_or("destination cards missing")?;
    require(
        !source.is_empty()
            && source.len() <= destination.len()
            && destination.len() < CARD_VOCAB_SIZE_V1,
        "card namespace is not an admitted append-only extension",
    )?;
    let mut names = std::collections::BTreeSet::new();
    for entry in destination {
        let name = entry
            .get("name")
            .and_then(Value::as_str)
            .ok_or("card name missing")?;
        require(
            !name.is_empty() && names.insert(name),
            "duplicate or empty destination card name",
        )?;
    }
    for (id, (old, new)) in source.iter().zip(destination).enumerate() {
        let mut old = old
            .as_object()
            .ok_or("source card is not an object")?
            .clone();
        let mut new = new
            .as_object()
            .ok_or("destination card is not an object")?
            .clone();
        old.remove("decks");
        new.remove("decks");
        require(
            old == new,
            &format!("existing card-id {id} changed identity or registry semantics"),
        )?;
    }
    Ok((source.len(), destination.len()))
}

fn decode_parameters(raw: &[u8]) -> Result<Vec<NativeNamedParameterV1>, String> {
    require(raw.len() == PARAMETER_BYTES, "parameter byte count differs")?;
    let mut cursor = 0usize;
    let mut result = Vec::new();
    for (name, shape) in native_train_state_parameter_layout_v1() {
        let elements: usize = shape.iter().product();
        let end = cursor
            .checked_add(elements * 4)
            .ok_or("parameter layout overflow")?;
        let bytes = raw
            .get(cursor..end)
            .ok_or("parameter layout exceeds payload")?;
        let values = bytes
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .collect();
        result.push(NativeNamedParameterV1 {
            name,
            shape: shape.to_vec(),
            values,
        });
        cursor = end;
    }
    require(
        cursor == raw.len(),
        "parameter payload has an unconsumed suffix",
    )?;
    Ok(result)
}

fn read_bounded(path: &Path, cap: usize) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let metadata = file.metadata().map_err(|e| e.to_string())?;
    require(
        metadata.is_file() && metadata.len() <= cap as u64,
        "input must be a bounded regular file",
    )?;
    let mut bytes = Vec::new();
    file.take(cap as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    require(bytes.len() <= cap, "input exceeded bound during read")?;
    Ok(bytes)
}

fn hash(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fn require(ok: bool, error: &str) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(error.into())
    }
}
fn string<'a>(value: &'a Value, path: &str) -> Result<&'a str, String> {
    value
        .pointer(path)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing string {path}"))
}
fn number(value: &Value, path: &str) -> Result<u64, String> {
    value
        .pointer(path)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("missing integer {path}"))
}

#[derive(Default)]
struct OwnedScoringV1 {
    globals: FlatGlobalsV2,
    objects: Vec<FlatObjectCoreV2>,
    relations: Vec<FlatRelationV2>,
    object_subtypes: Vec<FlatObjectSubtypeV2>,
    ability_uses: Vec<FlatObjectAbilityUseV2>,
    goads: Vec<FlatObjectGoadV2>,
    completed_dungeons: Vec<FlatCompletedDungeonV2>,
    effect_subtype_changes: Vec<FlatEffectSubtypeChangeV2>,
    context_path_elements: Vec<FlatContextPathElementV2>,
    actions: Vec<FlatScorerActionCoreV2>,
    action_refs: Vec<FlatScorerActionRefV2>,
}

impl OwnedScoringV1 {
    fn buffers(&mut self) -> FlatScoringOwnedBuffersV2<'_> {
        FlatScoringOwnedBuffersV2 {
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
        }
    }
    fn view(&self) -> FlatScoringDecisionViewV2<'_> {
        FlatScoringDecisionViewV2::new(
            &self.globals,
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
        )
    }
}

/// Whether the exact per-row forward cache is on: only on x86_64, where the
/// cache tracks the arithmetic environment (MXCSR control, UCRT FMA3), and
/// unless `MTG_KERNEL_ROW_CACHE=0`.
fn row_cache_enabled_v1() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(target_arch = "x86_64")
        && *ON.get_or_init(|| std::env::var("MTG_KERNEL_ROW_CACHE").map_or(true, |v| v != "0"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn unclamped_collection_sampler_takes_one_seat_stream_draw_per_decision() {
        let mut legacy = FrozenPlayPolicyV1::training_fixture_v4();
        let mut unclamped = legacy.fork_for_collection_v3().unwrap();
        assert_eq!(unclamped.collection_sampler_identity_v1(), None);
        unclamped.enable_unclamped_collection_sampler_v1();
        assert_eq!(
            unclamped.runtime_sampler_identity_v1(),
            UNCLAMPED_SOFTMAX_SAMPLER_VERSION_V1
        );
        let fork = unclamped.fork_for_collection_v3().unwrap();
        assert_eq!(
            fork.collection_sampler_identity_v1(),
            Some(UNCLAMPED_SOFTMAX_SAMPLER_VERSION_V1)
        );
        assert_eq!(
            fork.with_legacy_collection_sampler_v1()
                .collection_sampler_identity_v1(),
            None
        );
        legacy.reset_sampling_v1([11, 12]);
        unclamped.reset_sampling_v1([11, 12]);
        let mut stream = [SplitMix64::seed(11), SplitMix64::seed(12)];
        let mut reference = UnclampedSoftmaxScratchV1::default();
        let menus: [&[f32]; 4] = [
            &[0.0, -19.37],
            &[1.0, 0.5, -30.0],
            &[0.25; 7],
            &[3.0, -1.0, 2.0, 0.0, -17.0],
        ];
        for (turn, logits) in menus.iter().cycle().take(40).enumerate() {
            let (seat, index) = if turn % 3 == 0 {
                (PlayerSeatV1::P1, 1)
            } else {
                (PlayerSeatV1::P0, 0)
            };
            let expected = reference.sample(logits, stream[index].next_u64()).unwrap() as u32;
            let width = logits.len() as u32;
            assert_eq!(
                unclamped.sample_scores(logits, seat, width).unwrap(),
                expected
            );
            legacy.sample_scores(logits, seat, width).unwrap();
        }
        // One draw per decision per seat, exactly as the legacy sampler takes.
        assert_eq!(unclamped.seat_rng, stream);
        assert_eq!(unclamped.seat_rng, legacy.seat_rng);
    }

    #[test]
    fn fresh_successor_is_none_for_every_existing_checkpoint_construction_path() {
        // `training_fixture_v3` sets the V3 `successor` to `Some`, exercising
        // the "both fields independent" claim: a V3 successor present does
        // not imply a fresh (V4) one.
        let policy = FrozenPlayPolicyV1::training_fixture_v3();
        assert!(policy.successor.is_some());
        assert!(policy.fresh_successor.is_none());
    }

    #[test]
    fn fresh_successor_identity_accepts_only_v4_never_v3() {
        assert!(fresh_successor_identity_valid_v1(
            FEATURE_CONTRACT_DIGEST_V4,
            FEATURE_ENCODING_DIGEST_V4,
        )
        .is_ok());
        assert!(fresh_successor_identity_valid_v1(
            FEATURE_CONTRACT_DIGEST_V3,
            FEATURE_ENCODING_DIGEST_V3,
        )
        .is_err());
        // Mixed pairs (one V4, one V3) must also fail: this is a structural
        // pair check, not two independent membership checks.
        assert!(fresh_successor_identity_valid_v1(
            FEATURE_CONTRACT_DIGEST_V4,
            FEATURE_ENCODING_DIGEST_V3,
        )
        .is_err());
        assert!(fresh_successor_identity_valid_v1(
            FEATURE_CONTRACT_DIGEST_V3,
            FEATURE_ENCODING_DIGEST_V4,
        )
        .is_err());
    }

    /// Real deterministic Net8 weights and real weight/layout hashes (via
    /// `fresh_parameter_evidence_v1`, the same computation the constructor
    /// itself verifies against), not a bypassed struct literal: exercises
    /// `from_fresh_initialization_v4` itself, item 1's required test.
    #[test]
    fn from_fresh_initialization_v4_accepts_v4_and_rejects_a_v3_declared_identity() {
        let model =
            NativePolicyValueNetV1::runner_fixed_v1(NativePolicyValueModelConfigV1::contract_v1())
                .unwrap();
        let parameters = model.parameter_snapshot_v1();
        let (initial_weights_sha256, parameter_layout_sha256) =
            fresh_parameter_evidence_v1(&parameters).unwrap();
        let base_identity = FreshPlayPolicyIdentityV1 {
            schema: FRESH_PLAY_INITIALIZATION_SCHEMA_V1.into(),
            initialization_manifest_sha256: "a".repeat(64),
            lineage_id: "synthetic-v4-constructor-test".into(),
            initializer: "trainer-seeded-v1".into(),
            base_seed: 0,
            model_init_seed: 6_443_515_232_517_447_393,
            seed_derivation: "kernel-python-rl-trainer-sha256-v2".into(),
            producer_git_commit: "1".repeat(40),
            initial_weights_sha256,
            initial_model_parameter_sha256: model.parameter_manifest_sha256_v1(),
            parameter_layout_sha256,
            destination_registry_sha256: hash(DESTINATION_REGISTRY),
            destination_card_db_hash: format!("{KERNEL_CARDDB_HASH:016x}"),
            destination_card_count: crate::card_def::CARD_DEFS.len(),
            feature_contract_digest: FEATURE_CONTRACT_DIGEST_V4.into(),
            feature_encoding_digest: FEATURE_ENCODING_DIGEST_V4.into(),
            features_source_sha256: FEATURES_SOURCE_SHA256_V4.into(),
            feature_descriptor_sha256: FEATURE_DESCRIPTOR_SHA256_V4.into(),
            sampler_identity: WIDE_CATEGORICAL_SAMPLER_VERSION_V1.into(),
        };
        let policy =
            FrozenPlayPolicyV1::from_fresh_initialization_v4(model.clone(), base_identity.clone())
                .unwrap();
        assert!(policy.fresh_successor.is_some());
        assert!(policy.successor.is_none());
        assert_eq!(policy.feature_generation_v1(), PlayPolicyGenerationV1::V4);
        assert!(policy.uses_observation_successor_v3());

        // A V3-declared identity (same real weights, V3 digests) must be
        // rejected by the V4 constructor, never silently accepted.
        let mut v3_identity = base_identity;
        v3_identity.feature_contract_digest = FEATURE_CONTRACT_DIGEST_V3.into();
        v3_identity.feature_encoding_digest = FEATURE_ENCODING_DIGEST_V3.into();
        v3_identity.features_source_sha256 = FEATURES_SOURCE_SHA256_V3.into();
        v3_identity.feature_descriptor_sha256 = FEATURE_DESCRIPTOR_SHA256_V3.into();
        assert!(FrozenPlayPolicyV1::from_fresh_initialization_v4(model, v3_identity).is_err());
    }

    #[test]
    fn phase1_collection_fork_has_private_weights_embeddings_samplers_and_rng() {
        let mut original = FrozenPlayPolicyV1::training_fixture_v3();
        let expected_identity = original.actual_model_identity_v1();
        let ancestry = original.identity_v1().clone();
        let seeds = [73, 911];
        original.reset_sampling_v1(seeds);
        // The fork must not inherit an already advanced seat stream.
        original
            .sample_scores(&[0.0; 64], PlayerSeatV1::P0, 64)
            .unwrap();
        let mut first = original.fork_for_collection_v3().unwrap();
        let mut second = original.fork_for_collection_v3().unwrap();
        assert!(!first.sampling_initialized);
        assert!(!second.sampling_initialized);
        assert_eq!(first.actual_model_identity_v1(), expected_identity);
        assert_eq!(first.identity_v1(), &ancestry);
        assert_ne!(first.embeddings.as_ptr(), original.embeddings.as_ptr());
        first.reset_sampling_v1(seeds);
        second.reset_sampling_v1(seeds);
        for (seat, width) in [
            (PlayerSeatV1::P0, 64),
            (PlayerSeatV1::P1, 257),
            (PlayerSeatV1::P1, 120),
            (PlayerSeatV1::P0, 3),
        ] {
            let logits = vec![0.0; width];
            assert_eq!(
                first.sample_scores(&logits, seat, width as u32).unwrap(),
                second.sample_scores(&logits, seat, width as u32).unwrap()
            );
        }
        let mut parameters = first.training_parameters_v3();
        parameters
            .iter_mut()
            .find(|p| p.name == "card_embedding.weight")
            .unwrap()
            .values[16] += 0.125;
        first.replace_training_parameters_v3(&parameters).unwrap();
        assert_ne!(first.actual_model_identity_v1(), expected_identity);
        assert_eq!(original.actual_model_identity_v1(), expected_identity);
        assert_eq!(second.actual_model_identity_v1(), expected_identity);
        original.successor = None;
        assert!(original.fork_for_collection_v3().is_err());
    }

    #[test]
    fn continuation_fork_preserves_advanced_rng_without_sharing_it() {
        for mut original in [
            FrozenPlayPolicyV1::training_fixture_v3(),
            FrozenPlayPolicyV1::training_fixture_v4(),
        ] {
            assert!(original.fork_for_continuation_v1().is_err());
            original.reset_sampling_v1([73, 911]);
            for seat in [PlayerSeatV1::P0, PlayerSeatV1::P1, PlayerSeatV1::P1] {
                original.sample_scores(&[0.0; 64], seat, 64).unwrap();
            }
            let original_rng = original.seat_rng;
            let mut fork = original.fork_for_continuation_v1().unwrap();
            assert_eq!(
                fork.actual_model_identity_v1(),
                original.actual_model_identity_v1()
            );
            assert_eq!(fork.identity_v1(), original.identity_v1());
            assert_ne!(fork.embeddings.as_ptr(), original.embeddings.as_ptr());
            for (seat, width) in [
                (PlayerSeatV1::P1, 257),
                (PlayerSeatV1::P0, 3),
                (PlayerSeatV1::P1, 64),
            ] {
                let logits = vec![0.0; width];
                let sampled = fork.sample_scores(&logits, seat, width as u32).unwrap();
                assert_eq!(
                    sampled,
                    original.sample_scores(&logits, seat, width as u32).unwrap()
                );
                assert_eq!(fork.seat_rng, original.seat_rng);
            }
            assert_ne!(original.seat_rng, original_rng);
            let preserved = original.seat_rng;
            let mut seeded = original
                .fork_for_seeded_continuation_v1([123, 456])
                .unwrap();
            assert_eq!(original.seat_rng, preserved);
            assert_eq!(seeded.seat_rng, [123, 456].map(SplitMix64::seed));
            assert_ne!(seeded.seat_rng, preserved);
            assert!(seeded.sampling_initialized);
            assert_eq!(
                seeded.actual_model_identity_v1(),
                original.actual_model_identity_v1()
            );
            let mut repeated = original
                .fork_for_seeded_continuation_v1([123, 456])
                .unwrap();
            for seat in [PlayerSeatV1::P0, PlayerSeatV1::P1, PlayerSeatV1::P1] {
                assert_eq!(
                    seeded.sample_scores(&[0.0; 64], seat, 64).unwrap(),
                    repeated.sample_scores(&[0.0; 64], seat, 64).unwrap()
                );
            }
            assert_eq!(original.seat_rng, preserved);
        }
    }

    #[test]
    fn wide_runtime_sampling_preserves_import_and_each_physical_seat_rng() {
        let mut policy = FrozenPlayPolicyV1::training_fixture_v3();
        let ancestry = policy.identity_v1().clone();
        assert_eq!(
            policy.runtime_sampler_identity_v1(),
            WIDE_CATEGORICAL_SAMPLER_VERSION_V1
        );
        assert_eq!(policy.runtime_sampler_max_actions_v1(), 65_536);
        let seeds = [17, 829];
        for _ in 0..2 {
            policy.reset_sampling_v1(seeds);
            let mut rng = seeds.map(SplitMix64::seed);
            let mut old = FastCategoricalScratch::default();
            for (actor, width) in [(0, 64), (1, 120), (1, 257), (0, 5_040), (1, 3), (0, 2)] {
                let seed = rng[actor].next_u64();
                let logits = vec![0.0; width];
                let expected = if width <= 64 {
                    old.sample(&logits, seed).unwrap()
                } else {
                    // Independent uniform-quota inverse CDF, including the
                    // extra Hamilton units at the earliest legal indices.
                    let total = 1u128 << 64;
                    let quotient = total / width as u128;
                    let residual = total % width as u128;
                    let draw = u128::from(crate::fast_sampler::splitmix64_first(seed));
                    let prefix = (quotient + 1) * residual;
                    if draw < prefix {
                        (draw / (quotient + 1)) as usize
                    } else {
                        (residual + (draw - prefix) / quotient) as usize
                    }
                };
                let seat = if actor == 0 {
                    PlayerSeatV1::P0
                } else {
                    PlayerSeatV1::P1
                };
                assert_eq!(
                    policy.sample_scores(&logits, seat, width as u32).unwrap() as usize,
                    expected
                );
            }
            assert_eq!(policy.identity_v1(), &ancestry);
        }
        policy.successor = None;
        assert_eq!(
            policy.runtime_sampler_identity_v1(),
            FAST_CATEGORICAL_SAMPLER_VERSION
        );
        assert_eq!(policy.runtime_sampler_max_actions_v1(), 64);
        assert!(policy
            .sample_scores(&[0.0; 65], PlayerSeatV1::P0, 65)
            .unwrap_err()
            .contains("maximum 64"));
    }

    #[test]
    fn successor_parameter_install_refreshes_embeddings_and_preserves_ancestry() {
        use crate::learned_sideboard_v1::{
            FrozenSideboardEmbeddingsV1, LearnedSideboardModelV1, SideboardPlayIdentityV1,
        };
        let mut policy = FrozenPlayPolicyV1::training_fixture_v3();
        let ancestry = policy.identity_v1().clone();
        let before = policy.actual_model_identity_v1();
        let head = {
            let embeddings = FrozenSideboardEmbeddingsV1::new_v1(
                policy.embedding_rows_v1(),
                SideboardPlayIdentityV1 {
                    weights_sha256: before.weights_sha256.clone(),
                    git_head: ancestry.origin_git_commit_v1().to_owned(),
                },
            )
            .unwrap();
            assert_eq!(embeddings.table_sha256_v1(), before.embedding_table_sha256);
            LearnedSideboardModelV1::new_v1(19, &embeddings)
        };
        let mut replacement = policy.training_parameters_v3();
        let embedding = replacement
            .iter_mut()
            .find(|p| p.name == "card_embedding.weight")
            .unwrap();
        embedding.values[CARD_EMBEDDING_DIM_V1] = 0.375;
        let expected_bits = embedding
            .values
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        policy.replace_training_parameters_v3(&replacement).unwrap();
        let after = policy.actual_model_identity_v1();
        assert_ne!(before.weights_sha256, after.weights_sha256);
        assert_ne!(before.model_parameter_sha256, after.model_parameter_sha256);
        assert_ne!(before.embedding_table_sha256, after.embedding_table_sha256);
        assert_eq!(policy.identity_v1(), &ancestry);
        assert_eq!(
            policy
                .embedding_rows_v1()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected_bits
        );
        assert_eq!(
            policy
                .training_parameters_v3()
                .iter()
                .find(|p| p.name == "card_embedding.weight")
                .unwrap()
                .values
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected_bits
        );
        let embeddings = FrozenSideboardEmbeddingsV1::new_v1(
            policy.embedding_rows_v1(),
            SideboardPlayIdentityV1 {
                weights_sha256: after.weights_sha256.clone(),
                git_head: ancestry.origin_git_commit_v1().to_owned(),
            },
        )
        .unwrap();
        assert_eq!(embeddings.table_sha256_v1(), after.embedding_table_sha256);
        assert!(head.validate_frozen_embeddings_v1(&embeddings).is_err());

        // The rejected install changes neither live parameters nor their copy.
        replacement[0].values[0] = f32::NAN;
        assert!(policy.replace_training_parameters_v3(&replacement).is_err());
        assert_eq!(policy.actual_model_identity_v1(), after);
        assert_eq!(policy.identity_v1(), &ancestry);
        assert_eq!(
            policy
                .embedding_rows_v1()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected_bits
        );
    }

    #[test]
    fn previous_v3_feature_identity_rejects_before_export_read() {
        let absent = PathBuf::from("this-export-must-not-be-read");
        let input = FrozenPlayPolicyImportV1 {
            export_directory: absent.clone(),
            expected_metadata_sha256: String::new(),
            expected_model_parameter_sha256: String::new(),
            source_run_path: absent.clone(),
            source_registry_path: absent,
            expected_source_registry_sha256: String::new(),
            source_registry_git_commit: String::new(),
            expected_destination_card_db_hash: String::new(),
        };
        let old = FrozenPlayObservationTransferV3 {
            expected_feature_contract_digest:
                "bd794bda37eace823cee7a8ce12a42107e2d628437b08b3f23f412aa307e0b2e".into(),
            expected_feature_encoding_digest:
                "0111f48e9c2e6f24d186e9059ddede48aa98dd45e9c17e2343145cb408edac88".into(),
        };
        let error = match FrozenPlayPolicyV1::load_feature_transfer_v3(&input, &old) {
            Err(error) => error,
            Ok(_) => panic!("old V3 unexpectedly accepted"),
        };
        assert_eq!(error, "explicit V3 destination feature identity differs");
    }

    #[test]
    fn namespace_accepts_membership_and_appends_but_rejects_reassigned_or_changed_cards() {
        let source = json!({"cards":[{"name":"A","mana_value":1,"decks":["Old"]},{"name":"B","mana_value":2}]});
        let destination = json!({"cards":[{"name":"A","mana_value":1,"decks":["Old","New"]},{"name":"B","mana_value":2},{"name":"C","mana_value":3}]});
        assert_eq!(
            validate_card_namespace(&source, &destination).unwrap(),
            (2, 3)
        );
        let mut changed = destination.clone();
        changed["cards"].as_array_mut().unwrap().swap(0, 1);
        assert!(validate_card_namespace(&source, &changed).is_err());
        changed = destination.clone();
        changed["cards"][0]["mana_value"] = json!(2);
        assert!(validate_card_namespace(&source, &changed).is_err());
        changed = destination;
        changed["cards"][2]["name"] = json!("A");
        assert!(validate_card_namespace(&source, &changed).is_err());
    }

    #[test]
    fn from_fresh_registry_transfer_v1_nests_ancestry_and_installs_transferred_model() {
        use crate::native_flat_tensorizer_v3::{
            FEATURES_SOURCE_SHA256_V3, FEATURE_CONTRACT_DIGEST_V3, FEATURE_DESCRIPTOR_SHA256_V3,
            FEATURE_ENCODING_DIGEST_V3,
        };
        use crate::native_policy_train_step_v1::NativePolicyValueTrainStateV1;
        use crate::phase1_registry_transfer_v1::{
            transfer_fresh_expanded_checkpoint_to_current_registry_v1,
            FreshRegistryTransferRequestV1, RegistryTransferFeaturesV1,
        };

        #[derive(Serialize)]
        struct Tensor {
            name: String,
            shape: Vec<usize>,
            values: Vec<u32>,
        }
        #[derive(Serialize)]
        struct Checkpoint {
            schema: String,
            feature_contract_digest: String,
            feature_encoding_digest: String,
            card_db_hash: String,
            source_import: FreshPlayPolicyIdentityV1,
            state_sha256: String,
            adam_step: u64,
            scorer_bias_anchor_bits: u32,
            parameters: Vec<Tensor>,
            first_moments: Vec<Tensor>,
            second_moments: Vec<Tensor>,
            trajectories: Vec<serde_json::Value>,
            loss_identity: String,
            learning_rate_bits: u32,
            value_coefficient_bits: u32,
        }
        fn to_wire(list: &[NativeNamedParameterV1]) -> Vec<Tensor> {
            list.iter()
                .map(|p| Tensor {
                    name: p.name.into(),
                    shape: p.shape.clone(),
                    values: p.values.iter().map(|v| v.to_bits()).collect(),
                })
                .collect()
        }

        let model =
            NativePolicyValueNetV1::runner_fixed_v1(NativePolicyValueModelConfigV1::contract_v1())
                .unwrap();
        let state = NativePolicyValueTrainStateV1::new_v1(model).unwrap();
        let snapshot = state.snapshot_v1().unwrap();
        // Metadata-only synthetic ancestry. This does not attest to a real
        // transfer, generated model, producer execution or playing strength.
        let identity = FreshPlayPolicyIdentityV1 {
            schema: FRESH_PLAY_INITIALIZATION_SCHEMA_V1.into(),
            initialization_manifest_sha256: "a".repeat(64),
            lineage_id: "sideboard-play-policy-fixture".into(),
            initializer: "trainer-seeded-v1".into(),
            base_seed: 0,
            model_init_seed: 6_443_515_232_517_447_393,
            seed_derivation: "kernel-python-rl-trainer-sha256-v2".into(),
            producer_git_commit: "1".repeat(40),
            initial_weights_sha256: "b".repeat(64),
            initial_model_parameter_sha256: "c".repeat(64),
            parameter_layout_sha256: "d".repeat(64),
            destination_registry_sha256: hash(DESTINATION_REGISTRY),
            destination_card_db_hash: format!("{KERNEL_CARDDB_HASH:016x}"),
            destination_card_count: crate::card_def::CARD_DEFS.len(),
            feature_contract_digest: FEATURE_CONTRACT_DIGEST_V3.into(),
            feature_encoding_digest: FEATURE_ENCODING_DIGEST_V3.into(),
            features_source_sha256: FEATURES_SOURCE_SHA256_V3.into(),
            feature_descriptor_sha256: FEATURE_DESCRIPTOR_SHA256_V3.into(),
            sampler_identity: crate::fast_sampler::WIDE_CATEGORICAL_SAMPLER_VERSION_V1.into(),
        };
        let state_hex: String = snapshot
            .state_sha256_v1()
            .unwrap()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let checkpoint = Checkpoint {
            schema: "mtg-kernel-expanded-deck-fresh-checkpoint/v1".into(),
            feature_contract_digest: identity.feature_contract_digest.clone(),
            feature_encoding_digest: identity.feature_encoding_digest.clone(),
            card_db_hash: identity.destination_card_db_hash.clone(),
            source_import: identity.clone(),
            state_sha256: state_hex,
            adam_step: snapshot.adam_step,
            scorer_bias_anchor_bits: snapshot.scorer_bias_anchor_bits,
            parameters: to_wire(&snapshot.parameters),
            first_moments: to_wire(&snapshot.first_moments),
            second_moments: to_wire(&snapshot.second_moments),
            trajectories: vec![],
            loss_identity: "terminal_reinforce_value/v3".into(),
            learning_rate_bits: 0.00003_f32.to_bits(),
            value_coefficient_bits: 0.75_f32.to_bits(),
        };
        let bytes = serde_json::to_vec(&checkpoint).unwrap();
        let request = FreshRegistryTransferRequestV1 {
            source_checkpoint_sha256: hash(&bytes),
            source_registry_sha256: hash(DESTINATION_REGISTRY),
            source_state_sha256: checkpoint.state_sha256.clone(),
            source_adam_step: checkpoint.adam_step,
            source_card_db_hash: checkpoint.card_db_hash.clone(),
            destination_registry_sha256: hash(DESTINATION_REGISTRY),
            destination_card_db_hash: format!("{KERNEL_CARDDB_HASH:016x}"),
            features: RegistryTransferFeaturesV1::current_v1(),
        };
        let transfer = transfer_fresh_expanded_checkpoint_to_current_registry_v1(
            &bytes,
            DESTINATION_REGISTRY,
            &request,
        )
        .unwrap();
        let expected_embeddings: Vec<u32> = transfer
            .model_v1()
            .parameter_snapshot_v1()
            .into_iter()
            .find(|p| p.name == "card_embedding.weight")
            .unwrap()
            .values
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let envelope_sha256 = "7".repeat(64);
        let policy =
            FrozenPlayPolicyV1::from_fresh_registry_transfer_v1(&transfer, &envelope_sha256)
                .unwrap();
        assert!(policy.identity_v1().is_fresh_v1());
        assert!(policy.identity_v1().as_imported_v1().is_none());
        // Destination accessors read the current (post-transfer) identity.
        assert_eq!(
            policy.identity_v1().destination_registry_sha256_v1(),
            hash(DESTINATION_REGISTRY)
        );
        assert_eq!(
            policy.identity_v1().destination_card_db_hash_v1(),
            format!("{KERNEL_CARDDB_HASH:016x}")
        );
        // Initial weight/seed/producer accessors read the nested ancestry.
        assert_eq!(
            policy.identity_v1().feature_contract_digest_v1(),
            identity.feature_contract_digest
        );
        assert_eq!(
            policy.identity_v1().initial_weights_sha256_v1(),
            identity.initial_weights_sha256
        );
        assert_eq!(
            policy.identity_v1().initial_model_parameter_sha256_v1(),
            identity.initial_model_parameter_sha256
        );
        assert_eq!(
            policy.identity_v1().origin_git_commit_v1(),
            identity.producer_git_commit
        );
        assert_eq!(
            policy
                .embedding_rows_v1()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected_embeddings
        );
    }

    /// TP1: the deployed masses are the active sampler's own Hamilton
    /// apportionment (exactly 2**64 in total) and do not draw: sampling after
    /// reading them is unchanged.
    #[test]
    fn deployed_masses_are_the_samplers_exact_apportionment() {
        let logits = [0.25_f32, -1.5, 2.0, 0.0];
        let mut policy = FrozenPlayPolicyV1::training_fixture_v3()
            .fork_for_collection_v3()
            .unwrap();
        let masses = policy.deployed_masses_v1(&logits).unwrap();
        assert_eq!(masses.iter().sum::<u128>(), 1u128 << 64);
        let mut reference = FastCategoricalScratch::default();
        let expected = match &mut policy.successor {
            Some(successor) => successor.sampler.apportion(&logits).unwrap().to_vec(),
            None => reference.apportion(&logits).unwrap().to_vec(),
        };
        assert_eq!(masses, expected);
        assert!(masses[2] > masses[0] && masses[0] > masses[3] && masses[3] > masses[1]);
        let mut drawn = FrozenPlayPolicyV1::training_fixture_v3()
            .fork_for_collection_v3()
            .unwrap();
        policy.reset_sampling_v1([3, 4]);
        drawn.reset_sampling_v1([3, 4]);
        let _ = drawn.deployed_masses_v1(&logits).unwrap();
        for _ in 0..16 {
            assert_eq!(
                policy.sample_scores(&logits, PlayerSeatV1::P0, 4).unwrap(),
                drawn.sample_scores(&logits, PlayerSeatV1::P0, 4).unwrap()
            );
        }
    }

    /// TP1: the V4 fixture and a menu wider than the narrow sampler use their
    /// active sampler's masses; the unclamped collection sampler is refused.
    #[test]
    fn deployed_masses_cover_v4_wide_menus_and_refuse_unclamped() {
        let wide: Vec<f32> = (0..70)
            .map(|i| ((i * 37) % 11) as f32 * 0.3 - 1.0)
            .collect();
        for mut policy in [
            FrozenPlayPolicyV1::training_fixture_v3()
                .fork_for_collection_v3()
                .unwrap(),
            FrozenPlayPolicyV1::training_fixture_v4()
                .fork_for_collection_v3()
                .unwrap(),
        ] {
            for logits in [vec![0.5_f32, -0.25, 1.0], wide.clone()] {
                let masses = policy.deployed_masses_v1(&logits).unwrap();
                assert_eq!(masses.len(), logits.len());
                assert_eq!(masses.iter().sum::<u128>(), 1u128 << 64);
                let expected = if let Some(successor) = &mut policy.successor {
                    successor.sampler.apportion(&logits).unwrap().to_vec()
                } else if let Some(fresh) = &mut policy.fresh_successor {
                    fresh.sampler.apportion(&logits).unwrap().to_vec()
                } else {
                    policy.sampler.apportion(&logits).unwrap().to_vec()
                };
                assert_eq!(masses, expected);
            }
        }
        let mut unclamped = FrozenPlayPolicyV1::training_fixture_v3()
            .fork_for_collection_v3()
            .unwrap();
        unclamped.enable_unclamped_collection_sampler_v1();
        assert!(unclamped.deployed_masses_v1(&[0.0, 1.0]).is_err());
    }

    /// Proves the reconciliation layer, not just the raw action slice:
    /// `score_fast_session_v1`'s V3 path (`encode_current_flat_scoring_decision_owned_v3`,
    /// which shares `flat_policy_v2.rs`'s `build_scoring_owned_v3`) must
    /// score a decision whose pending trigger's source has been shuffled
    /// into its owner's library -- the same fixture the action-slice
    /// regression tests in `rl_session/flat_action_v3.rs` use, driven all
    /// the way through the frozen play policy's scorer instead of just the
    /// raw action slice.
    #[test]
    fn score_fast_session_v1_reconciles_a_pending_trigger_hidden_source() {
        let (mut state, hunter, _goaded, _ordinary) =
            crate::rl_session::avenging_hunter_undercity_arena_choose_targets_state_v1(false);
        crate::rl_session::shuffle_trigger_source_into_library_v1(
            &mut state,
            hunter,
            crate::ids::PlayerId::P0,
        );
        let session = FastActorSessionV1::from_v3_fixture_state(state);
        let mut policy = FrozenPlayPolicyV1::training_fixture_v3();
        policy.reset_sampling_v1([11, 22]);
        let scores = policy.score_fast_session_v1(&session).unwrap();
        assert!(!scores.logits.is_empty());
        assert!(scores.logits.iter().all(|x| x.is_finite()));
        assert!(scores.value.is_finite());
        let selected = policy.select_fast_session_v1(&session).unwrap();
        assert!((selected as usize) < scores.logits.len());
    }

    /// The tensorizer-level sibling of the ordinal-collision regression in
    /// `rl_session/flat_action_v3.rs`
    /// (`v3_pending_trigger_hidden_source_ordinal_does_not_collide_with_real_stack_historical_rows`).
    /// `score_fast_session_v1`'s V3 path runs the full scorer, including
    /// `native_flat_tensorizer_v2.rs`'s `build_object_projection_v3` /
    /// `build_object_projection_for_rows_v2`, which is what actually
    /// enforces `(group, visible_ordinal)` uniqueness
    /// (`NativeFlatTensorErrorV2::ObjectOrder`) across every registered
    /// `PendingContext` row, real historical sources included -- the
    /// action-slice test alone never reaches that check. A real spell at
    /// stack index 0 plus two real non-spell historical rows at raw
    /// indices 1 and 2 previously collided with a naive "count of
    /// historical rows" ordinal for the pending-trigger row; this proves
    /// the collision-safe ceiling
    /// (`trigger::historical_public_source_ordinal_ceiling_v1`) avoids it.
    #[test]
    fn score_fast_session_v1_reconciles_a_pending_trigger_hidden_source_with_real_stack_historical_rows(
    ) {
        let (mut state, hunter) =
            crate::rl_session::avenging_hunter_hidden_source_with_stack_historical_rows_state_v1();
        crate::rl_session::shuffle_trigger_source_into_library_v1(
            &mut state,
            hunter,
            crate::ids::PlayerId::P0,
        );
        let session = FastActorSessionV1::from_v3_fixture_state(state);
        let mut policy = FrozenPlayPolicyV1::training_fixture_v3();
        policy.reset_sampling_v1([33, 44]);
        let scores = policy.score_fast_session_v1(&session).unwrap();
        assert!(!scores.logits.is_empty());
        assert!(scores.logits.iter().all(|x| x.is_finite()));
        assert!(scores.value.is_finite());
    }

    /// Proves `score_fast_session_v1`'s new `fresh_successor` arm is
    /// actually taken for a V4 policy (not a silent fallthrough to the V2
    /// narrow path, which this wide fixture would reject), and that the
    /// pre-existing V3 arm's output is unchanged (a regression guard) on
    /// the same fixture used by the adjacent V3-only tests above.
    #[test]
    fn score_fast_session_v1_takes_the_v4_arm_and_v3_output_is_unchanged() {
        let (mut state, hunter, _goaded, _ordinary) =
            crate::rl_session::avenging_hunter_undercity_arena_choose_targets_state_v1(false);
        crate::rl_session::shuffle_trigger_source_into_library_v1(
            &mut state,
            hunter,
            crate::ids::PlayerId::P0,
        );

        let v3_session = FastActorSessionV1::from_v3_fixture_state(state.clone());
        let mut v3_policy = FrozenPlayPolicyV1::training_fixture_v3();
        v3_policy.reset_sampling_v1([11, 22]);
        assert_eq!(
            v3_policy.feature_generation_v1(),
            PlayPolicyGenerationV1::V3
        );
        let v3_scores = v3_policy.score_fast_session_v1(&v3_session).unwrap();
        assert!(!v3_scores.logits.is_empty());
        assert!(v3_scores.logits.iter().all(|x| x.is_finite()));
        assert!(v3_scores.value.is_finite());

        let v4_session = FastActorSessionV1::from_v3_fixture_state(state);
        let mut v4_policy = FrozenPlayPolicyV1::training_fixture_v4();
        v4_policy.reset_sampling_v1([11, 22]);
        assert_eq!(
            v4_policy.feature_generation_v1(),
            PlayPolicyGenerationV1::V4
        );
        let v4_scores = v4_policy.score_fast_session_v1(&v4_session).unwrap();
        assert!(!v4_scores.logits.is_empty());
        assert!(v4_scores.logits.iter().all(|x| x.is_finite()));
        assert!(v4_scores.value.is_finite());
        // Both generations share the same wide action space for this
        // fixture; only the feature encoding, not the legal-action count,
        // is expected to differ between V3 and V4.
        assert_eq!(v4_scores.logits.len(), v3_scores.logits.len());

        let selected = v4_policy.select_fast_session_v1(&v4_session).unwrap();
        assert!((selected as usize) < v4_scores.logits.len());
    }

    #[test]
    fn select_with_training_tensor_v4_replays_through_score_and_last_scored_training_tensor_v4() {
        let (mut state, hunter, _goaded, _ordinary) =
            crate::rl_session::avenging_hunter_undercity_arena_choose_targets_state_v1(false);
        crate::rl_session::shuffle_trigger_source_into_library_v1(
            &mut state,
            hunter,
            crate::ids::PlayerId::P0,
        );
        let session = FastActorSessionV1::from_v3_fixture_state(state);
        let mut policy = FrozenPlayPolicyV1::training_fixture_v4();
        policy.reset_sampling_v1([55, 66]);
        let (selected, scores, tensor) = policy.select_with_training_tensor_v4(&session).unwrap();
        assert!((selected as usize) < scores.logits.len());
        assert_eq!(policy.last_scored_training_tensor_v4().unwrap(), &tensor);
        let replayed = policy.score_training_tensor_v4(&tensor).unwrap();
        assert_eq!(replayed.logits, scores.logits);
        assert_eq!(replayed.value, scores.value);
    }

    /// The registry-level proof the action-slice tests in
    /// `rl_session/flat_action_v3.rs`
    /// (`v3_pending_trigger_known_library_source_takes_the_ordinary_path`,
    /// `..._graveyard_source_takes_the_ordinary_path`) cannot give: those
    /// only inspect the action slice's own object table
    /// (`rl_session.rs`'s `FlatActionObjectV2` rows), never
    /// `flat_policy_v2.rs`'s model-facing registry
    /// (`FlatDecisionEncoderV2::objects`) that
    /// `append_pending_trigger_frozen_source_authority_v3` (layer B) could
    /// grow with a ghost `PendingContext` row. This calls
    /// `encode_current_flat_scoring_decision_owned_v3` directly (the same
    /// path `score_fast_session_v1` uses) and counts the real
    /// `buffers.objects` it publishes, before and after moving Hunter to a
    /// known library position or to the graveyard: decision shape alone
    /// (`Decision::ChooseTargets` for a pending trigger with a
    /// `source_contract`) is not enough to open
    /// `trigger::pending_trigger_choose_targets_gate_v1` -- the live
    /// source must actually be hidden (`Zone::Library`, no
    /// `library_knowledge` entry) -- so neither case may add a row.
    #[test]
    fn score_fast_session_v1_registry_object_count_is_unchanged_for_a_known_or_public_source() {
        fn registry_object_count(state: crate::state::GameState) -> usize {
            let session = FastActorSessionV1::from_v3_fixture_state(state);
            let FastActorResponseV1::Decision(expected) = session.current_response() else {
                panic!("fixture must have an active decision");
            };
            let mut encoder = FlatDecisionEncoderV3::default();
            let mut objects = Vec::new();
            let mut relations = Vec::new();
            let mut object_subtypes = Vec::new();
            let mut ability_uses = Vec::new();
            let mut goads = Vec::new();
            let mut completed_dungeons = Vec::new();
            let mut effect_subtype_changes = Vec::new();
            let mut context_path_elements = Vec::new();
            let mut actions = Vec::new();
            let mut action_refs = Vec::new();
            session
                .encode_current_flat_scoring_decision_owned_v3(
                    expected,
                    &mut encoder,
                    &mut FlatScoringOwnedBuffersV2 {
                        objects: &mut objects,
                        relations: &mut relations,
                        object_subtypes: &mut object_subtypes,
                        ability_uses: &mut ability_uses,
                        goads: &mut goads,
                        completed_dungeons: &mut completed_dungeons,
                        effect_subtype_changes: &mut effect_subtype_changes,
                        context_path_elements: &mut context_path_elements,
                        actions: &mut actions,
                        action_refs: &mut action_refs,
                    },
                )
                .unwrap();
            objects.len()
        }

        let (baseline_state, hunter, _goaded, _ordinary) =
            crate::rl_session::avenging_hunter_undercity_arena_choose_targets_state_v1(false);
        let baseline_count = registry_object_count(baseline_state.clone());

        let mut known_state = baseline_state.clone();
        crate::rl_session::move_trigger_source_to_known_library_v1(
            &mut known_state,
            hunter,
            crate::ids::PlayerId::P0,
        );
        assert_eq!(
            registry_object_count(known_state),
            baseline_count,
            "a known library source must not grow the registry with a ghost PendingContext row"
        );

        let mut graveyard_state = baseline_state;
        crate::rl_session::move_trigger_source_to_graveyard_v1(
            &mut graveyard_state,
            hunter,
            crate::ids::PlayerId::P0,
        );
        assert_eq!(
            registry_object_count(graveyard_state),
            baseline_count,
            "a graveyard source must not grow the registry with a ghost PendingContext row"
        );
    }

    /// Run explicitly with MTG_SIDEB_PLAY_IMPORT_MANIFEST pointing to pinned
    /// engineering inputs. No terminal outcomes or CP7 information are read.
    #[test]
    #[ignore = "requires an explicit pinned real-checkpoint engineering manifest"]
    fn real_frozen_export_scores_and_replays_visible_decisions() {
        let path =
            std::env::var("MTG_SIDEB_PLAY_IMPORT_MANIFEST").expect("set import manifest path");
        let input: FrozenPlayPolicyImportV1 =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let mut policy = FrozenPlayPolicyV1::load_v1(&input).unwrap();
        let session =
            FastActorSessionV1::reset_with_decks_and_limits_flat_action_v2_environment_v2(
                1,
                123,
                1024,
                2048,
                ["Rally".into(), "Rally".into()],
            )
            .unwrap();
        policy.reset_sampling_v1([777, 888]);
        let first_scores = policy.score_fast_session_v1(&session).unwrap();
        let first = policy.select_fast_session_v1(&session).unwrap();
        policy.reset_sampling_v1([777, 888]);
        let second_scores = policy.score_fast_session_v1(&session).unwrap();
        let second = policy.select_fast_session_v1(&session).unwrap();
        assert_eq!(first, second);
        assert_eq!(
            first_scores
                .logits
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            second_scores
                .logits
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(first_scores.value.to_bits(), second_scores.value.to_bits());
        assert_eq!(
            policy.identity_v1().initial_model_parameter_sha256_v1(),
            input.expected_model_parameter_sha256
        );
        assert_eq!(
            policy.embedding_rows_v1().len(),
            CARD_VOCAB_SIZE_V1 * CARD_EMBEDDING_DIM_V1
        );
        assert!(policy.embedding_rows_v1()[..CARD_EMBEDDING_DIM_V1]
            .iter()
            .all(|x| x.to_bits() == 0));
        let mut tampered = input;
        tampered.expected_metadata_sha256 = "0".repeat(64);
        assert!(FrozenPlayPolicyV1::load_v1(&tampered).is_err());
    }
}

/// The entities net's scores of one V4 decision tensor.
fn entities_scores_v1(
    model: &crate::entities_net_v1::EntitiesNetV1,
    tensor: &NativeFlatDecisionTensorV2,
) -> Result<FrozenPlayDecisionScoresV1, String> {
    let graph = crate::entities_graph_v1::graph_of_tensor_v1(tensor)?;
    let out = model.score(&graph)?;
    require(
        out.logits.iter().all(|x| x.is_finite()) && out.value.is_finite(),
        "invalid entities net output",
    )?;
    Ok(FrozenPlayDecisionScoresV1 { logits: out.logits, value: out.value })
}
