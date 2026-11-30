//! CPU inference reference for Python `KernelPolicyValueNet`.
//!
//! This module intentionally favors a direct, auditable transcription over
//! throughput. It covers `kernel-policy-value-net-8` with the
//! `runner-fixed-v1` initializer. It is not a trainer, optimizer, checkpoint
//! loader, production backend, or cross-libm bit-parity claim.

use crate::deterministic_math_v1;
use sha2::{Digest, Sha256};
use std::error::Error;
use std::fmt::{Display, Formatter};

pub(crate) mod own_registration;
pub(crate) mod public_inputs_v1;
mod scratch_v1;
pub(crate) mod stack_inputs_v1;
pub(crate) mod v8_inclusion_v1;

#[cfg(test)]
use scratch_v1::NativePolicyValueOutputViewV1;
pub(crate) use scratch_v1::{ForwardRowCacheV1, NativePolicyValueForwardScratchV1};

/// Selects which `tanh` implementation the forward pass's activation
/// primitive (`tanh_in_place_v1`, below) uses. `LibmTanh` is today's
/// unchanged production behavior (`f32::tanh()`, which resolves to the
/// platform's opaque system libm `tanhf`;
/// `docs/audits/model_guided_forward_determinism_audit_v1.md` traces this
/// call site exactly). `KernelDeterministicTanh` routes through
/// [`deterministic_math_v1::tanh_f32_v1`], a bit-defined, libm-free
/// implementation, and exists only for
/// [`NativePolicyValueNetV1::forward_search_deterministic_v1`], a new
/// search-scoped forward variant that nothing calls in production yet
/// (`CLAUDE-MODEL-GUIDED-SEARCHER-DESIGN-V1.md` Section 1.5, Option S: a
/// new path used only by the future model-guided searcher's leaf
/// evaluation, leaving every existing forward path on libm exactly as
/// today). This is the single dispatch point every activation call site in
/// this module threads through; adding a mode here changes no existing
/// behavior by itself, only which literal each call site passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(
    clippy::enum_variant_names,
    reason = "every mode is a tanh implementation"
)]
pub(crate) enum ForwardActivationModeV1 {
    LibmTanh,
    KernelDeterministicTanh,
    /// Search-only: a branch-free rational tanh ([`fast_tanh_f32_v1`]) that
    /// the compiler vectorizes. The sampled accuracy regression requires
    /// absolute error at most 5e-7 on its tested inputs; it is not a proof
    /// over every finite f32. Never enabled by default for training or play.
    FastSearchTanh,
}

impl ForwardActivationModeV1 {
    #[inline]
    fn apply_v1(self, value: f32) -> f32 {
        match self {
            ForwardActivationModeV1::LibmTanh => value.tanh(),
            ForwardActivationModeV1::KernelDeterministicTanh => {
                deterministic_math_v1::tanh_f32_v1(value)
            }
            ForwardActivationModeV1::FastSearchTanh => fast_tanh_f32_v1(value),
        }
    }
}

pub(crate) const MODEL_CONFIG_SCHEMA_VERSION_V1: usize = 5;
pub(crate) const MODEL_ARCHITECTURE_VERSION_V1: &str = "kernel-policy-value-net-8";
pub(crate) const FEATURE_SCHEMA_VERSION_V1: &str = "actor-relative-v5-python-4";
pub(crate) const FEATURE_REGISTRY_VERSION_V1: &str = "rust-observation-v5-action-v5-registry-4";
pub(crate) const FEATURE_CONTRACT_DIGEST_V1: &str =
    "bcc808186e40a1ad6aec679d8a386631cb1226379366a632603f0beb95b47396";
pub(crate) const FEATURE_ENCODING_DIGEST_V1: &str =
    "918e57a0796807e84310026de48d30b500813ef37d939462ea85b7255a39111c";
pub(crate) const MODEL_CONFIG_FINGERPRINT_V1: &str =
    "f3836afa17acc74b4856fe18222345116f27c12fa5ad18c34b4dec3f04855251";
pub(crate) const MODEL_PYTHON_AUTHORITY_SHA256_V1: &str =
    "2e3e830d4212b8c8f8085861b2508c49a6d7192b9621cef087dd396e22d12c59";
pub(crate) const INITIALIZER_RUNNER_FIXED_V1: &str = "runner-fixed-v1";

pub(crate) const STATE_DIM_V1: usize = 219;
pub(crate) const OBJECT_FEATURE_DIM_V1: usize = 98;
pub(crate) const EDGE_FEATURE_DIM_V1: usize = 41;
pub(crate) const ACTION_FEATURE_DIM_V1: usize = 195;
pub(crate) const ACTION_REF_FEATURE_DIM_V1: usize = 25;
pub(crate) const OBJECT_GROUP_COUNT_V1: usize = 20;
pub(crate) const HIDDEN_DIM_V1: usize = 64;
pub(crate) const CARD_EMBEDDING_DIM_V1: usize = 16;
pub(crate) const CARD_VOCAB_SIZE_V1: usize = 65_537;
pub(crate) const PARAMETER_COUNT_V1: usize = 1_230_994;

const OBJECT_ENCODER_INPUT_V1: usize = OBJECT_FEATURE_DIM_V1 + CARD_EMBEDDING_DIM_V1;
const EDGE_ENCODER_INPUT_V1: usize = EDGE_FEATURE_DIM_V1 + HIDDEN_DIM_V1 * 2;
const NODE_UPDATE_INPUT_V1: usize = HIDDEN_DIM_V1 * 2;
const POOLED_OBJECT_DIM_V1: usize = HIDDEN_DIM_V1 * OBJECT_GROUP_COUNT_V1;
const STATE_ENCODER_INPUT_V1: usize = STATE_DIM_V1 + POOLED_OBJECT_DIM_V1;
const ACTION_REF_ENCODER_INPUT_V1: usize = ACTION_REF_FEATURE_DIM_V1 + HIDDEN_DIM_V1;
const ACTION_ENCODER_INPUT_V1: usize = ACTION_FEATURE_DIM_V1 + HIDDEN_DIM_V1;
const SCORER_INPUT_V1: usize = HIDDEN_DIM_V1 * 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NativePolicyValueModelConfigV1 {
    pub(crate) schema_version: usize,
    pub(crate) model_architecture_version: &'static str,
    pub(crate) feature_schema_version: &'static str,
    pub(crate) feature_registry_version: &'static str,
    pub(crate) feature_contract_digest: &'static str,
    pub(crate) feature_encoding_digest: &'static str,
    pub(crate) card_vocab_size: usize,
    pub(crate) card_embedding_dim: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) state_dim: usize,
    pub(crate) object_feature_dim: usize,
    pub(crate) edge_feature_dim: usize,
    pub(crate) action_feature_dim: usize,
    pub(crate) object_group_count: usize,
    pub(crate) action_ref_feature_dim: usize,
}

impl NativePolicyValueModelConfigV1 {
    pub(crate) const fn contract_v1() -> Self {
        Self {
            schema_version: MODEL_CONFIG_SCHEMA_VERSION_V1,
            model_architecture_version: MODEL_ARCHITECTURE_VERSION_V1,
            feature_schema_version: FEATURE_SCHEMA_VERSION_V1,
            feature_registry_version: FEATURE_REGISTRY_VERSION_V1,
            feature_contract_digest: FEATURE_CONTRACT_DIGEST_V1,
            feature_encoding_digest: FEATURE_ENCODING_DIGEST_V1,
            card_vocab_size: CARD_VOCAB_SIZE_V1,
            card_embedding_dim: CARD_EMBEDDING_DIM_V1,
            hidden_dim: HIDDEN_DIM_V1,
            state_dim: STATE_DIM_V1,
            object_feature_dim: OBJECT_FEATURE_DIM_V1,
            edge_feature_dim: EDGE_FEATURE_DIM_V1,
            action_feature_dim: ACTION_FEATURE_DIM_V1,
            object_group_count: OBJECT_GROUP_COUNT_V1,
            action_ref_feature_dim: ACTION_REF_FEATURE_DIM_V1,
        }
    }

    pub(crate) fn validate(self) -> Result<(), NativePolicyValueErrorV1> {
        let expected = Self::contract_v1();
        macro_rules! exact {
            ($field:ident) => {
                if self.$field != expected.$field {
                    return Err(NativePolicyValueErrorV1::ModelConfigMismatch(stringify!(
                        $field
                    )));
                }
            };
        }
        exact!(schema_version);
        exact!(model_architecture_version);
        exact!(feature_schema_version);
        exact!(feature_registry_version);
        exact!(feature_contract_digest);
        exact!(feature_encoding_digest);
        exact!(card_vocab_size);
        exact!(card_embedding_dim);
        exact!(hidden_dim);
        exact!(state_dim);
        exact!(object_feature_dim);
        exact!(edge_feature_dim);
        exact!(action_feature_dim);
        exact!(object_group_count);
        exact!(action_ref_feature_dim);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NativeEncodedDecisionSchemaV1 {
    pub(crate) version: &'static str,
    pub(crate) registry_version: &'static str,
    pub(crate) contract_digest: &'static str,
    pub(crate) encoding_digest: &'static str,
    pub(crate) state_dim: usize,
    pub(crate) object_feature_dim: usize,
    pub(crate) edge_feature_dim: usize,
    pub(crate) action_feature_dim: usize,
    pub(crate) object_group_count: usize,
    pub(crate) action_ref_feature_dim: usize,
}

impl NativeEncodedDecisionSchemaV1 {
    pub(crate) const fn contract_v1() -> Self {
        Self {
            version: FEATURE_SCHEMA_VERSION_V1,
            registry_version: FEATURE_REGISTRY_VERSION_V1,
            contract_digest: FEATURE_CONTRACT_DIGEST_V1,
            encoding_digest: FEATURE_ENCODING_DIGEST_V1,
            state_dim: STATE_DIM_V1,
            object_feature_dim: OBJECT_FEATURE_DIM_V1,
            edge_feature_dim: EDGE_FEATURE_DIM_V1,
            action_feature_dim: ACTION_FEATURE_DIM_V1,
            object_group_count: OBJECT_GROUP_COUNT_V1,
            action_ref_feature_dim: ACTION_REF_FEATURE_DIM_V1,
        }
    }

    fn validate(
        self,
        config: NativePolicyValueModelConfigV1,
    ) -> Result<(), NativePolicyValueErrorV1> {
        macro_rules! exact {
            ($field:ident, $expected:expr) => {
                if self.$field != $expected {
                    return Err(NativePolicyValueErrorV1::SchemaMismatch(stringify!($field)));
                }
            };
        }
        exact!(version, config.feature_schema_version);
        exact!(registry_version, config.feature_registry_version);
        exact!(contract_digest, config.feature_contract_digest);
        exact!(encoding_digest, config.feature_encoding_digest);
        exact!(state_dim, config.state_dim);
        exact!(object_feature_dim, config.object_feature_dim);
        exact!(edge_feature_dim, config.edge_feature_dim);
        exact!(action_feature_dim, config.action_feature_dim);
        exact!(object_group_count, config.object_group_count);
        exact!(action_ref_feature_dim, config.action_ref_feature_dim);
        Ok(())
    }
}

/// Borrowed mirror of Python `EncodedDecision`: schema plus thirteen tensors.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NativeEncodedDecisionViewV1<'a> {
    pub(crate) schema: NativeEncodedDecisionSchemaV1,
    pub(crate) state: &'a [f32],
    pub(crate) object_features: &'a [f32],
    pub(crate) object_card_ids: &'a [i64],
    pub(crate) object_groups: &'a [i64],
    pub(crate) object_node_ids: &'a [i64],
    pub(crate) edge_features: &'a [f32],
    pub(crate) edge_source_indices: &'a [i64],
    pub(crate) edge_target_indices: &'a [i64],
    pub(crate) action_features: &'a [f32],
    pub(crate) action_ref_features: &'a [f32],
    pub(crate) action_ref_card_ids: &'a [i64],
    pub(crate) action_ref_action_indices: &'a [i64],
    pub(crate) action_ref_node_indices: &'a [i64],
    /// FlatV8 only (`v8_inclusion_v1`): flattened `(blocker, attacker)` object
    /// node pairs of the pending blocker declaration. Empty for every other
    /// contract, whose forwards refuse a nonempty relation.
    pub(crate) pairing_node_indices: &'a [i64],
}

impl<'a> NativeEncodedDecisionViewV1<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) const fn from_slices_unvalidated(
        schema: NativeEncodedDecisionSchemaV1,
        state: &'a [f32],
        object_features: &'a [f32],
        object_card_ids: &'a [i64],
        object_groups: &'a [i64],
        object_node_ids: &'a [i64],
        edge_features: &'a [f32],
        edge_source_indices: &'a [i64],
        edge_target_indices: &'a [i64],
        action_features: &'a [f32],
        action_ref_features: &'a [f32],
        action_ref_card_ids: &'a [i64],
        action_ref_action_indices: &'a [i64],
        action_ref_node_indices: &'a [i64],
    ) -> Self {
        Self {
            schema,
            state,
            object_features,
            object_card_ids,
            object_groups,
            object_node_ids,
            edge_features,
            edge_source_indices,
            edge_target_indices,
            action_features,
            action_ref_features,
            action_ref_card_ids,
            action_ref_action_indices,
            action_ref_node_indices,
            pairing_node_indices: &[],
        }
    }

    /// This view with the FlatV8 pairing relation (`v8_inclusion_v1`).
    pub(crate) fn with_pairing_node_indices_v1(self, pairs: &'a [i64]) -> Self {
        Self {
            pairing_node_indices: pairs,
            ..self
        }
    }

    pub(crate) fn validate(
        self,
        config: NativePolicyValueModelConfigV1,
    ) -> Result<ValidatedCountsV1, NativePolicyValueErrorV1> {
        self.schema.validate(config)?;
        exact_len("state", self.state.len(), config.state_dim)?;
        finite_slice("state", self.state)?;

        let object_count = self.object_card_ids.len();
        if object_count == 0 {
            return Err(NativePolicyValueErrorV1::EmptyRows("object_features"));
        }
        exact_len(
            "object_features",
            self.object_features.len(),
            checked_product(object_count, config.object_feature_dim, "object_features")?,
        )?;
        exact_len("object_groups", self.object_groups.len(), object_count)?;
        exact_len("object_node_ids", self.object_node_ids.len(), object_count)?;
        finite_slice("object_features", self.object_features)?;
        validate_indices(
            "object_card_ids",
            self.object_card_ids,
            config.card_vocab_size,
        )?;
        validate_indices(
            "object_groups",
            self.object_groups,
            config.object_group_count,
        )?;
        for (position, value) in self.object_node_ids.iter().copied().enumerate() {
            if value != position as i64 {
                return Err(NativePolicyValueErrorV1::NonContiguousNodeId { position, value });
            }
        }

        let edge_count = self.edge_source_indices.len();
        exact_len(
            "edge_target_indices",
            self.edge_target_indices.len(),
            edge_count,
        )?;
        exact_len(
            "edge_features",
            self.edge_features.len(),
            checked_product(edge_count, config.edge_feature_dim, "edge_features")?,
        )?;
        finite_slice("edge_features", self.edge_features)?;
        validate_indices(
            "edge_source_indices",
            self.edge_source_indices,
            object_count,
        )?;
        validate_indices(
            "edge_target_indices",
            self.edge_target_indices,
            object_count,
        )?;

        if self.action_features.is_empty()
            || !self
                .action_features
                .len()
                .is_multiple_of(config.action_feature_dim)
        {
            return Err(NativePolicyValueErrorV1::ShapeMismatch {
                field: "action_features",
                expected: config.action_feature_dim,
                actual: self.action_features.len(),
            });
        }
        let action_count = self.action_features.len() / config.action_feature_dim;
        finite_slice("action_features", self.action_features)?;

        let action_ref_count = self.action_ref_card_ids.len();
        exact_len(
            "action_ref_features",
            self.action_ref_features.len(),
            checked_product(
                action_ref_count,
                config.action_ref_feature_dim,
                "action_ref_features",
            )?,
        )?;
        exact_len(
            "action_ref_action_indices",
            self.action_ref_action_indices.len(),
            action_ref_count,
        )?;
        exact_len(
            "action_ref_node_indices",
            self.action_ref_node_indices.len(),
            action_ref_count,
        )?;
        finite_slice("action_ref_features", self.action_ref_features)?;
        validate_indices(
            "action_ref_card_ids",
            self.action_ref_card_ids,
            config.card_vocab_size,
        )?;
        validate_indices(
            "action_ref_action_indices",
            self.action_ref_action_indices,
            action_count,
        )?;
        validate_indices(
            "action_ref_node_indices",
            self.action_ref_node_indices,
            object_count,
        )?;
        v8_inclusion_v1::validate_pairing_v1(self.pairing_node_indices, object_count, config)?;

        Ok(ValidatedCountsV1 {
            object_count,
            edge_count,
            action_count,
            action_ref_count,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NativePolicyValueOutputV1 {
    pub(crate) logits: Vec<f32>,
    pub(crate) value: f32,
}

#[cfg(test)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NativeActionIngressCaptureV1 {
    pub(crate) identity: &'static str,
    pub(crate) schema: NativeEncodedDecisionSchemaV1,
    pub(crate) action_count: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) action_ref_pooled: Vec<f32>,
}

/// Hidden activations of one reference forward: the state encoder output
/// (`HIDDEN_DIM_V1`) and each action row's scorer hidden after its tanh
/// (rows times `HIDDEN_DIM_V1`, row major).
#[derive(Clone, Debug, Default)]
pub(crate) struct NativeHiddenCaptureV1 {
    pub(crate) state_hidden: Vec<f32>,
    pub(crate) scorer_hidden: Vec<f32>,
}

/// Ordered, owned copy of one Torch-compatible named parameter.  The order
/// and `[output, input]` linear-weight layout come from `named_parameters()`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NativeNamedParameterV1 {
    pub(crate) name: &'static str,
    pub(crate) shape: Vec<usize>,
    pub(crate) values: Vec<f32>,
}

/// One named tensor borrowed where it is held: what a
/// [`NativeNamedParameterV1`] copies, with the values left in place. The
/// shape is a small owned copy, because the visitors pass some shapes as
/// temporaries. Compare tensors by their bits (`same_tensors_v1` in the
/// checkpoint codec), not with `==` on floats, which is why this has no
/// `PartialEq`.
#[derive(Clone, Debug)]
pub(crate) struct NativeNamedTensorRefV1<'a> {
    pub(crate) name: &'static str,
    pub(crate) shape: Vec<usize>,
    pub(crate) values: &'a [f32],
}

/// A named tensor's name, shape and values, however it is held: owned
/// ([`NativeNamedParameterV1`]) or borrowed ([`NativeNamedTensorRefV1`]).
/// What replaces parameters and validates train-state tensors reads it.
pub(crate) trait NamedTensorV1 {
    fn tensor_name_v1(&self) -> &'static str;
    fn tensor_shape_v1(&self) -> &[usize];
    fn tensor_values_v1(&self) -> &[f32];
}

impl NamedTensorV1 for NativeNamedParameterV1 {
    fn tensor_name_v1(&self) -> &'static str {
        self.name
    }

    fn tensor_shape_v1(&self) -> &[usize] {
        &self.shape
    }

    fn tensor_values_v1(&self) -> &[f32] {
        &self.values
    }
}

impl NamedTensorV1 for NativeNamedTensorRefV1<'_> {
    fn tensor_name_v1(&self) -> &'static str {
        self.name
    }

    fn tensor_shape_v1(&self) -> &[usize] {
        &self.shape
    }

    fn tensor_values_v1(&self) -> &[f32] {
        self.values
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum NativePolicyValueErrorV1 {
    ModelConfigMismatch(&'static str),
    SchemaMismatch(&'static str),
    ShapeMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    EmptyRows(&'static str),
    IndexOutOfRange {
        field: &'static str,
        position: usize,
        value: i64,
        upper_exclusive: usize,
    },
    NonContiguousNodeId {
        position: usize,
        value: i64,
    },
    NonFinite {
        field: &'static str,
        position: usize,
    },
    SizeOverflow(&'static str),
    ParameterInvariant(&'static str),
    NonFiniteOutput {
        field: &'static str,
        position: usize,
    },
}

impl Display for NativePolicyValueErrorV1 {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "native policy/value v1 error: {self:?}")
    }
}

impl Error for NativePolicyValueErrorV1 {}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ValidatedCountsV1 {
    pub(crate) object_count: usize,
    pub(crate) edge_count: usize,
    pub(crate) action_count: usize,
    pub(crate) action_ref_count: usize,
}

#[derive(Clone, Debug)]
struct LinearV1 {
    input_dim: usize,
    output_dim: usize,
    // Python nn.Linear layout, contiguous row-major [output, input].
    weight: Vec<f32>,
    bias: Vec<f32>,
    /// `weight` transposed to [input, output], derived after every write to
    /// `weight`. Inference reads it so each output keeps its own sequential
    /// accumulator while the outputs advance together in SIMD lanes.
    weight_t: Vec<f32>,
    /// Whether every weight is finite, derived with `weight_t`. Only then is
    /// a zero input's product with each weight a zero, which lets the row
    /// kernel pass over zero inputs (`zero_inputs_add_nothing_v1`).
    weight_finite: bool,
}

impl LinearV1 {
    fn runner_fixed_v1(input_dim: usize, output_dim: usize) -> Self {
        Self {
            input_dim,
            output_dim,
            weight: runner_fixed_rank2_v1(input_dim * output_dim),
            bias: runner_fixed_rank1_v1(output_dim),
            weight_t: Vec::new(),
            weight_finite: false,
        }
        .with_transposed_weight_v1()
    }

    /// Wide-net sibling of [`Self::runner_fixed_v1`]: the frozen
    /// `runner_fixed_rank1_v1` only supports bias lengths 1 and 64, so the
    /// wide net (bias lengths 1 and 128) needs its own bias generator. The
    /// weight generator (`runner_fixed_rank2_v1`) is already length-generic
    /// and is reused unchanged.
    fn runner_fixed_wide_v1(input_dim: usize, output_dim: usize) -> Self {
        Self {
            input_dim,
            output_dim,
            weight: runner_fixed_rank2_v1(input_dim * output_dim),
            bias: runner_fixed_rank1_wide_v1(output_dim),
            weight_t: Vec::new(),
            weight_finite: false,
        }
        .with_transposed_weight_v1()
    }

    fn with_transposed_weight_v1(mut self) -> Self {
        self.refresh_transposed_weight_v1();
        self
    }

    fn refresh_transposed_weight_v1(&mut self) {
        let (input_dim, output_dim) = (self.input_dim, self.output_dim);
        self.weight_t.clear();
        self.weight_t.resize(self.weight.len(), 0.0);
        for output_index in 0..output_dim {
            for input_index in 0..input_dim {
                self.weight_t[input_index * output_dim + output_index] =
                    self.weight[output_index * input_dim + input_index];
            }
        }
        self.weight_finite = self.weight.iter().all(|weight| weight.is_finite());
    }

    fn validate(&self, name: &'static str) -> Result<(), NativePolicyValueErrorV1> {
        if self.weight.len() != self.input_dim * self.output_dim
            || self.bias.len() != self.output_dim
        {
            return Err(NativePolicyValueErrorV1::ParameterInvariant(name));
        }
        if !(all_finite_v1(&self.weight) && all_finite_v1(&self.bias)) {
            return Err(NativePolicyValueErrorV1::ParameterInvariant(name));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct TwoLayerTanhV1 {
    first: LinearV1,
    second: LinearV1,
}

impl TwoLayerTanhV1 {
    fn runner_fixed_v1(input_dim: usize) -> Self {
        Self {
            first: LinearV1::runner_fixed_v1(input_dim, HIDDEN_DIM_V1),
            second: LinearV1::runner_fixed_v1(HIDDEN_DIM_V1, HIDDEN_DIM_V1),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct NativePolicyValueNetV1 {
    config: NativePolicyValueModelConfigV1,
    card_embedding: Vec<f32>,
    object_encoder: TwoLayerTanhV1,
    edge_encoder: TwoLayerTanhV1,
    node_update: TwoLayerTanhV1,
    state_encoder: TwoLayerTanhV1,
    action_ref_encoder: TwoLayerTanhV1,
    action_encoder: TwoLayerTanhV1,
    scorer_first: LinearV1,
    scorer_second: LinearV1,
    value_first: LinearV1,
    value_second: LinearV1,
    /// The V8 inclusion net's additive pairing relation path
    /// (`v8_inclusion_v1`); None for net-8.
    pairing: Option<v8_inclusion_v1::PairingEncoderV1>,
}

impl NativePolicyValueNetV1 {
    /// This net's own architecture identity, taken from the config it was
    /// built with rather than from a constant the caller guesses.
    ///
    /// It really does discriminate: `contract_v1` carries
    /// `kernel-policy-value-net-8` and the capacity-experiment wide fork
    /// carries `kernel-policy-value-net-8w128`. A caller that pinned the
    /// former by hand would mislabel the latter, which is exactly the
    /// failure an architecture field exists to prevent.
    pub(crate) fn architecture_identity_v1(&self) -> &'static str {
        self.config.model_architecture_version
    }

    pub(crate) fn runner_fixed_v1(
        config: NativePolicyValueModelConfigV1,
    ) -> Result<Self, NativePolicyValueErrorV1> {
        config.validate()?;
        let mut card_embedding = runner_fixed_rank2_v1(checked_product(
            config.card_vocab_size,
            config.card_embedding_dim,
            "card_embedding",
        )?);
        card_embedding[..config.card_embedding_dim].fill(0.0);
        let model = Self {
            config,
            card_embedding,
            object_encoder: TwoLayerTanhV1::runner_fixed_v1(OBJECT_ENCODER_INPUT_V1),
            edge_encoder: TwoLayerTanhV1::runner_fixed_v1(EDGE_ENCODER_INPUT_V1),
            node_update: TwoLayerTanhV1::runner_fixed_v1(NODE_UPDATE_INPUT_V1),
            state_encoder: TwoLayerTanhV1::runner_fixed_v1(STATE_ENCODER_INPUT_V1),
            action_ref_encoder: TwoLayerTanhV1::runner_fixed_v1(ACTION_REF_ENCODER_INPUT_V1),
            action_encoder: TwoLayerTanhV1::runner_fixed_v1(ACTION_ENCODER_INPUT_V1),
            scorer_first: LinearV1::runner_fixed_v1(SCORER_INPUT_V1, HIDDEN_DIM_V1),
            scorer_second: LinearV1::runner_fixed_v1(HIDDEN_DIM_V1, 1),
            value_first: LinearV1::runner_fixed_v1(HIDDEN_DIM_V1, HIDDEN_DIM_V1),
            value_second: LinearV1::runner_fixed_v1(HIDDEN_DIM_V1, 1),
            pairing: None,
        };
        model.validate_parameters_v1()?;
        if model.parameter_count_v1() != PARAMETER_COUNT_V1 {
            return Err(NativePolicyValueErrorV1::ParameterInvariant(
                "parameter_count",
            ));
        }
        Ok(model)
    }

    /// Whether this is the V8 net with a pairing encoder.
    pub(crate) fn has_pairing_v1(&self) -> bool {
        self.pairing.is_some()
    }

    pub(crate) fn config_v1(&self) -> NativePolicyValueModelConfigV1 {
        self.config
    }

    /// Computes into private temporaries and returns only after all final
    /// finiteness gates pass.
    pub(crate) fn forward_v1(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        self.forward_with_action_ingress_capture_v1(
            encoded,
            None,
            ForwardActivationModeV1::LibmTanh,
        )
    }

    /// [`Self::forward_v1`] with an explicit activation mode.
    pub(crate) fn forward_v1_mode(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
        activation_mode: ForwardActivationModeV1,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        self.forward_with_action_ingress_capture_v1(encoded, None, activation_mode)
    }

    /// Search-scoped forward variant (`CLAUDE-MODEL-GUIDED-SEARCHER-DESIGN-V1.md`
    /// Section 1.5, Option S; `docs/audits/model_guided_forward_determinism_audit_v1.md`).
    /// Byte-for-byte identical to [`Self::forward_v1`] except that every
    /// activation call routes through [`deterministic_math_v1::tanh_f32_v1`]
    /// instead of `f32::tanh()`. Nothing in this crate calls this method
    /// yet: it exists for the future model-guided searcher's leaf-evaluation
    /// wiring (design implementation items 5/6), which is not built by this
    /// change. Every existing forward path (this crate's science loop,
    /// checkpoint runner, and shadow scorer) is untouched and continues to
    /// call [`Self::forward_v1`], which continues to use `LibmTanh`
    /// exactly as before this variant existed.
    ///
    /// Asserts the calling thread's MXCSR FTZ/DAZ/rounding-control state is
    /// pinned (Design v1 Section 1.5 property 5) before any arithmetic
    /// runs; see [`deterministic_math_v1::assert_pinned_mxcsr_state_v1`].
    pub(crate) fn forward_search_deterministic_v1(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        #[cfg(target_arch = "x86_64")]
        deterministic_math_v1::assert_pinned_mxcsr_state_v1();
        self.forward_with_action_ingress_capture_v1(
            encoded,
            None,
            ForwardActivationModeV1::KernelDeterministicTanh,
        )
    }

    fn forward_with_action_ingress_capture_v1(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
        action_ref_pooled_capture: Option<&mut Vec<f32>>,
        activation_mode: ForwardActivationModeV1,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        let counts = encoded.validate(self.config)?;
        self.forward_validated_rows_v1(encoded, counts, action_ref_pooled_capture, activation_mode)
    }

    /// Exact input contract for an explicitly recorded Net8 feature transfer.
    /// This does not change the model's original parameter-layout identity.
    pub(crate) fn feature_transfer_config_v3(&self) -> NativePolicyValueModelConfigV1 {
        use crate::native_flat_tensorizer_v3::*;
        NativePolicyValueModelConfigV1 {
            feature_schema_version: FEATURE_SCHEMA_VERSION_V3,
            feature_registry_version: FEATURE_REGISTRY_VERSION_V3,
            feature_contract_digest: FEATURE_CONTRACT_DIGEST_V3,
            feature_encoding_digest: FEATURE_ENCODING_DIGEST_V3,
            ..self.config
        }
    }

    /// Explicit evaluation of Net8 parameters under V3 input semantics. The
    /// ordinary loader and forward retain their old contracts. Successor
    /// training checkpoints must record their own feature-transfer identity.
    pub(crate) fn forward_feature_transfer_v3(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        self.forward_feature_transfer_v3_mode(encoded, ForwardActivationModeV1::LibmTanh)
    }

    /// [`Self::forward_feature_transfer_v3`] with an explicit activation mode.
    pub(crate) fn forward_feature_transfer_v3_mode(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
        activation_mode: ForwardActivationModeV1,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        let counts = encoded.validate(self.feature_transfer_config_v3())?;
        self.forward_validated_rows_v1(encoded, counts, None, activation_mode)
    }

    /// V4 sibling of `feature_transfer_config_v3`, for the fresh-lineage
    /// (V7 observation-schema) successor contract. Additive: `feature_transfer_config_v3`
    /// is untouched, and this never compares against its constants.
    pub(crate) fn feature_transfer_config_v4(&self) -> NativePolicyValueModelConfigV1 {
        use crate::native_flat_tensorizer_v4::*;
        // The V8 inclusion net is of the V4 feature generation, whose inputs
        // for it are FlatV8's (`v8_inclusion_v1`): its own config, never a V4
        // label on its dimensions.
        if self.pairing.is_some() {
            return self.config;
        }
        NativePolicyValueModelConfigV1 {
            feature_schema_version: FEATURE_SCHEMA_VERSION_V4,
            feature_registry_version: FEATURE_REGISTRY_VERSION_V4,
            feature_contract_digest: FEATURE_CONTRACT_DIGEST_V4,
            feature_encoding_digest: FEATURE_ENCODING_DIGEST_V4,
            ..self.config
        }
    }

    /// V4 sibling of `forward_feature_transfer_v3`. The ordinary loader and
    /// forward, and the V3 feature-transfer path, retain their old contracts.
    pub(crate) fn forward_feature_transfer_v4(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        self.forward_feature_transfer_v4_mode(encoded, ForwardActivationModeV1::LibmTanh)
    }

    /// [`Self::forward_feature_transfer_v4`] with an explicit activation mode.
    pub(crate) fn forward_feature_transfer_v4_mode(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
        activation_mode: ForwardActivationModeV1,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        let counts = encoded.validate(self.feature_transfer_config_v4())?;
        self.forward_validated_rows_v1(encoded, counts, None, activation_mode)
    }

    /// FlatV7 (`native_flat_tensorizer_v7.rs`): the V4 config under the V7
    /// feature identity. Same shapes and parameters, so a V4 checkpoint
    /// enters only through the explicit V4-to-V7 transfer.
    pub(crate) fn feature_transfer_config_v7(&self) -> NativePolicyValueModelConfigV1 {
        use crate::native_flat_tensorizer_v7::*;
        NativePolicyValueModelConfigV1 {
            feature_schema_version: FEATURE_SCHEMA_VERSION_V7,
            feature_registry_version: FEATURE_REGISTRY_VERSION_V7,
            feature_contract_digest: FEATURE_CONTRACT_DIGEST_V7,
            feature_encoding_digest: FEATURE_ENCODING_DIGEST_V7,
            ..self.config
        }
    }

    /// V7 sibling of [`Self::forward_feature_transfer_v4_mode`]: identical
    /// arithmetic over inputs labeled with the V7 schema.
    pub(crate) fn forward_feature_transfer_v7_mode(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
        activation_mode: ForwardActivationModeV1,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        let counts = encoded.validate(self.feature_transfer_config_v7())?;
        self.forward_validated_rows_v1(encoded, counts, None, activation_mode)
    }

    /// Explicit V4 search-only forward; existing V4 inference remains LibmTanh.
    pub(crate) fn forward_search_feature_transfer_v4(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        #[cfg(target_arch = "x86_64")]
        deterministic_math_v1::assert_pinned_mxcsr_state_v1();
        let counts = encoded.validate(self.feature_transfer_config_v4())?;
        self.forward_validated_rows_v1(
            encoded,
            counts,
            None,
            ForwardActivationModeV1::KernelDeterministicTanh,
        )
    }

    fn forward_validated_rows_v1(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
        counts: ValidatedCountsV1,
        action_ref_pooled_capture: Option<&mut Vec<f32>>,
        activation_mode: ForwardActivationModeV1,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        self.forward_public_validated_rows_v1(
            encoded,
            counts,
            action_ref_pooled_capture,
            activation_mode,
            None,
        )
    }

    fn forward_public_validated_rows_v1(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
        counts: ValidatedCountsV1,
        action_ref_pooled_capture: Option<&mut Vec<f32>>,
        activation_mode: ForwardActivationModeV1,
        public: Option<(
            &public_inputs_v1::PublicInputWeightsV1,
            &crate::public_cost_features_v1::PublicFeatureRowsV1,
        )>,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        self.forward_stack_and_public_validated_rows_v1(
            encoded,
            counts,
            action_ref_pooled_capture,
            activation_mode,
            public,
            None,
        )
    }

    fn forward_stack_and_public_validated_rows_v1(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
        counts: ValidatedCountsV1,
        action_ref_pooled_capture: Option<&mut Vec<f32>>,
        activation_mode: ForwardActivationModeV1,
        public: Option<(
            &public_inputs_v1::PublicInputWeightsV1,
            &crate::public_cost_features_v1::PublicFeatureRowsV1,
        )>,
        stack: Option<(
            &stack_inputs_v1::StackInputWeightsV1,
            &crate::public_stack_features_v1::StackFeatureRowsV1,
        )>,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        self.forward_registration_validated_rows_v1(
            encoded,
            counts,
            action_ref_pooled_capture,
            activation_mode,
            public,
            stack,
            None,
            None,
        )
    }

    /// [`Self::forward_feature_transfer_v4_mode`] that also returns the state
    /// encoder output and every action row's scorer hidden (after its tanh).
    /// Measurement only (W4 combat diagnostics): the output is the reference
    /// forward's, and nothing that plays or trains calls this.
    #[cfg(any(test, feature = "experimental-burn-net8-packed-cuda-v1"))]
    pub(crate) fn forward_feature_transfer_v4_hidden_v1(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
        activation_mode: ForwardActivationModeV1,
    ) -> Result<(NativePolicyValueOutputV1, NativeHiddenCaptureV1), NativePolicyValueErrorV1> {
        let counts = encoded.validate(self.feature_transfer_config_v4())?;
        let mut capture = NativeHiddenCaptureV1::default();
        let output = self.forward_registration_validated_rows_v1(
            encoded,
            counts,
            None,
            activation_mode,
            None,
            None,
            None,
            Some(&mut capture),
        )?;
        Ok((output, capture))
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "preserve the existing scalar path with independently optional successor inputs"
    )]
    fn forward_registration_validated_rows_v1(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
        counts: ValidatedCountsV1,
        mut action_ref_pooled_capture: Option<&mut Vec<f32>>,
        activation_mode: ForwardActivationModeV1,
        public: Option<(
            &public_inputs_v1::PublicInputWeightsV1,
            &crate::public_cost_features_v1::PublicFeatureRowsV1,
        )>,
        stack: Option<(
            &stack_inputs_v1::StackInputWeightsV1,
            &crate::public_stack_features_v1::StackFeatureRowsV1,
        )>,
        registration: Option<(
            &own_registration::RegistrationInputWeightsV1,
            &crate::own_registration_v1::RegistrationFeatureRowsV1,
        )>,
        hidden_capture: Option<&mut NativeHiddenCaptureV1>,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        let mut object_input = Vec::with_capacity(counts.object_count * OBJECT_ENCODER_INPUT_V1);
        for object in 0..counts.object_count {
            let features_begin = object * OBJECT_FEATURE_DIM_V1;
            object_input.extend_from_slice(
                &encoded.object_features[features_begin..features_begin + OBJECT_FEATURE_DIM_V1],
            );
            let token = encoded.object_card_ids[object] as usize;
            let embedding_begin = token * CARD_EMBEDDING_DIM_V1;
            object_input.extend_from_slice(
                &self.card_embedding[embedding_begin..embedding_begin + CARD_EMBEDDING_DIM_V1],
            );
        }
        let object_base_hidden = public_inputs_v1::apply_optional_public_projection_v1(
            &self.object_encoder,
            &object_input,
            counts.object_count,
            activation_mode,
            public.map(|(weights, rows)| {
                (
                    weights.object.as_slice(),
                    rows.objects.iter().flatten().copied().collect::<Vec<_>>(),
                    crate::public_cost_features_v1::OBJECT_WIDTH,
                )
            }),
        );

        let mut edge_pooled = vec![0.0; counts.object_count * HIDDEN_DIM_V1];
        if counts.edge_count > 0 {
            let mut edge_input = Vec::with_capacity(counts.edge_count * EDGE_ENCODER_INPUT_V1);
            for edge in 0..counts.edge_count {
                let feature_begin = edge * EDGE_FEATURE_DIM_V1;
                edge_input.extend_from_slice(
                    &encoded.edge_features[feature_begin..feature_begin + EDGE_FEATURE_DIM_V1],
                );
                let source = encoded.edge_source_indices[edge] as usize;
                let source_begin = source * HIDDEN_DIM_V1;
                edge_input.extend_from_slice(
                    &object_base_hidden[source_begin..source_begin + HIDDEN_DIM_V1],
                );
                let target = encoded.edge_target_indices[edge] as usize;
                let target_begin = target * HIDDEN_DIM_V1;
                edge_input.extend_from_slice(
                    &object_base_hidden[target_begin..target_begin + HIDDEN_DIM_V1],
                );
            }
            let edge_hidden = apply_two_layer_tanh_rows_v1(
                &self.edge_encoder,
                &edge_input,
                counts.edge_count,
                activation_mode,
            );
            // Match Python's two ordered index_add_ calls: all source rows in
            // edge order, followed by all target rows in edge order. A
            // source==target edge therefore contributes twice.
            add_indexed_rows_v1(&mut edge_pooled, &edge_hidden, encoded.edge_source_indices);
            add_indexed_rows_v1(&mut edge_pooled, &edge_hidden, encoded.edge_target_indices);
        }

        if let Some((weights, rows)) = stack {
            weights.add_messages(rows, &object_base_hidden, &mut edge_pooled, activation_mode);
        }
        if let Some(pairing) = &self.pairing {
            pairing.add_messages_v1(
                encoded.pairing_node_indices,
                &object_base_hidden,
                &mut edge_pooled,
                activation_mode,
            );
        }
        let mut node_update_input = Vec::with_capacity(counts.object_count * NODE_UPDATE_INPUT_V1);
        for object in 0..counts.object_count {
            let begin = object * HIDDEN_DIM_V1;
            node_update_input.extend_from_slice(&object_base_hidden[begin..begin + HIDDEN_DIM_V1]);
            node_update_input.extend_from_slice(&edge_pooled[begin..begin + HIDDEN_DIM_V1]);
        }
        let object_hidden = apply_two_layer_tanh_rows_v1(
            &self.node_update,
            &node_update_input,
            counts.object_count,
            activation_mode,
        );

        let mut pooled_objects = vec![0.0; POOLED_OBJECT_DIM_V1];
        add_indexed_rows_v1(&mut pooled_objects, &object_hidden, encoded.object_groups);
        let mut state_input = Vec::with_capacity(STATE_ENCODER_INPUT_V1);
        state_input.extend_from_slice(encoded.state);
        state_input.extend_from_slice(&pooled_objects);
        let state_hidden = public_inputs_v1::apply_optional_public_projection_v1(
            &self.state_encoder,
            &state_input,
            1,
            activation_mode,
            registration
                .map(|(weights, rows)| {
                    (
                        weights.values(),
                        rows.features.clone(),
                        crate::own_registration_v1::WIDTH,
                    )
                })
                .or_else(|| {
                    public.map(|(weights, rows)| {
                        (
                            weights.state.as_slice(),
                            rows.state.clone(),
                            crate::public_cost_features_v1::STATE_WIDTH,
                        )
                    })
                }),
        );

        let mut action_ref_pooled = vec![0.0; counts.action_count * HIDDEN_DIM_V1];
        if counts.action_ref_count > 0 {
            let mut action_ref_input =
                Vec::with_capacity(counts.action_ref_count * ACTION_REF_ENCODER_INPUT_V1);
            for action_ref in 0..counts.action_ref_count {
                let feature_begin = action_ref * ACTION_REF_FEATURE_DIM_V1;
                action_ref_input.extend_from_slice(
                    &encoded.action_ref_features
                        [feature_begin..feature_begin + ACTION_REF_FEATURE_DIM_V1],
                );
                let node = encoded.action_ref_node_indices[action_ref] as usize;
                let node_begin = node * HIDDEN_DIM_V1;
                action_ref_input
                    .extend_from_slice(&object_hidden[node_begin..node_begin + HIDDEN_DIM_V1]);
            }
            let action_ref_hidden = apply_two_layer_tanh_rows_v1(
                &self.action_ref_encoder,
                &action_ref_input,
                counts.action_ref_count,
                activation_mode,
            );
            add_indexed_rows_v1(
                &mut action_ref_pooled,
                &action_ref_hidden,
                encoded.action_ref_action_indices,
            );
        }
        // action_ref_card_ids is validated above because Python validates it,
        // but kernel-policy-value-net-8 likewise does not consume it here.
        if let Some(capture) = action_ref_pooled_capture.as_mut() {
            capture.clear();
            capture.extend_from_slice(&action_ref_pooled);
        }

        // The action width is the config's: 195 for net-8, 196 for the V8
        // inclusion net (`v8_inclusion_v1`).
        let action_feature_dim = self.config.action_feature_dim;
        let mut action_input =
            Vec::with_capacity(counts.action_count * self.action_encoder.first.input_dim);
        for action in 0..counts.action_count {
            let feature_begin = action * action_feature_dim;
            action_input.extend_from_slice(
                &encoded.action_features[feature_begin..feature_begin + action_feature_dim],
            );
            let pooled_begin = action * HIDDEN_DIM_V1;
            action_input
                .extend_from_slice(&action_ref_pooled[pooled_begin..pooled_begin + HIDDEN_DIM_V1]);
        }
        // The V8 include column adds only nonzero products
        // (`v8_inclusion_v1::add_nonzero_products_v1`).
        let mut action_first = v8_inclusion_v1::linear_rows_guarded_v1(
            &self.action_encoder.first,
            &action_input,
            counts.action_count,
            v8_inclusion_v1::include_guard_v1(action_feature_dim),
        );
        tanh_in_place_v1(&mut action_first, activation_mode);
        let mut action_hidden = linear_rows_v1(
            &self.action_encoder.second,
            &action_first,
            counts.action_count,
        );
        tanh_in_place_v1(&mut action_hidden, activation_mode);

        let mut scorer_hidden =
            scorer_first_rows_v1(&self.scorer_first, &state_hidden, &action_hidden);
        tanh_in_place_v1(&mut scorer_hidden, activation_mode);
        let logits = linear_rows_v1(&self.scorer_second, &scorer_hidden, counts.action_count);

        let mut value_hidden = linear_rows_v1(&self.value_first, &state_hidden, 1);
        tanh_in_place_v1(&mut value_hidden, activation_mode);
        let value = linear_rows_v1(&self.value_second, &value_hidden, 1)[0];

        for (position, output) in logits.iter().copied().enumerate() {
            if !output.is_finite() {
                return Err(NativePolicyValueErrorV1::NonFiniteOutput {
                    field: "logits",
                    position,
                });
            }
        }
        if !value.is_finite() {
            return Err(NativePolicyValueErrorV1::NonFiniteOutput {
                field: "value",
                position: 0,
            });
        }
        if let Some(capture) = hidden_capture {
            capture.state_hidden = state_hidden;
            capture.scorer_hidden = scorer_hidden;
        }
        Ok(NativePolicyValueOutputV1 { logits, value })
    }

    #[cfg(test)]
    pub(crate) fn diagnostic_forward_action_ingress_v1(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
    ) -> Result<(NativePolicyValueOutputV1, NativeActionIngressCaptureV1), NativePolicyValueErrorV1>
    {
        let schema = encoded.schema;
        let action_count = encoded.action_features.len() / ACTION_FEATURE_DIM_V1;
        let mut action_ref_pooled = Vec::new();
        let output = self.forward_with_action_ingress_capture_v1(
            encoded,
            Some(&mut action_ref_pooled),
            ForwardActivationModeV1::LibmTanh,
        )?;
        Ok((
            output,
            NativeActionIngressCaptureV1 {
                identity: "native-policy-value-net8-exact-pre-action-encoder-ingress-v1",
                schema,
                action_count,
                hidden_dim: HIDDEN_DIM_V1,
                action_ref_pooled,
            },
        ))
    }

    /// Transactional caller-owned output adapter. On every error, both
    /// caller-provided outputs retain their original values.
    pub(crate) fn forward_into_v1(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
        logits_output: &mut Vec<f32>,
        value_output: &mut f32,
    ) -> Result<(), NativePolicyValueErrorV1> {
        let output = self.forward_v1(encoded)?;
        *logits_output = output.logits;
        *value_output = output.value;
        Ok(())
    }

    /// The `f32` values a clone of this net copies: every parameter and each
    /// linear layer's derived transposed weight (`loaded_source_profile_v1`).
    pub(crate) fn owned_f32_len_v1(&self) -> usize {
        let linear =
            |layer: &LinearV1| layer.weight.len() + layer.bias.len() + layer.weight_t.len();
        let two = |layers: &TwoLayerTanhV1| linear(&layers.first) + linear(&layers.second);
        self.card_embedding.len()
            + two(&self.object_encoder)
            + two(&self.edge_encoder)
            + two(&self.node_update)
            + two(&self.state_encoder)
            + two(&self.action_ref_encoder)
            + two(&self.action_encoder)
            + linear(&self.scorer_first)
            + linear(&self.scorer_second)
            + linear(&self.value_first)
            + linear(&self.value_second)
            + self.pairing.as_ref().map_or(0, |pairing| {
                linear(&pairing.first) + linear(&pairing.second)
            })
    }

    pub(crate) fn parameter_count_v1(&self) -> usize {
        let mut count = 0usize;
        self.visit_parameters_v1(|_, _, values| count += values.len());
        count
    }

    pub(crate) fn parameter_manifest_sha256_raw_v1(&self) -> [u8; 32] {
        let mut digest = Sha256::new();
        self.visit_parameters_v1(|name, shape, values| {
            let name_bytes = name.as_bytes();
            digest.update((name_bytes.len() as u32).to_be_bytes());
            digest.update(name_bytes);
            digest.update((shape.len() as u32).to_be_bytes());
            for dimension in shape {
                digest.update((*dimension as u64).to_be_bytes());
            }
            digest.update((values.len() as u64).to_be_bytes());
            sha256_update_f32_le_v1(&mut digest, values);
        });
        digest.finalize().into()
    }

    pub(crate) fn parameter_manifest_sha256_v1(&self) -> String {
        self.parameter_manifest_sha256_raw_v1()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    pub(crate) fn parameter_snapshot_v1(&self) -> Vec<NativeNamedParameterV1> {
        let mut parameters = Vec::new();
        self.visit_parameters_v1(|name, shape, values| {
            parameters.push(NativeNamedParameterV1 {
                name,
                shape: shape.to_vec(),
                values: values.to_vec(),
            });
        });
        parameters
    }

    /// Replaces all named parameters as one transaction.  Names, shapes,
    /// finiteness, parameter count, and the padding embedding row are checked
    /// on a private clone before the live model changes.
    pub(crate) fn replace_parameter_snapshot_v1(
        &mut self,
        replacement: &[NativeNamedParameterV1],
    ) -> Result<(), NativePolicyValueErrorV1> {
        self.check_replacement_manifest_v1(replacement)?;
        *self = self.clone().filled_v1(replacement)?;
        Ok(())
    }

    /// [`Self::replace_parameter_snapshot_v1`] of a model its caller gives
    /// up, from tensors held anywhere: the same checks in the same order,
    /// with the values written into this model's own storage instead of a
    /// private clone's, since a refusal drops it.
    pub(crate) fn with_parameters_v1<T: NamedTensorV1>(
        self,
        replacement: &[T],
    ) -> Result<Self, NativePolicyValueErrorV1> {
        self.check_replacement_manifest_v1(replacement)?;
        self.filled_v1(replacement)
    }

    /// Refuses a replacement unless it has this model's tensors, in order,
    /// under their names and shapes, each value finite. Reads the model's
    /// tensors in place.
    fn check_replacement_manifest_v1<T: NamedTensorV1>(
        &self,
        replacement: &[T],
    ) -> Result<(), NativePolicyValueErrorV1> {
        let mut count = 0usize;
        let mut differs = false;
        self.visit_parameters_v1(|name, shape, values| {
            differs |= replacement.get(count).is_none_or(|actual| {
                actual.tensor_name_v1() != name
                    || actual.tensor_shape_v1() != shape
                    || actual.tensor_values_v1().len() != values.len()
                    || !all_finite_v1(actual.tensor_values_v1())
            });
            count += 1;
        });
        if differs || count != replacement.len() {
            return Err(NativePolicyValueErrorV1::ParameterInvariant(
                "replacement_manifest",
            ));
        }
        Ok(())
    }

    /// This model with `replacement`'s values (checked by
    /// [`Self::check_replacement_manifest_v1`]), validated whole.
    fn filled_v1<T: NamedTensorV1>(
        mut self,
        replacement: &[T],
    ) -> Result<Self, NativePolicyValueErrorV1> {
        let mut position = 0usize;
        self.visit_parameters_mut_v1(|name, shape, values| {
            let source = &replacement[position];
            debug_assert_eq!(source.tensor_name_v1(), name);
            debug_assert_eq!(source.tensor_shape_v1(), shape);
            values.copy_from_slice(source.tensor_values_v1());
            position += 1;
        });
        self.validate_parameters_v1()?;
        if self.parameter_count_v1() != self.expected_parameter_count_v1() {
            return Err(NativePolicyValueErrorV1::ParameterInvariant(
                "parameter_count",
            ));
        }
        Ok(self)
    }

    /// Net-8's parameter count, or the V8 inclusion net's.
    pub(crate) fn expected_parameter_count_v1(&self) -> usize {
        if self.pairing.is_some() {
            v8_inclusion_v1::V8_PARAMETER_COUNT_V1
        } else {
            PARAMETER_COUNT_V1
        }
    }

    pub(crate) fn validate_parameters_v1(&self) -> Result<(), NativePolicyValueErrorV1> {
        let expected_embedding = checked_product(
            self.config.card_vocab_size,
            self.config.card_embedding_dim,
            "card_embedding",
        )?;
        if self.card_embedding.len() != expected_embedding
            || !all_finite_v1(&self.card_embedding)
            || self.card_embedding[..self.config.card_embedding_dim]
                .iter()
                .any(|value| value.to_bits() != 0)
        {
            return Err(NativePolicyValueErrorV1::ParameterInvariant(
                "card_embedding.weight",
            ));
        }
        self.object_encoder.first.validate("object_encoder.0")?;
        self.object_encoder.second.validate("object_encoder.2")?;
        self.edge_encoder.first.validate("edge_encoder.0")?;
        self.edge_encoder.second.validate("edge_encoder.2")?;
        self.node_update.first.validate("node_update.0")?;
        self.node_update.second.validate("node_update.2")?;
        self.state_encoder.first.validate("state_encoder.0")?;
        self.state_encoder.second.validate("state_encoder.2")?;
        self.action_ref_encoder
            .first
            .validate("action_ref_encoder.0")?;
        self.action_ref_encoder
            .second
            .validate("action_ref_encoder.2")?;
        self.action_encoder.first.validate("action_encoder.0")?;
        self.action_encoder.second.validate("action_encoder.2")?;
        self.scorer_first.validate("scorer.0")?;
        self.scorer_second.validate("scorer.2")?;
        self.value_first.validate("value_head.0")?;
        self.value_second.validate("value_head.2")?;
        v8_inclusion_v1::validate_variant_v1(
            self.config,
            &self.action_encoder.first,
            self.pairing.as_ref(),
        )?;
        Ok(())
    }

    /// Visits every named parameter in `named_parameters()` order. The
    /// values are the model's own stored tensors, borrowed for as long as the
    /// model is.
    pub(crate) fn visit_parameters_v1<'a>(
        &'a self,
        mut visitor: impl FnMut(&'static str, &[usize], &'a [f32]),
    ) {
        visitor(
            "card_embedding.weight",
            &[CARD_VOCAB_SIZE_V1, CARD_EMBEDDING_DIM_V1],
            &self.card_embedding,
        );
        visit_linear_v1(&mut visitor, "object_encoder.0", &self.object_encoder.first);
        visit_linear_v1(
            &mut visitor,
            "object_encoder.2",
            &self.object_encoder.second,
        );
        visit_linear_v1(&mut visitor, "edge_encoder.0", &self.edge_encoder.first);
        visit_linear_v1(&mut visitor, "edge_encoder.2", &self.edge_encoder.second);
        visit_linear_v1(&mut visitor, "node_update.0", &self.node_update.first);
        visit_linear_v1(&mut visitor, "node_update.2", &self.node_update.second);
        visit_linear_v1(&mut visitor, "state_encoder.0", &self.state_encoder.first);
        visit_linear_v1(&mut visitor, "state_encoder.2", &self.state_encoder.second);
        visit_linear_v1(
            &mut visitor,
            "action_ref_encoder.0",
            &self.action_ref_encoder.first,
        );
        visit_linear_v1(
            &mut visitor,
            "action_ref_encoder.2",
            &self.action_ref_encoder.second,
        );
        visit_linear_v1(&mut visitor, "action_encoder.0", &self.action_encoder.first);
        visit_linear_v1(
            &mut visitor,
            "action_encoder.2",
            &self.action_encoder.second,
        );
        visit_linear_v1(&mut visitor, "scorer.0", &self.scorer_first);
        visit_linear_v1(&mut visitor, "scorer.2", &self.scorer_second);
        visit_linear_v1(&mut visitor, "value_head.0", &self.value_first);
        visit_linear_v1(&mut visitor, "value_head.2", &self.value_second);
        if let Some(pairing) = &self.pairing {
            visit_linear_v1(&mut visitor, "pairing_encoder.0", &pairing.first);
            visit_linear_v1(&mut visitor, "pairing_encoder.2", &pairing.second);
        }
    }

    fn visit_parameters_mut_v1(
        &mut self,
        mut visitor: impl FnMut(&'static str, &[usize], &mut [f32]),
    ) {
        visitor(
            "card_embedding.weight",
            &[CARD_VOCAB_SIZE_V1, CARD_EMBEDDING_DIM_V1],
            &mut self.card_embedding,
        );
        visit_linear_mut_v1(
            &mut visitor,
            "object_encoder.0",
            &mut self.object_encoder.first,
        );
        visit_linear_mut_v1(
            &mut visitor,
            "object_encoder.2",
            &mut self.object_encoder.second,
        );
        visit_linear_mut_v1(&mut visitor, "edge_encoder.0", &mut self.edge_encoder.first);
        visit_linear_mut_v1(
            &mut visitor,
            "edge_encoder.2",
            &mut self.edge_encoder.second,
        );
        visit_linear_mut_v1(&mut visitor, "node_update.0", &mut self.node_update.first);
        visit_linear_mut_v1(&mut visitor, "node_update.2", &mut self.node_update.second);
        visit_linear_mut_v1(
            &mut visitor,
            "state_encoder.0",
            &mut self.state_encoder.first,
        );
        visit_linear_mut_v1(
            &mut visitor,
            "state_encoder.2",
            &mut self.state_encoder.second,
        );
        visit_linear_mut_v1(
            &mut visitor,
            "action_ref_encoder.0",
            &mut self.action_ref_encoder.first,
        );
        visit_linear_mut_v1(
            &mut visitor,
            "action_ref_encoder.2",
            &mut self.action_ref_encoder.second,
        );
        visit_linear_mut_v1(
            &mut visitor,
            "action_encoder.0",
            &mut self.action_encoder.first,
        );
        visit_linear_mut_v1(
            &mut visitor,
            "action_encoder.2",
            &mut self.action_encoder.second,
        );
        visit_linear_mut_v1(&mut visitor, "scorer.0", &mut self.scorer_first);
        visit_linear_mut_v1(&mut visitor, "scorer.2", &mut self.scorer_second);
        visit_linear_mut_v1(&mut visitor, "value_head.0", &mut self.value_first);
        visit_linear_mut_v1(&mut visitor, "value_head.2", &mut self.value_second);
        if let Some(pairing) = &mut self.pairing {
            visit_linear_mut_v1(&mut visitor, "pairing_encoder.0", &mut pairing.first);
            visit_linear_mut_v1(&mut visitor, "pairing_encoder.2", &mut pairing.second);
        }
    }
}

/// Feeds each value's little-endian bit pattern to `hasher`: exactly the
/// bytes of one `update(value.to_bits().to_le_bytes())` per element, so every
/// digest is unchanged, but in a few large updates. Per-element updates spent
/// more time in call overhead than in hashing on CPUs with SHA instructions.
pub(crate) fn sha256_update_f32_le_v1(hasher: &mut Sha256, values: &[f32]) {
    const CHUNK_VALUES: usize = 4096;
    let mut bytes = [0u8; CHUNK_VALUES * 4];
    for chunk in values.chunks(CHUNK_VALUES) {
        for (slot, value) in bytes.chunks_exact_mut(4).zip(chunk) {
            slot.copy_from_slice(&value.to_bits().to_le_bytes());
        }
        hasher.update(&bytes[..chunk.len() * 4]);
    }
}

/// How many values one step of the validity scans below covers. A step has no
/// branch per value, and a step that finds a failing value ends the scan.
const VALIDITY_SCAN_BLOCK_V1: usize = 4096;

/// Whether every value is finite: the answer of
/// `values.iter().all(|value| value.is_finite())`. That loop leaves at the
/// first failure, which keeps it scalar, and a train state's checks run it
/// over every parameter and both moments each time the state is hashed, copied
/// or loaded. This one compiles to vector compares.
pub(crate) fn all_finite_v1(values: &[f32]) -> bool {
    values.chunks(VALIDITY_SCAN_BLOCK_V1).all(|block| {
        block
            .iter()
            .fold(true, |finite, value| finite & value.is_finite())
    })
}

/// Whether every value is finite and not below zero: the opposite answer of
/// `values.iter().any(|value| !value.is_finite() || *value < 0.0)`, as
/// [`all_finite_v1`] computes it. A negative zero passes, as it does there.
pub(crate) fn all_finite_and_not_negative_v1(values: &[f32]) -> bool {
    values.chunks(VALIDITY_SCAN_BLOCK_V1).all(|block| {
        block.iter().fold(true, |valid, value| {
            valid & value.is_finite() & (*value >= 0.0)
        })
    })
}

/// The parameters as `gpu_exact_v1::net8` reads them: one buffer, and the
/// offset of each tensor in `net8_forward.cu`'s `MtgLayout` order (input-major
/// weights, as `LinearV1::weight_t`).
#[cfg(feature = "gpu-exact-v1")]
pub(crate) struct GpuExactNet8ParametersV1 {
    pub(crate) values: Vec<f32>,
    pub(crate) layout: Vec<i64>,
}

#[cfg(feature = "gpu-exact-v1")]
impl NativePolicyValueNetV1 {
    /// The parameters for the exact GPU forward, or None for a net it does
    /// not run (the V8 pairing net, or other widths).
    pub(crate) fn gpu_exact_parameters_v1(&self) -> Option<GpuExactNet8ParametersV1> {
        if self.pairing.is_some()
            || v8_inclusion_v1::include_guard_v1(self.config.action_feature_dim).is_some()
            || self.config.hidden_dim != HIDDEN_DIM_V1
            || self.config.card_embedding_dim != CARD_EMBEDDING_DIM_V1
        {
            return None;
        }
        let mut values = Vec::with_capacity(PARAMETER_COUNT_V1);
        let mut layout = Vec::with_capacity(33);
        let mut push = |values: &mut Vec<f32>, tensor: &[f32]| {
            layout.push(values.len() as i64);
            values.extend_from_slice(tensor);
        };
        push(&mut values, &self.card_embedding);
        let linears = [
            &self.object_encoder.first,
            &self.object_encoder.second,
            &self.edge_encoder.first,
            &self.edge_encoder.second,
            &self.node_update.first,
            &self.node_update.second,
            &self.state_encoder.first,
            &self.state_encoder.second,
            &self.action_ref_encoder.first,
            &self.action_ref_encoder.second,
            &self.action_encoder.first,
            &self.action_encoder.second,
            &self.scorer_first,
            &self.scorer_second,
            &self.value_first,
            &self.value_second,
        ];
        for linear in linears {
            push(&mut values, &linear.weight_t);
            push(&mut values, &linear.bias);
        }
        Some(GpuExactNet8ParametersV1 { values, layout })
    }
}

fn visit_linear_v1<'a>(
    visitor: &mut impl FnMut(&'static str, &[usize], &'a [f32]),
    prefix: &'static str,
    linear: &'a LinearV1,
) {
    let (weight_name, bias_name) = match prefix {
        "object_encoder.0" => ("object_encoder.0.weight", "object_encoder.0.bias"),
        "object_encoder.2" => ("object_encoder.2.weight", "object_encoder.2.bias"),
        "edge_encoder.0" => ("edge_encoder.0.weight", "edge_encoder.0.bias"),
        "edge_encoder.2" => ("edge_encoder.2.weight", "edge_encoder.2.bias"),
        "node_update.0" => ("node_update.0.weight", "node_update.0.bias"),
        "node_update.2" => ("node_update.2.weight", "node_update.2.bias"),
        "state_encoder.0" => ("state_encoder.0.weight", "state_encoder.0.bias"),
        "state_encoder.2" => ("state_encoder.2.weight", "state_encoder.2.bias"),
        "action_ref_encoder.0" => ("action_ref_encoder.0.weight", "action_ref_encoder.0.bias"),
        "action_ref_encoder.2" => ("action_ref_encoder.2.weight", "action_ref_encoder.2.bias"),
        "action_encoder.0" => ("action_encoder.0.weight", "action_encoder.0.bias"),
        "action_encoder.2" => ("action_encoder.2.weight", "action_encoder.2.bias"),
        "scorer.0" => ("scorer.0.weight", "scorer.0.bias"),
        "scorer.2" => ("scorer.2.weight", "scorer.2.bias"),
        "value_head.0" => ("value_head.0.weight", "value_head.0.bias"),
        "value_head.2" => ("value_head.2.weight", "value_head.2.bias"),
        "pairing_encoder.0" => ("pairing_encoder.0.weight", "pairing_encoder.0.bias"),
        "pairing_encoder.2" => ("pairing_encoder.2.weight", "pairing_encoder.2.bias"),
        _ => unreachable!("all native model parameters use frozen names"),
    };
    visitor(
        weight_name,
        &[linear.output_dim, linear.input_dim],
        &linear.weight,
    );
    visitor(bias_name, &[linear.output_dim], &linear.bias);
}

fn visit_linear_mut_v1(
    visitor: &mut impl FnMut(&'static str, &[usize], &mut [f32]),
    prefix: &'static str,
    linear: &mut LinearV1,
) {
    let (weight_name, bias_name) = match prefix {
        "object_encoder.0" => ("object_encoder.0.weight", "object_encoder.0.bias"),
        "object_encoder.2" => ("object_encoder.2.weight", "object_encoder.2.bias"),
        "edge_encoder.0" => ("edge_encoder.0.weight", "edge_encoder.0.bias"),
        "edge_encoder.2" => ("edge_encoder.2.weight", "edge_encoder.2.bias"),
        "node_update.0" => ("node_update.0.weight", "node_update.0.bias"),
        "node_update.2" => ("node_update.2.weight", "node_update.2.bias"),
        "state_encoder.0" => ("state_encoder.0.weight", "state_encoder.0.bias"),
        "state_encoder.2" => ("state_encoder.2.weight", "state_encoder.2.bias"),
        "action_ref_encoder.0" => ("action_ref_encoder.0.weight", "action_ref_encoder.0.bias"),
        "action_ref_encoder.2" => ("action_ref_encoder.2.weight", "action_ref_encoder.2.bias"),
        "action_encoder.0" => ("action_encoder.0.weight", "action_encoder.0.bias"),
        "action_encoder.2" => ("action_encoder.2.weight", "action_encoder.2.bias"),
        "scorer.0" => ("scorer.0.weight", "scorer.0.bias"),
        "scorer.2" => ("scorer.2.weight", "scorer.2.bias"),
        "value_head.0" => ("value_head.0.weight", "value_head.0.bias"),
        "value_head.2" => ("value_head.2.weight", "value_head.2.bias"),
        "pairing_encoder.0" => ("pairing_encoder.0.weight", "pairing_encoder.0.bias"),
        "pairing_encoder.2" => ("pairing_encoder.2.weight", "pairing_encoder.2.bias"),
        _ => unreachable!("all native model parameters use frozen names"),
    };
    visitor(
        weight_name,
        &[linear.output_dim, linear.input_dim],
        &mut linear.weight,
    );
    visitor(bias_name, &[linear.output_dim], &mut linear.bias);
    linear.refresh_transposed_weight_v1();
}

fn apply_two_layer_tanh_rows_v1(
    encoder: &TwoLayerTanhV1,
    input: &[f32],
    rows: usize,
    activation_mode: ForwardActivationModeV1,
) -> Vec<f32> {
    let mut hidden = linear_rows_v1(&encoder.first, input, rows);
    tanh_in_place_v1(&mut hidden, activation_mode);
    let mut output = linear_rows_v1(&encoder.second, &hidden, rows);
    tanh_in_place_v1(&mut output, activation_mode);
    output
}

fn linear_rows_v1(linear: &LinearV1, input: &[f32], rows: usize) -> Vec<f32> {
    debug_assert_eq!(input.len(), rows * linear.input_dim);
    debug_assert_eq!(linear.weight_t.len(), linear.weight.len());
    let mut output = vec![0.0; rows * linear.output_dim];
    accumulate_linear_rows_v1(linear, input, rows, 0, &linear.bias, &mut output);
    output
}

/// Evaluates `rows` independent rows of `linear` starting from `first_input`,
/// each initialized to `init_row`, writing into `output` (`rows * output_dim`).
/// Each output element is still one sequential non-FMA f32 sum in ascending
/// input order, bit-identical to calling `accumulate_linear_row_v1` per row.
fn accumulate_linear_rows_v1(
    linear: &LinearV1,
    input: &[f32],
    rows: usize,
    first_input: usize,
    init_row: &[f32],
    output: &mut [f32],
) {
    let output_dim = linear.output_dim;
    let slice_input_dim = if rows == 0 { 0 } else { input.len() / rows };
    debug_assert_eq!(input.len(), rows * slice_input_dim);
    debug_assert_eq!(output.len(), rows * output_dim);
    debug_assert_eq!(init_row.len(), output_dim);
    debug_assert!(first_input + slice_input_dim <= linear.input_dim);
    if rows == 0 {
        return;
    }
    let weights =
        &linear.weight_t[first_input * output_dim..(first_input + slice_input_dim) * output_dim];
    accumulate_input_major_rows_v1(
        weights,
        linear.weight_finite,
        slice_input_dim,
        output_dim,
        init_row,
        input,
        output,
    );
}

/// Adds `input_row[k] * weight[o][first_input + k]` to `accumulator[o]` for
/// every k in ascending order. Each output is still one sequential f32 sum in
/// input order (bias first), exactly as the [output, input] loop computes it;
/// only independent outputs are interleaved.
///
/// On x86-64 CPUs with AVX-512F or AVX2 the same loop runs with 16-wide or
/// 8-wide vectors. Neither target feature enables FMA, so each product is
/// still rounded before its add and the result is bit-identical; only the
/// vector width changes.
fn accumulate_linear_row_v1(
    linear: &LinearV1,
    input_row: &[f32],
    first_input: usize,
    accumulator: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F support was detected at run time just above.
            unsafe { accumulate_linear_row_avx512_v1(linear, input_row, first_input, accumulator) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was detected at run time just above.
            unsafe { accumulate_linear_row_avx2_v1(linear, input_row, first_input, accumulator) };
            return;
        }
    }
    accumulate_linear_row_body_v1(linear, input_row, first_input, accumulator);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn accumulate_linear_row_avx512_v1(
    linear: &LinearV1,
    input_row: &[f32],
    first_input: usize,
    accumulator: &mut [f32],
) {
    accumulate_linear_row_body_v1(linear, input_row, first_input, accumulator);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_linear_row_avx2_v1(
    linear: &LinearV1,
    input_row: &[f32],
    first_input: usize,
    accumulator: &mut [f32],
) {
    accumulate_linear_row_body_v1(linear, input_row, first_input, accumulator);
}

#[inline(always)]
fn accumulate_linear_row_body_v1(
    linear: &LinearV1,
    input_row: &[f32],
    first_input: usize,
    accumulator: &mut [f32],
) {
    let output_dim = linear.output_dim;
    debug_assert_eq!(accumulator.len(), output_dim);
    debug_assert!(first_input + input_row.len() <= linear.input_dim);
    let weights = &linear.weight_t[first_input * output_dim..];
    match output_dim {
        HIDDEN_DIM_V1 => accumulate_fixed_width_v1::<HIDDEN_DIM_V1>(
            weights,
            linear.weight_finite,
            input_row,
            accumulator,
        ),
        W_HIDDEN_DIM_V1 => accumulate_fixed_width_v1::<W_HIDDEN_DIM_V1>(
            weights,
            linear.weight_finite,
            input_row,
            accumulator,
        ),
        _ => {
            for (&value, weight_row) in input_row.iter().zip(weights.chunks_exact(output_dim)) {
                for (sum, &weight) in accumulator.iter_mut().zip(weight_row) {
                    *sum += value * weight;
                }
            }
        }
    }
}

/// The same loop for a width known at compile time, so the partial sums stay
/// in vector registers across inputs instead of round-tripping memory. Each
/// output's arithmetic and order are unchanged.
///
/// A row with enough zero inputs passes over them when that changes no bit
/// (`zero_inputs_add_nothing_v1`). The encoders' first layers read one-hot
/// features, padding and pooled sums of nothing, so most of their inputs are
/// zero. `weights_finite` says whether every weight is finite.
#[inline(always)]
fn accumulate_fixed_width_v1<const N: usize>(
    weights: &[f32],
    weights_finite: bool,
    input_row: &[f32],
    accumulator: &mut [f32],
) {
    if zero_inputs_add_nothing_v1(weights_finite, input_row, accumulator) {
        accumulate_nonzero_inputs_v1::<N>(weights, input_row, accumulator);
    } else {
        accumulate_every_input_v1::<N>(weights, input_row, accumulator);
    }
}

/// Every input's term for every output, in input order.
#[inline(always)]
fn accumulate_every_input_v1<const N: usize>(
    weights: &[f32],
    input_row: &[f32],
    accumulator: &mut [f32],
) {
    let mut sums: [f32; N] = accumulator.try_into().expect("accumulator width");
    for (&value, weight_row) in input_row.iter().zip(weights.chunks_exact(N)) {
        let weight_row: &[f32; N] = weight_row.try_into().expect("weight row width");
        for output in 0..N {
            sums[output] += value * weight_row[output];
        }
    }
    accumulator.copy_from_slice(&sums);
}

/// `accumulate_every_input_v1` without the terms of the inputs that are
/// zero. Only for a row `zero_inputs_add_nothing_v1` accepts.
#[inline(always)]
fn accumulate_nonzero_inputs_v1<const N: usize>(
    weights: &[f32],
    input_row: &[f32],
    accumulator: &mut [f32],
) {
    let mut sums: [f32; N] = accumulator.try_into().expect("accumulator width");
    for (&value, weight_row) in input_row.iter().zip(weights.chunks_exact(N)) {
        if value == 0.0 {
            continue;
        }
        let weight_row: &[f32; N] = weight_row.try_into().expect("weight row width");
        for output in 0..N {
            sums[output] += value * weight_row[output];
        }
    }
    accumulator.copy_from_slice(&sums);
}

/// A row passes over its zero inputs only when at least this fraction of
/// them is zero. The test per input costs a dense row a few percent, and
/// the count that decides is one vector pass over the row.
const ZERO_INPUT_SHARE_DIVISOR_V1: usize = 8;

/// Whether the terms of this row's zero inputs can be left out without
/// changing a bit of any sum, and whether enough inputs are zero to pay.
///
/// The condition: every weight and every input is finite, no sum starts as
/// a negative zero or a NaN, and the thread rounds to nearest. Then:
///
/// - A zero input's product with a finite weight is a zero of either sign.
/// - Adding a zero changes a sum only if the sum is a negative zero (a
///   positive zero added to it gives a positive zero) or a signaling NaN
///   (the add quiets it).
/// - A sum that is not a negative zero never becomes one: two numbers sum
///   to a negative zero only when both are. Arithmetic never yields a
///   signaling NaN either.
/// - No product is a NaN, so no add ever meets two NaNs, the one case in
///   which the result depends on the order of an instruction's operands.
///
/// So the remaining terms give every sum the bits of the full loop,
/// overflow to an infinity and the NaN of two opposite infinities
/// included. Everything else keeps the full loop: a weight or an input that
/// is not finite, a sum that starts as a negative zero or a NaN, a thread
/// whose MXCSR is not in the pinned state (rounding toward negative
/// infinity makes positive zero plus negative zero negative), and a target
/// without that register.
#[inline(always)]
fn zero_inputs_add_nothing_v1(
    weights_finite: bool,
    input_row: &[f32],
    accumulator: &[f32],
) -> bool {
    if !weights_finite {
        return false;
    }
    // Neither loop leaves early, so both vectorize.
    let (zeros, not_finite) = input_row
        .iter()
        .fold((0u32, 0u32), |(zeros, not_finite), value| {
            (
                zeros + u32::from(*value == 0.0),
                not_finite + u32::from(!value.is_finite()),
            )
        });
    if not_finite != 0 || (zeros as usize) * ZERO_INPUT_SHARE_DIVISOR_V1 < input_row.len() {
        return false;
    }
    no_negative_zero_or_nan_v1(accumulator) && rounds_to_nearest_v1()
}

/// Whether no value is a negative zero or a NaN: the sums that adding a
/// zero can change, and the signaling NaNs among the rest.
#[inline(always)]
pub(crate) fn no_negative_zero_or_nan_v1(values: &[f32]) -> bool {
    // No early exit, so the pass vectorizes.
    !values.iter().fold(false, |found, value| {
        found | (value.to_bits() == (-0.0f32).to_bits()) | value.is_nan()
    })
}

/// Whether this thread's floating-point state is the pinned one, in which
/// the kernels may leave out zero terms and unread input-gradient columns:
/// round to nearest, with denormals neither read nor flushed as zero, and
/// every floating-point exception masked, so that an operation left out
/// cannot change an error path (an unmasked exception could trap on the
/// reference's operation). Sticky exception flags are not compared
/// (`mxcsr_exceptions_masked_v1`). Other targets keep every operation.
#[inline(always)]
pub(crate) fn rounds_to_nearest_v1() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        deterministic_math_v1::verify_pinned_mxcsr_state_v1().is_ok()
            && deterministic_math_v1::mxcsr_exceptions_masked_v1()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// `accumulate_linear_row_v1` for an input-major weight held outside a
/// `LinearV1`: adds `input_row[k] * weight_t[k * accumulator.len() + o]` to
/// `accumulator[o]` for every k in ascending order, so each output is the
/// same sequential f32 sum as the [output, input] loop. `weights_finite`
/// says whether every weight of the matrix `weight_t` belongs to is finite
/// (`accumulate_fixed_width_v1`); `false` is always correct.
pub(crate) fn accumulate_input_major_row_v1(
    weight_t: &[f32],
    weights_finite: bool,
    input_row: &[f32],
    accumulator: &mut [f32],
) {
    assert_eq!(weight_t.len(), input_row.len() * accumulator.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F support was detected at run time just above.
            unsafe {
                accumulate_input_major_row_avx512_v1(
                    weight_t,
                    weights_finite,
                    input_row,
                    accumulator,
                )
            };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was detected at run time just above.
            unsafe {
                accumulate_input_major_row_avx2_v1(weight_t, weights_finite, input_row, accumulator)
            };
            return;
        }
    }
    accumulate_input_major_row_body_v1(weight_t, weights_finite, input_row, accumulator);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn accumulate_input_major_row_avx512_v1(
    weight_t: &[f32],
    weights_finite: bool,
    input_row: &[f32],
    accumulator: &mut [f32],
) {
    accumulate_input_major_row_body_v1(weight_t, weights_finite, input_row, accumulator);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_input_major_row_avx2_v1(
    weight_t: &[f32],
    weights_finite: bool,
    input_row: &[f32],
    accumulator: &mut [f32],
) {
    accumulate_input_major_row_body_v1(weight_t, weights_finite, input_row, accumulator);
}

/// Multi-row sibling of [`accumulate_input_major_row_v1`]: computes
/// `output[r][o] = init_row[o] + sum_k input[r][k] * weight_t[k * output_dim + o]`
/// for every row `r` in `0..rows`, tiling 4 independent rows at a time against
/// shared weight loads while keeping every output's exact ascending non-FMA
/// summation order.
pub(crate) fn accumulate_input_major_rows_v1(
    weight_t: &[f32],
    weights_finite: bool,
    input_dim: usize,
    output_dim: usize,
    init_row: &[f32],
    input: &[f32],
    output: &mut [f32],
) {
    assert_eq!(init_row.len(), output_dim);
    assert_eq!(weight_t.len(), input_dim * output_dim);
    let rows = if output_dim == 0 {
        0
    } else {
        output.len() / output_dim
    };
    assert_eq!(output.len(), rows * output_dim);
    assert_eq!(input.len(), rows * input_dim);
    if rows == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F support was detected at run time just above.
            unsafe {
                accumulate_input_major_rows_avx512_v1(
                    weight_t,
                    weights_finite,
                    input_dim,
                    output_dim,
                    init_row,
                    input,
                    output,
                )
            };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was detected at run time just above.
            unsafe {
                accumulate_input_major_rows_avx2_v1(
                    weight_t,
                    weights_finite,
                    input_dim,
                    output_dim,
                    init_row,
                    input,
                    output,
                )
            };
            return;
        }
    }
    accumulate_input_major_rows_body_v1::<16, 16>(
        weight_t,
        weights_finite,
        input_dim,
        output_dim,
        init_row,
        input,
        output,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn accumulate_input_major_rows_avx512_v1(
    weight_t: &[f32],
    weights_finite: bool,
    input_dim: usize,
    output_dim: usize,
    init_row: &[f32],
    input: &[f32],
    output: &mut [f32],
) {
    // 4 rows x 64 f32 = 16 ZMM accumulators (fits in 32 ZMMs with 0 spills);
    // for W_HIDDEN_DIM_V1 = 128, 4 rows x 32 f32 = 8 ZMM accumulators.
    accumulate_input_major_rows_body_v1::<64, 32>(
        weight_t,
        weights_finite,
        input_dim,
        output_dim,
        init_row,
        input,
        output,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_input_major_rows_avx2_v1(
    weight_t: &[f32],
    weights_finite: bool,
    input_dim: usize,
    output_dim: usize,
    init_row: &[f32],
    input: &[f32],
    output: &mut [f32],
) {
    // 4 rows x 16 f32 = 8 YMM accumulators (fits in 16 YMMs with 0 spills,
    // and 16 f32 = one 64-byte cache line per k).
    accumulate_input_major_rows_body_v1::<16, 16>(
        weight_t,
        weights_finite,
        input_dim,
        output_dim,
        init_row,
        input,
        output,
    );
}

#[inline(always)]
fn accumulate_input_major_rows_body_v1<const TILE_64: usize, const TILE_128: usize>(
    weight_t: &[f32],
    weights_finite: bool,
    input_dim: usize,
    output_dim: usize,
    init_row: &[f32],
    input: &[f32],
    output: &mut [f32],
) {
    match output_dim {
        HIDDEN_DIM_V1 => accumulate_fixed_width_rows_v1::<HIDDEN_DIM_V1, TILE_64>(
            weight_t,
            weights_finite,
            input_dim,
            init_row,
            input,
            output,
        ),
        W_HIDDEN_DIM_V1 => accumulate_fixed_width_rows_v1::<W_HIDDEN_DIM_V1, TILE_128>(
            weight_t,
            weights_finite,
            input_dim,
            init_row,
            input,
            output,
        ),
        _ => {
            for (input_row, output_row) in input
                .chunks_exact(input_dim)
                .zip(output.chunks_exact_mut(output_dim))
            {
                output_row.copy_from_slice(init_row);
                for (&value, weight_row) in input_row.iter().zip(weight_t.chunks_exact(output_dim))
                {
                    for (sum, &weight) in output_row.iter_mut().zip(weight_row) {
                        *sum += value * weight;
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn accumulate_fixed_width_rows_v1<const N: usize, const TILE_C: usize>(
    weight_t: &[f32],
    weights_finite: bool,
    input_dim: usize,
    init_row: &[f32],
    input: &[f32],
    output: &mut [f32],
) {
    let rows = output.len() / N;
    let init_safe_for_zero_skip =
        weights_finite && no_negative_zero_or_nan_v1(init_row) && rounds_to_nearest_v1();
    let mut row = 0;
    while row + 4 <= rows {
        let in_base = row * input_dim;
        let tile_in = &input[in_base..in_base + 4 * input_dim];
        let out_base = row * N;
        let tile_out = &mut output[out_base..out_base + 4 * N];
        match classify_4row_tile_v1(init_safe_for_zero_skip, input_dim, tile_in) {
            Tile4ModeV1::Dense => {
                accumulate_4rows_dense_v1::<N, TILE_C>(
                    weight_t, input_dim, init_row, tile_in, tile_out,
                );
            }
            Tile4ModeV1::CorrelatedSparse => {
                accumulate_4rows_sparse_v1::<N, TILE_C>(
                    weight_t, input_dim, init_row, tile_in, tile_out,
                );
            }
            Tile4ModeV1::DisjointSparse => {
                for r in 0..4 {
                    let input_row = &tile_in[r * input_dim..(r + 1) * input_dim];
                    let output_row = &mut tile_out[r * N..(r + 1) * N];
                    output_row.copy_from_slice(init_row);
                    accumulate_nonzero_inputs_v1::<N>(weight_t, input_row, output_row);
                }
            }
        }
        row += 4;
    }
    while row < rows {
        let input_row = &input[row * input_dim..(row + 1) * input_dim];
        let output_row = &mut output[row * N..(row + 1) * N];
        output_row.copy_from_slice(init_row);
        accumulate_fixed_width_v1::<N>(weight_t, weights_finite, input_row, output_row);
        row += 1;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tile4ModeV1 {
    Dense,
    CorrelatedSparse,
    DisjointSparse,
}

#[inline(always)]
fn classify_4row_tile_v1(
    init_safe_for_zero_skip: bool,
    input_dim: usize,
    tile_in: &[f32],
) -> Tile4ModeV1 {
    if !init_safe_for_zero_skip || input_dim == 0 {
        return Tile4ModeV1::Dense;
    }
    let r0 = &tile_in[0..input_dim];
    let r1 = &tile_in[input_dim..2 * input_dim];
    let r2 = &tile_in[2 * input_dim..3 * input_dim];
    let r3 = &tile_in[3 * input_dim..4 * input_dim];
    let mut not_finite = 0u32;
    let mut nonzero_entries = 0u32;
    let mut union_nonzeros = 0u32;
    for k in 0..input_dim {
        let v0 = r0[k];
        let v1 = r1[k];
        let v2 = r2[k];
        let v3 = r3[k];
        not_finite += u32::from(!v0.is_finite())
            + u32::from(!v1.is_finite())
            + u32::from(!v2.is_finite())
            + u32::from(!v3.is_finite());
        let nz0 = u32::from(v0 != 0.0);
        let nz1 = u32::from(v1 != 0.0);
        let nz2 = u32::from(v2 != 0.0);
        let nz3 = u32::from(v3 != 0.0);
        let sum_nz = nz0 + nz1 + nz2 + nz3;
        nonzero_entries += sum_nz;
        union_nonzeros += u32::from(sum_nz != 0);
    }
    if not_finite != 0 {
        return Tile4ModeV1::Dense;
    }
    // If on average fewer than 2 of the 4 rows are active at each active `k`
    // (disjoint/uncorrelated sparsity), per-row zero-skipping avoids multiplying
    // inactive rows against the shared weight strip.
    if (union_nonzeros as usize) * 2 > nonzero_entries as usize {
        return Tile4ModeV1::DisjointSparse;
    }
    let all_zero_cols = input_dim - union_nonzeros as usize;
    if all_zero_cols * ZERO_INPUT_SHARE_DIVISOR_V1 >= input_dim {
        Tile4ModeV1::CorrelatedSparse
    } else {
        Tile4ModeV1::Dense
    }
}

#[inline(always)]
fn accumulate_4rows_dense_v1<const N: usize, const C: usize>(
    weight_t: &[f32],
    input_dim: usize,
    init_row: &[f32],
    tile_in: &[f32],
    tile_out: &mut [f32],
) {
    let r0 = &tile_in[0..input_dim];
    let r1 = &tile_in[input_dim..2 * input_dim];
    let r2 = &tile_in[2 * input_dim..3 * input_dim];
    let r3 = &tile_in[3 * input_dim..4 * input_dim];
    let mut col = 0;
    while col < N {
        let init_strip: [f32; C] = init_row[col..col + C].try_into().expect("strip width");
        let mut s0 = init_strip;
        let mut s1 = init_strip;
        let mut s2 = init_strip;
        let mut s3 = init_strip;
        for k in 0..input_dim {
            let v0 = r0[k];
            let v1 = r1[k];
            let v2 = r2[k];
            let v3 = r3[k];
            let w: &[f32; C] = weight_t[k * N + col..k * N + col + C]
                .try_into()
                .expect("weight strip");
            for o in 0..C {
                let wk = w[o];
                s0[o] += v0 * wk;
                s1[o] += v1 * wk;
                s2[o] += v2 * wk;
                s3[o] += v3 * wk;
            }
        }
        tile_out[col..col + C].copy_from_slice(&s0);
        tile_out[N + col..N + col + C].copy_from_slice(&s1);
        tile_out[2 * N + col..2 * N + col + C].copy_from_slice(&s2);
        tile_out[3 * N + col..3 * N + col + C].copy_from_slice(&s3);
        col += C;
    }
}

#[inline(always)]
fn accumulate_4rows_sparse_v1<const N: usize, const C: usize>(
    weight_t: &[f32],
    input_dim: usize,
    init_row: &[f32],
    tile_in: &[f32],
    tile_out: &mut [f32],
) {
    let r0 = &tile_in[0..input_dim];
    let r1 = &tile_in[input_dim..2 * input_dim];
    let r2 = &tile_in[2 * input_dim..3 * input_dim];
    let r3 = &tile_in[3 * input_dim..4 * input_dim];
    if N == C {
        let init_strip: [f32; C] = init_row[0..C].try_into().expect("strip width");
        let mut s0 = init_strip;
        let mut s1 = init_strip;
        let mut s2 = init_strip;
        let mut s3 = init_strip;
        for k in 0..input_dim {
            let v0 = r0[k];
            let v1 = r1[k];
            let v2 = r2[k];
            let v3 = r3[k];
            if v0 == 0.0 && v1 == 0.0 && v2 == 0.0 && v3 == 0.0 {
                continue;
            }
            let w: &[f32; C] = weight_t[k * N..k * N + C].try_into().expect("weight strip");
            for o in 0..C {
                let wk = w[o];
                s0[o] += v0 * wk;
                s1[o] += v1 * wk;
                s2[o] += v2 * wk;
                s3[o] += v3 * wk;
            }
        }
        tile_out[0..C].copy_from_slice(&s0);
        tile_out[N..N + C].copy_from_slice(&s1);
        tile_out[2 * N..2 * N + C].copy_from_slice(&s2);
        tile_out[3 * N..3 * N + C].copy_from_slice(&s3);
        return;
    }
    // Scan `tile_in` once per 4-row tile into a compact L1-resident active-k
    // buffer so all output strips run branchlessly over the active columns only.
    for r in 0..4 {
        tile_out[r * N..(r + 1) * N].copy_from_slice(init_row);
    }
    const ACTIVE_CHUNK: usize = 64;
    let mut active = [(0usize, 0.0f32, 0.0f32, 0.0f32, 0.0f32); ACTIVE_CHUNK];
    let mut active_len = 0usize;
    let flush = |active: &[(usize, f32, f32, f32, f32)], tile_out: &mut [f32]| {
        let mut col = 0;
        while col < N {
            let mut s0: [f32; C] = tile_out[col..col + C].try_into().expect("strip width");
            let mut s1: [f32; C] = tile_out[N + col..N + col + C]
                .try_into()
                .expect("strip width");
            let mut s2: [f32; C] = tile_out[2 * N + col..2 * N + col + C]
                .try_into()
                .expect("strip width");
            let mut s3: [f32; C] = tile_out[3 * N + col..3 * N + col + C]
                .try_into()
                .expect("strip width");
            for &(k, v0, v1, v2, v3) in active {
                let w: &[f32; C] = weight_t[k * N + col..k * N + col + C]
                    .try_into()
                    .expect("weight strip");
                for o in 0..C {
                    let wk = w[o];
                    s0[o] += v0 * wk;
                    s1[o] += v1 * wk;
                    s2[o] += v2 * wk;
                    s3[o] += v3 * wk;
                }
            }
            tile_out[col..col + C].copy_from_slice(&s0);
            tile_out[N + col..N + col + C].copy_from_slice(&s1);
            tile_out[2 * N + col..2 * N + col + C].copy_from_slice(&s2);
            tile_out[3 * N + col..3 * N + col + C].copy_from_slice(&s3);
            col += C;
        }
    };
    for k in 0..input_dim {
        let v0 = r0[k];
        let v1 = r1[k];
        let v2 = r2[k];
        let v3 = r3[k];
        if v0 == 0.0 && v1 == 0.0 && v2 == 0.0 && v3 == 0.0 {
            continue;
        }
        active[active_len] = (k, v0, v1, v2, v3);
        active_len += 1;
        if active_len == ACTIVE_CHUNK {
            flush(&active[..active_len], tile_out);
            active_len = 0;
        }
    }
    if active_len > 0 {
        flush(&active[..active_len], tile_out);
    }
}

#[inline(always)]
fn accumulate_input_major_row_body_v1(
    weight_t: &[f32],
    weights_finite: bool,
    input_row: &[f32],
    accumulator: &mut [f32],
) {
    match accumulator.len() {
        HIDDEN_DIM_V1 => accumulate_fixed_width_v1::<HIDDEN_DIM_V1>(
            weight_t,
            weights_finite,
            input_row,
            accumulator,
        ),
        W_HIDDEN_DIM_V1 => accumulate_fixed_width_v1::<W_HIDDEN_DIM_V1>(
            weight_t,
            weights_finite,
            input_row,
            accumulator,
        ),
        output_dim => {
            for (&value, weight_row) in input_row.iter().zip(weight_t.chunks_exact(output_dim)) {
                for (sum, &weight) in accumulator.iter_mut().zip(weight_row) {
                    *sum += value * weight;
                }
            }
        }
    }
}

/// `scorer_first` over `[state_hidden, action_row]` for every action row.
/// The state half of every row is the same, so its partial sums (bias, then
/// the state inputs in order) are computed once and each row continues from
/// a copy with its action inputs, giving the same sums as the full rows.
fn scorer_first_rows_v1(
    scorer_first: &LinearV1,
    state_hidden: &[f32],
    action_hidden: &[f32],
) -> Vec<f32> {
    let state_dim = state_hidden.len();
    let action_dim = scorer_first.input_dim - state_dim;
    let mut state_prefix = scorer_first.bias.clone();
    accumulate_linear_row_v1(scorer_first, state_hidden, 0, &mut state_prefix);
    let rows = action_hidden.len() / action_dim;
    let mut output = vec![0.0; rows * scorer_first.output_dim];
    accumulate_linear_rows_v1(
        scorer_first,
        action_hidden,
        rows,
        state_dim,
        &state_prefix,
        &mut output,
    );
    output
}

/// The original [output, input] loop, kept as the bit-exactness reference.
#[cfg(test)]
fn linear_rows_reference_v1(linear: &LinearV1, input: &[f32], rows: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(rows * linear.output_dim);
    for row in 0..rows {
        let input_row = &input[row * linear.input_dim..(row + 1) * linear.input_dim];
        for output_index in 0..linear.output_dim {
            let weight_row = &linear.weight
                [output_index * linear.input_dim..(output_index + 1) * linear.input_dim];
            let mut value = linear.bias[output_index];
            for input_index in 0..linear.input_dim {
                value += input_row[input_index] * weight_row[input_index];
            }
            output.push(value);
        }
    }
    output
}

fn tanh_in_place_v1(values: &mut [f32], activation_mode: ForwardActivationModeV1) {
    match activation_mode {
        ForwardActivationModeV1::FastSearchTanh => fast_tanh_in_place_v1(values),
        // Four at a time where AVX2 is available, with the scalar's bits.
        ForwardActivationModeV1::KernelDeterministicTanh => {
            deterministic_math_v1::tanh_f32_in_place_v1(values)
        }
        // The platform tanh, eight at a time where proved to give its bits.
        ForwardActivationModeV1::LibmTanh => crate::vector_tanh_v1::libm_tanh_in_place_v1(values),
    }
}

fn fast_tanh_in_place_v1(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was detected at run time just above.
        unsafe { fast_tanh_in_place_avx2_v1(values) };
        return;
    }
    for value in values {
        *value = fast_tanh_f32_v1(*value);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fast_tanh_in_place_avx2_v1(values: &mut [f32]) {
    for value in values {
        *value = fast_tanh_f32_v1(*value);
    }
}

/// Branch-free rational tanh for the search-only forward: odd degree-13
/// numerator over even degree-6 denominator on the input clamped to
/// [-7.905311, 7.905311], and the identity below 4e-4 (the coefficients of
/// Eigen's float tanh). The sampled regression checks absolute error <=5e-7;
/// it does not prove a bound over every finite f32.
#[inline(always)]
pub(crate) fn fast_tanh_f32_v1(x: f32) -> f32 {
    const CLAMP: f32 = 7.905_311;
    const A1: f32 = 4.893_524_6e-3;
    const A3: f32 = 6.372_619_3e-4;
    const A5: f32 = 1.485_722_4e-5;
    const A7: f32 = 5.122_297e-8;
    const A9: f32 = -8.604_672e-11;
    const A11: f32 = 2.000_188e-13;
    const A13: f32 = -2.760_768_5e-16;
    const B0: f32 = 4.893_525e-3;
    const B2: f32 = 2.268_434_6e-3;
    const B4: f32 = 1.185_347_1e-4;
    const B6: f32 = 1.198_258_4e-6;
    let xc = x.clamp(-CLAMP, CLAMP);
    let x2 = xc * xc;
    let mut p = x2 * A13 + A11;
    p = p * x2 + A9;
    p = p * x2 + A7;
    p = p * x2 + A5;
    p = p * x2 + A3;
    p = p * x2 + A1;
    p *= xc;
    let mut q = x2 * B6 + B4;
    q = q * x2 + B2;
    q = q * x2 + B0;
    let r = p / q;
    if x.abs() < 4e-4 {
        x
    } else {
        r
    }
}

fn add_indexed_rows_v1(destination: &mut [f32], source: &[f32], indices: &[i64]) {
    debug_assert_eq!(source.len(), indices.len() * HIDDEN_DIM_V1);
    for (source_row, destination_index) in indices.iter().copied().enumerate() {
        let destination_row = destination_index as usize;
        let source_begin = source_row * HIDDEN_DIM_V1;
        let destination_begin = destination_row * HIDDEN_DIM_V1;
        for column in 0..HIDDEN_DIM_V1 {
            destination[destination_begin + column] += source[source_begin + column];
        }
    }
}

fn exact_len(
    field: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), NativePolicyValueErrorV1> {
    if actual != expected {
        return Err(NativePolicyValueErrorV1::ShapeMismatch {
            field,
            expected,
            actual,
        });
    }
    Ok(())
}

fn checked_product(
    left: usize,
    right: usize,
    field: &'static str,
) -> Result<usize, NativePolicyValueErrorV1> {
    left.checked_mul(right)
        .ok_or(NativePolicyValueErrorV1::SizeOverflow(field))
}

fn finite_slice(field: &'static str, values: &[f32]) -> Result<(), NativePolicyValueErrorV1> {
    for (position, value) in values.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(NativePolicyValueErrorV1::NonFinite { field, position });
        }
    }
    Ok(())
}

fn validate_indices(
    field: &'static str,
    values: &[i64],
    upper_exclusive: usize,
) -> Result<(), NativePolicyValueErrorV1> {
    for (position, value) in values.iter().copied().enumerate() {
        if value < 0 || usize::try_from(value).map_or(true, |index| index >= upper_exclusive) {
            return Err(NativePolicyValueErrorV1::IndexOutOfRange {
                field,
                position,
                value,
                upper_exclusive,
            });
        }
    }
    Ok(())
}

const RUNNER_FIXED_RANK2_BITS_V1: [u32; 31] = [
    0xbd99_999a,
    0xbd8f_5c29,
    0xbd85_1eb8,
    0xbd75_c28f,
    0xbd61_47ae,
    0xbd4c_cccd,
    0xbd38_51ec,
    0xbd23_d70a,
    0xbd0f_5c29,
    0xbcf5_c28f,
    0xbccc_cccd,
    0xbca3_d70a,
    0xbc75_c28f,
    0xbc23_d70a,
    0xbba3_d70a,
    0x0000_0000,
    0x3ba3_d70a,
    0x3c23_d70a,
    0x3c75_c28f,
    0x3ca3_d70a,
    0x3ccc_cccd,
    0x3cf5_c28f,
    0x3d0f_5c29,
    0x3d23_d70a,
    0x3d38_51ec,
    0x3d4c_cccd,
    0x3d61_47ae,
    0x3d75_c28f,
    0x3d85_1eb8,
    0x3d8f_5c29,
    0x3d99_999a,
];

const RUNNER_FIXED_RANK1_64_BITS_V1: [u32; 64] = [
    0xbd4c_cccd,
    0xbd46_4c65,
    0xbd3f_cbfd,
    0xbd39_4b95,
    0xbd32_cb2d,
    0xbd2c_4ac5,
    0xbd25_ca5d,
    0xbd1f_49f5,
    0xbd18_c98d,
    0xbd12_4925,
    0xbd0b_c8bc,
    0xbd05_4854,
    0xbcfd_8fd9,
    0xbcf0_8f09,
    0xbce3_8e39,
    0xbcd6_8d69,
    0xbcc9_8c99,
    0xbcbc_8bc9,
    0xbcaf_8af9,
    0xbca2_8a29,
    0xbc95_8958,
    0xbc88_8888,
    0xbc77_0f70,
    0xbc5d_0dd0,
    0xbc43_0c30,
    0xbc29_0a90,
    0xbc0f_08f0,
    0xbbea_0ea0,
    0xbbb6_0b60,
    0xbb82_0820,
    0xbb1c_09c0,
    0xba50_0d00,
    0x3a50_0d00,
    0x3b1c_09c0,
    0x3b82_0820,
    0x3bb6_0b60,
    0x3bea_0ea0,
    0x3c0f_08f0,
    0x3c29_0a90,
    0x3c43_0c30,
    0x3c5d_0dd0,
    0x3c77_0f70,
    0x3c88_8888,
    0x3c95_8958,
    0x3ca2_8a29,
    0x3caf_8af9,
    0x3cbc_8bc9,
    0x3cc9_8c99,
    0x3cd6_8d69,
    0x3ce3_8e39,
    0x3cf0_8f09,
    0x3cfd_8fd9,
    0x3d05_4854,
    0x3d0b_c8bc,
    0x3d12_4925,
    0x3d18_c98d,
    0x3d1f_49f5,
    0x3d25_ca5d,
    0x3d2c_4ac5,
    0x3d32_cb2d,
    0x3d39_4b95,
    0x3d3f_cbfd,
    0x3d46_4c65,
    0x3d4c_cccd,
];

fn runner_fixed_rank2_v1(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| f32::from_bits(RUNNER_FIXED_RANK2_BITS_V1[index % 31]))
        .collect()
}

fn runner_fixed_rank1_v1(count: usize) -> Vec<f32> {
    match count {
        1 => vec![f32::from_bits(RUNNER_FIXED_RANK1_64_BITS_V1[0])],
        HIDDEN_DIM_V1 => RUNNER_FIXED_RANK1_64_BITS_V1
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect(),
        _ => unreachable!("frozen model has only rank-one lengths 1 and 64"),
    }
}

// =============================================================================
// Capacity-experiment wide-net fork (Stage 3 contract): kernel-policy-value-net-8w128.
//
// Hidden 64 -> 128, card embedding 16 -> 32; every other dimension (state,
// object, edge, action, action-ref, group, card vocab) is shared with the
// frozen contract above and UNCHANGED. This block is purely additive: it does
// not edit a single byte of the frozen constants, structs, or methods above
// this marker. Diagnostic, non-evidence (see CAPACITY-EXPERIMENT-CONTRACT-DRAFT.md).
// =============================================================================

pub(crate) const W_MODEL_ARCHITECTURE_VERSION_V1: &str = "kernel-policy-value-net-8w128";
pub(crate) const W_MODEL_CONFIG_FINGERPRINT_V1: &str =
    "b34c87f46e7709d8b03ee21710d7f0345ff0fcf49ec3d09cf25b94cfe71bf1c6";
pub(crate) const W_HIDDEN_DIM_V1: usize = 128;
pub(crate) const W_CARD_EMBEDDING_DIM_V1: usize = 32;
pub(crate) const W_PARAMETER_COUNT_V1: usize = 2_750_754;
pub(crate) const W_ARCHITECTURE_LABEL_V1: &str = "WIDE-DIAGNOSTIC-NON-EVIDENCE";

const W_OBJECT_ENCODER_INPUT_V1: usize = OBJECT_FEATURE_DIM_V1 + W_CARD_EMBEDDING_DIM_V1;
const W_EDGE_ENCODER_INPUT_V1: usize = EDGE_FEATURE_DIM_V1 + W_HIDDEN_DIM_V1 * 2;
const W_NODE_UPDATE_INPUT_V1: usize = W_HIDDEN_DIM_V1 * 2;
const W_POOLED_OBJECT_DIM_V1: usize = W_HIDDEN_DIM_V1 * OBJECT_GROUP_COUNT_V1;
const W_STATE_ENCODER_INPUT_V1: usize = STATE_DIM_V1 + W_POOLED_OBJECT_DIM_V1;
const W_ACTION_REF_ENCODER_INPUT_V1: usize = ACTION_REF_FEATURE_DIM_V1 + W_HIDDEN_DIM_V1;
const W_ACTION_ENCODER_INPUT_V1: usize = ACTION_FEATURE_DIM_V1 + W_HIDDEN_DIM_V1;
const W_SCORER_INPUT_V1: usize = W_HIDDEN_DIM_V1 * 2;

impl NativePolicyValueModelConfigV1 {
    /// Wide-net sibling of [`Self::contract_v1`]. New constructor path; the
    /// frozen `contract_v1` is untouched.
    pub(crate) const fn contract_wide_v1() -> Self {
        Self {
            schema_version: MODEL_CONFIG_SCHEMA_VERSION_V1,
            model_architecture_version: W_MODEL_ARCHITECTURE_VERSION_V1,
            feature_schema_version: FEATURE_SCHEMA_VERSION_V1,
            feature_registry_version: FEATURE_REGISTRY_VERSION_V1,
            feature_contract_digest: FEATURE_CONTRACT_DIGEST_V1,
            feature_encoding_digest: FEATURE_ENCODING_DIGEST_V1,
            card_vocab_size: CARD_VOCAB_SIZE_V1,
            card_embedding_dim: W_CARD_EMBEDDING_DIM_V1,
            hidden_dim: W_HIDDEN_DIM_V1,
            state_dim: STATE_DIM_V1,
            object_feature_dim: OBJECT_FEATURE_DIM_V1,
            edge_feature_dim: EDGE_FEATURE_DIM_V1,
            action_feature_dim: ACTION_FEATURE_DIM_V1,
            object_group_count: OBJECT_GROUP_COUNT_V1,
            action_ref_feature_dim: ACTION_REF_FEATURE_DIM_V1,
        }
    }

    /// Wide-net sibling of [`Self::validate`]. The frozen `validate` is untouched.
    pub(crate) fn validate_wide_v1(self) -> Result<(), NativePolicyValueErrorV1> {
        let expected = Self::contract_wide_v1();
        macro_rules! exact {
            ($field:ident) => {
                if self.$field != expected.$field {
                    return Err(NativePolicyValueErrorV1::ModelConfigMismatch(stringify!(
                        $field
                    )));
                }
            };
        }
        exact!(schema_version);
        exact!(model_architecture_version);
        exact!(feature_schema_version);
        exact!(feature_registry_version);
        exact!(feature_contract_digest);
        exact!(feature_encoding_digest);
        exact!(card_vocab_size);
        exact!(card_embedding_dim);
        exact!(hidden_dim);
        exact!(state_dim);
        exact!(object_feature_dim);
        exact!(edge_feature_dim);
        exact!(action_feature_dim);
        exact!(object_group_count);
        exact!(action_ref_feature_dim);
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct TwoLayerTanhWideV1 {
    first: LinearV1,
    second: LinearV1,
}

impl TwoLayerTanhWideV1 {
    fn runner_fixed_wide_v1(input_dim: usize) -> Self {
        Self {
            first: LinearV1::runner_fixed_wide_v1(input_dim, W_HIDDEN_DIM_V1),
            second: LinearV1::runner_fixed_wide_v1(W_HIDDEN_DIM_V1, W_HIDDEN_DIM_V1),
        }
    }
}

/// Wide-net (`kernel-policy-value-net-8w128`) sibling of
/// [`NativePolicyValueNetV1`]. A fully independent type: it shares the
/// dimension-erased [`LinearV1`] plumbing and the frozen
/// [`NativeEncodedDecisionViewV1::validate`] (which is already config-generic
/// and does not reference hidden_dim/card_embedding_dim), but does not alias
/// or mutate any frozen struct, method, or constant.
#[derive(Clone, Debug)]
pub(crate) struct NativePolicyValueNetWideV1 {
    config: NativePolicyValueModelConfigV1,
    card_embedding: Vec<f32>,
    object_encoder: TwoLayerTanhWideV1,
    edge_encoder: TwoLayerTanhWideV1,
    node_update: TwoLayerTanhWideV1,
    state_encoder: TwoLayerTanhWideV1,
    action_ref_encoder: TwoLayerTanhWideV1,
    action_encoder: TwoLayerTanhWideV1,
    scorer_first: LinearV1,
    scorer_second: LinearV1,
    value_first: LinearV1,
    value_second: LinearV1,
}

impl NativePolicyValueNetWideV1 {
    pub(crate) fn runner_fixed_wide_v1(
        config: NativePolicyValueModelConfigV1,
    ) -> Result<Self, NativePolicyValueErrorV1> {
        config.validate_wide_v1()?;
        let mut card_embedding = runner_fixed_rank2_v1(checked_product(
            config.card_vocab_size,
            config.card_embedding_dim,
            "card_embedding",
        )?);
        card_embedding[..config.card_embedding_dim].fill(0.0);
        let model = Self {
            config,
            card_embedding,
            object_encoder: TwoLayerTanhWideV1::runner_fixed_wide_v1(W_OBJECT_ENCODER_INPUT_V1),
            edge_encoder: TwoLayerTanhWideV1::runner_fixed_wide_v1(W_EDGE_ENCODER_INPUT_V1),
            node_update: TwoLayerTanhWideV1::runner_fixed_wide_v1(W_NODE_UPDATE_INPUT_V1),
            state_encoder: TwoLayerTanhWideV1::runner_fixed_wide_v1(W_STATE_ENCODER_INPUT_V1),
            action_ref_encoder: TwoLayerTanhWideV1::runner_fixed_wide_v1(
                W_ACTION_REF_ENCODER_INPUT_V1,
            ),
            action_encoder: TwoLayerTanhWideV1::runner_fixed_wide_v1(W_ACTION_ENCODER_INPUT_V1),
            scorer_first: LinearV1::runner_fixed_wide_v1(W_SCORER_INPUT_V1, W_HIDDEN_DIM_V1),
            scorer_second: LinearV1::runner_fixed_wide_v1(W_HIDDEN_DIM_V1, 1),
            value_first: LinearV1::runner_fixed_wide_v1(W_HIDDEN_DIM_V1, W_HIDDEN_DIM_V1),
            value_second: LinearV1::runner_fixed_wide_v1(W_HIDDEN_DIM_V1, 1),
        };
        model.validate_parameters_wide_v1()?;
        if model.parameter_count_wide_v1() != W_PARAMETER_COUNT_V1 {
            return Err(NativePolicyValueErrorV1::ParameterInvariant(
                "parameter_count",
            ));
        }
        Ok(model)
    }

    pub(crate) fn config_wide_v1(&self) -> NativePolicyValueModelConfigV1 {
        self.config
    }

    pub(crate) fn forward_wide_v1(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        let counts = encoded.validate(self.config)?;
        self.forward_wide_validated_rows_v1(encoded, counts)
    }

    /// Wide sibling of [`NativePolicyValueNetV1::feature_transfer_config_v3`]:
    /// the V3 input contract over the wide parameters (config only).
    pub(crate) fn feature_transfer_config_v3_wide_v1(&self) -> NativePolicyValueModelConfigV1 {
        use crate::native_flat_tensorizer_v3::*;
        NativePolicyValueModelConfigV1 {
            feature_schema_version: FEATURE_SCHEMA_VERSION_V3,
            feature_registry_version: FEATURE_REGISTRY_VERSION_V3,
            feature_contract_digest: FEATURE_CONTRACT_DIGEST_V3,
            feature_encoding_digest: FEATURE_ENCODING_DIGEST_V3,
            ..self.config
        }
    }

    /// Wide sibling of [`NativePolicyValueNetV1::feature_transfer_config_v4`].
    pub(crate) fn feature_transfer_config_v4_wide_v1(&self) -> NativePolicyValueModelConfigV1 {
        use crate::native_flat_tensorizer_v4::*;
        NativePolicyValueModelConfigV1 {
            feature_schema_version: FEATURE_SCHEMA_VERSION_V4,
            feature_registry_version: FEATURE_REGISTRY_VERSION_V4,
            feature_contract_digest: FEATURE_CONTRACT_DIGEST_V4,
            feature_encoding_digest: FEATURE_ENCODING_DIGEST_V4,
            ..self.config
        }
    }

    /// The wide forward under the V3 input contract: the rows of
    /// [`Self::forward_wide_v1`] (libm tanh), validated against
    /// [`Self::feature_transfer_config_v3_wide_v1`].
    pub(crate) fn forward_feature_transfer_v3_wide_v1(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        let counts = encoded.validate(self.feature_transfer_config_v3_wide_v1())?;
        self.forward_wide_validated_rows_v1(encoded, counts)
    }

    /// V4 sibling of [`Self::forward_feature_transfer_v3_wide_v1`].
    pub(crate) fn forward_feature_transfer_v4_wide_v1(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        let counts = encoded.validate(self.feature_transfer_config_v4_wide_v1())?;
        self.forward_wide_validated_rows_v1(encoded, counts)
    }

    /// The wide rows after input validation; the wide forward goldens pin
    /// their bits through [`Self::forward_wide_v1`].
    fn forward_wide_validated_rows_v1(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
        counts: ValidatedCountsV1,
    ) -> Result<NativePolicyValueOutputV1, NativePolicyValueErrorV1> {
        let mut object_input = Vec::with_capacity(counts.object_count * W_OBJECT_ENCODER_INPUT_V1);
        for object in 0..counts.object_count {
            let features_begin = object * OBJECT_FEATURE_DIM_V1;
            object_input.extend_from_slice(
                &encoded.object_features[features_begin..features_begin + OBJECT_FEATURE_DIM_V1],
            );
            let token = encoded.object_card_ids[object] as usize;
            let embedding_begin = token * W_CARD_EMBEDDING_DIM_V1;
            object_input.extend_from_slice(
                &self.card_embedding[embedding_begin..embedding_begin + W_CARD_EMBEDDING_DIM_V1],
            );
        }
        let object_base_hidden = apply_two_layer_tanh_rows_wide_v1(
            &self.object_encoder,
            &object_input,
            counts.object_count,
        );

        let mut edge_pooled = vec![0.0; counts.object_count * W_HIDDEN_DIM_V1];
        if counts.edge_count > 0 {
            let mut edge_input = Vec::with_capacity(counts.edge_count * W_EDGE_ENCODER_INPUT_V1);
            for edge in 0..counts.edge_count {
                let feature_begin = edge * EDGE_FEATURE_DIM_V1;
                edge_input.extend_from_slice(
                    &encoded.edge_features[feature_begin..feature_begin + EDGE_FEATURE_DIM_V1],
                );
                let source = encoded.edge_source_indices[edge] as usize;
                let source_begin = source * W_HIDDEN_DIM_V1;
                edge_input.extend_from_slice(
                    &object_base_hidden[source_begin..source_begin + W_HIDDEN_DIM_V1],
                );
                let target = encoded.edge_target_indices[edge] as usize;
                let target_begin = target * W_HIDDEN_DIM_V1;
                edge_input.extend_from_slice(
                    &object_base_hidden[target_begin..target_begin + W_HIDDEN_DIM_V1],
                );
            }
            let edge_hidden = apply_two_layer_tanh_rows_wide_v1(
                &self.edge_encoder,
                &edge_input,
                counts.edge_count,
            );
            add_indexed_rows_wide_v1(&mut edge_pooled, &edge_hidden, encoded.edge_source_indices);
            add_indexed_rows_wide_v1(&mut edge_pooled, &edge_hidden, encoded.edge_target_indices);
        }

        let mut node_update_input =
            Vec::with_capacity(counts.object_count * W_NODE_UPDATE_INPUT_V1);
        for object in 0..counts.object_count {
            let begin = object * W_HIDDEN_DIM_V1;
            node_update_input
                .extend_from_slice(&object_base_hidden[begin..begin + W_HIDDEN_DIM_V1]);
            node_update_input.extend_from_slice(&edge_pooled[begin..begin + W_HIDDEN_DIM_V1]);
        }
        let object_hidden = apply_two_layer_tanh_rows_wide_v1(
            &self.node_update,
            &node_update_input,
            counts.object_count,
        );

        let mut pooled_objects = vec![0.0; W_POOLED_OBJECT_DIM_V1];
        add_indexed_rows_wide_v1(&mut pooled_objects, &object_hidden, encoded.object_groups);
        let mut state_input = Vec::with_capacity(W_STATE_ENCODER_INPUT_V1);
        state_input.extend_from_slice(encoded.state);
        state_input.extend_from_slice(&pooled_objects);
        let state_hidden = apply_two_layer_tanh_rows_wide_v1(&self.state_encoder, &state_input, 1);

        let mut action_ref_pooled = vec![0.0; counts.action_count * W_HIDDEN_DIM_V1];
        if counts.action_ref_count > 0 {
            let mut action_ref_input =
                Vec::with_capacity(counts.action_ref_count * W_ACTION_REF_ENCODER_INPUT_V1);
            for action_ref in 0..counts.action_ref_count {
                let feature_begin = action_ref * ACTION_REF_FEATURE_DIM_V1;
                action_ref_input.extend_from_slice(
                    &encoded.action_ref_features
                        [feature_begin..feature_begin + ACTION_REF_FEATURE_DIM_V1],
                );
                let node = encoded.action_ref_node_indices[action_ref] as usize;
                let node_begin = node * W_HIDDEN_DIM_V1;
                action_ref_input
                    .extend_from_slice(&object_hidden[node_begin..node_begin + W_HIDDEN_DIM_V1]);
            }
            let action_ref_hidden = apply_two_layer_tanh_rows_wide_v1(
                &self.action_ref_encoder,
                &action_ref_input,
                counts.action_ref_count,
            );
            add_indexed_rows_wide_v1(
                &mut action_ref_pooled,
                &action_ref_hidden,
                encoded.action_ref_action_indices,
            );
        }

        let mut action_input = Vec::with_capacity(counts.action_count * W_ACTION_ENCODER_INPUT_V1);
        for action in 0..counts.action_count {
            let feature_begin = action * ACTION_FEATURE_DIM_V1;
            action_input.extend_from_slice(
                &encoded.action_features[feature_begin..feature_begin + ACTION_FEATURE_DIM_V1],
            );
            let pooled_begin = action * W_HIDDEN_DIM_V1;
            action_input.extend_from_slice(
                &action_ref_pooled[pooled_begin..pooled_begin + W_HIDDEN_DIM_V1],
            );
        }
        let action_hidden = apply_two_layer_tanh_rows_wide_v1(
            &self.action_encoder,
            &action_input,
            counts.action_count,
        );

        let mut scorer_hidden =
            scorer_first_rows_v1(&self.scorer_first, &state_hidden, &action_hidden);
        tanh_in_place_v1(&mut scorer_hidden, ForwardActivationModeV1::LibmTanh);
        let logits = linear_rows_v1(&self.scorer_second, &scorer_hidden, counts.action_count);

        let mut value_hidden = linear_rows_v1(&self.value_first, &state_hidden, 1);
        tanh_in_place_v1(&mut value_hidden, ForwardActivationModeV1::LibmTanh);
        let value = linear_rows_v1(&self.value_second, &value_hidden, 1)[0];

        for (position, output) in logits.iter().copied().enumerate() {
            if !output.is_finite() {
                return Err(NativePolicyValueErrorV1::NonFiniteOutput {
                    field: "logits",
                    position,
                });
            }
        }
        if !value.is_finite() {
            return Err(NativePolicyValueErrorV1::NonFiniteOutput {
                field: "value",
                position: 0,
            });
        }
        Ok(NativePolicyValueOutputV1 { logits, value })
    }

    /// Transactional caller-owned output adapter, mirroring
    /// [`NativePolicyValueNetV1::forward_into_v1`].
    pub(crate) fn forward_into_wide_v1(
        &self,
        encoded: NativeEncodedDecisionViewV1<'_>,
        logits_output: &mut Vec<f32>,
        value_output: &mut f32,
    ) -> Result<(), NativePolicyValueErrorV1> {
        let output = self.forward_wide_v1(encoded)?;
        *logits_output = output.logits;
        *value_output = output.value;
        Ok(())
    }

    /// The `f32` values a clone of this wide net holds: every parameter and
    /// each linear layer's transposed weight.
    pub(crate) fn owned_f32_len_v1(&self) -> usize {
        let linear =
            |layer: &LinearV1| layer.weight.len() + layer.bias.len() + layer.weight_t.len();
        let two = |layers: &TwoLayerTanhWideV1| linear(&layers.first) + linear(&layers.second);
        self.card_embedding.len()
            + two(&self.object_encoder)
            + two(&self.edge_encoder)
            + two(&self.node_update)
            + two(&self.state_encoder)
            + two(&self.action_ref_encoder)
            + two(&self.action_encoder)
            + linear(&self.scorer_first)
            + linear(&self.scorer_second)
            + linear(&self.value_first)
            + linear(&self.value_second)
    }

    pub(crate) fn parameter_count_wide_v1(&self) -> usize {
        let mut count = 0usize;
        self.visit_parameters_wide_v1(|_, _, values| count += values.len());
        count
    }

    pub(crate) fn parameter_manifest_sha256_raw_wide_v1(&self) -> [u8; 32] {
        let mut digest = Sha256::new();
        self.visit_parameters_wide_v1(|name, shape, values| {
            let name_bytes = name.as_bytes();
            digest.update((name_bytes.len() as u32).to_be_bytes());
            digest.update(name_bytes);
            digest.update((shape.len() as u32).to_be_bytes());
            for dimension in shape {
                digest.update((*dimension as u64).to_be_bytes());
            }
            digest.update((values.len() as u64).to_be_bytes());
            sha256_update_f32_le_v1(&mut digest, values);
        });
        digest.finalize().into()
    }

    pub(crate) fn parameter_manifest_sha256_wide_v1(&self) -> String {
        self.parameter_manifest_sha256_raw_wide_v1()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    pub(crate) fn parameter_snapshot_wide_v1(&self) -> Vec<NativeNamedParameterV1> {
        let mut parameters = Vec::new();
        self.visit_parameters_wide_v1(|name, shape, values| {
            parameters.push(NativeNamedParameterV1 {
                name,
                shape: shape.to_vec(),
                values: values.to_vec(),
            });
        });
        parameters
    }

    /// Replaces all named parameters as one transaction, mirroring
    /// [`NativePolicyValueNetV1::replace_parameter_snapshot_v1`].
    pub(crate) fn replace_parameter_snapshot_wide_v1(
        &mut self,
        replacement: &[NativeNamedParameterV1],
    ) -> Result<(), NativePolicyValueErrorV1> {
        let expected = self.parameter_snapshot_wide_v1();
        if replacement.len() != expected.len()
            || replacement.iter().zip(&expected).any(|(actual, expected)| {
                actual.name != expected.name
                    || actual.shape != expected.shape
                    || actual.values.len() != expected.values.len()
                    || !all_finite_v1(&actual.values)
            })
        {
            return Err(NativePolicyValueErrorV1::ParameterInvariant(
                "replacement_manifest",
            ));
        }

        let mut candidate = self.clone();
        let mut position = 0usize;
        candidate.visit_parameters_mut_wide_v1(|name, shape, values| {
            let source = &replacement[position];
            debug_assert_eq!(source.name, name);
            debug_assert_eq!(source.shape, shape);
            values.copy_from_slice(&source.values);
            position += 1;
        });
        candidate.validate_parameters_wide_v1()?;
        if candidate.parameter_count_wide_v1() != W_PARAMETER_COUNT_V1 {
            return Err(NativePolicyValueErrorV1::ParameterInvariant(
                "parameter_count",
            ));
        }
        *self = candidate;
        Ok(())
    }

    pub(crate) fn validate_parameters_wide_v1(&self) -> Result<(), NativePolicyValueErrorV1> {
        let expected_embedding = checked_product(
            self.config.card_vocab_size,
            self.config.card_embedding_dim,
            "card_embedding",
        )?;
        if self.card_embedding.len() != expected_embedding
            || !all_finite_v1(&self.card_embedding)
            || self.card_embedding[..self.config.card_embedding_dim]
                .iter()
                .any(|value| value.to_bits() != 0)
        {
            return Err(NativePolicyValueErrorV1::ParameterInvariant(
                "card_embedding.weight",
            ));
        }
        self.object_encoder.first.validate("object_encoder.0")?;
        self.object_encoder.second.validate("object_encoder.2")?;
        self.edge_encoder.first.validate("edge_encoder.0")?;
        self.edge_encoder.second.validate("edge_encoder.2")?;
        self.node_update.first.validate("node_update.0")?;
        self.node_update.second.validate("node_update.2")?;
        self.state_encoder.first.validate("state_encoder.0")?;
        self.state_encoder.second.validate("state_encoder.2")?;
        self.action_ref_encoder
            .first
            .validate("action_ref_encoder.0")?;
        self.action_ref_encoder
            .second
            .validate("action_ref_encoder.2")?;
        self.action_encoder.first.validate("action_encoder.0")?;
        self.action_encoder.second.validate("action_encoder.2")?;
        self.scorer_first.validate("scorer.0")?;
        self.scorer_second.validate("scorer.2")?;
        self.value_first.validate("value_head.0")?;
        self.value_second.validate("value_head.2")?;
        Ok(())
    }

    pub(crate) fn visit_parameters_wide_v1<'a>(
        &'a self,
        mut visitor: impl FnMut(&'static str, &[usize], &'a [f32]),
    ) {
        visitor(
            "card_embedding.weight",
            &[CARD_VOCAB_SIZE_V1, W_CARD_EMBEDDING_DIM_V1],
            &self.card_embedding,
        );
        visit_linear_v1(&mut visitor, "object_encoder.0", &self.object_encoder.first);
        visit_linear_v1(
            &mut visitor,
            "object_encoder.2",
            &self.object_encoder.second,
        );
        visit_linear_v1(&mut visitor, "edge_encoder.0", &self.edge_encoder.first);
        visit_linear_v1(&mut visitor, "edge_encoder.2", &self.edge_encoder.second);
        visit_linear_v1(&mut visitor, "node_update.0", &self.node_update.first);
        visit_linear_v1(&mut visitor, "node_update.2", &self.node_update.second);
        visit_linear_v1(&mut visitor, "state_encoder.0", &self.state_encoder.first);
        visit_linear_v1(&mut visitor, "state_encoder.2", &self.state_encoder.second);
        visit_linear_v1(
            &mut visitor,
            "action_ref_encoder.0",
            &self.action_ref_encoder.first,
        );
        visit_linear_v1(
            &mut visitor,
            "action_ref_encoder.2",
            &self.action_ref_encoder.second,
        );
        visit_linear_v1(&mut visitor, "action_encoder.0", &self.action_encoder.first);
        visit_linear_v1(
            &mut visitor,
            "action_encoder.2",
            &self.action_encoder.second,
        );
        visit_linear_v1(&mut visitor, "scorer.0", &self.scorer_first);
        visit_linear_v1(&mut visitor, "scorer.2", &self.scorer_second);
        visit_linear_v1(&mut visitor, "value_head.0", &self.value_first);
        visit_linear_v1(&mut visitor, "value_head.2", &self.value_second);
    }

    fn visit_parameters_mut_wide_v1(
        &mut self,
        mut visitor: impl FnMut(&'static str, &[usize], &mut [f32]),
    ) {
        visitor(
            "card_embedding.weight",
            &[CARD_VOCAB_SIZE_V1, W_CARD_EMBEDDING_DIM_V1],
            &mut self.card_embedding,
        );
        visit_linear_mut_v1(
            &mut visitor,
            "object_encoder.0",
            &mut self.object_encoder.first,
        );
        visit_linear_mut_v1(
            &mut visitor,
            "object_encoder.2",
            &mut self.object_encoder.second,
        );
        visit_linear_mut_v1(&mut visitor, "edge_encoder.0", &mut self.edge_encoder.first);
        visit_linear_mut_v1(
            &mut visitor,
            "edge_encoder.2",
            &mut self.edge_encoder.second,
        );
        visit_linear_mut_v1(&mut visitor, "node_update.0", &mut self.node_update.first);
        visit_linear_mut_v1(&mut visitor, "node_update.2", &mut self.node_update.second);
        visit_linear_mut_v1(
            &mut visitor,
            "state_encoder.0",
            &mut self.state_encoder.first,
        );
        visit_linear_mut_v1(
            &mut visitor,
            "state_encoder.2",
            &mut self.state_encoder.second,
        );
        visit_linear_mut_v1(
            &mut visitor,
            "action_ref_encoder.0",
            &mut self.action_ref_encoder.first,
        );
        visit_linear_mut_v1(
            &mut visitor,
            "action_ref_encoder.2",
            &mut self.action_ref_encoder.second,
        );
        visit_linear_mut_v1(
            &mut visitor,
            "action_encoder.0",
            &mut self.action_encoder.first,
        );
        visit_linear_mut_v1(
            &mut visitor,
            "action_encoder.2",
            &mut self.action_encoder.second,
        );
        visit_linear_mut_v1(&mut visitor, "scorer.0", &mut self.scorer_first);
        visit_linear_mut_v1(&mut visitor, "scorer.2", &mut self.scorer_second);
        visit_linear_mut_v1(&mut visitor, "value_head.0", &mut self.value_first);
        visit_linear_mut_v1(&mut visitor, "value_head.2", &mut self.value_second);
    }
}

fn apply_two_layer_tanh_rows_wide_v1(
    encoder: &TwoLayerTanhWideV1,
    input: &[f32],
    rows: usize,
) -> Vec<f32> {
    let mut hidden = linear_rows_v1(&encoder.first, input, rows);
    tanh_in_place_v1(&mut hidden, ForwardActivationModeV1::LibmTanh);
    let mut output = linear_rows_v1(&encoder.second, &hidden, rows);
    tanh_in_place_v1(&mut output, ForwardActivationModeV1::LibmTanh);
    output
}

fn add_indexed_rows_wide_v1(destination: &mut [f32], source: &[f32], indices: &[i64]) {
    debug_assert_eq!(source.len(), indices.len() * W_HIDDEN_DIM_V1);
    for (source_row, destination_index) in indices.iter().copied().enumerate() {
        let destination_row = destination_index as usize;
        let source_begin = source_row * W_HIDDEN_DIM_V1;
        let destination_begin = destination_row * W_HIDDEN_DIM_V1;
        for column in 0..W_HIDDEN_DIM_V1 {
            destination[destination_begin + column] += source[source_begin + column];
        }
    }
}

const W_RUNNER_FIXED_RANK1_128_BITS_V1: [u32; 128] = [
    0xbd4c_cccd,
    0xbd49_9326,
    0xbd46_5980,
    0xbd43_1fda,
    0xbd3f_e633,
    0xbd3c_ac8c,
    0xbd39_72e6,
    0xbd36_3940,
    0xbd32_ff99,
    0xbd2f_c5f2,
    0xbd2c_8c4c,
    0xbd29_52a6,
    0xbd26_18ff,
    0xbd22_df58,
    0xbd1f_a5b2,
    0xbd1c_6c0c,
    0xbd19_3265,
    0xbd15_f8be,
    0xbd12_bf18,
    0xbd0f_8572,
    0xbd0c_4bcb,
    0xbd09_1224,
    0xbd05_d87e,
    0xbd02_9ed8,
    0xbcfe_ca62,
    0xbcf8_5715,
    0xbcf1_e3c8,
    0xbceb_707b,
    0xbce4_fd2e,
    0xbcde_89e1,
    0xbcd8_1694,
    0xbcd1_a347,
    0xbccb_2ffa,
    0xbcc4_bcad,
    0xbcbe_4960,
    0xbcb7_d613,
    0xbcb1_62c6,
    0xbcaa_ef79,
    0xbca4_7c2c,
    0xbc9e_08df,
    0xbc97_9592,
    0xbc91_2246,
    0xbc8a_aef8,
    0xbc84_3baa,
    0xbc7b_90bc,
    0xbc6e_aa24,
    0xbc61_c388,
    0xbc54_dcec,
    0xbc47_f654,
    0xbc3b_0fbc,
    0xbc2e_2920,
    0xbc21_4284,
    0xbc14_5bec,
    0xbc07_7554,
    0xbbf5_1d70,
    0xbbdb_5038,
    0xbbc1_8308,
    0xbba7_b5d8,
    0xbb8d_e8a0,
    0xbb68_36d0,
    0xbb34_9c70,
    0xbb01_0210,
    0xba9a_cf40,
    0xb9ce_6980,
    0x39ce_6980,
    0x3a9a_cf40,
    0x3b01_0210,
    0x3b34_9c70,
    0x3b68_36d0,
    0x3b8d_e8a0,
    0x3ba7_b5d8,
    0x3bc1_8308,
    0x3bdb_5038,
    0x3bf5_1d70,
    0x3c07_7554,
    0x3c14_5bec,
    0x3c21_4284,
    0x3c2e_2920,
    0x3c3b_0fbc,
    0x3c47_f654,
    0x3c54_dcec,
    0x3c61_c388,
    0x3c6e_aa24,
    0x3c7b_90bc,
    0x3c84_3baa,
    0x3c8a_aef8,
    0x3c91_2246,
    0x3c97_9592,
    0x3c9e_08df,
    0x3ca4_7c2c,
    0x3caa_ef79,
    0x3cb1_62c6,
    0x3cb7_d613,
    0x3cbe_4960,
    0x3cc4_bcad,
    0x3ccb_2ffa,
    0x3cd1_a347,
    0x3cd8_1694,
    0x3cde_89e1,
    0x3ce4_fd2e,
    0x3ceb_707b,
    0x3cf1_e3c8,
    0x3cf8_5715,
    0x3cfe_ca62,
    0x3d02_9ed8,
    0x3d05_d87e,
    0x3d09_1224,
    0x3d0c_4bcb,
    0x3d0f_8572,
    0x3d12_bf18,
    0x3d15_f8be,
    0x3d19_3265,
    0x3d1c_6c0c,
    0x3d1f_a5b2,
    0x3d22_df58,
    0x3d26_18ff,
    0x3d29_52a6,
    0x3d2c_8c4c,
    0x3d2f_c5f2,
    0x3d32_ff99,
    0x3d36_3940,
    0x3d39_72e6,
    0x3d3c_ac8c,
    0x3d3f_e633,
    0x3d43_1fda,
    0x3d46_5980,
    0x3d49_9326,
    0x3d4c_cccd,
];

/// Wide-net sibling of [`runner_fixed_rank1_v1`]. The frozen 1/64-length
/// function is untouched; this handles the wide model's 1/128-length biases.
fn runner_fixed_rank1_wide_v1(count: usize) -> Vec<f32> {
    match count {
        1 => vec![f32::from_bits(W_RUNNER_FIXED_RANK1_128_BITS_V1[0])],
        W_HIDDEN_DIM_V1 => W_RUNNER_FIXED_RANK1_128_BITS_V1
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect(),
        _ => unreachable!("wide model has only rank-one lengths 1 and 128"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    const GOLDEN_JSON: &str =
        include_str!("../../data/native_policy_value_net_v1/runner_fixed_forward_goldens_v1.json");
    const MODEL_AUTHORITY: &[u8] = include_bytes!("../../python/mtg_kernel_rl/model.py");

    #[derive(Debug, Deserialize)]
    struct GoldenAuthority {
        absolute_tolerance: f32,
        relative_tolerance: f32,
        sha256: String,
        initializer: String,
        numerical_claim: String,
    }

    #[derive(Debug, Deserialize)]
    struct GoldenParameterManifest {
        sha256: String,
        count: usize,
        ordered: Vec<GoldenParameter>,
    }

    #[derive(Debug, Deserialize)]
    struct GoldenParameter {
        name: String,
        shape: Vec<usize>,
        count: usize,
        first_bits: String,
        last_bits: String,
    }

    #[derive(Debug, Deserialize)]
    struct GoldenCase {
        name: String,
        state: Vec<f32>,
        object_features: Vec<f32>,
        object_card_ids: Vec<i64>,
        object_groups: Vec<i64>,
        object_node_ids: Vec<i64>,
        edge_features: Vec<f32>,
        edge_source_indices: Vec<i64>,
        edge_target_indices: Vec<i64>,
        action_features: Vec<f32>,
        action_ref_features: Vec<f32>,
        action_ref_card_ids: Vec<i64>,
        action_ref_action_indices: Vec<i64>,
        action_ref_node_indices: Vec<i64>,
        torch_logits: Vec<f32>,
        torch_value: f32,
    }

    #[derive(Debug, Deserialize)]
    struct GoldenFixture {
        schema: String,
        authority: GoldenAuthority,
        model_config: serde_json::Value,
        model_config_fingerprint: String,
        parameter_manifest: GoldenParameterManifest,
        cases: Vec<GoldenCase>,
    }

    fn fixture() -> GoldenFixture {
        serde_json::from_str(GOLDEN_JSON).expect("checked golden parses")
    }

    fn view(case: &GoldenCase) -> NativeEncodedDecisionViewV1<'_> {
        NativeEncodedDecisionViewV1::from_slices_unvalidated(
            NativeEncodedDecisionSchemaV1::contract_v1(),
            &case.state,
            &case.object_features,
            &case.object_card_ids,
            &case.object_groups,
            &case.object_node_ids,
            &case.edge_features,
            &case.edge_source_indices,
            &case.edge_target_indices,
            &case.action_features,
            &case.action_ref_features,
            &case.action_ref_card_ids,
            &case.action_ref_action_indices,
            &case.action_ref_node_indices,
        )
    }

    fn assert_close(actual: f32, expected: f32, absolute: f32, relative: f32) {
        let tolerance = absolute + relative * expected.abs();
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual={actual:?} expected={expected:?} delta={:?} tolerance={tolerance:?}",
            (actual - expected).abs()
        );
    }

    #[test]
    fn runner_fixed_parameters_match_torch_named_parameter_manifest() {
        let fixture = fixture();
        assert_eq!(
            fixture.schema,
            "native-policy-value-net-v1-torch-goldens-v1"
        );
        assert_eq!(fixture.authority.initializer, INITIALIZER_RUNNER_FIXED_V1);
        assert!(fixture.authority.numerical_claim.contains("no cross-libm"));
        assert_eq!(
            fixture.model_config_fingerprint,
            MODEL_CONFIG_FINGERPRINT_V1
        );
        assert_eq!(
            fixture.model_config["schema_version"],
            MODEL_CONFIG_SCHEMA_VERSION_V1
        );
        assert_eq!(
            fixture.model_config["model_architecture_version"],
            MODEL_ARCHITECTURE_VERSION_V1
        );
        assert_eq!(
            fixture.model_config["feature_schema_version"],
            FEATURE_SCHEMA_VERSION_V1
        );
        assert_eq!(
            fixture.model_config["feature_registry_version"],
            FEATURE_REGISTRY_VERSION_V1
        );
        assert_eq!(
            fixture.model_config["feature_contract_digest"],
            FEATURE_CONTRACT_DIGEST_V1
        );
        assert_eq!(
            fixture.model_config["feature_encoding_digest"],
            FEATURE_ENCODING_DIGEST_V1
        );
        assert_eq!(fixture.model_config["card_vocab_size"], CARD_VOCAB_SIZE_V1);
        assert_eq!(
            fixture.model_config["card_embedding_dim"],
            CARD_EMBEDDING_DIM_V1
        );
        assert_eq!(fixture.model_config["hidden_dim"], HIDDEN_DIM_V1);
        assert_eq!(fixture.model_config["state_dim"], STATE_DIM_V1);
        assert_eq!(
            fixture.model_config["object_feature_dim"],
            OBJECT_FEATURE_DIM_V1
        );
        assert_eq!(
            fixture.model_config["edge_feature_dim"],
            EDGE_FEATURE_DIM_V1
        );
        assert_eq!(
            fixture.model_config["action_feature_dim"],
            ACTION_FEATURE_DIM_V1
        );
        assert_eq!(
            fixture.model_config["object_group_count"],
            OBJECT_GROUP_COUNT_V1
        );
        assert_eq!(
            fixture.model_config["action_ref_feature_dim"],
            ACTION_REF_FEATURE_DIM_V1
        );
        let authority_sha = format!("{:x}", Sha256::digest(MODEL_AUTHORITY));
        assert_eq!(authority_sha, MODEL_PYTHON_AUTHORITY_SHA256_V1);
        assert_eq!(authority_sha, fixture.authority.sha256);

        let model =
            NativePolicyValueNetV1::runner_fixed_v1(NativePolicyValueModelConfigV1::contract_v1())
                .expect("model builds");
        assert_eq!(
            model.config_v1(),
            NativePolicyValueModelConfigV1::contract_v1()
        );
        assert_eq!(model.parameter_count_v1(), PARAMETER_COUNT_V1);
        assert_eq!(model.parameter_count_v1(), fixture.parameter_manifest.count);
        assert_eq!(
            model.parameter_manifest_sha256_v1(),
            fixture.parameter_manifest.sha256
        );
        assert_eq!(
            model
                .parameter_manifest_sha256_raw_v1()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>(),
            model.parameter_manifest_sha256_v1()
        );

        let mut actual = Vec::new();
        model.visit_parameters_v1(|name, shape, values| {
            actual.push((
                name.to_owned(),
                shape.to_vec(),
                values.len(),
                format!("0x{:08x}", values[0].to_bits()),
                format!("0x{:08x}", values[values.len() - 1].to_bits()),
            ));
        });
        let expected: Vec<_> = fixture
            .parameter_manifest
            .ordered
            .into_iter()
            .map(|parameter| {
                (
                    parameter.name,
                    parameter.shape,
                    parameter.count,
                    parameter.first_bits,
                    parameter.last_bits,
                )
            })
            .collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn cpu_forward_reproduces_torch_authority_goldens_with_declared_tolerance() {
        let fixture = fixture();
        let model =
            NativePolicyValueNetV1::runner_fixed_v1(NativePolicyValueModelConfigV1::contract_v1())
                .expect("model builds");
        assert_eq!(fixture.cases.len(), 2);
        for case in &fixture.cases {
            let output = model.forward_v1(view(case)).expect("golden forwards");
            assert_eq!(
                output.logits.len(),
                case.torch_logits.len(),
                "{}",
                case.name
            );
            for (actual, expected) in output.logits.iter().zip(&case.torch_logits) {
                assert_close(
                    *actual,
                    *expected,
                    fixture.authority.absolute_tolerance,
                    fixture.authority.relative_tolerance,
                );
            }
            assert_close(
                output.value,
                case.torch_value,
                fixture.authority.absolute_tolerance,
                fixture.authority.relative_tolerance,
            );
        }
    }

    /// Item 4, panel-driven revision: proves the MXCSR gate is actually
    /// wired into the real production entry point, not just exercised in
    /// isolation by `deterministic_math_v1`'s own gate tests. Calls the
    /// real `forward_search_deterministic_v1` (the same function the
    /// checkpoint-inference boundary's `score_decision_search_deterministic_v1`
    /// calls) with a real encoded decision from this file's own golden
    /// fixture, under a dirtied MXCSR in a scoped OS thread. Because the
    /// gate runs first, at that function's entry, before any of the eight
    /// activation call sites (including the scorer and value_head's direct
    /// `tanh_in_place_v1` calls) execute, one passing test here pins that
    /// the entire downstream computation is gated, protecting against a
    /// future refactor silently moving or dropping the gate call.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn forward_search_deterministic_v1_panics_through_the_real_entry_point_when_mxcsr_is_dirty() {
        let handle = std::thread::spawn(|| {
            let original = crate::deterministic_math_v1::read_mxcsr_v1();
            crate::deterministic_math_v1::write_mxcsr_v1(original | (1 << 15)); // dirty FTZ (MXCSR bit 15)
            let result = std::panic::catch_unwind(|| {
                let fixture = fixture();
                let model = NativePolicyValueNetV1::runner_fixed_v1(
                    NativePolicyValueModelConfigV1::contract_v1(),
                )
                .expect("model builds");
                let case = &fixture.cases[0];
                model.forward_search_deterministic_v1(view(case))
            });
            crate::deterministic_math_v1::write_mxcsr_v1(original);
            assert!(
                result.is_err(),
                "expected forward_search_deterministic_v1 to panic through its real \
                 MXCSR gate when FTZ is dirty"
            );
        });
        handle
            .join()
            .expect("production-path mxcsr gate thread must not panic");
    }

    #[test]
    fn goldens_cover_empty_and_ordered_topologies_and_full_token_boundary() {
        let fixture = fixture();
        let empty = &fixture.cases[0];
        assert!(empty.edge_features.is_empty());
        assert!(empty.action_ref_features.is_empty());
        assert!(empty.object_card_ids.contains(&0));
        assert!(empty.object_card_ids.contains(&65_536));
        assert!(empty.object_groups.contains(&0));
        assert!(empty.object_groups.contains(&19));
        assert_eq!(empty.action_features.len() / ACTION_FEATURE_DIM_V1, 2);

        let ordered = &fixture.cases[1];
        assert_eq!(ordered.edge_source_indices.len(), 3);
        assert_eq!(ordered.action_ref_card_ids.len(), 4);
        assert!(ordered.object_card_ids.contains(&0));
        assert!(ordered.object_card_ids.contains(&65_536));
        assert!(ordered.action_ref_card_ids.contains(&0));
        assert!(ordered.action_ref_card_ids.contains(&65_536));
        assert!(ordered
            .edge_source_indices
            .iter()
            .zip(&ordered.edge_target_indices)
            .any(|(source, target)| source == target));
        assert_eq!(ordered.object_groups[0], ordered.object_groups[1]);
        assert_eq!(ordered.action_features.len() / ACTION_FEATURE_DIM_V1, 3);
    }

    #[test]
    fn malformed_shapes_indices_tokens_groups_and_nonfinite_values_fail_closed() {
        let fixture = fixture();
        let case = &fixture.cases[1];
        let model =
            NativePolicyValueNetV1::runner_fixed_v1(NativePolicyValueModelConfigV1::contract_v1())
                .expect("model builds");

        let mut state = case.state.clone();
        state.pop();
        let bad = NativeEncodedDecisionViewV1 {
            state: &state,
            ..view(case)
        };
        assert!(matches!(
            model.forward_v1(bad),
            Err(NativePolicyValueErrorV1::ShapeMismatch { field: "state", .. })
        ));

        let bad = NativeEncodedDecisionViewV1 {
            object_features: &[],
            object_card_ids: &[],
            object_groups: &[],
            object_node_ids: &[],
            ..view(case)
        };
        assert_eq!(
            model.forward_v1(bad),
            Err(NativePolicyValueErrorV1::EmptyRows("object_features"))
        );

        let bad = NativeEncodedDecisionViewV1 {
            action_features: &[],
            ..view(case)
        };
        assert!(matches!(
            model.forward_v1(bad),
            Err(NativePolicyValueErrorV1::ShapeMismatch {
                field: "action_features",
                ..
            })
        ));

        let bad_tokens = [CARD_VOCAB_SIZE_V1 as i64];
        let bad = NativeEncodedDecisionViewV1 {
            object_card_ids: &bad_tokens,
            object_features: &case.object_features[..OBJECT_FEATURE_DIM_V1],
            object_groups: &case.object_groups[..1],
            object_node_ids: &case.object_node_ids[..1],
            ..view(case)
        };
        assert!(matches!(
            model.forward_v1(bad),
            Err(NativePolicyValueErrorV1::IndexOutOfRange {
                field: "object_card_ids",
                ..
            })
        ));

        let negative_ref_token = [-1];
        let bad = NativeEncodedDecisionViewV1 {
            action_ref_card_ids: &negative_ref_token,
            action_ref_features: &case.action_ref_features[..ACTION_REF_FEATURE_DIM_V1],
            action_ref_action_indices: &case.action_ref_action_indices[..1],
            action_ref_node_indices: &case.action_ref_node_indices[..1],
            ..view(case)
        };
        assert!(matches!(
            model.forward_v1(bad),
            Err(NativePolicyValueErrorV1::IndexOutOfRange {
                field: "action_ref_card_ids",
                ..
            })
        ));

        let bad_group = [OBJECT_GROUP_COUNT_V1 as i64, 3, 11];
        let bad = NativeEncodedDecisionViewV1 {
            object_groups: &bad_group,
            ..view(case)
        };
        assert!(matches!(
            model.forward_v1(bad),
            Err(NativePolicyValueErrorV1::IndexOutOfRange {
                field: "object_groups",
                ..
            })
        ));

        let bad_source = [case.object_card_ids.len() as i64, 2, 1];
        let bad = NativeEncodedDecisionViewV1 {
            edge_source_indices: &bad_source,
            ..view(case)
        };
        assert!(matches!(
            model.forward_v1(bad),
            Err(NativePolicyValueErrorV1::IndexOutOfRange {
                field: "edge_source_indices",
                ..
            })
        ));

        let bad_action_ref_action = [3, 0, 1, 2];
        let bad = NativeEncodedDecisionViewV1 {
            action_ref_action_indices: &bad_action_ref_action,
            ..view(case)
        };
        assert!(matches!(
            model.forward_v1(bad),
            Err(NativePolicyValueErrorV1::IndexOutOfRange {
                field: "action_ref_action_indices",
                ..
            })
        ));

        let bad_action_ref_node = [3, 0, 1, 2];
        let bad = NativeEncodedDecisionViewV1 {
            action_ref_node_indices: &bad_action_ref_node,
            ..view(case)
        };
        assert!(matches!(
            model.forward_v1(bad),
            Err(NativePolicyValueErrorV1::IndexOutOfRange {
                field: "action_ref_node_indices",
                ..
            })
        ));

        let bad_nodes = [0, 2, 1];
        let bad = NativeEncodedDecisionViewV1 {
            object_node_ids: &bad_nodes,
            ..view(case)
        };
        assert!(matches!(
            model.forward_v1(bad),
            Err(NativePolicyValueErrorV1::NonContiguousNodeId { .. })
        ));

        let mut nonfinite = case.action_features.clone();
        nonfinite[7] = f32::NAN;
        let bad = NativeEncodedDecisionViewV1 {
            action_features: &nonfinite,
            ..view(case)
        };
        assert!(matches!(
            model.forward_v1(bad),
            Err(NativePolicyValueErrorV1::NonFinite {
                field: "action_features",
                position: 7
            })
        ));

        let mut bad_schema = NativeEncodedDecisionSchemaV1::contract_v1();
        bad_schema.version = "wrong";
        let bad = NativeEncodedDecisionViewV1 {
            schema: bad_schema,
            ..view(case)
        };
        assert_eq!(
            model.forward_v1(bad),
            Err(NativePolicyValueErrorV1::SchemaMismatch("version"))
        );
    }

    #[test]
    fn caller_owned_outputs_are_transactional_on_input_and_output_failure() {
        let fixture = fixture();
        let case = &fixture.cases[1];
        let mut model =
            NativePolicyValueNetV1::runner_fixed_v1(NativePolicyValueModelConfigV1::contract_v1())
                .expect("model builds");
        let mut logits = vec![91.0, 92.0];
        let mut value = 93.0;

        model
            .forward_into_v1(view(case), &mut logits, &mut value)
            .expect("valid outputs commit together");
        assert_eq!(logits.len(), 3);
        assert_ne!(value, 93.0);
        logits = vec![91.0, 92.0];
        value = 93.0;

        let mut nonfinite = case.state.clone();
        nonfinite[0] = f32::INFINITY;
        let bad = NativeEncodedDecisionViewV1 {
            state: &nonfinite,
            ..view(case)
        };
        assert!(model.forward_into_v1(bad, &mut logits, &mut value).is_err());
        assert_eq!(logits, vec![91.0, 92.0]);
        assert_eq!(value, 93.0);

        model.scorer_second.bias[0] = f32::NAN;
        assert!(matches!(
            model.forward_into_v1(view(case), &mut logits, &mut value),
            Err(NativePolicyValueErrorV1::NonFiniteOutput {
                field: "logits",
                position: 0
            })
        ));
        assert_eq!(logits, vec![91.0, 92.0]);
        assert_eq!(value, 93.0);
    }

    fn assert_scratch_output_bits(
        actual: NativePolicyValueOutputViewV1<'_>,
        expected: &NativePolicyValueOutputV1,
    ) {
        assert_eq!(actual.logits.len(), expected.logits.len());
        for (actual, expected) in actual.logits.iter().zip(&expected.logits) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
        assert_eq!(actual.value.to_bits(), expected.value.to_bits());
    }

    #[test]
    fn scratch_forward_matches_owned_bits_across_repeated_shapes_and_contracts() {
        let fixture = fixture();
        let model =
            NativePolicyValueNetV1::runner_fixed_v1(NativePolicyValueModelConfigV1::contract_v1())
                .unwrap();
        let mut scratch = NativePolicyValueForwardScratchV1::default();
        let mode = ForwardActivationModeV1::LibmTanh;
        for case in &fixture.cases {
            model
                .forward_with_scratch_v1(view(case), &mut scratch, mode)
                .unwrap();
        }
        let warmed_allocations = scratch.allocation_layout_v1();
        // Alternate nonempty edges/action refs with empty ones, and shrink
        // and grow both object and action rows using the same scratch.
        for index in [1, 0, 1, 0, 0, 1] {
            let case = &fixture.cases[index];
            let encoded = view(case);
            for mode in [
                ForwardActivationModeV1::LibmTanh,
                ForwardActivationModeV1::FastSearchTanh,
            ] {
                let expected = model.forward_v1_mode(encoded, mode).unwrap();
                assert_scratch_output_bits(
                    model
                        .forward_with_scratch_v1(encoded, &mut scratch, mode)
                        .unwrap(),
                    &expected,
                );
                let v3 = NativeEncodedDecisionViewV1 {
                    schema: crate::native_flat_tensorizer_v3::schema_v3(),
                    ..encoded
                };
                assert_scratch_output_bits(
                    model
                        .forward_feature_transfer_v3_with_scratch_v1(v3, &mut scratch, mode)
                        .unwrap(),
                    &model.forward_feature_transfer_v3_mode(v3, mode).unwrap(),
                );
                let v4 = NativeEncodedDecisionViewV1 {
                    schema: crate::native_flat_tensorizer_v4::schema_v4(),
                    ..encoded
                };
                assert_scratch_output_bits(
                    model
                        .forward_feature_transfer_v4_with_scratch_v1(v4, &mut scratch, mode)
                        .unwrap(),
                    &model.forward_feature_transfer_v4_mode(v4, mode).unwrap(),
                );
                assert_eq!(scratch.allocation_layout_v1(), warmed_allocations);
            }
        }
    }

    /// The row-cached forward gives the owned forward's bits on thousands of
    /// decisions that share most rows with earlier ones, with enough distinct
    /// rows to evict from every store, across an activation-mode change.
    #[test]
    fn row_cached_forward_matches_uncached_bits() {
        let mut fixture = fixture();
        let model =
            NativePolicyValueNetV1::runner_fixed_v1(NativePolicyValueModelConfigV1::contract_v1())
                .unwrap();
        let mut scratch = NativePolicyValueForwardScratchV1::default();
        let mut rows = ForwardRowCacheV1::default();
        let mut rng = crate::state::SplitMix64::seed(20261020);
        let picks = [0.0f32, 0.25, -0.5, 1.0];
        let cases = fixture.cases.len();
        // Steps below 1,000 switch modes and mostly reuse a small set of
        // values (rows recur); later steps keep one mode and write a new
        // object value every step (rows are evicted).
        for step in 0..5000usize {
            let case = &mut fixture.cases[step % cases];
            let value = if step >= 1000 || rng.next_u64().is_multiple_of(4) {
                step as f32 * 1e-3
            } else {
                picks[(rng.next_u64() % 4) as usize]
            };
            let pick = rng.next_u64();
            let target = match if step >= 1000 { 0 } else { pick % 3 } {
                0 => &mut case.object_features,
                1 => &mut case.edge_features,
                _ => &mut case.action_features,
            };
            if !target.is_empty() {
                let i = (pick >> 8) as usize % target.len();
                target[i] = value;
            }
            let mode = if step >= 1000 || step % 500 < 250 {
                ForwardActivationModeV1::LibmTanh
            } else {
                ForwardActivationModeV1::FastSearchTanh
            };
            let encoded = view(case);
            let expected = model.forward_v1_mode(encoded, mode).unwrap();
            assert_scratch_output_bits(
                model
                    .forward_rows_cached_with_scratch_v1(
                        encoded,
                        model.config_v1(),
                        &mut scratch,
                        &mut rows,
                        mode,
                    )
                    .unwrap(),
                &expected,
            );
        }
        // Since the last mode change: object and node rows were both served
        // and evicted, and action rows were served.
        let counts = rows.counts_v1();
        for layer in [0, 2] {
            assert!(
                counts[layer].0 > 1000 && counts[layer].1 > ROW_CACHE_TEST_CAPACITY_V1 as u64,
                "{counts:?}"
            );
        }
        assert!(counts[4].0 > 1000, "{counts:?}");
    }

    const ROW_CACHE_TEST_CAPACITY_V1: usize = 2048;

    #[test]
    fn scratch_forward_preserves_failures_and_recovers_after_parameter_changes() {
        let fixture = fixture();
        let case = &fixture.cases[1];
        let mut model =
            NativePolicyValueNetV1::runner_fixed_v1(NativePolicyValueModelConfigV1::contract_v1())
                .unwrap();
        let mut scratch = NativePolicyValueForwardScratchV1::default();
        let mode = ForwardActivationModeV1::LibmTanh;
        model
            .forward_with_scratch_v1(view(case), &mut scratch, mode)
            .unwrap();
        let mut nonfinite = case.state.clone();
        nonfinite[0] = f32::INFINITY;
        let bad = NativeEncodedDecisionViewV1 {
            state: &nonfinite,
            ..view(case)
        };
        assert_eq!(
            model
                .forward_with_scratch_v1(bad, &mut scratch, mode)
                .unwrap_err(),
            model.forward_v1(bad).unwrap_err(),
        );
        let mut bad_schema = NativeEncodedDecisionSchemaV1::contract_v1();
        bad_schema.version = "wrong";
        let bad = NativeEncodedDecisionViewV1 {
            schema: bad_schema,
            ..view(case)
        };
        assert_eq!(
            model
                .forward_with_scratch_v1(bad, &mut scratch, mode)
                .unwrap_err(),
            model.forward_v1(bad).unwrap_err(),
        );
        let original = model.parameter_snapshot_v1();
        // Exercise failure after every intermediate has been written, then
        // restore through the real replacement API and reuse the scratch.
        model.scorer_second.bias[0] = f32::NAN;
        assert_eq!(
            model
                .forward_with_scratch_v1(view(case), &mut scratch, mode)
                .unwrap_err(),
            model.forward_v1(view(case)).unwrap_err(),
        );
        model.replace_parameter_snapshot_v1(&original).unwrap();
        assert_scratch_output_bits(
            model
                .forward_with_scratch_v1(view(case), &mut scratch, mode)
                .unwrap(),
            &model.forward_v1(view(case)).unwrap(),
        );
        model.value_second.bias[0] = f32::NAN;
        assert_eq!(
            model
                .forward_with_scratch_v1(view(case), &mut scratch, mode)
                .unwrap_err(),
            model.forward_v1(view(case)).unwrap_err(),
        );
        let mut replacement = original;
        for (ordinal, parameter) in replacement.iter_mut().enumerate() {
            let position = if ordinal == 0 {
                CARD_EMBEDDING_DIM_V1
            } else {
                0
            };
            parameter.values[position] += (ordinal + 1) as f32 / 10_000.0;
        }
        model.replace_parameter_snapshot_v1(&replacement).unwrap();
        for case in fixture.cases.iter().rev() {
            let encoded = NativeEncodedDecisionViewV1 {
                schema: crate::native_flat_tensorizer_v4::schema_v4(),
                ..view(case)
            };
            for mode in [
                ForwardActivationModeV1::LibmTanh,
                ForwardActivationModeV1::FastSearchTanh,
            ] {
                assert_scratch_output_bits(
                    model
                        .forward_feature_transfer_v4_with_scratch_v1(encoded, &mut scratch, mode)
                        .unwrap(),
                    &model
                        .forward_feature_transfer_v4_mode(encoded, mode)
                        .unwrap(),
                );
            }
        }
    }

    #[test]
    fn parameter_snapshot_replacement_commits_once_and_rejects_corruption_transactionally() {
        fn assert_rejected_without_drift(
            model: &mut NativePolicyValueNetV1,
            replacement: Vec<NativeNamedParameterV1>,
        ) {
            let before_digest = model.parameter_manifest_sha256_v1();
            let before_snapshot = model.parameter_snapshot_v1();
            assert!(model.replace_parameter_snapshot_v1(&replacement).is_err());
            assert_eq!(model.parameter_manifest_sha256_v1(), before_digest);
            assert_eq!(model.parameter_snapshot_v1(), before_snapshot);
        }

        let mut model =
            NativePolicyValueNetV1::runner_fixed_v1(NativePolicyValueModelConfigV1::contract_v1())
                .expect("model builds");
        let initial_digest = model.parameter_manifest_sha256_v1();
        let mut replacement = model.parameter_snapshot_v1();
        for (ordinal, parameter) in replacement.iter_mut().enumerate() {
            let position = if ordinal == 0 {
                CARD_EMBEDDING_DIM_V1
            } else {
                0
            };
            parameter.values[position] += (ordinal + 1) as f32 / 10_000.0;
        }
        model
            .replace_parameter_snapshot_v1(&replacement)
            .expect("complete valid replacement commits");
        assert_eq!(model.parameter_snapshot_v1(), replacement);
        assert_ne!(model.parameter_manifest_sha256_v1(), initial_digest);

        let baseline = model.parameter_snapshot_v1();

        let mut bad_name = baseline.clone();
        bad_name[1].name = "wrong.weight";
        assert_rejected_without_drift(&mut model, bad_name);

        let mut bad_shape = baseline.clone();
        bad_shape[1].shape[0] += 1;
        assert_rejected_without_drift(&mut model, bad_shape);

        let mut bad_count = baseline.clone();
        bad_count[1].values.pop();
        assert_rejected_without_drift(&mut model, bad_count);

        let mut nonfinite = baseline.clone();
        nonfinite[1].values[0] = f32::NAN;
        assert_rejected_without_drift(&mut model, nonfinite);

        let mut nonzero_padding = baseline;
        nonzero_padding[0].values[0] = 1.0;
        assert_rejected_without_drift(&mut model, nonzero_padding);
    }

    #[test]
    fn config_drift_is_rejected_before_parameter_allocation() {
        let mut config = NativePolicyValueModelConfigV1::contract_v1();
        config.hidden_dim += 1;
        assert_eq!(
            NativePolicyValueNetV1::runner_fixed_v1(config).unwrap_err(),
            NativePolicyValueErrorV1::ModelConfigMismatch("hidden_dim")
        );
    }
}

/// Capacity-experiment wide-net (kernel-policy-value-net-8w128) forward
/// goldens. Mirrors `mod tests` above exactly, against the wide fixture and
/// the wide constructor path; does not touch the frozen tests.
#[cfg(test)]
mod wide_tests {
    use super::*;
    use serde::Deserialize;

    const GOLDEN_JSON: &str = include_str!(
        "../../data/native_policy_value_net_wide_v1/runner_fixed_forward_goldens_wide_v1.json"
    );

    #[derive(Debug, Deserialize)]
    struct GoldenAuthority {
        absolute_tolerance: f32,
        relative_tolerance: f32,
        initializer: String,
    }

    #[derive(Debug, Deserialize)]
    struct GoldenParameterManifest {
        count: usize,
        ordered: Vec<GoldenParameter>,
    }

    #[derive(Debug, Deserialize)]
    struct GoldenParameter {
        name: String,
        shape: Vec<usize>,
        count: usize,
        first_bits: String,
        last_bits: String,
    }

    #[derive(Debug, Deserialize)]
    struct GoldenCase {
        state: Vec<f32>,
        object_features: Vec<f32>,
        object_card_ids: Vec<i64>,
        object_groups: Vec<i64>,
        object_node_ids: Vec<i64>,
        edge_features: Vec<f32>,
        edge_source_indices: Vec<i64>,
        edge_target_indices: Vec<i64>,
        action_features: Vec<f32>,
        action_ref_features: Vec<f32>,
        action_ref_card_ids: Vec<i64>,
        action_ref_action_indices: Vec<i64>,
        action_ref_node_indices: Vec<i64>,
        torch_logits: Vec<f32>,
        torch_value: f32,
    }

    #[derive(Debug, Deserialize)]
    struct GoldenFixture {
        schema: String,
        authority: GoldenAuthority,
        model_config_fingerprint: String,
        parameter_manifest: GoldenParameterManifest,
        cases: Vec<GoldenCase>,
    }

    fn fixture() -> GoldenFixture {
        serde_json::from_str(GOLDEN_JSON).expect("checked wide golden parses")
    }

    fn view(case: &GoldenCase) -> NativeEncodedDecisionViewV1<'_> {
        NativeEncodedDecisionViewV1::from_slices_unvalidated(
            NativeEncodedDecisionSchemaV1::contract_v1(),
            &case.state,
            &case.object_features,
            &case.object_card_ids,
            &case.object_groups,
            &case.object_node_ids,
            &case.edge_features,
            &case.edge_source_indices,
            &case.edge_target_indices,
            &case.action_features,
            &case.action_ref_features,
            &case.action_ref_card_ids,
            &case.action_ref_action_indices,
            &case.action_ref_node_indices,
        )
    }

    fn assert_close(actual: f32, expected: f32, absolute: f32, relative: f32) {
        let tolerance = absolute + relative * expected.abs();
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual={actual:?} expected={expected:?} delta={:?} tolerance={tolerance:?}",
            (actual - expected).abs()
        );
    }

    #[test]
    fn runner_fixed_wide_parameters_match_torch_named_parameter_manifest() {
        let fixture = fixture();
        assert_eq!(
            fixture.schema,
            "native-policy-value-net-wide-v1-torch-goldens-v1"
        );
        assert_eq!(fixture.authority.initializer, INITIALIZER_RUNNER_FIXED_V1);
        assert_eq!(
            fixture.model_config_fingerprint,
            W_MODEL_CONFIG_FINGERPRINT_V1
        );

        let model = NativePolicyValueNetWideV1::runner_fixed_wide_v1(
            NativePolicyValueModelConfigV1::contract_wide_v1(),
        )
        .expect("wide model builds");
        assert_eq!(
            model.config_wide_v1(),
            NativePolicyValueModelConfigV1::contract_wide_v1()
        );
        assert_eq!(model.parameter_count_wide_v1(), W_PARAMETER_COUNT_V1);
        assert_eq!(model.parameter_count_wide_v1(), 2_750_754);
        assert_eq!(
            model.parameter_count_wide_v1(),
            fixture.parameter_manifest.count
        );

        let mut actual = Vec::new();
        model.visit_parameters_wide_v1(|name, shape, values| {
            actual.push((
                name.to_owned(),
                shape.to_vec(),
                values.len(),
                format!("0x{:08x}", values[0].to_bits()),
                format!("0x{:08x}", values[values.len() - 1].to_bits()),
            ));
        });
        let expected: Vec<_> = fixture
            .parameter_manifest
            .ordered
            .into_iter()
            .map(|parameter| {
                (
                    parameter.name,
                    parameter.shape,
                    parameter.count,
                    parameter.first_bits,
                    parameter.last_bits,
                )
            })
            .collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn cpu_forward_reproduces_torch_authority_wide_goldens_with_declared_tolerance() {
        let fixture = fixture();
        let model = NativePolicyValueNetWideV1::runner_fixed_wide_v1(
            NativePolicyValueModelConfigV1::contract_wide_v1(),
        )
        .expect("wide model builds");
        assert_eq!(fixture.cases.len(), 2);
        for case in &fixture.cases {
            let output = model
                .forward_wide_v1(view(case))
                .expect("wide golden forwards");
            assert_eq!(output.logits.len(), case.torch_logits.len());
            for (actual, expected) in output.logits.iter().zip(&case.torch_logits) {
                assert_close(
                    *actual,
                    *expected,
                    fixture.authority.absolute_tolerance,
                    fixture.authority.relative_tolerance,
                );
            }
            assert_close(
                output.value,
                case.torch_value,
                fixture.authority.absolute_tolerance,
                fixture.authority.relative_tolerance,
            );
        }
    }

    /// `base`'s tensors under `config`'s input schema.
    fn relabeled_v1(
        base: NativeEncodedDecisionViewV1<'_>,
        config: NativePolicyValueModelConfigV1,
    ) -> NativeEncodedDecisionViewV1<'_> {
        NativeEncodedDecisionViewV1 {
            schema: NativeEncodedDecisionSchemaV1 {
                version: config.feature_schema_version,
                registry_version: config.feature_registry_version,
                contract_digest: config.feature_contract_digest,
                encoding_digest: config.feature_encoding_digest,
                ..base.schema
            },
            ..base
        }
    }

    /// The V3 and V4 wide forwards run the rows the wide goldens pin through
    /// `forward_wide_v1`: the same tensors under their own schema give its
    /// bits, and every forward refuses another schema.
    #[test]
    fn wide_feature_transfer_forwards_run_the_golden_pinned_rows() {
        let fixture = fixture();
        let model = NativePolicyValueNetWideV1::runner_fixed_wide_v1(
            NativePolicyValueModelConfigV1::contract_wide_v1(),
        )
        .expect("wide model builds");
        let bits = |output: NativePolicyValueOutputV1| {
            (
                output
                    .logits
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                output.value.to_bits(),
            )
        };
        for case in &fixture.cases {
            let contract = view(case);
            let v3 = relabeled_v1(contract, model.feature_transfer_config_v3_wide_v1());
            let v4 = relabeled_v1(contract, model.feature_transfer_config_v4_wide_v1());
            let expected = bits(model.forward_wide_v1(contract).unwrap());
            assert_eq!(
                bits(model.forward_feature_transfer_v3_wide_v1(v3).unwrap()),
                expected
            );
            assert_eq!(
                bits(model.forward_feature_transfer_v4_wide_v1(v4).unwrap()),
                expected
            );
            for refused in [
                model.forward_feature_transfer_v3_wide_v1(contract),
                model.forward_feature_transfer_v3_wide_v1(v4),
                model.forward_feature_transfer_v4_wide_v1(v3),
                model.forward_wide_v1(v3),
            ] {
                assert!(matches!(
                    refused,
                    Err(NativePolicyValueErrorV1::SchemaMismatch(_))
                ));
            }
        }
    }

    #[test]
    fn wide_config_drift_is_rejected_before_parameter_allocation() {
        let mut config = NativePolicyValueModelConfigV1::contract_wide_v1();
        config.hidden_dim += 1;
        assert_eq!(
            NativePolicyValueNetWideV1::runner_fixed_wide_v1(config).unwrap_err(),
            NativePolicyValueErrorV1::ModelConfigMismatch("hidden_dim")
        );
    }

    #[test]
    fn wide_config_is_rejected_by_frozen_constructor_and_vice_versa() {
        // Fail-closed both directions: the frozen constructor rejects a wide
        // config, and the wide constructor rejects the frozen config.
        assert!(matches!(
            NativePolicyValueNetV1::runner_fixed_v1(
                NativePolicyValueModelConfigV1::contract_wide_v1()
            ),
            Err(NativePolicyValueErrorV1::ModelConfigMismatch(_))
        ));
        assert!(matches!(
            NativePolicyValueNetWideV1::runner_fixed_wide_v1(
                NativePolicyValueModelConfigV1::contract_v1()
            ),
            Err(NativePolicyValueErrorV1::ModelConfigMismatch(_))
        ));
    }

    #[test]
    fn wide_parameter_count_pin() {
        let model = NativePolicyValueNetWideV1::runner_fixed_wide_v1(
            NativePolicyValueModelConfigV1::contract_wide_v1(),
        )
        .expect("wide model builds");
        // Exact pin per the Capacity Experiment Contract (Section 2): the
        // wide parameter count is computed at build time, not assumed.
        assert_eq!(model.parameter_count_wide_v1(), 2_750_754);
        assert_eq!(W_PARAMETER_COUNT_V1, 2_750_754);
    }
}

#[cfg(test)]
mod linear_rows_bit_exact_tests {
    use super::*;
    use crate::state::SplitMix64;

    fn values(rng: &mut SplitMix64, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| match rng.next_u64() % 8 {
                // Exact zeros of both signs, as one-hot and tanh inputs give.
                0 => 0.0,
                1 => -0.0,
                _ => ((rng.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * 3.0,
            })
            .collect()
    }

    fn random_linear(rng: &mut SplitMix64, input_dim: usize, output_dim: usize) -> LinearV1 {
        LinearV1 {
            input_dim,
            output_dim,
            weight: values(rng, input_dim * output_dim),
            bias: values(rng, output_dim),
            weight_t: Vec::new(),
            weight_finite: false,
        }
        .with_transposed_weight_v1()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    #[test]
    fn transposed_linear_rows_match_the_reference_bit_for_bit() {
        let mut rng = SplitMix64::seed(0x11AE_A12B);
        for (input_dim, output_dim) in [(98, 64), (64, 64), (219, 64), (128, 1), (64, 1), (3, 5)] {
            for rows in [0, 1, 2, 7, 33] {
                let linear = random_linear(&mut rng, input_dim, output_dim);
                let input = values(&mut rng, rows * input_dim);
                assert_eq!(
                    bits(&linear_rows_v1(&linear, &input, rows)),
                    bits(&linear_rows_reference_v1(&linear, &input, rows)),
                    "{input_dim}x{output_dim} rows={rows}"
                );
            }
        }
    }

    #[test]
    fn shared_state_scorer_rows_match_the_concatenated_reference_bit_for_bit() {
        let mut rng = SplitMix64::seed(0x5C0_2E25);
        for hidden in [HIDDEN_DIM_V1, W_HIDDEN_DIM_V1] {
            let scorer_first = random_linear(&mut rng, hidden * 2, hidden);
            for actions in [0, 1, 2, 9, 40] {
                let state = values(&mut rng, hidden);
                let action_hidden = values(&mut rng, actions * hidden);
                let mut concatenated = Vec::new();
                for row in action_hidden.chunks_exact(hidden) {
                    concatenated.extend_from_slice(&state);
                    concatenated.extend_from_slice(row);
                }
                assert_eq!(
                    bits(&scorer_first_rows_v1(&scorer_first, &state, &action_hidden)),
                    bits(&linear_rows_reference_v1(
                        &scorer_first,
                        &concatenated,
                        actions
                    )),
                    "hidden={hidden} actions={actions}"
                );
            }
        }
    }

    /// Both the portable loop and the AVX2 build of it (when this CPU has
    /// AVX2) give the reference sums bit for bit.
    #[test]
    fn portable_and_avx2_accumulation_match_the_reference_bit_for_bit() {
        let mut rng = SplitMix64::seed(0xA7C2_0261);
        for (input_dim, output_dim) in [
            (98, 64),
            (169, 64),
            (1499, 64),
            (256, 128),
            (128, 1),
            (3, 5),
        ] {
            let linear = random_linear(&mut rng, input_dim, output_dim);
            let input = values(&mut rng, input_dim);
            let reference = linear_rows_reference_v1(&linear, &input, 1);
            let mut portable = linear.bias.clone();
            accumulate_linear_row_body_v1(&linear, &input, 0, &mut portable);
            assert_eq!(
                bits(&portable),
                bits(&reference),
                "{input_dim}x{output_dim}"
            );
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut wide = linear.bias.clone();
                // SAFETY: AVX2 support was detected just above.
                unsafe { accumulate_linear_row_avx2_v1(&linear, &input, 0, &mut wide) };
                assert_eq!(
                    bits(&wide),
                    bits(&reference),
                    "avx2 {input_dim}x{output_dim}"
                );
            }
        }
    }

    /// The input-major kernel's fixed-width arms (64 for net-8, 128 for
    /// net-8w128) give the generic loop's sums bit for bit, on the portable
    /// body and through the dispatcher (AVX2 where this CPU has it).
    #[test]
    fn input_major_fixed_width_arms_match_the_generic_loop_bit_for_bit() {
        let mut rng = SplitMix64::seed(0x1A9E_0128);
        for (input_dim, output_dim) in [
            (98, 64),
            (169, 64),
            (130, 128),
            (297, 128),
            (2779, 128),
            (128, 128),
            (3, 5),
        ] {
            let weight_t = values(&mut rng, input_dim * output_dim);
            let input = values(&mut rng, input_dim);
            let bias = values(&mut rng, output_dim);
            let mut reference = bias.clone();
            for (&value, weight_row) in input.iter().zip(weight_t.chunks_exact(output_dim)) {
                for (sum, &weight) in reference.iter_mut().zip(weight_row) {
                    *sum += value * weight;
                }
            }
            for weights_finite in [false, true] {
                let mut portable = bias.clone();
                accumulate_input_major_row_body_v1(
                    &weight_t,
                    weights_finite,
                    &input,
                    &mut portable,
                );
                assert_eq!(
                    bits(&portable),
                    bits(&reference),
                    "{input_dim}x{output_dim}"
                );
                let mut dispatched = bias.clone();
                accumulate_input_major_row_v1(&weight_t, weights_finite, &input, &mut dispatched);
                assert_eq!(
                    bits(&dispatched),
                    bits(&reference),
                    "dispatched {input_dim}x{output_dim}"
                );
            }
        }
    }

    /// Every input's term for every output, in input order: the sums the
    /// kernels must give.
    fn every_term(weight_t: &[f32], input: &[f32], bias: &[f32]) -> Vec<f32> {
        let mut sums = bias.to_vec();
        for (&value, weight_row) in input.iter().zip(weight_t.chunks_exact(bias.len())) {
            for (sum, &weight) in sums.iter_mut().zip(weight_row) {
                *sum += value * weight;
            }
        }
        sums
    }

    /// Finite values with no zero among them.
    fn nonzero_values(rng: &mut SplitMix64, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| ((rng.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * 3.0 + 4.0)
            .collect()
    }

    /// A first-layer row as the encoders see it: mostly zeros of either
    /// sign, some denormals, the rest ordinary.
    fn sparse_values(rng: &mut SplitMix64, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| match rng.next_u64() % 16 {
                0..=5 => 0.0,
                6..=9 => -0.0,
                10 => f32::from_bits(1 + (rng.next_u64() % (1 << 20)) as u32),
                11 => -f32::from_bits(1 + (rng.next_u64() % (1 << 20)) as u32),
                _ => ((rng.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * 3.0,
            })
            .collect()
    }

    /// The row kernel passes over zero inputs when every weight and input is
    /// finite and no sum starts as a negative zero or a NaN, and then gives
    /// the bits of the loop over every input: at both hidden widths, on the
    /// portable body and through the dispatcher.
    #[test]
    fn zero_inputs_are_passed_over_and_every_sum_keeps_its_bits() {
        let mut rng = SplitMix64::seed(0x2E20_1A9E);
        for (input_dim, output_dim) in [
            (114, 64),
            (169, 64),
            (1499, 64),
            (89, 64),
            (130, 128),
            (2779, 128),
        ] {
            for _ in 0..24 {
                let weight_t = values(&mut rng, input_dim * output_dim);
                let input = sparse_values(&mut rng, input_dim);
                // Positive zeros among the biases are fine; negative are not.
                let mut bias = nonzero_values(&mut rng, output_dim);
                bias[0] = 0.0;
                let reference = every_term(&weight_t, &input, &bias);
                #[cfg(target_arch = "x86_64")]
                assert!(zero_inputs_add_nothing_v1(true, &input, &bias));
                let mut passed = bias.clone();
                match output_dim {
                    HIDDEN_DIM_V1 => accumulate_nonzero_inputs_v1::<HIDDEN_DIM_V1>(
                        &weight_t,
                        &input,
                        &mut passed,
                    ),
                    _ => accumulate_nonzero_inputs_v1::<W_HIDDEN_DIM_V1>(
                        &weight_t,
                        &input,
                        &mut passed,
                    ),
                }
                assert_eq!(bits(&passed), bits(&reference), "{input_dim}x{output_dim}");
                let mut portable = bias.clone();
                accumulate_input_major_row_body_v1(&weight_t, true, &input, &mut portable);
                assert_eq!(
                    bits(&portable),
                    bits(&reference),
                    "{input_dim}x{output_dim}"
                );
                let mut dispatched = bias.clone();
                accumulate_input_major_row_v1(&weight_t, true, &input, &mut dispatched);
                assert_eq!(
                    bits(&dispatched),
                    bits(&reference),
                    "{input_dim}x{output_dim}"
                );
            }
        }
    }

    /// The same through a `LinearV1`, whose flag for finite weights is
    /// derived with its transposed weight.
    #[test]
    fn linear_rows_with_sparse_inputs_match_the_reference_bit_for_bit() {
        let mut rng = SplitMix64::seed(0x11AE_2E20);
        for (input_dim, output_dim) in [(114, 64), (219, 64), (130, 128)] {
            for rows in [1, 7, 33] {
                let mut linear = random_linear(&mut rng, input_dim, output_dim);
                linear.bias = nonzero_values(&mut rng, output_dim);
                assert!(linear.weight_finite);
                let input = sparse_values(&mut rng, rows * input_dim);
                #[cfg(target_arch = "x86_64")]
                assert!(zero_inputs_add_nothing_v1(
                    linear.weight_finite,
                    &input[..input_dim],
                    &linear.bias
                ));
                assert_eq!(
                    bits(&linear_rows_v1(&linear, &input, rows)),
                    bits(&linear_rows_reference_v1(&linear, &input, rows)),
                    "{input_dim}x{output_dim} rows={rows}"
                );
                // A weight that is not finite clears the flag when the
                // transposed weight is derived again.
                linear.weight[3] = f32::INFINITY;
                linear.refresh_transposed_weight_v1();
                assert!(!linear.weight_finite);
                assert!(!zero_inputs_add_nothing_v1(
                    linear.weight_finite,
                    &input[..input_dim],
                    &linear.bias
                ));
            }
        }
    }

    /// Each condition alone keeps the loop over every input, and each is
    /// needed: without it, passing over the zero inputs changes a bit.
    #[test]
    fn each_condition_for_passing_over_zero_inputs_is_needed() {
        const N: usize = HIDDEN_DIM_V1;
        let input_dim = 24;
        // One ordinary input among zeros of both signs.
        let mut input = vec![0.0f32; input_dim];
        input[5] = 1.5;
        input[7] = -0.0;
        let weight_t = vec![0.25f32; input_dim * N];
        let bias = vec![1.0f32; N];
        #[cfg(target_arch = "x86_64")]
        assert!(zero_inputs_add_nothing_v1(true, &input, &bias));
        // Whether passing over the zero inputs changes a bit. The kernel
        // itself, told truthfully whether the weights are finite, always
        // gives the bits of every term.
        let differs = |weight_t: &[f32], input: &[f32], bias: &[f32]| {
            let mut every = bias.to_vec();
            accumulate_every_input_v1::<N>(weight_t, input, &mut every);
            assert_eq!(bits(&every), bits(&every_term(weight_t, input, bias)));
            let mut passed = bias.to_vec();
            accumulate_nonzero_inputs_v1::<N>(weight_t, input, &mut passed);
            let weights_finite = weight_t.iter().all(|weight| weight.is_finite());
            let mut guarded = bias.to_vec();
            accumulate_input_major_row_v1(weight_t, weights_finite, input, &mut guarded);
            assert_eq!(bits(&guarded), bits(&every));
            bits(&passed) != bits(&every)
        };
        assert!(!differs(&weight_t, &input, &bias));

        // A sum that starts as a negative zero: adding a positive zero makes
        // it positive.
        let all_zero = vec![0.0f32; input_dim];
        let mut negative_zero_bias = bias.clone();
        negative_zero_bias[9] = -0.0;
        assert!(!zero_inputs_add_nothing_v1(
            true,
            &all_zero,
            &negative_zero_bias
        ));
        assert!(differs(&weight_t, &all_zero, &negative_zero_bias));

        // A sum that starts as a signaling NaN: any add quiets it.
        let mut signaling_bias = bias.clone();
        signaling_bias[9] = f32::from_bits(0x7fa0_0000);
        assert!(!zero_inputs_add_nothing_v1(
            true,
            &all_zero,
            &signaling_bias
        ));
        assert!(differs(&weight_t, &all_zero, &signaling_bias));

        // A weight that is not finite: zero times it is a NaN.
        let mut infinite_weight = weight_t.clone();
        infinite_weight[2 * N + 4] = f32::INFINITY;
        assert!(!zero_inputs_add_nothing_v1(false, &input, &bias));
        assert!(differs(&infinite_weight, &input, &bias));
        assert!(every_term(&infinite_weight, &input, &bias)[4].is_nan());

        // An input that is not finite keeps every term, so no add meets two
        // NaNs in an order that depends on the loop.
        for not_finite in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut input = input.clone();
            input[11] = not_finite;
            assert!(!zero_inputs_add_nothing_v1(true, &input, &bias));
            assert!(!differs(&weight_t, &input, &bias));
        }

        // Too few zeros to pay: the loop over every input, same bits.
        let mut dense = nonzero_values(&mut SplitMix64::seed(7), input_dim);
        dense[0] = 0.0;
        dense[1] = -0.0;
        assert!(!zero_inputs_add_nothing_v1(true, &dense, &bias));
        assert!(!differs(&weight_t, &dense, &bias));
        dense[2] = 0.0;
        #[cfg(target_arch = "x86_64")]
        assert!(zero_inputs_add_nothing_v1(true, &dense, &bias));
    }

    /// Sums that overflow to an infinity, and the NaN two opposite
    /// infinities sum to, keep their bits when zero inputs are passed over.
    #[test]
    fn passing_over_zero_inputs_keeps_overflow_and_its_nan() {
        const N: usize = HIDDEN_DIM_V1;
        let mut rng = SplitMix64::seed(0x0F10_2E20);
        let (mut infinities, mut nans) = (0, 0);
        for _ in 0..64 {
            let input_dim = 40;
            let weight_t = (0..input_dim * N)
                .map(|_| {
                    let unit = (rng.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                    unit * 3.0e38
                })
                .collect::<Vec<_>>();
            let input = (0..input_dim)
                .map(|_| match rng.next_u64() % 4 {
                    0 => 0.0,
                    1 => -0.0,
                    _ => ((rng.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * 4.0,
                })
                .collect::<Vec<_>>();
            let bias = nonzero_values(&mut rng, N);
            let reference = every_term(&weight_t, &input, &bias);
            infinities += reference.iter().filter(|sum| sum.is_infinite()).count();
            nans += reference.iter().filter(|sum| sum.is_nan()).count();
            #[cfg(target_arch = "x86_64")]
            assert!(zero_inputs_add_nothing_v1(true, &input, &bias));
            let mut passed = bias.clone();
            accumulate_nonzero_inputs_v1::<N>(&weight_t, &input, &mut passed);
            assert_eq!(bits(&passed), bits(&reference));
            let mut dispatched = bias.clone();
            accumulate_input_major_row_v1(&weight_t, true, &input, &mut dispatched);
            assert_eq!(bits(&dispatched), bits(&reference));
        }
        assert!(infinities > 100 && nans > 100, "{infinities} {nans}");
    }

    /// A thread outside the pinned MXCSR state keeps the loop over every
    /// input: rounding toward negative infinity makes positive zero plus
    /// negative zero negative, so there the zero terms change bits.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a_thread_outside_the_pinned_mxcsr_state_adds_every_term() {
        use crate::deterministic_math_v1::{read_mxcsr_v1, write_mxcsr_v1};
        const N: usize = HIDDEN_DIM_V1;
        struct Restore(u32);
        impl Drop for Restore {
            fn drop(&mut self) {
                write_mxcsr_v1(self.0);
            }
        }
        let restore = Restore(read_mxcsr_v1());
        let input_dim = 24;
        let mut input = vec![0.0f32; input_dim];
        input[3] = -0.0;
        input[5] = 1.5;
        // The first output's weights are positive, so its zero terms are
        // zeros of both signs, and its one other term is a zero as well.
        let mut weight_t = vec![0.25f32; input_dim * N];
        weight_t[5 * N] = 0.0;
        let mut bias = vec![1.0f32; N];
        bias[0] = 0.0;
        assert!(zero_inputs_add_nothing_v1(true, &input, &bias));
        // Round down, round up, toward zero, flush to zero, denormals as zero.
        let mut round_down_differs = false;
        for dirty in [1 << 13, 2 << 13, 3 << 13, 1 << 15, 1 << 6] {
            write_mxcsr_v1(restore.0 | dirty);
            let accepted = zero_inputs_add_nothing_v1(true, &input, &bias);
            let reference = every_term(&weight_t, &input, &bias);
            let mut dispatched = bias.clone();
            accumulate_input_major_row_v1(&weight_t, true, &input, &mut dispatched);
            let mut passed = bias.clone();
            accumulate_nonzero_inputs_v1::<N>(&weight_t, &input, &mut passed);
            write_mxcsr_v1(restore.0);
            assert!(!accepted, "{dirty:#x}");
            assert_eq!(bits(&dispatched), bits(&reference), "{dirty:#x}");
            if dirty == 1 << 13 {
                round_down_differs = bits(&passed) != bits(&reference);
            }
        }
        // Rounding down, the first sum is a negative zero only with every
        // term: positive zero plus a negative zero term.
        assert!(round_down_differs);
        assert!(zero_inputs_add_nothing_v1(true, &input, &bias));
    }

    /// The search-only tanh stays within 5e-7 of the true tanh (libm's own
    /// tanhf is within about 2 ulp), keeps odd symmetry, saturates to +-1,
    /// and gives the same values from the vector and scalar paths.
    #[test]
    fn fast_search_tanh_is_within_its_error_bound() {
        let mut worst = 0f64;
        let mut inputs = Vec::new();
        let mut bits_value = 0u32;
        while bits_value < 0x7f80_0000 {
            inputs.push(f32::from_bits(bits_value));
            bits_value += 4093;
        }
        inputs.extend([0.0, 4e-4, 3.9e-4, 1.0, 7.905_311, 7.91, 9.0, 1e30, f32::MAX]);
        for &x in &inputs {
            let fast = fast_tanh_f32_v1(x);
            let error = (f64::from(fast) - f64::from(x).tanh()).abs();
            worst = worst.max(error);
            assert_eq!(
                fast_tanh_f32_v1(-x).to_bits(),
                (-fast).to_bits(),
                "odd at {x}"
            );
            assert!(fast.abs() <= 1.0, "{x} -> {fast}");
        }
        assert!(worst <= 5e-7, "max abs error {worst:e}");
        assert_eq!(fast_tanh_f32_v1(f32::INFINITY), 1.0);
        assert_eq!(fast_tanh_f32_v1(f32::NEG_INFINITY), -1.0);
        assert!(fast_tanh_f32_v1(f32::NAN).is_nan());
        let mut vector: Vec<f32> = inputs.iter().flat_map(|&x| [x, -x]).collect();
        let scalar: Vec<u32> = vector
            .iter()
            .map(|&x| fast_tanh_f32_v1(x).to_bits())
            .collect();
        tanh_in_place_v1(&mut vector, ForwardActivationModeV1::FastSearchTanh);
        assert_eq!(bits(&vector), scalar);
    }

    #[test]
    fn parameter_writes_refresh_the_transposed_weights() {
        let mut model =
            NativePolicyValueNetV1::runner_fixed_v1(NativePolicyValueModelConfigV1::contract_v1())
                .unwrap();
        let mut snapshot = model.parameter_snapshot_v1();
        for (index, parameter) in snapshot.iter_mut().enumerate() {
            // The embedding's padding row must stay zero.
            if parameter.name == "card_embedding.weight" {
                continue;
            }
            for (offset, value) in parameter.values.iter_mut().enumerate() {
                *value += ((index * 31 + offset) % 17) as f32 * 1e-3;
            }
        }
        model.replace_parameter_snapshot_v1(&snapshot).unwrap();
        let mut rng = SplitMix64::seed(7);
        let linear = &model.object_encoder.first;
        let input = values(&mut rng, 3 * linear.input_dim);
        assert_eq!(
            bits(&linear_rows_v1(linear, &input, 3)),
            bits(&linear_rows_reference_v1(linear, &input, 3)),
        );
    }
}

#[cfg(test)]
mod validity_scan_tests {
    use super::*;
    use crate::state::SplitMix64;

    /// The loop [`all_finite_v1`] replaced.
    fn all_finite_reference(values: &[f32]) -> bool {
        values.iter().all(|value| value.is_finite())
    }

    /// The loop [`all_finite_and_not_negative_v1`] replaced.
    fn all_finite_and_not_negative_reference(values: &[f32]) -> bool {
        !values
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
    }

    /// Finite values that are not below zero, with zeros of both signs, the
    /// smallest subnormal and the largest finite value among them.
    fn passing_values(rng: &mut SplitMix64, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| match rng.next_u64() % 8 {
                0 => 0.0,
                1 => -0.0,
                2 => f32::from_bits(1),
                3 => f32::MAX,
                _ => (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32,
            })
            .collect()
    }

    /// Lengths around the vector width, the unrolled step and the block.
    fn lengths() -> Vec<usize> {
        let block = VALIDITY_SCAN_BLOCK_V1;
        let mut lengths: Vec<usize> = (0..=40).collect();
        lengths.extend([63, 64, 65, 127, 129]);
        lengths.extend([block - 1, block, block + 1, block + 7, block + 8, block + 9]);
        lengths.extend([2 * block - 1, 2 * block, 2 * block + 17]);
        lengths
    }

    /// Positions at both ends of a slice of `len` values and around each
    /// block boundary inside it.
    fn positions(len: usize) -> Vec<usize> {
        let block = VALIDITY_SCAN_BLOCK_V1;
        let mut positions = vec![0, 1, 3, 4, 7, 8, len / 2];
        positions.extend([block - 1, block, block + 1, 2 * block - 1, 2 * block]);
        positions.extend((1..=9).filter_map(|back| len.checked_sub(back)));
        positions.retain(|position| *position < len);
        positions.sort_unstable();
        positions.dedup();
        positions
    }

    #[test]
    fn the_scans_answer_as_the_loops_they_replaced() {
        let failing_or_edge = [
            f32::NAN,
            -f32::NAN,
            // A signaling NaN and a NaN with only its lowest payload bit.
            f32::from_bits(0x7FA0_0000),
            f32::from_bits(0xFF80_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            // Below zero: the smallest and the largest magnitudes.
            f32::from_bits(0x8000_0001),
            -f32::MIN_POSITIVE,
            -1.0,
            f32::MIN,
            // Passing values at the edges.
            -0.0,
            0.0,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            f32::MAX,
        ];
        let mut rng = SplitMix64::seed(0x5CA2_F121);
        for len in lengths() {
            let passing = passing_values(&mut rng, len);
            assert!(all_finite_v1(&passing), "len={len}");
            assert!(all_finite_and_not_negative_v1(&passing), "len={len}");
            for position in positions(len) {
                for value in failing_or_edge {
                    let mut values = passing.clone();
                    values[position] = value;
                    assert_eq!(
                        all_finite_v1(&values),
                        all_finite_reference(&values),
                        "len={len} position={position} bits={:#010x}",
                        value.to_bits()
                    );
                    assert_eq!(
                        all_finite_and_not_negative_v1(&values),
                        all_finite_and_not_negative_reference(&values),
                        "len={len} position={position} bits={:#010x}",
                        value.to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn one_failing_value_anywhere_fails_the_scan() {
        let len = 2 * VALIDITY_SCAN_BLOCK_V1 + 17;
        let mut rng = SplitMix64::seed(0x0BAD_F10A);
        let passing = passing_values(&mut rng, len);
        for position in positions(len) {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut values = passing.clone();
                values[position] = value;
                assert!(!all_finite_v1(&values), "position={position}");
                assert!(
                    !all_finite_and_not_negative_v1(&values),
                    "position={position}"
                );
            }
            let mut values = passing.clone();
            values[position] = f32::from_bits(0x8000_0001);
            assert!(all_finite_v1(&values), "position={position}");
            assert!(
                !all_finite_and_not_negative_v1(&values),
                "position={position}"
            );
            values[position] = -0.0;
            assert!(
                all_finite_and_not_negative_v1(&values),
                "position={position}"
            );
        }
    }

    #[test]
    fn tiled_multi_row_accumulation_matches_scalar_reference_bit_for_bit() {
        let bits = |xs: &[f32]| xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let mut rng = SplitMix64::seed(0x9090_BEEF_1234_5678);
        let next_f32 = |rng: &mut SplitMix64| -> f32 {
            let u = rng.next_u64();
            ((u as i32) as f32) * 1e-9
        };
        let make_linear =
            |input_dim: usize, output_dim: usize, weight: Vec<f32>, bias: Vec<f32>| {
                LinearV1 {
                    input_dim,
                    output_dim,
                    weight,
                    bias,
                    weight_t: Vec::new(),
                    weight_finite: false,
                }
                .with_transposed_weight_v1()
            };
        for output_dim in [1usize, 17, HIDDEN_DIM_V1, W_HIDDEN_DIM_V1] {
            let input_dim = 43usize;
            let mut weight = Vec::with_capacity(output_dim * input_dim);
            for _ in 0..output_dim * input_dim {
                weight.push(next_f32(&mut rng));
            }
            let mut bias = Vec::with_capacity(output_dim);
            for _ in 0..output_dim {
                bias.push(next_f32(&mut rng));
            }
            let linear = make_linear(input_dim, output_dim, weight, bias);
            for rows in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17] {
                for sparsity in [0u64, 50, 90, 100] {
                    let mut input = Vec::with_capacity(rows * input_dim);
                    for _ in 0..rows * input_dim {
                        if (rng.next_u64() % 100) < sparsity {
                            input.push(if (rng.next_u64() & 1) == 0 { 0.0 } else { -0.0 });
                        } else {
                            input.push(next_f32(&mut rng));
                        }
                    }
                    let reference = linear_rows_reference_v1(&linear, &input, rows);
                    let dispatched = linear_rows_v1(&linear, &input, rows);
                    assert_eq!(
                        bits(&dispatched),
                        bits(&reference),
                        "rows={rows} output_dim={output_dim} sparsity={sparsity}"
                    );
                    // Also verify the AVX-512 tile widths (64/32) on portable path.
                    let mut tiled_wide = vec![0.0; rows * output_dim];
                    accumulate_input_major_rows_body_v1::<64, 32>(
                        &linear.weight_t,
                        linear.weight_finite,
                        input_dim,
                        output_dim,
                        &linear.bias,
                        &input,
                        &mut tiled_wide,
                    );
                    assert_eq!(
                        bits(&tiled_wide),
                        bits(&reference),
                        "wide tile rows={rows} output_dim={output_dim} sparsity={sparsity}"
                    );
                }
            }
        }

        // Edge cases: -0.0 in bias, non-finite inputs, subnormals, overflow, and non-finite weights.
        for output_dim in [HIDDEN_DIM_V1, W_HIDDEN_DIM_V1] {
            let input_dim = 19usize;
            let rows = 5usize;
            let weight: Vec<f32> = (0..output_dim * input_dim)
                .map(|i| ((i as i32 % 17) - 8) as f32 * 0.25)
                .collect();
            let mut bias = vec![0.0f32; output_dim];
            bias[0] = -0.0;
            bias[output_dim - 1] = f32::from_bits(1);
            let linear = make_linear(input_dim, output_dim, weight, bias);
            let mut input = vec![0.0f32; rows * input_dim];
            input[0] = -0.0;
            input[input_dim + 1] = f32::INFINITY;
            input[2 * input_dim + 2] = f32::NEG_INFINITY;
            input[3 * input_dim + 3] = f32::NAN;
            input[4 * input_dim + 4] = f32::MAX;
            let reference = linear_rows_reference_v1(&linear, &input, rows);
            let dispatched = linear_rows_v1(&linear, &input, rows);
            assert_eq!(
                bits(&dispatched),
                bits(&reference),
                "edge cases output_dim={output_dim}"
            );
            // Explicitly test `weights_finite = false`: zero input * inf weight must
            // produce NaN (never zero-skipped).
            let mut nonfinite = linear.clone();
            nonfinite.weight[0] = f32::INFINITY;
            nonfinite.weight_t[0] = f32::INFINITY;
            nonfinite.weight_finite = false;
            let zero_input = vec![0.0f32; rows * input_dim];
            let nf_ref = linear_rows_reference_v1(&nonfinite, &zero_input, rows);
            let nf_disp = linear_rows_v1(&nonfinite, &zero_input, rows);
            assert!(nf_ref[0].is_nan());
            assert_eq!(
                nf_disp.iter().map(|v| v.is_nan()).collect::<Vec<_>>(),
                nf_ref.iter().map(|v| v.is_nan()).collect::<Vec<_>>(),
                "nonfinite weights_finite=false output_dim={output_dim}"
            );
            for (a, b) in nf_disp.iter().zip(&nf_ref) {
                if !a.is_nan() {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
            // Exercise correlated-sparse (active columns shared across rows) and
            // disjoint-sparse (one active row per column) classification paths.
            let mut corr_in = vec![0.0f32; rows * input_dim];
            let mut disj_in = vec![0.0f32; rows * input_dim];
            for r in 0..rows {
                for k in 0..input_dim {
                    if k % 4 == 0 {
                        corr_in[r * input_dim + k] = ((r + k + 1) as f32) * 0.125;
                    }
                    if (r + k) % 4 == 0 {
                        disj_in[r * input_dim + k] = ((r + k + 1) as f32) * 0.125;
                    }
                }
            }
            for pat in [&corr_in, &disj_in] {
                let p_ref = linear_rows_reference_v1(&linear, pat, rows);
                let p_disp = linear_rows_v1(&linear, pat, rows);
                assert_eq!(bits(&p_disp), bits(&p_ref));
            }
        }
    }

    #[test]
    #[ignore = "micro-benchmark for #909 tiled multi-row vs single-row kernels"]
    fn bench_tiled_multi_row_vs_single_row_v1() {
        let mut rng = SplitMix64::seed(0x9090_BEEF_CAFE_0001);
        for (label, input_dim, output_dim, rows, iters, pattern) in [
            (
                "net8-hidden dense (64x64, 32 rows)",
                64usize,
                HIDDEN_DIM_V1,
                32usize,
                25_000usize,
                0u8,
            ),
            (
                "w128-hidden dense (128x128, 16 rows)",
                128,
                W_HIDDEN_DIM_V1,
                16,
                15_000,
                0,
            ),
            (
                "net8-obj corr-sparse (64x85, 32 rows)",
                85,
                HIDDEN_DIM_V1,
                32,
                20_000,
                1,
            ),
            (
                "net8-act corr-sparse (64x259, 16 rows)",
                259,
                HIDDEN_DIM_V1,
                16,
                20_000,
                1,
            ),
            (
                "net8-edge corr-sparse (64x146, 48 rows)",
                146,
                HIDDEN_DIM_V1,
                48,
                10_000,
                1,
            ),
            (
                "w128-act corr-sparse (128x323, 16 rows)",
                323,
                W_HIDDEN_DIM_V1,
                16,
                10_000,
                1,
            ),
            (
                "w128-act disjoint-sparse (128x323, 16 rows)",
                323,
                W_HIDDEN_DIM_V1,
                16,
                10_000,
                2,
            ),
        ] {
            let weight: Vec<f32> = (0..output_dim * input_dim)
                .map(|_| ((rng.next_u64() as i32) as f32) * 1e-10)
                .collect();
            let bias: Vec<f32> = (0..output_dim)
                .map(|_| ((rng.next_u64() as i32) as f32) * 1e-10)
                .collect();
            let linear = LinearV1 {
                input_dim,
                output_dim,
                weight,
                bias,
                weight_t: Vec::new(),
                weight_finite: false,
            }
            .with_transposed_weight_v1();
            let mut input = vec![0.0f32; rows * input_dim];
            for r in 0..rows {
                for k in 0..input_dim {
                    let active = match pattern {
                        0 => true,
                        1 => k % 4 == 0,
                        _ => (r * input_dim + k) % 4 == 0,
                    };
                    if active {
                        input[r * input_dim + k] = ((rng.next_u64() as i32) as f32) * 1e-10;
                    }
                }
            }
            let mut single_out = vec![0.0f32; rows * output_dim];
            let mut tiled_out = vec![0.0f32; rows * output_dim];
            // Warmup & verify bit-identity
            for r in 0..rows {
                let dst = &mut single_out[r * output_dim..(r + 1) * output_dim];
                dst.copy_from_slice(&linear.bias);
                accumulate_input_major_row_v1(
                    &linear.weight_t,
                    linear.weight_finite,
                    &input[r * input_dim..(r + 1) * input_dim],
                    dst,
                );
            }
            accumulate_input_major_rows_v1(
                &linear.weight_t,
                linear.weight_finite,
                input_dim,
                output_dim,
                &linear.bias,
                &input,
                &mut tiled_out,
            );
            assert_eq!(
                single_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                tiled_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                for r in 0..rows {
                    let dst = &mut single_out[r * output_dim..(r + 1) * output_dim];
                    dst.copy_from_slice(&linear.bias);
                    accumulate_input_major_row_v1(
                        &linear.weight_t,
                        linear.weight_finite,
                        &input[r * input_dim..(r + 1) * input_dim],
                        dst,
                    );
                }
                std::hint::black_box(&single_out);
            }
            let single_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                accumulate_input_major_rows_v1(
                    &linear.weight_t,
                    linear.weight_finite,
                    input_dim,
                    output_dim,
                    &linear.bias,
                    &input,
                    &mut tiled_out,
                );
                std::hint::black_box(&tiled_out);
            }
            let tiled_ms = t1.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "{label}: single={single_ms:.2} ms, tiled={tiled_ms:.2} ms, speedup={:.2}x",
                single_ms / tiled_ms
            );
        }
    }
}
