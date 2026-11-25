# Copyright 2026 the HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict

from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig
from ...masking_utils import create_recurrent_attention_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_outputs import (
    BaseModelOutputWithPooling,
    MoeModelOutputWithPast,
    MultimodalMoeBaseModelOutputWithPast,
)
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ...utils.generic import (
    get_max_seqlen,
    is_flash_attention_requested,
)
from ..deepseek_v4.modeling_deepseek_v4 import DeepseekV4GroupedLinear, DeepseekV4TopKRouter
from ..glm5_next.configuration_glm5_next import Glm5NextConfig, Glm5NextVisionConfig
from ..glm5_next.image_processing_glm5_next import Glm5NextImageProcessor, Glm5NextImageProcessorKwargs
from ..glm5_next.modeling_glm5_next import (
    Glm5NextForConditionalGeneration,
    Glm5NextModel,
    Glm5NextPreTrainedModel,
    Glm5NextRMSNorm,
    Glm5NextTextAttention,
    Glm5NextTextDecoderLayer,
    Glm5NextTextExperts,
    Glm5NextTextForgetGate,
    Glm5NextTextLinearAttention,
    Glm5NextTextMLP,
    Glm5NextTextModel,
    Glm5NextTextMoE,
    Glm5NextTextRMSNorm,
    Glm5NextTextRMSNormGated,
    Glm5NextTextUnweightedRMSNorm,
    Glm5NextVisionAttention,
    Glm5NextVisionBlock,
    Glm5NextVisionMLP,
    Glm5NextVisionModel,
    Glm5NextVisionPatchEmbed,
    Glm5NextVisionPatchMerger,
    Glm5NextVisionRotaryEmbedding,
    apply_rotary_pos_emb_vision,
    eager_attention_forward,
)
from ..glm5_next.processing_glm5_next import Glm5NextProcessor
from ..glm5_next.video_processing_glm5_next import Glm5NextVideoProcessor, Glm5NextVideoProcessorInitKwargs
from ..glm_moe_dsa.modeling_glm_moe_dsa import (
    GlmMoeDsaForCausalLM,
    GlmMoeDsaIndexer,
    prepare_indexer_keys,
    select_indexer_tokens,
)
from ..qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextNGramEmbedding, Qwen4ExpTextPLELayer


@auto_docstring(checkpoint="louzongzhi/Shensi-Flash")
@strict
class ShensiTextConfig(PreTrainedConfig):
    model_type = "shensi_text"

    base_config_key = "text_config"

    attribute_map = {"num_local_experts": "n_routed_experts"}
    base_model_tp_plan = {
        "layers.*.self_attn.q_b_proj": "colwise",
        "layers.*.self_attn.kv_a_proj_with_mqa": "mla_kv_a_proj",
        "layers.*.self_attn.kv_b_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.shared_experts.gate_proj": "colwise",
        "layers.*.mlp.shared_experts.up_proj": "colwise",
        "layers.*.mlp.shared_experts.down_proj": "rowwise",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }
    base_model_ep_plan = {
        "layers.*.mlp.experts.gate_up_proj": "grouped_gemm",
        "layers.*.mlp.experts.down_proj": "grouped_gemm",
        "layers.*.mlp.experts": "ep_dispatch_experts",
    }

    vocab_size: int = 154880
    hidden_size: int = 4096
    intermediate_size: int = 12288
    moe_intermediate_size: int = 2048
    num_hidden_layers: int = 45
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 0

    q_lora_rank: int = 1536
    qk_rope_head_dim: int = 0
    kv_deepemb_rank: int = 32
    v_head_dim: int = 256
    qk_nope_head_dim: int = 256
    o_lora_rank: int = 1024
    o_groups: int = 8
    attention_bias: bool = False
    attention_dropout: float | int = 0.0

    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    index_k_deepemb_rank: int = 32
    layer_types: list[str] | None = None
    # `"full"` runs the indexer, `"shared"` reuses the previous full layer's index mask.
    indexer_types: list[str] | None = None

    linear_num_heads: int = 64
    linear_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    linear_lower_bound: float | None = -5.0

    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6

    n_routed_experts: int = 288
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    scoring_func: str = "sqrtsoftplus"
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 2.5
    moe_latent_size: int = 1024
    output_router_logits: bool = False
    router_aux_loss_coef: float = 0.001

    hidden_act: str = "silu"
    swiglu_limit: float = 10.0
    mlp_layer_types: list[str] | None = None
    mlp_deepemb_rank: int = 32

    max_position_embeddings: int = 1048576
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-5
    use_cache: bool = True
    pad_token_id: int | None = 154820
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads

        if self.mlp_layer_types is None:
            self.mlp_layer_types = ["dense"] * min(3, self.num_hidden_layers) + ["sparse"] * (
                self.num_hidden_layers - 3
            )

        if self.layer_types is None:
            kda_layers = [idx for idx in range(self.num_hidden_layers) if idx % 4 != 3]
            self.layer_types = [
                "linear_attention" if layer_idx in kda_layers else "indexed_attention"
                for layer_idx in range(self.num_hidden_layers)
            ]
        self.layer_types = [
            "indexed_attention" if layer_type == "full_attention" else layer_type for layer_type in self.layer_types
        ]

        # Per-layer indexer mode: a pattern (e.g. `"FSSF..."`) overrides the freq/offset schedule.
        if self.indexer_types is None:
            pattern = kwargs.get("index_topk_pattern")
            if pattern is not None:
                self.indexer_types = (
                    [{"F": "full", "S": "shared"}[c] for c in pattern] if isinstance(pattern, str) else list(pattern)
                )
            else:
                freq = max(kwargs.get("index_topk_freq", 1), 1)
                offset = kwargs.get("index_skip_topk_offset", 2)
                self.indexer_types = [
                    "full" if (max(i - offset + 1, 0) % freq) == 0 else "shared" for i in range(self.num_hidden_layers)
                ]

        # Convert dict to attributes (if given)
        if (linear_attn_dict := kwargs.get("linear_attn_config")) is not None:
            self.linear_head_dim = linear_attn_dict.get("head_dim", self.linear_head_dim)
            self.linear_num_heads = linear_attn_dict.get("num_heads", self.linear_num_heads)
            self.linear_conv_kernel_dim = linear_attn_dict.get("short_conv_kernel_size", self.linear_conv_kernel_dim)
            self.linear_lower_bound = linear_attn_dict.get("gate_lower_bound", self.linear_lower_bound)

            # Additional lower bound logic as per original dict
            if linear_attn_dict.get("safe_gate", True) and self.linear_lower_bound is None:
                self.linear_lower_bound = -5.0

        # NOTE: this forces an intentional override as we have the convention of head_dim being the RoPE based dim
        kwargs.pop("head_dim", None)
        self.head_dim = self.qk_rope_head_dim
        self.qk_head_dim = self.qk_rope_head_dim + self.qk_nope_head_dim

        super().__post_init__(**kwargs)


class ShensiVisionConfig(Glm5NextVisionConfig):
    pass


class ShensiConfig(Glm5NextConfig):
    pass


class ShensiTextCache(DynamicCache):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.token_ids: torch.LongTensor | None = None

    def update_input_ids(self, input_ids: torch.LongTensor) -> torch.LongTensor:
        """
        Update the token-id history by concatenation, and return the full token-id history.

        Args:
            input_ids (`torch.Tensor`): New token ids, shape `[batch_size, seq_len]`.

        Returns:
            `torch.Tensor`: The full cached token ids, shape `[batch_size, kv_length]`.
        """
        self.token_ids = torch.cat([self.token_ids, input_ids], dim=1)
        return self.token_ids

    def reset(self) -> None:
        super().reset()
        self.token_ids = None

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        super().reorder_cache(beam_idx)
        if self.token_ids is not None:
            self.token_ids = self.token_ids.index_select(0, beam_idx.to(self.token_ids.device))

    def crop(self, tokens_to_remove: int) -> None:
        super().crop(tokens_to_remove)
        if tokens_to_remove == 0:
            return
        if self.token_ids is not None:
            self.token_ids = self.token_ids[..., : -abs(tokens_to_remove)]

    def batch_repeat_interleave(self, repeats: int) -> None:
        super().batch_repeat_interleave(repeats)
        if self.token_ids is not None:
            self.token_ids = self.token_ids.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        super().batch_select_indices(indices)
        if self.token_ids is not None:
            self.token_ids = self.token_ids[indices, ...]


class ShensiTextRMSNorm(Glm5NextTextRMSNorm):
    pass


class ShensiTextUnweightedRMSNorm(Glm5NextTextUnweightedRMSNorm):
    pass


class ShensiTextRMSNormGated(Glm5NextTextRMSNormGated):
    pass


class ShensiTextIndexer(GlmMoeDsaIndexer):
    """
    DeepSeek Sparse Attention (DSA) indexer with **extremely small keys cache** for Shensi-V1.

    **Cache strategy**: the indexer key cache lives on the per-layer `DynamicIndexedLayer` (or the
    `StaticIndexedLayer` for static caches) inside the shared cache, accessed via
    `cache.update_indexer()`.
    """

    def __init__(self, config, layer_idx: int):
        nn.Module.__init__()
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        self.layer_idx = layer_idx
        self.softmax_scale = self.head_dim**-0.5

        self.wq_b = nn.Linear(config.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk_a = nn.Linear(config.hidden_size, config.index_k_deepemb_rank, bias=False)
        self.wk_b = nn.Linear(config.index_k_deepemb_rank, self.head_dim, bias=False)
        self.k_emb = nn.Embedding(config.vocab_size, self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_resid: torch.Tensor,
        input_ids: torch.LongTensor,
        attention_mask: torch.BoolTensor,
        cache: Cache | None,
    ) -> torch.LongTensor:
        """
        Selects the top-k tokens per query for DeepSeek Sparse Attention (DSA).

        Args:
            hidden_states: Input hidden states `[B, S, hidden_size]`.
            q_resid: Query residual from `q_a_layernorm(q_a_proj(x))`, shape `[B, S, q_lora_rank]`.
            input_ids: Full token-id history (cached prefix + new tokens), shape `[batch_size, kv_length]`.
            attention_mask: Boolean mask `[B, q_len, kv_length]` with causality and padding merged, built in `ShensiTextModel.forward`.
            cache: Cache object containing the indexer state cache for this layer.

        Returns:
            `torch.Tensor`: the `int32` top-k token indices of shape `[B, S, topk]` (or `[B, S, 2*topk - 1]` with tail).
            The eager / SDPA paths turn these into an additive sparse mask.
        """
        batch_size, seq_len, _ = hidden_states.shape

        q = self.wq_b(q_resid).view(batch_size, seq_len, self.n_heads, self.head_dim)
        k_latent = self.wk_a(hidden_states)

        if cache is not None:
            k_latent = cache.update_compressed_states(k_latent, self.layer_idx, attention_mask, seq_len)
        k = self.k_norm(self.wk_b(k_latent) * self.k_emb(input_ids))

        # Get the raw tokens
        k = prepare_indexer_keys(k, attention_mask)

        # Score each token
        scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))
        scores = F.relu(scores * self.softmax_scale)

        weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float()
        weights = weights * self.n_heads**-0.5
        scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)

        # Convert selection back to its token indices
        return select_indexer_tokens(scores, attention_mask, self.index_topk)


class ShensiTextGroupedLinear(DeepseekV4GroupedLinear):
    """Block-diagonal grouped linear used by the grouped output projection"""

    pass


def exclusive_self_attention(
    attn_output: torch.Tensor,
    v_full: torch.Tensor,
) -> torch.Tensor:
    r"""
    Removes the component of each attention output along its own value vector, as described in Exclusive
    Self Attention.

    See Exclusive Self Attention (https://arxiv.org/abs/2603.09078) for more details. This function implements
    z_i = y_i - (y_i . v_i / ||v_i||^2) * v_i, re-projecting each attention output into the subspace
    orthogonal to the current token, so attention only aggregates information the residual stream cannot
    already supply.

    Args:
        attn_output (`torch.Tensor` of shape [batch_size, num_heads, q_length, v_head_dim]):
            Attention outputs for the current step; `q_length` is 1 during decoding.
        v_full (`torch.Tensor` of shape [batch_size, num_kv_heads, kv_length, v_head_dim]):
            Full value sequence including any cached prefix; `kv_length` must be at least `q_length`
            (always true under causal attention), and the last `q_length` positions are aligned with the
            current queries.

    Returns:
        The re-projected attention outputs, same shape and dtype as `attn_output`.
    """
    num_heads, q_length, head_dim = attn_output.shape[1:]
    num_kv_heads, kv_length = v_full.shape[1], v_full.shape[2]

    # The current queries are always the last q_length positions of the KV
    # sequence, so this slice is each query's own value vector.
    v_self = v_full[:, :, kv_length - q_length :, :]

    # Broadcast shared KV heads to the number of query heads; no-op when
    # they already match.
    if num_kv_heads != num_heads:
        v_self = v_self.repeat_interleave(num_heads // num_kv_heads, dim=1)

    # Cast to the output dtype to support mixed-precision caches. The floor
    # is dtype-derived instead of a fixed constant: exactly-zero value rows
    # normalize to zero, so nothing is subtracted for them.
    v_hat = F.normalize(
        v_self.to(attn_output.dtype),
        dim=-1,
        eps=torch.finfo(attn_output.dtype).smallest_normal,
    )

    # normalize already divides by ||v||, so the projection formula needs
    # no separate normalization step.
    return attn_output - ((attn_output * v_hat).sum(dim=-1, keepdim=True) * v_hat)


class ShensiTextAttention(Glm5NextTextAttention):
    """
    DeepSeek Sparse Attention (DSA) extended with **extremely small KV cache** for Shensi-V1.

    `config.indexer_types[layer_idx]` decides whether this layer runs its own indexer (`"full"`) or reuses the previous
    full layer's top-k selection (`"shared"`). `next_skip_topk` signals that the *next* layer will reuse this layer's
    top-k, so it is propagated upward via `prev_topk_indices`.
    """

    def __init__(self, config: ShensiTextConfig, layer_idx: int):
        nn.Module.__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.is_causal = True

        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.num_key_value_groups = self.num_heads // config.num_key_value_heads
        self.scaling = self.qk_head_dim ** (-0.5)

        self.q_lora_rank = config.q_lora_rank
        self.kv_deepemb_rank = config.kv_deepemb_rank

        self.skip_topk = config.indexer_types[layer_idx] == "shared"
        self.next_skip_topk = (
            not self.skip_topk and config.indexer_types[min(layer_idx + 1, len(config.indexer_types) - 1)] == "shared"
        )

        self.q_a_proj = nn.Linear(self.hidden_size, self.q_lora_rank, bias=config.attention_bias)
        self.q_a_norm = ShensiTextRMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * (self.qk_head_dim + self.v_head_dim), bias=False)
        self.q_b_norm = ShensiTextUnweightedRMSNorm(eps=config.rms_norm_eps)

        self.kv_a_proj = nn.Linear(self.hidden_size, self.kv_deepemb_rank, bias=False)
        self.kv_b_proj = nn.Linear(self.kv_deepemb_rank, self.v_head_dim, bias=False)
        self.kv_emb = nn.Embedding(config.vocab_size, self.v_head_dim)
        self.kv_norm = ShensiTextRMSNorm(self.v_head_dim, eps=config.rms_norm_eps)

        self.o_a_proj = ShensiTextGroupedLinear(
            self.num_heads * self.v_head_dim // config.o_groups,
            config.o_groups * config.o_lora_rank,
            config.o_groups,
        )
        self.o_b_proj = nn.Linear(config.o_groups * config.o_lora_rank, self.hidden_size, bias=False)

        self.indexer = None if self.skip_topk else ShensiTextIndexer(config, layer_idx)

    def expand_kv(self):
        raise AttributeError()

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None,
        cache: Cache | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        batch_size, seq_length = hidden_states.shape[:-1]
        query_shape = (batch_size, seq_length, -1, self.qk_head_dim)

        # LoRA based path is guaranteed based on the config validation
        q_resid = self.q_a_norm(self.q_a_proj(hidden_states))
        q, gate = torch.split(
            self.q_b_proj(q_resid),
            [self.num_heads * self.qk_head_dim, self.num_heads * self.v_head_dim],
            dim=-1,
        )
        q = self.q_b_norm(q.view(query_shape).transpose(1, 2))
        gate = gate.view(batch_size, seq_length, self.num_heads, self.v_head_dim)

        kv_latent = self.kv_a_proj(hidden_states).view(batch_size, 1, seq_length, self.kv_deepemb_rank)

        # Cache read / write is performed while latent KV is still compressed
        if cache is not None:
            kv_latent = cache.update(kv_latent, kv_latent, self.layer_idx, kwargs=kwargs)[0]

        kv = self.kv_norm(self.kv_b_proj(kv_latent) * self.kv_emb(input_ids)).transpose(1, 2)

        if self.indexer is not None:
            topk_indices = self.indexer(
                hidden_states=hidden_states,
                q_resid=q_resid,
                input_ids=input_ids,
                attention_mask=attention_mask,
                cache=cache,
            )
        else:
            if prev_topk_indices is None:
                raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
            topk_indices = prev_topk_indices

        attention_mask = self.build_attention_mask_from_topk(
            topk_indices=topk_indices,
            query_states=q,
            kv_length=kv.shape[2],
        )

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        attn_output, attn_weights = attention_interface(
            self,
            q,
            kv,
            kv,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = exclusive_self_attention(attn_output, kv)
        attn_output = attn_output.reshape(batch_size, seq_length, self.num_heads, self.v_head_dim).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)

        grouped = attn_output.reshape(batch_size, seq_length, self.config.o_groups, -1)
        grouped = self.o_a_proj(grouped).flatten(2)
        output = self.o_b_proj(grouped)
        return output, attn_weights, topk_indices if self.next_skip_topk else None


class ShensiTextForgetGate(Glm5NextTextForgetGate):
    pass


class ShensiTextLinearAttention(Glm5NextTextLinearAttention):
    pass


class ShensiTextMLP(Glm5NextTextMLP):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        del self.act_fn
        self.activation = "relu2"
        # Refer: https://www.rwkv.cn/docs/RWKV-Wiki/RWKV-Architecture#rwkv-8-de for more details.
        self.token_shift = nn.Parameter(torch.zeros(self.hidden_size))
        self.deepemb_rank = config.mlp_deepemb_rank
        self.deepemb = nn.Embedding(config.vocab_size, self.deepemb_rank**2)
        self.deepemb_down_proj = nn.Linear(self.hidden_size, self.deepemb_rank, bias=False)
        self.deepemb_up_proj = nn.Linear(self.deepemb_rank, self.intermediate_size, bias=False)
        self.deepemb_bias = nn.Parameter(torch.ones(self.intermediate_size))

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.LongTensor) -> torch.Tensor:
        h = hidden_states + (hidden_states.roll(1, dims=1) - hidden_states) * self.token_shift
        gate = ACT2FN[self.activation](self.gate_proj(h).clamp(max=self.swiglu_limit))
        up = self.up_proj(h).clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        matrices = self.deepemb(input_ids).unflatten(-1, (self.deepemb_rank, self.deepemb_rank))
        scale = self.deepemb_up_proj(self.deepemb_down_proj(h) @ matrices) + self.deepemb_bias
        return self.down_proj(gate * up * scale)


class ShensiTextTopkRouter(DeepseekV4TopKRouter):
    pass


class ShensiTextExperts(Glm5NextTextExperts):
    def __init__(self, config: ShensiTextConfig):
        super().__init__()
        self.hidden_dim = config.moe_latent_size


class ShensiTextMoE(Glm5NextTextMoE):
    def __init__(self, config: ShensiTextConfig):
        super().__init__()
        self.fc1_latent_proj = nn.Linear(config.hidden_size, config.moe_latent_size, bias=False)
        self.fc2_latent_proj = nn.Linear(config.moe_latent_size, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.LongTensor) -> torch.Tensor:
        residuals = hidden_states
        orig_shape = hidden_states.shape
        _, topk_weights, topk_indices = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        # latent projection
        hidden_states = self.fc1_latent_proj(hidden_states)
        hidden_states = self.experts(hidden_states, topk_indices, topk_weights)
        hidden_states = self.fc2_latent_proj(hidden_states)

        hidden_states = hidden_states.view(*orig_shape)
        hidden_states = hidden_states + self.shared_experts(residuals, input_ids)
        return hidden_states


class ShensiTextNGramEmbedding(Qwen4ExpTextNGramEmbedding):
    pass


class ShensiTextPLELayer(Qwen4ExpTextPLELayer):
    pass


class ShensiTextDecoderLayer(Glm5NextTextDecoderLayer):
    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        dtype = hidden_states.dtype

        residual = hidden_states
        post, comb, hidden_states = self.attn_hc(hidden_states)
        # Self attn
        hidden_states = self.input_layernorm(hidden_states)
        topk_indices = None
        if self.block_type == "linear_attention":
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                **kwargs,
            )
        else:
            hidden_states, _, topk_indices = self.self_attn(
                hidden_states=hidden_states,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                prev_topk_indices=prev_topk_indices,
                **kwargs,
            )
        hidden_states = post.to(dtype).unsqueeze(-1) * hidden_states.unsqueeze(-2) + torch.matmul(
            comb.to(dtype).transpose(-1, -2), residual
        )

        residual = hidden_states
        post, comb, hidden_states = self.ffn_hc(hidden_states)
        # Feed forward
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, input_ids)
        hidden_states = post.to(dtype).unsqueeze(-1) * hidden_states.unsqueeze(-2) + torch.matmul(
            comb.to(dtype).transpose(-1, -2), residual
        )

        return hidden_states, topk_indices


class ShensiPreTrainedModel(Glm5NextPreTrainedModel):
    pass


class ShensiTextModel(Glm5NextTextModel):
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        if input_ids is None:
            raise ValueError("You must specify exactly input_ids")

        if use_cache and cache is None:
            cache = ShensiTextCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache is not None:
            if cache.token_ids is None:
                cache.token_ids = input_ids.clone()
            else:
                input_ids = cache.update_input_ids(input_ids)

        past_seen = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            linear_mask = create_recurrent_attention_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache=cache,
            )

            kv_length = past_seen + inputs_embeds.shape[1]
            pos = torch.arange(kv_length, device=inputs_embeds.device)
            causal = pos <= pos[past_seen:, None]
            if self.padding_idx is not None:
                indexed_mask = causal[None] & input_ids.ne(self.padding_idx)[:, None]
            else:
                indexed_mask = causal[None]

            causal_mask_mapping = {
                "indexed_attention": indexed_mask,
                "linear_attention": linear_mask,
            }

        hidden_states = inputs_embeds.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()

        topk_indices = None
        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states, topk_indices = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_ids=position_ids,
                # Key change using NoPE
                position_embeddings=None,
                input_ids=input_ids,
                cache=cache,
                prev_topk_indices=topk_indices,
                **kwargs,
            )

        hidden_states = self.norm(self.hc_head(hidden_states))
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)


class ShensiForCausalLM(GlmMoeDsaForCausalLM, ShensiPreTrainedModel):
    def __init__(self, config: ShensiTextConfig):
        super().__init__(config)
        self.model = ShensiTextModel(config)


class ShensiRMSNorm(Glm5NextRMSNorm):
    pass


class ShensiVisionPatchEmbed(Glm5NextVisionPatchEmbed):
    pass


class ShensiVisionRotaryEmbedding(Glm5NextVisionRotaryEmbedding):
    pass


class ShensiVisionAttention(Glm5NextVisionAttention):
    def __init__(self, config: ShensiVisionConfig) -> None:
        super().__init__()
        self.lambda_q1 = nn.Parameter(torch.zeros(self.num_heads, self.head_dim, dtype=torch.float32))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.num_heads, self.head_dim, dtype=torch.float32))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.num_heads, self.head_dim, dtype=torch.float32))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.num_heads, self.head_dim, dtype=torch.float32))
        self.lambda_init = nn.Buffer(torch.tensor(0.8 - 0.6 * math.exp(-0.3 * self.layer_idx)), persistent=False)
        self.diff_norm = nn.GroupNorm(self.num_heads, self.dim)
        self.diff_out_norm = ShensiRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_seqlen: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]

        qkv = self.qkv(hidden_states).reshape(seq_length, 5 * self.num_heads, self.head_dim)
        query_states, key_states, value_states = qkv.split(
            [2 * self.num_heads, 2 * self.num_heads, self.num_heads], dim=1
        )

        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)

        q1, q2 = query_states.chunk(2, dim=1)
        k1, k2 = key_states.chunk(2, dim=1)

        cos, sin = position_embeddings
        q1, k1 = apply_rotary_pos_emb_vision(q1, k1, cos, sin)
        q2, k2 = apply_rotary_pos_emb_vision(q2, k2, cos, sin)

        q1, q2, k1, k2, value_states = [t.transpose(0, 1).unsqueeze(0) for t in (q1, q2, k1, k2, value_states)]

        attn1 = self._attention_forward(q1, k1, value_states, cu_seqlens, max_seqlen, **kwargs)
        attn2 = self._attention_forward(q2, k2, value_states, cu_seqlens, max_seqlen, **kwargs)
        lam = (
            torch.exp(torch.sum(self.lambda_q1.float() * self.lambda_k1.float(), dim=-1))
            - torch.exp(torch.sum(self.lambda_q2.float() * self.lambda_k2.float(), dim=-1))
            + self.lambda_init
        )

        diff = (attn1 - lam.reshape(1, 1, self.num_heads, 1).to(attn2.dtype) * attn2).reshape(seq_length, -1)
        diff = self.diff_out_norm(self.diff_norm(diff).view(seq_length, self.num_heads, self.head_dim))

        attn_output = self.proj(diff.reshape(seq_length, -1).contiguous())
        return attn_output

    def _attention_forward(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int | None = None,
        **kwargs,
    ):
        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        if is_flash_attention_requested(self.config):
            # Flash Attention: Use cu_seqlens for variable length attention
            max_seqlen = get_max_seqlen(cu_seqlens, self.config, kwargs={"max_seqlen": max_seqlen})
            attn_output, _ = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask=None,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                is_causal=False,
                **kwargs,
            )
        else:
            # Other implementations: Process each chunk separately
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            splits = [
                torch.split(tensor, lengths.tolist(), dim=2) for tensor in (query_states, key_states, value_states)
            ]

            attn_outputs = [
                attention_interface(
                    self,
                    q,
                    k,
                    v,
                    attention_mask=None,
                    scaling=self.scaling,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    is_causal=False,
                    **kwargs,
                )[0]
                for q, k, v in zip(*splits)
            ]
            attn_output = torch.cat(attn_outputs, dim=1)
        return attn_output


class ShensiVisionMLP(Glm5NextVisionMLP):
    pass


class ShensiVisionBlock(Glm5NextVisionBlock):
    pass


class ShensiVisionPatchMerger(Glm5NextVisionPatchMerger):
    pass


class ShensiVisionModel(Glm5NextVisionModel):
    pass


class ShensiModel(Glm5NextModel):
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | MultimodalMoeBaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if (pixel_values is not None or pixel_values_videos is not None) and mm_encoder_outputs is not None:
            raise ValueError(
                "You cannot specify both pixel_values/pixel_values_videos and mm_encoder_outputs at the same time"
            )

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        mm_encoder_outputs = mm_encoder_outputs if mm_encoder_outputs is not None else {}
        if mm_encoder_outputs.get("image") is None and pixel_values is not None:
            mm_encoder_outputs["image"] = self.get_image_features(
                pixel_values, image_grid_thw, return_dict=True, **kwargs
            )

        if mm_encoder_outputs.get("video") is None and pixel_values_videos is not None:
            mm_encoder_outputs["video"] = self.get_video_features(
                pixel_values_videos, video_grid_thw, return_dict=True, **kwargs
            )

        if mm_encoder_outputs.get("image") is not None:
            image_embeds = torch.cat(mm_encoder_outputs["image"].pooler_output, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if mm_encoder_outputs.get("video") is not None:
            video_embeds = torch.cat(mm_encoder_outputs["video"].pooler_output, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        outputs = self.language_model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

        # Only change is the output type to Moe
        return MultimodalMoeBaseModelOutputWithPast(
            **outputs, image_outputs=mm_encoder_outputs.get("image"), video_outputs=mm_encoder_outputs.get("video")
        )


class ShensiForConditionalGeneration(Glm5NextForConditionalGeneration):
    pass


class ShensiImageProcessorKwargs(Glm5NextImageProcessorKwargs):
    pass


class ShensiImageProcessor(Glm5NextImageProcessor):
    pass


class ShensiVideoProcessorInitKwargs(Glm5NextVideoProcessorInitKwargs):
    pass


class ShensiVideoProcessor(Glm5NextVideoProcessor):
    pass


class ShensiProcessor(Glm5NextProcessor):
    pass


__all__ = [
    "ShensiConfig",
    "ShensiTextConfig",
    "ShensiVisionConfig",
    "ShensiPreTrainedModel",
    "ShensiTextModel",
    "ShensiVisionModel",
    "ShensiModel",
    "ShensiForConditionalGeneration",
    "ShensiImageProcessor",
    "ShensiVideoProcessor",
    "ShensiProcessor",
]
