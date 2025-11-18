import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional


class DeepseekV3MLP(nn.Module):
    def __init__(self, hidden_size=None, intermediate_size=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        self.gate_proj = nn.Linear(
            self.hidden_size,
            self.intermediate_size,
            bias=True,
        )
        self.up_proj = nn.Linear(
            self.hidden_size,
            self.intermediate_size,
            bias=True,
        )
        self.down_proj = nn.Linear(
            self.intermediate_size,
            self.hidden_size,
            bias=True,
        )
        self.act_fn = nn.SiLU()

    def forward(self, x):
        down_proj = self.down_proj(
            self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        )
        return down_proj


class DeepseekV3TopkRouter(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        top_k: int,
        n_routed_experts: int,
        routed_scaling_factor: float,
        n_group: int,
        topk_group: int,
        norm_topk_prob: bool,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.top_k = top_k
        self.n_routed_experts = n_routed_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.n_group = n_group
        self.topk_group = topk_group
        self.norm_topk_prob = norm_topk_prob
        self.scores = None
        self.router_logits = None

        self.linear_layer = nn.Linear(hidden_size, n_routed_experts)
        self.register_buffer(
            "e_score_correction_bias", torch.zeros(self.n_routed_experts)
        )

    @torch.no_grad()
    def get_topk_indices(self, scores):
        scores_for_choice = scores.view(
            -1, self.n_routed_experts
        ) + self.e_score_correction_bias.unsqueeze(0)
        group_scores = (
            scores_for_choice.view(
                -1, self.n_group, self.n_routed_experts // self.n_group
            )
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_idx = torch.topk(
            group_scores, k=self.topk_group, dim=-1, sorted=False
        )[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.n_group, self.n_routed_experts // self.n_group)
            .reshape(-1, self.n_routed_experts)
        )
        scores_for_choice = scores_for_choice.masked_fill(
            ~score_mask.bool(), 0.0
        )
        topk_indices = torch.topk(
            scores_for_choice, k=self.top_k, dim=-1, sorted=False
        )[1]
        return topk_indices

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.hidden_size)
        router_logits = self.linear_layer(hidden_states.type(torch.float32))
        scores = router_logits.sigmoid()
        self.router_logits = router_logits
        self.scores = scores
        topk_indices = self.get_topk_indices(scores)
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights /= denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights


class DeepseekV3MoE(nn.Module):
    """A mixed expert module containing shared experts."""

    def __init__(
        self,
        hidden_size: int,
        top_k: int,
        n_routed_experts: int,
        routed_scaling_factor: float,
        n_group: int,
        topk_group: int,
        norm_topk_prob: bool,
        moe_intermediate_size: int,
        n_shared_experts: int,
    ):
        super().__init__()
        self.experts = nn.ModuleList(
            [
                DeepseekV3MLP(
                    hidden_size=hidden_size,
                    intermediate_size=moe_intermediate_size,
                )
                for _ in range(n_routed_experts)
            ]
        )
        self.gate = DeepseekV3TopkRouter(
            hidden_size=hidden_size,
            top_k=top_k,
            n_routed_experts=n_routed_experts,
            routed_scaling_factor=routed_scaling_factor,
            n_group=n_group,
            topk_group=topk_group,
            norm_topk_prob=norm_topk_prob,
        )
        self.shared_experts = DeepseekV3MLP(
            hidden_size=hidden_size,
            intermediate_size=moe_intermediate_size * n_shared_experts,
        )

    def moe(
        self,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        final_hidden_states = torch.zeros_like(
            hidden_states, dtype=topk_weights.dtype
        )
        expert_mask = torch.nn.functional.one_hot(
            topk_indices, num_classes=len(self.experts)
        )
        expert_mask = expert_mask.permute(2, 0, 1)

        for expert_idx in range(len(self.experts)):
            expert = self.experts[expert_idx]
            mask = expert_mask[expert_idx]
            token_indices, weight_indices = torch.where(mask)

            if token_indices.numel() > 0:
                expert_weights = topk_weights[token_indices, weight_indices]
                expert_input = hidden_states[token_indices]
                expert_output = expert(expert_input)
                weighted_output = expert_output * expert_weights.unsqueeze(-1)
                final_hidden_states.index_add_(
                    0, token_indices, weighted_output
                )

        return final_hidden_states.type(hidden_states.dtype)

    def forward(self, hidden_states):
        residuals = hidden_states
        orig_shape = hidden_states.shape
        topk_indices, topk_weights = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        hidden_states = self.moe(
            hidden_states, topk_indices, topk_weights
        ).view(*orig_shape)
        hidden_states = hidden_states + self.shared_experts(residuals)
        return hidden_states


class MoEMLP(nn.Module):
    def __init__(
        self,
        obs_dim_dict: dict,
        module_config_dict: dict,
        num_actions: Optional[int] = None,
    ):
        super().__init__()
        self.obs_dim_dict = obs_dim_dict
        self.module_config_dict = module_config_dict
        self.num_actions = num_actions

        self.projection_dim = module_config_dict["projection_dim"]
        self.hidden_dim = module_config_dict["hidden_dim"]
        self.num_fine_experts = module_config_dict["num_fine_experts"]
        self.num_shared_experts = module_config_dict["num_shared_experts"]
        self.top_k = module_config_dict["top_k"]
        self.moe_routed_scaling_factor = module_config_dict.get(
            "moe_routed_scaling_factor", 1.0
        )
        self.moe_n_group = module_config_dict.get("moe_n_group", 1)
        self.moe_topk_group = module_config_dict.get("moe_topk_group", 1)
        self.moe_norm_topk_prob = module_config_dict.get(
            "moe_norm_topk_prob", True
        )

        self._calculate_input_dim()
        self._calculate_output_dim()

        self.clamp_actor_output = module_config_dict.get(
            "clamp_output", {}
        ).get("enabled", False)
        if self.clamp_actor_output:
            self._build_output_bounds()

        self.input_projection = nn.Linear(
            self.input_dim,
            self.projection_dim,
            bias=True,
        )

        self.gate = DeepseekV3TopkRouter(
            hidden_size=self.projection_dim,
            top_k=self.top_k,
            n_routed_experts=self.num_fine_experts,
            routed_scaling_factor=self.moe_routed_scaling_factor,
            n_group=self.moe_n_group,
            topk_group=self.moe_topk_group,
            norm_topk_prob=self.moe_norm_topk_prob,
        )
        self.experts = nn.ModuleList(
            [
                DeepseekV3MLP(
                    hidden_size=self.projection_dim,
                    intermediate_size=self.hidden_dim,
                )
                for _ in range(self.num_fine_experts)
            ]
        )
        self.shared_experts = DeepseekV3MLP(
            hidden_size=self.projection_dim,
            intermediate_size=self.hidden_dim * self.num_shared_experts,
        )

        self.output_mlp = nn.Sequential(
            nn.Linear(self.projection_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.output_dim),
        )

        self.register_buffer("router_probs", None, persistent=False)
        self.register_buffer("tokens_per_expert", None, persistent=False)

    def compute_load_balancing_loss(self) -> torch.Tensor:
        if self.router_probs is None or self.tokens_per_expert is None:
            device = next(self.parameters()).device
            return torch.tensor(0.0, device=device)

        num_tokens = self.router_probs.shape[0]
        if num_tokens == 0:
            # Avoid division by zero if batch size is zero
            device = next(self.parameters()).device
            return torch.tensor(0.0, device=device)

        # Fraction of tokens dispatched to each expert f_i
        # self.tokens_per_expert has shape [num_fine_experts]
        fraction_tokens_per_expert = (
            self.tokens_per_expert.float() / num_tokens
        )

        # Average router probability for each expert P_i
        # self.router_probs has shape [num_tokens, num_fine_experts]
        avg_router_prob_per_expert = torch.mean(self.router_probs, dim=0)

        # Compute the loss: N * sum(f_i * P_i)
        load_balancing_loss = self.num_fine_experts * torch.sum(
            fraction_tokens_per_expert * avg_router_prob_per_expert
        )

        # Multiply by the scaling factor alpha
        return load_balancing_loss

    def compute_bound_loss(self) -> torch.Tensor:
        # penalize out of bound actions

        lb_loss = (
            torch.relu(self.action_output_lb - self.output_actions)
            .square()
            .mean()
        )
        ub_loss = (
            torch.relu(self.output_actions - self.action_output_ub)
            .square()
            .mean()
        )

        return (lb_loss + ub_loss) * 0.5

    def _calculate_input_dim(self):
        input_dim = 0
        for each_input in self.module_config_dict["input_dim"]:
            if each_input in self.obs_dim_dict:
                # atomic observation type
                input_dim += self.obs_dim_dict[each_input]
            elif isinstance(each_input, (int, float)):
                input_dim += int(each_input)  # Ensure int conversion
            elif isinstance(each_input, str) and each_input.isdigit():
                input_dim += int(each_input)
            else:
                raise ValueError(f"Unknown input type: {each_input}")
        self.input_dim = input_dim

    def _build_output_bounds(self):
        default_dof_pos = torch.tensor(
            [
                self.module_config_dict.clamp_output.default_dof_pos_dict[dof]
                for dof in self.module_config_dict.clamp_output.dof_order
            ]
        )
        action_scale = self.module_config_dict.clamp_output.action_scale
        lb = (
            torch.tensor(self.module_config_dict.clamp_output.raw_lower_bound)
            - default_dof_pos
        ) / action_scale
        ub = (
            torch.tensor(self.module_config_dict.clamp_output.raw_upper_bound)
            - default_dof_pos
        ) / action_scale

        self.register_buffer("action_output_lb", lb[None, :])
        self.register_buffer("action_output_ub", ub[None, :])

    def _calculate_output_dim(self):
        output_dim = 0
        for each_output in self.module_config_dict["output_dim"]:
            assert isinstance(each_output, int), (
                f"Output dim placeholder not replaced: {each_output}"
            )
            output_dim += each_output
        self.output_dim = output_dim

    def moe(
        self,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        final_hidden_states = torch.zeros_like(hidden_states)
        tokens_per_expert = torch.zeros(
            self.num_fine_experts,
            device=hidden_states.device,
            dtype=torch.long,
        )
        expert_mask = torch.nn.functional.one_hot(
            topk_indices, num_classes=self.num_fine_experts
        )
        expert_mask = expert_mask.permute(2, 0, 1)
        for expert_idx in range(self.num_fine_experts):
            expert = self.experts[expert_idx]
            mask = expert_mask[expert_idx]
            token_indices, topk_pos_indices = torch.where(mask)
            if token_indices.numel() > 0:
                tokens_per_expert[expert_idx] = token_indices.numel()
                expert_weights = topk_weights[token_indices, topk_pos_indices]
                expert_input = hidden_states[token_indices]
                expert_output = expert(expert_input)
                weighted_output = expert_output * expert_weights.unsqueeze(-1)
                final_hidden_states.index_add_(
                    0, token_indices, weighted_output
                )

        self.tokens_per_expert = tokens_per_expert
        return final_hidden_states.type(hidden_states.dtype)

    def forward(self, x: torch.Tensor):
        assert x.ndim == 2, (
            f"Expected input shape [B, D_in], but got {x.shape}"
        )
        projected_x = self.input_projection(x)
        residuals = projected_x
        topk_indices, topk_weights = self.gate(projected_x)
        self.router_probs = F.softmax(
            self.gate.router_logits,
            dim=-1,
            dtype=torch.float32,
        )
        routed_output = self.moe(projected_x, topk_indices, topk_weights)
        shared_output = self.shared_experts(residuals)
        combined_hidden = routed_output + shared_output
        self.output_actions = self.output_mlp(combined_hidden)

        if self.clamp_actor_output:
            # self.output_actions = self.output_actions.clamp(
            #     min=self.action_output_lb,
            #     max=self.action_output_ub,
            # )
            self.bound_loss = self.compute_bound_loss()

        return self.output_actions
