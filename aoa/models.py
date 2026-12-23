"""Neural utility models extracted from the research implementation."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

HIDDEN = 128
RATE_DEPTHS = (2, 4, 6)
RESIDUAL_FRACTION = 0.35

class TemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=5,
            padding=2 * dilation,
            dilation=dilation,
            groups=channels,
        )
        self.pointwise = nn.Conv1d(channels, 2 * channels, kernel_size=1)
        self.output = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.pointwise(self.depthwise(F.silu(self.norm(x))))
        value, gate = hidden.chunk(2, dim=1)
        return x + self.output(value * torch.sigmoid(gate))

class StructuredMarginalUtility(nn.Module):
    def __init__(
        self,
        input_channels: int,
        hidden: int = HIDDEN,
        max_stages: int = 8,
        target_depths: tuple[int, ...] = RATE_DEPTHS,
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.hidden = hidden
        self.max_stages = max_stages
        self.target_depths = tuple(target_depths)
        self.input = nn.Conv1d(input_channels, hidden, kernel_size=1)
        self.rate_film = nn.Sequential(
            nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, 2 * hidden)
        )
        self.blocks = nn.Sequential(
            *(TemporalBlock(hidden, dilation) for dilation in (1, 2, 4, 8))
        )
        self.rate_heads = nn.ModuleDict(
            {
                str(depth): nn.Conv1d(hidden, max_stages - 1, kernel_size=1)
                for depth in self.target_depths
            }
        )
        for head in self.rate_heads.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, q1: torch.Tensor, target_depth: torch.Tensor) -> torch.Tensor:
        hidden = self.input(q1)
        rate = ((target_depth.float() - 1.0) / (self.max_stages - 1.0)).view(-1, 1)
        scale, shift = self.rate_film(rate).chunk(2, dim=1)
        hidden = hidden * (1.0 + 0.1 * torch.tanh(scale).unsqueeze(-1))
        hidden = hidden + shift.unsqueeze(-1)
        hidden = self.blocks(hidden)
        output = torch.empty(
            q1.shape[0], self.max_stages - 1, q1.shape[-1],
            dtype=hidden.dtype, device=hidden.device,
        )
        assigned = torch.zeros(q1.shape[0], dtype=torch.bool, device=hidden.device)
        for depth in self.target_depths:
            mask = target_depth.round().long() == depth
            if mask.any():
                output[mask] = self.rate_heads[str(depth)](hidden[mask])
                assigned |= mask
        if not bool(assigned.all()):
            raise ValueError("unsupported target depth")
        return output

def structured_score_table(
    model: StructuredMarginalUtility,
    q1_normalized: torch.Tensor,
    target_depth: torch.Tensor,
    base_scores: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add bounded marginal corrections to the frozen endpoint utility."""
    raw = model(q1_normalized, target_depth)
    base_marginal = base_scores[:, :, 1:] - base_scores[:, :, :-1]
    scale = base_marginal.flatten(1).std(dim=1, unbiased=False).clamp_min(1e-4)
    correction = (
        RESIDUAL_FRACTION
        * scale[:, None, None]
        * torch.tanh(raw.transpose(1, 2))
    )
    total_marginal = base_marginal + correction
    depth_scores = torch.cat(
        (
            base_scores[:, :, :1],
            base_scores[:, :, :1] + total_marginal.cumsum(dim=2),
        ),
        dim=2,
    )
    return depth_scores, total_marginal

def candidate_path_scores(
    depth_scores: torch.Tensor, candidate_schedules: torch.Tensor
) -> torch.Tensor:
    expanded = depth_scores[:, None].expand(-1, candidate_schedules.shape[1], -1, -1)
    selected = expanded.gather(
        3, (candidate_schedules.long() - 1).unsqueeze(-1)
    ).squeeze(-1)
    return selected.sum(dim=2)

def structured_loss(
    path_scores: torch.Tensor,
    pesq_scores: torch.Tensor,
    marginal_utility: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    centered_path = path_scores - path_scores.mean(dim=1, keepdim=True)
    path_z = centered_path / centered_path.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
    centered_pesq = pesq_scores - pesq_scores.mean(dim=1, keepdim=True)
    pesq_z = centered_pesq / centered_pesq.std(dim=1, keepdim=True, unbiased=False).clamp_min(0.005)
    target = torch.softmax(
        (pesq_scores - pesq_scores.max(dim=1, keepdim=True).values) / 0.02,
        dim=1,
    )
    listwise = -(target * torch.log_softmax(path_z, dim=1)).sum(dim=1).mean()
    regression = F.smooth_l1_loss(path_z, pesq_z)
    utility_scale = marginal_utility.detach().abs().mean().clamp_min(1e-4)
    diminishing = F.relu(
        marginal_utility[:, :, 1:] - marginal_utility[:, :, :-1]
    ).mean() / utility_scale
    nonnegative = F.relu(-marginal_utility).mean() / utility_scale
    total = listwise + 0.25 * regression + 0.02 * diminishing + 0.01 * nonnegative
    return total, {
        "listwise": listwise,
        "regression": regression,
        "diminishing": diminishing,
        "nonnegative": nonnegative,
    }

class ResidualCostBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=5,
            dilation=dilation,
            padding=2 * dilation,
        )
        self.proj = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj(F.silu(self.conv(F.silu(self.norm(x)))))

class RateConditionedDepthCostController(nn.Module):
    def __init__(
        self, input_channels: int, num_depths: int, hidden_channels: int = 96
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.num_depths = num_depths
        self.hidden_channels = hidden_channels
        self.input = nn.Conv1d(input_channels, hidden_channels, kernel_size=1)
        # The target mean depth is already carried by the fixed-depth bitstream
        # header. FiLM exposes that shared operating point to the scheduler without
        # adding per-frame side information.
        self.rate_film = nn.Sequential(
            nn.Linear(1, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, 2 * hidden_channels),
        )
        self.blocks = nn.Sequential(
            ResidualCostBlock(hidden_channels, 1),
            ResidualCostBlock(hidden_channels, 2),
            ResidualCostBlock(hidden_channels, 4),
        )
        self.output = nn.Conv1d(hidden_channels, num_depths, kernel_size=1)

    def normalized_rate(self, target_depth: torch.Tensor) -> torch.Tensor:
        denominator = max(self.num_depths - 1, 1)
        return 2.0 * (target_depth.float() - 1.0) / denominator - 1.0

    def forward(
        self, x: torch.Tensor, target_depth: torch.Tensor
    ) -> torch.Tensor:
        rate = self.normalized_rate(target_depth).reshape(-1, 1)
        scale, shift = self.rate_film(rate).chunk(2, dim=1)
        hidden = self.input(x)
        hidden = hidden * (1.0 + 0.1 * torch.tanh(scale).unsqueeze(-1))
        hidden = hidden + shift.unsqueeze(-1)
        return self.output(self.blocks(F.silu(hidden)))

class RateResidualDepthCostController(nn.Module):
    """Path-focused rate calibration on top of a frozen multi-rate controller."""

    def __init__(
        self,
        input_channels: int,
        num_depths: int,
        hidden_channels: int = 96,
        residual_channels: int = 48,
        center_depth: int = 4,
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.num_depths = num_depths
        self.hidden_channels = hidden_channels
        self.residual_channels = residual_channels
        self.center_depth = center_depth
        self.base = RateConditionedDepthCostController(
            input_channels, num_depths, hidden_channels
        )
        self.residual_input = nn.Conv1d(
            input_channels, residual_channels, kernel_size=1
        )
        self.rate_film = nn.Sequential(
            nn.Linear(1, residual_channels),
            nn.SiLU(),
            nn.Linear(residual_channels, 2 * residual_channels),
        )
        self.residual_blocks = nn.Sequential(
            ResidualCostBlock(residual_channels, 1),
            ResidualCostBlock(residual_channels, 2),
            ResidualCostBlock(residual_channels, 4),
        )
        self.residual_output = nn.Conv1d(
            residual_channels, num_depths, kernel_size=1
        )
        nn.init.zeros_(self.residual_output.weight)
        nn.init.zeros_(self.residual_output.bias)

    def initialize_base(self, payload: dict) -> None:
        self.base.load_state_dict(payload["model"])
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.base.eval()

    def train(self, mode: bool = True) -> "RateResidualDepthCostController":
        super().train(mode)
        self.base.eval()
        return self

    def forward(
        self, x: torch.Tensor, target_depth: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            base = self.base(x, target_depth)
        rate = self.base.normalized_rate(target_depth).reshape(-1, 1)
        scale, shift = self.rate_film(rate).chunk(2, dim=1)
        hidden = self.residual_input(x)
        hidden = hidden * (1.0 + 0.1 * torch.tanh(scale).unsqueeze(-1))
        hidden = hidden + shift.unsqueeze(-1)
        residual = self.residual_output(
            self.residual_blocks(F.silu(hidden))
        )
        # Preserve the already validated center-rate schedule exactly. The
        # residual only calibrates off-rate operating points.
        anchor = (
            (target_depth.float() - float(self.center_depth))
            / max(float(self.center_depth), 1.0)
        ).view(-1, 1, 1)
        return base + anchor * residual

def predict_rate_residual_cost(
    controller: RateResidualDepthCostController,
    payload: dict,
    inputs: torch.Tensor,
    target_depth: int,
) -> torch.Tensor:
    if target_depth not in {int(value) for value in payload["target_depths"]}:
        raise ValueError(f"target depth {target_depth} was not used for training")
    mean = payload["input_mean"].to(inputs)
    std = payload["input_std"].to(inputs)
    rate = torch.full(
        (inputs.shape[0],), float(target_depth), device=inputs.device
    )
    prediction = controller((inputs - mean) / std, rate).squeeze(0)
    return prediction - prediction.mean(dim=0, keepdim=True)

