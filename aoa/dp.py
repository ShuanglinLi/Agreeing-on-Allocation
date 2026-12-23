"""Exact-budget allocation; original CPU float32 recurrence and tie order."""
import torch

def exact_depth_dp(
    scores: torch.Tensor, target_total: int, switch_penalty: float
) -> torch.Tensor:
    if scores.ndim != 2:
        raise ValueError(f"scores must be [frames,depths], got {tuple(scores.shape)}")
    frames, num_depths = scores.shape
    if frames < 1 or num_depths < 2:
        raise ValueError("need at least one frame and two depths")
    if not isinstance(target_total, int) or not frames <= target_total <= frames * num_depths:
        raise ValueError("budget must be a feasible integer")
    if not torch.isfinite(scores).all() or not 0 <= switch_penalty < float("inf"):
        raise ValueError("scores and nonnegative penalty must be finite")
    allowed = tuple(range(1, num_depths + 1))
    work = scores.detach().float().cpu()
    previous = torch.full((target_total + 1, num_depths), float("-inf"))
    back = torch.full(
        (frames, target_total + 1, num_depths), -1, dtype=torch.int16
    )
    for depth_index, depth in enumerate(allowed):
        if depth <= target_total:
            previous[depth, depth_index] = work[0, depth_index]
    depth_values = torch.tensor(allowed)
    for frame in range(1, frames):
        current = torch.full_like(previous, float("-inf"))
        for depth_index, depth in enumerate(allowed):
            if depth > target_total:
                continue
            transition = -switch_penalty * (
                depth_values - depth_values[depth_index]
            ).abs().float()
            candidates = previous[:-depth] + transition.view(1, -1)
            best, previous_depth = candidates.max(dim=1)
            reachable = torch.isfinite(best)
            budgets = torch.arange(depth, target_total + 1)[reachable]
            current[budgets, depth_index] = best[reachable] + work[frame, depth_index]
            back[frame, budgets, depth_index] = previous_depth[reachable].to(
                torch.int16
            )
        previous = current
    final = previous[target_total]
    if not torch.isfinite(final).any():
        raise RuntimeError(f"unreachable exact depth budget {target_total}")
    result = torch.empty(frames, dtype=torch.long)
    remaining = target_total
    depth_index = int(final.argmax())
    for frame in range(frames - 1, -1, -1):
        depth = allowed[depth_index]
        result[frame] = depth
        if frame:
            previous_index = int(back[frame, remaining, depth_index])
            if previous_index < 0:
                raise RuntimeError("broken exact-depth backpointer")
            remaining -= depth
            depth_index = previous_index
        else:
            remaining -= depth
    if remaining:
        raise RuntimeError(f"exact-depth DP left budget {remaining}")
    return result
