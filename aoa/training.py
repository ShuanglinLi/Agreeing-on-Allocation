"""Train one correction member on a precomputed, tensor-only candidate bank.

This command does not encode audio, construct PESQ labels or train the frozen
reference. See docs/TRAINING.md for the bank contract and experiment settings.
"""
import argparse
from pathlib import Path
import torch
from .models import StructuredMarginalUtility, structured_score_table, candidate_path_scores, structured_loss


def validate_bank(bank):
    q, b, paths, y = (bank[k] for k in ("q1", "base_scores", "candidate_schedules", "pesq"))
    rows, rates, groups = (bank[k] for k in ("sample_rows", "rates", "speech_indices"))
    n, t, k = b.shape
    if q.ndim != 3 or q.shape[2] != t or paths.ndim != 3 or paths.shape[0] != n or paths.shape[2] != t:
        raise ValueError("invalid bank dimensions")
    if k < 3 or y.shape != paths.shape[:2] or any(v.shape != (n,) for v in (rows, rates, groups)):
        raise ValueError("invalid labels or row metadata")
    if any(v.dtype != torch.long for v in (paths, rows, rates, groups)):
        raise ValueError("indices, rates and paths must be int64")
    if (rows < 0).any() or (rows >= len(q)).any() or (paths < 1).any() or (paths > k).any():
        raise ValueError("indices out of range")
    if (rates < 1).any() or (rates > k).any() or not torch.equal(paths.sum(-1), (rates * t)[:, None].expand_as(y)):
        raise ValueError("candidate paths violate budgets")
    if not all(torch.isfinite(v).all() for v in (q, b, y)):
        raise ValueError("non-finite bank values")


def channel_statistics(q1, rows, chunk_size=64):
    total = torch.zeros(q1.shape[1], dtype=torch.float64)
    total_square = torch.zeros_like(total)
    count = 0
    for start in range(0, len(rows), chunk_size):
        batch = q1[rows[start:start + chunk_size]].double()
        total += batch.sum(dim=(0, 2))
        total_square += batch.square().sum(dim=(0, 2))
        count += batch.shape[0] * batch.shape[2]
    if count == 0:
        raise ValueError("empty fitting split")
    mean = total / count
    variance = (total_square / count - mean.square()).clamp_min(1e-10)
    return mean.float().view(1, -1, 1), variance.sqrt().float().view(1, -1, 1)


def train(bank, output, seed, steps=10000, batch_size=32, fit_items=640,
          eval_every=250, hidden=128, device="cpu"):
    validate_bank(bank)
    if steps < 1 or batch_size < 1 or eval_every < 1:
        raise ValueError("positive training sizes required")
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    fitting = torch.where(bank["speech_indices"] < fit_items)[0]
    selection = torch.where(bank["speech_indices"] >= fit_items)[0]
    if not len(fitting) or not len(selection):
        raise ValueError("both fitting and selection splits are required")
    fitting_rows = bank["sample_rows"][fitting].unique()
    selection_rows = bank["sample_rows"][selection].unique()
    if torch.isin(fitting_rows, selection_rows).any():
        raise ValueError("same cached waveform occurs in both splits")
    mean, std = channel_statistics(bank["q1"], fitting_rows)
    channels, maximum = bank["q1"].shape[1], bank["base_scores"].shape[-1]
    depths = tuple(sorted(bank["rates"].unique().tolist()))
    model = StructuredMarginalUtility(channels, hidden, maximum, depths).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    mean_device, std_device = mean.to(device), std.to(device)

    def scores(ids):
        q1 = bank["q1"][bank["sample_rows"][ids]].float().to(device)
        utility, marginal = structured_score_table(model, (q1 - mean_device) / std_device,
            bank["rates"][ids].to(device), bank["base_scores"][ids].float().to(device))
        path_scores = candidate_path_scores(utility, bank["candidate_schedules"][ids].to(device))
        return path_scores, marginal, bank["pesq"][ids].float().to(device)

    best = float("inf")
    history = []
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for step in range(1, steps + 1):
        model.train()
        ids = fitting[torch.randint(len(fitting), (batch_size,), generator=generator)]
        paths, marginal, labels = scores(ids)
        loss, _ = structured_loss(paths, labels, marginal)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % eval_every == 0 or step == steps:
            model.eval()
            regrets = []
            with torch.inference_mode():
                for ids in selection.split(batch_size):
                    paths, _, labels = scores(ids)
                    selected = labels.gather(1, paths.argmax(1)[:, None]).squeeze(1)
                    regrets.append(labels.max(1).values - selected)
            regret = float(torch.cat(regrets).mean())
            history.append({"step": step, "selection_pesq_regret": regret})
            if regret < best:
                best = regret
                torch.save({"format": "aoa-member-v1", "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "input_mean": mean, "input_std": std, "input_channels": channels,
                    "hidden": hidden, "max_stages": maximum, "target_depths": list(depths),
                    "seed": seed, "step": step, "selection_pesq_regret": regret}, output)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--fit-items", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    bank = torch.load(args.bank, map_location="cpu", weights_only=True)
    print(train(bank, args.output, args.seed, args.steps, args.batch_size, args.fit_items, device=args.device))


if __name__ == "__main__":
    main()
