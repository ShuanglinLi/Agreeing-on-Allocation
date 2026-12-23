"""Recompute Table 1 from the paper's supplementary ZIP without extracting it."""
import argparse
import csv
import json
import math
from pathlib import Path
from zipfile import ZipFile


TABLE = Path(__file__).resolve().parents[1] / "results" / "table1.csv"
RATES = {"dac": (2, 4, 6), "speechtokenizer": (2, 4, 6), "phoenix": (2, 3, 4, 5)}
BASELINES = {"cbr": "fixed", "ref": "endpoint"}
PROPOSAL = "raw_proposal"


def paired_rows(archive, codec, depth):
    name = f"agreeing_on_allocation/data/test_clean/{codec}_d{depth}.jsonl"
    pairs = {}
    with archive.open(name) as data:
        for line in data:
            row = json.loads(line)
            if row["codec"] != codec or row["rate"] != depth:
                raise ValueError(f"{name}: wrong setting")
            method = row["method"]
            if method == "dual_axis_gate":
                continue  # Table 1 evaluates the ungated proposal.
            item = pairs.setdefault(row["key"], {})
            if method in item or method not in (PROPOSAL, *BASELINES.values()):
                raise ValueError(f"{name}: duplicate or unexpected method")
            if row["active_codes"] != row["frames"] * depth or row["depth_sum"] != row["active_codes"]:
                raise ValueError(f"{name}: incorrect index budget")
            item[method] = row
    if len(pairs) != 1000:
        raise ValueError(f"{name}: expected 1,000 utterances")
    for item in pairs.values():
        if len(item) != 3 or len({r["active_codes"] for r in item.values()}) != 1:
            raise ValueError(f"{name}: incomplete or unmatched comparison")
    return pairs


def verify(archive):
    with TABLE.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    expected = [(c, d) for c, depths in RATES.items() for d in depths]
    if [(r["codec"], int(r["depth"])) for r in rows] != expected:
        raise ValueError("Unexpected Table 1 settings")
    keys = None
    print("codec            depth   vs CBR (PESQ, ViSQOL)   vs Ref (PESQ, ViSQOL)")
    for (codec, depth), row in zip(expected, rows):
        pairs = paired_rows(archive, codec, depth)
        if keys is not None and keys != pairs.keys():
            raise ValueError("Utterance sets differ across settings")
        keys = set(pairs)
        values = []
        for baseline, method in BASELINES.items():
            for metric in ("pesq", "visqol"):
                delta = math.fsum(p[PROPOSAL][metric] - p[method][metric]
                                  for p in pairs.values()) / len(pairs)
                field = f"proposal_minus_{baseline}_{metric}"
                if not math.isclose(delta, float(row[field]), rel_tol=0, abs_tol=1e-9):
                    raise ValueError(f"{codec} d={depth}: {field} does not match")
                values.append(delta)
        a, b, c, d = values
        print(f"{codec:<17}  {depth}     {a:+.5f}  {b:+.5f}          {c:+.5f}  {d:+.5f}")
    print("Verified 40 paired means across 10 settings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("supplement", type=Path, help="Original OpenReview supplementary ZIP")
    with ZipFile(parser.parse_args().supplement) as archive:
        verify(archive)
