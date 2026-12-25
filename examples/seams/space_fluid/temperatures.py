"""How the clustering study depends on the temperatures of the smooth semantics.

Each factor scales both training temperatures and retrains the regions program on the static
zones, from the same start and on the same episodes. Selection and ARI use the hard program,
so the temperatures act on training only. The best checkpoint of the study comes at update 20,
hence 30 updates under its learning-rate schedule are enough to compare the factors.

    uv run python -m examples.seams.space_fluid.temperatures --out temperatures.json
"""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

import torch

from diffield import with_mode

from ...shared.artifacts import json_write
from .clusters import SIZES, bank, cluster_episode, cluster_metrics, normalization, protocol
from .config import SCENARIOS
from .data import combine
from .execution import central
from .program import ELECTED, LEADER, make_program
from .training import (
    parameter_groups,
    scheduled_rate,
    sensitivity,
    squared_error,
    surrogate_objective,
    validate,
)

FACTORS = (0.5, 1.0, 2.0, 4.0)


def scaled(config, factor):
    """The configuration with both training temperatures multiplied by ``factor``."""
    return replace(
        config,
        error_temperature=config.error_temperature * factor,
        leader_temperature=config.leader_temperature * factor,
    )


@torch.no_grad()
def smooth_objective(model, episode, scale, penalty, config):
    """The reported objective, with each term under the smooth semantics at its temperature."""
    with with_mode("soft", tau=config.error_temperature):
        error = squared_error(episode, central(episode, model), scale)
    with with_mode("soft", tau=config.leader_temperature):
        elected = central(episode, model).fields[..., ELECTED][episode.active]
    return float(error + penalty * elected.mean())


@torch.no_grad()
def zone_ari(model, config, count, *, moving):
    """Mean final ARI of the hard program against the true zones of the test episodes."""
    values = []
    for index in range(count):
        episode = cluster_episode(config, "test", index, moving=moving)
        fields = central(episode, model).fields
        metrics, _ = cluster_metrics(episode, fields[..., LEADER].long(), fields[..., ELECTED])
        values.append(metrics["ari_final"])
    return mean(values)


def study(factor, config, sizes, *, updates=30, validate_every=10, threads=1):
    """Retrain at one temperature factor: gradients, validation, selected program and test ARI."""
    torch.set_num_threads(threads)
    config = scaled(config, factor)
    norm, penalty = normalization(config, sizes, "static"), config.main_lambda
    episodes = bank(config, sizes, "static")
    training, validation = combine(episodes["train"]), combine(episodes["validation"])
    model = make_program("parametric", 0, **norm)
    gradients = sensitivity(model, validation, norm, penalty, config)
    model.zero_grad(set_to_none=True)
    optimizer = torch.optim.Adam(parameter_groups(model, config.learning_rate, config))

    def score(update):
        hard = validate(model, episodes["validation"], norm, penalty, config.batch_size)
        smooth = smooth_objective(model, validation, norm["scale"], penalty, config)
        return {"update": update, "hard": hard["objective"], "smooth": smooth}

    history, norms = [score(0)], []
    selected, weights = history[0], copy.deepcopy(model.state_dict())
    for update in range(1, updates + 1):
        for group in optimizer.param_groups:
            group["lr"] = scheduled_rate(group["base_lr"], config, update, config.updates)
        optimizer.zero_grad(set_to_none=True)
        surrogate_objective(training, model, norm["scale"], penalty, config).backward()
        norms.append(
            float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True))
        )
        optimizer.step()
        with torch.no_grad():
            model.metric.log_weights.clamp_(-8, 8)
            model.strength.weights.clamp_(-8, 8)
        if update % validate_every == 0:
            history.append(score(update))
            if history[-1]["hard"] < selected["hard"]:
                selected, weights = history[-1], copy.deepcopy(model.state_dict())
    model.load_state_dict(weights)
    return {
        "factor": factor,
        "error_temperature": config.error_temperature,
        "leader_temperature": config.leader_temperature,
        "initial_sign_agreement": gradients["sign_agreement"],
        "gradient_norm_max": max(norms),
        "validation": history,
        "selected": selected,
        "test_ari": {
            scenario: zone_ari(model, config, sizes[2], moving=scenario == "moving")
            for scenario in SCENARIOS
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", default="compact-cpu", choices=SIZES)
    parser.add_argument("--threads", type=int, default=4, help="threads of each factor's process")
    args = parser.parse_args()
    config, sizes = protocol(args.profile), SIZES[args.profile]
    with ProcessPoolExecutor(len(FACTORS), mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(study, f, config, sizes, threads=args.threads) for f in FACTORS]
        rows = [job.result() for job in jobs]
    json_write(args.out, {"profile": args.profile, "rows": rows})
    for row in rows:
        hard, smooth = row["selected"]["hard"], row["selected"]["smooth"]
        print(
            f"x{row['factor']:g}: sign agreement {row['initial_sign_agreement']:.2f}, "
            f"largest gradient {row['gradient_norm_max']:.3g}, "
            f"selected update {row['selected']['update']}, hard {hard:.4f}, smooth {smooth:.4f}, "
            + ", ".join(f"ARI {k} {v:.2f}" for k, v in row["test_ari"].items())
        )


if __name__ == "__main__":
    main()
