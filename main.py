import matplotlib.pyplot as plt
import numpy as np
from tqdm import trange
from utils.parallel_graph import ParallelGraph
from utils.two_layer_graph import TwoLayerGraph
from utils.ucb import run_ucb
from utils.epsilon_greedy import run_eps_greedy
from utils.blm_lr import run_blm_lr
from utils.blm_ofu import run_blm_ofu
import seaborn as sns
import argparse
from concurrent.futures import ProcessPoolExecutor

GROUPS = 20
RUNS_PER_GROUP = 30


def make_graph(args):
    if args.G1:
        T = 10000
        return ParallelGraph([.3, .4, .2, .1, .6, .5], [.1, .3, .2, .2, .1, .1], T, 3)
    elif args.G2:
        T = 2000
        return ParallelGraph([.2, .2, .6, .6, .6, .6, .6, .6], [.2, .2, .1, .1, .1, .1, .1, .1], T, 2)
    elif args.G3:
        T = 2000
        return ParallelGraph([.2, .2, .6, .6, .6, .6], [.2, .2, .1, .1, .1, .1], T, 2)
    elif args.G4:
        T = 2000
        return ParallelGraph([.2, .2, .6, .6], [.2, .2, .1, .1], T, 2)
    else:
        T = 10000
        return TwoLayerGraph(T)


def compute_regret_list(graph, algorithm, coefficient, seed):
    """Return independent group means, each based on 30 complete paths."""
    np.random.seed(seed)
    best_y = graph.best_expect_y()
    rounds = np.arange(0, graph.T + 1, 100)
    group_means = np.empty((GROUPS, len(rounds)))
    for i in trange(GROUPS):
        total = np.zeros(len(rounds))
        for _ in range(RUNS_PER_GROUP):
            payoff, _ = algorithm(graph, *coefficient)
            if np.shape(payoff) != rounds.shape:
                raise ValueError("Expected one cumulative payoff per 100 rounds including zero")
            total += best_y * rounds - np.asarray(payoff)
        group_means[i] = total / RUNS_PER_GROUP
    return group_means


def compute_confidence_region(group_means):
    """Pointwise normal approximation using the SE of the group means."""
    mean = np.mean(group_means, axis=0)
    se = np.std(group_means, axis=0, ddof=1) / np.sqrt(len(group_means))
    return mean, mean + 1.96 * se, mean - 1.96 * se


def main():
    parser = argparse.ArgumentParser()
    graphs = parser.add_mutually_exclusive_group(required=True)
    for i in range(1, 6):
        graphs.add_argument(f"--G{i}", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    graph = make_graph(args)
    methods = [
        ("BLM-LR", run_blm_lr, (), "+"),
        ("BLM-OFU", run_blm_ofu, (), "x"),
        ("UCB", run_ucb, (1.,), "o"),
        ("ε-greedy (0.1)", run_eps_greedy, (1.,), "D"),
        ("UCB (scaled)", run_ucb, (0.1,), "o"),
        ("ε-greedy (0.01)", run_eps_greedy, (0.1,), "D"),
    ]
    seeds = np.random.SeedSequence(args.seed).spawn(len(methods))
    rounds = np.arange(0, graph.T + 1, 100)
    fig, ax = plt.subplots(figsize=(20, 15))
    with ProcessPoolExecutor(max_workers=len(methods)) as pool:
        jobs = [pool.submit(compute_regret_list, graph, fn, params, seed.generate_state(4))
                for (_, fn, params, _), seed in zip(methods, seeds)]
        for (label, _, _, marker), job, color in zip(methods, jobs, sns.color_palette("husl", 7)):
            mean, upper, lower = compute_confidence_region(job.result())
            ax.plot(rounds, mean, marker=marker, markevery=graph.T // 2000,
                    color=color, label=label)
            ax.fill_between(rounds, lower, upper, alpha=0.3, facecolor=color)
    ax.set(xlabel="Round Number", ylabel="Cumulative Regret")
    ax.legend()
    plt.show()


if __name__ == "__main__":
    main()
