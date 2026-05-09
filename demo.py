"""Benchmark: fixed gamma vs. adaptive gamma on mixed acceptance profiles.

Runs speculative decoding simulation across three acceptance regimes
(high, medium, low) and compares fixed gamma strategies against the
adaptive rate-tracking controller. Generates docs/before_after.png.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from specgamma.profiles import MixedProfile, NoisyProfile
from specgamma.simulator import SpeculativeDecodingSimulator
from specgamma.controller import AdaptiveGammaController


DRAFT_COST_RATIO = 0.1
MAX_GAMMA = 10
TOTAL_TOKENS = 1200
N_TRIALS = 100

# Three regimes: predictable code, natural language, hard reasoning
SEGMENTS = [
    (400, 0.92),  # code: high acceptance
    (400, 0.68),  # prose: medium acceptance
    (400, 0.40),  # reasoning: low acceptance
]
REGIME_NAMES = ["Code", "Prose", "Reasoning"]


def run_fixed_trials(gamma: int, n_trials: int) -> list:
    """Run n_trials of fixed-gamma generation and return throughputs."""
    throughputs = []
    for trial in range(n_trials):
        seed = 1000 + trial
        profile = NoisyProfile(MixedProfile(SEGMENTS), noise_std=0.02, seed=seed)
        sim = SpeculativeDecodingSimulator(DRAFT_COST_RATIO, seed=seed)
        result = sim.simulate_generation(TOTAL_TOKENS, gamma, profile)
        throughputs.append(result["throughput"])
    return throughputs


def run_adaptive_trials(n_trials: int) -> tuple:
    """Run n_trials of adaptive generation."""
    throughputs = []
    sample_gamma_trace = None
    sample_alpha_trace = None
    for trial in range(n_trials):
        seed = 1000 + trial
        profile = NoisyProfile(MixedProfile(SEGMENTS), noise_std=0.02, seed=seed)
        ctrl = AdaptiveGammaController(
            max_gamma=MAX_GAMMA,
            draft_cost_ratio=DRAFT_COST_RATIO,
            window_size=15,
            seed=seed,
        )
        result = ctrl.simulate_generation(TOTAL_TOKENS, profile)
        throughputs.append(result["throughput"])
        if trial == 0:
            sample_gamma_trace = result["gamma_trace"]
            sample_alpha_trace = result["alpha_trace"]
    return throughputs, sample_gamma_trace, sample_alpha_trace


def compute_oracle_throughput() -> float:
    """Compute throughput if an oracle picks optimal gamma per regime.

    Uses weighted cost: total_tokens / sum(segment_cost for each regime
    at its independently optimal gamma).
    """
    sim = SpeculativeDecodingSimulator(DRAFT_COST_RATIO)
    total_cost = 0.0
    for seg_tokens, alpha in SEGMENTS:
        best_gamma = 1
        best_throughput = 0.0
        for g in range(1, MAX_GAMMA + 1):
            t = sim.theoretical_throughput(g, alpha)
            if t > best_throughput:
                best_throughput = t
                best_gamma = g
        expected_tokens = (1.0 - alpha ** (best_gamma + 1)) / (1.0 - alpha)
        cost_per_step = best_gamma * DRAFT_COST_RATIO + 1.0
        n_steps = seg_tokens / expected_tokens
        total_cost += n_steps * cost_per_step
    return TOTAL_TOKENS / total_cost


def main():
    print("specgamma benchmark")
    print(f"  Tokens: {TOTAL_TOKENS}  |  Trials: {N_TRIALS}  |  Draft cost ratio: {DRAFT_COST_RATIO}")
    print(f"  Regimes: {SEGMENTS}")
    print()

    # Fixed gamma runs
    fixed_results = {}
    for gamma in range(1, MAX_GAMMA + 1):
        throughputs = run_fixed_trials(gamma, N_TRIALS)
        mean_t = np.mean(throughputs)
        std_t = np.std(throughputs)
        fixed_results[gamma] = {"mean": mean_t, "std": std_t}
        print(f"  Fixed gamma={gamma:2d}: {mean_t:.4f} +/- {std_t:.4f}")

    # Adaptive runs
    adaptive_throughputs, gamma_trace, alpha_trace = run_adaptive_trials(N_TRIALS)
    adaptive_mean = np.mean(adaptive_throughputs)
    adaptive_std = np.std(adaptive_throughputs)
    print(f"  Adaptive:        {adaptive_mean:.4f} +/- {adaptive_std:.4f}")

    # Oracle
    oracle = compute_oracle_throughput()
    print(f"  Oracle:          {oracle:.4f}")

    # Analysis
    best_fixed_gamma = max(fixed_results, key=lambda g: fixed_results[g]["mean"])
    best_fixed_mean = fixed_results[best_fixed_gamma]["mean"]
    improvement = (adaptive_mean - best_fixed_mean) / best_fixed_mean * 100
    oracle_gap_captured = (adaptive_mean - best_fixed_mean) / (oracle - best_fixed_mean) * 100

    print()
    print(f"  Best fixed: gamma={best_fixed_gamma} ({best_fixed_mean:.4f})")
    print(f"  Adaptive improvement over best fixed: {improvement:+.1f}%")
    print(f"  Oracle gap captured: {oracle_gap_captured:.0f}%")

    # --- Generate chart ---
    os.makedirs("docs", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5),
                             gridspec_kw={"width_ratios": [2, 1.3]})

    # Left panel: throughput bar chart
    ax = axes[0]
    gammas = list(range(1, MAX_GAMMA + 1))
    means = [fixed_results[g]["mean"] for g in gammas]
    stds = [fixed_results[g]["std"] for g in gammas]

    bar_colors = ["#b0b0b0"] * MAX_GAMMA
    bar_colors[best_fixed_gamma - 1] = "#5a9bd5"

    labels = [f"g={g}" for g in gammas] + ["Adaptive"]
    all_means = means + [adaptive_mean]
    all_stds = stds + [adaptive_std]
    all_colors = bar_colors + ["#2e7d32"]

    bars = ax.bar(labels, all_means, yerr=all_stds, capsize=3,
                  color=all_colors, edgecolor="#333333", linewidth=0.5)

    ax.axhline(oracle, color="#d32f2f", linestyle="--", linewidth=1.2,
               label=f"Oracle ({oracle:.3f})")

    ax.set_ylabel("Throughput (tokens / unit cost)", fontsize=11)
    ax.set_xlabel("Strategy", fontsize=11)
    ax.set_title("Speculative Decoding Throughput: Fixed vs. Adaptive Gamma",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")

    # Annotate best fixed and adaptive
    ax.annotate(f"Best fixed\n{best_fixed_mean:.3f}",
                xy=(best_fixed_gamma - 1, best_fixed_mean),
                xytext=(best_fixed_gamma - 1, best_fixed_mean + 0.12),
                ha="center", fontsize=8, color="#5a9bd5", fontweight="bold")
    ax.annotate(f"Adaptive\n{adaptive_mean:.3f}",
                xy=(MAX_GAMMA, adaptive_mean),
                xytext=(MAX_GAMMA, adaptive_mean + 0.12),
                ha="center", fontsize=8, color="#2e7d32", fontweight="bold")

    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.3)

    # Right panel: gamma trace over generation
    ax2 = axes[1]
    if gamma_trace is not None:
        steps = np.arange(len(gamma_trace))

        # Smooth gamma for readability
        window = max(1, len(gamma_trace) // 30)
        if window > 1:
            kernel = np.ones(window) / window
            smoothed = np.convolve(gamma_trace, kernel, mode="same")
        else:
            smoothed = np.array(gamma_trace, dtype=float)

        ax2.plot(steps, smoothed, color="#2e7d32", linewidth=1.5, alpha=0.85,
                 label="Smoothed gamma")
        ax2.scatter(steps[::max(1, len(steps) // 30)],
                    [gamma_trace[i] for i in range(0, len(steps),
                                                   max(1, len(steps) // 30))],
                    color="#2e7d32", s=12, alpha=0.3, zorder=3)

        # Regime boundaries (approximate by fraction of total steps)
        total_steps = len(gamma_trace)
        for i in range(len(SEGMENTS) - 1):
            frac = sum(s[0] for s in SEGMENTS[:i + 1]) / TOTAL_TOKENS
            bnd = int(frac * total_steps)
            ax2.axvline(bnd, color="#999999", linestyle=":", linewidth=1)

        # Label each regime region
        prev_bnd = 0
        for i, (seg_tokens, seg_alpha) in enumerate(SEGMENTS):
            frac = sum(s[0] for s in SEGMENTS[:i + 1]) / TOTAL_TOKENS
            bnd = int(frac * total_steps)
            mid = (prev_bnd + bnd) // 2
            ax2.text(mid, MAX_GAMMA + 0.3, f"{REGIME_NAMES[i]}\na={seg_alpha}",
                     fontsize=7, color="#444444", ha="center", va="bottom")
            prev_bnd = bnd

    ax2.set_xlabel("Generation step", fontsize=11)
    ax2.set_ylabel("Selected gamma", fontsize=11)
    ax2.set_title("Adaptive Gamma Over Time", fontsize=12, fontweight="bold")
    ax2.set_ylim(0.5, MAX_GAMMA + 1.5)
    ax2.set_yticks(range(1, MAX_GAMMA + 1))
    ax2.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig("docs/before_after.png", dpi=150, bbox_inches="tight")
    print()
    print("Saved docs/before_after.png")

    # Summary table
    print()
    print("=== Results ===")
    print(f"{'Strategy':<15} {'Throughput':>12} {'vs Best Fixed':>14}")
    print("-" * 43)
    for g in gammas:
        m = fixed_results[g]["mean"]
        delta = (m - best_fixed_mean) / best_fixed_mean * 100
        tag = " (best)" if g == best_fixed_gamma else ""
        print(f"  Fixed g={g:<2d}     {m:>10.4f}   {delta:>+10.1f}%{tag}")
    print(f"  {'Adaptive':<12}  {adaptive_mean:>10.4f}   {improvement:>+10.1f}%")
    print(f"  {'Oracle':<12}  {oracle:>10.4f}")


if __name__ == "__main__":
    main()
