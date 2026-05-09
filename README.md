# specgamma

Adaptive speculation-length controller for speculative decoding that boosts LLM inference throughput by 7% over the best fixed configuration.

## Problem

Speculative decoding accelerates LLM inference by having a small draft model propose multiple tokens that a larger target model verifies in parallel. The number of draft tokens per step (gamma, or "speculation length") is a critical hyperparameter, but it is almost always fixed at a single value (typically 4 or 5).

This is wasteful. The optimal gamma depends on local context: code completions have high draft acceptance rates and benefit from large gamma, while novel reasoning has low acceptance and benefits from small gamma. A single generation can pass through several such regimes. No fixed gamma is optimal across all of them, and the throughput gap can be substantial.

## What This Project Does

specgamma implements an online, model-agnostic controller that adapts gamma during generation. It works by:

1. Maintaining a sliding window of recent acceptance outcomes (accepted tokens and rejection events)
2. Computing the maximum likelihood estimate of the current per-token acceptance rate
3. Analytically solving for the gamma that maximizes throughput at the estimated rate
4. Switching gamma within ~15 generation steps of a regime change

The controller is a drop-in wrapper: it does not modify the draft or target model, and requires no training or calibration.

## Why It Is Interesting

Most speculative decoding research focuses on improving the draft model (better drafts, tree drafting, multi-head drafts). The speculation length is treated as a fixed hyperparameter chosen via grid search. Recent work like SpecKV (arXiv 2605.02888) has shown that adaptive gamma can yield large gains, but ties it to KV cache compression heuristics.

specgamma takes a simpler, more general approach: treat gamma selection as an online estimation problem. By tracking the acceptance rate with a sliding-window MLE and computing optimal gamma from the closed-form throughput equation, the controller adapts to arbitrary regime changes with no model-specific assumptions.

The core insight is that you do not need a bandit or RL agent to select gamma. The throughput function `E[tokens] / cost` has a closed-form expression given the acceptance rate, so the only learning problem is estimating that rate online.

## Architecture

[FigJam architecture diagram](https://www.figma.com/board/kjQxKvVPCslTOUaWFvxkgn)

The diagram shows the feedback loop: draft tokens are verified by the target model, acceptance outcomes feed the sliding window estimator, the MLE produces an acceptance rate estimate, the optimal gamma solver picks the best gamma for the next step, and the draft model uses that gamma.

```mermaid
graph LR
    A["Input"] --> B["Draft Model"]
    B -->|"gamma tokens"| C["Target Verification"]
    C -->|"accept/reject"| D["Sliding Window MLE"]
    D -->|"alpha estimate"| E["Optimal Gamma Solver"]
    E -->|"gamma"| B
    C -->|"output tokens"| F["Output"]
```

## Results

![Before vs After](docs/before_after.png)

The benchmark simulates 1200 tokens of generation across three acceptance regimes that model real-world output structure:

| Regime | Acceptance Rate | Tokens | Optimal Gamma |
|--------|----------------|--------|---------------|
| Code | 0.92 | 400 | 10 |
| Prose | 0.68 | 400 | 4 |
| Reasoning | 0.40 | 400 | 2 |

**Metric**: throughput, defined as tokens generated per unit of normalized wall-clock cost (where cost = gamma * draft_cost_ratio + 1, with draft_cost_ratio = 0.1).

**Baseline**: the best fixed gamma across all regimes, determined by exhaustive search over gamma = 1 to 10. The best fixed gamma is 3, achieving throughput of 1.7654.

**Result**: the adaptive controller achieves throughput of 1.8903, a **+7.1% improvement** over the best fixed gamma. It captures 79% of the gap between the best fixed gamma and the per-regime oracle (1.9231). The remaining gap is the adaptation cost during regime transitions (~15 steps per transition).

These numbers come from 100 independent simulation trials with noisy acceptance profiles (Gaussian noise, std=0.02). The chart shows the mean and standard deviation across trials.

The right panel of the chart shows how the controller adapts gamma over time: high gamma (~10) during the code regime, medium gamma (~4) during prose, and low gamma (~2) during reasoning, with transitions completing within approximately 15 steps.

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the benchmark and generate the chart
python demo.py
```

Output: benchmark results printed to stdout, chart saved to `docs/before_after.png`.

### Using specgamma in your own code

```python
from specgamma import AdaptiveGammaController, ConstantProfile

# Configure the controller
ctrl = AdaptiveGammaController(
    max_gamma=10,           # maximum speculation length
    draft_cost_ratio=0.1,   # draft model cost relative to target
    window_size=15,         # sliding window for rate estimation
)

# The controller wraps the simulation loop.
# In a real integration, you would replace simulate_step with
# your speculative decoding engine and feed acceptance outcomes
# back to the controller's sliding window.
profile = ConstantProfile(rate=0.85)
result = ctrl.simulate_generation(total_tokens=500, profile=profile)

print(f"Throughput: {result['throughput']:.4f}")
print(f"Average gamma: {sum(result['gamma_trace']) / len(result['gamma_trace']):.1f}")
```

### Integration with a real speculative decoding engine

The controller needs two things from your engine:

1. The ability to set gamma (speculation length) per step
2. After each step, the number of tokens produced (accepted drafts + 1 recovery/bonus token)

Feed these into the controller's sliding window to get the next gamma:

```python
from collections import deque

class GammaScheduler:
    """Minimal integration example for production speculative decoding."""

    def __init__(self, max_gamma=10, draft_cost_ratio=0.1, window_size=15):
        self.max_gamma = max_gamma
        self.c_d = draft_cost_ratio
        self.window = deque(maxlen=window_size)

    def _alpha_hat(self):
        if not self.window:
            return 0.7
        a = sum(x[0] for x in self.window)
        r = sum(x[1] for x in self.window)
        return a / (a + r) if (a + r) > 0 else 0.7

    def _best_gamma(self, alpha):
        alpha = max(0.05, min(0.99, alpha))
        best_g, best_t = 1, 0.0
        for g in range(1, self.max_gamma + 1):
            e = (1 - alpha ** (g + 1)) / (1 - alpha)
            t = e / (g * self.c_d + 1)
            if t > best_t:
                best_t, best_g = t, g
        return best_g

    def next_gamma(self):
        return self._best_gamma(self._alpha_hat())

    def report_outcome(self, gamma_used, tokens_produced):
        accepted = tokens_produced - 1
        if tokens_produced <= gamma_used:
            self.window.append((accepted, 1))
        else:
            self.window.append((gamma_used, 0))
```

## Example Output

```
specgamma benchmark
  Tokens: 1200  |  Trials: 100  |  Draft cost ratio: 0.1
  Regimes: [(400, 0.92), (400, 0.68), (400, 0.40)]

  Fixed gamma= 3: 1.7654 +/- 0.0354  (best fixed)
  Adaptive:        1.8903 +/- 0.0410

  Adaptive improvement over best fixed: +7.1%
  Oracle gap captured: 79%
```

## Project Structure

```
specgamma/
  __init__.py       Package exports
  profiles.py       Acceptance probability profiles (Constant, Mixed, Noisy)
  simulator.py      Speculative decoding simulation engine
  bandit.py         Thompson Sampling bandit (utility)
  controller.py     Adaptive gamma controller (rate-tracking MLE)
demo.py             Benchmark script, generates chart
requirements.txt    numpy, matplotlib
docs/
  before_after.png  Generated throughput comparison chart
```
