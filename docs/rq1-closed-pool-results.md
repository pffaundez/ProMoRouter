# RQ1 · Closed-pool results

Each cell reports the mean ± sample standard deviation across five seeds. **P** is response quality, **C** is normalized cost, and **R** is reward, computed as R = P − λC. Each split contains 557 training, 119 validation, and 121 test queries. All methods within a split share the cost scale and test queries. The splits reuse the same corpus, so the standard deviations describe variation across runs.

<table>
<thead>
<tr><th rowspan="2">Method</th><th colspan="3">λ = 0.1</th><th colspan="3">λ = 0.5</th><th colspan="3">λ = 0.9</th></tr>
<tr><th>P</th><th>C</th><th>R</th><th>P</th><th>C</th><th>R</th><th>P</th><th>C</th><th>R</th></tr>
</thead>
<tbody>
<tr><td>ProMoRouter v2 (joint GNN)</td><td align="right"><sub>0.43822&nbsp;±&nbsp;0.03229</sub></td><td align="right"><sub>0.15901&nbsp;±&nbsp;0.09619</sub></td><td align="right"><sub>0.42232&nbsp;±&nbsp;0.02837</sub></td><td align="right"><sub>0.42186&nbsp;±&nbsp;0.02413</sub></td><td align="right"><sub>0.13774&nbsp;±&nbsp;0.07168</sub></td><td align="right"><sub>0.35299&nbsp;±&nbsp;0.04349</sub></td><td align="right"><sub>0.37433&nbsp;±&nbsp;0.08145</sub></td><td align="right"><sub>0.11676&nbsp;±&nbsp;0.08018</sub></td><td align="right"><sub>0.26925&nbsp;±&nbsp;0.06614</sub></td></tr>
<tr><td>GraphRouter Direct</td><td align="right"><sub>0.35265&nbsp;±&nbsp;0.15110</sub></td><td align="right"><sub>0.23778&nbsp;±&nbsp;0.05778</sub></td><td align="right"><sub>0.32887&nbsp;±&nbsp;0.14546</sub></td><td align="right"><sub>0.30444&nbsp;±&nbsp;0.12337</sub></td><td align="right"><sub>0.16790&nbsp;±&nbsp;0.07642</sub></td><td align="right"><sub>0.22049&nbsp;±&nbsp;0.12132</sub></td><td align="right"><sub>0.30581&nbsp;±&nbsp;0.12310</sub></td><td align="right"><sub>0.16767&nbsp;±&nbsp;0.08079</sub></td><td align="right"><sub>0.15491&nbsp;±&nbsp;0.12971</sub></td></tr>
<tr><td>Joint Flat-MLP</td><td align="right"><sub>0.56265&nbsp;±&nbsp;0.05133</sub></td><td align="right"><sub>0.24855&nbsp;±&nbsp;0.02924</sub></td><td align="right"><sub>0.53779&nbsp;±&nbsp;0.05227</sub></td><td align="right"><sub>0.51463&nbsp;±&nbsp;0.05447</sub></td><td align="right"><sub>0.14674&nbsp;±&nbsp;0.03833</sub></td><td align="right"><sub>0.44126&nbsp;±&nbsp;0.05530</sub></td><td align="right"><sub>0.47891&nbsp;±&nbsp;0.06724</sub></td><td align="right"><sub>0.09440&nbsp;±&nbsp;0.02208</sub></td><td align="right"><sub>0.39395&nbsp;±&nbsp;0.04881</sub></td></tr>
<tr><td>Best fixed pair</td><td align="right"><sub>0.54541&nbsp;±&nbsp;0.04092</sub></td><td align="right"><sub>0.25846&nbsp;±&nbsp;0.01447</sub></td><td align="right"><sub>0.51957&nbsp;±&nbsp;0.04123</sub></td><td align="right"><sub>0.54541&nbsp;±&nbsp;0.04092</sub></td><td align="right"><sub>0.25846&nbsp;±&nbsp;0.01447</sub></td><td align="right"><sub>0.41618&nbsp;±&nbsp;0.04295</sub></td><td align="right"><sub>0.42961&nbsp;±&nbsp;0.02253</sub></td><td align="right"><sub>0.07975&nbsp;±&nbsp;0.00452</sub></td><td align="right"><sub>0.35783&nbsp;±&nbsp;0.02173</sub></td></tr>
<tr><td>Best fixed model (Direct)</td><td align="right"><sub>0.48805&nbsp;±&nbsp;0.05857</sub></td><td align="right"><sub>0.28844&nbsp;±&nbsp;0.01128</sub></td><td align="right"><sub>0.45920&nbsp;±&nbsp;0.05853</sub></td><td align="right"><sub>0.43943&nbsp;±&nbsp;0.09096</sub></td><td align="right"><sub>0.22112&nbsp;±&nbsp;0.08871</sub></td><td align="right"><sub>0.32887&nbsp;±&nbsp;0.06264</sub></td><td align="right"><sub>0.37248&nbsp;±&nbsp;0.07992</sub></td><td align="right"><sub>0.13139&nbsp;±&nbsp;0.03587</sub></td><td align="right"><sub>0.25423&nbsp;±&nbsp;0.05106</sub></td></tr>
<tr><td>Largest LLM (Direct)</td><td align="right"><sub>0.36355&nbsp;±&nbsp;0.04497</sub></td><td align="right"><sub>0.39758&nbsp;±&nbsp;0.01934</sub></td><td align="right"><sub>0.32380&nbsp;±&nbsp;0.04557</sub></td><td align="right"><sub>0.36355&nbsp;±&nbsp;0.04497</sub></td><td align="right"><sub>0.39758&nbsp;±&nbsp;0.01934</sub></td><td align="right"><sub>0.16476&nbsp;±&nbsp;0.04869</sub></td><td align="right"><sub>0.36355&nbsp;±&nbsp;0.04497</sub></td><td align="right"><sub>0.39758&nbsp;±&nbsp;0.01934</sub></td><td align="right"><sub>0.00573&nbsp;±&nbsp;0.05277</sub></td></tr>
<tr><td>Smallest LLM (Direct)</td><td align="right"><sub>0.21036&nbsp;±&nbsp;0.01547</sub></td><td align="right"><sub>0.05234&nbsp;±&nbsp;0.00267</sub></td><td align="right"><sub>0.20512&nbsp;±&nbsp;0.01566</sub></td><td align="right"><sub>0.21036&nbsp;±&nbsp;0.01547</sub></td><td align="right"><sub>0.05234&nbsp;±&nbsp;0.00267</sub></td><td align="right"><sub>0.18419&nbsp;±&nbsp;0.01643</sub></td><td align="right"><sub>0.21036&nbsp;±&nbsp;0.01547</sub></td><td align="right"><sub>0.05234&nbsp;±&nbsp;0.00267</sub></td><td align="right"><sub>0.16325&nbsp;±&nbsp;0.01724</sub></td></tr>
<tr><td>Joint oracle</td><td align="right"><sub>0.76826&nbsp;±&nbsp;0.04210</sub></td><td align="right"><sub>0.11745&nbsp;±&nbsp;0.00836</sub></td><td align="right"><sub>0.75651&nbsp;±&nbsp;0.04168</sub></td><td align="right"><sub>0.76314&nbsp;±&nbsp;0.04167</sub></td><td align="right"><sub>0.09925&nbsp;±&nbsp;0.00762</sub></td><td align="right"><sub>0.71351&nbsp;±&nbsp;0.04009</sub></td><td align="right"><sub>0.75774&nbsp;±&nbsp;0.04225</sub></td><td align="right"><sub>0.09165&nbsp;±&nbsp;0.00792</sub></td><td align="right"><sub>0.67526&nbsp;±&nbsp;0.03853</sub></td></tr>
<tr><td>Direct oracle</td><td align="right"><sub>0.64079&nbsp;±&nbsp;0.05873</sub></td><td align="right"><sub>0.17254&nbsp;±&nbsp;0.01389</sub></td><td align="right"><sub>0.62354&nbsp;±&nbsp;0.05886</sub></td><td align="right"><sub>0.63404&nbsp;±&nbsp;0.05875</sub></td><td align="right"><sub>0.14917&nbsp;±&nbsp;0.01066</sub></td><td align="right"><sub>0.55946&nbsp;±&nbsp;0.05916</sub></td><td align="right"><sub>0.62502&nbsp;±&nbsp;0.06266</sub></td><td align="right"><sub>0.13705&nbsp;±&nbsp;0.01314</sub></td><td align="right"><sub>0.50168&nbsp;±&nbsp;0.05889</sub></td></tr>
</tbody>
</table>

Joint Flat-MLP achieves the highest mean reward among non-oracle methods in all three regimes. It exceeds GraphRouter Direct in 5/5 seeds and the best fixed pair in 4/5 seeds at each λ. The joint GNN exceeds GraphRouter Direct in 2/5, 5/5, and 5/5 seeds as λ increases, and ranks below Joint Flat-MLP in all 15 seed–regime comparisons. The joint methods score 36 prompt–model pairs, while GraphRouter Direct scores nine models under the Direct prompt. The joint oracle's mean reward exceeds the Direct oracle's by 0.13298, 0.15405, and 0.17358 across the three regimes.

I recalculated P, C, and R from the saved decisions and verified that all 28,692 cost proxies match the recorded token totals. Verifying that multi-call strategies capture every call remains pending.


## Matched Lite Direct control and extended comparison

I trained Lite Direct separately for each seed and cost regime, fixing Direct
before training and allowing the model to vary by query. It scores nine
actions per query. Joint Lite scores 36 actions with the same model family,
data partitions, cost reference and validation-reward selection rule. I
verified all five files in `rq1_lite_direct.zip` against the original Joint
Lite outputs and checked all 121 paired test queries in each split.

| Method | Mean reward, λ=0.1 | λ=0.5 | λ=0.9 |
|---|---:|---:|---:|
| Joint Lite | 0.53779 | 0.44126 | 0.39395 |
| Lite Direct | 0.46198 | 0.37423 | 0.30200 |
| RTR adapted | 0.52532 | 0.43594 | 0.38807 |
| kNN | 0.51384 | 0.45026 | 0.38298 |
| KRR | 0.53372 | 0.44444 | 0.40032 |
| XGBoost | 0.50999 | 0.41184 | 0.33014 |

| λ | Lite Direct mean P | Mean C | Mean R | Joint Lite − Lite Direct mean ± sample SD | Joint wins |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.48683 | 0.24842 | 0.46198 | +0.07581 ± 0.02274 | 5/5 |
| 0.5 | 0.47003 | 0.19160 | 0.37423 | +0.06702 ± 0.04738 | 5/5 |
| 0.9 | 0.42648 | 0.13832 | 0.30200 | +0.09195 ± 0.02928 | 5/5 |

Joint Lite improves reward in all 15 matched comparisons. At λ=0.1 it
improves performance at approximately the same mean cost. At λ=0.5 and
0.9 it improves performance and reduces mean cost. This supports joint
selection over model-only routing with Direct fixed. A control that selects
the best fixed prompt on validation would test a broader claim.


### TorchScript warning during Cross-Attention runs

On Morel, I observed a `FutureWarning` from `torch/jit/_script.py:1491`
in the Python 3.11 environment used for Cross-Attention. PyTorch reports
that `torch.jit.script` is deprecated and suggests `torch.compile` or
`torch.export`. The runs continued after the warning. The warning location
identifies where PyTorch emitted it. The calling module remains unverified.

For a rerun, I record the repository commit, Python, PyTorch and PyG
versions, PyTorch CUDA build, NVIDIA driver, GPU model, seed and split
manifest hash. I keep the run log and verify that each seed wrote its
`results.json` with all three cost regimes. If a later dependency update
turns the warning into a failure, I capture the full traceback in a
separate diagnostic run before changing the environment.


## Cross-Attention results

I verified the five seeds in `rq1_cross_attention.zip` against the frozen
Lite runs. The dataset, partitions, 121 test queries per split, action order
and cost reference matched. Each Cross-Attention model has 312,705 parameters.

| λ | Cross-Attention P | C | R | Joint Lite R | Cross-Attention − Lite, mean ± sample SD | Cross-Attention wins |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.56439 | 0.24650 | 0.53974 | 0.53779 | +0.00195 ± 0.00461 | 4/5 |
| 0.5 | 0.52521 | 0.16931 | 0.44055 | 0.44126 | −0.00070 ± 0.04486 | 2/5 |
| 0.9 | 0.45097 | 0.09140 | 0.36871 | 0.39395 | −0.02524 ± 0.02206 | 0/5 |

Cross-Attention has the highest mean reward among the evaluated non-oracle
methods at λ=0.1. kNN and KRR retain the highest means at λ=0.5 and 0.9,
respectively. I retain Joint Lite as the primary method. The tested
attention configuration offers a small gain in the performance-first
regime and loses to Lite on all five cost-sensitive splits.

## Best fixed prompt control

I evaluated Lite with one prompt selected on validation for each seed and
cost regime. The model still varies by query. I checked the five result
files in `rq1_lite_best_fixed.zip` and verified that the selected prompt
maximizes the recorded validation reward and is fixed across all 121
test queries in each run. The Joint Lite comparison uses the paired
contrasts saved by the runner, which validates the reference split and
cost scale. The original Joint Lite JSONs were unavailable for a fresh
independent provenance check in this consolidation.

| λ | Best fixed mean P | Mean C | Mean R | Joint Lite mean R | Joint − best fixed mean ± sample SD | Joint wins |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.52732 | 0.22461 | 0.50486 | 0.53779 | +0.03293 ± 0.04783 | 4/5 |
| 0.5 | 0.51682 | 0.16338 | 0.43513 | 0.44126 | +0.00613 ± 0.03346 | 4/5 |
| 0.9 | 0.47154 | 0.10001 | 0.38153 | 0.39395 | +0.01241 ± 0.03283 | 3/5 |

Validation selects Decompose for seed 1 and SelfCheck for seeds 2–5 at
every λ. Joint Lite wins 11 of the 15 paired comparisons, with positive
mean differences in all three cost regimes. The largest mean gain is
in the performance-first regime. The balanced result is close and
varies across splits. The best validation-selected fixed prompt closes
much of the gap observed against Direct, so I include both matched
controls in the paper and qualify the claim accordingly.

## Router compute benchmark

Five paired splits at λ=0.5 on Morel GPU 3 (NVIDIA H100), with 121 test
queries and 36 actions per split, PyTorch 2.14.0+cu130. Times and peak
allocated device memory exclude embedding encoding and LLM generation.
The following means give equal weight to splits.

| Method | Parameters | Fit s | Fit MiB | Setup ms | Batch-1 p50 ms | Batch-1 p95 ms | Batch-1 MiB | Batch-16 queries/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lite | 526081 | 88.47 | 250.51 | 4.88 | 0.224 | 0.248 | 68.91 | 63814 |
| RTR adapted | 2954627 | 110.79 | 345.96 | 0.95 | 0.432 | 0.458 | 87.85 | 32692 |
| Joint GNN | 21260 | 12.55 | 120.11 | 97.93 | 2.284 | 2.337 | 116.46 | 6619 |

The measured parameter count supersedes the earlier analytical estimate
for Joint GNN. Lite has the lowest warm routing latency and allocated
memory. Joint GNN has the lowest fit time and training memory. The fit
comparison covers one cost regime and each method's existing training
protocol. Batch-1 and batched inference selected identical actions for
all 15 runs. Source: `rq1_router_benchmark.zip`.
