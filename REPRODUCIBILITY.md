# DifField paper reproducibility bundle

This bundle contains the DifField
implementation and experiment code (`src/`, `examples/`, `scripts/`).
The latter produces the "generated" directory with the results used to draw the figures in the paper.
Particularly, the generated
directory includes reports, figures, metrics, traces, checkpoints, and campaign
metadata. 
Most benchmark inputs are generated deterministically from seeds by
the campaigns. There is no separate externally downloaded dataset.

Run all commands from the DifField root containing `pyproject.toml`. 
Use Python
3.12 and [uv](https://docs.astral.sh/uv/). 
Only a fresh run of the scaling
benchmark requires a CUDA GPU.

- [Commands by research question and figure](#which-experiment-produces-each-figure)
- [Run the experiments from scratch](#run-the-experiments-from-scratch)
- [RQ1 · Learning](#how-to-check-rq1)
- [RQ2 · Runtime adaptation and decentralised execution](#how-to-check-rq2)
- [RQ3 · Scalability](#how-to-check-rq3)
- [Figures 1–6 and the manuscript](#figures-16-and-the-manuscript)

## Redraw the figures from bundled results

Run the [reproduction script](scripts/reproduce_paper.py) from the code root
to redraw Figures 7–10 on CPU and verify all three research questions.

```bash
uv sync --extra cpu --extra decentralized
uv run python scripts/reproduce_paper.py
```

Compare the PNGs in `generated/reproduced-figures/` with the images below.
The script also writes PDFs and `paper-numbers-paper-cpu.json` there, leaving
the bundled results intact. Use `--out DIR` to choose another output directory.
Rendering reads all three campaigns and replays selected episodes.

For a quick check without rendering, run
`uv run python scripts/reproduce_paper.py --check all`. This checks the
bundled summary in `generated/seams/` and the raw scaling trials. Use
`--summary generated/reproduced-figures/paper-numbers-paper-cpu.json`
with `--check` to check a regenerated summary instead.

## Which experiment produces each figure?

The first table maps the panels to their inputs. The second gives the full
commands in execution order. Figures 1 and 3–6 are drawn by LaTeX. Figure 2
has a separate Python command at the end of this guide.
After running the relevant experiments, run the reproduction script above. Keep the
bundled outputs for any experiments you skip.

| Research question | Figure and panels | Experiment commands | Output PDF |
| --- | --- | --- | --- |
| RQ1 · Learning | 7a–f, Boids loss, weights and trajectories | `boids` | `rq1.pdf` |
| RQ1 · Learning | 7g–k, regions and clustering accuracy | `space-fluid-clusters` | `rq1.pdf` |
| RQ2 · Runtime adaptation | 8a and 9 top, channel faults and rerouting | `channel-adaptation` | `rq2-adaptation.pdf`, `rq2-snapshots.pdf` |
| RQ2 · Runtime adaptation | 8b–c and 9 bottom, permanent and transient faults in regions | `space-fluid-clusters` (same run as RQ1) | `rq2-adaptation.pdf`, `rq2-snapshots.pdf` |
| RQ2 · Decentralised execution | 8d, Boids position error | `boids` → `boids-adaptation` → `boids-devices` | `rq2-adaptation.pdf` |
| RQ3 · Scalability | 10a–b, rollout time and GPU speedup | `scripts/run_scaling_benchmarks.sh` | `rq3-scaling.pdf` |

## Run the experiments from scratch

Use a fresh working copy with an empty `generated/` directory to preserve the
reference results. Keep the paths below because the renderer looks for them
by name. Start with the CPU setup above. If a training campaign exits with
status 2 after reaching its time budget, repeat that command to resume.

| Paper result | Command |
| --- | --- |
| RQ1 · Fig. 7a–f, Boids learning | `uv run python -m examples.seams boids --profile paper-cpu` |
| RQ1 · Fig. 7g–k and RQ2 · Figs. 8b–c, 9 bottom, regions | `uv run python -m examples.seams space-fluid-clusters --profile compact-cpu --out generated/seams/comparison/clusters-sharp` |
| RQ2 · Figs. 8a, 9 top, channel | `uv run python -m examples.seams channel-adaptation --profile paper-cpu` |
| RQ2 · Boids batched reference | `uv run python -m examples.seams boids-adaptation --profile paper-cpu` |
| RQ2 · Boids per-device check | `uv run python -m examples.seams boids-devices --profile paper-cpu` |
| RQ3 · Fig. 10a–b, CPU and CUDA scaling | `bash scripts/run_scaling_benchmarks.sh` |

The scaling script changes the installed extras. Restore the CPU and Mesa
dependencies, then redraw and verify the figures.

```bash
uv sync --extra cpu --extra decentralized
uv run python scripts/reproduce_paper.py
```

For a CPU-only rerun of RQ1 and RQ2, skip the scaling script and keep
`aggregated.csv` and `raw_runs.csv` in both `generated/results/channel_scaling_multi_cpu/`
and `generated/results/channel_scaling_multi_cuda/`. Rendering uses the
aggregates and verification uses the individual trials.

## How to check RQ1

Figure 7 tests what the programs learn from observations. The upper row
compares motion predictions with a known teacher. The lower row evaluates
whether the learned regions agree with physical zones whose labels were
withheld during training. Paths below are relative to `generated/seams/`.

![Boids validation loss, learned weights and trajectories above the region maps and clustering scores.](docs/assets/seams/rq1.png)

**Figure 7.** Learning in Boids and coordination regions.

### Boids learning (Figure 7a–f)

The [Boids campaign](examples/seams/boids/campaign.py) uses 32 agents and
24 rounds per episode. The `paper-cpu` split has 16 training, 4 validation
and 20 test episodes. Inspect `boids-paper-cpu/manifest.json` for the
configuration and `boids-paper-cpu/data/traces.pt` for the teacher traces.

- **7a.** Compare DifField (`parametric`), GNN32 and GNN64 in
  `boids-paper-cpu/jobs/observed/<variant>/seed*/training.json`.
  The one-step loss adds position and velocity mean squared errors and
  divides by squared speed. Lines show the median over seeds 0–4 and
  shading spans the minimum to maximum. Markers identify the checkpoint
  with the lowest validation loss for each seed, breaking ties in favour
  of the earliest update. The JSON summary reports the median at the
  last update (500), which can differ from the selected checkpoint.
- **7b.** Divide each learned weight by its teacher value (separation
  0.05, alignment 0.9, cohesion 0.35). The panel shows the first 200
  updates. A ratio of one indicates recovery of the teacher weight.
- **7c–f.** Replay test episode 0 with seed 0 from the same initial state.
  The panels show the untrained program, trained DifField, GNN64 and the
  teacher. Each model feeds its own predictions into the next round.
  The position RMSE insets describe this one episode. In the bundle,
  training reduces DifField's RMSE from about 0.0612 to 0.00000653.

### Coordination regions (Figure 7g–k)

Use the same [clustering campaign](examples/seams/space_fluid/clusters.py)
as RQ2. Look under `comparison/clusters-sharp/static/episodes/<method>/seed*/`
for the clean batched evaluations.

- **7g–j.** The renderer replays static test episode 0 at round 95. It shows
  the sensed field, the true zones, the initial program and the learned
  program. It checks the replayed labels against `final_labels` in
  `static-batched-clean-4-0.3-0.json` for seed 0. The initial program
  yields seven regions in this example and the learned program yields four.
- **7k.** Compare `metrics.ari_final` in `static-batched-clean-*.json` and
  `moving-batched-clean-*.json` for models trained on static zones. Bars
  show mean final adjusted Rand index (ARI) with 95% intervals. The
  region count K averages `metrics.clusters_final` on static episodes.
  The initial program, DifField and the central GNN infer K. K-means
  receives K = 4, marked with an asterisk. The campaign also runs Ward
  clustering, which the figure omits.

### Training temperatures (no figure)

The [temperature study](examples/seams/space_fluid/temperatures.py) retrains the
regions program with both temperatures multiplied by 0.5, 1, 2 and 4, in one run
of 30 updates each. The bundled results are in
`generated/seams/comparison/temperatures.json`.

- **Higher temperatures.** With factors 2 and 4, `test_ari` stays at 1.0 on
  static zones and is 0.90 on drifting ones, against 0.98 with factor 1.
- **Halved temperatures.** `gradient_norm_max` grows to about 10^7, and
  `selected` is update 0, i.e. the initial program.
- **Smooth and hard loss.** See the `validation` entries with factor 1. At
  update 20, the checkpoint used in the paper, the smooth loss is 42% higher
  than the hard one. At update 30, the one selected in this study, it is 28%
  higher.

```bash
uv run python -m examples.seams.space_fluid.temperatures \
  --out generated/seams/comparison/temperatures.json
```

### Check the RQ1 reference values

The first checks concern the
training curve and a single trajectory. The last checks concern averages
over region episodes.

```bash
uv run python scripts/reproduce_paper.py --check rq1
```

## How to check RQ2

Paths below are relative to `generated/seams/`. The channel uses no learning.
Regions and Boids keep their learned parameters fixed during evaluation.
With asynchronous execution, each device updates with probability 0.5
per round after initialisation. The plots use 95% bootstrap intervals.
See [the figure code](examples/seams/paper_figures.py) for aggregation
and [the campaign guide](examples/seams/README.md) for resuming runs.

![Channel F1 and region ARI across faults, followed by the change in Boids position error under asynchronous execution.](docs/assets/seams/rq2-adaptation.png)

**Figure 8.** Runtime adaptation and decentralised execution.

### Channel rerouting (Figures 8a and 9, top)

[`channel-adaptation`](examples/seams/channel_adaptation.py) runs 10 seeds
with 1,000 devices for 700 rounds. An obstacle disables devices at round 100,
they rejoin with fresh state at 400, and the destination moves at 550.

In `channel-adaptation-paper-cpu/runs/seed*.json`, compare `curves.quality`
against `curves.frozen_quality` (the plan saved before the obstacle). Each
score is the F1 against the current reference channel, set to zero if the
selected devices fail to connect the endpoints. Recovery requires a score
of at least 0.95 for five consecutive rounds. In the bundled
`channel-adaptation-paper-cpu/summary.json`, all ten runs recover after
each event. Median recovery times are 81, 41 and 38 rounds, respectively.
Figure 9 replays seed 0 at rounds 99, 102 and 173.

### Coordination regions (Figures 8b–c and 9, bottom)

The [clustering campaign](examples/seams/space_fluid/clusters.py) supplies
both the static comparison in RQ1 and the fault episodes in RQ2. Under
`comparison/clusters-sharp/static/episodes/<method>/seed*/`, inspect
`curves.ari` in `distributed-<executor>-<condition>-*.json`. The adjusted
Rand index (ARI) measures agreement with the physical zones. Compare
`parametric` (learned) with `fixed-combined` (initial). The renderer removes
duplicate ARI traces before computing intervals.

| Panel | Executor and condition | What changes in the 96-round episode |
| --- | --- | --- |
| 8b | `sync` and `async-0.5`, `crash` | At round 32 the leaders elected just before the fault fail permanently. Each method can lose different devices. |
| 8c | `async-0.5`, `node_stop` | A fifth of devices pause for rounds 32–63. |
| 8c | `async-0.5`, `partition` | Links crossing the vertical midline disappear for rounds 32–63. |
| 8c | `async-0.5`, `link_loss` | Each undirected link has a 30% chance of dropping in each round from 32 to 63. |

In 8b, check the dip and subsequent recovery in ARI as devices elect new
leaders. In 8c, communication resumes at round 64. The dashed initial curve
pools the three faults. Use `scr_transient` in `paper-numbers-paper-cpu.json`
to compare each fault separately. Figure 9 replays the learned asynchronous
crash episode with seed 0 and index 0 at rounds 31, 34 and 61.

![Channel rerouting around an obstacle and regions electing new leaders after a crash.](docs/assets/seams/rq2-snapshots.png)

**Figure 9.** Channel and region snapshots before disruption, during disruption and after recovery.

### Boids execution (Figure 8d and the synchronous check)

Run `boids` first. The [adaptation stage](examples/seams/boids/adaptation.py)
records batched episodes with a split, crash and join at rounds 100, 200
and 300. The [device stage](examples/seams/boids/devices.py) checks the
synchronous learned program against the corresponding batched trajectories
for 20 episodes of 64 agents. The two summaries are under
`boids-paper-cpu/adaptation/` and `boids-paper-cpu/devices/`.

Figure 8d uses a separate **fault-free** comparison. During rendering,
`sync_async_rmse` replays test episodes from the trained checkpoints for
DifField, GNN32 and GNN64. Each model is compared with the teacher under
the same activation schedule. At each round the renderer computes
`100 × |RMSE_async − RMSE_sync|` for each seed and episode, then averages.
This gives the magnitude of the shift as a percentage of the box side.
Subtracting the two aggregate means in `boids_sync_async_rmse` cannot
reconstruct this curve.

### Check the RQ2 reference values

These checks cover one
reference result per experiment and the rounds selected for both snapshots.

```bash
uv run python scripts/reproduce_paper.py --check rq2
```

## How to check RQ3

Figure 10 measures the cost of a 100-round channel rollout on random
nearest-neighbour graphs. The [scaling script](scripts/run_scaling_benchmarks.sh)
runs CUDA first and CPU second. Each backend uses six device counts
(1,000 to 32,000 by doubling), five neighbourhood sizes (4, 8, 12, 16, 32)
and 32 seeds (101–132), for 960 trials per backend.

![CPU and GPU rollout times at 32 neighbours and GPU speedup across five neighbourhood sizes.](docs/assets/seams/rq3-scaling.png)

**Figure 10.** Channel rollout time and GPU speedup as the number of devices increases.

### Timing and speedup (Figure 10a–b)

The [benchmark](examples/channel/benchmark_scaling.py) builds the graph and
initialises the simulation before timing. It times the rollout with gradient
tracking disabled and synchronises CUDA before starting and stopping the
timer. Inspect `summary.json` for the configuration and `raw_runs.csv` for
individual trials under `generated/results/channel_scaling_multi_cpu/` and
`generated/results/channel_scaling_multi_cuda/`. Verify the `device` column
in each file, especially when using a new CUDA installation.

- **10a.** Filter `aggregated.csv` to `k_neighbors = 32`. For each device
  count, plot `mean_time_seconds` on each backend. Each mean uses the
  successful trials with finite timings. The unit is seconds per rollout.
- **10b.** Match rows by `(num_nodes, k_neighbors)` and divide the CPU
  mean by the CUDA mean for every pair. Values above one mean the GPU
  was faster. At 32,000 devices and 32 neighbours the bundled means are
  2.7044 s on CPU and 0.1914 s on CUDA, giving a speedup of 14.13×.

### Check the RQ3 results

This recomputes both panels from
individual timings and checks the summary. It works on CPU with the bundled
CSVs. Fresh measurements depend on hardware and system load, so the checks
use the measured times instead of requiring a particular speedup.

```bash
uv run python scripts/reproduce_paper.py --check rq3
```

## Figures 1–6 and the manuscript

Regenerate Figure 2 with the first command. The LaTeX build draws Figures
1, 3, 4, 5 and 6 from `combined.tex`, `space-time.tex`, `architecture.tex`,
`tensor-encoding.tex` and `round-step.tex` in `figures/`, respectively.
With a LaTeX distribution and latexmk installed, the second command builds
the manuscript using the PDFs in the paper directory.

```bash
uv run python examples/channel/running_example_figure.py \
  --out paper-2026-seams-diffield/figures/running-example.pdf
(cd paper-2026-seams-diffield && latexmk -pdf paper-2026-seams-diffield.tex)
```
