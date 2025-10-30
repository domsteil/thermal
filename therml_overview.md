Awesome—this is a great primer. Below is a practical “getting‑started + mental‑model” guide that ties your THRML examples to how Extropic‑style probabilistic hardware works, and shows how to adapt the patterns to your own workloads (including denoising/DTM‑style pipelines).

---

## What THRML gives you (in one paragraph)

**THRML** is a JAX/XLA library that **simulates the exact block‑Gibbs sampling programs** that run natively on Extropic probabilistic computers. You describe a **probabilistic graphical model (PGM)** (nodes, local factors/interactions), choose **block updates** (a k‑coloring of the graph), plug in **conditional samplers** (e.g., softmax for Potts, sigmoid‑Bernoulli for spins, Gaussian conditionals), and THRML turns that into a vectorized, **GPU‑accelerated** sampler. The abstractions mirror the hardware: *nodes ↔ sampling cells*, *edges/factors ↔ local couplings*, *block schedule ↔ clock phases*, *steps per sample ↔ hardware mixing iterations*.

---

## Quickstart checklist

1. **Install JAX + THRML**

   * Use a recent Python (3.10+ recommended).
   * Install JAX for your accelerator (CPU/CUDA/ROCm) per JAX’s instructions, then:

     ```bash
     pip install thrml equinox networkx matplotlib scikit-learn
     ```
2. **Sanity check your GPU / TPU**

   ```python
   import jax
   print(jax.devices())  # should list GPU/TPU if available
   ```
3. **Run a “hello world” Ising (binary Potts) in ~30 lines**
   (Minimal, built on your Potts example—no observers, just samples.)

   ```python
   import jax, jax.numpy as jnp, networkx as nx
   from thrml.block_management import Block
   from thrml.block_sampling import BlockGibbsSpec, SamplingSchedule, sample_states
   from thrml.models.discrete_ebm import SpinEBMFactor, SpinGibbsConditional
   from thrml.factor import FactorSamplingProgram

   L = 32
   G = nx.grid_graph(dim=(L, L), periodic=False)
   node_map = {coord: object() for coord in G.nodes}  # each node is a unique handle
   nx.relabel_nodes(G, node_map, copy=False)
   bicol = nx.bipartite.color(G)
   color0 = [n for n,c in bicol.items() if c == 0]
   color1 = [n for n,c in bicol.items() if c == 1]
   u, v = map(list, zip(*G.edges()))

   # Ferromagnetic Ising: J>0 encourages neighbors to match
   J = 0.5 * jnp.ones((len(u),))
   # No external field (bias)
   h = jnp.zeros((len(G.nodes),))

   # Factors: pairwise couplings and single-node fields
   pair_fac = SpinEBMFactor([Block(u), Block(v)], J)     # edges
   field_fac = SpinEBMFactor([Block(list(G.nodes))], h)  # node biases

   spec = BlockGibbsSpec([Block(color0), Block(color1)], [])
   sampler = SpinGibbsConditional(beta=1.0)  # temperature via beta

   prog = FactorSamplingProgram(spec, [sampler, sampler], [pair_fac, field_fac], [])

   key = jax.random.key(0)
   n_chains = 64
   schedule = SamplingSchedule(n_warmup=50, n_samples=200, steps_per_sample=5)

   # Random ±1 init for each block
   init_state = []
   for blk in spec.free_blocks:
       key, sub = jax.random.split(key)
       init_state.append(jax.random.bernoulli(sub, 0.5, (n_chains, len(blk.nodes))))

   keys = jax.random.split(key, n_chains)
   # Collect spin samples for all nodes (one Block covers all nodes list)
   all_nodes_block = [Block(list(G.nodes))]
   samples = jax.jit(jax.vmap(lambda k, s: sample_states(k, prog, schedule, s, [], all_nodes_block)))(keys, init_state)
   print([x.shape for x in samples])  # [(n_chains, n_samples, num_nodes)]
   ```

   You should see **domain formation** if you visualize one chain’s last sample as an L×L image (map True/False to ±1).

---

## The THRML mental model (and how it maps to hardware)

| THRML concept                                                      | What it is                                                        | Hardware analogue                                          |
| ------------------------------------------------------------------ | ----------------------------------------------------------------- | ---------------------------------------------------------- |
| **Node classes** (`SpinNode`, `CategoricalNode`, `ContinuousNode`) | Variable types                                                    | **Sampling cell types** (Bernoulli, categorical, Gaussian) |
| **Factor / InteractionGroup**                                      | Local energy terms; reduces to **directed** per‑node interactions | **Local couplings** (short wires; resistive adders)        |
| **Conditional sampler**                                            | Update rule per node type (sigmoid, softmax, Gaussian)            | **RNG + bias curve** (sigmoid), analog add, latch          |
| **BlockGibbsSpec**                                                 | Partition of nodes into parallel‑update blocks                    | **Clock phases / chromatic schedule**                      |
| **SamplingSchedule**                                               | Warmup/steps per sample/num samples                               | **Mixing iterations K**, readout cadence                   |
| **Observers**                                                      | Statistics/logs per step                                          | **Counters/telemetry** in system controller                |

**Why bipartite grids show up so often:** they’re 2‑colorable, so **half the chip updates in parallel** per phase (massive parallelism, minimal conflicts).

---

## Patterns from your examples (and when to use them)

### 1) **Potts model** (categorical variables, softmax conditional)

* Great for **segmentation**, **discrete labeling**, or **coarse symbol dynamics**.
* In hardware: categorical RNGs are feasible but costlier than binary; binary spins are the cheapest path.

### 2) **Gaussian PGM** (continuous variables, Gaussian conditional)

* Demonstrates THRML’s **heterogeneous graph** handling and custom samplers.
* In production you’d rarely Gibbs‑sample a pure Gaussian (Cholesky wins); but **Gaussian–Bernoulli** hybrids are extremely useful (see below).

### 3) **Deep Gaussian–Bernoulli EBM** (continuous + spin layers)

* A workhorse for **latent‑variable EBMs**. In hardware, Gaussian nodes imply either **analog signaling** or **bit embeddings**; spins remain ultra‑cheap.

---

## Designing your own sampler with THRML

1. **Define the graph**

   * Use NetworkX or your own structure. Prefer **local** edges (plan for future hardware).
   * For non‑bipartite graphs, compute a small **k‑coloring** and pass a list/tuples of `Block(...)` to `BlockGibbsSpec`.

2. **Choose node types & conditionals**

   * **Spin (±1 / {0,1})** → `SpinGibbsConditional` (fastest, maps perfectly to sigmoid RNG).
   * **Categorical (K‑way)** → `CategoricalGibbsConditional` (softmax).
   * **Gaussian** → custom sampler (your Gaussian example).

3. **Add factors (energies)**

   * THRML has **discrete EBM** helpers (`SpinEBMFactor`, `CategoricalEBMFactor`).
   * For custom forms, implement `AbstractFactor.to_interaction_groups()` (like your Gaussian example).

4. **Schedule & parallelism**

   * Use **2 colors** when you can; otherwise group tuples so **heterogeneous blocks** of the same color advance at the same algorithmic time (your mixed spin/continuous example).

5. **Vectorize for throughput**

   * Batch chains with `vmap`; wrap the full call in `jax.jit`.
   * Keep **node shapes/dtypes** consistent inside each block (THRML enforces this for compilation).

6. **Validate**

   * Start small; verify **moments** (your `MomentAccumulatorObserver` pattern), check **autocorrelation** (for mixing), and visualize.

---

## From EBMs to **DTMs** (diffusion‑like denoising) in THRML

A single EBM sampler is one “layer”. A **DTM** composes **T layers** that learn to reverse a noising process.

**Step structure** (for discrete noise):

* **Forward (noise) coupling**: add pairwise terms between current inputs (x_t) and outputs (x_{t-1}), i.e. an `E_f` factor:
  (E_f^{t-1}(x_{t-1}, x_t) = \sum_i \Gamma_i(t); x_{t-1,i}, x_{t,i}).
* **Learned marginal**: the step‑(t) latent EBM (E_\theta^{t-1}(x_{t-1}, z_{t-1})) (your usual Potts/Ising/Gaussian‑Bernoulli factors).
* **Sampling**: clamp (x_t), run **K** Gibbs iterations to sample ((x_{t-1}, z_{t-1})), pass (x_{t-1}) to the next step.

**THRML template (pseudocode)**:

```python
# Prebuild per-step programs
programs = []
for t in range(T):
    blocks, samplers = ...  # as usual
    factors = []
    factors += [ForwardCouplingFactor(Gamma_t, Block(x_prev_nodes), Block(x_curr_nodes))]  # E_f
    factors += learned_latent_factors_for_step_t  # E_theta with latents z
    programs.append(FactorSamplingProgram(BlockGibbsSpec(blocks, []), samplers, factors, []))

def denoise_sample(key):
    x = sample_simple_noise(key)          # x_T
    for t in reversed(range(T)):
        x = run_step(programs[t], x, K=Kmix)  # clamp x_t, sample x_{t-1}, z_{t-1}
    return x  # x_0
```

**Training loop sketch**:

* For each minibatch and each step (t):

  1. Sample ((x_{t-1}, x_t)) from the **forward noising** process.
  2. Clamp (x_t), run Gibbs K steps to estimate the **two expectations** in the EBM gradient (THRML makes these inner loops ergonomic).
  3. Apply **Adaptive Correlation Penalty (ACP)**: monitor lag‑K autocorrelation; increase penalty if mixing slows.

> **Tip:** Structure your EBM factors so each step’s graph stays **local and sparse**, and keep (K_{\text{mix}}) modest (≈100–300). That’s the DTM advantage.

---

## Performance & scaling tips (so your sim “feels” like hardware)

* **Exploit locality.** Favor grids/meshes/short skips. Long‑range edges cost more (and will on hardware).
* **Minimize k‑coloring.** 2‑color if at all possible; if not, keep k small—each color adds a serial phase.
* **Batch chains** (outer dimension) and **jit** the full sampling call. Avoid Python loops inside the hot path.
* **Static shapes & dtypes** per block. THRML pads heterogeneity for you; keeping blocks homogeneous speeds up XLA.
* **RNG care.** Split keys once per chain; hand the whole schedule (warmup/steps) to a single compiled function.
* **Measure mixing.** Track lag‑K **autocorrelation** of low‑dim embeddings (PCA or random projections). Adjust (K) or regularization accordingly.
* **Memory watch.** Samples array = `n_chains × n_samples × n_nodes`. Downsample or stream to observers if needed.

---

## Common gotchas & how to avoid them

* **“Why doesn’t my Gibbs chain move?”**
  Too‑strong couplings (low “temperature”) or non‑bipartite graph without enough colors. Lighten couplings, add colors, or increase (K).
* **“Compilation is slow / re‑compiling.”**
  Keep **shapes static**, avoid Python branches inside `sample()` that depend on data shapes; jit the top‑level only.
* **“Results are noisy.”**
  Increase `n_chains` or `n_samples` per chain; for Gaussians, compare **moments** to ground truth like you did.

---

## How to map your THRML model to future Extropic hardware

* **Binary first.** Design primary models in **spins** (±1) when possible—best hardware match.
* **Locality is king.** Keep degree low and edges short (grids + a few skips).
* **Blocks ↔ clocking.** Two blocks → two hardware phases. More blocks increase latency.
* **Schedule** (K) with energy in mind. Each Gibbs step on hardware is ~constant energy per cell; the main knob is **how many steps** you need for mixing.

---

## If you want to push toward real ML tasks now

* **Conditional generation:** Concatenate class bits to visibles; clamp label nodes during sampling (use milder label noising during training to avoid “freezing”).
* **Hybrid models (HTDML):** Put a **small encoder/decoder** around a big latent EBM/DTM. Keep the neural nets **tiny** (1–2 orders of magnitude smaller) so the probabilistic core dominates energy.
* **Learned Potts/Ising for vision:** Use image patches as nodes (or embed grayscale to few bits), fit pairwise couplings + local fields; evaluate with FID/precision‑recall.

---

## A tiny “observer” you’ll use a lot (drop‑in)

```python
from thrml.observers import MomentAccumulatorObserver

# First/second moments on selected nodes/edges
first = [[(n,)] for n in list(G.nodes)[:64]]          # sample some nodes
second = [(a,b) for a,b in zip(u[:128], v[:128])]     # sample some edges
obs = MomentAccumulatorObserver(first + [second])

# Run: moments, _ = sample_with_observation(key, prog, schedule, init_state, [], obs.init(), obs)
# Compare to theory (Gaussian) or track over time for discrete models.
```

---

### TL;DR next steps for you

1. **Pick your data & target variable type** (binary/categorical/continuous embeddings).
2. **Sketch a local graph** that “feels” like hardware (2‑color if you can).
3. **Start with a single EBM** (your Potts/Ising/Gaussian‑Bernoulli patterns), validate with observers.
4. **Wrap it into a DTM** (add forward couplings, per‑step latent EBMs, fixed (K_{\text{mix}})), then add ACP.
5. **Iterate on k‑coloring / connectivity / (K)** while watching **mixing** and **sample quality**.

If you share what workload you want to accelerate (e.g., conditional image generation, trajectory planning, ranking), I can sketch the exact node types, factorization, block schedule, and a THRML scaffold tailored to it.
