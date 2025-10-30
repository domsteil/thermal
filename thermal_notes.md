Getting Started with THRML

THRML is a JAX/XLA library that simulates the exact block‑Gibbs sampling programs that run natively on Extropic probabilistic computers. You describe a probabilistic graphical model (PGM) (nodes, local factors/interactions), choose block updates (a k‑coloring of the graph), plug in conditional samplers (e.g., softmax for Potts, sigmoid‑Bernoulli for spins, Gaussian conditionals), and THRML turns that into a vectorized, GPU‑accelerated sampler. 

The abstractions mirror the hardware: nodes ↔ sampling cells, edges/factors ↔ local couplings, block schedule ↔ clock phases, steps per sample ↔ hardware mixing iterations.

Spin Up a New VM on Lambda with GPUs

Install dependencies

pip install thrml equinox networkx matplotlib scikit-learn

"hello world"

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


From EBMs to DTMs (diffusion‑like denoising) in THRML

A single EBM sampler is one “layer”. A DTM composes T layers that learn to reverse a noising process.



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
    
Designing your own sampler with THRML

Define the graph

Use NetworkX or your own structure. Prefer local edges (plan for future hardware).

For non‑bipartite graphs, compute a small k‑coloring and pass a list/tuples of Block(...) to BlockGibbsSpec.

Choose node types & conditionals

Spin (±1 / {0,1}) → SpinGibbsConditional (fastest, maps perfectly to sigmoid RNG).

Categorical (K‑way) → CategoricalGibbsConditional (softmax).

Gaussian → custom sampler (your Gaussian example).

Add factors (energies)

THRML has discrete EBM helpers (SpinEBMFactor, CategoricalEBMFactor).

For custom forms, implement AbstractFactor.to_interaction_groups() (like your Gaussian example).

Schedule & parallelism

Use 2 colors when you can; otherwise group tuples so heterogeneous blocks of the same color advance at the same algorithmic time (your mixed spin/continuous example).

Vectorize for throughput

Batch chains with vmap; wrap the full call in jax.jit.

Keep node shapes/dtypes consistent inside each block (THRML enforces this for compilation).

Validate

Start small; verify moments (your MomentAccumulatorObserver pattern), check autocorrelation (for mixing), and visualize.



Forward (noise) coupling: add pairwise terms between current inputs and outputs 
Learned marginal: the step‑t latent EBM
Sampling: clamp run K Gibbs iterations to sample, pass to the next step

Sample, Claim and Apply Adaptive Correlation Penalty.
    
A tiny “observer” you’ll use a lot (drop‑in)

from thrml.observers import MomentAccumulatorObserver

# First/second moments on selected nodes/edges
first = [[(n,)] for n in list(G.nodes)[:64]]          # sample some nodes
second = [(a,b) for a,b in zip(u[:128], v[:128])]     # sample some edges
obs = MomentAccumulatorObserver(first + [second])

# Run: moments, _ = sample_with_observation(key, prog, schedule, init_state, [], obs.init(), obs)
# Compare to theory (Gaussian) or track over time for discrete models.

Great idea. Here’s a compact, hands‑on demo you can drop into a notebook or a single Python file. It teaches the **core THRML primitives**, **how they map to hardware**, and **how to reason about sampling programs** (mixing, coloring, locality, schedules).

---

# THRML Mini‑Clinic

**Build, run, and reason about a block‑Gibbs sampling program**

## What you’ll learn

* **Primitives & abstractions**: `Block`, `BlockGibbsSpec`, `Factor`, `InteractionGroup`, conditional samplers, `FactorSamplingProgram`, `SamplingSchedule`, observers.
* **Design dials**: graph locality & 2‑coloring, temperature, steps‑per‑sample, warmup, and clamping.
* **Hardware mental model**: nodes ↔ sampling cells, edges ↔ short wires, blocks ↔ clock phases.

---

## 0) Setup

```python
# !pip install thrml jax equinox networkx matplotlib scikit-learn
import jax, jax.numpy as jnp
import networkx as nx
import matplotlib.pyplot as plt

from thrml.block_management import Block
from thrml.block_sampling import BlockGibbsSpec, SamplingSchedule, sample_states
from thrml.models.discrete_ebm import SpinEBMFactor, SpinGibbsConditional
from thrml.factor import FactorSamplingProgram
```

---

## 1) Choose a local graph & color it (locality → 2‑coloring → parallelism)

**Reasoning.** Extropic hardware is most efficient on **local, sparse** graphs that are **k‑colorable**. A planar grid is 2‑colorable ⇒ **half the chip updates at once**.

```python
L = 32  # grid side length
G = nx.grid_graph(dim=(L, L), periodic=False)

# Relabel to immutable node ids THRML can store in arrays
node_map = {coord: object() for coord in G.nodes}
nx.relabel_nodes(G, node_map, copy=False)

# 2-coloring (checkerboard)
bicol = nx.bipartite.color(G)
color0 = [n for n, c in bicol.items() if c == 0]
color1 = [n for n, c in bicol.items() if c == 1]

# Edges as parallel arrays
u, v = map(list, zip(*G.edges()))

# (Optional) visualize the coloring
pos = {n: (coord[1], coord[0]) for coord, n in zip(nx.grid_graph(dim=(L, L)).nodes, G.nodes)}
plt.figure(figsize=(5,5))
nx.draw(G, pos=pos, node_size=10, node_color=['tab:orange' if n in color0 else 'black' for n in G.nodes], edgecolors='k', linewidths=0.2, width=0.2)
plt.title("2‑colorable grid (orange/black)")
plt.show()
```

---

## 2) Define factors (energy terms) and conditional sampler

We’ll use an **Ising model** (spins ∈ {−1, +1}) with **ferromagnetic couplings** and optional **bias** (external field). This maps 1:1 to hardware: a **linear current sum** + **sigmoid RNG** implements the Gibbs conditional.

```python
# Couplings (J > 0 encourages neighbors to match)
J_val = 0.6
J_edges = J_val * jnp.ones((len(u),), dtype=jnp.float32)

# Optional bias (external field) per node (here zero)
h_nodes = jnp.zeros((len(G.nodes),), dtype=jnp.float32)

# THRML factors: pairwise couplings & node biases
pair_fac = SpinEBMFactor([Block(u), Block(v)], J_edges)      # ∑_{(i,j)∈E} J_ij x_i x_j
field_fac = SpinEBMFactor([Block(list(G.nodes))], h_nodes)   # ∑_i h_i x_i

# Conditional sampler and block spec (2 blocks = 2 hardware phases)
beta = 1.0  # inverse temperature
sampler = SpinGibbsConditional(beta=beta)

spec = BlockGibbsSpec([Block(color0), Block(color1)], [])
prog = FactorSamplingProgram(spec, [sampler, sampler], [pair_fac, field_fac], [])
```

> **Hardware mapping**
>
> * **Nodes** → sampling cells (spin RNG + analog adder).
> * **Edges** → short wires for neighbor communication.
> * **Blocks** → clock phases (color0 then color1).

---

## 3) Pick a sampling schedule & run

**Reasoning.** More **warmup** and **steps_per_sample** improve mixing but cost energy/time. On hardware, **K** = (warmup + steps_per_sample×samples) is your main energy knob.

```python
key = jax.random.key(0)
n_chains = 64

schedule = SamplingSchedule(
    n_warmup=50,        # Gibbs iterations before recording
    n_samples=200,      # recorded samples per chain
    steps_per_sample=5  # Gibbs steps between recorded samples
)

# Initialize each block's spins randomly (True/False → {1,0}; library handles internal representation)
init_state = []
for blk in spec.free_blocks:
    key, sub = jax.random.split(key)
    init_state.append(jax.random.bernoulli(sub, 0.5, (n_chains, len(blk.nodes))))

keys = jax.random.split(key, n_chains)

# Collect full-state samples (for teaching; in practice you may stream to observers)
all_nodes_block = [Block(list(G.nodes))]
sample_fn = jax.jit(jax.vmap(lambda k, s: sample_states(k, prog, schedule, s, [], all_nodes_block)))
samples = sample_fn(keys, init_state)   # list with one Array: (n_chains, n_samples, num_nodes)
spins = samples[0]
spins.shape
```

---

## 4) Look at domain formation & basic stats

```python
# Visualize a final sample from chain 0
last = spins[0, -1].reshape(L, L)
plt.figure(figsize=(4,4)); plt.imshow(last, cmap="gray"); plt.title("One chain, last sample"); plt.axis("off"); plt.show()

# Magnetization per sample (mean spin) for chain 0
mag = jnp.mean(spins[0], axis=-1)  # (n_samples,)
plt.figure(); plt.plot(mag); plt.xlabel("sample idx"); plt.ylabel("magnetization"); plt.title("Magnetization over time"); plt.show()
```

> **Interpretation**
>
> * With **J>0** you’ll see **domains** of aligned spins (energy prefers neighbors equal).
> * Near **critical** J (or higher β), mixing slows—magnetization can be “sticky”. This is where denoising/DTM and ACP help in larger systems.

---

## 5) Reasoning about design dials

Here are small, focused changes you can try (each illustrates a principle that matters on hardware, too):

### A) Temperature / Coupling strength (mixing vs expressivity)

```python
# Try J_val = 0.2 (faster mixing, weaker domains) or 0.9 (strong domains, slower mixing)
```

### B) Locality & degree (communication cost)

```python
# Add a sparse set of "skip" edges (degree↑ ⇒ comms↑ ⇒ more energy in hardware)
skips = []
for (x1,y1),(x2,y2) in nx.grid_graph(dim=(L,L)).edges():
    if abs(x1 - x2) + abs(y1 - y2) == 2:  # Manhattan distance 2
        # Map back to our node IDs
        n1 = node_map[(x1,y1)]; n2 = node_map[(x2,y2)]
        skips.append((n1, n2))
if skips:
    u2, v2 = map(list, zip(*skips))
    J_skip = 0.15 * jnp.ones((len(u2),), dtype=jnp.float32)
    pair_fac2 = SpinEBMFactor([Block(u2), Block(v2)], J_skip)
    prog_skip = FactorSamplingProgram(spec, [sampler, sampler], [pair_fac, field_fac, pair_fac2], [])
```

> **Hardware note:** Longer wires = higher capacitance = higher **½·C·V²** per step. Prefer **short local** edges.

### C) Schedule (energy per sample vs quality)

```python
# Increase steps_per_sample to reduce correlation between recorded samples
# Increase n_warmup if initial state is far from equilibrium
```

### D) Clamping (conditional sampling)

```python
# “Paint” a small seed region +1 and sample the rest (e.g., inpainting/conditioning).
# Make a new spec with some nodes as clamped Blocks and pass their fixed values to sample_states.
```

---

## 6) Add a simple custom factor: “data attraction” (external observations)

**Goal.** Show how **factors** plug into the program when you have data. Suppose you measured noisy binary targets (y_i \in {0,1}) and want spins to agree with them softly. That’s just a **bias** (h_i = \lambda,(2y_i-1)).

```python
# Build a bias from data y
key, sub = jax.random.split(key)
y = jax.random.bernoulli(sub, 0.3, (len(G.nodes),))  # pretend labels
lam = 0.8
h_data = lam * (2*y.astype(jnp.float32) - 1.0)

data_fac = SpinEBMFactor([Block(list(G.nodes))], h_data)
prog_data = FactorSamplingProgram(spec, [sampler, sampler], [pair_fac, field_fac, data_fac], [])
```

> **Takeaway:** Many “custom priors/likelihoods” reduce to **local terms** (fields) or **pairwise couplings**. If you can keep them **local**, they map cleanly to hardware.

---

## 7) Quick diagnostics for mixing

A tiny helper to estimate **lag‑k autocorrelation** of a scalar diagnostic (e.g., magnetization) across samples:

```python
def acf_1d(x, maxlag=50):
    x = jnp.asarray(x); x = (x - x.mean())
    c = jnp.correlate(x, x, mode='full')[x.size-1:x.size+maxlag]
    return c / c[0]

mag_chain0 = jnp.mean(spins[0], axis=-1)  # (n_samples,)
rho = acf_1d(mag_chain0, 50)
plt.figure(); plt.plot(rho); plt.title("ACF of magnetization (chain 0)"); plt.xlabel("lag"); plt.ylabel("ρ(lag)"); plt.show()
```

> **Rule of thumb**
> If ACF decays slowly, increase `steps_per_sample`, reduce coupling, or modify the model (e.g., add latent structure / denoising chain). In training loops, use **Adaptive Correlation Penalty (ACP)** to keep chains near‑equilibrium.

---

## 8) How this generalizes (and points toward DTMs)

* Swap `SpinGibbsConditional` for `CategoricalGibbsConditional` → **Potts** (K‑way discrete).
* Mix `Spin` with a **Gaussian** sampler to get **Gaussian–Bernoulli EBMs** (continuous latents + discrete visibles).
* Chain multiple per‑step programs with a **forward tether** between “input” (x_t) and “output” (x_{t-1}) nodes → a **DTM** (diffusion‑like denoiser). Each step stays **local and easy to mix**.

---

## Cheat‑sheet: THRML primitives → hardware

| THRML                  | You specify                                 | Hardware intuition                     |
| ---------------------- | ------------------------------------------- | -------------------------------------- |
| `Block`                | parallel‑update node set (same dtype/shape) | Cells clocked together                 |
| `BlockGibbsSpec`       | free vs clamped blocks; k‑coloring          | Phased updates; clamped = forced state |
| `SpinEBMFactor` et al. | local couplings/fields                      | Short wires & local bias DACs          |
| Conditional sampler    | update law (sigmoid/softmax/Gaussian)       | RNG + sigmoid bias curve               |
| `SamplingSchedule`     | warmup, steps_per_sample, n_samples         | Mixing iterations per step             |
| Observers              | moment/ACF/energy logs                      | System telemetry                       |

---

## Suggested “classroom” exercises (5–10 minutes each)

1. **Temperature sweep:** plot magnetization ACF vs `beta` (or `J_val`). Discuss critical slowing down.
2. **Locality vs degree:** add a sparse set of skip edges; measure steps_per_sample needed for similar ACF decay.
3. **Conditional sampling:** clamp a cross‑shaped seed to +1 and sample the rest; visualize the propagated domain.
4. **Data‑attraction λ:** sweep `lam` and measure the fraction of spins matching `y`.

---

### Wrap‑up

This demo shows how to:

* **Build** a local PGM in THRML,
* **Map** it to hardware intuition,
* **Tune** schedules for mixing,
* **Extend** with simple data terms,
* And **reason** about trade‑offs you’ll face on a probabilistic computer.

If you want, tell me your target use case (e.g., conditional image generation, path planning, combinatorial optimization), and I’ll adapt this scaffold to a **task‑specific** sampling program (node types, factors, schedules, and diagnostics) you can run today on GPUs—and later map to Extropic hardware.

