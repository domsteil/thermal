## THRML Combinatorial Optimizer

**Solves weighted Max‑Cut (and general QUBOs) using block‑Gibbs sampling + greedy bit‑flip polishing.**
It’s modular: swap the instance builder (Max‑Cut/QUBO), change graph/coloring, tune schedule.

### Setup & Imports

```python
# !pip install thrml jax equinox networkx matplotlib numpy

import math
import jax
import jax.numpy as jnp
import numpy as np
import networkx as nx
from typing import Optional, Tuple, Dict, List

from thrml.block_management import Block
from thrml.block_sampling import BlockGibbsSpec, SamplingSchedule, sample_states
from thrml.models.discrete_ebm import SpinEBMFactor, SpinGibbsConditional
from thrml.factor import FactorSamplingProgram
```

---

## 1) Problem modeling

### 1A. Weighted Max‑Cut → Ising mapping

Max‑Cut: split nodes into two sets to maximize weight across the cut.
With spins ( s_i \in {-1,+1} ), the cut weight is
[
\mathrm{Cut}(s) = \sum_{(i,j)} w_{ij},\frac{1 - s_i s_j}{2}.
]
Maximizing the cut is equivalent to **minimizing**
[
E(s) = \frac{1}{2}\sum_{(i,j)} w_{ij}, s_i s_j,
]
which matches THRML’s Ising form (E(s) = - \sum J_{ij}s_i s_j - \sum h_i s_i) by setting
**(J_{ij} = -\tfrac{1}{2} w_{ij})** and (h_i = 0).

```python
def build_maxcut_instance(
    n: int,
    edge_prob: float = 0.2,
    w_minmax: Tuple[float, float] = (0.5, 1.5),
    seed: int = 0,
    balanced_penalty: float = 0.0,
):
    """
    Returns:
      G: networkx.Graph labeled by opaque node objects
      u, v: lists of edge endpoints (parallel arrays of nodes)
      J_edges: array of Ising couplings (-0.5 * w_ij), possibly adjusted for balance penalty
      h_nodes: array of node biases (zeros unless penalties)
      nodes_list: list of nodes (stable order)
      W_edges: original positive weights per edge (for reporting cut value)
    """
    rng = np.random.default_rng(seed)
    # Build Erdos-Renyi weighted graph on integer labels
    G_int = nx.erdos_renyi_graph(n, edge_prob, seed=seed)
    for (i, j) in G_int.edges():
        G_int[i][j]["weight"] = rng.uniform(*w_minmax)

    # Relabel nodes to unique objects (immutable, useful for THRML)
    node_map = {i: object() for i in G_int.nodes}
    G = nx.relabel_nodes(G_int, node_map, copy=True)

    nodes_list = list(G.nodes)
    node_index = {n: k for k, n in enumerate(nodes_list)}

    # Collect edges
    u_nodes, v_nodes, W_edges = [], [], []
    for (a, b, d) in G.edges(data=True):
        u_nodes.append(a); v_nodes.append(b); W_edges.append(float(d["weight"]))
    W_edges = jnp.array(W_edges, dtype=jnp.float32)

    # Ising couplings: J = -0.5 * W  (encourages opposite spins across heavy edges)
    J_edges = -0.5 * W_edges
    h_nodes = jnp.zeros((len(nodes_list),), dtype=jnp.float32)

    # Optional "balanced cut" penalty: lambda * (sum_i s_i)^2
    # Expands to constant + 2*lambda * sum_{i<j} s_i s_j.
    # So we add +2*lambda to every pair coupling (equivalently, shift J_edges by +2*lambda for each edge).
    if balanced_penalty > 0.0:
        J_edges = J_edges + (2.0 * balanced_penalty)

    return G, u_nodes, v_nodes, J_edges, h_nodes, nodes_list, W_edges
```

### 1B. (Optional) General QUBO ( \min_x x^\top Q x + c^\top x ) → Ising

For (x \in {0,1}^n), let (x=(1+s)/2). Then
[
E(s) = \tfrac{1}{4} s^\top Q s + \tfrac{1}{2}(Q\mathbf{1}+c)^\top s + \text{const}.
]
To fit THRML’s (E = -\sum_{i<j}J_{ij}s_i s_j - \sum_i h_i s_i), set:

* (J_{ij} = -\tfrac{1}{2} Q_{ij}) for (i<j)
* (h_i = -\tfrac{1}{2} (Q\mathbf{1} + c)_i)
  (diagonals of (Q) are constants).

```python
def qubo_to_ising(Q: np.ndarray, c: Optional[np.ndarray] = None):
    """
    Q: (n,n) symmetric numpy array
    c: (n,) vector or None
    Returns:
      u_nodes, v_nodes: edge endpoint indices (i < j)
      J_edges: Ising couplings for edges (float32)
      h_nodes: Ising node biases (float32)
    """
    assert Q.ndim == 2 and Q.shape[0] == Q.shape[1]
    n = Q.shape[0]
    Q = (Q + Q.T) / 2.0  # symmetrize
    if c is None:
        c = np.zeros(n, dtype=np.float64)
    ones = np.ones(n, dtype=np.float64)

    # Pairwise couplings: J_ij = -0.5 * Q_ij (i < j)
    u_idx, v_idx, J = [], [], []
    for i in range(n):
        for j in range(i+1, n):
            if Q[i, j] != 0.0:
                u_idx.append(i); v_idx.append(j); J.append(-0.5 * Q[i, j])
    J_edges = jnp.array(J, dtype=jnp.float32)

    # Node biases: h_i = -0.5 * (Q 1 + c)_i
    h_nodes = -0.5 * jnp.array(Q @ ones + c, dtype=jnp.float32)

    return u_idx, v_idx, J_edges, h_nodes
```

---

## 2) THRML program construction (general graphs)

We need a **proper graph coloring** (no adjacent nodes share a block) so we can update each color **in parallel**—exactly like clock phases on hardware.

```python
def greedy_coloring_blocks(G: nx.Graph) -> List[Block]:
    """
    Greedy coloring (NetworkX) -> list of Blocks, one per color class.
    """
    color_map: Dict[object, int] = nx.coloring.greedy_color(G, strategy="largest_first")
    max_color = max(color_map.values()) if color_map else -1
    blocks = []
    for c in range(max_color + 1):
        nodes_c = [n for n, cc in color_map.items() if cc == c]
        if nodes_c:
            blocks.append(Block(nodes_c))
    return blocks

def build_spin_program(
    G: nx.Graph,
    u_nodes: List[object],
    v_nodes: List[object],
    J_edges: jnp.ndarray,
    h_nodes: jnp.ndarray,
    beta: float = 1.0,
):
    """
    Build a THRML FactorSamplingProgram for a generic graph.
    """
    blocks = greedy_coloring_blocks(G)
    spec = BlockGibbsSpec(blocks, [])

    # Pairwise and field factors
    pair_fac = SpinEBMFactor([Block(u_nodes), Block(v_nodes)], J_edges)
    field_fac = SpinEBMFactor([Block(list(G.nodes))], h_nodes)

    sampler = SpinGibbsConditional(beta=beta)
    prog = FactorSamplingProgram(spec, [sampler for _ in spec.free_blocks], [pair_fac, field_fac], [])
    return prog, spec
```

---

## 3) Utility: energy & cut value, greedy “polish”

```python
def bool_to_spin(b: jnp.ndarray) -> jnp.ndarray:
    """Convert bools {False,True} to spins {-1,+1}"""
    return jnp.where(b, 1.0, -1.0)

def energy_from_spins(
    s: jnp.ndarray,
    u_idx: jnp.ndarray,
    v_idx: jnp.ndarray,
    J_edges: jnp.ndarray,
    h_nodes: jnp.ndarray,
) -> jnp.ndarray:
    """
    E(s) = -sum_k J_k * s[u_k]*s[v_k] - sum_i h_i * s[i]
    Shapes: s:(N,), u_idx/v_idx:(M,), J_edges:(M,), h_nodes:(N,)
    """
    pair = -jnp.sum(J_edges * s[u_idx] * s[v_idx])
    field = -jnp.sum(h_nodes * s)
    return pair + field

def cut_value_from_spins(
    s: jnp.ndarray, u_idx: jnp.ndarray, v_idx: jnp.ndarray, W_edges: jnp.ndarray
) -> jnp.ndarray:
    """
    Weighted cut = sum_k w_k * (1 - s[u_k]*s[v_k]) / 2
    """
    return jnp.sum(W_edges * (1.0 - s[u_idx] * s[v_idx]) * 0.5)

def greedy_bitflip_polish(
    s0: jnp.ndarray,
    u_idx: jnp.ndarray,
    v_idx: jnp.ndarray,
    J_edges: jnp.ndarray,
    h_nodes: jnp.ndarray,
    max_passes: int = 10,
):
    """
    Parallel bit-flip descent to a local minimum.
    Flips any spin that reduces energy (ΔE < 0). Repeats for a few passes.
    """
    N = s0.shape[0]
    s = s0

    def one_pass(s):
        # local fields: f_i = h_i + sum_{edges k} J_k s[neighbor]
        field = h_nodes + jnp.zeros_like(s)
        field = field.at[u_idx].add(J_edges * s[v_idx])
        field = field.at[v_idx].add(J_edges * s[u_idx])

        # ΔE_i = 2 * s_i * field_i ; flip if negative
        delta = 2.0 * s * field
        flips = delta < 0.0
        s_new = jnp.where(flips, -s, s)
        improved = jnp.any(flips)
        return s_new, improved

    def body_fun(i, carry):
        s_cur, any_flip = carry
        s_new, improved = one_pass(s_cur)
        return (s_new, any_flip | improved)

    s_best, _ = jax.lax.fori_loop(0, max_passes, body_fun, (s, jnp.array(False)))
    return s_best
```

---

## 4) The optimizer: multi‑start Gibbs + greedy polish

* We run **many restarts in parallel** (batched chains) to explore basins.
* Each restart executes a short **Gibbs run at low temperature** (high β) to bias toward low energy.
* Then we **greedy‑polish** to a local minimum.
* We keep the **best solution** (min energy / max cut).

```python
def solve_maxcut_with_thrml(
    n: int = 200,
    edge_prob: float = 0.2,
    w_minmax: Tuple[float, float] = (0.5, 1.5),
    balanced_penalty: float = 0.0,
    beta: float = 3.0,                 # low temperature (higher = greedier)
    warmup: int = 50,                  # Gibbs warmup steps
    steps: int = 200,                  # Gibbs steps after warmup
    n_restarts: int = 128,             # parallel chains
    seed: int = 0,
):
    # Build instance
    G, u_nodes, v_nodes, J_edges, h_nodes, nodes_list, W_edges = build_maxcut_instance(
        n, edge_prob, w_minmax, seed=seed, balanced_penalty=balanced_penalty
    )
    node_index = {n: i for i, n in enumerate(nodes_list)}

    # Integers for energy/cut utilities
    u_idx = jnp.array([node_index[n] for n in u_nodes], dtype=jnp.int32)
    v_idx = jnp.array([node_index[n] for n in v_nodes], dtype=jnp.int32)

    # THRML program
    prog, spec = build_spin_program(G, u_nodes, v_nodes, J_edges, h_nodes, beta=beta)

    # Sampling schedule: record 1 sample after warmup+steps
    schedule = SamplingSchedule(n_warmup=warmup, n_samples=1, steps_per_sample=steps)

    # Random init state for each block
    key = jax.random.key(seed)
    init_state = []
    for blk in spec.free_blocks:
        key, sub = jax.random.split(key)
        init_state.append(jax.random.bernoulli(sub, 0.5, (n_restarts, len(blk.nodes))))

    # Observe entire graph to get final states in canonical node order
    observe_blocks = [Block(nodes_list)]

    # Run all chains (jit + vmap)
    sample_fn = jax.jit(jax.vmap(lambda k, s: sample_states(k, prog, schedule, s, [], observe_blocks)))
    keys = jax.random.split(key, n_restarts)
    samples_list = sample_fn(keys, init_state)  # returns [Array]; shape: (n_restarts, n_samples=1, N)
    spins_bool = samples_list[0][:, -1, :]      # (n_restarts, N)
    spins = bool_to_spin(spins_bool)            # (n_restarts, N)

    # Greedy polish each chain independently
    polish_fn = jax.jit(jax.vmap(lambda s: greedy_bitflip_polish(s, u_idx, v_idx, J_edges, h_nodes, max_passes=10)))
    spins_polished = polish_fn(spins)

    # Energies & cuts
    energy_fn = jax.jit(jax.vmap(lambda s: energy_from_spins(s, u_idx, v_idx, J_edges, h_nodes)))
    cut_fn = jax.jit(jax.vmap(lambda s: cut_value_from_spins(s, u_idx, v_idx, W_edges)))

    energies = energy_fn(spins_polished)
    cuts = cut_fn(spins_polished)

    best_idx = int(jnp.argmin(energies))
    best_s = spins_polished[best_idx]
    best_energy = float(energies[best_idx])
    best_cut = float(cuts[best_idx])

    return {
        "graph": G,
        "nodes": nodes_list,
        "u_idx": u_idx,
        "v_idx": v_idx,
        "W_edges": W_edges,
        "J_edges": J_edges,
        "h_nodes": h_nodes,
        "beta": beta,
        "spins": best_s,
        "energy": best_energy,
        "cut": best_cut,
        "n_restarts": n_restarts,
        "settings": dict(warmup=warmup, steps=steps, balanced_penalty=balanced_penalty),
    }
```

**Usage example**

```python
res = solve_maxcut_with_thrml(
    n=200,
    edge_prob=0.15,
    w_minmax=(0.5, 2.0),
    balanced_penalty=0.0,  # try 0.01 for balanced partitions
    beta=3.0,
    warmup=50,
    steps=300,
    n_restarts=128,
    seed=42,
)
print(f"Best cut weight: {res['cut']:.3f}   Energy: {res['energy']:.3f}   Restarts: {res['n_restarts']}")
```

---

## 5) Reasoning & tips (designing the optimizer)

* **Locality & coloring.** We used a **greedy graph coloring** so no block contains neighbors; this is exactly how you’d clock phases on hardware. Fewer colors ⇒ more parallelism per sweep.
* **Temperature (β).** Higher **β** makes Gibbs more “greedy” (lower entropy), which is good late in the search but can get stuck. For tougher graphs, run a short **anneal**: try `beta_schedule = [0.5, 1.0, 2.0, 3.0]`, running a few dozen steps at each. (Simple way: re‑build `prog` with a new `beta` and feed the last spins back as the next init.)
* **Restarts.** Parallel restarts help jump basins; we vectorize them with `vmap`.
* **Greedy polish.** The bit‑flip descent uses the exact ΔE test; it’s cheap and often gives a strong final nudge to a local optimum.
* **Constraints.** Many constraints can be encoded as **quadratic penalties** (kept local where possible). The “balanced cut” example adds (\lambda (\sum_i s_i)^2) ⇒ a uniform shift in pairwise couplings.

---

## 6) Extending to general QUBOs

* Use `qubo_to_ising(Q, c)` to obtain ((J, h)).
* Build a graph with edges for non‑zero (J_{ij}); use the same THRML scaffolding:

  ```python
  # Example: QUBO of size n
  n = 100
  Q = np.zeros((n, n))
  # ... fill Q and optional c ...
  u_idx, v_idx, J_edges, h_nodes = qubo_to_ising(Q, c=None)

  # Create a graph from indices
  nodes = [object() for _ in range(n)]
  G = nx.Graph()
  for i, n_i in enumerate(nodes): G.add_node(n_i)
  u_nodes = [nodes[i] for i in u_idx]
  v_nodes = [nodes[j] for j in v_idx]

  # Then: prog, spec = build_spin_program(G, u_nodes, v_nodes, J_edges, h_nodes, beta=2.0)
  # and follow the same multi-start + polish routine.
  ```

---

## 7) (Optional) Next upgrades

* **Annealing:** run multiple stages with increasing β (e.g., geometric schedule), feeding the last state to the next stage.
* **Parallel tempering (replica exchange):** keep replicas at different β in parallel, occasionally swap entire states of adjacent β if the Metropolis ratio accepts; this helps jump energy barriers.
* **Decimation:** after a run, **fix** high‑confidence spins (|magnetization|≈1 across restarts), shrink the problem, and repeat.

---

### Wrap‑up

This optimizer shows how to **design and reason about** THRML sampling programs for combinatorial problems:

* Map the objective to a **local Ising/Potts** energy (J, h).
* Choose a **coloring → blocks** (parallel updates).
* Tune **β, steps, restarts**, and add a lightweight **greedy polish**.

Tell me which problem class you want to target next (e.g., MAX‑SAT, TSP with 1‑hot constraints, constrained assignment). I’ll drop in the energy mapping (penalties) and a tuned schedule tailored to that structure.
