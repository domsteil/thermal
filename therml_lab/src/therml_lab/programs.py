from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp

from .config import SamplingConfig
from .graphs import greedy_coloring_blocks


def _ensure_spin_dependencies():
    try:
        from thrml.models.discrete_ebm import SpinEBMFactor  # noqa: F401
    except ImportError as exc:  # pragma: no cover - guard rail
        raise RuntimeError("Spin program helpers require the `thrml` package.") from exc


def _ensure_categorical_dependencies():
    try:
        from thrml.models.discrete_ebm import CategoricalEBMFactor  # noqa: F401
    except ImportError as exc:  # pragma: no cover - guard rail
        raise RuntimeError("Categorical program helpers require the `thrml` package.") from exc


@dataclass
class SpinProgramBundle:
    spec: any
    spin_blocks: Tuple[object, ...]
    spin_u: Tuple[object, ...]
    spin_v: Tuple[object, ...]
    spin_order: Tuple[object, ...]
    block_indices: Tuple[jnp.ndarray, ...]
    node_mapping: Dict[object, object]
    original_nodes: Tuple[object, ...]
    original_indices: Tuple[int, ...]
    program: Optional[object] = None

    @property
    def num_nodes(self) -> int:
        return len(self.spin_order)

    def with_parameters(self, J_edges, h_nodes):
        """Return a new bundle with updated couplings/bias."""
        _ensure_spin_dependencies()
        from thrml.block_management import Block
        from thrml.factor import FactorSamplingProgram
        from thrml.models.discrete_ebm import SpinEBMFactor, SpinGibbsConditional

        pair_factor = SpinEBMFactor(
            [Block(list(self.spin_u)), Block(list(self.spin_v))],
            J_edges,
        )
        field_factor = SpinEBMFactor([Block(list(self.spin_order))], h_nodes)
        samplers = [SpinGibbsConditional() for _ in self.spec.free_blocks]
        program = FactorSamplingProgram(self.spec, samplers, [pair_factor, field_factor], [])
        return replace(self, program=program)

    def sample_states(
        self,
        schedule,
        init_state: Sequence[jnp.ndarray],
        keys: jax.Array,
        clamp_payload: Optional[Sequence[jnp.ndarray]] = None,
        node_groups: Optional[Sequence[Sequence[object]]] = None,
        jit: bool = True,
    ):
        """Run the sampler and return observed states (list per requested block)."""
        if self.program is None:
            raise ValueError("Program is not initialised. Call `with_parameters` first.")
        from thrml.block_management import Block
        from thrml.block_sampling import sample_states as _sample_states

        clamp_payload = list(clamp_payload or [])

        if node_groups is None:
            normalized_groups = [list(self.spin_order)]
        else:
            if not node_groups:
                normalized_groups = []
            else:
                first = node_groups[0]
                if isinstance(first, (list, tuple)):
                    normalized_groups = [list(group) for group in node_groups]
                else:
                    normalized_groups = [list(node_groups)]

        observe_blocks = [Block(group) for group in normalized_groups]

        def _sample(rng, state):
            return _sample_states(rng, self.program, schedule, state, clamp_payload, observe_blocks)

        batched = jax.vmap(_sample)
        if jit:
            batched = jax.jit(batched)
        return batched(keys, init_state)

    def spins_from_blocks(self, block_states: Sequence[jnp.ndarray]) -> jnp.ndarray:
        """Assemble full-state boolean spins from block-aligned states."""
        if not block_states:
            raise ValueError("block_states must be non-empty")
        n_chains = block_states[0].shape[0]
        spins = jnp.zeros((n_chains, len(self.spin_order)), dtype=block_states[0].dtype)
        for arr, idx in zip(block_states, self.block_indices):
            spins = spins.at[:, idx].set(arr)
        return spins

    def blocks_from_spins(self, spins_bool: jnp.ndarray) -> List[jnp.ndarray]:
        """Split full-state spins into block-aligned states."""
        return [spins_bool[:, idx] for idx in self.block_indices]

    def spins_in_original_order(self, spins_bool: jnp.ndarray) -> jnp.ndarray:
        """Reorder spins to the original graph node ordering."""
        indices = jnp.array(self.original_indices, dtype=jnp.int32)
        return spins_bool[:, indices]


@dataclass
class CategoricalProgramBundle:
    spec: any
    cat_blocks: Tuple[object, ...]
    cat_u: Tuple[object, ...]
    cat_v: Tuple[object, ...]
    cat_order: Tuple[object, ...]
    block_indices: Tuple[jnp.ndarray, ...]
    node_mapping: Dict[object, object]
    original_nodes: Tuple[object, ...]
    original_indices: Tuple[int, ...]
    n_categories: int
    program: Optional[object] = None

    @property
    def num_nodes(self) -> int:
        return len(self.cat_order)

    def with_parameters(
        self,
        pair_weights: Optional[jnp.ndarray] = None,
        bias_weights: Optional[jnp.ndarray] = None,
    ):
        """Return a new bundle with updated categorical parameters."""
        _ensure_categorical_dependencies()
        from thrml.block_management import Block
        from thrml.factor import FactorSamplingProgram
        from thrml.models.discrete_ebm import CategoricalEBMFactor, CategoricalGibbsConditional

        factors = []
        if pair_weights is not None:
            factors.append(
                CategoricalEBMFactor(
                    [Block(list(self.cat_u)), Block(list(self.cat_v))],
                    pair_weights,
                )
            )
        if bias_weights is not None:
            factors.append(
                CategoricalEBMFactor(
                    [Block(list(self.cat_order))],
                    bias_weights,
                )
            )
        samplers = [CategoricalGibbsConditional(self.n_categories) for _ in self.spec.free_blocks]
        program = FactorSamplingProgram(self.spec, samplers, factors, [])
        return replace(self, program=program)

    def sample_states(
        self,
        schedule,
        init_state: Sequence[jnp.ndarray],
        keys: jax.Array,
        clamp_payload: Optional[Sequence[jnp.ndarray]] = None,
        node_groups: Optional[Sequence[Sequence[object]]] = None,
        jit: bool = True,
    ):
        """Run the categorical sampler and return observed states."""
        if self.program is None:
            raise ValueError("Program is not initialised. Call `with_parameters` first.")
        from thrml.block_management import Block
        from thrml.block_sampling import sample_states as _sample_states

        clamp_payload = list(clamp_payload or [])

        if node_groups is None:
            normalized_groups = [list(self.cat_order)]
        else:
            if not node_groups:
                normalized_groups = []
            else:
                first = node_groups[0]
                if isinstance(first, (list, tuple)):
                    normalized_groups = [list(group) for group in node_groups]
                else:
                    normalized_groups = [list(node_groups)]

        observe_blocks = [Block(group) for group in normalized_groups]

        def _sample(rng, state):
            return _sample_states(rng, self.program, schedule, state, clamp_payload, observe_blocks)

        batched = jax.vmap(_sample)
        if jit:
            batched = jax.jit(batched)
        return batched(keys, init_state)

    def labels_from_blocks(self, block_states: Sequence[jnp.ndarray]) -> jnp.ndarray:
        """Assemble full-state categorical labels from block-aligned states."""
        if not block_states:
            raise ValueError("block_states must be non-empty")
        n_chains = block_states[0].shape[0]
        labels = jnp.zeros((n_chains, len(self.cat_order)), dtype=block_states[0].dtype)
        for arr, idx in zip(block_states, self.block_indices):
            labels = labels.at[:, idx].set(arr)
        return labels

    def blocks_from_labels(self, labels: jnp.ndarray) -> List[jnp.ndarray]:
        """Split full-state labels into block-aligned tensors."""
        return [labels[:, idx] for idx in self.block_indices]

    def labels_in_original_order(self, labels: jnp.ndarray) -> jnp.ndarray:
        """Reorder labels to the original graph node ordering."""
        indices = jnp.array(self.original_indices, dtype=jnp.int32)
        return labels[:, indices]


def spin_program_from_graph(
    G,
    u_nodes: Sequence[object],
    v_nodes: Sequence[object],
    J_edges,
    h_nodes,
    blocks=None,
):
    """Construct a THRML spin program from graph data."""
    _ensure_spin_dependencies()
    from thrml.block_management import Block
    from thrml.block_sampling import BlockGibbsSpec
    from thrml.pgm import SpinNode

    original_nodes = list(G.nodes())
    node_mapping = {node: SpinNode() for node in original_nodes}
    spin_u = [node_mapping[n] for n in u_nodes]
    spin_v = [node_mapping[n] for n in v_nodes]
    spin_order = [node_mapping[n] for n in original_nodes]

    if blocks is None:
        blocks = greedy_coloring_blocks(G)
    spin_blocks = [Block([node_mapping[n] for n in block.nodes]) for block in blocks]
    spec = BlockGibbsSpec(spin_blocks, [])

    index_lookup = {node: i for i, node in enumerate(spin_order)}
    block_indices: List[jnp.ndarray] = []
    for block in spin_blocks:
        idx = jnp.array([index_lookup[n] for n in block.nodes], dtype=jnp.int32)
        block_indices.append(idx)

    original_indices = tuple(index_lookup[node_mapping[n]] for n in original_nodes)

    base_bundle = SpinProgramBundle(
        spec=spec,
        spin_blocks=tuple(spin_blocks),
        spin_u=tuple(spin_u),
        spin_v=tuple(spin_v),
        spin_order=tuple(spin_order),
        block_indices=tuple(block_indices),
        node_mapping=node_mapping,
        original_nodes=tuple(original_nodes),
        original_indices=original_indices,
    )
    return base_bundle.with_parameters(J_edges, h_nodes)


def categorical_program_from_graph(
    G,
    u_nodes: Sequence[object],
    v_nodes: Sequence[object],
    pair_weights: Optional[jnp.ndarray],
    bias_weights: Optional[jnp.ndarray],
    n_categories: int,
    blocks=None,
):
    """Construct a THRML categorical (Potts) program from graph data."""
    _ensure_categorical_dependencies()
    from thrml.block_management import Block
    from thrml.block_sampling import BlockGibbsSpec
    from thrml.pgm import CategoricalNode

    original_nodes = list(G.nodes())
    node_mapping = {node: CategoricalNode() for node in original_nodes}
    cat_u = [node_mapping[n] for n in u_nodes]
    cat_v = [node_mapping[n] for n in v_nodes]
    cat_order = [node_mapping[n] for n in original_nodes]

    if blocks is None:
        blocks = greedy_coloring_blocks(G)
    cat_blocks = [Block([node_mapping[n] for n in block.nodes]) for block in blocks]
    spec = BlockGibbsSpec(cat_blocks, [])

    index_lookup = {node: i for i, node in enumerate(cat_order)}
    block_indices: List[jnp.ndarray] = []
    for block in cat_blocks:
        idx = jnp.array([index_lookup[n] for n in block.nodes], dtype=jnp.int32)
        block_indices.append(idx)

    original_indices = tuple(index_lookup[node_mapping[n]] for n in original_nodes)

    base_bundle = CategoricalProgramBundle(
        spec=spec,
        cat_blocks=tuple(cat_blocks),
        cat_u=tuple(cat_u),
        cat_v=tuple(cat_v),
        cat_order=tuple(cat_order),
        block_indices=tuple(block_indices),
        node_mapping=node_mapping,
        original_nodes=tuple(original_nodes),
        original_indices=original_indices,
        n_categories=n_categories,
    )
    return base_bundle.with_parameters(pair_weights, bias_weights)


def spin_schedule_from_config(config: SamplingConfig):
    """Turn a SamplingConfig into a JIT-friendly schedule."""
    return config.to_thrml_schedule()


def build_spin_sampling_inputs(
    spec,
    n_chains: int,
    seed: int,
    clamp_payload: Optional[Sequence[jnp.ndarray]] = None,
) -> Tuple[List[jnp.ndarray], jax.Array, Sequence[jnp.ndarray]]:
    """Build random initial states per block plus the RNG key."""
    key = jax.random.key(seed)
    init_state: List[jnp.ndarray] = []
    for block in spec.free_blocks:
        key, sub = jax.random.split(key)
        block_state = jax.random.bernoulli(sub, 0.5, (n_chains, len(block.nodes)))
        init_state.append(block_state)
    clamp_payload = list(clamp_payload) if clamp_payload is not None else []
    return init_state, key, clamp_payload


def build_categorical_sampling_inputs(
    spec,
    n_chains: int,
    seed: int,
    n_categories: int,
    clamp_payload: Optional[Sequence[jnp.ndarray]] = None,
) -> Tuple[List[jnp.ndarray], jax.Array, Sequence[jnp.ndarray]]:
    """Build random categorical initial states per block plus the RNG key."""
    if n_categories <= 0:
        raise ValueError("n_categories must be positive.")
    key = jax.random.key(seed)
    init_state: List[jnp.ndarray] = []
    for block in spec.free_blocks:
        key, sub = jax.random.split(key)
        block_state = jax.random.randint(sub, (n_chains, len(block.nodes)), 0, n_categories)
        init_state.append(block_state.astype(jnp.uint8))
    clamp_payload = list(clamp_payload) if clamp_payload is not None else []
    return init_state, key, clamp_payload


def boolean_spins_to_pm1(spins_bool: jnp.ndarray) -> jnp.ndarray:
    """Convert THRML bool spins to {-1, +1}."""
    return jnp.where(spins_bool, 1.0, -1.0)
