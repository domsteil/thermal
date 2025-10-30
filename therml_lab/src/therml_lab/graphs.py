from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import networkx as nx


def _ensure_thrml_block():
    try:
        from thrml.block_management import Block  # noqa: F401
    except ImportError as exc:  # pragma: no cover - import guard
        raise RuntimeError("THRML must be installed to build block colorings.") from exc


def grid_graph(
    shape: Tuple[int, int],
    periodic: bool = False,
) -> Tuple[nx.Graph, Sequence[object], Sequence[object], Sequence[object]]:
    """Construct a 2D grid graph with immutable node handles."""
    if len(shape) != 2:
        raise ValueError("shape must be (rows, cols)")

    base = nx.grid_graph(dim=shape, periodic=periodic)
    node_map = {coord: object() for coord in base.nodes}
    G = nx.relabel_nodes(base, node_map, copy=True)
    u_nodes, v_nodes = [], []
    for a, b in G.edges():
        u_nodes.append(a)
        v_nodes.append(b)
    node_order = list(G.nodes())
    return G, u_nodes, v_nodes, node_order


def erdos_renyi_graph(
    n: int,
    edge_prob: float,
    seed: int,
) -> Tuple[nx.Graph, Sequence[object], Sequence[object], Sequence[object]]:
    """Erdős–Rényi graph with unique node handles."""
    rng_graph = nx.erdos_renyi_graph(n, edge_prob, seed=seed)
    node_map = {i: object() for i in rng_graph.nodes}
    G = nx.relabel_nodes(rng_graph, node_map, copy=True)
    u_nodes, v_nodes = [], []
    for a, b in G.edges():
        u_nodes.append(a)
        v_nodes.append(b)
    node_order = list(G.nodes())
    return G, u_nodes, v_nodes, node_order


def greedy_coloring_blocks(G: nx.Graph) -> List["Block"]:
    """Greedy coloring to THRML blocks."""
    _ensure_thrml_block()
    from thrml.block_management import Block

    color_map = nx.coloring.greedy_color(G, strategy="largest_first")
    blocks: List[Block] = []
    for color in sorted(set(color_map.values())):
        nodes = [n for n, c in color_map.items() if c == color]
        if nodes:
            blocks.append(Block(nodes))
    return blocks


def bipartite_color_blocks(
    G: nx.Graph,
    partition: Iterable[object],
) -> List["Block"]:
    """Two-block coloring using a supplied bipartition."""
    _ensure_thrml_block()
    from thrml.block_management import Block

    partition_set = set(partition)
    block_a = [n for n in G.nodes if n in partition_set]
    block_b = [n for n in G.nodes if n not in partition_set]
    return [Block(block_a), Block(block_b)]
