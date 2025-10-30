import math

import networkx as nx

from therml_lab.graphs import erdos_renyi_graph, grid_graph


def test_grid_graph_shapes():
    G, u_nodes, v_nodes, order = grid_graph((4, 6))
    assert len(order) == 24
    assert len(u_nodes) == len(v_nodes) == G.number_of_edges()
    assert len(set(order)) == len(order)


def test_erdos_renyi_graph_nodes():
    n = 50
    p = 0.1
    G, u_nodes, v_nodes, order = erdos_renyi_graph(n, p, seed=123)
    assert len(order) == n
    assert len(set(order)) == n
    assert len(u_nodes) == len(v_nodes) == G.number_of_edges()
    # Expect roughly np/2 edges (undirected)
    expected = n * (n - 1) / 2 * p
    assert math.isclose(G.number_of_edges(), expected, rel_tol=0.8)
