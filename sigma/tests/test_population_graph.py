"""Testes do grafo populacional aprendível: shapes, adjacência aprendida, penalidade de site funciona."""
from __future__ import annotations

import numpy as np
import torch

from sigma import config
from sigma.models.population_graph import (
    PopulationGraphLearner, same_site_edge_mass, build_demographic_adjacency,
)


def test_demographic_adjacency_sex_age():
    age = np.array([10.0, 11.0, 30.0, 10.5])
    sex = np.array([1, 1, 1, 2])
    sites = np.array(["A", "B", "A", "A"])
    A = build_demographic_adjacency(age, sex, sites, mode="none", age_tol=2.0).numpy()
    # nós 0 e 1: mesmo sexo, idade próxima → conectados; 0 e 2: idade longe → não; 0 e 3: sexo dif → não
    assert A[0, 1] > 0 and A[0, 2] == 0 and A[0, 3] == 0
    np.testing.assert_allclose(A.sum(1), np.ones(4), atol=1e-5)     # normalizado por linha


def test_demographic_adjacency_exclude_site():
    age = np.array([10.0, 10.5, 10.2])
    sex = np.array([1, 1, 1])
    sites = np.array(["A", "A", "B"])               # 0,1 mesmo site; 2 outro
    A = build_demographic_adjacency(age, sex, sites, mode="exclude_site", age_tol=2.0).numpy()
    assert A[0, 1] == 0                              # mesmo site removido
    assert A[0, 2] > 0                               # cross-site mantido


def test_forward_with_fixed_adjacency():
    x = torch.randn(12, 8)
    adj = torch.eye(12)
    logits, A = PopulationGraphLearner(8, use_graph=False)(x, adj=adj)
    assert logits.shape == (12, 2)
    assert torch.equal(A, adj)                       # usa a adjacência fixa fornecida


def test_forward_shapes_with_graph():
    x = torch.randn(30, 16)
    logits, A = PopulationGraphLearner(16, use_graph=True)(x)
    assert logits.shape == (30, 2)
    assert A.shape == (30, 30)
    torch.testing.assert_close(A.sum(1), torch.ones(30), atol=1e-5, rtol=1e-4)   # linhas somam 1


def test_no_graph_has_no_adjacency():
    x = torch.randn(20, 16)
    logits, A = PopulationGraphLearner(16, use_graph=False)(x)
    assert logits.shape == (20, 2) and A is None


def test_adjacency_depends_on_features():
    m = PopulationGraphLearner(16, use_graph=True)
    a = m.learn_adjacency(torch.randn(25, 16))
    b = m.learn_adjacency(torch.randn(25, 16))
    assert not torch.allclose(a, b)


def test_same_site_edge_mass_value():
    # 4 nós: sites [0,0,1,1]; A uniforme → metade da massa é mesmo-site
    A = torch.ones(4, 4) / 4
    sites = torch.tensor([0, 0, 1, 1])
    assert abs(float(same_site_edge_mass(A, sites)) - 0.5) < 1e-5


def test_site_penalty_reduces_same_site_mass():
    """Treinar com λ>0 deixa a adjacência aprendida com MENOS massa em arestas de mesmo site."""
    config.setup_determinism(0)
    N, D = 60, 16
    rng = np.random.default_rng(0)
    # features fortemente correlacionadas com o site → grafo ingênuo ligaria mesmo-site
    sites_np = np.array([i % 3 for i in range(N)])
    X = torch.tensor(sites_np[:, None] + 0.1 * rng.standard_normal((N, D)), dtype=torch.float)
    y = torch.tensor(rng.integers(0, 2, N))
    sites = torch.tensor(sites_np)

    def train(lam):
        config.setup_determinism(0)
        m = PopulationGraphLearner(D, use_graph=True, dropout=0.0)
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        for _ in range(150):
            opt.zero_grad()
            logits, A = m(X)
            loss = F.cross_entropy(logits, y) + lam * same_site_edge_mass(A, sites)
            loss.backward(); opt.step()
        with torch.no_grad():
            return float(same_site_edge_mass(m(X)[1], sites))

    import torch.nn.functional as F
    naive = train(0.0)
    penalized = train(5.0)
    assert penalized < naive - 0.05                  # penalidade afasta a massa de mesmo-site


def test_overfit_train_nodes():
    """Capacidade: com features separáveis, acerta os nós de treino."""
    config.setup_determinism(1)
    import torch.nn.functional as F
    N, D = 40, 8
    rng = np.random.default_rng(1)
    y = torch.tensor(rng.integers(0, 2, N))
    X = torch.tensor((y[:, None].numpy() * 2.0 + 0.3 * rng.standard_normal((N, D))), dtype=torch.float)
    m = PopulationGraphLearner(D, use_graph=True, dropout=0.0)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(300):
        opt.zero_grad()
        logits, A = m(X)
        F.cross_entropy(logits, y).backward(); opt.step()
    acc = (m(X)[0].argmax(1) == y).float().mean().item()
    assert acc > 0.9
