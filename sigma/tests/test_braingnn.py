"""Testes do BrainGNN fiel: forward, Ra-GConv identity-aware, overfit-one-batch, losses."""
from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from sigma import config
from sigma.models.braingnn import BrainGNN, MyNNConv, topk_loss, consist_loss


def _batch(B=8, R=20, seed=0, label_signal=None):
    """Batch de grafos cerebrais sintéticos: x=perfil FC (R,R), pos=one-hot ROI, arestas top-k."""
    rng = np.random.default_rng(seed)
    eye = np.eye(R, dtype=np.float32)
    data_list = []
    for s in range(B):
        fc = rng.standard_normal((R, R)).astype(np.float32)
        fc = (fc + fc.T) / 2
        if label_signal is not None:
            fc = fc + float(label_signal[s])
        # arestas top-3 por |fc| por nó
        a = np.abs(fc).copy(); np.fill_diagonal(a, -1)
        knn = np.argsort(-a, axis=1)[:, :3]
        src = np.repeat(np.arange(R), 3); dst = knn.reshape(-1)
        ei = torch.tensor(np.stack([src, dst]), dtype=torch.long)
        ea = torch.tensor(np.abs(fc[src, dst])[:, None], dtype=torch.float)
        data_list.append(Data(x=torch.tensor(fc), edge_index=ei, edge_attr=ea,
                              pos=torch.tensor(eye)))
    return next(iter(DataLoader(data_list, batch_size=B))), R


def test_forward_shapes():
    batch, R = _batch()
    model = BrainGNN(indim=R, R=R, nclass=2)
    out, w1, w2, s1, s2 = model(batch.x, batch.edge_index, batch.batch, batch.edge_attr, batch.pos)
    assert out.shape == (8, 2)                       # log-softmax por sujeito
    assert s1.numel() > 0 and s2.numel() > 0         # scores de pooling (interpretabilidade)


def test_ra_gconv_is_roi_specific():
    """O peso da Ra-GConv depende do one-hot da ROI → ROIs diferentes têm transformações diferentes."""
    R, indim, out = 10, 6, 4
    nn_mod = torch.nn.Sequential(torch.nn.Linear(R, 8, bias=False), torch.nn.ReLU(),
                                 torch.nn.Linear(8, indim * out))
    conv = MyNNConv(indim, out, nn_mod)
    pos = torch.eye(R)
    w = conv.nn(pos).view(R, indim, out)
    assert not torch.allclose(w[0], w[1])            # ROI 0 e ROI 1 → pesos distintos (identity-aware)


def test_losses_finite():
    s = torch.rand(8, 20)
    assert torch.isfinite(topk_loss(s, 0.5))
    assert torch.isfinite(consist_loss(s))


def test_overfit_one_batch():
    """Capacidade: com sinal de classe no perfil de FC, o BrainGNN memoriza o batch."""
    config.setup_determinism(0)
    y = torch.randint(0, 2, (8,))
    batch, R = _batch(B=8, R=20, seed=1, label_signal=(y.numpy() * 1.5))
    model = BrainGNN(indim=R, R=R, nclass=2, dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(250):
        opt.zero_grad()
        out = model(batch.x, batch.edge_index, batch.batch, batch.edge_attr, batch.pos)[0]
        loss = torch.nn.functional.nll_loss(out, y)
        loss.backward(); opt.step()
    acc = (model(batch.x, batch.edge_index, batch.batch, batch.edge_attr, batch.pos)[0].argmax(1) == y).float().mean()
    assert acc.item() > 0.9
