"""BrainGNNDyn — Track B: BrainGNN cuja conv CONSOME as features dinâmicas de aresta [média,var,persist].

Mesma espinha que fita (Ra-GConv identity-aware + TopK pooling), mas o peso da mensagem na aresta vem das
features dinâmicas, não de um escalar fixo. A conv `RaEdgeConv` tem o gancho `learn_edges`:

- learn_edges=False (Track B): peso da aresta = linear das features [m,v,p] (codifica a dinâmica;
  degrada para a média se o linear aprender a ignorar var/persist → portão de underfit trivialmente verde).
- learn_edges=True  (Modelo 2): peso = MLP([h_i, h_j, edge_feat]) → a GNN APRENDE quais conexões pesam
  segundo as características dos nós (a intuição do George). Ancorado nas arestas computadas, nunca do zero.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TopKPooling
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import add_remaining_self_loops, dropout_edge, softmax


class RaEdgeConv(MessagePassing):
    """Ra-GConv (peso de conv por ROI via one-hot) + peso de aresta segundo `edge_mode`:

    - feat_linear : w = softmax(Linear(edge_feat))             — Track B (peso linear das features).
    - feat_mlp    : w = softmax(MLP([h_i,h_j,edge_feat]))      — Modelo 2 (aprende c/ prior de correlação).
    - nodes_only  : w = softmax(MLP([h_i,h_j]))                — Variante 1 "peso 0" (aprende SÓ dos nós).
    - gated       : g = sigmoid(MLP([h_i,h_j,edge_feat]))      — Variante 2 (gate por aresta + L1 → PODA).
                    sem softmax; L1(g) exposto p/ esparsificar e ler a estrutura aprendida.
    """

    def __init__(self, in_channels, out_channels, nn_module, edge_dim=3, edge_mode="feat_linear",
                 aggr="mean"):
        super().__init__(aggr=aggr)
        self.in_channels, self.out_channels = in_channels, out_channels
        self.nn = nn_module
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.edge_mode = edge_mode
        if edge_mode == "feat_linear":
            self.edge_lin = nn.Linear(edge_dim, 1)
        elif edge_mode == "nodes_only":
            self.edge_mlp = nn.Sequential(nn.Linear(2 * out_channels, 32), nn.ReLU(), nn.Linear(32, 1))
        else:                                                  # feat_mlp / gated
            self.edge_mlp = nn.Sequential(nn.Linear(2 * out_channels + edge_dim, 32), nn.ReLU(),
                                          nn.Linear(32, 1))
        self._last_w = None                                    # pesos de aresta (interpretabilidade)
        self._last_ei = None                                   # edge_index correspondente
        self._gate_l1 = torch.tensor(0.0)                      # L1 dos gates (modo gated)

    def forward(self, x, edge_index, edge_attr, pseudo):
        edge_index, edge_attr = add_remaining_self_loops(
            edge_index, edge_attr, fill_value=1.0, num_nodes=x.size(0))
        self._last_ei = edge_index
        weight = self.nn(pseudo).view(-1, self.in_channels, self.out_channels)
        x = torch.matmul(x.unsqueeze(1), weight).squeeze(1)        # Ra-GConv: W_iᵀ x_i
        return self.propagate(edge_index, x=x, edge_attr=edge_attr, size=(x.size(0), x.size(0)))

    def message(self, x_i, x_j, edge_attr, index, ptr, size_i):
        if self.edge_mode == "feat_linear":
            w = softmax(self.edge_lin(edge_attr), index, ptr, size_i)
        elif self.edge_mode == "nodes_only":
            w = softmax(self.edge_mlp(torch.cat([x_i, x_j], dim=-1)), index, ptr, size_i)
        elif self.edge_mode == "feat_mlp":
            w = softmax(self.edge_mlp(torch.cat([x_i, x_j, edge_attr], dim=-1)), index, ptr, size_i)
        else:                                                  # gated: gate por aresta, sem softmax
            w = torch.sigmoid(self.edge_mlp(torch.cat([x_i, x_j, edge_attr], dim=-1)))
            self._gate_l1 = w.abs().mean()                     # penalidade → poda
        self._last_w = w.detach()
        return w * x_j

    def update(self, aggr_out):
        return aggr_out + self.bias


class BrainGNNDyn(nn.Module):
    def __init__(self, indim, R, nclass=2, k=8, ratio=0.5, dim1=32, dim2=32, dim3=512,
                 dropout=0.5, edge_dim=3, learn_edges=False, edge_mode=None, edge_dropout=0.0,
                 input_dropout=0.0):
        super().__init__()
        # back-compat: learn_edges=False→feat_linear, True→feat_mlp; edge_mode tem precedência
        edge_mode = edge_mode or ("feat_mlp" if learn_edges else "feat_linear")
        self.edge_mode = edge_mode
        self.indim, self.R, self.dim1, self.dim2 = indim, R, dim1, dim2
        self.dropout = dropout
        self.edge_dropout = edge_dropout          # DropEdge (regularização de estrutura)
        self.input_dropout = input_dropout        # dropout nas features de nó de entrada
        self.n1 = nn.Sequential(nn.Linear(R, k, bias=False), nn.ReLU(), nn.Linear(k, dim1 * indim))
        self.conv1 = RaEdgeConv(indim, dim1, self.n1, edge_dim, edge_mode)
        self.pool1 = TopKPooling(dim1, ratio=ratio, multiplier=1, nonlinearity=torch.sigmoid)
        self.n2 = nn.Sequential(nn.Linear(R, k, bias=False), nn.ReLU(), nn.Linear(k, dim2 * dim1))
        self.conv2 = RaEdgeConv(dim1, dim2, self.n2, edge_dim, edge_mode)
        self.pool2 = TopKPooling(dim2, ratio=ratio, multiplier=1, nonlinearity=torch.sigmoid)
        self.fc1 = nn.Linear((dim1 + dim2) * 2, dim2)
        self.bn1 = nn.BatchNorm1d(dim2)
        self.fc2 = nn.Linear(dim2, dim3)
        self.bn2 = nn.BatchNorm1d(dim3)
        self.fc3 = nn.Linear(dim3, nclass)
        self.embed_dim = (dim1 + dim2) * 2          # dim do readout z (FE p/ BR-Net)
        self._tag = "braingnn_dyn_" + edge_mode

    @property
    def gate_l1(self):
        """L1 dos gates das 2 convs (só relevante no modo gated; para a penalidade de poda)."""
        return self.conv1._gate_l1 + self.conv2._gate_l1

    @property
    def tag(self):
        return self._tag

    def embed(self, x, edge_index, batch, edge_attr, pos):
        """FE (extrator) → readout z (mean‖max dos 2 blocos) + scores de pooling. Usado pelo BR-Net."""
        if self.training and self.input_dropout > 0:
            x = F.dropout(x, p=self.input_dropout, training=True)
        if self.training and self.edge_dropout > 0:                 # DropEdge no grafo de entrada
            edge_index, mask = dropout_edge(edge_index, p=self.edge_dropout)
            edge_attr = edge_attr[mask]
        x = self.conv1(x, edge_index, edge_attr, pos)
        x, edge_index, edge_attr, batch, perm, score1 = self.pool1(x, edge_index, edge_attr, batch)
        pos = pos[perm]
        x1 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)
        x = self.conv2(x, edge_index, edge_attr, pos)
        x, edge_index, edge_attr, batch, perm, score2 = self.pool2(x, edge_index, edge_attr, batch)
        x2 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)
        z = torch.cat([x1, x2], dim=1)
        return z, torch.sigmoid(score1), torch.sigmoid(score2)

    def forward(self, x, edge_index, batch, edge_attr, pos):
        z, s1, s2 = self.embed(x, edge_index, batch, edge_attr, pos)
        h = F.dropout(F.relu(self.bn1(self.fc1(z))), p=self.dropout, training=self.training)
        h = F.dropout(F.relu(self.bn2(self.fc2(h))), p=self.dropout, training=self.training)
        out = F.log_softmax(self.fc3(h), dim=-1)
        return out, self.pool1.select.weight, self.pool2.select.weight, s1, s2
