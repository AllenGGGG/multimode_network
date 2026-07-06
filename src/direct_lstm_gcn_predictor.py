"""Direct LSTM+GCN VNF-demand predictor.

This module predicts VNF demand directly, in the same unit used by
ModeStatePredictor.required_capacity(). It is different from the older
pressure-oriented LSTM+GCN predictor: the supervised target here is the next
observed VNF demand for each (slice_type, mode) pair.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from .config import MODE_PROFILES, SLICE_TEMPLATES

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


SEQ_LEN = 8
SEQ_FEATURE_DIM = 31
NODE_FEATURE_DIM = 5
GCN_HIDDEN = 32
LSTM_HIDDEN = 48
NUM_GCN_LAYERS = 2
NUM_LSTM_LAYERS = 2
DROPOUT = 0.10
TRAIN_BUFFER_CAPACITY = 512
BATCH_SIZE = 16
MIN_TRAIN_BUFFER = 18
ONLINE_UPDATE_INTERVAL = 2
LR = 2e-3

MODE_ORDER = tuple(MODE_PROFILES.keys())
SLICE_ORDER = tuple(SLICE_TEMPLATES.keys())
TARGET_ORDER = tuple((st, mode) for st in SLICE_ORDER for mode in MODE_ORDER)
NUM_TARGETS = len(TARGET_ORDER)


class _GCNLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return self.linear(torch.matmul(adj, x))


class _GCNEncoder(nn.Module):
    def __init__(self, in_features: int, hidden: int, out_features: int):
        super().__init__()
        dims = [in_features] + [hidden] * (NUM_GCN_LAYERS - 1) + [out_features]
        self.layers = nn.ModuleList(
            [_GCNLayer(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            x = F.relu(layer(x, adj))
            x = self.dropout(x)
        return self.layers[-1](x, adj)


class _TemporalLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=NUM_LSTM_LAYERS,
            batch_first=True,
            dropout=DROPOUT if NUM_LSTM_LAYERS > 1 else 0.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        return h_n[-1]


class DirectLSTMGCNNet(nn.Module):
    """GCN spatial encoder + LSTM temporal encoder + direct VNF head."""

    def __init__(self, num_nodes: int):
        super().__init__()
        self.num_nodes = num_nodes
        self.gcn = _GCNEncoder(NODE_FEATURE_DIM, GCN_HIDDEN, GCN_HIDDEN)
        self.lstm = _TemporalLSTM(SEQ_FEATURE_DIM, LSTM_HIDDEN)
        fusion_dim = GCN_HIDDEN + LSTM_HIDDEN
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
        )
        self.vnf_head = nn.Linear(fusion_dim, NUM_TARGETS)
        nn.init.constant_(self.vnf_head.bias, -3.0)

    def forward(
        self,
        node_features: torch.Tensor,
        adj: torch.Tensor,
        seq_features: torch.Tensor,
    ) -> torch.Tensor:
        gcn_out = self.gcn(node_features, adj).mean(dim=1)
        lstm_out = self.lstm(seq_features)
        fused = self.fusion(torch.cat([gcn_out, lstm_out], dim=1))
        return F.softplus(self.vnf_head(fused))

    @staticmethod
    def normalize_adj(adj: np.ndarray) -> torch.Tensor:
        a = torch.as_tensor(adj, dtype=torch.float32)
        a = a + torch.eye(a.shape[0], dtype=torch.float32)
        degree = torch.pow(a.sum(dim=1).clamp(min=1e-6), -0.5)
        d = torch.diag(degree)
        return d @ a @ d


class OnlineDirectLSTMGCNPredictor:
    """Online direct VNF predictor with masked supervision."""

    target_order = TARGET_ORDER

    def __init__(
        self,
        num_nodes: int,
        baseline_by_target: Iterable[float],
        device: Optional[torch.device] = None,
        seed: int = 42,
    ):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.device = device or torch.device("cpu")
        self.baseline = np.asarray(list(baseline_by_target), dtype=np.float32)
        self.target_idx = {key: i for i, key in enumerate(TARGET_ORDER)}
        self.net = DirectLSTMGCNNet(num_nodes).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=LR)
        self.adj: Optional[torch.Tensor] = None
        self.seq_buffer: deque = deque(maxlen=SEQ_LEN)
        self.train_buffer: deque = deque(maxlen=TRAIN_BUFFER_CAPACITY)
        self.step_count = 0
        self.train_updates = 0
        self.last_train_loss = 0.0
        self.train_losses: List[float] = []

    def set_adj(self, adj: np.ndarray) -> None:
        self.adj = DirectLSTMGCNNet.normalize_adj(adj).to(self.device)

    def ready(self) -> bool:
        return (
            self.adj is not None
            and len(self.seq_buffer) >= SEQ_LEN
            and self.train_updates >= 2
        )

    def predict(
        self,
        slice_type: str,
        mode: str,
        node_features: np.ndarray,
    ) -> Optional[float]:
        if self.adj is None or len(self.seq_buffer) < SEQ_LEN:
            return None
        idx = self.target_idx.get((slice_type, mode))
        if idx is None:
            return None
        self.net.eval()
        with torch.no_grad():
            nf = torch.as_tensor(node_features, dtype=torch.float32, device=self.device).unsqueeze(0)
            seq = torch.as_tensor(np.asarray(self.seq_buffer), dtype=torch.float32, device=self.device).unsqueeze(0)
            delta = self.net(nf, self.adj, seq).squeeze(0).cpu().numpy()
        value = float(self.baseline[idx] * (1.0 + delta[idx]))
        return max(float(self.baseline[idx]), value)

    def predict_all(self, node_features: np.ndarray) -> Optional[np.ndarray]:
        if self.adj is None or len(self.seq_buffer) < SEQ_LEN:
            return None
        self.net.eval()
        with torch.no_grad():
            nf = torch.as_tensor(node_features, dtype=torch.float32, device=self.device).unsqueeze(0)
            seq = torch.as_tensor(np.asarray(self.seq_buffer), dtype=torch.float32, device=self.device).unsqueeze(0)
            delta = self.net(nf, self.adj, seq).squeeze(0).cpu().numpy()
        return np.maximum(self.baseline, self.baseline * (1.0 + delta))

    def observe_step(
        self,
        seq_feature: np.ndarray,
        node_features: np.ndarray,
        target_values: Dict[Tuple[str, str], float],
    ) -> None:
        if self.adj is not None and len(self.seq_buffer) >= SEQ_LEN and target_values:
            target = np.zeros(NUM_TARGETS, dtype=np.float32)
            mask = np.zeros(NUM_TARGETS, dtype=np.float32)
            for key, value in target_values.items():
                idx = self.target_idx.get(key)
                if idx is None:
                    continue
                base = max(float(self.baseline[idx]), 1e-6)
                target[idx] = max(0.0, float(value) / base - 1.0)
                mask[idx] = 1.0
            if np.any(mask > 0):
                self.train_buffer.append(
                    (
                        node_features.astype(np.float32).copy(),
                        np.asarray(self.seq_buffer, dtype=np.float32).copy(),
                        target,
                        mask,
                    )
                )
                self.step_count += 1
                if (
                    len(self.train_buffer) >= MIN_TRAIN_BUFFER
                    and self.step_count % ONLINE_UPDATE_INTERVAL == 0
                ):
                    self._train_step()

        self.seq_buffer.append(seq_feature.astype(np.float32))

    def _train_step(self) -> None:
        batch_size = min(BATCH_SIZE, len(self.train_buffer))
        indices = np.random.choice(len(self.train_buffer), batch_size, replace=False)
        batch = [self.train_buffer[i] for i in indices]
        nf_b, seq_b, target_b, mask_b = zip(*batch)

        nf = torch.as_tensor(np.stack(nf_b), dtype=torch.float32, device=self.device)
        seq = torch.as_tensor(np.stack(seq_b), dtype=torch.float32, device=self.device)
        target = torch.as_tensor(np.stack(target_b), dtype=torch.float32, device=self.device)
        mask = torch.as_tensor(np.stack(mask_b), dtype=torch.float32, device=self.device)

        self.net.train()
        pred = self.net(nf, self.adj, seq)
        loss = ((pred - target) ** 2 * mask).sum() / mask.sum().clamp(min=1.0)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
        self.optimizer.step()
        self.last_train_loss = float(loss.item())
        self.train_losses.append(self.last_train_loss)
        self.train_updates += 1
