from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.utils.data import Dataset

from .config import (
    PRIMARY_OBJECTIVE_NLL,
    PRIMARY_OBJECTIVE_QUANTILE,
    PreparedSplit,
    TrainingConfig,
)

class TrajectoryDataset(Dataset):
    def __init__(self, split: PreparedSplit):
        self.split = split

    def __len__(self) -> int:
        return int(self.split.user_idx.shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "text_embedding": torch.tensor(self.split.text_embedding[index], dtype=torch.float32),
            "image_embedding": torch.tensor(self.split.image_embedding[index], dtype=torch.float32),
            "video_embedding": torch.tensor(self.split.video_embedding[index], dtype=torch.float32),
            "url_embedding": torch.tensor(self.split.url_embedding[index], dtype=torch.float32),
            "postctx": torch.tensor(self.split.postctx[index], dtype=torch.float32),
            "author": torch.tensor(self.split.author[index], dtype=torch.float32),
            "history": torch.tensor(self.split.history[index], dtype=torch.float32),
            "graph_nodes": torch.tensor(self.split.graph_nodes[index], dtype=torch.float32),
            "graph_adj": torch.tensor(self.split.graph_adj[index], dtype=torch.float32),
            "graph_mask": torch.tensor(self.split.graph_mask[index], dtype=torch.float32),
            "growth_summary": torch.tensor(self.split.growth_summary[index], dtype=torch.float32),
            "growth_seq": torch.tensor(self.split.growth_seq[index], dtype=torch.float32),
            "growth_len": torch.tensor(self.split.growth_len[index], dtype=torch.long),
            "user_idx": torch.tensor(self.split.user_idx[index], dtype=torch.long),
            "d_target": torch.tensor(self.split.d_target[index], dtype=torch.float32),
            "d_mask": torch.tensor(self.split.d_mask[index], dtype=torch.float32),
            "y_target": torch.tensor(self.split.y_target[index], dtype=torch.float32),
            "y_mask": torch.tensor(self.split.y_mask[index], dtype=torch.float32),
            "eng_target": torch.tensor(self.split.eng_target[index], dtype=torch.float32),
            "eff_target": torch.tensor(self.split.eff_target[index], dtype=torch.float32),
        }


def collate_batch(samples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    return {
        "text_embedding": torch.stack([sample["text_embedding"] for sample in samples], dim=0),
        "image_embedding": torch.stack([sample["image_embedding"] for sample in samples], dim=0),
        "video_embedding": torch.stack([sample["video_embedding"] for sample in samples], dim=0),
        "url_embedding": torch.stack([sample["url_embedding"] for sample in samples], dim=0),
        "postctx": torch.stack([sample["postctx"] for sample in samples], dim=0),
        "author": torch.stack([sample["author"] for sample in samples], dim=0),
        "history": torch.stack([sample["history"] for sample in samples], dim=0),
        "graph_nodes": torch.stack([sample["graph_nodes"] for sample in samples], dim=0),
        "graph_adj": torch.stack([sample["graph_adj"] for sample in samples], dim=0),
        "graph_mask": torch.stack([sample["graph_mask"] for sample in samples], dim=0),
        "growth_summary": torch.stack([sample["growth_summary"] for sample in samples], dim=0),
        "growth_seq": torch.stack([sample["growth_seq"] for sample in samples], dim=0),
        "growth_len": torch.stack([sample["growth_len"] for sample in samples], dim=0),
        "user_idx": torch.stack([sample["user_idx"] for sample in samples], dim=0),
        "d_target": torch.stack([sample["d_target"] for sample in samples], dim=0),
        "d_mask": torch.stack([sample["d_mask"] for sample in samples], dim=0),
        "y_target": torch.stack([sample["y_target"] for sample in samples], dim=0),
        "y_mask": torch.stack([sample["y_mask"] for sample in samples], dim=0),
        "eng_target": torch.stack([sample["eng_target"] for sample in samples], dim=0),
        "eff_target": torch.stack([sample["eff_target"] for sample in samples], dim=0),
    }


class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int, layers: int, dropout: float):
        super().__init__()
        blocks: list[nn.Module] = []
        in_dim = input_dim
        effective_layers = max(1, layers)
        for _ in range(effective_layers - 1):
            blocks.append(nn.Linear(in_dim, hidden_dim))
            blocks.append(nn.GELU())
            blocks.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        blocks.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GraphNeuralEncoder(nn.Module):
    def __init__(self, node_feature_dim: int, hidden_dim: int, output_dim: int, steps: int, dropout: float):
        super().__init__()
        self.steps = max(1, int(steps))
        self.input_projection = nn.Linear(node_feature_dim, hidden_dim)
        self.self_projection = nn.Linear(hidden_dim, hidden_dim)
        self.neighbor_projection = nn.Linear(hidden_dim, hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, nodes: torch.Tensor, adjacency: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        # nodes: [B, N, F], adjacency: [B, N, N], node_mask: [B, N]
        mask = node_mask.unsqueeze(-1)
        h = torch.relu(self.input_projection(nodes)) * mask

        n = adjacency.shape[-1]
        identity = torch.eye(n, device=adjacency.device, dtype=adjacency.dtype).unsqueeze(0)
        valid_pair = node_mask.unsqueeze(1) * node_mask.unsqueeze(2)
        adj = adjacency * valid_pair + identity * valid_pair
        deg = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        adj_norm = adj / deg

        for _ in range(self.steps):
            neigh = torch.bmm(adj_norm, h)
            h = torch.relu(self.self_projection(h) + self.neighbor_projection(neigh))
            h = self.dropout(h) * mask

        pooled = (h * mask).sum(dim=1) / node_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        return self.output_projection(pooled)


class OmniTrajectoryModel(nn.Module):
    def __init__(
        self,
        config: TrainingConfig,
        horizon_count: int,
        quantiles: list[float],
        aux_target_count: int,
        user_count: int,
        text_embedding_dim: int,
        image_embedding_dim: int,
        video_embedding_dim: int,
        url_embedding_dim: int,
        postctx_dim: int,
        author_dim: int,
        history_dim: int,
        graph_node_feature_dim: int,
        growth_summary_dim: int,
        growth_seq_dim: int,
    ):
        super().__init__()
        self.config = config
        self.horizon_count = horizon_count
        self.quantiles = quantiles
        self.aux_target_count = aux_target_count

        self.text_encoder = MLP(text_embedding_dim, config.text_dim, config.hidden_dim, 2, config.dropout)
        self.image_encoder = MLP(image_embedding_dim, config.vision_dim, config.hidden_dim, 2, config.dropout)
        self.video_encoder = MLP(video_embedding_dim, config.vision_dim, config.hidden_dim, 2, config.dropout)
        self.url_encoder = MLP(url_embedding_dim, config.url_dim, config.hidden_dim, 2, config.dropout)

        content_input_dim = config.text_dim + config.vision_dim + config.vision_dim
        self.content_fuser = MLP(content_input_dim, config.fused_dim, config.hidden_dim, 2, config.dropout)

        tab_input_dim = postctx_dim + author_dim + history_dim
        self.tab_encoder = MLP(tab_input_dim, config.tab_dim, config.hidden_dim, 2, config.dropout)
        self.graph_encoder = GraphNeuralEncoder(
            node_feature_dim=graph_node_feature_dim,
            hidden_dim=config.hidden_dim,
            output_dim=config.graph_dim,
            steps=config.graph_message_passing_steps,
            dropout=config.dropout,
        )

        self.growth_sequence_encoder = nn.GRU(
            input_size=growth_seq_dim,
            hidden_size=config.growth_dim,
            num_layers=1,
            batch_first=True,
        )
        self.growth_summary_encoder = MLP(growth_summary_dim, config.growth_dim, config.hidden_dim, 2, config.dropout)

        fused_input_dim = config.fused_dim + config.url_dim + config.tab_dim + config.graph_dim + config.growth_dim
        self.fusion_projection = nn.Linear(fused_input_dim, config.fused_dim)
        self.fusion_norm = nn.LayerNorm(config.fused_dim)
        self.fusion_dropout = nn.Dropout(config.dropout)

        self.user_embedding = nn.Embedding(user_count, config.user_dim)
        self.user_baseline = nn.Linear(config.user_dim, horizon_count)

        self.segment_embedding = nn.Embedding(horizon_count, config.segment_dim) if config.use_segment_embedding else None

        head_in_dim = config.fused_dim + (config.segment_dim if config.use_segment_embedding else 0)
        self.primary_residual_head = MLP(head_in_dim, 1, config.hidden_dim, config.layers, config.dropout)

        if config.primary_objective == PRIMARY_OBJECTIVE_NLL:
            self.primary_sigma_head = MLP(head_in_dim, 1, config.hidden_dim, config.layers, config.dropout)
        else:
            self.primary_sigma_head = None

        if config.primary_objective == PRIMARY_OBJECTIVE_QUANTILE:
            self.primary_quantile_head = MLP(head_in_dim, len(quantiles), config.hidden_dim, config.layers, config.dropout)
        else:
            self.primary_quantile_head = None

        self.engagement_head = MLP(head_in_dim, aux_target_count, config.hidden_dim, config.layers, config.dropout)
        self.efficiency_head = MLP(head_in_dim, 1, config.hidden_dim, config.layers, config.dropout)

    def encode_growth(self, growth_seq: torch.Tensor, growth_len: torch.Tensor, growth_summary: torch.Tensor) -> torch.Tensor:
        # growth_seq: [B, K, D]
        packed_out, hidden = self.growth_sequence_encoder(growth_seq)
        last_hidden = hidden[-1]

        # If sequence length is 0 for a row, replace with encoded summary.
        summary_vec = self.growth_summary_encoder(growth_summary)
        no_seq_mask = (growth_len <= 0).float().unsqueeze(1)
        return last_hidden * (1.0 - no_seq_mask) + summary_vec * no_seq_mask

    def _segment_fused_hidden(self, fused: torch.Tensor) -> torch.Tensor:
        batch_size = fused.shape[0]
        fused_expanded = fused.unsqueeze(1).expand(batch_size, self.horizon_count, fused.shape[1])

        if self.segment_embedding is None:
            return fused_expanded

        indices = torch.arange(self.horizon_count, device=fused.device)
        seg = self.segment_embedding(indices).unsqueeze(0).expand(batch_size, self.horizon_count, -1)
        return torch.cat([fused_expanded, seg], dim=2)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        z_text = self.text_encoder(batch["text_embedding"])
        z_img = self.image_encoder(batch["image_embedding"])
        z_vid = self.video_encoder(batch["video_embedding"])
        z_content = self.content_fuser(torch.cat([z_text, z_img, z_vid], dim=1))

        z_url = self.url_encoder(batch["url_embedding"])

        z_tab = self.tab_encoder(torch.cat([batch["postctx"], batch["author"], batch["history"]], dim=1))
        z_graph = self.graph_encoder(batch["graph_nodes"], batch["graph_adj"], batch["graph_mask"])
        z_growth = self.encode_growth(batch["growth_seq"], batch["growth_len"], batch["growth_summary"])

        fused = torch.cat([z_content, z_url, z_tab, z_graph, z_growth], dim=1)
        fused = self.fusion_projection(fused)
        fused = self.fusion_norm(fused)
        fused = self.fusion_dropout(fused)

        segment_hidden = self._segment_fused_hidden(fused)
        baseline = self.user_baseline(self.user_embedding(batch["user_idx"]))

        out: dict[str, torch.Tensor] = {"baseline_d": baseline}

        if self.config.primary_objective == PRIMARY_OBJECTIVE_QUANTILE:
            quant_raw = self.primary_quantile_head(segment_hidden) + baseline.unsqueeze(-1)
            quant = torch.log1p(torch.nn.functional.softplus(quant_raw))
            quant, _ = torch.sort(quant, dim=2)
            out["quantiles"] = quant
            q_median_index = min(range(len(self.quantiles)), key=lambda i: abs(self.quantiles[i] - 0.5))
            out["d_point"] = quant[:, :, q_median_index]
        elif self.config.primary_objective == PRIMARY_OBJECTIVE_NLL:
            residual_mu = self.primary_residual_head(segment_hidden).squeeze(-1)
            sigma_raw = self.primary_sigma_head(segment_hidden).squeeze(-1)
            mu = torch.log1p(torch.nn.functional.softplus(baseline + residual_mu))
            sigma = torch.nn.functional.softplus(sigma_raw) + 1e-4
            out["mu"] = mu
            out["sigma"] = sigma
            out["d_point"] = mu
        else:
            residual_s = self.primary_residual_head(segment_hidden).squeeze(-1)
            delta_pred = torch.nn.functional.softplus(baseline + residual_s)
            d_pred = torch.log1p(delta_pred)
            out["d_point"] = d_pred

        eng = self.engagement_head(segment_hidden)
        eng = torch.log1p(torch.nn.functional.softplus(eng))
        out["eng_d"] = eng

        eff = self.efficiency_head(segment_hidden).squeeze(-1)
        out["eff"] = eff
        return out
