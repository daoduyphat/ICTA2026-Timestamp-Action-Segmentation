import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttentionLayer(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt):
        tgt2, _ = self.self_attn(tgt, tgt, tgt)
        return self.norm(tgt + self.dropout(tgt2))


class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.0):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, memory):
        out, _ = self.cross_attn(query, memory, memory)
        return self.norm(query + self.dropout(out))


class FFNLayer(nn.Module):
    def __init__(self, d_model, dim_feedforward=2048, dropout=0.0):
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x2 = self.linear2(F.relu(self.linear1(x)))
        return self.norm(x + self.dropout(x2))


class TransformerDecoderBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.0):
        super().__init__()
        self.cross_attn = CrossAttentionLayer(d_model, nhead, dropout)
        self.self_attn = SelfAttentionLayer(d_model, nhead, dropout)
        self.ffn = FFNLayer(d_model, dim_feedforward, dropout)

    def forward(self, query, memory):
        query = self.cross_attn(query, memory)
        query = self.self_attn(query)
        query = self.ffn(query)
        return query


class TemporalMaskFormer_V1(nn.Module):
    """Temporal MaskFormer decoder using only the final intermediate feature output."""

    def __init__(self, num_queries, d_model, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.0):
        super().__init__()
        self.query_embed = nn.Embedding(num_queries, d_model)
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.mask_head = nn.Linear(d_model, d_model)
        self.class_head = nn.Linear(d_model, num_queries)

    def forward(self, frame_features):
        B, T, C = frame_features.shape
        Q = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        memory = frame_features

        for layer in self.decoder_layers:
            Q = layer(Q, memory)

        mask_logits = torch.einsum('bqd,btd->bqt', Q, memory)
        class_logits = self.class_head(Q)
        return mask_logits, class_logits


class TemporalMaskFormer_V2(nn.Module):
    """Temporal MaskFormer decoder attending across multi-stage feature outputs."""

    def __init__(self, num_queries, d_model, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.0):
        super().__init__()
        self.query_embed = nn.Embedding(num_queries, d_model)
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.mask_head = nn.Linear(d_model, d_model)
        self.class_head = nn.Linear(d_model, num_queries)
        self.num_layers = num_layers

    def forward(self, frame_features_list):
        L, B, T, C = frame_features_list.shape
        Q = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        memory_list = frame_features_list[-self.num_layers:]

        assert len(memory_list) == len(self.decoder_layers), \
            "Length of memory_list should match decoder_layers"

        for i, layer in enumerate(self.decoder_layers):
            memory = memory_list[i]
            Q = layer(Q, memory)

        mask_logits = torch.einsum('bqd,btd->bqt', Q, memory)
        class_logits = self.class_head(Q)
        return mask_logits, class_logits


class TemporalMaskFormer_V3(nn.Module):
    """Temporal MaskFormer decoder returning intermediate logits for deep supervision."""

    def __init__(self, num_queries, d_model, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.0):
        super().__init__()
        self.query_embed = nn.Embedding(num_queries, d_model)
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.mask_head = nn.Linear(d_model, d_model)
        self.class_head = nn.Linear(d_model, num_queries)
        self.num_layers = num_layers

    def forward(self, frame_features_list):
        L, B, T, C = frame_features_list.shape
        Q = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        memory_list = frame_features_list[-self.num_layers:]

        intermediate_Qs = []
        for i, layer in enumerate(self.decoder_layers):
            memory = memory_list[i]
            Q = layer(Q, memory)
            intermediate_Qs.append(Q)

        mask_logits_list = []
        class_logits_list = []

        for i, Q_i in enumerate(intermediate_Qs):
            memory = memory_list[i]
            mask_logits = torch.einsum('bqd,btd->bqt', Q_i, memory)
            class_logits = self.class_head(Q_i)
            mask_logits_list.append(mask_logits)
            class_logits_list.append(class_logits)

        return mask_logits_list, class_logits_list


class TemporalMaskFormer_V4(nn.Module):
    """Temporal MaskFormer decoder applying deep supervision against the final stage features."""

    def __init__(self, num_queries, d_model, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.0):
        super().__init__()
        self.query_embed = nn.Embedding(num_queries, d_model)
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.mask_head = nn.Linear(d_model, d_model)
        self.class_head = nn.Linear(d_model, num_queries)
        self.num_layers = num_layers

    def forward(self, frame_features_list):
        L, B, T, C = frame_features_list.shape
        Q = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        memory_list = frame_features_list[-self.num_layers:]

        intermediate_Qs = []
        for i, layer in enumerate(self.decoder_layers):
            memory = memory_list[-1]
            Q = layer(Q, memory)
            intermediate_Qs.append(Q)

        mask_logits_list = []
        class_logits_list = []

        for i, Q_i in enumerate(intermediate_Qs):
            memory = memory_list[-1]
            mask_logits = torch.einsum('bqd,btd->bqt', Q_i, memory)
            class_logits = self.class_head(Q_i)
            mask_logits_list.append(mask_logits)
            class_logits_list.append(class_logits)

        return mask_logits_list, class_logits_list


class TemporalMaskFormer_V5(nn.Module):
    """Temporal MaskFormer V4 variant."""

    def __init__(self, num_queries, d_model, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.0):
        super().__init__()
        self.query_embed = nn.Embedding(num_queries, d_model)
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.mask_head = nn.Linear(d_model, d_model)
        self.class_head = nn.Linear(d_model, num_queries)
        self.num_layers = num_layers

    def forward(self, frame_features_list):
        L, B, T, C = frame_features_list.shape
        Q = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        memory_list = frame_features_list[-self.num_layers:]

        intermediate_Qs = []
        for i, layer in enumerate(self.decoder_layers):
            memory = memory_list[-1]
            Q = layer(Q, memory)
            intermediate_Qs.append(Q)

        mask_logits_list = []
        class_logits_list = []

        for i, Q_i in enumerate(intermediate_Qs):
            memory = memory_list[-1]
            mask_logits = torch.einsum('bqd,btd->bqt', Q_i, memory)
            class_logits = self.class_head(Q_i)
            mask_logits_list.append(mask_logits)
            class_logits_list.append(class_logits)

        return mask_logits_list, class_logits_list
