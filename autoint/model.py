"""
PyTorch implementation of AutoInt (Automatic Feature Interaction Learning
via Self-Attentive Neural Networks).

Reference: Song et al., CIKM 2019.
Upstream TF code: DeepGraphLearning/RecommenderSystems/featureRec/movielens/code/model.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    """One interacting layer: multi-head self-attention with optional residual."""

    def __init__(self, embed_dim, num_units, num_heads, has_residual=True, dropout=0.0):
        super().__init__()
        assert num_units % num_heads == 0
        self.num_heads = num_heads
        self.num_units = num_units
        self.head_dim = num_units // num_heads

        # Q, K, V projections with ReLU (matching upstream TF dense+relu)
        self.W_Q = nn.Linear(embed_dim, num_units)
        self.W_K = nn.Linear(embed_dim, num_units)
        self.W_V = nn.Linear(embed_dim, num_units)

        self.has_residual = has_residual
        if has_residual:
            self.W_res = nn.Linear(embed_dim, num_units)

        self.layer_norm = nn.LayerNorm(num_units)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Args:
            x: (batch, M, embed_dim)
        Returns:
            (batch, M, num_units)
        """
        B, M, _ = x.shape

        Q = F.relu(self.W_Q(x))  # (B, M, num_units)
        K = F.relu(self.W_K(x))
        V = F.relu(self.W_V(x))

        if self.has_residual:
            V_res = F.relu(self.W_res(x))  # (B, M, num_units)

        # Reshape to (B, num_heads, M, head_dim) then flatten batch+heads
        def split_heads(t):
            return t.view(B, M, self.num_heads, self.head_dim) \
                    .permute(0, 2, 1, 3) \
                    .reshape(B * self.num_heads, M, self.head_dim)

        Q_ = split_heads(Q)
        K_ = split_heads(K)
        V_ = split_heads(V)

        # Scaled dot-product attention
        weights = torch.bmm(Q_, K_.transpose(1, 2)) / (self.head_dim ** 0.5)
        weights = F.softmax(weights, dim=-1)
        weights = self.attn_dropout(weights)

        out = torch.bmm(weights, V_)  # (B*H, M, head_dim)

        # Merge heads back
        out = out.view(B, self.num_heads, M, self.head_dim) \
                 .permute(0, 2, 1, 3) \
                 .reshape(B, M, self.num_units)

        # Residual connection
        if self.has_residual:
            out = out + V_res

        out = F.relu(out)
        out = self.layer_norm(out)
        return out


class AutoInt(nn.Module):
    """
    AutoInt model for CTR prediction with multi-value field support.

    Architecture:
        Embedding → (optional embed dropout) → Stacked Interacting Layers → Flatten → Linear → logit
    """

    def __init__(
        self,
        feature_size,
        field_size=7,
        embedding_size=16,
        num_blocks=3,
        num_heads=2,
        block_shape=None,
        has_residual=True,
        attn_dropout=0.0,
        embed_dropout=0.0,
        deep_layers=None,
    ):
        super().__init__()
        self.field_size = field_size
        self.embedding_size = embedding_size

        # Shared embedding table (matches upstream normal init)
        self.embeddings = nn.Embedding(feature_size, embedding_size)
        nn.init.normal_(self.embeddings.weight, mean=0.0, std=0.01)

        self.embed_drop = nn.Dropout(embed_dropout)

        if block_shape is None:
            block_shape = [64] * num_blocks

        # Stacked interacting layers
        self.attention_layers = nn.ModuleList()
        in_dim = embedding_size
        for i in range(num_blocks):
            self.attention_layers.append(
                MultiHeadSelfAttention(in_dim, block_shape[i], num_heads,
                                       has_residual, attn_dropout)
            )
            in_dim = block_shape[i]

        # Output projection
        self.output_layer = nn.Linear(block_shape[-1] * field_size, 1)
        nn.init.xavier_normal_(self.output_layer.weight)

        # Optional deep branch (AutoInt+)
        self.deep_branch = None
        if deep_layers is not None:
            layers = []
            dl_in = field_size * embedding_size
            for dl_out in deep_layers:
                layers.append(nn.Linear(dl_in, dl_out))
                layers.append(nn.ReLU())
                dl_in = dl_out
            layers.append(nn.Linear(dl_in, 1))
            self.deep_branch = nn.Sequential(*layers)

    def forward(self, feat_index, feat_value, genre_index, genre_value):
        """
        Args:
            feat_index:  (B, field_size-1) int   – single-value feature indices
            feat_value:  (B, field_size-1) float – single-value feature values
            genre_index: (B, 6) int              – multi-value genre indices
            genre_value: (B, 6) float            – multi-value genre mask (0/1)
        Returns:
            logits: (B,) raw logits (apply sigmoid externally)
        """
        # Single-value field embeddings
        emb = self.embeddings(feat_index)                       # (B, F-1, d)
        emb = emb * feat_value.unsqueeze(-1)                    # scale by value

        # Multi-value field (Genre): embed, mask, sum-pool, average
        genre_emb = self.embeddings(genre_index)                # (B, 6, d)
        genre_emb = genre_emb * genre_value.unsqueeze(-1)       # mask padding
        genre_emb = genre_emb.sum(dim=1)                        # (B, d)
        genre_count = genre_value.sum(dim=1, keepdim=True).clamp(min=1.0)
        genre_emb = genre_emb / genre_count                     # average

        # Concatenate: (B, field_size, d)
        x = torch.cat([emb, genre_emb.unsqueeze(1)], dim=1)
        x = self.embed_drop(x)

        # Interacting layers
        y = x
        for attn in self.attention_layers:
            y = attn(y)

        # Flatten → logit
        flat = y.reshape(y.size(0), -1)
        logits = self.output_layer(flat).squeeze(-1)

        if self.deep_branch is not None:
            deep_in = x.reshape(x.size(0), -1)
            logits = logits + self.deep_branch(deep_in).squeeze(-1)

        return logits
