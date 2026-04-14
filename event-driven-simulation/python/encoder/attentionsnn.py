import torch
import logging
import torch.nn as nn
import torch.nn.functional as F
import math
from spikingjelly.clock_driven.neuron import MultiStepLIFNode


class SpikingMultiheadAttention(nn.Module):
    def __init__(self, d_model, nhead=4):
        super().__init__()
        assert d_model % nhead == 0, f"dim {d_model} should be divided by num_heads {nhead}."
        self.dim = d_model
        self.num_heads = nhead
        self.scale = 0.125
        self.in_proj = nn.Linear(d_model, 3*d_model)
        self.in_proj_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='torch')

        self.attn_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='torch')

        self.out_proj = nn.Linear(d_model, d_model)
        self.out_proj_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='torch')

    def forward(self, x_q):

        # x_q : T, D
        # x_k : T, D
        # x_v : T, D
        # x_q = x_q.transpose(0, 1)  # T,D
        # x_k = x_k.transpose(0, 1)  # T,D
        # x_v = x_v.transpose(0, 1)  # T,D

        x_q_f = x_q  # T, D

        T,D = x_q.shape
        head_dim = D//self.num_heads
        qkv_out = self.in_proj(x_q_f)  # [T, D]
        qkv_out = self.in_proj_lif(qkv_out)
        q, k, v = torch.chunk(qkv_out, 3, dim=-1)  # each: (T, D)
        q = q.view(T, self.num_heads, head_dim).transpose(0, 1)  # (H, T, head_dim)
        k = k.view(T, self.num_heads, head_dim).transpose(0, 1)  # (H, T, head_dim)
        v = v.view(T, self.num_heads, head_dim).transpose(0, 1)  # (H, T, head_dim)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        mask = torch.triu(torch.ones(T, T), diagonal=1).bool()  # shape: (T, T)
        attn = attn.masked_fill(mask, float('-inf'))
        attn = torch.softmax(attn, dim=-1)
        x = attn @ v # H,T,Hdim
        x = x.transpose(0, 1).contiguous().view(T, D) # Bq*H,T,Hdim ->  T,Bq*H,Hdim -> Tq,Bq,Dq
        x = self.attn_lif(x)
        x = self.out_proj_lif(self.out_proj(x))
        return x,None
