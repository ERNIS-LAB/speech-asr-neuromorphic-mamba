"""Library implementing attention modules.

Authors
 * Ju-Chieh Chou 2020
 * Jianyuan Zhong 2020
 * Loren Lugosch 2020
 * Samuele Cornell 2020
"""

import torch
import logging
import torch.nn as nn
import numpy as np
from typing import Optional
from speechbrain.dataio.dataio import length_to_mask
import torch.nn.functional as F
import math
from spikingjelly.clock_driven.neuron import MultiStepLIFNode

logger = logging.getLogger(__name__)

class SpikingMultiheadAttention(nn.Module):
    def __init__(self, d_model, nhead=4, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert d_model % nhead == 0, f"dim {d_model} should be divided by num_heads {nhead}."
        self.dim = d_model
        self.num_heads = nhead
        self.scale = 0.125
        self.q_linear = nn.Linear(d_model, d_model)
        self.q_bn = nn.BatchNorm1d(d_model)
        self.q_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.k_linear = nn.Linear(d_model, d_model)
        self.k_bn = nn.BatchNorm1d(d_model)
        self.k_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.v_linear = nn.Linear(d_model, d_model)
        self.v_bn = nn.BatchNorm1d(d_model)
        self.v_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')
        self.attn_lif = MultiStepLIFNode(tau=2.0, v_threshold=0.5, detach_reset=True, backend='cupy')

        self.proj_linear = nn.Linear(d_model, d_model)
        self.proj_bn = nn.BatchNorm1d(d_model)
        self.proj_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

    def forward(self, x_q,x_k,x_v):

        # x_q : B, T, D
        # x_k : B, T, D
        # x_v : B, T, D
        x_q = x_q.transpose(0,1) #T,B,D
        x_k = x_k.transpose(0,1) #T,B,D
        x_v = x_v.transpose(0,1) #T,B,D

        x_q_f = x_q.flatten(0, 1)  # TB, D
        x_k_f = x_k.flatten(0, 1)  # TB, D
        x_v_f = x_v.flatten(0, 1)  # TB, D

        Tq,Bq,Dq = x_q.shape
        head_dim = Dq//self.num_heads
        q_linear_out = self.q_linear(x_q_f)  # [TB, D]
        q_linear_out = self.q_bn(q_linear_out).reshape(Tq, Bq, Dq).contiguous()
        q_linear_out = self.q_lif(q_linear_out)
        q = q_linear_out.reshape(Tq, Bq, self.num_heads, head_dim).view(Tq, Bq * self.num_heads, head_dim).transpose(0, 1) #Bq*H,T,Hdim

        Tk,Bk,Dk = x_k.shape
        k_linear_out = self.k_linear(x_k_f) # [TB, D]
        k_linear_out = self.k_bn(k_linear_out).reshape(Tk, Bk, Dk).contiguous()
        k_linear_out = self.k_lif(k_linear_out)
        k = k_linear_out.reshape(Tk, Bk, self.num_heads, head_dim).view(Tk, Bk * self.num_heads, head_dim).transpose(0, 1) #Bq*H,T,Hdim

        Tv,Bv,Dv = x_v.shape
        v_linear_out = self.v_linear(x_v_f) # [TB, D]
        v_linear_out = self.v_bn(v_linear_out).reshape(Tv, Bv, Dv).contiguous()
        v_linear_out = self.v_lif(v_linear_out)
        v = v_linear_out.reshape(Tv, Bv, self.num_heads, head_dim).view(Tv, Bv * self.num_heads, head_dim).transpose(0, 1) #Bq*H,T,Hdim

        attn = (q @ k.transpose(-2, -1)) * self.scale
        x = attn @ v # Bq*H,T,Hdim
        x = x.transpose(0, 1).contiguous().view(Tq, Bq, Dq) # Bq*H,T,Hdim ->  T,Bq*H,Hdim -> Tq,Bq,Dq
        x = self.attn_lif(x).flatten(0,1)
        x = self.proj_lif(self.proj_bn(self.proj_linear(x)).reshape(Tq, Bq, Dq))
        x = x.transpose(0,1)
        return x,None