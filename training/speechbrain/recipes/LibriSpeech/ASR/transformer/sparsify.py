#!/usr/bin/env python3
"""Recipe for training a Transformer ASR system with librispeech.
The system employs an encoder, a decoder, and an attention mechanism
between them. Decoding is performed with (CTC/Att joint) beamsearch coupled with a neural
language model.

To run this recipe, do the following:
> python train.py hparams/transformer.yaml
> python train.py hparams/conformer.yaml

With the default hyperparameters, the system employs a convolutional frontend and a transformer.
The decoder is based on a Transformer decoder. Beamsearch coupled with a Transformer
language model is used  on the top of decoder probabilities.

The neural network is trained on both CTC and negative-log likelihood
targets and sub-word units estimated with Byte Pairwise Encoding (BPE)
are used as basic recognition tokens. Training is performed on the full
LibriSpeech dataset (960 h).

The best model is the average of the checkpoints from last 5 epochs.

The experiment file is flexible enough to support a large variety of
different systems. By properly changing the parameter files, you can try
different encoders, decoders, tokens (e.g, characters instead of BPE),
training split (e.g, train-clean 100 rather than the full one), and many
other possible variations.


Authors
 * Jianyuan Zhong 2020
 * Mirco Ravanelli 2020
 * Peter Plantinga 2020
 * Samuele Cornell 2020, 2021, 2022
 * Titouan Parcollet 2021, 2022
"""

import os
import sys
import torch
import logging
from pathlib import Path
import speechbrain as sb
from hyperpyyaml import load_hyperpyyaml
from speechbrain.utils.distributed import run_on_main, if_main_process
import functools
from speechbrain.nnet.CNN import Conv2d
import numpy as np

logger = logging.getLogger(__name__)

class ActivationHook:
    def __init__(self, percentiles):
        self.running_quantiles = None
        self.n_batches = 0
        # Store the percentiles we actually need
        self.percentiles = [1 - p for p in percentiles]  # Convert sparsity % to keep %
        
    def __call__(self, module, input, output):
        # Convert to float32 since quantile requires float or double
        tensor = torch.abs(input[0].detach().clone()).float()
        tensor = tensor.flatten(0, -2)
        
        percentiles_tensor = torch.tensor(self.percentiles, 
                                        device=tensor.device, 
                                        dtype=torch.float32)  # Explicitly use float32
        batch_quantiles = torch.quantile(tensor, percentiles_tensor, dim=1).mean(dim=1)
        # if self.running_quantiles is None:
        #     self.running_quantiles = batch_quantiles
        # else:
        #     self.running_quantiles = torch.minimum(self.running_quantiles,batch_quantiles)
        # Update running average
        if self.running_quantiles is None:
            self.running_quantiles = batch_quantiles
        else:
            self.running_quantiles = (self.running_quantiles * self.n_batches + batch_quantiles) / (self.n_batches + 1)
        self.n_batches += 1
        
    def get_percentile_thresholds(self):
        if self.running_quantiles is None:
            return None
        return self.running_quantiles

def collect_activation_stats(model, target_module, percentiles):
    hook = ActivationHook(percentiles)
    handle = target_module.register_forward_hook(hook)
    
    loss = model()
            
    handle.remove()
    return hook.get_percentile_thresholds(), loss

def find_threshold_value(model_evaluate, model_validation, perc_vals, loss_inc, thresh_hist, target_module_hook, module_type):
    
    thresholds,base_loss = collect_activation_stats(model_evaluate, target_module_hook, perc_vals)
    print("Collected activation statistics")
    #print(f"Collected activation statistics for {module_type}")
    
    res_loss, res_perc = base_loss, perc_vals[0]  # Start with highest percentile
    
    # Initialize with most common percentile if available
    init_perc = 1.0
    if module_type in thresh_hist:
        values, counts = np.unique(thresh_hist[module_type], return_counts=True)
        init_perc = values[np.argmax(counts)]
    
    if init_perc == 1.0 or init_perc == perc_vals[0]:
        # Try each percentile from start
        for i, perc in enumerate(perc_vals):
            if perc == 1.0: 
                continue
            target_module_hook.reinit(thresholds[i])
            cur_loss = model_validation()
            print(f"Current Status CL {cur_loss} BL {base_loss} {(cur_loss / base_loss)} at precentile {perc_vals[i]}")
            if (cur_loss / base_loss) < loss_inc:
                res_loss, res_perc = cur_loss, perc
            else:
                break
    else:
        # Start from most common percentile
        init_idx = np.where(perc_vals == init_perc)[0][0]
        target_module_hook.reinit(thresholds[init_idx])
        cur_loss = model_validation()
        
        if (cur_loss / base_loss) < loss_inc:
            res_loss, res_perc = cur_loss, init_perc
            # Try higher sparsity (lower percentiles)
            for i in range(init_idx + 1, len(perc_vals)):
                target_module_hook.reinit(thresholds[i])
                cur_loss = model_validation()
                print(f"Current Status CL {cur_loss} BL {base_loss} {(cur_loss / base_loss)} at precentile {perc_vals[i]}")
                if cur_loss / base_loss < loss_inc:
                    res_loss, res_perc = cur_loss, perc_vals[i]
                else:
                    break
        else:
            # Try lower sparsity (higher percentiles)
            for i in range(init_idx - 1, -1, -1):
                target_module_hook.reinit(thresholds[i])
                cur_loss = model_validation()
                print(f"Current Status CL {cur_loss} BL {base_loss} {(cur_loss / base_loss)} at precentile {perc_vals[i]}")
                if (cur_loss / base_loss) < loss_inc:
                    res_loss, res_perc = cur_loss, perc_vals[i]
                    break
    
    # Set final threshold and update history
    final_idx = np.where(perc_vals == res_perc)[0][0]
    target_module_hook.reinit(thresholds[final_idx])
    thresh_hist[module_type] = thresh_hist.get(module_type, []) + [res_perc]
    print(f"Completed {module_type}, percentile: {res_perc:.4f}")
    return res_loss, res_perc