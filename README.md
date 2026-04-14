# speech-asr-neuromorphic-mamba
Spiking and Event-driven Neuromorphic Mamba Models for Efficient Speech Recognition

This repository contains two main parts:

1. **Training**: SpeechBrain-based PyTorch training recipes for `E-SpeechMamba`, `E-SpeechMambaOpt`, and `S-SpeechMamba`.
2. **Event-driven simulation**: C/C++ code that converts trained models into an event-driven format and runs them on a RISC-V based simulator.


## Project Structure

```text
.
├── training
│   └── speechbrain
│       ├── README.md
│       ├── requirements.txt
│       ├── setup.py
│       └── recipes
│           └── LibriSpeech
│               ├── librispeech_prepare.py
│               └── ASR
│                   └── transformer
│                       ├── train.py
│                       └── hparams
│                           ├── mamba960h_espeechmamba.yaml (E-SpeechMamba Model)
│                           ├── mamba960h_espeechmambaopt.yaml (E-SpeechMambaOpt Model)
│                           └── mamba960snn.yaml (S-SpeechMamba Model)
└── event-driven-simulation
    ├── README.md
    └── cpp
        ├── Makefile
        └── src
            ├── eventbasednetwork.cpp (Base Model)
            ├── eventbasednetworksnn.cpp (S-SpeechMamba Model)
            ├── eventbasednetworksparse.cpp (E-SpeechMamba Model)
            └── eventbasednetworksparseopt.cpp (E-SpeechMambaOpt Model)
```

## Installation

First, install the required dependencies:

```bash
pip install -r speechbrain/requirements.txt
```

## Training

Navigate to the training directory and run the appropriate training script for each model:

```bash
cd speechbrain/recipes/LibriSpeech/ASR/transformer
```

### Train E-SpeechMamba Model
```bash
python train.py hparams/mamba960h_espeechmamba.yaml
```

### Train E-SpeechMamba Optimized Model
```bash
python train.py hparams/mamba960h_espeechmambaopt.yaml
```

### Train S-SpeechMamba Model
```bash
python train.py hparams/mamba960snn.yaml
```

## Model Conversion and Deployment

After training, the models can be converted to event-driven architectures and executed on RISC-V based simulators following the procedure outlined in:

[Event-Driven Implementation and Setup Guide](event-driven-simulation/README.md)
