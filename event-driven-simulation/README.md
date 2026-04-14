# Event Mamba For Simulator

This folder contains a implementation of Mamba models with support for different variants including base, ESpeechMamba, and SSpeechMamba(Spiking Neural Network) versions. The workflow involves generating models in Python and compiling them for C++ simulation.

## Project Structure

```
── cpp
│   ├── Makefile                 # Build system
│   └── src
│       ├── Configuration.h
│       ├── eventbasednetwork.cpp          # Base variant
│       ├── eventbasednetworksnn.cpp       # SSpeechMamba variant
│       ├── eventbasednetworksparse.cpp    # ESpeechMamba variant
|       ├── eventbasednetworksparse.cpp    # ESpeechMamba(Opt) variant
├── LICENSE
├── python
│   └── encoder
│       ├── attentionsnn.py
│       ├── configuration_mamba.py
│       ├── __init__.py
│       ├── main.py
│       ├── modeling_mamba.py
│       └── modeling_mamba_snn.py
│       └── modeling_mamba_opt.py
└── README.md
```

## Workflow Overview

The system follows a two-phase workflow:
1. **Python Phase**: Load generated model trained from speecbrain and extract weights
2. **C++ Phase**: Compile and simulate using extracted weights

## Phase 1: Python Model Generation

### Generating Sample Models or Use the Model trained from Speechbrain

#### Generating Sample Models (To be used for experimentation.)
Use the Python scripts to generate sample models for testing:

```bash
# Generate sample for base model
python python/encoder/main.py --variant normal --mode generate

# Generate sample for ESpeechMamba model
python python/encoder/main.py --variant sparse --mode generate

# Generate sample for SSpeechMamba model
python python/encoder/main.py --variant snn --mode generate
```

### Loading Pre-trained Models

The Python code can also load models trained from SpeechBrain and export their weights:

```bash
# Load pre-trained model and export weights
python python/encoder/main.py --variant normal --mode save
```

### Generated Files

The Python save phase creates these files:
- `weights.h`: C-compatible parameter file  to be copied to cpp/src folder.

## Phase 2: C++ Simulation (On Local Machine)

### Step-by-Step Process

1. **Generate weights file**:
   ```bash
   # Run Python to generate weights file
   python python/encoder/main.py --variant normal --mode save
   ```

2. **Copy weights file to C++ directory**:
   ```bash
   cp python/encoder/weights.h cpp/src/weights.h
   ```

3. **Build Local Simulation**:
   ```bash
   # Build normal variant
   make
   
   # Build sparse variant
   make VARIANT=sparse
   
   # Build SNN variant
   make VARIANT=snn
   ```

4. **Run local simulation**:
   ```bash
   make run
   ```

## Phase 3: C++ Simulation (On lowRISC Simulator)
  Refer to [LowRISC Ibex Simulator and Run Setup](./lowrisc-ibex/README.md)
