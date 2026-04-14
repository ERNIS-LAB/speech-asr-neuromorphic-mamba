# RISC-V SNN Implementation with Ibex Simulator

This project implements a EventMamba on RISC-V using the LowRISC Ibex core. The implementation can be compiled for different network configurations and run on the Ibex simulator.

---

## Prerequisites

Before building and running this project, you need to install the following:

### 1. LowRISC Ibex Simulator

Follow the official setup instructions from the [LowRISC Ibex repository](https://github.com/lowRISC/ibex):

```bash
# Clone the Ibex repository
git clone https://github.com/lowRISC/ibex.git
cd ibex

# Follow the setup instructions in the README
# https://github.com/lowRISC/ibex/blob/master/examples/simple_system/README.md
```

### 2. LowRISC Cross-Compiler Toolchain

Install the RISC-V GCC toolchain:

```bash
# Option 1: Using the official LowRISC toolchain
git clone https://github.com/lowRISC/lowrisc-toolchain.git
cd lowrisc-toolchain
./build.sh

# Option 2: Using the official RISC-V GNU Toolchain
git clone https://github.com/riscv-collab/riscv-gnu-toolchain.git
cd riscv-gnu-toolchain
./configure --prefix=/opt/riscv --with-arch=rv32imc --with-abi=ilp32
make
```

Add the toolchain to your PATH:

```bash
export PATH=/opt/riscv/bin:$PATH
```

---

## Building the Project

### Build with Specific Configuration

```bash
#Build base configuration
make

# Build with SNN configuration
make SNN=1

# Build with SPARSE configuration
make SPARSE=1

# Build with SPARSEOPT configuration
make SPARSEOPT=1
```

##  Running the Simulator

Having built the simulator and software, from the Ibex repository root run:

```
./build/lowrisc_ibex_ibex_simple_system_0/sim-verilator/Vibex_simple_system [-t] --meminit=ram,<sw_elf_file>
```

`<sw_elf_file>` should be a path to an ELF file  (or alternatively a vmem file)
built as described above. Use
`event_mamba.elf` to run the `event_mamba`
binary.

Pass `-t` to get an FST/VCD trace of execution that can be viewed with
[GTKWave](http://gtkwave.sourceforge.net/).
