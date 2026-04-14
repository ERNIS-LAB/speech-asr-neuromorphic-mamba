# Copyright lowRISC contributors.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

COMMON_DIR := common

COMMON_SRCS = $(wildcard $(COMMON_DIR)/*.c)
INCS := -I$(COMMON_DIR) -I"../../cpp/src/"

# ARCH = rv32im # to disable compressed instructions
ARCH ?= rv32imc

ifdef PROGRAM
PROGRAM_C := $(PROGRAM).cpp
endif

ifeq ($(SNN),1)
	CFLAGS += -DSNN
else ifeq ($(SPARSE),1)
	CFLAGS += -DSPARSE
else ifeq ($(SPARSEOPT),1)
	CFLAGS += -DSPARSEOPT
endif

SRCS = $(COMMON_SRCS) $(PROGRAM_C) $(EXTRA_SRCS)

# ASM_SRCS = $(filter %.S, $(SRCS))  # Already defined below

CC = riscv32-unknown-elf-g++

CROSS_COMPILE = $(patsubst %-g++,%-,$(CC))
OBJCOPY ?= $(CROSS_COMPILE)objcopy
OBJDUMP ?= $(CROSS_COMPILE)objdump
PROGRAM_CFLAGS= -static -Os -fvisibility=hidden -nostartfiles -ffreestanding

LINKER_SCRIPT ?= $(COMMON_DIR)/link.ld
CRT ?= $(COMMON_DIR)/crt0.S
CFLAGS ?= -march=$(ARCH) -mabi=ilp32 -mcmodel=medany -std=c++17 -g \
$(PROGRAM_CFLAGS)

# Output directory
BIN_DIR := bin
$(shell mkdir -p $(BIN_DIR))

# Object files and dependencies
ASM_SRCS = $(filter %.S, $(SRCS))
OBJS := ${SRCS:.cpp=.o} ${ASM_SRCS:.S=.o} ${CRT:.S=.o}
OBJS := $(addprefix $(BIN_DIR)/, $(OBJS))
DEPS = $(OBJS:%.o=%.d)

# Final output files
ifdef PROGRAM
OUTFILES := $(BIN_DIR)/$(PROGRAM).elf $(BIN_DIR)/$(PROGRAM).vmem $(BIN_DIR)/$(PROGRAM).bin
else
OUTFILES := $(OBJS)
endif

all: $(OUTFILES)

ifdef PROGRAM
$(BIN_DIR)/$(PROGRAM).elf: $(OBJS) $(LINKER_SCRIPT)
	$(CC) $(CFLAGS) -T $(LINKER_SCRIPT) $(OBJS) -o $@ $(LIBS)
endif

.PHONY: disassemble
disassemble: $(BIN_DIR)/$(PROGRAM).dis
$(BIN_DIR)/$(PROGRAM).dis: $(BIN_DIR)/$(PROGRAM).elf
	$(OBJDUMP) -fhSD $< > $@

# Note: this target requires the srecord package to be installed.
%.vmem: %.bin
	srec_cat $^ -binary -offset 0x0000 -byte-swap 4 -o $@ -vmem

$(BIN_DIR)/%.bin: $(BIN_DIR)/%.elf
	$(OBJCOPY) -O binary $< $@

$(BIN_DIR)/%.o: %.cpp
	$(CC) $(CFLAGS) -MMD -c $(INCS) -o $@ $<

$(BIN_DIR)/%.o: %.c
	$(CC) $(CFLAGS) -MMD -c $(INCS) -o $@ $<

$(BIN_DIR)/%.o: %.S
	$(CC) $(CFLAGS) -MMD -c $(INCS) -o $@ $<

clean:
	$(RM) -f $(OBJS) $(DEPS)

distclean: clean
	$(RM) -f $(OUTFILES)