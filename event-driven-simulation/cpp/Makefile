# Makefile for Mamba Model Compilation

# Default variant
VARIANT ?= normal

# Compiler settings
CXX := g++
CXXFLAGS := -std=c++14 -O3
INCLUDES := -I/usr/local/include -I./include

# Source files
BASE_LAYER_SRC := src/layer/BaseLayer.cpp
PIPELINE_SRC := src/layer/Pipeline.cpp
EVENT_BASED_NETWORK_SRC := src/eventbasednetwork.cpp
EVENT_BASED_NETWORK_SPARSE_SRC := src/eventbasednetworksparse.cpp
EVENT_BASED_NETWORK_SPARSEOPT_SRC := src/eventbasednetworksparseopt.cpp
EVENT_BASED_NETWORK_SNN_SRC := src/eventbasednetworksnn.cpp

# Output executable
TARGET := eventbasednetwork

# Determine source file based on variant
ifeq ($(VARIANT), sparse)
	SRC_FILE := $(EVENT_BASED_NETWORK_SPARSE_SRC)
	CXXFLAGS += -DSPARSE_VARIANT
else ifeq ($(VARIANT), sparseopt)
	SRC_FILE := $(EVENT_BASED_NETWORK_SPARSEOPT_SRC)
	CXXFLAGS += -DSPARSE_VARIANT
else ifeq ($(VARIANT), snn)
	SRC_FILE := $(EVENT_BASED_NETWORK_SNN_SRC)
	CXXFLAGS += -DSNN_VARIANT
else
	SRC_FILE := $(EVENT_BASED_NETWORK_SRC)
	CXXFLAGS += -DNORMAL_VARIANT
endif

# All source files to compile
ALL_SRC := $(BASE_LAYER_SRC) $(PIPELINE_SRC) $(SRC_FILE)

.PHONY: all clean run help

all: $(TARGET)

# Compile the executable with all sources
$(TARGET): $(ALL_SRC)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(LIBS) -o $@ $^

# Individual compilation rules (optional, for dependency tracking)
src/%.o: src/%.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c -o $@ $<

# Run the program
run: $(TARGET)
	./$(TARGET)

# Clean build files
clean:
	rm -f $(TARGET) *.o

# Help target
help:
	@echo "Usage: make [VARIANT=normal|sparse|sparseopt|snn] [target]"
	@echo ""
	@echo "Targets:"
	@echo "  all         - Build the project (default)"
	@echo "  run         - Build and run the project"
	@echo "  clean       - Clean build files"
	@echo "  help        - Show this help message"
	@echo ""
	@echo "Variants:"
	@echo "  VARIANT=normal  - Build normal variant (default)"
	@echo "  VARIANT=sparse  - Build sparse variant"
	@echo "  VARIANT=snn     - Build SNN variant"