CXX ?= g++
CXXFLAGS ?= -O3
ifndef NICSLU_ROOT
$(error Set NICSLU_ROOT to the nicslu202110 SDK directory)
endif
NICSLU_LIB_DIR ?= $(NICSLU_ROOT)/linux/lib_centos6_x64_gcc482_fma/int32

.PHONY: all
all: DATA_Inproved nr_compare

DATA_Inproved: DATA_Inproved.cpp
nr_compare: nr_compare.cpp DATA_Inproved.cpp

DATA_Inproved nr_compare:
	$(CXX) $(CXXFLAGS) -std=c++17 -I"$(NICSLU_ROOT)/include" "$<" -L"$(NICSLU_LIB_DIR)" -Wl,-rpath,"$(abspath $(NICSLU_LIB_DIR))" -lnicslu -o "$@"
