CXX ?= c++
CXXFLAGS ?= -O3
BUILD_DIR ?= build
PROGRAMS := example check check_leaves check_streams

.PHONY: example check runtime
example:
	mkdir -p $(BUILD_DIR)
	$(CXX) -std=c++20 $(CXXFLAGS) example.cpp -o $(BUILD_DIR)/example
	$(BUILD_DIR)/example

# Rebuild on every invocation so a different ISA flag always takes effect.
check:
	mkdir -p $(BUILD_DIR)
	@set -e; for name in $(PROGRAMS); do \
	    $(CXX) -std=c++20 $(CXXFLAGS) $$name.cpp -o $(BUILD_DIR)/$$name; \
	    $(BUILD_DIR)/$$name; \
	done

runtime:
	$(MAKE) -C runtime check
