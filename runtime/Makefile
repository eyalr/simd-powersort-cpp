BUILD_DIR ?= build
COMPILE = $(CXX) -std=c++20 -O3 -march=x86-64 -fno-lto
OBJECTS = $(addprefix $(BUILD_DIR)/,dispatch.o vec128.o avx2.o avx512.o)

.PHONY: all check clean
all: $(BUILD_DIR)/libpowersort_runtime.a

check: $(BUILD_DIR)/check
	$(BUILD_DIR)/check

$(BUILD_DIR):
	mkdir -p $@

$(BUILD_DIR)/libpowersort_runtime.a: $(OBJECTS)
	$(AR) rcs $@ $^

$(BUILD_DIR)/dispatch.o: dispatch.cpp | $(BUILD_DIR)
	$(COMPILE) -MMD -MP -c $< -o $@

$(BUILD_DIR)/avx2.o: ISA = -mavx2
$(BUILD_DIR)/avx512.o: ISA = -mavx512f
$(BUILD_DIR)/vec128.o $(BUILD_DIR)/avx2.o $(BUILD_DIR)/avx512.o: variant.cpp | $(BUILD_DIR)
	$(COMPILE) $(ISA) -DPOWERSORT_RUNTIME_VARIANT=powersort_runtime_$(@F:.o=) -MMD -MP -c $< -o $@

$(BUILD_DIR)/check: check.cpp $(BUILD_DIR)/libpowersort_runtime.a
	$(COMPILE) -MMD -MP $< $(BUILD_DIR)/libpowersort_runtime.a -o $@

clean:
	rm -f $(BUILD_DIR)/libpowersort_runtime.a $(OBJECTS) $(OBJECTS:.o=.d) $(BUILD_DIR)/check $(BUILD_DIR)/check.d

-include $(OBJECTS:.o=.d) $(BUILD_DIR)/check.d
