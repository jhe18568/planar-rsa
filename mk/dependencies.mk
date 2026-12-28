# Include after executable rules so that $< remains the translation unit.
# GCC, Clang and NVCC write dependencies during compilation.
DEPFLAGS = -MMD -MP -MF $@.d -MT $@
.DELETE_ON_ERROR:
$(PROGRAMS): $(MAKEFILE_LIST)

# Rebuild a binary whenever its dependency file is missing.
depfiles := $(addsuffix .d,$(PROGRAMS))
untracked := $(filter-out $(patsubst %.d,%,$(wildcard $(depfiles))),$(PROGRAMS))
ifneq ($(strip $(untracked)),)
.PHONY: missing-deps
$(untracked): missing-deps
endif
-include $(depfiles)
