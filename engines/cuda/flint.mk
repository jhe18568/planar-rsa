# Prefer an explicit prefix. System installations work without include/rpath overrides.
ifneq ($(strip $(FLINT_PREFIX)),)
FLINT_INC ?= $(FLINT_PREFIX)/include
FLINT_LIB ?= $(FLINT_PREFIX)/lib
endif
ifneq ($(strip $(FLINT_INC)),)
FLINT_CPPFLAGS := -I$(FLINT_INC)
endif
ifneq ($(strip $(FLINT_LIB)),)
FLINT_LDFLAGS := -L$(FLINT_LIB) -Wl,-rpath,$(FLINT_LIB)
endif
FLINT_FLAGS := $(FLINT_CPPFLAGS) $(FLINT_LDFLAGS) -lflint -lgmp -lmpfr
