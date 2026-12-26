CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Isrc
PYTHON ?= python3

HOST_SRCS = src/wl_kernels.c src/wl_model.c src/wl_ops.c src/wl_tokenizer.c \
            src/wl_engine.c src/wl_tex.c host/wl_platform_host.c host/main.c
HOST_HDRS = src/wl.h src/wl_internal.h src/wl_format.h

all: host

host: build/wiillama-host

build/wiillama-host: $(HOST_SRCS) $(HOST_HDRS)
	@mkdir -p build
	$(CC) $(CFLAGS) $(HOST_SRCS) -o $@ -lm

test: host
	$(PYTHON) tests/test_engine.py
	$(PYTHON) tests/test_tokenizer.py

clean:
	rm -rf build

.PHONY: all host test clean
