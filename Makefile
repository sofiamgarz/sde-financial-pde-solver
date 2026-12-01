CC ?= cc
CFLAGS := -std=c11 -O3 -Wall -Wextra -Werror -fPIC
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
    LIBNAME := libthomas.dylib
    LDFLAGS := -dynamiclib
else
    LIBNAME := libthomas.so
    LDFLAGS := -shared
endif

.PHONY: all clean

all: $(LIBNAME)

$(LIBNAME): csrc/thomas.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $(LIBNAME) csrc/thomas.c

clean:
	rm -f $(LIBNAME)
