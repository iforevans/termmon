PKG := $(shell pkg-config --exists ncursesw 2>/dev/null && echo ncursesw || echo ncurses)
PKG_CFLAGS := $(shell pkg-config --cflags $(PKG) 2>/dev/null)
PKG_LIBS := $(shell pkg-config --libs $(PKG) 2>/dev/null || echo -lncursesw)

CFLAGS ?= -O2 -g
CFLAGS += -std=c11 -Wall -Wextra $(PKG_CFLAGS)
LDLIBS := $(PKG_LIBS) -lpthread -lm

SRC := $(wildcard src/*.c)
OBJ := $(SRC:.c=.o)
BIN := termmon

all: $(BIN)

$(BIN): $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ) $(LDLIBS)

%.o: %.c src/termmon.h
	$(CC) $(CFLAGS) -c -o $@ $<

clean:
	rm -f $(OBJ) $(BIN) tests/test_layout tests/test_collect

test: tests/test_layout tests/test_collect $(BIN)
	./tests/test_layout
	./tests/test_collect
	python3 tests/test_golden.py
	python3 tests/test_responsive_layout.py
	python3 tests/test_mem_stacking.py
	python3 tests/test_pty_layout.py
	python3 tests/test_pty_layout.py --bin ./$(BIN)

tests/test_layout: tests/test_layout.c src/layout.o
	$(CC) $(CFLAGS) -Isrc -o $@ tests/test_layout.c src/layout.o -lm

tests/test_collect: tests/test_collect.c src/collect.c src/termmon.h
	$(CC) $(CFLAGS) -Isrc -o $@ tests/test_collect.c $(LDLIBS)

install: $(BIN)
	install -d $(HOME)/.local/bin
	install -m 755 $(BIN) $(HOME)/.local/bin/termmon

uninstall:
	rm -f $(HOME)/.local/bin/termmon

.PHONY: all clean test install uninstall
