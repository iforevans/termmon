#!/usr/bin/env python3
"""Byte-level golden comparison of the C port against the Python oracle.

Both apps render the SAME frozen dataset (the C build reads a TERMMON_FIXTURE
file; the Python app gets the identical dict injected by test_pty_layout's
FAKE_SETUP). Screens are captured through a real PTY via pyte with the
stream stopped at a frame boundary, then compared row-for-row with only
the clock masked. This is the Phase 3 acceptance gate for the layout port.

Usage:
    python3 tests/test_golden.py             # all sizes
    python3 tests/test_golden.py --show 80   # print both screens at 80 cols
"""
import os
import re
import sys
import time
import itertools
import pty
import select
import struct
import fcntl
import termios
import tempfile
from collections import Counter

import pyte

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_pty_layout as H  # noqa: E402

REPO = H.REPO
CBIN = os.path.join(REPO, 'termmon')

# Exactly the FAKE_SETUP values, in the C fixture (pipe/SYS) format.
FIXTURE = """\
SYS total_mem_gb 15.4
SYS used_mem_gb 12.5
SYS cache_mem_gb 2.4
SYS free_mem_gb 0.5
SYS avail_mem_gb 2.9
SYS mem_percent 81.2
SYS swap_total_mb 4400.0
SYS swap_used_mb 2750.0
SYS swap_percent 62.5
SYS cpu_usage 23.4
SYS cpu_temp 46.0
CORE 0 0
CORE 1 7
CORE 2 14
CORE 3 21
CORE 4 28
CORE 5 35
CORE 6 42
CORE 7 49
CORE 8 56
CORE 9 63
CORE 10 70
CORE 11 77
CORE 12 84
CORE 13 91
CORE 14 98
CORE 15 5
GPU 0|NVIDIA RTX A6000|49152.0|43800.0|5352.0|80.0|59.0|110.0
PROC 54321|iforevan|39506.0|7768.0|12.0|llama-server --host 127.0.0.1 --port 8080 -c 163840 -ngl 99 -m /home/iforevans/models/unsloth/Qwen3.6-27B-UD-Q8_K_XL.gguf -ctk q8_0 -ctv turbo4 --cache-ram 4096
"""

CLOCK = re.compile(r'\d{2}:\d{2}(?::\d{1,2})?')
# The Python oracle is FROZEN at v1.27.0 while the C port keeps releasing,
# so the title's version number legitimately lags; blank it like the clock
# to keep the harness a pure layout comparison.
VERSION = re.compile(r'(?<=termmon )\d+\.\d+\.\d+')


def _mask(line):
    line = CLOCK.sub(lambda m: ' ' * len(m.group()), line)
    return VERSION.sub(lambda m: ' ' * len(m.group()), line)


def _fixture_path():
    path = os.path.join(tempfile.gettempdir(), 'termmon_golden_fixture.txt')
    with open(path, 'w') as fh:
        fh.write(FIXTURE)
    return path


def drain_to_boundary(fd, max_seconds=3.0, gap=0.2, min_seconds=1.0):
    """Read until output pauses at a frame boundary, so the stream never
    ends mid-refresh (which would feed pyte truncated escape sequences)."""
    buf = b''
    t0 = time.time()
    while time.time() - t0 < max_seconds:
        r, _, _ = select.select([fd], [], [], gap)
        if not r:
            if time.time() - t0 >= min_seconds:
                return buf
            continue
        try:
            data = os.read(fd, 65536)
        except OSError:
            return buf
        if not data:
            return buf
        buf += data
    return buf


def _finish(pid, fd, data):
    try:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
    except OSError:
        pass
    os.close(fd)
    return data


def render_py(cols, rows, key=None, first_wait=1.2, args=()):
    script = H._child_script_path()
    pid, fd = pty.fork()
    if pid == 0:
        os.environ['TERM'] = 'xterm-256color'
        os.environ['LANG'] = 'en_US.UTF-8'
        os.execv(sys.executable, [sys.executable, script, *args])
        os._exit(1)
    H.set_size(fd, cols, rows)
    data = drain_to_boundary(fd, max_seconds=first_wait + 0.6,
                             min_seconds=first_wait)
    if key:
        os.write(fd, key)
        data += drain_to_boundary(fd, max_seconds=2.0, min_seconds=0.5)
    return _finish(pid, fd, data)


def render_c(cols, rows, key=None, first_wait=1.2, args=(), fixture=None):
    fixture = fixture if fixture is not None else _fixture_path()
    pid, fd = pty.fork()
    if pid == 0:
        os.environ['TERM'] = 'xterm-256color'
        os.environ['LANG'] = 'en_US.UTF-8'
        os.environ['TERMMON_FIXTURE'] = fixture
        os.execv(CBIN, [CBIN, *args])
        os._exit(1)
    H.set_size(fd, cols, rows)
    data = drain_to_boundary(fd, max_seconds=first_wait + 0.6,
                             min_seconds=first_wait)
    if key:
        os.write(fd, key)
        data += drain_to_boundary(fd, max_seconds=2.0, min_seconds=0.5)
    return _finish(pid, fd, data)


def screen_of(data, cols, rows):
    screen = pyte.Screen(cols, rows)
    stream = pyte.Stream(screen)
    stream.feed(data.decode('utf-8', errors='replace'))
    return [_mask(line) for line in screen.display]


def _cpu_box_span(lines):
    """(title row, footer row) of the CPU box, or (None, None)."""
    top = None
    for y, ln in enumerate(lines):
        if top is None and '│ CPU:' in ln and ('Cores' in ln or 'Usage' in ln):
            top = y
        elif top is not None and '└' in ln:
            return top, y
    return top, None


def test_cpu_grid_invariant():
    """The C renderer never paints a micro percentage wall: every row
    inside the CPU box that shows core data must carry a core label (a
    token like '0:' or 'Core 0:') or be the single summary bar row."""
    bad = {}
    for cols, rows in SIZES:
        lines = screen_of(render_c(cols, rows), cols, rows)
        top, bot = _cpu_box_span(lines)
        if top is None or bot is None:
            bad[(cols, rows)] = ['CPU box not found']
            continue
        for y in range(top + 1, bot):
            ln = lines[y]
            body = ln.strip()
            if not body or set(body) <= set('│─ '):
                continue
            if re.search(r'\bCPU\d+:', ln):
                bad.setdefault((cols, rows), []).append((y, ln))
                continue
            if 'CPU:' in ln:  # single overall summary bar row
                continue
            if not re.search(r'(Core\s*)?\d+:', ln):
                bad.setdefault((cols, rows), []).append((y, ln))
    assert not bad, "micro grid rows leaked into C output: " + repr(bad)


# The reported-machine profile: 2x Xeon (80 threads, sockets split in
# halves), 2 GPUs, and -- the detail that flipped v1.29.0's CPU box to the
# socket summary on a real 158x38 SSH session -- THREE gpu processes, whose
# reserve (proc_min 8 -> 10) costs the grid exactly the rows it needed.
FX80_FIXTURE_HDR = """\
SYS total_mem_gb 62.8
SYS used_mem_gb 41.2
SYS cache_mem_gb 8.4
SYS free_mem_gb 13.2
SYS avail_mem_gb 21.6
SYS mem_percent 65.6
SYS swap_total_mb 8192.0
SYS swap_used_mb 1024.0
SYS swap_percent 12.5
SYS cpu_usage 23.4
SYS cpu_temp 52.0
"""


def _fx80_fixture_path():
    path = os.path.join(tempfile.gettempdir(), 'termmon_fx80_fixture.txt')
    with open(path, 'w') as fh:
        fh.write(FX80_FIXTURE_HDR)
        for i in range(80):
            fh.write(f"CORE {i} {(i * 7) % 100}\n")
            fh.write(f"PKG {i} {0 if i < 40 else 1}\n")
        fh.write("GPU 0|NVIDIA RTX A6000|49152.0|43800.0|5352.0|80.0|59.0|110.0\n")
        fh.write("GPU 1|NVIDIA RTX A6000|49152.0|20800.0|28352.0|45.0|61.0|110.0\n")
        for pid in (54321, 54322, 54323):
            fh.write(f"PROC {pid}|iforevan|39506.0|7768.0|12.0|"
                     "llama-server --host 127.0.0.1 --port 8080\n")
    return path


def test_fx80_grid_no_summary_collapse():
    """v1.29.1 regression (user report, 158x38 mac ssh): 80 cores / 3 gpu
    procs used to degrade to the CPU0/CPU1 socket-summary line. The box
    must render the per-core grid instead — every core 0..79 labeled
    exactly once, no socket-summary row — at the reported size and at the
    narrower widths the slim rung now covers."""
    fixture = _fx80_fixture_path()
    bad = {}
    for cols, rows in ((158, 38), (132, 38), (120, 38)):
        lines = screen_of(render_c(cols, rows, fixture=fixture), cols, rows)
        top, bot = _cpu_box_span(lines)
        if top is None:
            bad[(cols, rows)] = ['CPU box not found']
            continue
        body = lines[top + 1:bot]
        if any('CPU0:' in ln for ln in body):
            bad[(cols, rows)] = ['socket summary fallback rendered'] + body
            continue
        seen = Counter()
        for ln in body:
            for m in re.finditer(r'(?<![A-Za-z])(\d+):', ln):
                seen[int(m.group(1))] += 1
        expected = Counter(range(80))
        if seen != expected:
            missing = sorted(set(range(80)) - set(seen))
            duplicates = {k: v for k, v in seen.items() if v != 1}
            extra = sorted(set(seen) - set(range(80)))
            bad[(cols, rows)] = [
                f'core labels mismatch: missing={missing}, '
                f'duplicates/extra={duplicates}, extra={extra}'
            ]
    assert not bad, f"grid collapse: {bad!r}"


# The only permitted C/Python difference is the short-size CPU body: the
# frozen Python oracle draws two micro-grid rows, while C draws one overall
# summary row.  These are complete rows from the frozen fixture, including
# spacing, so an unrelated CPU-box change cannot hide in the exemption.
CPU_DIVERGENCE_BODIES = {
    (60, 28): (
        [' │   0%    14%    28%    42%    56%    70%    84%    98%  │ ',
         ' │   7%    21%    35%    49%    63%    77%    91%     5%  │ '],
        [' │ CPU: ████░░░░░░░░░░░░░░░░  23.4%                       │ '],
    ),
    (50, 26): (
        [' │  0%  14%   28%   42%   56%   70%   84%   98% │ ',
         ' │  7%  21%   35%   49%   63%   77%   91%    5% │ '],
        [' │ CPU: ████░░░░░░░░░░░░░░░░  23.4%             │ '],
    ),
}


def compare_lines(cols, rows, py_lines, c_lines):
    """Compare two rendered screens; kept pure so negative cases are testable."""
    diffs = []
    pt, pb = _cpu_box_span(py_lines)
    ct, cb = _cpu_box_span(c_lines)

    if pt is None or pb is None or ct is None or cb is None:
        diffs.append((-1, 'CPU box spans present',
                      f'py={(pt, pb)} c={(ct, cb)}'))
    if not py_lines[-1].strip() or not c_lines[-1].strip():
        diffs.append((-1, 'application footer present',
                      f'py={py_lines[-1]!r} c={c_lines[-1]!r}'))

    if not diffs and py_lines == c_lines:
        pass
    elif not diffs and (cols, rows) not in CPU_DIVERGENCE_BODIES:
        for y, (a, b) in enumerate(itertools.zip_longest(
                py_lines, c_lines, fillvalue='')):
            if a != b:
                diffs.append((y, a, b))
    elif not diffs:
        # The C summary is exactly one row shorter.  Everything outside the
        # body must match, including the title, rule, CPU footer, and all
        # subsequent rows.  The only suffix normalization is the one known
        # blank row before the application footer in C.
        expected_py, expected_c = CPU_DIVERGENCE_BODIES[(cols, rows)]
        if pt != ct or pb != cb + 1:
            diffs.append((-1, 'documented CPU box geometry',
                          f'py={(pt, pb)} c={(ct, cb)}'))
        else:
            for y in range(pt):
                if py_lines[y] != c_lines[y]:
                    diffs.append((y, py_lines[y], c_lines[y]))
            for y in (pt, pt + 1):
                if py_lines[y] != c_lines[y]:
                    diffs.append((y, py_lines[y], c_lines[y]))
            if py_lines[pb] != c_lines[cb]:
                diffs.append((pb, py_lines[pb], c_lines[cb]))
            if py_lines[pt + 2:pb] != expected_py or \
                    c_lines[ct + 2:cb] != expected_c:
                diffs.append((-1, 'exact documented CPU body difference',
                              f'py={py_lines[pt + 2:pb]!r} '
                              f'c={c_lines[ct + 2:cb]!r}'))

            psuf = py_lines[pb + 1:]
            csuf = c_lines[cb + 1:]
            suffix_ok = (
                len(csuf) == len(psuf) + 1 and len(csuf) >= 2 and
                not csuf[-2].strip() and
                psuf[-1] == csuf[-1] and
                psuf == csuf[:-2] + csuf[-1:]
            )
            if not suffix_ok:
                diffs.append((-1, 'suffix except one footer slack row', ''))

    return diffs


def compare(cols, rows, show=False):
    py_lines = screen_of(render_py(cols, rows), cols, rows)
    c_lines = screen_of(render_c(cols, rows), cols, rows)
    diffs = compare_lines(cols, rows, py_lines, c_lines)
    if show:
        print(f"--- {cols}x{rows} ---")
        for y in range(rows):
            if py_lines[y].strip() or c_lines[y].strip():
                print(f"{y:2d} P|{py_lines[y]}|")
                print(f"   C|{c_lines[y]}|")
    return diffs


def _synthetic_divergence(cols, rows):
    """Build the exact allowed divergence without spawning either app."""
    expected_py, expected_c = CPU_DIVERGENCE_BODIES[(cols, rows)]
    py_lines = [''] * rows
    c_lines = [''] * rows
    top = 2
    py_bottom = top + 4
    c_bottom = py_bottom - 1
    for y in range(top):
        py_lines[y] = c_lines[y] = f'prefix {y}'
    title = ' │ CPU: Usage'
    rule = ' │────'
    footer = ' └────┘'
    py_lines[top] = c_lines[top] = title
    py_lines[top + 1] = c_lines[top + 1] = rule
    py_lines[top + 2:py_bottom] = expected_py
    c_lines[top + 2:c_bottom] = expected_c
    py_lines[py_bottom] = c_lines[c_bottom] = footer
    suffix = [f'suffix {y}' for y in range(rows - py_bottom - 1)]
    suffix[-1] = 'application footer'
    py_lines[py_bottom + 1:] = suffix
    c_lines[c_bottom + 1:] = suffix[:-1] + [''] + [suffix[-1]]
    return py_lines, c_lines


def test_comparator_guards():
    for cols, rows in CPU_DIVERGENCE_BODIES:
        py_lines, c_lines = _synthetic_divergence(cols, rows)
        assert compare_lines(cols, rows, py_lines, c_lines) == []
        assert compare_lines(cols, rows, py_lines, py_lines) == []

        # Missing CPU-box or application-footer spans must never be exempted.
        missing_cpu = py_lines.copy()
        missing_cpu[py_lines.index(' └────┘')] = 'missing CPU footer'
        assert compare_lines(cols, rows, missing_cpu, c_lines)
        missing_footer = c_lines.copy()
        missing_footer[-1] = ''
        assert compare_lines(cols, rows, py_lines, missing_footer)

        # The one permitted blank suffix row and every other suffix row are
        # pinned; changing either must fail rather than normalize away.
        changed_slack = c_lines.copy()
        changed_slack[-2] = 'not blank'
        assert compare_lines(cols, rows, py_lines, changed_slack)
        changed_suffix = c_lines.copy()
        changed_suffix[-3] = 'changed suffix'
        assert compare_lines(cols, rows, py_lines, changed_suffix)

        # The exception is size-specific: the same screens at another size
        # must go through the ordinary row-by-row comparison.
        assert compare_lines(cols + 1, rows, py_lines, c_lines)


SIZES = [(120, 44), (100, 34), (80, 30), (70, 30), (60, 28),
         (50, 26), (40, 26), (34, 24), (28, 20)]


def test_golden_matches_python():
    bad = {}
    for cols, rows in SIZES:
        diffs = compare(cols, rows)
        if diffs:
            bad[(cols, rows)] = diffs
    assert not bad, f"{len(bad)} size(s) differ: " + ", ".join(
        f"{c}x{r} ({len(d)} rows)" for c, r, d in bad.items())


POPUP_SIZES = [(100, 34), (80, 30), (40, 26), (30, 12), (26, 8)]


def compare_popup(cols, rows):
    py_lines = screen_of(render_py(cols, rows, key=b'h'), cols, rows)
    c_lines = screen_of(render_c(cols, rows, key=b'h'), cols, rows)
    diffs = [(y, a, b) for y, (a, b) in enumerate(zip(py_lines, c_lines))
             if a != b]
    if not any('KEYBINDINGS' in line for line in c_lines):
        diffs.append((-1, 'KEYBINDINGS popup present', 'popup missing'))
    return diffs


def test_help_popup_matches():
    bad = {}
    for cols, rows in POPUP_SIZES:
        diffs = compare_popup(cols, rows)
        if diffs:
            bad[(cols, rows)] = diffs
    assert not bad, f"popup differs at: " + ", ".join(
        f"{c}x{r} ({len(d)} rows)" for c, r, d in bad.items())


# Configurable refresh cadence: identical footer text in both impls.
INTERVAL_CASES = [
    (['-i', '3'], 'Refresh: 3s'),
    (['--interval', '3'], 'Refresh: 3s'),
    (['--interval=3'], 'Refresh: 3s'),
    (['-i', '2.5'], 'Refresh: 2.5s'),
    (['-i', '60'], 'Refresh: 60s'),     # max
    (['-i', '0.1'], 'Refresh: 0.5s'),   # clamped up to MIN
    (['-i', '999'], 'Refresh: 60s'),    # clamped down to MAX
]


def test_refresh_interval_footer():
    bad = {}
    for argv, expect in INTERVAL_CASES:
        py_lines = screen_of(render_c(80, 30, args=argv), 80, 30)
        # C is the implementation under test; assert its footer matches the
        # expected text, then assert Python renders the same for these argv.
        footer = next((ln for ln in py_lines if 'Refresh:' in ln), '<none>')
        if expect not in footer:
            bad[tuple(argv)] = f"C footer {footer.strip()!r} lacks {expect!r}"
            continue
        py_lines = screen_of(render_py(80, 30, args=argv), 80, 30)
        py_footer = next((ln for ln in py_lines if 'Refresh:' in ln), '<none>')
        if expect not in py_footer:
            bad[tuple(argv)] = f"py footer {py_footer.strip()!r} lacks {expect!r}"
    assert not bad, "interval footer mismatch: " + "; ".join(
        f"{k}: {v}" for k, v in bad.items())


def _footer_after_cycles(render, cols, rows, times):
    pid, fd = (pty.fork())
    if pid == 0:
        os.environ['TERM'] = 'xterm-256color'
        os.environ['LANG'] = 'en_US.UTF-8'
        script = H._child_script_path()
        if render == 'c':
            os.environ['TERMMON_FIXTURE'] = _fixture_path()
            os.execv(CBIN, [CBIN])
        else:
            os.execv(sys.executable, [sys.executable, script])
        os._exit(1)
    H.set_size(fd, cols, rows)
    data = drain_to_boundary(fd, max_seconds=1.8, min_seconds=1.2)
    for _ in range(times):
        os.write(fd, b'r')
        time.sleep(0.15)
    data += drain_to_boundary(fd, max_seconds=2.0, min_seconds=0.5)
    _finish(pid, fd, data)
    lines = screen_of(data, cols, rows)
    return next((ln for ln in lines if 'Refresh:' in ln), '<none>').strip()


def test_refresh_cycle_key():
    # Ladder is 0.5->1->2->5->10->30->60->(wrap). Start is default 1s
    # (index 1), so after `times` presses the index is (1 + times) % 7.
    ladder = ['0.5', '1', '2', '5', '10', '30', '60']
    bad = {}
    for times in (1, 2, 3, 6, 7):   # 7 presses: full loop back to 1s
        expect = f"Refresh: {ladder[(1 + times) % 7]}s"
        c = _footer_after_cycles('c', 80, 30, times)
        p = _footer_after_cycles('p', 80, 30, times)
        if expect not in c or expect not in p:
            bad[times] = f"want {expect!r}: C|{c}| P|{p}|"
    assert not bad, "r-cycle mismatch: " + "; ".join(
        f"{k}: {v}" for k, v in bad.items())


def test_invalid_interval_rejected():
    import subprocess
    for argv in (['-i'], ['-i', 'x'], ['-i', 'abc'], ['--interval='], ['--bogus']):
        r = subprocess.run([CBIN, *argv], capture_output=True, timeout=5)
        assert r.returncode != 0, f"C {argv} should fail, got rc=0"
        r = subprocess.run([sys.executable, os.path.join(REPO, 'termmon.py'),
                            *argv], capture_output=True, timeout=5,
                           env={**os.environ, 'TERM': 'dumb'})
        assert r.returncode != 0, f"py {argv} should fail, got rc=0"


def main():
    if '--show' in sys.argv:
        w = int(sys.argv[sys.argv.index('--show') + 1])
        diffs = compare(w, 34, show=True)
        print("IDENTICAL" if not diffs else f"{len(diffs)} DIFF ROWS")
        for y, a, b in diffs[:8]:
            print(f"{y:2d} P|{a}|\n   C|{b}|")
        return 0 if not diffs else 1

    print("=" * 66)
    print("GOLDEN: C port vs Python oracle (identical frozen data)")
    print("=" * 66)
    failures = 0
    try:
        test_cpu_grid_invariant()
        print("  C CPU-grid invariant (no micro walls): ok\n")
    except AssertionError as e:
        print(f"  C CPU-grid invariant: FAIL\n    {e}\n")
        failures += 1
    try:
        test_fx80_grid_no_summary_collapse()
        print("  C fx80 80-core grid (no summary collapse): ok\n")
    except AssertionError as e:
        print(f"  C fx80 80-core grid: FAIL\n    {e}\n")
        failures += 1
    for test in (test_comparator_guards, test_invalid_interval_rejected):
        try:
            test()
            print(f"  {test.__name__}: ok\n")
        except AssertionError as e:
            print(f"  {test.__name__}: FAIL\n    {e}\n")
            failures += 1
    for cols, rows in SIZES:
        diffs = compare(cols, rows)
        status = "identical" if not diffs else f"FAIL ({len(diffs)} rows)"
        print(f"  {cols:>3}x{rows:<3} : {status}")
        for y, a, b in diffs[:3]:
            print(f"      row {y} py|{a}|")
            print(f"           c|{b}|")
        failures += len(diffs)
    print("\n  help popup ('h' pressed):")
    for cols, rows in POPUP_SIZES:
        diffs = compare_popup(cols, rows)
        status = "identical" if not diffs else f"FAIL ({len(diffs)} rows)"
        print(f"  {cols:>3}x{rows:<3} : {status}")
        for y, a, b in diffs[:3]:
            print(f"      row {y} py|{a}|")
            print(f"           c|{b}|")
        failures += len(diffs)
    print("\n  refresh interval footer (C vs Python):")
    for argv, expect in INTERVAL_CASES:
        c_footer = next((ln for ln in screen_of(render_c(80, 30, args=argv),
                                                80, 30)
                         if 'Refresh:' in ln), '<none>').strip()
        p_footer = next((ln for ln in screen_of(render_py(80, 30, args=argv),
                                                80, 30)
                         if 'Refresh:' in ln), '<none>').strip()
        ok = expect in c_footer and expect in p_footer and c_footer == p_footer
        print(f"  {' '.join(argv):<22} : {'ok' if ok else 'FAIL'} "
              f"({expect}) C|{c_footer}| P|{p_footer}|")
        if not ok:
            failures += 1
    print("\n  r-key cadence cycle (C vs Python, from default 1s):")
    for times, expect in ((1, 'Refresh: 2s'), (2, 'Refresh: 5s'),
                          (6, 'Refresh: 0.5s'), (7, 'Refresh: 1s')):
        c = _footer_after_cycles('c', 80, 30, times)
        p = _footer_after_cycles('p', 80, 30, times)
        ok = expect in c and expect in p and c == p
        print(f"  r x{times:<3}              : {'ok' if ok else 'FAIL'} "
              f"({expect}) C|{c}| P|{p}|")
        if not ok:
            failures += 1
    print("=" * 66)
    print("GOLDEN MATCH" if failures == 0 else f"{failures} DIFF ROWS")
    return 0 if failures == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
