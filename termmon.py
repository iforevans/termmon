#!/usr/bin/env python3
"""
termmon - Terminal System Monitor
==================================

.. deprecated:: 1.27.0
    This Python implementation is FROZEN as of v1.27.0 (2026-12-01). All
    further development happens exclusively on the C port under ``src/``.
    This file is kept as the reference oracle for the golden-screen parity
    tests (tests/test_golden.py, tests/test_pty_layout.py); do not add
    features or layout changes here — implement them in C only.

A unified terminal-based system monitor combining `htop` (system RAM/CPU)
and GPU monitoring (nvidia-smi on Linux / powermetrics on macOS) into a
single dashboard.

Originally created to solve the problem of monitoring CPU/system RAM/swap
and GPU/VRAM usage from one window while testing local AI models on an
RTX 3090/24GB, now running on RTX A6000/48GB.

Features:
    - System memory monitoring: stacked Used/Cache/Free RAM bar (GB) + swap
    - Overall and per-core CPU utilization
    - CPU temperature (°C)
    - NVIDIA GPU monitoring on Linux (VRAM, utilization, temperature, power)
    - Apple Silicon GPU monitoring on macOS (utilization, power, UMA)
    - GPU process tracking (top 5 processes by memory usage)
    - Color-coded progress bars
    - Auto-refresh every second (configurable via -i/--interval, cycled with r)
    - Cross-platform (Linux + macOS)
    - Instant scroll response via non-blocking stats updates

Usage:
    termmon [-i|--interval SECONDS]

Keybindings:
    q - Quit
    r - Cycle refresh rate (0.5/1/2/5/10/30/60s)
    h - Show help
    ←/→ - Scroll GPU process command column

Author:
    Ifor Evans (@iforevans)
    Pair programmed with OpenClaw Agent Sparky ⚡

License:
    MIT
"""

import curses
import concurrent.futures
import fcntl
import io
import json
import os
import platform
import signal
import shutil
import struct
import subprocess
import sys
import termios
import threading
from datetime import datetime
import logging
import time
from typing import Dict, List, Tuple, Any, Optional

logger = logging.getLogger(__name__)

try:
    import psutil
except ImportError:
    print("Error: psutil is required. Install with: pip3 install psutil", file=sys.stderr)
    sys.exit(1)

# Platform detection (set once at import time)
_SYSTEM = platform.system()  # 'Linux' or 'Darwin'
_IS_MACOS = _SYSTEM == "Darwin"
_IS_LINUX = _SYSTEM == "Linux"

__version__ = "1.27.0"
__author__ = "Ifor Evans"


# Layout configuration
BAR_WIDTH = 20         # Maximum width of progress bars
MIN_BAR_WIDTH = 5      # Bars never shrink below this before layout switches mode
MAX_BOX_WIDTH = 120    # Cap so the dashboard stays readable on ultra-wide terminals
MIN_BOX_WIDTH = 24     # Below this the terminal is too small to render anything useful
REFRESH_INTERVAL = 1   # Seconds between auto-refreshes
REFRESH_INTERVAL_MIN = 0.5
REFRESH_INTERVAL_MAX = 60.0
MAX_CORE_COLS = 24     # Never pack per-core rows into more columns than this


def apply_interval_args(argv: list) -> None:
    """Parse -i/--interval SECONDS from argv and set REFRESH_INTERVAL (clamped).

    Mirrors the C port's parse_args(): -i VALUE, --interval VALUE,
    --interval=VALUE; clamped to [0.5, 60]; integer-valued input displays
    without a decimal part.
    """
    global REFRESH_INTERVAL
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ('-i', '--interval'):
            if i + 1 >= len(argv):
                raise SystemExit(f"error: {a} requires a value")
            val = argv[i + 1]
            i += 2
        elif a.startswith('--interval='):
            val = a[len('--interval='):]
            i += 1
        else:
            raise SystemExit(f"error: unknown argument {a!r}")
        try:
            v = float(val)
        except ValueError:
            raise SystemExit(f"error: invalid interval {val!r}")
        v = min(max(v, REFRESH_INTERVAL_MIN), REFRESH_INTERVAL_MAX)
        REFRESH_INTERVAL = int(v) if v.is_integer() else v


REFRESH_LADDER = [0.5, 1, 2, 5, 10, 30, 60]


def next_refresh_interval(cur) -> float:
    """Next preset cadence strictly above cur, wrapping to the lowest
    preset (0.5s). Mirrors the C next_refresh_interval() used by the r key."""
    for v in REFRESH_LADDER:
        if v > cur:
            return v
    return REFRESH_LADDER[0]


def advance_refresh_interval() -> float:
    """Advance the live cadence one preset and return it (r key)."""
    global REFRESH_INTERVAL
    REFRESH_INTERVAL = next_refresh_interval(REFRESH_INTERVAL)
    return REFRESH_INTERVAL

# Responsive breakpoints (box width in columns). Derived from measured format
# string lengths — see _draw_*_section for the per-section overhead arithmetic.
GPU_TWO_COL_MIN = 84   # Util + VRAM side by side

# Color pair IDs
COLOR_TITLE = 1         # White - title and footer
COLOR_MEMORY = 2        # Green - RAM usage bar ("Used" segment of the stack)
COLOR_SWAP = 3          # Yellow - swap usage bar
COLOR_CPU = 4           # Cyan - CPU usage bar
COLOR_VRAM = 5          # Magenta - VRAM usage bar
COLOR_POPUP = 6         # White on blue - help popup
COLOR_MEM_CACHE = 7     # Cyan - "Cache" segment of the stacked RAM bar
COLOR_MEM_FREE = 8      # White - "Free" segment of the stacked RAM bar

# NVIDIA GPU query fields (must match nvidia-smi output order)
GPU_QUERY_FIELDS = "index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw"
# GPU compute apps: pid, process_name, used_gpu_memory (limited fields available)
GPU_COMPUTE_QUERY = "pid,process_name,used_gpu_memory"

# Maximum GPU processes to display
MAX_GPU_PROCS = 5


GPU_MINI_BAR = 10  # blocks in the compact per-GPU inline bars


def bar_filled(percent: float, width: int) -> int:
    """Filled-block count for a bar; mirrors the C bar_filled()."""
    pct = min(max(percent, 0.0), 100.0)
    filled = int(pct / 100.0 * width) if pct > 0 else 0
    if pct > 0 and filled < 1:
        filled = 1
    return min(filled, width)


def mini_bar(percent: float, width: int = GPU_MINI_BAR) -> str:
    """Inline percentage bar ("████░░░░░░"); mirrors the C compact GPU rows."""
    f = bar_filled(percent, width)
    return "█" * f + "░" * (width - f)


def cpu_core_columns(content_width: int, label_width: int, pct_len: int,
                     gap_width: int, core_count: int, avail_rows: int) -> int:
    """Column count for the per-core grid. The grid splits cores column-major
    (column c holds cores [c*rows, (c+1)*rows)), so any row the height budget
    clips hides one tail slice per column — on a 2-socket box (80 threads,
    3 columns, ~17 rows) that silently dropped cores 17-26, 44-53, 71-79.
    So: start from what the width allows (2 columns if they fit), then add
    columns while the rows do not fit the height budget and the width still
    fits another cell. First pass keeps the normal cell (full "Core 79:"
    label + a usable bar + percentage); if the rows still do not fit, four
    slimmer passes follow, matching the degrade stages core_cell applies to
    tight cells: bare "79:" label (4) with the decimal percentage, then an
    integer percentage (" 13%", 5), then a bare "79:" label + bar with the
    percentage dropped entirely, and — only as a last resort — a micro cell
    that is just the integer percentage ("23%", 3: no label, no bar) so a
    wide-but-short terminal can still pack every core into a couple of rows.
    If even that cannot reach avail_rows the width simply caps the columns and
    the last row(s) clip; only the final cores are hidden, never middle
    slices. Mirrors the C cpu_core_columns() in layout.c.
    """
    full_cell = label_width + MIN_BAR_WIDTH + pct_len
    slim_label = min(label_width, 4)
    slim_cell = slim_label + MIN_BAR_WIDTH + pct_len
    int_cell = slim_label + MIN_BAR_WIDTH + 5  # " %3.0f%%" => 5
    bar_cell = slim_label + MIN_BAR_WIDTH      # no percentage at all
    micro_cell = 3                             # bare "23%", no label/bar
    n_cols = 2 if content_width >= full_cell * 2 + gap_width else 1
    avail_rows = max(avail_rows, 1)
    for cell in (full_cell, slim_cell, int_cell, bar_cell, micro_cell):
        while (n_cols < MAX_CORE_COLS
               and (core_count + n_cols - 1) // n_cols > avail_rows
               and content_width >= cell * (n_cols + 1) + gap_width * n_cols):
            n_cols += 1
    return n_cols


class TermMon:
    """Terminal-based system monitor combining htop and nvidia-smi."""
    
    # Cached GPU process table fixed header (nvtop-style columns before Command)
    _GPU_PROCESS_FIXED_HEADER: str = (
        f"{'PID':<7} {'USER':<8} {'DEV':<3} {'TYPE':<4} "
        f"{'GPU':>5} {'GPU MEM':>8} {'CPU':>6} {'HOST MEM':>8} "
    )
    _GPU_PROCESS_FIXED_HEADER_LEN: int = len(_GPU_PROCESS_FIXED_HEADER)
    
    def __init__(self) -> None:
        """Initialize the TermMon application."""
        self.running: bool = True
        self.gpu_data: List[Dict[str, Any]] = []
        self.gpu_processes: List[Dict[str, Any]] = []
        self.system_data: Dict[str, Any] = {}
        self.core_count: int = self._get_core_count()
        self.phys_of, self.phys_count = self._get_phys_map(self.core_count)
        self._resized: bool = False  # SIGWINCH flag
        self.process_scroll_x: int = 0  # Horizontal scroll offset for nvtop-style process table
        self._stats_lock = threading.Lock()  # Protects gpu_data, gpu_processes, system_data
        self._stats_thread = None
        self._stats_update_event = threading.Event()  # Signal for background thread
        self._box_width: int = 80  # Computed per-frame in _draw_frame
        self._gpu_data_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=2, thread_name_prefix='termmon-gpu'
        )
    
    def _on_resize(self, signum: int, frame: Any) -> None:
        """Handle terminal resize (SIGWINCH)."""
        self._resized = True

    @staticmethod
    def _true_terminal_size() -> Optional[Tuple[int, int]]:
        """
        Ask the kernel for the real window size as (rows, cols).

        curses caches LINES/COLS at initscr() time, so stdscr.getmaxyx() still
        reports the OLD geometry immediately after SIGWINCH. Feeding that stale
        value back into resizeterm() is a no-op, which leaves the app drawing at
        the previous width — content then wraps around and overwrites itself.
        Querying TIOCGWINSZ directly avoids that trap.
        """
        for stream in (sys.stdout, sys.stdin, sys.stderr):
            try:
                packed = fcntl.ioctl(stream.fileno(), termios.TIOCGWINSZ, b'\0' * 8)
                rows, cols = struct.unpack('HHHH', packed)[:2]
                if rows > 0 and cols > 0:
                    return rows, cols
            except (OSError, ValueError, AttributeError, io.UnsupportedOperation):
                continue
        try:
            size = os.get_terminal_size()
            return size.lines, size.columns
        except OSError:
            return None

    def _apply_resize(self, stdscr) -> None:
        """
        Re-synchronise curses with the real terminal size after SIGWINCH.

        Order matters: get the true size from the kernel, tell curses about it,
        then clear so no stale cells from the larger geometry survive.
        """
        size = self._true_terminal_size()
        if size is not None:
            rows, cols = size
        else:
            rows, cols = stdscr.getmaxyx()

        try:
            curses.resizeterm(rows, cols)
        except (curses.error, AttributeError):
            try:
                curses.update_lines_cols()
            except (OSError, AttributeError):
                pass

        # Drop every stale cell — a shrink leaves characters from the old,
        # wider frame behind otherwise.
        try:
            stdscr.clear()
        except curses.error:
            pass

    def _sync_terminal_size(self, stdscr) -> None:
        """
        Re-synchronise curses with the kernel's window size if it changed.

        Mobile terminals (e.g. Termius on iPad) sometimes change the PTY
        geometry without delivering SIGWINCH to the app — toggling the
        on-screen keyboard, backgrounding/foregrounding, rotating — which
        leaves the app laying out for a stale, taller screen and the bottom
        rows get cut off. Polling TIOCGWINSZ every frame (one cheap ioctl)
        self-heals within one frame.
        """
        size = self._true_terminal_size()
        if size is None:
            return
        rows, cols = size
        cur_rows, cur_cols = stdscr.getmaxyx()
        if rows == cur_rows and cols == cur_cols:
            return
        self._apply_resize(stdscr)

    @staticmethod
    def _get_core_count() -> int:
        """Read CPU core count (cross-platform)."""
        return psutil.cpu_count() or 0

    @staticmethod
    def _get_phys_map(core_count: int) -> Tuple[Optional[list], int]:
        """Logical -> physical core map from sysfs thread_siblings_list.

        Returns (phys_of, phys_count); (None, 0) when the topology cannot
        be read (non-Linux), which disables the physical-core collapse.
        Mirrors the C collect_cpu_topology() in collect.c.
        """
        if core_count < 1 or not sys.platform.startswith('linux'):
            return None, 0
        try:
            phys_of = [None] * core_count
            group_of = {}
            for cpu in range(core_count):
                with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/"
                          f"thread_siblings_list") as fh:
                    spec = fh.read().strip()
                nums = []
                for part in spec.split(','):
                    if '-' in part:
                        a, b = part.split('-', 1)
                        nums.extend(range(int(a), int(b) + 1))
                    else:
                        nums.append(int(part))
                key = min(nums)
                if key not in group_of:
                    group_of[key] = len(group_of)
                phys_of[cpu] = group_of[key]
            return phys_of, len(group_of)
        except OSError:
            return None, 0

    @staticmethod
    def _get_cpu_temp() -> Optional[float]:
        """Read the CPU temperature in °C (best effort, cross-platform).

        Prefers the 'coretemp' sensor (the CPU package reading on Intel);
        falls back to the first sensor group psutil reports. Returns None
        when no temperature is available (most VMs, ARM Macs, etc.).
        """
        try:
            temps = psutil.sensors_temperatures()
        except Exception:
            return None
        if not temps:
            return None
        groups = ['coretemp', 'cpu_thermal', 'k10temp', 'zenpower']
        for group in groups:
            if group in temps:
                values = [t.current for t in temps[group] if t.current is not None and t.current > 0]
                if values:
                    return max(values)
        for sensors in temps.values():
            values = [t.current for t in sensors if t.current is not None and t.current > 0]
            if values:
                return max(values)
        return None

    # ------------------------------------------------------------------ #
    #  GPU backends — auto-detected at init, swappable for testing       #
    # ------------------------------------------------------------------ #

    @property
    def _gpu_backend(self) -> str:
        """Return 'nvidia', 'apple', or 'none' based on platform detection."""
        if not hasattr(self, '_cached_backend'):
            self._cached_backend = self._detect_gpu_backend()
        return self._cached_backend

    @staticmethod
    def _detect_gpu_backend() -> str:
        """Detect available GPU backend without sudo."""
        if _IS_LINUX:
            try:
                subprocess.run(
                    ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
                    capture_output=True, timeout=3
                )
                return 'nvidia'
            except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.SubprocessError):
                pass
        if _IS_MACOS:
            # Check for Apple Silicon GPU via sysctl
            try:
                result = subprocess.run(
                    ['sysctl', '-n', 'hw.gpu.model'],
                    capture_output=True, text=True, timeout=3
                )
                if result.returncode == 0 and result.stdout.strip():
                    return 'apple'
            except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.SubprocessError):
                pass
            # Fallback: check for Intel/AMD discrete GPUs via system_profiler
            try:
                result = subprocess.run(
                    ['system_profiler', 'SPDisplaysDataType', '-json'],
                    capture_output=True, text=True, timeout=5
                )
                if result.returncode == 0:
                    return 'apple'
            except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.SubprocessError):
                pass
        return 'none'

    # ---- NVIDIA backend (Linux) ----------------------------------------

    def get_gpu_stats(self) -> List[Dict[str, Any]]:
        """
        Read GPU statistics and return the gpu_data list.

        Never touches self.* — the caller publishes the result under
        _stats_lock, so the draw path only ever sees lock-protected swaps.

        Linux (NVIDIA): uses nvidia-smi for VRAM, utilization, temperature, power.
        macOS (Apple):  uses macmon (preferred), socpwrbud, or powermetrics + sysctl
        for GPU utilization and metadata. macmon reads IOReport counters directly
        without sudo; falls back through socpwrbud then powermetrics.
        Falls back gracefully if the backend is unavailable.
        """
        try:
            if self._gpu_backend == 'nvidia':
                return self._get_gpu_stats_nvidia()
            elif self._gpu_backend == 'apple':
                return self._get_gpu_stats_apple()
            return []
        except KeyboardInterrupt:
            raise
        except Exception:
            return []

    def _get_gpu_stats_nvidia(self) -> List[Dict[str, Any]]:
        """Read NVIDIA GPU statistics using nvidia-smi; returns the gpu list."""
        result = subprocess.run(
            [
                'nvidia-smi',
                f'--query-gpu={GPU_QUERY_FIELDS}',
                '--format=csv,noheader,nounits'
            ],
            capture_output=True, text=True, timeout=5
        )

        if result.returncode == 0:
            gpus = []
            for gpu in result.stdout.strip().split('\n'):
                if not gpu.strip():
                    continue
                # Split on comma — GPU names can contain commas, so parse
                # carefully: field 1 is always index (no comma), fields 3-8
                # are numeric (no commas). The name is everything between
                # field 1 and field 3.
                parts = gpu.split(',')
                if len(parts) < 8:
                    continue
                try:
                    idx = parts[0].strip()
                    # Last 6 fields are numeric: mem_total, mem_used, mem_free,
                    # gpu_util, temp, power
                    numeric = parts[-6:]
                    # Name is everything between idx and the first numeric field
                    name_parts = parts[1:len(parts) - 6]
                    name = ','.join(p.strip() for p in name_parts).strip()
                    gpus.append({
                        'idx': idx,
                        'name': name,
                        'mem_total': float(numeric[0].strip()),
                        'mem_used': float(numeric[1].strip()),
                        'mem_free': float(numeric[2].strip()),
                        'gpu_util': float(numeric[3].strip()),
                        'temp': float(numeric[4].strip()),
                        'power': float(numeric[5].strip()),
                        'gpu_cores': 0,
                        'is_uma': False,
                    })
                except (ValueError, IndexError):
                    pass
            return gpus
        else:
            return []

    def _get_gpu_stats_apple(self) -> List[Dict[str, Any]]:
        """
        Read Apple Silicon GPU statistics; returns the gpu list.

        Uses powermetrics for GPU active percentage and power draw
        (single call, best effort — requires entitlement on newer macOS;
        falls back to 0 if denied).

        Uses sysctl/system_profiler for GPU model name and core count.
        Unified Memory Architecture means there is no separate VRAM pool.
        """
        gpus = []

        # --- GPU model name and core count (cached one-shot) ---
        gpu_name, gpu_cores = self._apple_gpu_metadata

        # --- GPU utilization + power via single powermetrics call ---
        gpu_util, gpu_power = self._apple_gpu_util_and_power()

        # --- Temperature (best effort — usually not available without sudo) ---
        gpu_temp = 0.0  # Not available without sudo/IOKit entitlement

        gpus.append({
            'idx': '0',
            'name': gpu_name or 'Apple GPU',
            'mem_total': 0,     # UMA — no separate VRAM
            'mem_used': 0,
            'mem_free': 0,
            'gpu_util': gpu_util,
            'temp': gpu_temp,
            'power': gpu_power,
            # Extra fields for the draw layer
            'gpu_cores': gpu_cores,
            'is_uma': True,     # flag: Unified Memory Architecture
        })

        return gpus

    @property
    def _apple_gpu_metadata(self) -> Tuple[str, int]:
        """Get GPU model name and core count, cached (hardware doesn't change at runtime).

        Returns (model_name, core_count) by parsing system_profiler JSON once
        and caching the result. Replaces the separate _apple_gpu_model() and
        _apple_gpu_cores() static methods which each ran system_profiler.
        """
        if not hasattr(self, '_cached_apple_gpu_metadata'):
            self._cached_apple_gpu_metadata = self._detect_apple_gpu_metadata()
        return self._cached_apple_gpu_metadata

    @staticmethod
    def _detect_apple_gpu_metadata() -> Tuple[str, int]:
        """Query system_profiler for GPU model name and core count."""
        # Try sysctl for model name first (fast), then system_profiler for cores
        gpu_name = 'Apple GPU'
        gpu_cores = 0

        # Try sysctl -n hw.gpu.model for model name (fast, Apple Silicon)
        for key in ('hw.gpu.model', 'hw.model'):
            try:
                result = subprocess.run(
                    ['sysctl', '-n', key],
                    capture_output=True, text=True, timeout=3
                )
                if result.returncode == 0:
                    model = result.stdout.strip()
                    if key == 'hw.gpu.model' and model:
                        gpu_name = model
                        break
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass

        # Get model name + core count from system_profiler (single call)
        try:
            result = subprocess.run(
                ['system_profiler', 'SPDisplaysDataType', '-json'],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                data = json.loads(result.stdout)
                gpus = data.get('SPDisplaysDataType', [])
                if gpus:
                    gpu = gpus[0]
                    # Use system_profiler for model name if sysctl didn't find it
                    if gpu_name == 'Apple GPU':
                        gpu_name = gpu.get('spdisplays_chipset', 'Apple GPU') or 'Apple GPU'
                    # sppci_cores is the GPU core count on Apple Silicon
                    cores_str = gpu.get('sppci_cores')
                    if cores_str:
                        gpu_cores = int(cores_str)
        except (FileNotFoundError, subprocess.TimeoutExpired,
                json.JSONDecodeError, ValueError):
            pass

        return gpu_name, gpu_cores

    @staticmethod
    def _apple_gpu_util_and_power() -> Tuple[float, float]:
        """
        Get GPU active percentage and power draw.

        Multi-tier fallback (all non-sudo):
          1. macmon    — actively maintained, reads IOReport + SMC (no sudo, best data)
          2. socpwrbud — archived but functional IOReport reader (no sudo)
          3. powermetrics — Apple's built-in tool (requires sudo on macOS 13+)
          4. Returns (0, 0) if none succeed

        Each tier returns Optional[Tuple[float, float]] — None means the tool
        is unavailable, (0.0, 0.0) means it ran but the GPU was genuinely idle.
        This distinguishes "tool missing" from "GPU at 0% utilization".
        """
        for tier_fn in (
            TermMon._apple_gpu_util_macmon,
            TermMon._apple_gpu_util_socpwrbud,
            TermMon._apple_gpu_util_powermetrics,
        ):
            result = tier_fn()
            if result is not None:
                return result
        return 0.0, 0.0

    @staticmethod
    def _apple_gpu_util_macmon() -> Optional[Tuple[float, float]]:
        """
        Get GPU utilization from macmon (sudoless IOReport + SMC reader).

        macmon is an actively maintained Rust tool (1.6k stars) that reads
        GPU performance counters from IOReport without sudo. Available via:
          - Homebrew:  brew install vladkens/tap/macmon
          - Release:   https://github.com/vladkens/macmon/releases

        Returns None if macmon is unavailable, (gpu_util_pct, gpu_power_watts)
        if it ran (even if both values are 0.0 for a truly idle GPU).
        """
        try:
            # macmon pipe -s 1 gives one JSON line then exits
            result = subprocess.run(
                ['macmon', 'pipe', '-s', '1'],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0 and result.stdout.strip():
                data = json.loads(result.stdout.strip())
                gpu_util = 0.0
                gpu_power = 0.0

                # gpu_usage: [freq_mhz, percent_from_max]  — 0.0 to 1.0
                gpu_usage = data.get('gpu_usage')
                if gpu_usage and len(gpu_usage) >= 2:
                    gpu_util = gpu_usage[1] * 100  # convert fraction to percentage

                # gpu_power: Watts
                gpu_power = float(data.get('gpu_power', 0.0))

                return gpu_util, gpu_power
        except (FileNotFoundError, subprocess.TimeoutExpired, ValueError,
                json.JSONDecodeError, TypeError):
            pass
        return None

    @staticmethod
    def _apple_gpu_util_socpwrbud() -> Optional[Tuple[float, float]]:
        """
        Get GPU utilization from socpwrbud (sudoless IOReport reader).

        socpwrbud is a third-party tool that reads GPU performance counters
        directly from IOReport without requiring sudo. Archived but still
        functional on many Apple Silicon chips.

        Returns None if socpwrbud is unavailable, (gpu_util, 0.0) if it ran.
        Note: socpwrbud does not report power draw, so power is always 0.0
        when this tier succeeds.
        """
        try:
            result = subprocess.run(
                ['socpwrbud', '-i', '1000', '-s', '1', '-m', 'active,idle,freq,volts'],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                gpu_util = 0.0
                for line in result.stdout.split('\n'):
                    line = line.strip()
                    if 'Active residency' in line:
                        try:
                            val = line.split(':')[-1].strip().rstrip('%')
                            gpu_util = float(val)
                        except (ValueError, IndexError):
                            pass
                return gpu_util, 0.0
        except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
            pass
        return None

    @staticmethod
    def _apple_gpu_util_powermetrics() -> Optional[Tuple[float, float]]:
        """
        Get GPU utilization from powermetrics (Apple's built-in tool).

        Note: On macOS 13+ (Ventura and later), powermetrics requires sudo
        to access GPU power sampler data. Without sudo, it returns zeros.
        However, the tool itself runs successfully (returncode 0) — it
        just doesn't have permission to read the counters, so we return
        (0.0, 0.0) to indicate "ran but no data" rather than None.

        Returns None if powermetrics binary is unavailable,
        (gpu_util, gpu_power) if it ran.
        """
        try:
            result = subprocess.run(
                ['powermetrics', '--samplers', 'gpu_power', '-n', '1', '-i', '1000'],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                gpu_util = 0.0
                gpu_power = 0.0
                for line in result.stdout.split('\n'):
                    line = line.strip()
                    if 'GPU active percentage' in line:
                        parts = line.split(':')
                        if len(parts) >= 2:
                            val = parts[-1].strip().rstrip('%')
                            try:
                                gpu_util = float(val)
                            except ValueError:
                                pass
                    elif line.startswith('GPU power:'):
                        parts = line.split(':')
                        if len(parts) >= 2:
                            val = parts[-1].strip().split()[0]
                            try:
                                gpu_power = float(val)
                            except (ValueError, IndexError):
                                pass
                return gpu_util, gpu_power
        except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
            pass
        return None

    # ---- GPU processes ------------------------------------------------

    def get_gpu_processes(self) -> List[Dict[str, Any]]:
        """
        Read active GPU processes; returns the process list.

        Never touches self.* — the caller publishes the result under
        _stats_lock.

        Linux (NVIDIA): uses nvidia-smi --query-compute-apps, enriches with
        psutil for user, host memory, and command line.
        macOS (Apple): queries psutil for processes using GPU-accelerated
        frameworks (Metal/OpenCL) — best-effort via /proc-like process info.
        """
        try:
            if self._gpu_backend == 'nvidia':
                return self._get_gpu_processes_nvidia()
            elif self._gpu_backend == 'apple':
                return self._get_gpu_processes_apple()
            return []
        except KeyboardInterrupt:
            raise
        except Exception:
            return []

    @staticmethod
    def _seed_cpu_percent(pids: List[int]) -> None:
        """Seed cpu_percent for a set of PIDs so the next read returns real values.

        psutil.Process.cpu_percent(interval=None) returns 0.0 on the first call
        because it needs a baseline. We seed all candidate PIDs here so that
        the enrichment pass below gets meaningful CPU percentages.
        """
        for pid in pids:
            try:
                psutil.Process(pid).cpu_percent(interval=None)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

    def _get_gpu_processes_nvidia(self) -> List[Dict[str, Any]]:
        """Get NVIDIA GPU compute apps via nvidia-smi, enriched with psutil."""
        result = subprocess.run(
            [
                'nvidia-smi',
                f'--query-compute-apps={GPU_COMPUTE_QUERY}',
                '--format=csv,noheader,nounits'
            ],
            capture_output=True, text=True, timeout=5
        )

        if result.returncode == 0:
            processes = []
            pids: List[int] = []
            for line in result.stdout.strip().split('\n'):
                if not line.strip():
                    continue
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 3:
                    try:
                        pid = int(parts[0].strip())
                        pids.append(pid)
                    except (ValueError, IndexError):
                        pass

            # Seed cpu_percent so enrichment reads are accurate
            self._seed_cpu_percent(pids)

            for line in result.stdout.strip().split('\n'):
                if not line.strip():
                    continue
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 3:
                    try:
                        pid = int(parts[0].strip())
                        mem_used = float(parts[-1].strip())
                        process_name = ','.join(parts[1:-1]).strip()
                        enriched = self._enrich_process(pid, process_name, mem_used)
                        processes.append(enriched)
                    except (ValueError, IndexError):
                        pass

            processes.sort(key=lambda x: x['mem_used'], reverse=True)
            return processes[:MAX_GPU_PROCS]
        else:
            return []

    def _get_gpu_processes_apple(self) -> List[Dict[str, Any]]:
        """
        Get GPU-active processes on macOS; returns the process list.

        Uses psutil to find processes, then filters for those with GPU
        activity (best-effort). On macOS, there's no per-process GPU memory
        query without sudo. We show the top CPU-intensive processes as a
        proxy, since GPU-bound workloads also show CPU activity.

        Two-pass approach: first pass collects cheap metadata only, sorts,
        and picks top-N; second pass enriches those with cmdline() to avoid
        iterating all processes with expensive per-process calls.
        """
        processes = []
        try:
            # --- Pass 1: collect cheap metadata ---
            candidates = []
            for proc in psutil.process_iter(['pid', 'name', 'memory_info']):
                try:
                    info = proc.info
                    pid = info['pid']
                    if pid is None:
                        continue

                    mem_info = info.get('memory_info')
                    host_mem = (mem_info.rss / 1024 / 1024) if mem_info else 0.0

                    candidates.append({
                        'pid': pid,
                        'host_mem': host_mem,
                        'process_name': info.get('name', 'unknown') or 'unknown',
                    })
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue

            # Sort by host memory as proxy for GPU activity, take top-N
            candidates.sort(key=lambda x: x['host_mem'], reverse=True)
            top_n = candidates[:MAX_GPU_PROCS]

            # Seed cpu_percent for the top-N PIDs so enrichment reads are accurate
            self._seed_cpu_percent([c['pid'] for c in top_n])

            # --- Pass 2: enrich top-N with user + cmdline ---
            for c in top_n:
                pid = c['pid']
                username = 'unknown'
                cpu_pct = 0.0
                cmdline = ''
                try:
                    p = psutil.Process(pid)
                    try:
                        username = p.username()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                    try:
                        cpu_pct = p.cpu_percent(interval=None)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                    try:
                        cmdline = ' '.join(p.cmdline())
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                except psutil.NoSuchProcess:
                    pass

                processes.append({
                    'pid': pid,
                    'user': username,
                    'mem_used': 0.0,
                    'host_mem': c['host_mem'],
                    'cpu_pct': cpu_pct,
                    'process_name': c['process_name'],
                    'cmdline': cmdline,
                })

            return processes
        except Exception:
            return []

    @staticmethod
    def _enrich_process(pid: int, process_name: str, gpu_mem: float) -> Dict[str, Any]:
        """Enrich a GPU process with user, host memory, CPU %, and cmdline via psutil."""
        user = "unknown"
        host_mem = 0.0
        cpu_pct = 0.0
        cmdline = ""

        try:
            p = psutil.Process(pid)

            # User
            try:
                user = p.username().split('/')[-1]  # Handle 'domain\\user' on Windows
            except (psutil.AccessDenied, AttributeError):
                # Fallback: try pwd lookup on Linux
                try:
                    import pwd as _pwd
                    uid = p.uids().real
                    user = _pwd.getpwuid(uid).pw_name
                except (KeyError, psutil.NoSuchProcess):
                    pass

            # Host memory (RSS in MB)
            try:
                mem = p.memory_info()
                host_mem = mem.rss / 1024 / 1024
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                pass

            # CPU % — non-blocking; requires prior seeding call
            try:
                cpu_pct = p.cpu_percent(interval=None)
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                pass

            # Command line
            try:
                cmdline = ' '.join(p.cmdline())
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                pass

        except psutil.NoSuchProcess:
            pass

        return {
            'pid': pid,
            'user': user,
            'mem_used': gpu_mem,
            'host_mem': host_mem,
            'cpu_pct': cpu_pct,
            'process_name': process_name,
            'cmdline': cmdline,
        }
    
    def _stats_updater_thread(self) -> None:
        """Background thread that updates stats at regular intervals.

        Drives itself on a REFRESH_INTERVAL timer so stats stay fresh even
        when the main loop is blocked (e.g., help popup).  The event is an
        additional trigger for an immediate update (e.g., 'r' key).
        """
        last_update = time.monotonic()
        while self.running:
            # Wake on explicit signal OR after REFRESH_INTERVAL has elapsed.
            self._stats_update_event.wait(timeout=0.1)
            self._stats_update_event.clear()

            # Throttle: don't collect more often than REFRESH_INTERVAL.
            now = time.monotonic()
            if now - last_update < REFRESH_INTERVAL:
                continue
            last_update = now
            # Collect into local copies so we don't hold the lock during
            # expensive subprocess-adjacent system calls (nvidia-smi, etc.)
            new_sysdata = {}
            new_gpus = []
            new_procs = []

            # --- system stats (collected inline in background thread) ---
            try:
                swap = psutil.swap_memory()
                per_core_raw = psutil.cpu_percent(percpu=True)
                per_core_usage = list(enumerate(per_core_raw))
                new_sysdata = {
                    'swap_total_mb': swap.total / 1024**2,
                    'swap_used_mb': swap.used / 1024**2,
                    'swap_percent': swap.percent,
                    'cpu_usage': sum(per_core_raw) / max(len(per_core_raw), 1),
                    'core_count': self.core_count,
                    'per_core_usage': per_core_usage,
                    'phys_of': self.phys_of,
                    'phys_count': self.phys_count,
                    'cpu_temp': self._get_cpu_temp(),
                }
            except KeyboardInterrupt:
                raise
            except Exception as e:
                logger.error("Failed to collect system stats: %s", e)
                new_sysdata = {}

            # --- memory stats, collected separately so a transient
            #     /proc/meminfo or psutil hiccup cannot blank the swap/CPU
            #     numbers gathered above nor disturb the refresh loop. ---
            try:
                new_sysdata.update(self._collect_memory_stats())
            except KeyboardInterrupt:
                raise
            except Exception as e:
                logger.error("Failed to collect memory stats: %s", e)

            # --- GPU stats + processes (parallel) ---
            try:
                new_gpus, new_procs = self._get_gpu_data_parallel()
            except KeyboardInterrupt:
                raise
            except Exception as e:
                logger.error("Failed to collect GPU data: %s", e)

            # --- Atomic swap under the lock ---
            with self._stats_lock:
                self.system_data = new_sysdata
                self.gpu_data = new_gpus
                self.gpu_processes = new_procs

    def update_stats(self) -> None:
        """Signal background thread to update stats (non-blocking)."""
        self._stats_update_event.set()

    # ------------------------------------------------------------------ #
    #      System memory accounting (stacked Used / Cache / Free bar)     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _parse_meminfo_kib(text: str) -> Dict[str, int]:
        """
        Parse /proc/meminfo content into {field: value_in_KiB}.

        The "kB" unit label in /proc/meminfo is a misnomer for kibibytes,
        so 1 kB == 1024 bytes; values are kept as integer KiB.
        """
        fields: Dict[str, int] = {}
        for line in text.splitlines():
            name, sep, rest = line.partition(':')
            if not sep:
                continue
            parts = rest.split()
            if parts and parts[0].isdigit():
                fields[name] = int(parts[0])
        return fields

    @staticmethod
    def _read_meminfo_kib() -> Optional[Dict[str, int]]:
        """Read and parse /proc/meminfo; None when missing/unreadable/partial."""
        try:
            with open('/proc/meminfo', 'r') as f:
                fields = TermMon._parse_meminfo_kib(f.read())
        except OSError as e:
            logger.debug("Could not read /proc/meminfo: %s", e)
            return None
        if 'MemTotal' not in fields:
            logger.debug("/proc/meminfo read returned no MemTotal; ignoring")
            return None
        return fields

    @staticmethod
    def _account_meminfo_gib(fields: Dict[str, int]) -> Dict[str, float]:
        """
        Turn raw meminfo KiB counters into the stacked-bar categories (GB).

          Total = MemTotal
          Free  = MemFree
          Cache = Buffers + Cached + SReclaimable
          Used  = Total - Free - Cache
          Avail = MemAvailable

        so Used + Cache + Free == Total exactly. Cache includes reclaimable
        slab AND tmpfs/shared pages, so it must not be presented as entirely
        reclaimable; MemAvailable is the kernel's own estimate of memory
        usable by applications and overlaps the bar's categories — it is
        reported separately and never as a fourth segment.

        psutil is deliberately bypassed on Linux: its
        virtual_memory().cached already folds SReclaimable in (adding it
        again would double-count), and its "used" is derived differently.
        Missing optional fields (old kernels, exotic configs) degrade to 0
        or a documented estimate instead of raising.
        """
        total = fields.get('MemTotal', 0)
        free = fields.get('MemFree', 0)
        cache = (fields.get('Buffers', 0)
                 + fields.get('Cached', 0)
                 + fields.get('SReclaimable', 0))
        avail = fields.get('MemAvailable')
        if avail is None:  # pre-3.14 kernels: upper-bound estimate
            avail = free + cache
        # Clamp hard so Used can never go negative (counter skew mid-read).
        free = max(0, min(free, total))
        cache = max(0, min(cache, total - free))
        used = total - free - cache
        avail = max(0, min(avail, total))
        kib_per_gib = 1024 ** 2
        return {
            'total_mem_gb': total / kib_per_gib,
            'used_mem_gb': used / kib_per_gib,
            'cache_mem_gb': cache / kib_per_gib,
            'free_mem_gb': free / kib_per_gib,
            'avail_mem_gb': avail / kib_per_gib,
            'mem_percent': (used / total * 100.0) if total else 0.0,
        }

    @classmethod
    def _collect_memory_stats(cls) -> Dict[str, float]:
        """
        Gather the system-memory numbers for one refresh cycle.

        Linux reads /proc/meminfo directly (see _account_meminfo_gib); if
        that transiently fails, fall through to psutil rather than blanking
        the panel. Other platforms (macOS) use psutil: Used/Free/Available
        come straight from it and Cache absorbs the remainder (inactive /
        purgeable pages) so Used + Cache + Free == Total holds there too.
        """
        if _IS_LINUX:
            fields = cls._read_meminfo_kib()
            if fields is not None:
                return cls._account_meminfo_gib(fields)
        vm = psutil.virtual_memory()
        total = vm.total
        used = max(0, min(vm.used, total))
        free = max(0, min(vm.free, total - used))
        cache = total - used - free
        avail = max(0, min(vm.available, total))
        return {
            'total_mem_gb': total / 1024 ** 3,
            'used_mem_gb': used / 1024 ** 3,
            'cache_mem_gb': cache / 1024 ** 3,
            'free_mem_gb': free / 1024 ** 3,
            'avail_mem_gb': avail / 1024 ** 3,
            'mem_percent': (used / total * 100.0) if total else 0.0,
        }
    
    def _get_gpu_data_parallel(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Run get_gpu_stats() and get_gpu_processes() concurrently.

        Returns (gpu_data, gpu_processes) for the caller to publish under
        _stats_lock; the collectors never touch self.* themselves.
        """
        stats_future = self._gpu_data_executor.submit(self.get_gpu_stats)
        procs_future = self._gpu_data_executor.submit(self.get_gpu_processes)
        # Both methods swallow their own errors (returning []); a
        # KeyboardInterrupt raised inside a worker re-raises via result().
        return stats_future.result(), procs_future.result()
    
    def _safe_addstr(
            self, stdscr, y: int, x: int, text: str, attr: int = 0, max_x: int = 0
        ) -> None:
        """
        Write text at (y, x), clipped to terminal bounds and optionally to max_x.

        This is the single choke point that makes the UI responsive: curses
        wraps writes that run past the right edge onto the next line, which
        overwrites content already drawn there. Clipping every write kills that
        class of bug outright.

        Args:
            stdscr: Curses window
            y, x: Target position
            text: Text to write
            attr: Optional curses attribute bundle
            max_x: Optional exclusive right boundary (e.g. the box border
                   column) so content cannot leak past a box edge even when it
                   would still fit on the terminal.
        """
        try:
            h, w = stdscr.getmaxyx()
        except curses.error:
            return

        if y < 0 or y >= h or x >= w:
            return

        # Negative x: drop the leading chars that fall off the left edge.
        if x < 0:
            text = text[-x:]
            x = 0

        max_len = w - x
        if max_x > 0:
            max_len = min(max_len, max_x - x)
        if max_len <= 0:
            return

        if len(text) > max_len:
            text = text[:max_len]
        if not text:
            return

        try:
            if attr:
                stdscr.addstr(y, x, text, attr)
            else:
                stdscr.addstr(y, x, text)
        except curses.error:
            # Writing the terminal's very last cell legitimately raises.
            pass

    @staticmethod
    def _bar_width(bw: int, two_col: bool, overhead: int) -> int:
        """
        Compute a progress-bar width that actually fits the current box.

        Args:
            bw: Current box width
            two_col: True when the bar appears twice on the same row
            overhead: Chars on the row consumed by borders, labels, info
                      strings and gaps (everything that is not a bar)

        Returns:
            Bar width clamped to [MIN_BAR_WIDTH, BAR_WIDTH]
        """
        available = bw - 2 - overhead  # -2 for the box borders
        if two_col:
            available //= 2
        return max(MIN_BAR_WIDTH, min(BAR_WIDTH, available))

    def draw_bar(
            self, stdscr, y: int, x: int, percent: float, width: int,
            color_pair: int, max_x: int = 0
        ) -> None:
        """
        Draw a progress bar with filled and empty blocks.
        
        Args:
            stdscr: Curses window
            y, x: Position
            percent: Percentage (0-100)
            width: Number of blocks
            color_pair: Curses color pair ID
            max_x: Optional exclusive right boundary (box border column)
        
        Note: Shows at least 1 filled block if percent > 0.
        """
        percent = max(0, min(100, percent))
        
        if percent > 0:
            filled = max(1, int(percent / 100.0 * width))
        else:
            filled = 0
        filled = min(filled, width)
        empty = width - filled

        if filled > 0:
            self._safe_addstr(
                stdscr, y, x, '█' * filled,
                curses.color_pair(color_pair) | curses.A_BOLD, max_x,
            )
        if empty > 0:
            self._safe_addstr(stdscr, y, x + filled, '░' * empty, 0, max_x)

    @staticmethod
    def _mem_segments(sysdata: Dict[str, Any]) -> Tuple[float, float, float, float]:
        """
        Return (used, cache, free, total) GB for the stacked RAM bar.

        Defensive against missing/partial keys: the Free segment absorbs any
        residual so Used + Cache + Free == Total always holds, and the bar
        never draws a gap or an overlap even on stale or legacy data.
        """
        try:
            total = float(sysdata.get('total_mem_gb', 0) or 0)
            used = float(sysdata.get('used_mem_gb', 0) or 0)
            cache = float(sysdata.get('cache_mem_gb', 0) or 0)
        except (TypeError, ValueError):
            return 0.0, 0.0, 0.0, 0.0
        if total <= 0:
            return 0.0, 0.0, 0.0, 0.0
        used = min(max(0.0, used), total)
        cache = min(max(0.0, cache), total - used)
        free = max(0.0, total - used - cache)
        return used, cache, free, total

    @staticmethod
    def _stacked_segment_widths(values: Tuple[float, ...], width: int) -> List[int]:
        """
        Split `width` columns between stacked segments, proportionally.

        Largest-remainder (Hare quota) rounding: every segment gets at least
        its floor share and the leftover columns go to the largest fractional
        parts (ties to the earlier segment), so the returned widths always
        sum to exactly `width` — no gap, no overlap. All-zero/negative input
        returns all-zero widths; the caller draws the bar empty.
        """
        if width <= 0 or not values:
            return [0] * len(values)
        total = sum(v for v in values if v > 0)
        if total <= 0:
            return [0] * len(values)
        shares = [max(0.0, v) / total * width for v in values]
        widths = [int(s) for s in shares]
        leftover = width - sum(widths)
        by_frac = sorted(
            range(len(shares)),
            key=lambda i: (shares[i] - widths[i], -i),
            reverse=True,
        )
        for i in by_frac[:leftover]:
            widths[i] += 1
        return widths

    def draw_stacked_bar(
            self, stdscr, y: int, x: int, values: Tuple[float, ...],
            colors: Tuple[int, ...], width: int, max_x: int = 0,
        ) -> None:
        """
        Draw one bar as adjacent, non-overlapping colour-coded segments.

        Args:
            stdscr: Curses window
            y, x: Position
            values: Per-segment magnitudes (same unit; ratios only matter)
            colors: Curses color pair ID per segment (same length/order)
            width: Exact total bar width in columns
            max_x: Optional exclusive right boundary (box border column)

        Segment widths are rounded so they sum to exactly `width`; any
        leftover (no total data at all) is drawn as empty blocks, matching
        draw_bar's look for a bar with nothing to show.
        """
        widths = self._stacked_segment_widths(values, width)
        cx = x
        for seg_w, color in zip(widths, colors):
            if seg_w > 0:
                self._safe_addstr(
                    stdscr, y, cx, '█' * seg_w,
                    curses.color_pair(color) | curses.A_BOLD, max_x,
                )
                cx += seg_w
        if cx < x + width:  # all-zero values: draw the whole bar empty
            self._safe_addstr(stdscr, y, cx, '░' * (x + width - cx), 0, max_x)

    def _show_help(self, stdscr) -> None:
        """Show a styled help popup (white-on-blue, blocking until key press)."""
        # Draw the dashboard underneath first
        self.draw(stdscr)
        
        h, w = stdscr.getmaxyx()

        help_lines = [
            " q  - Quit",
            " r  - Cycle refresh rate",
            " h  - Show help (this)",
            " ←→ - Scroll process table",
        ]

        # Popup must fit the terminal: shrink width, and drop help lines before
        # letting the box run off the bottom.
        box_w = min(36, max(0, w - 2))
        max_h = max(0, h - 2)
        box_h = min(len(help_lines) + 6, max_h)
        if box_w < 12 or box_h < 6:
            return  # No room for a legible popup — silently skip
        visible_lines = help_lines[:box_h - 6]
        
        start_y = max(0, (h - box_h) // 2)
        start_x = max(0, (w - box_w) // 2)
        
        popup_attr = curses.color_pair(COLOR_POPUP)  # White on blue
        
        try:
            stdscr.timeout(-1)  # Block on getch (run() uses timeout(50))
            
            # Draw colored background box
            for row in range(box_h):
                self._safe_addstr(stdscr, start_y + row, start_x, " " * box_w, popup_attr)
            
            # Draw border
            self._safe_addstr(
                stdscr, start_y, start_x, "+" + "-" * (box_w - 2) + "+", popup_attr,
            )
            self._safe_addstr(
                stdscr, start_y + box_h - 1, start_x, "+" + "-" * (box_w - 2) + "+", popup_attr,
            )
            for row in range(1, box_h - 1):
                self._safe_addstr(stdscr, start_y + row, start_x, "|", popup_attr)
                self._safe_addstr(stdscr, start_y + row, start_x + box_w - 1, "|", popup_attr)
            
            # Title - yellow bold on blue
            title = " KEYBINDINGS "
            title_x = start_x + max(0, (box_w - len(title)) // 2)
            self._safe_addstr(
                stdscr, start_y + 1, title_x, title,
                curses.color_pair(COLOR_SWAP) | curses.A_BOLD, start_x + box_w - 1,
            )
            
            # Divider
            self._safe_addstr(
                stdscr, start_y + 2, start_x + 1, "-" * (box_w - 2),
                popup_attr, start_x + box_w - 1,
            )
            
            # Help lines - white on blue background
            for i, line in enumerate(visible_lines):
                pad = " " + line.ljust(box_w - 3)
                self._safe_addstr(
                    stdscr, start_y + 3 + i, start_x + 1, pad[:box_w - 2],
                    popup_attr, start_x + box_w - 1,
                )
            
            # Footer prompt
            prompt = " Press any key ".center(box_w - 2)
            self._safe_addstr(
                stdscr, start_y + box_h - 2, start_x + 1, prompt[:box_w - 2],
                popup_attr, start_x + box_w - 1,
            )
            
            stdscr.refresh()
            stdscr.getch()  # Block until key press
        except curses.error:
            pass
        
        # Restore the 50ms timeout the main loop expects
        stdscr.timeout(50)
    
    def _draw_memory_section(self, stdscr, y: int, x: int, height: int, snapshot: Dict[str, Any], bw: int, gap: int = 2) -> int:
        """
        Draw the system memory monitoring section.

        RAM is ONE stacked bar of three non-overlapping segments — Used
        (green), Cache (cyan) and Free (white) — sized so Used + Cache +
        Free == Total, making the memory held for mmap/file caching visible
        instead of hidden inside "used". A colour-keyed legend gives each
        amount in GB (inline beside the bar when it fits, else on its own
        row). Total and the kernel's Available estimate get their own row:
        Available spans the bar's categories, so it is never a fourth
        segment. Swap keeps its own row. Rows degrade by width (shorter
        templates) and by height (swap row first, then summary, then
        legend) so nothing ever clips mid-number or runs off-screen.

        Args:
            stdscr: Curses window
            y: Starting row position
            x: Column position
            height: Terminal height (for bounds checking)
            snapshot: Thread-safe data snapshot
            bw: Box width for this frame

        Returns:
            Next y position after the section
        """
        sysdata = snapshot['system_data']
        right_edge = x + bw          # exclusive terminal-side boundary
        border_x = x + bw - 1        # column of the closing "│"

        # Box header
        self._safe_addstr(stdscr, y, x, "┌" + "─" * (bw - 2) + "┐", 0, right_edge)
        y += 1
        self._safe_addstr(stdscr, y, x, ("│ SYSTEM MEMORY").ljust(bw - 1) + "│", 0, right_edge)
        y += 1
        self._safe_addstr(stdscr, y, x, "│" + "─" * (bw - 2) + "│", 0, right_edge)
        y += 1

        used_gb, cache_gb, free_gb, total_gb = self._mem_segments(sysdata)
        avail_gb = sysdata.get('avail_mem_gb', 0)
        swap_pct = sysdata.get('swap_percent', 0)
        swap_used_gb = sysdata.get('swap_used_mb', 0) / 1024
        swap_total_gb = sysdata.get('swap_total_mb', 0) / 1024

        seg_colors = (COLOR_MEMORY, COLOR_MEM_CACHE, COLOR_MEM_FREE)

        def blank_row(row_y: int) -> None:
            # Blank the row first so nothing from a previous frame survives.
            self._safe_addstr(stdscr, row_y, x, "│" + " " * (bw - 2) + "│", 0, right_edge)

        def draw_parts(row_y: int, start_x: int, parts: List[Tuple[str, int]]) -> None:
            """Write [(text, color_pair)] sequentially; colour keys the legend."""
            cx = start_x
            for text, color in parts:
                attr = curses.color_pair(color) | curses.A_BOLD if color else 0
                self._safe_addstr(stdscr, row_y, cx, text, attr, border_x)
                cx += len(text)

        # Legend candidates, longest first; each becomes colour-keyed parts.
        legend_specs = (
            lambda: (f"Used: {used_gb:5.1f} GB", f"Cache: {cache_gb:5.1f} GB", f"Free: {free_gb:5.1f} GB"),
            lambda: (f"Used {used_gb:5.1f}G", f"Cache {cache_gb:5.1f}G", f"Free {free_gb:5.1f}G"),
            lambda: (f"U {used_gb:4.1f}", f"C {cache_gb:4.1f}", f"F {free_gb:4.1f}G"),
            lambda: (f"U{used_gb:3.1f}", f"C{cache_gb:3.1f}", f"F{free_gb:3.1f}"),
        )

        def legend_parts(spec) -> List[Tuple[str, int]]:
            parts: List[Tuple[str, int]] = []
            for i, text in enumerate(spec()):
                if i:
                    parts.append((" | " if spec is not legend_specs[-1] else "  ", 0))
                parts.append((text, seg_colors[i]))
            return parts

        def parts_len(parts: List[Tuple[str, int]]) -> int:
            return sum(len(text) for text, _ in parts)

        # Mem bar row: the stacked Used/Cache/Free bar; the legend rides
        # inline next to a still-usable bar, otherwise it takes its own row.
        inline: Optional[List[Tuple[str, int]]] = None
        legend_row: Optional[List[Tuple[str, int]]] = None
        for spec in legend_specs:
            parts = legend_parts(spec)
            if bw - 2 - 7 - 1 - parts_len(parts) >= MIN_BAR_WIDTH:
                inline = parts
                break
        if inline is not None:
            bar_w = self._bar_width(bw, False, 7 + 1 + parts_len(inline))
        else:
            bar_w = self._bar_width(bw, False, 7 + 1)
            for spec in legend_specs:
                parts = legend_parts(spec)
                if parts_len(parts) <= bw - 4:
                    legend_row = parts
                    break
            legend_row = legend_row or legend_parts(legend_specs[-1])

        if y <= height - 2:  # bar row — skipped only on absurdly short terminals
            blank_row(y)
            self._safe_addstr(stdscr, y, x, "│ Mem:", 0, right_edge)
            self.draw_stacked_bar(
                stdscr, y, x + 7, (used_gb, cache_gb, free_gb), seg_colors, bar_w, border_x,
            )
            if inline is not None:
                draw_parts(y, x + 7 + bar_w + 1, inline)
            self._safe_addstr(stdscr, y, border_x, "│", 0, right_edge)
            y += 1

        # Total/Available row — deliberately apart from the bar: Available is
        # the kernel's overlapping estimate, not a fourth stacked segment.
        summary_specs = (
            lambda: f"Total: {total_gb:6.1f} GB | Available: {avail_gb:6.1f} GB",
            lambda: f"Total: {total_gb:5.1f}G | Available: {avail_gb:5.1f}G",
            lambda: f"Total {total_gb:5.1f}G | Avail {avail_gb:5.1f}G",
            lambda: f"T {total_gb:4.1f}G A {avail_gb:4.1f}G",
        )
        summary = summary_specs[-1]()
        for spec in summary_specs:
            if len(spec()) <= bw - 4:
                summary = spec()
                break

        # Swap row: bar + progressively shorter info so values are never
        # clipped mid-number.
        swap_specs = (
            lambda: f" {swap_used_gb:4.1f}/{swap_total_gb:4.1f}GB {swap_pct:5.1f}%",
            lambda: f" {swap_used_gb:4.1f}/{swap_total_gb:4.1f}G {swap_pct:4.0f}%",
            lambda: f" {swap_pct:.0f}%",
        )
        swap_info = swap_specs[-1]()
        for spec in swap_specs:
            if bw - 2 - 7 - 1 - len(spec()) >= MIN_BAR_WIDTH:
                swap_info = spec()
                break
        swap_bar_w = self._bar_width(bw, False, 7 + 1 + len(swap_info))

        def draw_swap_row(row_y: int) -> None:
            self._safe_addstr(stdscr, row_y, x, "│ Swap:", 0, right_edge)
            self.draw_bar(stdscr, row_y, x + 7, swap_pct, swap_bar_w, COLOR_SWAP, border_x)
            self._safe_addstr(stdscr, row_y, x + 7 + swap_bar_w, swap_info, 0, border_x)

        # Fit the remaining rows above the box footer + terminal footer: on a
        # very short terminal drop swap first, then summary, then legend,
        # instead of letting the section run off-screen.
        content_rows = []
        if legend_row is not None:
            content_rows.append(lambda row_y: draw_parts(row_y, x + 2, legend_row))
        content_rows.append(lambda row_y: self._safe_addstr(stdscr, row_y, x + 2, summary, 0, border_x))
        content_rows.append(draw_swap_row)
        budget = max(0, (height - 2) - y)
        while len(content_rows) > budget:
            content_rows.pop()

        for draw_row in content_rows:
            blank_row(y)
            draw_row(y)
            self._safe_addstr(stdscr, y, border_x, "│", 0, right_edge)
            y += 1

        # Box footer
        self._safe_addstr(stdscr, y, x, "└" + "─" * (bw - 2) + "┘", 0, right_edge)
        y += gap

        return y
    
    def _draw_cpu_section(self, stdscr, y: int, x: int, height: int, snapshot: Dict[str, Any], bw: int, gap: int = 2) -> int:
        """
        Draw the CPU monitoring section (overall + per-core in up to
        MAX_CORE_COLS columns).

        Args:
            stdscr: Curses window
            y: Starting row position
            x: Column position
            height: Terminal height (for bounds checking)
            snapshot: Thread-safe data snapshot
            bw: Box width for this frame

        Returns:
            Next y position after the section
        """
        sysdata = snapshot['system_data']
        right_edge = x + bw
        core_count = sysdata.get('core_count', 0)
        cpu_pct = sysdata.get('cpu_usage', 0)

        cpu_temp = sysdata.get('cpu_temp')

        # Decide the displayed set BEFORE the title: count the rows every
        # core needs at the slimmest cell tier. If they do not all fit, the
        # box degrades to ONE overall-usage bar row instead of a partial
        # grid — on a short terminal a truncated grid reads as broken ("where
        # are the other cores?"), while a single honest bar answers the only
        # question the tight space can afford. Mirrors the C
        # draw_cpu_section().
        per_core = sysdata.get('per_core_usage', [])
        content_width = bw - 4  # -2 for borders, -2 for side padding
        gap_width = 2
        label_width = len(f"Core {max(0, core_count - 1)}:") + 1
        pct_len = len(f" {100.0:5.1f}%")
        avail_rows = max((height - 3) - (y + 3), 0)  # title + rule
        n_cols = cpu_core_columns(content_width, label_width, pct_len,
                                  gap_width, core_count, avail_rows)
        rows = -(-core_count // n_cols) if core_count else 0
        summary = core_count > 0 and rows > avail_rows

        # Box header. Overall CPU usage lives in the title to save one row on
        # short iPad/mobile SSH terminals.
        self._safe_addstr(stdscr, y, x, "┌" + "─" * (bw - 2) + "┐", 0, right_edge)
        y += 1

        if cpu_temp is not None:
            cpu_title = f" CPU: {core_count} Cores | Usage: {cpu_pct:.1f}% | Temp: {cpu_temp:.0f}°C"
        else:
            cpu_title = f" CPU: {core_count} Cores | Usage: {cpu_pct:.1f}%"
        if len(cpu_title) > bw - 2:
            cpu_title = f" CPU: {core_count} Cores | {cpu_pct:.1f}%"
        if len(cpu_title) > bw - 2:
            cpu_title = f" CPU {cpu_pct:.1f}%"
        self._safe_addstr(stdscr, y, x, ("│" + cpu_title).ljust(bw - 1)[:bw - 1] + "│", 0, right_edge)
        y += 1
        self._safe_addstr(stdscr, y, x, "│" + "─" * (bw - 2) + "│", 0, right_edge)
        y += 1

        if summary:
            # One honest row: overall usage bar + percentage. The box title
            # already carries temp/load, so nothing else goes here and the
            # bar gets the whole remaining width.
            border_x = x + bw - 1
            if y < height - 3:
                util_info = f" {cpu_pct:5.1f}%"
                bar_w = self._bar_width(bw, False, 7 + len(util_info) + 1)
                self._safe_addstr(stdscr, y, x, "│" + " " * (bw - 2) + "│", 0, right_edge)
                self._safe_addstr(stdscr, y, x, "│ CPU:", 0, right_edge)
                self.draw_bar(stdscr, y, x + 7, cpu_pct, bar_w, COLOR_CPU, border_x)
                self._safe_addstr(stdscr, y, x + 7 + bar_w, util_info, 0, border_x)
                self._safe_addstr(stdscr, y, border_x, "│", 0, right_edge)
                y += 1
            self._safe_addstr(stdscr, y, x, "└" + "─" * (bw - 2) + "┘", 0, right_edge)
            return y + gap

        # Build each row as one complete string instead of several positioned
        # writes; this avoids stale characters and cursor drift on narrow
        # terminals, then overlay only the coloured filled blocks.
        # (content_width, gap_width, label_width, pct_len, avail_rows, n_cols
        # and rows were decided above, before the title.)
        rem = content_width - gap_width * (n_cols - 1)
        col_widths = [rem // n_cols] * n_cols
        # odd remainder widens the right-hand cells, matching the old 2-col rule
        for c in range(n_cols - 1, -1, -1):
            if rem - sum(col_widths) <= 0:
                break
            col_widths[c] += 1
        col_x = [0] * n_cols
        for c in range(1, n_cols):
            col_x[c] = col_x[c - 1] + col_widths[c - 1] + gap_width

        def bar_parts(percent: float, width: int) -> Tuple[str, int]:
            pct = max(0, min(100, percent))
            if pct > 0:
                filled = max(1, int(pct / 100.0 * width))
            else:
                filled = 0
            filled = min(filled, width)
            return "█" * filled + "░" * (width - filled), filled

        def core_cell(core_id: int, core_pct: float, width: int) -> Tuple[str, int, int]:
            label = f"Core {core_id}:".ljust(label_width)
            pct_text = f" {core_pct:5.1f}%"
            # Very narrow cells: drop the label to a bare index, then the
            # percentage, before letting the bar disappear entirely.
            if width < len(label) + MIN_BAR_WIDTH + len(pct_text):
                label = f"{core_id}:".ljust(min(label_width, 4))
            if width < len(label) + MIN_BAR_WIDTH + len(pct_text):
                # Tighter still: integer percentage before no percentage at all.
                pct_text = f" {core_pct:3.0f}%"
                if width < len(label) + MIN_BAR_WIDTH + len(pct_text):
                    pct_text = ""
            micro = False
            if width < len(label) + MIN_BAR_WIDTH:
                # Last-resort micro cell: bare integer percentage, no label
                # and no bar — lets a wide-but-short terminal pack every core
                # into a couple of rows instead of clipping the grid into an
                # empty box.
                micro = True
                label = ""
                pct_text = (f" {core_pct:2.0f}%" if width >= 4
                            else f"{core_pct:2.0f}%")
            if micro:
                bar_width = 0
                filled = 0
                bar = ""
            else:
                bar_width = max(1, width - len(label) - len(pct_text))
                bar, filled = bar_parts(core_pct, bar_width)
            text = label + bar + pct_text
            return text[:width].ljust(width), len(label), filled

        cpu_attr = curses.color_pair(COLOR_CPU) | curses.A_BOLD

        for i in range(rows):
            if y >= height - 3:
                break  # Don't draw off-screen

            cells = []
            overlays = []
            for c in range(n_cols):
                idx = i + c * rows
                if idx < len(per_core):
                    core_id, core_pct = per_core[idx]
                    text, bar_start, filled = core_cell(core_id, core_pct, col_widths[c])
                else:
                    text, bar_start, filled = "".ljust(col_widths[c]), 0, 0
                cells.append(text)
                overlays.append((bar_start, filled))
            line = "│ " + (" " * gap_width).join(cells) + " │"
            self._safe_addstr(stdscr, y, x, line[:bw], 0, right_edge)

            # Overlay only the filled bar blocks with the CPU colour. The +2
            # accounts for the border plus the 1-space left padding.
            cx = 2
            for c in range(n_cols):
                bar_start, filled = overlays[c]
                if filled > 0:
                    self._safe_addstr(
                        stdscr, y, x + cx + bar_start, "█" * filled,
                        cpu_attr, x + bw - 1,
                    )
                cx += col_widths[c] + gap_width
            y += 1

        # Box footer
        self._safe_addstr(stdscr, y, x, "└" + "─" * (bw - 2) + "┘", 0, right_edge)
        y += gap

        return y
    
    def _gpu_section_title(self, gpu_data: List[Dict[str, Any]]) -> str:
        """Generic GPU section title; per-GPU stats live on each GPU's
        own detail line."""
        if not gpu_data:
            if self._gpu_backend == 'nvidia':
                return 'NVIDIA GPU(s)'
            if self._gpu_backend == 'apple':
                return 'Apple GPU'
            return 'GPU'
        return 'GPUs'

    def _gpu_no_data_message(self) -> str:
        """Return a helpful 'no data' message for the active backend."""
        if self._gpu_backend == 'nvidia':
            return 'No NVIDIA GPUs found or nvidia-smi not available'
        if self._gpu_backend == 'apple':
            return 'No GPU data available (powermetrics may need entitlements)'
        return 'No GPU detected or GPU monitoring unavailable'

    def _draw_gpu_section(self, stdscr, y: int, x: int, height: int, snapshot: Dict[str, Any], bw: int, gap: int = 2, compact: bool = False) -> int:
        """
        Draw the GPU monitoring section (2-column layout).

        Handles both NVIDIA (with VRAM bar) and Apple Silicon (UMA — no
        separate VRAM, shows GPU cores instead).
        """
        gpu_data = snapshot['gpu_data']
        right_edge = x + bw
        border_x = x + bw - 1

        # Box header (per-GPU stats live on each GPU's detail line)
        self._safe_addstr(stdscr, y, x, "┌" + "─" * (bw - 2) + "┐", 0, right_edge)
        y += 1
        title = self._gpu_section_title(gpu_data)
        self._safe_addstr(
            stdscr, y, x,
            ("│ " + title).ljust(bw - 1)[:bw - 1] + "│", 0, right_edge,
        )
        y += 1
        self._safe_addstr(stdscr, y, x, "│" + "─" * (bw - 2) + "│", 0, right_edge)
        y += 1

        if not gpu_data:
            msg = " " + self._gpu_no_data_message()
            self._safe_addstr(
                stdscr, y, x, ("│" + msg).ljust(bw - 1)[:bw - 1] + "│", 0, right_edge,
            )
            y += 1
        else:
            for gpu in gpu_data:
                if y >= height - 2:
                    break
                is_uma = gpu.get('is_uma', False)
                gpu_cores = gpu.get('gpu_cores', 0)

                # --- Row 1: per-GPU header (name | Util | Temp | Power) ---
                if is_uma:
                    core_info = f" ({gpu_cores}-core GPU)" if gpu_cores else ""
                    gpu_name = f"{gpu['name']}{core_info}"
                else:
                    gpu_name = f"GPU {gpu['idx']}: {gpu['name']}"

                # Inline mini-bar length: on tight boxes a 10-block bar plus
                # the GPU name would not fit at all and the drop loop would
                # kill the whole Util segment, so shrink it beforehand.
                mini = GPU_MINI_BAR if bw - 3 >= 50 else 6
                if compact:
                    # Compact lines carry an inline mini bar so the single
                    # row keeps a visual gauge, not just a number.
                    segments = [
                        gpu_name,
                        f"Util: {mini_bar(gpu['gpu_util'], mini)}"
                        f" {gpu['gpu_util']:5.1f}%",
                    ]
                    if not is_uma and gpu['mem_total'] > 0:
                        mp = gpu['mem_used'] / gpu['mem_total'] * 100.0
                        segments.append(
                            f"VRAM: {mini_bar(mp, mini)}"
                            f" {gpu['mem_used'] / 1024:.1f}/"
                            f"{gpu['mem_total'] / 1024:.1f}G"
                        )
                else:
                    segments = [gpu_name, f"Util: {gpu['gpu_util']:.1f}%"]
                if gpu['temp'] > 0:
                    segments.append(f"Temp: {gpu['temp']:.0f}°C")
                if gpu['power'] > 0:
                    segments.append(f"Power: {gpu['power']:.1f}W")
                gpu_header = " | ".join(segments)

                content_width = bw - 3  # right border + left border + leading space
                # Drop segments (then shorten the name) until the header fits.
                while len(segments) > 1 and len(" | ".join(segments)) > content_width:
                    segments.pop()
                gpu_header = " | ".join(segments)
                if len(gpu_header) > content_width:
                    gpu_header = gpu_header[:content_width]
                self._safe_addstr(stdscr, y, x, "│" + " " * (bw - 2) + "│", 0, right_edge)
                self._safe_addstr(stdscr, y, x, "│ " + gpu_header, 0, border_x)
                if compact:
                    # Recolor the inline mini bars (util in the CPU color,
                    # VRAM in the VRAM color) like the full-size bars are.
                    up = gpu_header.find("Util: ")
                    if up >= 0:
                        f = bar_filled(gpu['gpu_util'], mini)
                        if f > 0:
                            self._safe_addstr(
                                stdscr, y, x + 2 + up + 6, "█" * f,
                                curses.color_pair(COLOR_CPU) | curses.A_BOLD,
                                border_x,
                            )
                    vp = gpu_header.find("VRAM: ")
                    if vp >= 0 and not is_uma and gpu['mem_total'] > 0:
                        f = bar_filled(
                            gpu['mem_used'] / gpu['mem_total'] * 100.0, mini,
                        )
                        if f > 0:
                            self._safe_addstr(
                                stdscr, y, x + 2 + vp + 6, "█" * f,
                                curses.color_pair(COLOR_VRAM) | curses.A_BOLD,
                                border_x,
                            )
                self._safe_addstr(stdscr, y, border_x, "│", 0, right_edge)
                y += 1
                if compact or y >= height - 2:
                    continue

                # --- Row 2: Util (left) | VRAM or UMA info (right) ---
                util_info = f" {gpu['gpu_util']:6.1f}%"
                self._safe_addstr(stdscr, y, x, "│" + " " * (bw - 2) + "│", 0, right_edge)

                if is_uma:
                    uma_text = "UMA: shared w/ system memory"
                    # Overhead: "│ Util:"(7) + util_info + gap(2) + uma text + "│"(1)
                    overhead = 7 + len(util_info) + 2 + len(uma_text) + 1
                    two_col = bw - 2 - overhead >= MIN_BAR_WIDTH
                    bar_w = self._bar_width(bw, False, overhead if two_col else 7 + len(util_info) + 1)

                    self._safe_addstr(stdscr, y, x, "│ Util:", 0, right_edge)
                    self.draw_bar(stdscr, y, x + 7, gpu['gpu_util'], bar_w, COLOR_CPU, border_x)
                    self._safe_addstr(stdscr, y, x + 7 + bar_w, util_info, 0, border_x)
                    if two_col:
                        self._safe_addstr(
                            stdscr, y, x + 7 + bar_w + len(util_info) + 2, uma_text, 0, border_x,
                        )
                        self._safe_addstr(stdscr, y, border_x, "│", 0, right_edge)
                        y += 1
                    else:
                        self._safe_addstr(stdscr, y, border_x, "│", 0, right_edge)
                        y += 1
                        if y < height - 2:
                            self._safe_addstr(stdscr, y, x, "│" + " " * (bw - 2) + "│", 0, right_edge)
                            self._safe_addstr(stdscr, y, x, "│ " + uma_text[:bw - 4], 0, border_x)
                            self._safe_addstr(stdscr, y, border_x, "│", 0, right_edge)
                            y += 1
                else:
                    mem_pct = (gpu['mem_used'] / gpu['mem_total']) * 100 if gpu['mem_total'] > 0 else 0
                    mem_used_gb = gpu['mem_used'] / 1024
                    mem_total_gb = gpu['mem_total'] / 1024
                    vram_info = f" {mem_used_gb:5.1f}GB/{mem_total_gb:4.1f}G {mem_pct:5.1f}%"

                    # Overhead = "│ Util:"(7) + util_info + gap(2) + "VRAM:"(5)
                    #            + vram_info + "│"(1)
                    two_col = bw >= GPU_TWO_COL_MIN
                    if two_col:
                        overhead = 7 + len(util_info) + 2 + 5 + len(vram_info) + 1
                        bar_w = self._bar_width(bw, True, overhead)
                    else:
                        overhead = 7 + len(util_info) + 1
                        bar_w = self._bar_width(bw, False, overhead)

                    self._safe_addstr(stdscr, y, x, "│ Util:", 0, right_edge)
                    self.draw_bar(stdscr, y, x + 7, gpu['gpu_util'], bar_w, COLOR_CPU, border_x)
                    self._safe_addstr(stdscr, y, x + 7 + bar_w, util_info, 0, border_x)

                    if two_col:
                        right_col_start = x + 7 + bar_w + len(util_info) + 2
                        self._safe_addstr(stdscr, y, right_col_start, "VRAM:", 0, border_x)
                        self.draw_bar(
                            stdscr, y, right_col_start + 5, mem_pct, bar_w, COLOR_VRAM, border_x,
                        )
                        self._safe_addstr(
                            stdscr, y, right_col_start + 5 + bar_w, vram_info, 0, border_x,
                        )
                        self._safe_addstr(stdscr, y, border_x, "│", 0, right_edge)
                        y += 1
                    else:
                        self._safe_addstr(stdscr, y, border_x, "│", 0, right_edge)
                        y += 1
                        if y < height - 2:
                            # VRAM gets its own row when narrow.
                            vram_overhead = 7 + len(vram_info) + 1
                            vram_bar_w = self._bar_width(bw, False, vram_overhead)
                            self._safe_addstr(stdscr, y, x, "│" + " " * (bw - 2) + "│", 0, right_edge)
                            self._safe_addstr(stdscr, y, x, "│ VRAM:", 0, right_edge)
                            self.draw_bar(
                                stdscr, y, x + 7, mem_pct, vram_bar_w, COLOR_VRAM, border_x,
                            )
                            self._safe_addstr(
                                stdscr, y, x + 7 + vram_bar_w, vram_info, 0, border_x,
                            )
                            self._safe_addstr(stdscr, y, border_x, "│", 0, right_edge)
                            y += 1

                # Separator between GPUs (if more GPUs and space available)
                if not compact and y < height - 2 and int(gpu['idx']) < len(gpu_data) - 1:
                    self._safe_addstr(stdscr, y, x, "│" + "─" * (bw - 2) + "│", 0, right_edge)
                    y += 1

        # Box footer
        self._safe_addstr(stdscr, y, x, "└" + "─" * (bw - 2) + "┘", 0, right_edge)
        y += gap

        return y
    
    def _process_command(self, proc: Dict[str, Any]) -> str:
        """Return the display command for a GPU process."""
        if proc.get('cmdline'):
            parts = proc['cmdline'].split()
            if parts:
                base_name = os.path.basename(parts[0])
                return base_name + (' ' + ' '.join(parts[1:]) if len(parts) > 1 else '')
        return os.path.basename(proc.get('process_name', 'unknown').split(',')[0].strip())

    def _gpu_process_table_header(self) -> str:
        """nvtop-style GPU process table header."""
        return self._GPU_PROCESS_FIXED_HEADER + "Command"

    def _gpu_process_fixed_prefix(self, proc: Dict[str, Any]) -> str:
        """Format fixed nvtop-style GPU process columns before Command."""
        pid = proc.get('pid', 0)
        user = str(proc.get('user', 'unknown'))[:8]
        dev = str(proc.get('dev', '0'))[:3]
        proc_type = str(proc.get('type', 'C'))[:4]
        gpu_text = "--"  # per-process GPU utilization is not queryable
        gpu_mem = f"{proc.get('mem_used', 0):.0f}M"
        cpu_text = f"{proc.get('cpu_pct', 0.0):5.1f}%"
        host_mem = f"{proc.get('host_mem', 0):.0f}M"
        return (
            f"{pid:<7} {user:<8} {dev:<3} {proc_type:<4} "
            f"{gpu_text:>5} {gpu_mem:>8} {cpu_text:>6} {host_mem:>8} "
        )

    def _draw_scrolled_process_line(self, stdscr, y: int, x: int, fixed: str, command: str, width: int) -> None:
        """Draw one bordered process table line with fixed columns and scrolled command."""
        view_width = max(1, width - 4)  # -2 for borders, -2 for side padding
        fixed_visible = fixed[:view_width]
        cmd_width = max(0, view_width - len(fixed_visible))
        scroll = max(0, self.process_scroll_x)
        visible = fixed_visible + command[scroll:scroll + cmd_width]
        self._safe_addstr(
            stdscr, y, x, "│ " + visible.ljust(view_width)[:view_width] + " │", 0, x + width,
        )

    def _max_process_scroll(self, bw: int, gpuprocs: List[Dict[str, Any]]) -> int:
        """Maximum horizontal scroll offset for the process table command column."""
        view_width = max(1, bw - 4)  # -2 for borders, -2 for side padding
        cmd_width = max(1, view_width - self._GPU_PROCESS_FIXED_HEADER_LEN)
        return max(0, max((len(self._process_command(proc)) for proc in gpuprocs), default=0) - cmd_width)

    def _draw_gpu_processes_section(self, stdscr, y: int, x: int, height: int, snapshot: Dict[str, Any], bw: int, gap: int = 2) -> int:
        """
        Draw the GPU processes section as an nvtop-style horizontally scrollable table.

        Args:
            stdscr: Curses window
            y: Starting row position
            x: Column position
            height: Terminal height (for bounds checking)
            snapshot: Thread-safe data snapshot
            bw: Box width for this frame

        Returns:
            Next y position after the section
        """
        gpuprocs = snapshot['gpu_processes']
        right_edge = x + bw
        self.process_scroll_x = min(max(0, self.process_scroll_x), self._max_process_scroll(bw, gpuprocs))

        # Box header
        self._safe_addstr(stdscr, y, x, "┌" + "─" * (bw - 2) + "┐", 0, right_edge)
        y += 1

        title = f" GPU PROCESSES  ←/→ scroll {self.process_scroll_x}"
        self._safe_addstr(stdscr, y, x, ("│" + title).ljust(bw - 1)[:bw - 1] + "│", 0, right_edge)
        y += 1

        self._safe_addstr(stdscr, y, x, "│" + "─" * (bw - 2) + "│", 0, right_edge)
        y += 1

        hdr = self._gpu_process_table_header()
        self._safe_addstr(stdscr, y, x, ("│ " + hdr).ljust(bw - 1)[:bw - 1] + "│", 0, right_edge)
        y += 1

        # The app footer needs only the last row, so content may use height-2.
        if y < height - 2:
            self._safe_addstr(stdscr, y, x, "│" + "─" * (bw - 2) + "│", 0, right_edge)
            y += 1

        if not gpuprocs:
            if y < height - 2:
                self._draw_scrolled_process_line(stdscr, y, x, "", "No active GPU compute processes", bw)
                y += 1
        else:
            for proc in gpuprocs:
                if y >= height - 2:
                    break  # Don't draw off-screen
                self._draw_scrolled_process_line(
                    stdscr, y, x, self._gpu_process_fixed_prefix(proc), self._process_command(proc), bw,
                )
                y += 1

        # Box footer
        self._safe_addstr(stdscr, y, x, "└" + "─" * (bw - 2) + "┘", 0, right_edge)
        y += gap

        return y
    
    def draw(self, stdscr) -> None:
        """Draw the complete UI with all monitoring sections."""
        # Take a thread-safe snapshot of the latest stats
        with self._stats_lock:
            snapshot = {
                'system_data': dict(self.system_data),
                'gpu_data': list(self.gpu_data),
                'gpu_processes': list(self.gpu_processes),
            }
        self._draw_frame(stdscr, snapshot)

    def _draw_frame(self, stdscr, snapshot: Dict[str, Any]) -> None:
        """Draw a single frame — called from draw() with a thread-safe snapshot."""
        try:
            curses.curs_set(0)
        except curses.error:
            pass

        height, width = stdscr.getmaxyx()

        stdscr.erase()

        # Terminal too small to render anything meaningful — say so rather than
        # drawing a mangled dashboard.
        if width < MIN_BOX_WIDTH or height < 6:
            self._safe_addstr(stdscr, 0, 0, "Terminal too small"[:max(0, width - 1)])
            if height > 1:
                self._safe_addstr(stdscr, 1, 0, f"{width}x{height}"[:max(0, width - 1)])
            stdscr.refresh()
            return

        # Box fills the available width (1-char margin each side), capped so the
        # layout stays readable on ultra-wide terminals. No fixed floor — a
        # floor is what caused content to wrap around and overwrite itself when
        # the terminal was made narrower than the box.
        self._box_width = max(MIN_BOX_WIDTH, min(MAX_BOX_WIDTH, width - 2))

        # Title
        title = f" termmon {__version__} - System Monitor | {datetime.now().strftime('%H:%M:%S')} | q:quit r:rate h:help "
        if len(title) > width - 1:
            title = f" termmon {__version__} | {datetime.now().strftime('%H:%M:%S')} "
        self._safe_addstr(
            stdscr, 0, 0, title.ljust(width - 1)[:width - 1], curses.A_REVERSE,
        )

        y = 2
        x = max(1, (width - self._box_width) // 2)
        # Never let the box run past the right edge.
        if x + self._box_width > width:
            x = max(0, width - self._box_width)

        # Vertical budget: the process table is the point of this dashboard,
        # so reserve its minimum viable height (chrome + up to 3 rows +
        # footers) and let the CPU/GPU sections clip against that. Without
        # the reserve a short terminal (e.g. Termius on an iPad) lets the CPU
        # core rows eat every line and the process table silently degrades to
        # just its header.
        want = max(1, min(3, len(snapshot['gpu_processes'])))
        proc_min = 7 + want  # header+title+rule+colhdr+rule+rows+box footer + app footer
        n_gpus = len(snapshot['gpu_data'])
        # Full GPU section: chrome 4 + per-GPU rows + inter-GPU rules. Below
        # GPU_TWO_COL_MIN the Util and VRAM bars stack, so each GPU costs
        # THREE rows there, not two — under-counting that was what crushed
        # the process table at 50 cols.
        gpu_full = (3 + n_gpus * (3 if self._box_width >= GPU_TWO_COL_MIN else 4)
                    if n_gpus else 6)

        # Inter-section spacing: one blank row between boxes (gap 2) whenever
        # everything fits comfortably; on short terminals drop the blank rows
        # (gap 1) and hand the three reclaimed rows back to the budget.
        # 12 = title rows + memory section in full + the three blank rows.
        cpu_full = 4 + (snapshot['system_data'].get('core_count', 0) + 1) // 2
        gap = 2 if height >= 12 + cpu_full + gpu_full + proc_min else 1

        # Each section gets an ABSOLUTE bottom limit: everything up to the
        # exact minimum needs of the sections below it. (The old scheme handed
        # every section a fixed budget measured from the top of the screen, so
        # a section that ended early — e.g. an empty CPU grid — stranded its
        # slack and later sections clipped content even though free rows sat
        # above them.) A section that ends early now hands its slack to the
        # next one automatically, because the next one starts where the
        # previous ended. The +2 paddings on cpu/gpu compensate their internal
        # one-row conservatism so the limit really is the limit.
        gpu_compact = False
        gpu_exact = gpu_full
        # Rows the per-core grid needs at the slimmest cell tier, so the
        # budget reserves a real grid when one can show EVERY core, and just
        # the one summary bar row the CPU section falls back to otherwise.
        cc = snapshot['system_data'].get('core_count', 0)
        cpu_content = 1
        if cc > 0:
            n_micro = cpu_core_columns(self._box_width - 4,
                                       len(f"Core {max(0, cc - 1)}:") + 1,
                                       len(f" {100.0:5.1f}%"), 2, cc, 1)
            grid_rows_min = -(-cc // n_micro)
            # 2 rows only when a grid can actually show every core in 2;
            # otherwise the section falls back to the 1-row summary bar.
            cpu_content = grid_rows_min if grid_rows_min <= 2 else 1
        if n_gpus and gap == 1 and height < 2 + 4 + 4 + cpu_content + gpu_full + proc_min:
            # Too short for full GPU rows AND the CPU content: one line per
            # GPU (name + util + VRAM merged, no separators) buys it back.
            gpu_compact = True
            gpu_exact = 4 + n_gpus  # chrome + one row per GPU, no rules
        while (cpu_content > 0
               and 2 + 4 + 4 + cpu_content + gpu_exact + proc_min > height):
            cpu_content -= 1

        mem_h = height - gpu_exact - proc_min - 4 - cpu_content
        mem_h = max(mem_h, 6)
        cpu_h = max(height - gpu_exact - proc_min + 2, 1)
        gpu_h = max(height - proc_min + 2, 1)

        # Draw system memory section
        y = self._draw_memory_section(stdscr, y, x, mem_h, snapshot, self._box_width, gap)

        # Draw CPU section
        y = self._draw_cpu_section(stdscr, y, x, cpu_h, snapshot, self._box_width, gap)

        # Draw GPU section
        y = self._draw_gpu_section(stdscr, y, x, gpu_h, snapshot, self._box_width, gap, gpu_compact)

        # Draw GPU processes section
        y = self._draw_gpu_processes_section(stdscr, y, x, height, snapshot, self._box_width, gap)

        # Footer
        footer = f" Refresh: {REFRESH_INTERVAL}s | q:quit r:rate h:help ←/→:process scroll "
        if len(footer) > width - 1:
            footer = " q:quit r:rate h:help ←/→:scroll "
        if len(footer) > width - 1:
            footer = " q:quit h:help "
        self._safe_addstr(
            stdscr, height - 1, 0, footer.ljust(width - 1)[:width - 1], curses.A_REVERSE,
        )

        stdscr.refresh()
    
    def run(self) -> None:
        """
        Main application loop.
        
        Initializes curses, sets up colors, enters main loop with
        auto-refresh and keyboard input handling.
        
        Keybindings:
            q/Q - Quit
            r/R - Cycle refresh rate (0.5/1/2/5/10/30/60s)
            h/H - Show help
            ←/→ - Horizontally scroll GPU process table command column
        """
        stdscr = curses.initscr()
        
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(COLOR_TITLE, curses.COLOR_WHITE, -1)
        curses.init_pair(COLOR_MEMORY, curses.COLOR_GREEN, -1)
        curses.init_pair(COLOR_SWAP, curses.COLOR_YELLOW, -1)
        curses.init_pair(COLOR_CPU, curses.COLOR_CYAN, -1)
        curses.init_pair(COLOR_VRAM, curses.COLOR_MAGENTA, -1)
        curses.init_pair(COLOR_POPUP, curses.COLOR_WHITE, curses.COLOR_BLUE)  # White on blue
        curses.init_pair(COLOR_MEM_CACHE, curses.COLOR_CYAN, -1)
        curses.init_pair(COLOR_MEM_FREE, curses.COLOR_WHITE, -1)
        
        curses.cbreak()
        curses.noecho()  # keep typed keys off-screen (mirrors the C port)
        stdscr.keypad(True)
        # Use timeout instead of nodelay to avoid blocking on input
        # getch() will return -1 after 50ms if no input
        stdscr.timeout(50)
        
        # Handle terminal resize
        signal.signal(signal.SIGWINCH, self._on_resize)
        
        # Start background stats updater thread
        self._stats_thread = threading.Thread(target=self._stats_updater_thread, daemon=True)
        self._stats_thread.start()
        
        # Initial stats update (wait for first update to complete)
        self._stats_update_event.set()
        time.sleep(0.5)

        last_refresh = time.monotonic()
        
        try:
            while self.running:
                current_time = time.monotonic()
                
                # Handle terminal resize: SIGWINCH forces an immediate
                # refresh, but also poll in case the signal never arrived.
                if self._resized:
                    self._resized = False
                    self._apply_resize(stdscr)
                    self._stats_update_event.set()
                    last_refresh = current_time  # Force refresh on resize
                else:
                    self._sync_terminal_size(stdscr)
                
                # Wake the collector thread (it self-throttles to REFRESH_INTERVAL)
                if current_time - last_refresh >= REFRESH_INTERVAL:
                    self._stats_update_event.set()
                    last_refresh = current_time
                
                # Draw immediately (data may be stale but update is non-blocking)
                self.draw(stdscr)
                
                key = stdscr.getch()
                
                if key == ord('q') or key == ord('Q'):
                    self.running = False
                elif key == ord('r') or key == ord('R'):
                    advance_refresh_interval()
                    self.update_stats()
                elif key == ord('h') or key == ord('H'):
                    self._show_help(stdscr)
                elif key == curses.KEY_RIGHT:
                    with self._stats_lock:
                        _gp = list(self.gpu_processes)
                    mx = self._max_process_scroll(self._box_width, _gp)
                    self.process_scroll_x = min(mx, self.process_scroll_x + 16)
                    self.draw(stdscr)
                elif key == curses.KEY_LEFT:
                    self.process_scroll_x = max(0, self.process_scroll_x - 16)
                    self.draw(stdscr)
        except KeyboardInterrupt:
            self.running = False
        finally:
            # Stop the background stats thread cleanly
            self.running = False
            if self._stats_thread is not None:
                self._stats_thread.join(timeout=2)
            try:
                curses.curs_set(1)
            except curses.error:
                pass
            curses.nocbreak()
            stdscr.keypad(False)
            curses.echo()
            curses.endwin()
            self._gpu_data_executor.shutdown(wait=False)
            # Restore the terminal: clear stale content and make the cursor visible.
            subprocess.run(['clear'], stdout=sys.stdout)
            os.write(sys.stderr.fileno(), b'\033[?25h\n')


if __name__ == "__main__":
    if '-h' in sys.argv[1:] or '--help' in sys.argv[1:]:
        print(f"Usage: {os.path.basename(sys.argv[0])} [-i|--interval SECONDS]\n"
              f"  Refresh cadence in seconds "
              f"({REFRESH_INTERVAL_MIN:g}-{REFRESH_INTERVAL_MAX:g}, "
              f"default {REFRESH_INTERVAL:g})")
        sys.exit(0)
    apply_interval_args(sys.argv[1:])

    app = TermMon()

    # Warn on macOS if no GPU monitoring tool is available
    if _IS_MACOS:
        has_macmon = shutil.which('macmon') is not None
        has_socpwrbud = shutil.which('socpwrbud') is not None
        if not has_macmon and not has_socpwrbud:
            print(
                "Note: GPU utilization will show 0% without sudo on macOS 13+.\n"
                "      For accurate readings, install macmon (recommended):\n"
                "      https://github.com/vladkens/macmon/releases",
                file=sys.stderr,
            )

    app.run()
