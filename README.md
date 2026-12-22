# termmon - Terminal System Monitor

A unified terminal-based system monitor combining `htop` (system RAM/CPU) and `nvidia-smi` (GPU/VRAM) functionality into a single dashboard.

Originally created to solve the problem of monitoring CPU/system RAM/swap and GPU/VRAM usage from one window while testing local AI models on an RTX 3090/24GB, now running on RTX A6000/48GB.

## Features

- **System Memory**: One stacked RAM bar with non-overlapping Used / Cache / Free segments (GB legend inline), so the ~90 GB hiding in buffers/file-cache is visible; Total + the kernel's Available shown separately, plus a swap bar
- **CPU Usage**: Overall and per-core real-time utilization — cores pack into up to 24 columns sized by width AND height (full cells or slim numbered cells), and every cell always keeps its utilization bar (verified on a 2-socket 80-thread box); when no plan can give every core a labeled bar in the rows left, the box collapses to one honest row — one aggregate bar per CPU socket (CPU0/CPU1/…) on multi-socket machines, otherwise a single overall bar — instead of showing a wall of unlabeled percentages or half the cores
- **CPU Temperature**: Package temperature (°C) via psutil sensor detection
- **NVIDIA GPU Monitoring**: VRAM usage, GPU utilization, temperature, power draw
- **GPU Process Tracking**: Top 5 active GPU compute processes (nvtop-style)
  - Shows PID, user, GPU memory, host memory, and command
  - Sorted by VRAM usage (descending)
- **Color-coded progress bars**: all CPU/GPU utilisation plus swap and VRAM bars use a four-tier heat gradient (green → yellow → orange → red) so saturation is readable at a glance
- **Styled panels**: section titles in bold azure and box frames in dim slate-blue
- **Fully responsive layout**: Reflows to any terminal size (nvtop-style) — resize freely, content never wraps or overwrites itself. Degrades gracefully from ultra-wide down to ~28 columns; on short terminals each GPU condenses to a single line with inline util/VRAM mini bars and the CPU grid (or its summary bar) absorbs the squeeze while the process table stays intact
- **Auto-refresh**: Updates every second by default — configurable at launch (`-i`/`--interval SECONDS`, 0.5–60) or interactively with `r`
- **Native C port (Linux + macOS)**: small ELF/Mach-O binary against `ncurses` — no Python runtime needed. On Linux, verified to render byte-identical to the Python reference (later layout improvements are documented in the Development Timeline)
- **Python reference (frozen)**: `termmon.py` is the golden reference renderer, **frozen at v1.27.0** — all further development happens on the C port only

## Requirements

### C port (Linux + macOS, default)
- `gcc` (or any C11 compiler) with ncurses (`pkg-config` locates `ncursesw`, falling back to `ncurses`)
- Linux: NVIDIA drivers with `nvidia-smi` (for GPU monitoring)
- macOS: `macmon` (recommended) or `powermetrics` for GPU utilization/power

### Python reference (Linux + macOS) — frozen at v1.27.0
Kept only as the golden-test oracle; the C port under `src/` is the sole development target from v1.27.0 onwards.
- Python 3.9+
- `psutil` (`pip3 install psutil`)
- Linux: NVIDIA drivers with `nvidia-smi` (for GPU monitoring)

### Python on macOS (Apple Silicon)
- `macmon` — **required** for accurate GPU utilization/power without sudo
  - Install: `cargo install macmon` (requires Rust toolchain)
  - Or build from source: `git clone https://github.com/vladkens/macmon && cd macmon && cargo build --release`
  - Place binary in your `PATH` (e.g., `cp target/release/macmon ~/bin/`)
- Fallbacks (if `macmon` unavailable): `socpwrbud` (no sudo, archived) or `powermetrics` (requires sudo on macOS 13+)

## Installation

```bash
cd ~/dev/termmon

# Build the native C port (Linux + macOS)
make            # -> ./termmon

# Install to ~/.local/bin
make install    # -> ~/.local/bin/termmon
termmon
```

```bash
# Or run the frozen Python reference (v1.27.0 oracle; dev happens in C)
python3 termmon.py
```

## Usage

Simply run `termmon` and watch your system resources in real-time.

### Options

- `-i SECONDS`, `--interval SECONDS`, `--interval=SECONDS` — auto-refresh cadence in seconds, clamped to 0.5–60 (default 1). Example: `termmon -i 3` refreshes every 3 seconds; the footer shows the active cadence.
- `-h`, `--help` — usage

### Keybindings

- `q` - Quit
- `r` - Cycle the refresh cadence: 0.5→1→2→5→10→30→60→0.5s (footer updates immediately)
- `h` - Show help
- `←` / `→` - Horizontally scroll the GPU process Command column

**Auto-refresh**: Every 1 second (no action needed)

## Display Layout

The layout is **fully responsive** — it reflows to whatever size your terminal is, nvtop-style. All five mockups below are real rendered output.

At 80 columns, the RAM bar is stacked (Used/Cache/Free) with the legend inline, the 16 cores pack into six slim numbered bar cells, and Util/VRAM take their own rows:

```
  termmon 1.29.0 - System Monitor | 14:32:07 | q:quit r:rate h:help

  ┌────────────────────────────────────────────────────────────────────────────┐
  │ SYSTEM MEMORY                                                              │
  │────────────────────────────────────────────────────────────────────────────│
  │ Mem: ███████████████████ Used:  12.5 GB | Cache:   2.4 GB | Free:   0.5 GB │
  │ Total:   15.4 GB | Available:    2.9 GB                                    │
  └────────────────────────────────────────────────────────────────────────────┘
  ┌────────────────────────────────────────────────────────────────────────────┐
  │ CPU: 16 Cores | Usage: 23.4% | Temp: 46°C                                  │
  │────────────────────────────────────────────────────────────────────────────│
  │ 0:  ░░░░░░  3:  █░░░░░  6:  ██░░░░░  9:  ████░░░  12: █████░░  15: █░░░░░░ │
  │ 1:  █░░░░░  4:  █░░░░░  7:  ███░░░░  10: ████░░░  13: ██████░              │
  │ 2:  █░░░░░  5:  ██░░░░  8:  ███░░░░  11: █████░░  14: ██████░              │
  └────────────────────────────────────────────────────────────────────────────┘
  ┌────────────────────────────────────────────────────────────────────────────┐
  │ GPUs                                                                       │
  │────────────────────────────────────────────────────────────────────────────│
  │ GPU 0: NVIDIA RTX A6000 | Util: 80.0% | Temp: 59°C | Power: 110.0W         │
  │ Util:████████████████░░░░   80.0%                                          │
  │ VRAM:█████████████████░░░  42.8GB/48.0G  89.1%                             │
  └────────────────────────────────────────────────────────────────────────────┘
  ┌────────────────────────────────────────────────────────────────────────────┐
  │ GPU PROCESSES  ←/→ scroll 0                                                │
  │────────────────────────────────────────────────────────────────────────────│
  │ PID     USER     DEV TYPE   GPU  GPU MEM    CPU HOST MEM Command           │
  │────────────────────────────────────────────────────────────────────────────│
  │ 54321   iforevan 0   C       --   39506M  12.0%    7768M llama-server --ho │
  └────────────────────────────────────────────────────────────────────────────┘
  Refresh: 1s | q:quit r:rate h:help ←/→:process scroll
```

Shrink to 50 columns and the box narrows with the terminal, bars shorten, the core grid gives way to the single overall CPU bar (no cell could keep a labeled bar at this width — one honest bar beats a wall of bare percentages), each GPU condenses to a single line with an inline util mini bar, and the footer compacts — no wrapping, no overwritten content:

```
  termmon 1.29.0 | 14:32:07

  ┌──────────────────────────────────────────────┐
  │ SYSTEM MEMORY                                │
  │──────────────────────────────────────────────│
  │ Mem: █████████████ U 12.5 | C  2.4 | F  0.5G │
  └──────────────────────────────────────────────┘
  ┌──────────────────────────────────────────────┐
  │ CPU: 16 Cores | Usage: 23.4% | Temp: 46°C    │
  │──────────────────────────────────────────────│
  │ CPU: ████░░░░░░░░░░░░░░░░  23.4%             │
  └──────────────────────────────────────────────┘
  ┌──────────────────────────────────────────────┐
  │ GPUs                                         │
  │──────────────────────────────────────────────│
  │ GPU 0: NVIDIA RTX A6000 | Util: ████░░  80.0%│
  └──────────────────────────────────────────────┘
  ┌──────────────────────────────────────────────┐
  │ GPU PROCESSES  ←/→ scroll 0                  │
  │──────────────────────────────────────────────│
  │ PID     USER     DEV TYPE   GPU  GPU MEM    C│
  │──────────────────────────────────────────────│
  │ 54321   iforevan 0   C       --   39506M  12 │
  └──────────────────────────────────────────────┘

  q:quit r:rate h:help ←/→:scroll
```

On short terminals (Termius on an iPad, 34 rows here) the blank rows between sections disappear and the cores pack into three narrower columns, so every core stays visible while the GPU process table keeps its space:

```
  termmon 1.29.0 - System Monitor | 14:32:07 | q:quit r:rate h:help

  ┌──────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │ SYSTEM MEMORY                                                                                            │
  │──────────────────────────────────────────────────────────────────────────────────────────────────────────│
  │ Mem: ████████████████████ Used:  12.5 GB | Cache:   2.4 GB | Free:   0.5 GB                              │
  │ Total:   15.4 GB | Available:    2.9 GB                                                                  │
  │ Swap:████████████░░░░░░░░  2.7/ 4.3GB  62.5%                                                             │
  └──────────────────────────────────────────────────────────────────────────────────────────────────────────┘
  ┌──────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │ CPU: 16 Cores | Usage: 23.4% | Temp: 46°C                                                                │
  │──────────────────────────────────────────────────────────────────────────────────────────────────────────│
  │ Core 0:  ░░░░░░░░░░░░░░░░░   0.0%  Core 6:  ███████░░░░░░░░░░  42.0%  Core 12: ███████████████░░░  84.0% │
  │ Core 1:  █░░░░░░░░░░░░░░░░   7.0%  Core 7:  ████████░░░░░░░░░  49.0%  Core 13: ████████████████░░  91.0% │
  │ Core 2:  ██░░░░░░░░░░░░░░░  14.0%  Core 8:  █████████░░░░░░░░  56.0%  Core 14: █████████████████░  98.0% │
  │ Core 3:  ███░░░░░░░░░░░░░░  21.0%  Core 9:  ██████████░░░░░░░  63.0%  Core 15: █░░░░░░░░░░░░░░░░░   5.0% │
  │ Core 4:  ████░░░░░░░░░░░░░  28.0%  Core 10: ███████████░░░░░░  70.0%                                     │
  │ Core 5:  █████░░░░░░░░░░░░  35.0%  Core 11: █████████████░░░░  77.0%                                     │
  └──────────────────────────────────────────────────────────────────────────────────────────────────────────┘
  ┌──────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │ GPUs                                                                                                     │
  │──────────────────────────────────────────────────────────────────────────────────────────────────────────│
  │ GPU 0: NVIDIA RTX A6000 | Util: 80.0% | Temp: 59°C | Power: 110.0W                                       │
  │ Util:████████████████░░░░   80.0%  VRAM:█████████████████░░░  42.8GB/48.0G  89.1%                        │
  └──────────────────────────────────────────────────────────────────────────────────────────────────────────┘
  ┌──────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │ GPU PROCESSES  ←/→ scroll 0                                                                              │
  │──────────────────────────────────────────────────────────────────────────────────────────────────────────│
  │ PID     USER     DEV TYPE   GPU  GPU MEM    CPU HOST MEM Command                                         │
  │──────────────────────────────────────────────────────────────────────────────────────────────────────────│
  │ 54321   iforevan 0   C       --   39506M  12.0%    7768M llama-server --host 127.0.0.1 --port 8080 -c 16 │
  └──────────────────────────────────────────────────────────────────────────────────────────────────────────┘

  Refresh: 1s | q:quit r:rate h:help ←/→:process scroll
```

On a many-thread machine — here 2 sockets × 20 cores / 40 threads = 80 logical CPUs at 120 columns — the cores pack into as many columns as fit (six here, in slim numbered cells), so every thread stays visible instead of tails of columns going missing:

```
 --- /home/iforevans/dev/termmon/termmon at 120x44 ---
  termmon 1.29.0 - System Monitor | 14:32:07 | q:quit r:rate h:help

  ┌────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │ SYSTEM MEMORY                                                                                                      │
  │────────────────────────────────────────────────────────────────────────────────────────────────────────────────────│
  │ Mem: ████████████████████ Used: 120.5 GB | Cache:  40.2 GB | Free:  96.3 GB                                        │
  │ Total:  257.0 GB | Available:  130.0 GB                                                                            │
  │ Swap:█░░░░░░░░░░░░░░░░░░░  0.5/ 8.0GB   6.2%                                                                       │
  └────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
  ┌────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │ CPU: 80 Cores | Usage: 23.4% | Temp: 46°C                                                                          │
  │────────────────────────────────────────────────────────────────────────────────────────────────────────────────────│
  │ 0:  ░░░░░░   0.0%  14: █████░  98.0%  28: █████░  96.0%  42: █████░  94.0%  56: ██████░  92.0%  70: ██████░  90.0% │
  │ 1:  █░░░░░   7.0%  15: █░░░░░   5.0%  29: █░░░░░   3.0%  43: █░░░░░   1.0%  57: ██████░  99.0%  71: ██████░  97.0% │
  │ 2:  █░░░░░  14.0%  16: █░░░░░  12.0%  30: █░░░░░  10.0%  44: █░░░░░   8.0%  58: █░░░░░░   6.0%  72: █░░░░░░   4.0% │
  │ 3:  █░░░░░  21.0%  17: █░░░░░  19.0%  31: █░░░░░  17.0%  45: █░░░░░  15.0%  59: █░░░░░░  13.0%  73: █░░░░░░  11.0% │
  │ 4:  █░░░░░  28.0%  18: █░░░░░  26.0%  32: █░░░░░  24.0%  46: █░░░░░  22.0%  60: █░░░░░░  20.0%  74: █░░░░░░  18.0% │
  │ 5:  ██░░░░  35.0%  19: █░░░░░  33.0%  33: █░░░░░  31.0%  47: █░░░░░  29.0%  61: █░░░░░░  27.0%  75: █░░░░░░  25.0% │
  │ 6:  ██░░░░  42.0%  20: ██░░░░  40.0%  34: ██░░░░  38.0%  48: ██░░░░  36.0%  62: ██░░░░░  34.0%  76: ██░░░░░  32.0% │
  │ 7:  ██░░░░  49.0%  21: ██░░░░  47.0%  35: ██░░░░  45.0%  49: ██░░░░  43.0%  63: ██░░░░░  41.0%  77: ██░░░░░  39.0% │
  │ 8:  ███░░░  56.0%  22: ███░░░  54.0%  36: ███░░░  52.0%  50: ███░░░  50.0%  64: ███░░░░  48.0%  78: ███░░░░  46.0% │
  │ 9:  ███░░░  63.0%  23: ███░░░  61.0%  37: ███░░░  59.0%  51: ███░░░  57.0%  65: ███░░░░  55.0%  79: ███░░░░  53.0% │
  │ 10: ████░░  70.0%  24: ████░░  68.0%  38: ███░░░  66.0%  52: ███░░░  64.0%  66: ████░░░  62.0%                     │
  │ 11: ████░░  77.0%  25: ████░░  75.0%  39: ████░░  73.0%  53: ████░░  71.0%  67: ████░░░  69.0%                     │
  │ 12: █████░  84.0%  26: ████░░  82.0%  40: ████░░  80.0%  54: ████░░  78.0%  68: █████░░  76.0%                     │
  │ 13: █████░  91.0%  27: █████░  89.0%  41: █████░  87.0%  55: █████░  85.0%  69: █████░░  83.0%                     │
  └────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
  ┌────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │ GPUs                                                                                                               │
  │────────────────────────────────────────────────────────────────────────────────────────────────────────────────────│
  │ GPU 0: NVIDIA RTX A6000 | Util: 80.0% | Temp: 59°C | Power: 110.0W                                                 │
  │ Util:████████████████░░░░   80.0%  VRAM:█████████████████░░░  42.8GB/48.0G  89.1%                                  │
  │────────────────────────────────────────────────────────────────────────────────────────────────────────────────────│
  │ GPU 1: NVIDIA RTX A6000 | Util: 12.0% | Temp: 44°C | Power: 72.0W                                                  │
  │ Util:██░░░░░░░░░░░░░░░░░░   12.0%  VRAM:████░░░░░░░░░░░░░░░░  11.9GB/48.0G  24.8%                                  │
  └────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
  ┌────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │ GPU PROCESSES  ←/→ scroll 0                                                                                        │
  │────────────────────────────────────────────────────────────────────────────────────────────────────────────────────│
  │ PID     USER     DEV TYPE   GPU  GPU MEM    CPU HOST MEM Command                                                   │
  │────────────────────────────────────────────────────────────────────────────────────────────────────────────────────│
  │ 54321   iforevan 0   C       --   39506M  12.0%    7768M llama-server --host 127.0.0.1 --port 8080 -ngl 99         │
  └────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
  Refresh: 1s | q:quit r:rate h:help ←/→:process scroll
```

The same 80-thread box squeezed to 26 rows shows the short-terminal fallbacks: a full core grid can never fit at this height, so the CPU box collapses to a single row — on this 2-socket machine one aggregate bar per CPU (CPU0/CPU1; the overall figure stays in the box title), on a single-socket machine one overall bar — rather than drawing a grid with cores missing; each GPU drops to one line with inline util/VRAM mini bars; the memory box and the process table still render in full:

```
 --- /home/iforevans/dev/termmon/termmon at 115x26 ---
  termmon 1.29.0 - System Monitor | 14:32:07 | q:quit r:rate h:help

  ┌───────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │ SYSTEM MEMORY                                                                                                 │
  │───────────────────────────────────────────────────────────────────────────────────────────────────────────────│
  │ Mem: ████████████████████ Used: 120.5 GB | Cache:  40.2 GB | Free:  96.3 GB                                   │
  └───────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
  ┌───────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │ CPU: 80 Cores | Usage: 23.4% | Temp: 46°C                                                                     │
  │───────────────────────────────────────────────────────────────────────────────────────────────────────────────│
  │ CPU0: █████████░░░░░░░░░░░  46.5% | CPU1: █████████░░░░░░░░░░░  49.0%                                         │
  └───────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
  ┌───────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │ GPUs                                                                                                          │
  │───────────────────────────────────────────────────────────────────────────────────────────────────────────────│
  │ GPU 0: NVIDIA RTX A6000 | Util: ████████░░  80.0% | VRAM: ████████░░ 42.8/48.0G | Temp: 59°C | Power: 110.0W  │
  │ GPU 1: NVIDIA RTX A6000 | Util: █░░░░░░░░░  12.0% | VRAM: ██░░░░░░░░ 11.9/48.0G | Temp: 44°C | Power: 72.0W   │
  └───────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
  ┌───────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │ GPU PROCESSES  ←/→ scroll 0                                                                                   │
  │───────────────────────────────────────────────────────────────────────────────────────────────────────────────│
  │ PID     USER     DEV TYPE   GPU  GPU MEM    CPU HOST MEM Command                                              │
  │───────────────────────────────────────────────────────────────────────────────────────────────────────────────│
  │ 54321   iforevan 0   C       --   39506M  12.0%    7768M llama-server --host 127.0.0.1 --port 8080 -ngl 99    │
  └───────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
  Refresh: 1s | q:quit r:rate h:help ←/→:process scroll
```

Below ~24 columns termmon shows a "Terminal too small" notice rather than rendering a mangled dashboard.

## Color Scheme

- 🟢 **Green**: Used RAM (stacked bar segment) / first quarter of every gradient bar
- 🔵 **Cyan**: RAM held as Cache (buffers + page cache + reclaimable slab; includes tmpfs/shared pages, so not fully reclaimable)
- ⚪ **White**: Free RAM (stacked bar segment)
- 🟡 **Yellow**: Second quarter of the gradient bars
- 🟠 **Orange**: Third quarter of the gradient bars (xterm color 208; falls back to yellow on 8-color terminals)
- 🔴 **Red**: Top quarter of the gradient bars / error messages
- 🩵 **Azure**: Box section titles, bold (xterm color 45 ≈ RGB 0,224,255; falls back to bold cyan below 256 colors)
- 🟦 **Slate-blue**: Box frames — borders, rules and corners (xterm color 60 ≈ RGB 95,95,135; terminal default below 256 colors)
- 🌑 **Blue status bars**: Header and footer are full-width panels on a deep-blue ground (xterm 17 ≈ RGB 0,0,95) carrying light periwinkle text: the brand and key glyphs (`q`, `r`, `h`, `←/→`) bold xterm 189 (RGB 215,215,255); key labels and the clock slate-cyan xterm 109 (RGB 135,175,175); the `Refresh:` status and `|` separators a dimmer xterm 66 (RGB 95,135,135). Below 256 colors the bars fall back to reverse video.

Every single-value gauge bar — CPU utilisation (overall, per-socket, per-core), GPU utilisation (full and compact mini), swap, and VRAM — is painted as a heat gradient: each filled cell takes the color of the quarter of the bar's scale it sits in — first 25% green, 26-50% yellow, 51-75% orange, 76-100% red. A 40% bar shows green sliding into yellow; only a near-saturated bar turns red. The stacked Used/Cache/Free memory bar keeps its fixed semantic colors: its segments are the legend's color key, and Cache/Free are composition, not load. Panel chrome complements the data: bold azure section titles sit inside dim slate-blue frames, while every gauge and value keeps its existing palette.

## Use Cases

### Local LLM Inference
- Monitor VRAM usage while running llama.cpp, text-generation-webui, etc.
- Track GPU utilization during inference
- Watch power draw and temperature for thermal management
- See which processes are using GPU memory

### System Diagnostics
- Quick overview of system health
- Identify memory pressure or swap usage
- Monitor per-core CPU load for debugging

### Development
- Keep an eye on resources while building/training models
- Single-window monitoring (no more multiple terminals!)

## Technical Details

- **Built with**: C + ncursesw (native Linux port, `src/`); the Python reference uses curses + psutil (`termmon.py`)
- **Dependencies**: C build: a C11 compiler + ncursesw (auto-detected via `pkg-config`); Python reference: `psutil`
- **Golden reference testing**: the C renderer is verified byte-identical to the Python renderer on frozen data (`tests/test_golden.py`), with one documented divergence: the C CPU box never draws label-less micro-percentage cells where the frozen oracle does (see v1.29.0), pinned by a dedicated invariant test
- **Platform detection**: Auto-detects Linux (NVIDIA) or macOS (Apple Silicon) — the C port runs natively on both; the Python reference stays as the golden oracle
- **GPU Detection**: `nvidia-smi` on Linux; `macmon` (preferred) or `powermetrics` on macOS, GPU model/core count via `hw.gpu.model` or `system_profiler`
- **macOS GPU**: Two-tier fallback — `macmon` (actively maintained, no sudo), `powermetrics` (requires sudo on macOS 13+); UMA-aware rendering (core count + "shared w/ system memory" instead of a VRAM bar)
- **CPU Stats**: Linux reads per-core deltas from `/proc/stat`; macOS uses `host_processor_info` tick deltas; Python uses psutil (cross-platform)
- **Memory Stats**: Linux reads `/proc/meminfo` directly — `Cache = Buffers + Cached + SReclaimable`, `Used = Total − Free − Cache` (so Used + Cache + Free == Total); `MemAvailable` is shown beside the bar, never as a segment. macOS reads `hw.memsize` + `host_statistics64` — `Used = active + wired`, `Free = free_count`, cache absorbs the remainder (mirrors psutil's macOS accounting, verified against it). Other platforms use psutil (its Linux `.cached` already folds in SReclaimable, so mixing both would double-count)
- **Process Info**: Linux parses `/proc/[pid]/{stat,status,cmdline}` with jiffies-delta CPU%; macOS uses `libproc`/`proc_pidinfo` with mach-tick delta CPU% (top-N by host RSS as the UMA proxy for GPU activity); Python uses psutil.Process()
- **Refresh Rate**: 1 second by default — launch with `-i`/`--interval SECONDS` (0.5–60), or cycle presets (0.5/1/2/5/10/30/60s) live with the `r` key
- **Layout**: Adaptive box width (`min(156, terminal_width - 2)`), computed bar widths, and per-section two-column/single-column breakpoints. Vertical space is handed out by absolute bottom limits: each section may use everything down to the exact minimum its lower neighbours still need, so slack is never stranded between boxes. The per-core grid packs into up to 24 columns chosen from *both* width and height across bar-bearing cell tiers (full `Core 79:` cells → slim numbered labels + decimal % → integer % → bar only → bare `N:` + ≥3-block bar); a grid is drawn only when its planned cells all keep a real bar in the rows available — the plan is validated against the renderer's own width split, so cells can never silently degrade into label-less micro percentages. When no such grid fits, the CPU box shows one row instead of clipping: on multi-socket boxes (topology from sysfs `physical_package_id`, or `PKG` fixture lines) that row is one aggregate bar per socket — all sockets or none, the overall figure stays in the box title; otherwise it is the overall usage bar. On short terminals each GPU renders as one line with inline util/VRAM mini bars (the drop-to-fit order under pressure: Power, then Temp, then VRAM). All drawing goes through a single bounds-clipping `_safe_addstr()` helper
- **Resize handling**: `SIGWINCH` triggers a kernel `TIOCGWINSZ` query (not the stale curses `getmaxyx()` cache), then `resizeterm()` + `clear()`

## Testing

One command runs everything:

```bash
make test
```

Which covers the layout, collector, golden, responsive, memory, and PTY harnesses; all must be clean after any change to the draw or collection path.

```bash
# C unit tests — pure layout math (bar widths, largest-remainder stacking,
# UTF-8 clipping, process-table geometry): tests/test_layout.c
./tests/test_layout

# Collector/parser/subprocess regression tests: tests/test_collect.c
./tests/test_collect

# Golden screen diff — C port vs Python oracle on identical frozen data
# (9 dashboard sizes 28–120 cols + 5 help-popup sizes, byte-identical
#  except the documented CPU-box divergence, which has its own invariant)
python3 tests/test_golden.py

# MockStdscr sweep — 2,820 configs (widths 20-160 x 5 heights x NVIDIA/UMA x 2 scroll offsets)
python3 tests/test_responsive_layout.py

# Stacked Used/Cache/Free accounting, largest-remainder rounding, live meminfo
python3 tests/test_mem_stacking.py

# Real PTY + curses, parsed with pyte — 9 static sizes and 5 live SIGWINCH
# resizes; drives the Python oracle by default or any binary via --bin
python3 tests/test_pty_layout.py                    # requires: pip3 install pyte
python3 tests/test_pty_layout.py --bin ./termmon    # the C port, live data
python3 tests/test_pty_layout.py --show 80
```

The C golden harness feeds both renderers the same fixture (`TERMMON_FIXTURE=…`) and diffs the pyte-parsed screen row-for-row — the strongest guarantee the port is behaviourally identical. **The Python oracle is frozen at v1.27.0**: these harnesses pin C behaviour to it from here on; if a future C layout change intentionally diverges, update or retire the golden comparison rather than editing `termmon.py`. The mock suite asserts no write lands outside the terminal grid and that box edges stay consistent. The PTY suite is the one that catches resize bugs — a mock harness never fires `SIGWINCH`, so it cannot detect stale curses geometry.

## Development Timeline

### v1.33.3 (2026-12-22) — review follow-up: documentation and test hygiene
- Documented that relevant layout and process-table helpers measure and return
  terminal cells rather than bytes.
- Updated stale UTF-8/span and process-scroll comments to describe the current
  cell-aware behavior.
- Removed a format-truncation warning from the collector bounds test under
  sanitizer builds.
- No runtime behavior or layout changes were intended.

### v1.33.2 (2026-12-22) — collector and terminal-layout correctness
- Linux CPU accounting no longer counts guest time twice and handles counter
  resets or inconsistent idle deltas without wrapping percentages.
- GPU rows remain visible when temperature or power is unsupported; required
  memory and utilization fields must still be valid, finite numbers.
- UTF-8 layout operations now measure terminal cells for wide and combining
  text without splitting codepoints, and process scrolling clamps to the last
  offset that renders command cells.
- Numeric formatting is locale-independent, with stricter golden, layout,
  collector, and PTY regression coverage.

### v1.33.1 (2026-12-21) — collector correctness and shutdown hardening
- GPU parsing now checks the array bound before writing, preventing an
  out-of-bounds write when more than eight GPUs are reported.
- Linux GPU-process CPU percentages now parse the state token and sum the
  correct `utime`/`stime` fields from `/proc/PID/stat` instead of reporting
  zero.
- Subprocess capture now has bounded reading and reaping, observes shutdown
  between short poll slices, and lets each command caller kill and reap its
  own child. The collector is joined without stale-PID signalling or a
  detached-worker fallback; refresh-cadence access is mutex-protected.
- Added `tests/test_collect.c` for GPU bounds, proc-stat parsing, normal
  capture, EOF timeout, and shutdown cancellation. `make test` now runs this
  collector harness alongside the existing suites.

### v1.33.0 (2026-12-15) — the header and footer join the palette
The top and bottom status bars are now full-width panels on a deep-blue ground (xterm 17) carrying light periwinkle text — the brand and key glyphs (`q`, `r`, `h`, `←/→`) bold xterm 189, key labels and the clock slate-cyan xterm 109, and a dimmer status tone for `Refresh:` and the `|` separators xterm 66. On a 256-color terminal these are the exact palette slots the companion dashboard resolves its footer to, so the two apps match key-for-key. Bar text is byte-identical to before (golden tests unaffected); terminals without 256 colors keep the old reverse-video bars.

### v1.32.0 (2026-12-04) — azure titles, slate-blue frames
- **Azure section titles + slate-blue frames** (user request): the four box titles (SYSTEM MEMORY, CPU, GPU, GPU PROCESSES) render bold azure — xterm-256 color 45 ≈ RGB(0,224,255) — and the box chrome (borders, rules, corners) renders in xterm-256 color 60 ≈ RGB(95,95,135), a blue-tinted slate chosen over the luminance-closest neutral grey in a live A/B. Below 256 colors the titles fall back to bold cyan and frames to the terminal default.
- Titles are overlaid in color onto the plain full-width row so only the title text is accented; `box_footer` repaints each finished box's side rails, because content rows stamp their own `│` and would otherwise leave the frame half-colored. `COLOR_HEADER`/`COLOR_BORDER` pairs in `termmon.h`; ncurses truecolor pairs are unavailable on stock Ubuntu ncurses (`init_extended_pair` returns ERR), hence palette indices. Raw-PTY attribute-grid audit: every frame cell 60, every title 45-bold, data colors untouched.

### v1.31.0 (2026-12-03) — the gradient reaches swap and VRAM
- **Swap and VRAM bars join the heat gradient** (user request; v1.30.0 scoped it to CPU/GPU util): the swap bar, both full-size VRAM bars (two-column and solo) and the compact-line VRAM mini bar now color their filled cells by position — first 25% of the bar's cells green, 26-50% yellow, 51-75% orange, 76-100% red — exactly like the utilisation bars. The stacked Used/Cache/Free memory bar deliberately keeps its fixed colors: its segments are the legend's color key, and Cache/Free are composition, not load. Magenta is no longer used anywhere; the `COLOR_VRAM` pair stays defined for future theming. Golden parity untouched (tests compare text, not attributes).

### v1.30.0 (2026-12-03) — utilisation bars go heat-gradient
- **Four-tier bar colors** (user request): every CPU and GPU utilisation bar — the overall bar, the per-socket summary bars, every core-grid cell, the full GPU `Util:` bar (incl. UMA) and the compact-line mini bar — now colors its filled cells by position in the bar's scale: first 25% of the cells green, 26-50% yellow, 51-75% orange, 76-100% red. A bar's value decides how far along the scale it reaches, so low usage renders green and only near-saturation turns red. Memory, swap and VRAM bars keep their existing colors. Orange is xterm color 208 on 256-color terminals, falling back to yellow (bold) on 8-color ones. Golden parity untouched — the tests compare rendered text, not attributes; all nine sizes byte-identical.

### v1.29.1 (2026-12-03) — the 80-core grid survives the 3-process reserve
- **Grid collapse on a real 158×38 SSH session** (user report, mac + `stty` 38 158): the CPU box degraded to the `CPU0/CPU1` socket-summary line even though the terminal was wide. Two compounding causes, each invisible in the fixtures used so far: (1) the box width is capped (`MAX_BOX_WIDTH`), so 38 of the terminal's 158 columns went unused and the bar-tier grid topped out at 10 columns; (2) the process-table reserve scales with the gpu-process count (`7 + min(n_procs, 3)`), and a third process costs exactly the 2 rows the 80-core grid still needed — the fixtures only ever carried one process. With 6 rows available the grid needs 14 columns > 10 cap, the v1.29.0 gate returned 0, and the summary fallback fired.
- **`MAX_BOX_WIDTH` 120 → 156**: at 158 columns the box now uses `bw=156`, where the bar tier fits exactly 14 columns — the full 80-core grid at 6 rows with real 5-block bars. Terminals ≤122 columns are untouched; ultra-wide monitors keep a bounded box.
- **Slim rung below the bar tier**: when even the raised cap cannot pack enough columns (e.g. 132 or 120 columns: bar tier caps at 11/10, still short of 14), the gate now accepts 6-wide cells — an unpadded `79:` label plus a ≥3-block bar — instead of collapsing to the summary. Cells stay labeled with a live bar; the micro wall stays banned. `core_cell()` gained the matching rung (widths 6–8: bare `N:` + bar, no percentage), and the micro branch now only fires below 6 columns.
- **Regression harness**: `test_fx80_grid_no_summary_collapse` renders an 80-core / 2-socket / 2-GPU / **3-process** fixture at 158×38, 132×38 and 120×38 and asserts all 80 core labels appear with no socket-summary row — verified to fail on the v1.29.0 binary. Layout unit tests extended for the slim rung (7 rows → 12 columns, 3 rows → still summary, 132-col → 14 columns). Golden parity untouched: all nine sizes stay byte-identical to the frozen oracle.
- All six harnesses green; deployed and live-verified at 158×38 with the 3-process fixture.

### v1.29.0 (2026-12-02) — the CPU box never shows a wall of bare percentages
- **No more micro-percentage grids** (user report from Blink on iPad, 38×132): the CPU box rendered *only* label-less `23%` cells — no bars, no core numbers. Root cause: the column ladder accepted a plan whenever "all cores fit", but its width test (`cell·(n+1) + gap·n` ≤ content) is optimistic versus how the renderer actually splits the width (`floor((content − gaps)/n)` per cell, leftmost binds) — under row pressure the plan overshot and `core_cell()` fell through every degrade stage into the micro cell. Fix: the renderer now plans with `cpu_core_columns_bar_tier()`, which validates against the real split and only accepts grids where **every** cell keeps a "N:" label + a ≥5-block bar; if no such grid fits the rows left, the box draws the (v1.28) socket-summary line instead. The micro tier is gone from the render path. On the reporter's size the box now shows a labelled bar grid or one aggregate bar per socket — never a percentage wall; roomy layouts are untouched.
- **Frozen-oracle divergence, documented**: the oracle still paints micro grids at two short golden sizes (60×28, 50×26). `tests/test_golden.py` compares strictly above the CPU box and below it whenever the boxes differ, and a new `test_cpu_grid_invariant` pins the C-side rule (every CPU-box row carries a core label or is the summary bar) at all golden sizes. All other sizes stay byte-identical.
- The vertical-budget reservation deliberately stays on its v1.28 number: deeper CPU reservations were tried and starved the memory box into emptiness at short heights — the grid grows into slack via the bottom-limit scheme instead.
- All six harnesses green; live-verified through a PTY at 132×38 / 132×44 with an 80-core / 2-socket / 2-GPU fixture, plus 80×30 / 60×28 / 50×26 / 40×26.

### v1.28.0 (2026-12-01) — first C-only release (Python stays at 1.27.0)
- **Per-socket CPU summary line**: the single-row CPU fallback (v1.27.0) had room to spare on wide terminals, so on multi-socket boxes it now shows one aggregate bar per CPU socket (`CPU0: <bar> <pct> | CPU1: …`) instead of a single overall bar — each bar the mean usage of that socket's logical cores, colored like the old total bar; the overall figure was already in the box title, so no third bar is needed. Sockets come from sysfs `physical_package_id` (collected once, cached with the SMT topology) or `PKG <logical> <socket>` fixture lines. All-or-nothing like the core grid: if every socket can't get a 4-block bar the indicators drop entirely and the row is the plain aggregate; single-socket machines are unchanged.
- **Frozen-oracle accommodation**: the golden harness now blanks the title's version number (like the clock), so C releases can move ahead of the frozen v1.27.0 Python oracle without breaking byte-parity. The parity fixtures carry no `PKG` lines, so the new socket path stays pixel-identical C-vs-Python wherever both render.
- All six harnesses green; live-verified on the 2-socket / 80-thread box at 115×26 and 80×26 (bar tier shrinks 8→4 as width tightens).

### v1.27.0 (2026-12-01) — **last release mirrored in the Python reference**
- **Short-terminal redesign** (verified live on the 80-thread / 2×A6000 box at its real 115×26 terminal, where the CPU box used to render empty): the per-section height budgets in `draw()` were replaced by absolute bottom limits — every section may draw down to the exact minimum the sections below still need, and a section that ends early passes its slack on automatically. This alone reclaimed the stranded rows that had been starving the CPU and GPU boxes.
- **Compact GPU lines**: when full GPU rows cannot fit, each GPU renders as a single line — `GPU 0: <name> | Util: <mini bar> 80.0% | VRAM: <mini bar> 42.8/48.0G | Temp | Power` — with the mini bars colour-overlaid like the full gauges. Under width pressure segments drop in order Power → Temp → VRAM, and the mini bar shrinks from 10 to 6 blocks on tight boxes so Util always survives.
- **CPU grid: honest or gone**: the physical-core collapse experiment is out. The thread grid draws only when *all* cores fit; otherwise the CPU box shows a single `CPU: <bar> <pct>` summary row. A partial grid that silently omits cores reads as broken, so we prefer the honest one-liner.
- **Micro cell tier + wider grids**: `cpu_core_columns()` gained a fifth tier (bare `23%` cells, 3 columns wide) and the column cap went 10 → 24, so wide-but-short terminals can still show a complete core grid.
- **`gpu_full` reservation fix**: below 84 columns the Util and VRAM bars stack, so each GPU costs three rows, not two — the old `3n+3` formula under-reserved that and crushed the last process row at 50 cols. Reservations now follow the real row counts.
- **Python reference frozen**: `termmon.py` was mirrored byte-for-byte one final time (golden C-vs-Python identical at 115×26, 110×34/30/38, 120×40, 80×30, 50×26, 28×20 on the 80-thread dataset). From v1.27.0 forward all development happens on the C port only; the file stays in-tree as the golden oracle.

### v1.26.0 (2026-11-10)
- **No more invisible cores on many-thread machines**: the per-core grid splits cores *column-major* (column c holds cores `[c*rows, (c+1)*rows)`), so when the height budget ran out mid-grid it silently hid one tail slice per column — on a new 2-socket box (80 threads) the 3-column mode dropped cores 17–26, 44–53 and 71–79 entirely. Column count is now chosen from *both* dimensions by a pure helper (`cpu_core_columns()` in layout.c, mirrored in the Python oracle): start from what the width allows, then add columns while the rows don't fit the height budget and another cell still fits — full cells first ("Core 79:" + ≥5-block bar + decimal %), then slim cells (bare "79:" label), then last-resort cells with an integer percentage (the existing per-cell degrade ladder already trimmed labels/percentages *within* a cell; the column count now follows the same tiers). Ladder generalized 1/2/3 → 1–8 columns; wide roomy terminals still render 2 columns with 20-block bars exactly as before. Verified live on the 80-thread / 2×A6000 machine: 132×44 shows all 80 cores; the old layout showed 39. Golden C-vs-Python byte-identical at all nine sizes plus new 80-core parity checks (9 sizes); new unit tests cover the tier math.

### v1.25.2 (2026-10-16)
- **Dead code and stale docs removed** (code-review follow-up): the C main loop's vestigial refresh-interval block is gone — cadence lives in the collector thread, and the block only re-stamped a timestamp nothing read; the Python reference lost its unreachable `gpu_pct` branch (the process table's GPU column is always `--`, matching the C port) plus four stale docstrings (2s refresh, 0.2s clamp floor, "Force refresh"). No behavior change.
- **Python thread hygiene**: `get_gpu_stats`/`get_gpu_processes` and their per-backend helpers no longer assign `self.gpu_data`/`self.gpu_processes` from executor threads — they return lists, and the updater thread publishes them in the single `_stats_lock`-protected swap, so the lock now genuinely guards what its docstring claims. No behavior change: golden + PTY suites byte-identical, verified end-to-end with live `nvidia-smi` data through the new path.

### v1.25.1 (2026-10-16)
- **Bounded shutdown in the C port**: quitting (`q`/Ctrl+C) while the collector was parked inside an `nvidia-smi` poll deadline blocked `stats_stop`'s `pthread_join` for the full deadline — two sequential 5s queries meant up to ~10s of frozen screen on systems with a slow or hung driver. Shutdown now mirrors the Python reference's `join(timeout=2)`: a `g_stopping` flag stops `run_cmd_capture` from spawning anything new, the in-flight child is exposed via `g_child_pid` and SIGKILLed after a 200ms grace, and the worker signals a `finished` flag on a condvar so the join wait is event-driven (200ms + 2s bound, detach as last resort). Measured with a deliberately hung `nvidia-smi`: **9.1s → 0.22s** to exit after `q`; the normal path is 20ms.
- **`make test` runs everything**: the target silently omitted `tests/test_responsive_layout.py` (2,820-config mock sweep) and `tests/test_mem_stacking.py` even though the README claimed one command covers all harnesses. Both are wired in now; all six harnesses green.
- **Python reference: `curses.noecho()`**: the C port always called `noecho()`; the Python reference never did, so ncurses transiently echoed typed keys at the cursor between frames (invisible to the golden tests, which snapshot after full redraws). One line in `run()`, restoring strict C-vs-Python behavioural parity.

### v1.25.0 (2026-10-15)
- **Short terminals: no wasted rows, three-column CPU**: the v1.24.x fixes kept the process table alive on a Termius/iPad screen but paid for it with core rows clipped (6 of 16 visible at 110×38) while blank separator rows between the boxes went unused. Two changes, identical in both implementations: (1) the one blank row between sections is dropped when the terminal is too short to show everything comfortably, and the three reclaimed rows go back into the CPU/GPU budgets — at 110×38 every core is visible again; (2) when the two-column core rows still don't fit the height left for the CPU box, cores pack into three narrower columns (gauges shorten to match), so 16 cores need 6 rows instead of 8. The compact/3-column modes trigger only under height pressure — roomy terminals render exactly as before. Golden C-vs-Python byte-identical at all nine test sizes; verified in real PTYs at 26/30/34/38 rows.

### v1.24.2 (2026-10-15)
- **Process table no longer starved on short terminals**: with the footer visible but the GPU-process rows gone (Termius on iPad at ~38 rows), the cause was vertical-space starvation, not size detection — the CPU core rows and GPU bars draw first and consumed every line, and the process section's `height - 3` guards then silently dropped its rows down to just the header. The frame now budgets bottom-up: the process table reserves its minimum viable height (chrome + up to 3 rows + footers) and the GPU section reserves enough to show every GPU in full; the CPU core rows — the most expendable content — absorb the squeeze first. GPU and process sections may now draw down to `height - 2` (the app footer needs only the last row, not three). Verified in real PTYs at 26/30/34/38 rows: process rows render at every height; golden C-vs-Python still byte-identical.

### v1.24.1 (2026-10-15)
- **Self-heal missed `SIGWINCH` (Termius/iPad bottom cut-off)**: mobile terminals sometimes change the PTY geometry without delivering `SIGWINCH` to the app — toggling the on-screen keyboard, backgrounding/foregrounding, rotating — leaving termmon laying out for a stale, taller screen so the bottom rows (GPU processes table, footer) fell below the visible viewport. Both implementations now poll `TIOCGWINSZ` every frame (one cheap ioctl) and re-sync curses only when the size actually differs; the signal handler is kept to wake input and force an immediate redraw. New PTY regression test blocks `SIGWINCH` in the child before exec, resizes, and asserts the screen re-lays out (footer pinned to the new last row) — passes for both the C binary and the Python reference.

### v1.24.0 (2026-09-24)
- **Memory labels: GiB → GB**: the stacked-RAM legend (`Used: … GB | Cache: … GB | Free: … GB`) and the `Total: … GB | Available: … GB` row now read GB, matching the dashboard's existing GB convention (VRAM/swap already display GB). Labels only — the underlying values are unchanged binary quantities (KiB/1024²). Identical in both implementations; golden tests confirm C and Python still render byte-for-byte the same.

### v1.23.0 (2026-09-24)
- **Native macOS (Apple Silicon) support in the C port**: `collect.c` now compiles and runs on Darwin — the binary is no longer Linux-only. System stats: CPU% from `host_processor_info` per-core tick deltas; memory/swap from `hw.memsize` + `host_statistics64` + `vm.swapusage`, mirroring psutil's macOS accounting (`Used = active + wired`, `Free = free_count`, cache absorbs the remainder so Used + Cache + Free == Total; values converted bytes→GiB, verified against psutil live). Apple GPU: two-tier `macmon` → `powermetrics` for util/power/temp, GPU model via `hw.gpu.model` with one-shot `system_profiler` fallback for the chip name + core count (`spdisplays_chipset`/`sppci_cores`), one-shot JSON extractors (no parser dependency). GPU processes: top-N by host RSS (UMA proxy, no privileged per-process VRAM query), user/name via `proc_pidinfo(PROC_PIDTASKALLINFO)`, args via `KERN_PROCARGS2`, CPU% via mach-tick deltas seeded across samples. UMA-aware rendering: `Apple GPU (N-core GPU)` title, "UMA: shared w/ system memory" in place of the VRAM bar, `gpu_backend_apple()` drives the section title and no-data message. NVIDIA/`/proc` paths untouched behind `#if !defined(__APPLE__)`; golden tests still exercise the Linux path. Verified live on M-series: memory matches psutil, macmon reads flow in, `mlx-serve` listed with user/host-mem/CPU%.

### v1.22.0 (2026-09-19)
- **Interactive cadence control**: the `r` key now cycles the refresh interval through presets 0.5→1→2→5→10→30→60→0.5s instead of forcing a single refresh; the footer shows the active cadence immediately (it already rendered the live interval). The pure ladder (`next_refresh_interval`) is unit-tested; golden tests press `r` in real PTYs and assert C and Python footers step identically (1 press → 2s, 2 → 5s, full loop back). Title/footer hints renamed `r:refresh` → `r:rate`; help popup line is now `r - Cycle refresh rate`. Forcing an immediate collection still happens on every `r` press (and at each new cadence); CLI `-i` remains for a fixed non-default start.
- **Cadence floor raised 0.2s → 0.5s**: the minimum for `-i`/`--interval` (and the lowest r-cycle preset) is now 0.5s — half a second is the fastest sensible cadence for an nvidia-smi-backed dashboard.

### v1.21.0 (2026-09-19)
- **Configurable refresh cadence**: `termmon -i SECONDS` / `--interval SECONDS` / `--interval=SECONDS` sets the auto-refresh interval (clamped to 0.2–60, default 1s). Implemented identically in both: the C port parses argv before curses init (global `g_refresh_interval` drives the main loop and the collector-thread throttle); the Python reference exposes `apply_interval_args()`. The footer renders the active cadence via `%g`/str-matching formatting (`Refresh: 3s`, `Refresh: 2.5s`). `-h`/`--help` prints usage; invalid or unknown arguments exit non-zero with a message in both implementations.
- **New golden cases**: `tests/test_golden.py` diffs both renderers' footers under seven interval settings (int, decimal, `=` form, both clamp bounds) and asserts C and Python reject invalid intervals identically; `tests/test_layout.c` covers `fmt_interval()`.

### v1.20.0 (2026-09-19)
- **Native C port (Linux)**: termmon is now a small C binary against `ncursesw` (`src/termmon.h`, `main.c`, `collect.c`, `layout.c`, `draw.c`) — no Python runtime. Data collection reads `/proc/stat` per-core deltas, `/proc/meminfo`, hwmon temps, and shells out to `nvidia-smi` with a poll-based deadline; GPU-process enrichment parses `/proc/[pid]` directly. The Python implementation stays in-tree as the golden reference and the macOS path.
- **Byte-identical rendering (verified)**: `tests/test_golden.py` drives both renderers with identical frozen stats (`TERMMON_FIXTURE`) in real PTYs and diffs the pyte-parsed screen — all 9 dashboard sizes (28–120 cols) and 5 help-popup sizes (including the silently-skipped tiny case) match row-for-row. Layout math is unit-tested in `tests/test_layout.c`.
- **1s refresh cadence**: `REFRESH_INTERVAL` halved from 2s to 1s in both implementations (main loop, collector thread throttle, and footer text).
- **Fidelity fixes found by the golden gate**: `wclear`→`werase` (clear-on-redraw caused a 35x output storm vs the Python diff-updates), codepoint-exact UTF-8 clipping at the box's right edge, legend separator truncation, `Refresh: 2s` string, `Power: …W` spacing.
- **Build & install**: `make` (zero warnings under `-Wall -Wextra`), `make install` to `~/.local/bin/termmon`, `make uninstall` removes it. `make test` runs unit + golden + PTY suites against both implementations.

### v1.19.0 (2026-09-11)
- **Stacked Used/Cache/Free RAM bar**: the single system-memory bar is now one stacked bar of three non-overlapping, colour-coded segments — 🟢 Used (green), 🔵 Cache (cyan), ⚪ Free (white) — with a colour-keyed legend giving each amount in GiB (inline beside the bar when it fits, otherwise on its own row), plus a `Total: … | Available: …` row and the swap bar. The point: memory held for mmap/file caching is now visible. A llama-server host could previously headline ~18 GiB "used" while ~90 GiB sat in buffers/cache.
- **Accounting from `/proc/meminfo` directly (Linux)**: `Total=MemTotal`, `Free=MemFree`, `Cache=Buffers+Cached+SReclaimable`, `Used=Total−Free−Cache` (values in the file's "kB" label are KiB, 1024 bytes each), so `Used + Cache + Free == Total` exactly. `Available=MemAvailable` is the kernel's overlapping estimate — displayed separately, never a fourth segment; `Total − Available` is deliberately *not* Used because it would overlap Cache. psutil is bypassed on Linux (its `virtual_memory().cached` already folds SReclaimable in — reusing it here would double-count); macOS/psutil fallback forces the same invariant with Cache as the remainder. Missing optional fields and transient `/proc` read failures degrade to sane zeros/fallbacks instead of crashing the refresh loop; memory collection is isolated from swap/CPU collection.
- **Exact-fit segments**: new `_stacked_segment_widths()` uses largest-remainder (Hare quota) rounding so segment widths always sum to exactly the bar width — no gap, no overlap — at every terminal size. Legend/summary/swap rows degrade by width (four label templates) and by height (drop swap, then summary, then legend on very short terminals); `MEM_TWO_COL_MIN` retired. New tests: `tests/test_mem_stacking.py`.

### v1.18.0 (2026-08-27)
- **Consistent GPU section header**: the GPU section title is now a plain `GPUs` label (backend name when no data), matching the clean style of the other section titles. Per-GPU stats moved from the right-aligned `Temp: ... Power: ...` block onto each GPU's own detail line: `GPU 0: NVIDIA RTX A6000 | Util: 80.0% | Temp: 59°C | Power: 110.0W`, with segments dropped right-to-left (Power, then Temp) for narrow boxes. Cuts one row per GPU at narrow widths and removes the duplicated name between the title and the detail line.
- **Removed `GPU_HEADER_TWO_COL_MIN` breakpoint**: no longer needed now that temp/power live inline on the GPU detail line.

### v1.17.0 (2026-08-20)
- **CPU temperature monitoring**: Added `_get_cpu_temp()` which reads `psutil.sensors_temperatures()` and prefers the `coretemp` sensor (Intel package reading), falling back to `cpu_thermal`, `k10temp`, `zenpower`, then any available sensor group. Returns the max reading or `None` when no sensor is available (most VMs, ARM Macs). Displayed in the CPU section title as `CPU: 16 Cores | Usage: 0.8% | Temp: 47°C`, with three-tier fallback for narrow terminals.

### v1.16.4 (2026-08-05)
- **GPU collection error logging**: `_stats_updater_thread` now logs GPU data collection failures via `logger.error()` instead of silently swallowing exceptions. Persistent nvidia-smi failures (driver crash, permission loss) are now visible in logs.
- **Removed dead startup CPU seed loop**: `run()` no longer iterates all system processes to seed `cpu_percent`. The targeted `_seed_cpu_percent()` calls inside `_get_gpu_processes_nvidia` and `_get_gpu_processes_apple` already seed only the PIDs that appear in the GPU table, eliminating O(N) wasted psutil calls at startup.

### v1.16.3 (2026-08-05)
- **Help popup CPU spin fix**: `_show_help()` used `nodelay(False)`/`nodelay(True)` to toggle blocking input, but `run()` sets up input via `stdscr.timeout(50)`. The `nodelay(True)` restore permanently overrode the 50ms timeout, so after dismissing the help popup `getch()` returned -1 instantly every iteration, spinning the main loop at ~100% CPU. Replaced with `timeout(-1)` (block) / `timeout(50)` (restore). Verified empirically: idle 2.0% → 99.5% before fix, 2.0% → 2.0% after.
- **DRY refresh interval**: main loop's draw trigger used a hardcoded `2` instead of the `REFRESH_INTERVAL` constant, so changing the constant would desync the main loop from the background thread.

### v1.16.1 (2026-07-28)
- **Clean terminal exit**: Added `clear` and cursor-visible escape (`\033[?25h`) after `curses.endwin()` so the screen is clean and the cursor is visible when termmon exits.

### v1.16.0 (2026-07-26)
- **Fully responsive layout**: the dashboard now reflows to any terminal size instead of wrapping around and overwriting itself when the window is made narrower than the content (nvtop-style behaviour).
  - **Adaptive box width**: replaced `max(80, min(120, width * 0.85))` with `min(120, width - 2)`. The old 80-column floor meant that at 60 columns the app still drew an 80-wide box, and every write past the right edge wrapped onto the next line and clobbered it. The box now fills the terminal with a 1-char margin.
  - **`_safe_addstr()` bounds guard**: every single write in the draw path goes through one clipping helper that respects both the terminal edge and the box's right border (`max_x`). Zero raw `addstr` calls remain outside the helper.
  - **Adaptive bar widths**: `_bar_width()` sizes progress bars from the space actually available (measured overhead, not estimates), clamped to `[5, 20]`, instead of a hardcoded `BAR_WIDTH = 20`.
  - **Layout mode switching**: Memory (Mem/Swap), CPU (per-core), and GPU (Util/VRAM, name/temp+power) each drop from two columns to stacked single-column rows at their own measured breakpoints. Info strings shorten progressively so values are never clipped mid-number.
  - **Removed hardcoded column offsets**: the GPU section's `left_col_width = 43` and the memory section's `+ 16` right-column offset are now computed from real content lengths.
  - **True resize handling (the actual root cause)**: curses caches `LINES`/`COLS` at `initscr()`, so `stdscr.getmaxyx()` returns the *old* geometry right after `SIGWINCH` — feeding it back into `resizeterm()` was a no-op and the app kept rendering at the previous width. `_true_terminal_size()` now queries the kernel via `TIOCGWINSZ` and `_apply_resize()` resizes then clears stale cells.
  - **Graceful degradation**: renders cleanly down to ~28 columns; below 24 shows a "Terminal too small" notice. The help popup shrinks to fit and drops lines rather than overflowing.
- **Test harnesses added**: `tests/test_responsive_layout.py` (MockStdscr, sweeps widths 20–160 × 5 heights × 2 GPU backends × 2 scroll offsets = 2,820 configs, asserts no out-of-bounds write and consistent box edges) and `tests/test_pty_layout.py` (real PTY + `pyte`, verifies actual curses output at 9 static sizes and 5 **live** resizes). Both pass with zero failures; the mock suite reports 2,592 failures against v1.15.0, confirming it detects the original bug.

### v1.15.0 (2026-07-24)
- **Fix GPU util sentinel**: `_apple_gpu_util_*` tiers now return `Optional[Tuple]` — `None` means "tool unavailable", `(0.0, 0.0)` means "ran but GPU was genuinely idle". Old code used `!= (0.0, 0.0)` which skipped real idle readings. Added `try/except ValueError` around float parsing in powermetrics tier for malformed output.

### v1.14.0 (2026-07-24)
- **macOS GPU metadata consolidation**: Merged `_apple_gpu_model()` and `_apple_gpu_cores()` (which each ran `system_profiler`) into a single cached `_apple_gpu_metadata` property with `_detect_apple_gpu_metadata()` helper. Reduces subprocess calls from 2 to 0 on repeated refreshes (cached after first call).
- **Process table header caching**: Replaced per-draw `_gpu_process_fixed_header()` method with static class constant `_GPU_PROCESS_FIXED_HEADER` and `_GPU_PROCESS_FIXED_HEADER_LEN`. Eliminates string construction + f-string parsing on every render frame.
- **Dead code removal**: Removed `_gpu_process_table_row()` method (unreachable — the scrolling draw path uses `_draw_scrolled_process_line` instead).

### v1.13.0 (2026-07-24)
- **macOS GPU core count fix**: `_apple_gpu_cores()` now parses `system_profiler SPDisplaysDataType -json` (`sppci_cores`) instead of the non-existent `hw.gpus` sysctl. GPU core count was always 0 on Apple Silicon.
- **CPU percent enrichment fix**: `psutil.Process.cpu_percent(interval=None)` returns 0.0 on first call per Process object. Added `_seed_cpu_percent(pids)` that seeds all candidate PIDs before the enrichment pass, so CPU % columns show real values instead of 0.0% on every refresh.
- **Clean Ctrl+C exit**: Added explicit `except KeyboardInterrupt` in `run()` and `curses.curs_set(1)` in cleanup to restore cursor visibility.
- **Persistent thread pool**: Replaced per-refresh `ThreadPoolExecutor` creation with a persistent `self._gpu_data_executor` created in `__init__` and shut down on exit. Eliminates thread pool creation/destruction overhead every 2-second refresh cycle.

### v1.12.0 (2026-07-20)
- **cpu_percent seeding**: All processes are seeded on startup so the first `cpu_percent(interval=None)` read returns real values instead of 0
- **Structured logging**: Replaced swallowed exception in stats thread with `logging.error()` — collection failures are now visible in logs
- **Consistent timing**: Main loop switched from `time.time()` to `time.monotonic()`, matching the background thread. Eliminates drift if the system clock jumps.
- **Cleaner startup**: Removed redundant second event fire + dead sleep at startup. Single event + 0.5s sleep is sufficient.
- **Startup tool detection**: Replaced `subprocess.run(['which', ...])` with `shutil.which()`, avoiding unnecessary process forks.

### v1.11.0 (2026-07-20)
- **Thread safety: eliminated race condition in draw()**
  - `draw()` now takes a thread-safe snapshot under `_stats_lock` and passes it through `_draw_frame` → all `_draw_*` methods as a `snapshot` dict
  - No instance attribute mutation during draw — the background thread and draw never touch the same objects concurrently
- **Thread safety: eliminated global mutable `BOX_WIDTH`**
  - `BOX_WIDTH` replaced with `self._box_width`, computed once per frame in `_draw_frame` and passed as `bw` to all draw methods
  - No more `global BOX_WIDTH` — all draw methods are now pure readers of their arguments
- **Background thread auto-refresh**
  - `_stats_updater_thread` now drives itself on a `REFRESH_INTERVAL` timer via `time.monotonic()`
  - Stats stay fresh even when the main loop is blocked (e.g., help popup `getch()`)
  - The event still provides an immediate-trigger path (e.g., `r` key, terminal resize)

### v1.10.1 (2026-07-10)
- **README display layout mockup updated**: ASCII mockup now accurately reflects v1.10.0 UI
  - Memory section shows Mem/Swap on same line (two-column layout)
  - CPU cores show compact bar format matching actual rendering
  - GPU section shows compact 2-row layout with Util+VRAM side-by-side
  - GPU processes section shows ←/→ scroll indicator and correct column format
  - Footer reverse-status bar added
  - Hardware reference updated: RTX 3090/24GB → RTX A6000/48GB

### v1.10.0 (2026-07-08)
- **Bug fix: nvidia-smi CSV parsing**: GPU names containing commas (e.g. "Tesla V100-SXM2, 32GB") no longer break the parser
  - Now parses index from the left and 6 numeric fields from the right, treating everything in between as the name
- **Threading improvement**: replaced `_stats_should_update` boolean with `threading.Event()`
  - Background thread blocks on `wait(timeout=0.1)` instead of busy-polling — more efficient, race-free signaling
- **Cleanup**: removed dead `get_system_stats()` method (~48 lines), unused `Optional` import, unused color pairs (`COLOR_ERROR`, `COLOR_PROCESS`), redundant local `import pwd`
- **UI consistency**: memory section data rows now have the same 1-space padding as CPU/GPU sections
- **Net result**: 47 fewer lines, same functionality, fewer bugs

### v1.9.1 (2026-07-07)
- **Threading safety fix**: `self._stats_lock` now actually protects data access
  - Background thread collects stats into local vars, then swaps atomically under lock
  - `draw()` snapshots data under the lock before rendering — no more torn reads
  - Clean shutdown: background thread joined in `finally` block before exit
- **Cleanup**: Removed duplicate `import threading` inside `__init__`

### v1.9.0 (2026-07-07)
- **Instant scroll response on macOS**: Refactored to use background thread for stats updates
  - `update_stats()` now signals background thread instead of blocking
  - Scroll keys (`←`/`→`) redraw immediately without waiting for GPU queries
  - `getch()` timeout (50ms) instead of `nodelay()` + sleep pattern
- **Non-blocking architecture**: Stats update every 100ms in background thread
- **Performance**: Scroll response now instant even with slow GPU monitoring tools

### v1.8.2 (2026-05-20)
- **macmon dependency documented**: README now clearly states `macmon` is required for accurate macOS GPU stats
  - Added install instructions (`cargo install macmon` or build from source)
  - Clarified that `macmon` binary must be in `PATH` (e.g., `~/bin/`)
  - Split Requirements into Linux and macOS subsections for clarity

### v1.8.1 (2026-05-20)
- **macOS GPU utilization via `socpwrbud`**: Added `socpwrbud` as a sudoless fallback for GPU utilization
  - Reads GPU active residency from IOReport power counters (no elevated privileges needed)
  - Fallback chain: `socpwrbud` → `powermetrics` (requires sudo on macOS 13+)
  - Startup warning if neither tool is found, recommending installation

### v1.8.0 (2026-05-20)
- **Cross-platform support (Linux + macOS)**: termmon now auto-detects platform and GPU backend
  - System stats (CPU, memory, swap, per-core) now use `psutil` — works on both Linux and macOS
- **GPU backend auto-detection**: NVIDIA (`nvidia-smi`) on Linux, Apple Silicon (`macmon`/`socpwrbud`/`powermetrics` + `sysctl`) on macOS
- **macOS GPU utilization fix**: Three-tier fallback — `macmon` (preferred, actively maintained, no sudo), `socpwrbud` (fallback, no sudo), `powermetrics` (last resort, requires sudo)
  - Apple Silicon GPU stats: model name, GPU core count, utilization %, power draw
  - Unified Memory Architecture (UMA) awareness — shows "shared w/ system memory" instead of VRAM bar on Apple Silicon
  - GPU process tracking on macOS via `psutil.process_iter()` (host memory as proxy for GPU activity)
  - Dynamic GPU section title and "no data" messages per platform
  - Single `powermetrics` call for both utilization and power (was two calls)
  - Added `psutil` as the only external dependency
  - Graceful fallback to "no GPU" when monitoring tools are unavailable or restricted
- **CPU and GPU process sections padded**: Added 1-space padding between content and box borders in CPU per-core rows and GPU process table
  - CPU title line, per-core rows, and GPU process title/header/data rows all have side padding now
  - Scrolled process viewport and max scroll calculation adjusted for the extra 2 chars of padding

### v1.7.2 (2026-05-05)
- **Documentation and terminal compatibility cleanup**: README and module docstring now document the current `←` / `→` GPU process scroll keys and v1.7 CPU/process layouts
  - Wraps `curses.curs_set(0)` so terminals that cannot hide the cursor do not crash the dashboard

### v1.7.1 (2026-05-05)
- **CPU bars compacted and recolored**: Per-core rows now put the utilization bar directly after the `Core n:` label, with the percentage after the bar
  - Restores cyan/bold filled CPU bar segments while keeping stable whole-row rendering
  - Preserves two-column CPU layout and Core 10+ alignment without the large label-to-bar gap

### v1.7.0 (2026-05-05)
- **nvtop-style GPU process table**: Replaced wrapped multi-line process commands with a single-line table:
  - `PID USER DEV TYPE GPU GPU MEM CPU HOST MEM Command`
  - Left/right arrow keys horizontally scroll the command column to reveal long arguments
  - Fixed metadata columns stay visible while the command viewport scrolls

### v1.6.10 (2026-05-05)
- **CPU row rendering stabilized**: Per-core CPU rows are now composed as complete bordered strings and written once per row
  - Avoids partial curses writes/draw_bar positioning drift on narrow/mobile terminals
  - Keeps two-column CPU layout and overall CPU in the title

### v1.6.9 (2026-05-05)
- **Inline GPU process command start**: First command fragment now starts on the same row as PID/GPU/HOST/USER metadata under the `PROCESSES` header
  - Saves the remaining wasted vertical row in the GPU process section
  - Continuation command lines still wrap across the full process box width

### v1.6.8 (2026-05-05)
- **CPU tile vertical compaction**: Moved overall CPU percentage into the CPU title line after the core count
  - Removes the separate `Overall` CPU row, freeing one vertical row for the GPU process command section
  - Keeps per-core CPU rows unchanged

### v1.6.7 (2026-05-05)
- **Aligned compact GPU process columns**: PID/GPU/HOST/USER headers now use the same fixed-width columns as the metadata row below
  - Keeps a single header/title row to avoid stealing command parameter space
  - Keeps command parameters full-width below the aligned metadata row

### v1.6.6 (2026-05-05)
- **iPad GPU process rows compacted again**: moved the column labels into the GPU process title and removed the extra header/separator pair
  - Keeps PID/GPU/HOST/USER visible in one compact process row
  - Saves two vertical rows so late command flags remain visible on short terminals
  - Removes the trailing blank separator after the last process

### v1.6.5 (2026-05-05)
- **Compact GPU process header restored**: Shows PID, GPU memory, host memory, and user above each command while preserving full-width command wrapping
  - Header: `PID GPU MEM HOST MEM USER`
  - Process summary appears before the command line, so key resource data is visible at a glance
  - Command parameters still wrap across almost the full box width

### v1.6.4 (2026-05-05)
- **Command-first GPU process layout**: Command line parameters now render before metadata so they remain visible on short iPad terminals
  - Removed the verbose helper heading that wasted vertical space
  - Full command wraps across almost the entire GPU process box
  - PID/user/GPU/HOST metadata appears after the command instead of pushing it down

### v1.6.3 (2026-05-05)
- **iPad/narrow-terminal GPU process layout**: Metadata now appears on its own line and command lines get nearly the full box width
  - Replaced the old wide `PID | USER | GPU MEM | HOST MEM | Command` row that consumed 50 columns before the command
  - Command wrapping now has ~72 chars in an 80-column box instead of ~29 chars
  - Keeps GPU/HOST memory visible without sacrificing the command line

### v1.6.2 (2026-04-22)
- **Help popup overhaul**: Styled popup matching termepub pattern
  - White-on-blue colored background (new `COLOR_POPUP` pair)
  - `+`/`-`/`|` border chars with popup color
  - Yellow bold title on blue background
  - Blocking `getch()` — stays up until user presses any key
  - Dashboard drawn underneath first so it's ready when dismissed
  - `stdscr.refresh()` called explicitly (fixes popup not rendering)
  - `nodelay` toggled off/on around the blocking key wait

### v1.6.1 (2026-04-22)
- **Code quality pass**: Comprehensive fixes from systematic code review
  - Removed unused `LABEL_WIDTH` constant (dead code)
  - Fixed help popup box chars: single-line (`┌┐└┘`) to match rest of UI (was mixed double-line `╔╗╚╝`)
  - Fixed `except Exception` swallowing `KeyboardInterrupt` in 3 locations (clean Ctrl+C exit)
  - Cached core count in `__init__` (reads `/proc/cpuinfo` once instead of every refresh cycle)
  - Added `SIGWINCH` handler for graceful terminal resize (forces full redraw)
  - Parallelized `nvidia-smi` calls: GPU stats and GPU processes now query concurrently via `concurrent.futures` (faster refresh on multi-GPU systems)

### v1.6.0 (2026-04-22)
- **Major command wrapping overhaul**: Fixed word truncation, unnecessary line breaks, and path splitting
  - Extracted `_wrap_command()` into a dedicated method (4-phase pipeline)
  - Fixed `cmd_width` calculation: corrected column prefix from 42 to 51 chars (was clipping 8 chars)
  - Path continuation segments (`__PCONT__`) wrap independently while maintaining `/` joins
  - Flag+path pairs (`-m /path/to/file`) keep the flag with the first segment, remaining segments wrap naturally
  - No more truncated words, no more broken paths, no more unnecessary breaks
- **Code cleanup**: Moved runtime `import os` and `import pwd` to top level
- **Performance**: Merged duplicate `/proc/[pid]/status` reads into single pass

### v1.5.6 (2026-04-20)
- **Continuation line alignment**: Fixed GPU process command wrapping
  - Continuation lines now align perfectly with command column
  - Corrected indent calculation: 50 chars (was 48, briefly 52)
  - Memory columns are 8 chars + "MB" suffix, properly accounted for

### v1.5.5 (2026-04-20)
- **Version in header**: Display version number in title bar
  - Header now shows: `termmon 1.5.5 - System Monitor`
  - Version visible at a glance without checking docs

### v1.5.4 (2026-04-20)
- **Flag-value pair wrapping**: Command-line flags stay with their values
  - `--cache-ram 4096` no longer splits across lines
  - Flags starting with `-` or `--` are paired with following non-flag arguments
  - Cleaner, more readable command display

### v1.5.3 (2026-04-20)
- **Path separator fix**: Long paths now preserve `/` between segments
  - Path segments rejoin with `/` instead of spaces when wrapping
  - Proper context tracking ensures arguments stay separate from paths
  - Clean, readable command display with correct path formatting

### v1.5.2 (2026-04-20)
- **Command wrapping fix**: Intelligent path splitting for long commands
  - Paths longer than 50 chars are split on `/` for better readability
  - Words wrap naturally at space boundaries
  - Continuation lines chunk properly if they exceed available width
  - No more truncated words or unnecessary line breaks

### v1.5.1 (2026-04-20)
- **GPU column layout adjustment**: Swapped Util and VRAM columns
  - Row 2 now shows Util (left) + VRAM (right)
  - Better visual hierarchy: quick utilization check first, then detailed VRAM

### v1.5.0 (2026-04-20)
- **GPU display optimization**: Two-column compact layout
  - Row 1: GPU name (summary stats moved to the section title)
  - Row 2: VRAM bar (left) + Util bar (right) on same line
  - Cuts GPU section from 4 rows down to 2 rows
  - Much more compact for multi-GPU systems

### v1.4.0 (2026-04-19)
- **CPU display optimization**: Two-column core layout
  - Cores displayed in two columns (left/right) instead of single column
  - Cuts vertical space in half for multi-core systems
  - Overall CPU usage line aligned with core lines
  - Progress bars start at same position for visual consistency
  - Much more compact display for 8+ core systems

### v1.3.0 (2026-04-19)
- **GPU process improvements**: Better command display
  - Shows full command line with arguments (from /proc/[pid]/cmdline)
  - Word-wraps long commands across multiple lines
  - Continuation lines properly aligned with command column
  - Auto-fits box width to terminal (85% of width, 80-120 chars)
  - Cleaner display: just command basename + args, no full paths

### v1.2.0 (2026-04-19)
- **UI improvements**: Compact, consistent display format
  - System memory: Single-line `Mem: 12.5GB/15.4G ████████  81.2%` format
  - VRAM: Now shows GB instead of MB for consistency (`38.6GB/24.0G`)
  - GPU utilization: Percentage aligns with VRAM numbers
  - Removed redundant "Total" and "Available" memory lines
  - All progress bars now start at same position for visual consistency

### v1.1.0 (2026-04-19)
- **New**: GPU process tracking (nvtop-style)
  - Shows top 5 GPU compute processes by VRAM usage
  - Displays PID, user, GPU memory, host memory, and command
  - Enriched with `/proc` data for user and host memory

### v1.0.0 (2026-04-15)
- **Initial release**: Production-ready system monitor
- **Features**: CPU, memory, swap, GPU monitoring
- **Design**: Clean ASCII box layout with color-coded progress bars

## License

MIT

## Author

Ifor Evans (@iforevans)  
Pair programmed with OpenClaw Agent Sparky ⚡
