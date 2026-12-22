#ifndef TERMMON_H
#define TERMMON_H

#include <ncurses.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>

#define TERMMON_VERSION "1.33.3"

#define BAR_WIDTH 20
#define MIN_BAR_WIDTH 5
#define MAX_BOX_WIDTH 156
#define MIN_BOX_WIDTH 24
#define REFRESH_INTERVAL_DEFAULT 1.0
#define REFRESH_INTERVAL_MIN 0.5
#define REFRESH_INTERVAL_MAX 60.0

double get_refresh_interval(void);
void set_refresh_interval(double seconds);

#define MAX_GPU_PROCS 5
#define MAX_CORES 256
#define MAX_GPUS 8
#define MAX_CORE_COLS 24

#define COLOR_TITLE 1
#define COLOR_MEMORY 2
#define COLOR_SWAP 3
#define COLOR_CPU 4
#define COLOR_VRAM 5
#define COLOR_POPUP 6
#define COLOR_MEM_CACHE 7
#define COLOR_MEM_FREE 8

/* Utilisation-bar heat gradient (CPU/GPU util bars): each filled cell is
 * colored by where it sits in the bar's scale — first 25% green, 26-50%
 * yellow, 51-75% orange, 76-100% red. */
#define COLOR_BAR_LO 9
#define COLOR_BAR_MID 10
#define COLOR_BAR_HIGH 11
#define COLOR_BAR_CRIT 12

/* Section-header azure: RGB(0,224,255) ≈ xterm-256 color 45; bold +
 * cyan fallback on 8/16-color terms. */
#define COLOR_HEADER 13

/* Box borders: blue-tinted slate, xterm-256 color 60 = RGB(95,95,135)
 * (grey 237 is marginally closer in luminance but neutral; the blue tint
 * won the live A/B); terminal default when 256 colors are unavailable
 * (base palette has nothing close). */
#define COLOR_BORDER 14

/* Header/footer status bars: a blue panel ground carrying light periwinkle
 * text in three tones. The source RGBs — panel bg (18,21,30), keys/brand
 * (222,226,236), labels (122,130,150), status (72,78,96) — are mapped to
 * the palette through the same 256-color quantizer the companion
 * dashboard uses (greyscale ramp for near-neutrals, else the 6x6x6
 * cube), yielding the exact slots:
 *   BG     17  (0,0,95)        the blue ground
 *   KEY    189 (215,215,255)   bold: brand + key glyphs (q, r, h, ←/→)
 *   LABEL  109 (135,175,175)   key labels + header clock
 *   STATUS 66  (95,135,135)    "Refresh:" status + "|" separators
 * ncurses truecolor pairs are unavailable (Ubuntu builds with
 * NCURSES_RGB_COLORS off), so these indexed slots are the honest limit
 * both dashboards reach on the same terminal.
 * Below 256 colors the bars fall back to plain reverse video. */
#define COLOR_CHROME_BG 15
#define COLOR_CHROME_KEY 16
#define COLOR_CHROME_LABEL 17
#define COLOR_CHROME_STATUS 18

typedef struct {
    int valid;
    double total_mem_gb;
    double used_mem_gb;
    double cache_mem_gb;
    double free_mem_gb;
    double avail_mem_gb;
    double mem_percent;
    double swap_total_mb;
    double swap_used_mb;
    double swap_percent;
    double cpu_usage;
    double cpu_temp;
    int has_temp;
    int core_count;      /* logical cores (threads) sampled */
    int phys_count;      /* physical cores; 0 = topology unknown (never collapse) */
    short phys_of[MAX_CORES]; /* logical -> physical index, -1 unknown */
    int pkg_count;       /* CPU sockets; 0 = topology unknown */
    short pkg_of[MAX_CORES]; /* logical -> socket index, -1 unknown */
    double per_core[MAX_CORES];
} SysData;

typedef struct {
    char idx[8];
    char name[80];
    double mem_total;
    double mem_used;
    double mem_free;
    double gpu_util;
    double temp;
    double power;
    int is_uma;    /* Apple Silicon Unified Memory — no separate VRAM */
    int gpu_cores; /* Apple Silicon GPU core count (0 when unknown) */
} Gpu;

typedef struct {
    int pid;
    double gpu_mem_mb;
    double host_mem_mb;
    double cpu_pct;
    char user[64];
    char process_name[128];
    char cmdline[512];
} GpuProc;

typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t cond;
    pthread_t tid;
    int thread_started;
    int pending;
    int running;
    int finished; /* worker sets this before exit; stats_stop waits on it */
    SysData sys;
    Gpu gpus[MAX_GPUS];
    int n_gpus;
    GpuProc procs[MAX_GPU_PROCS];
    int n_procs;
} Stats;

typedef struct {
    Stats stats;
    int box_width;
    int process_scroll_x;
} App;

double now_mono(void);

int true_terminal_size(int *rows, int *cols);

void stats_init(Stats *st);
int stats_start(Stats *st);
void stats_request(Stats *st);
void stats_stop(Stats *st);
int stats_load_fixture(Stats *st, const char *path);

void collect_sys(SysData *s);
void collect_gpus(Gpu *gpus, int *n_gpus, GpuProc *procs, int *n_procs);

int gpu_backend_nvidia(void);
int gpu_backend_apple(void);

/* Pure layout helpers. Width/length arguments and return values are terminal
 * cells, not byte counts, unless documented otherwise. */
int u8_len(const char *s);
void u8_clip(char *dst, size_t cap, const char *src, int max_cells);
void u8_slice(char *dst, size_t cap, const char *src, int skip, int count);
const char *u8_skip(const char *s, int n);
void u8_fit(char *dst, size_t cap, const char *src, int n);
void u8_center(char *dst, size_t cap, const char *src, int width);
int bar_width(int bw, int two_col, int overhead);
int bar_filled(double percent, int width);
void stacked_segment_widths(const double *values, int n, int width, int *out);
typedef struct {
    double used;
    double cache;
    double free;
    double total;
} MemSegs;
MemSegs mem_segments(const SysData *s);
int cpu_core_columns(int content_width, int label_width, int pct_len,
                     int gap_width, int core_count, int avail_rows);
int cpu_core_columns_bar_tier(int content_width, int label_width, int pct_len,
                              int gap_width, int core_count, int avail_rows);
/* Returns the terminal-cell width rendered into dst. */
int proc_command(char *dst, size_t cap, const GpuProc *p);
/* Returns the terminal-cell width rendered into dst. */
int gpu_process_fixed_prefix(char *dst, size_t cap, const GpuProc *p);
/* ASCII-only header: byte count and terminal-cell count are equal. */
int gpu_process_header(char *dst, size_t cap);
int gpu_process_header_len(void);
void fmt_interval(char *dst, size_t cap, double v);
double next_refresh_interval(double cur);
/* Maximum scroll offset, measured in terminal cells. */
int max_process_scroll(int bw, const GpuProc *procs, int n_procs);

void draw(App *app, WINDOW *scr);
void show_help(App *app, WINDOW *scr);

#endif
