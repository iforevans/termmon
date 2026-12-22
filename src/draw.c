/* Screen renderer: mirrors termmon.py's frame engine row-for-row so the
 * C build is a drop-in replacement (same layout, clipping and degradation
 * rules at every terminal size). */
#include "termmon.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>

#define BUF 1024
#define MAX_PARTS 5
#define GPU_TWO_COL_MIN 84
#define GPU_MINI_BAR 10 /* blocks in the compact per-GPU inline bars */

/* Terminal cells in [a, b) (b must be inside or equal to a). Current callers
 * supply BUF-bounded rows; larger spans are clipped to the local buffer. */
static int u8_span(const char *a, const char *b)
{
    if (b <= a)
        return 0;
    size_t len = (size_t)(b - a);
    if (len >= BUF)
        len = BUF - 1;
    char text[BUF];
    memcpy(text, a, len);
    text[len] = '\0';
    return u8_len(text);
}

typedef struct {
    SysData sys;
    Gpu gpus[MAX_GPUS];
    int n_gpus;
    GpuProc procs[MAX_GPU_PROCS];
    int n_procs;
} Snapshot;

typedef struct {
    char text[64];
    int color;
} Part;

static void snapshot(App *app, Snapshot *snap)
{
    pthread_mutex_lock(&app->stats.lock);
    snap->sys = app->stats.sys;
    memcpy(snap->gpus, app->stats.gpus, sizeof snap->gpus);
    snap->n_gpus = app->stats.n_gpus;
    memcpy(snap->procs, app->stats.procs, sizeof snap->procs);
    snap->n_procs = app->stats.n_procs;
    pthread_mutex_unlock(&app->stats.lock);
}

static void safe_addstr(WINDOW *scr, int y, int x, const char *text,
                        chtype attr, int max_x)
{
    int h, w;
    char buf[BUF];

    getmaxyx(scr, h, w);
    if (y < 0 || y >= h || x >= w)
        return;
    if (x < 0) {
        text = u8_skip(text, -x);
        x = 0;
    }
    int max_len = w - x;
    if (max_x > 0 && max_x - x < max_len)
        max_len = max_x - x;
    if (max_len <= 0)
        return;
    u8_clip(buf, sizeof buf, text, max_len);
    if (buf[0] == '\0')
        return;
    if (attr)
        wattron(scr, attr);
    mvwaddnstr(scr, y, x, buf, (int)strlen(buf));
    if (attr)
        wattroff(scr, attr);
}

static void rep_utf8(char *dst, size_t cap, const char *unit, int n)
{
    size_t i = 0;
    size_t ulen = strlen(unit);
    for (int k = 0; k < n; k++) {
        if (i + ulen >= cap)
            break;
        memcpy(dst + i, unit, ulen);
        i += ulen;
    }
    dst[i] = '\0';
}

static void filled_blocks(char *dst, size_t cap, int n)
{
    rep_utf8(dst, cap, "█", n);
}

static void empty_blocks(char *dst, size_t cap, int n)
{
    rep_utf8(dst, cap, "░", n);
}

/* left + fill repeated n times + right, byte-budget safe (no snprintf) */
static void rule_row(char *dst, size_t cap, const char *left, const char *fill,
                     int fill_len, const char *right)
{
    size_t pos = 0;
    size_t llen = strlen(left), flen = strlen(fill), rlen = strlen(right);
    if (cap < llen + rlen + 1) {
        if (cap > 0)
            dst[0] = '\0';
        return;
    }
    memcpy(dst + pos, left, llen);
    pos += llen;
    for (int i = 0; i < fill_len && pos + flen + rlen < cap; i++) {
        memcpy(dst + pos, fill, flen);
        pos += flen;
    }
    memcpy(dst + pos, right, rlen);
    pos += rlen;
    dst[pos] = '\0';
}

/* Bar heat gradient: a filled cell's color depends on where it sits in the
 * bar's scale, not on the bar's value — the first 25% of the bar's cells
 * render green, 26-50% yellow, 51-75% orange, 76-100% red. A 40% bar shows
 * green cells sliding into yellow; only a near-saturation bar turns red.
 * Integer math, cell is 1-based: i*4 <= w ⇔ i at or under 25% of w, etc. */
static int bar_cell_color(int cell, int width)
{
    if (cell * 4 <= width)
        return COLOR_BAR_LO;
    if (cell * 2 <= width)
        return COLOR_BAR_MID;
    if (cell * 4 <= width * 3)
        return COLOR_BAR_HIGH;
    return COLOR_BAR_CRIT;
}

/* Paint `filled` filled blocks at (y, x) as one color run per quartile;
 * empty cells are not touched. */
static void paint_bar_gradient(WINDOW *scr, int y, int x, int filled,
                               int width, int max_x)
{
    char buf[BUF];
    int cell = 1;
    while (cell <= filled) {
        int col = bar_cell_color(cell, width);
        int end = cell;
        while (end < filled && bar_cell_color(end + 1, width) == col)
            end++;
        filled_blocks(buf, sizeof buf, end - cell + 1);
        safe_addstr(scr, y, x + cell - 1, buf, COLOR_PAIR(col) | A_BOLD,
                    max_x);
        cell = end + 1;
    }
}

static void draw_bar(WINDOW *scr, int y, int x, double percent, int width,
                     int color, int max_x, int gradient)
{
    char buf[BUF];
    int filled = bar_filled(percent, width);
    if (filled > 0) {
        if (gradient) {
            paint_bar_gradient(scr, y, x, filled, width, max_x);
        } else {
            filled_blocks(buf, sizeof buf, filled);
            safe_addstr(scr, y, x, buf, COLOR_PAIR(color) | A_BOLD, max_x);
        }
    }
    if (width - filled > 0) {
        empty_blocks(buf, sizeof buf, width - filled);
        safe_addstr(scr, y, x + filled, buf, 0, max_x);
    }
}

static void draw_stacked_bar(WINDOW *scr, int y, int x, const double *values,
                             const int *colors, int n, int width, int max_x)
{
    int wseg[4];
    char buf[BUF];
    int cx = x;

    stacked_segment_widths(values, n, width, wseg);
    for (int i = 0; i < n; i++) {
        if (wseg[i] > 0) {
            filled_blocks(buf, sizeof buf, wseg[i]);
            safe_addstr(scr, y, cx, buf, COLOR_PAIR(colors[i]) | A_BOLD,
                        max_x);
            cx += wseg[i];
        }
    }
    if (cx < x + width) {
        empty_blocks(buf, sizeof buf, x + width - cx);
        safe_addstr(scr, y, cx, buf, 0, max_x);
    }
}

static void draw_parts(WINDOW *scr, int row_y, int start_x, const Part *parts,
                       int nparts, int border_x)
{
    int cx = start_x;
    for (int i = 0; i < nparts; i++) {
        chtype attr = parts[i].color ? (chtype)(COLOR_PAIR(parts[i].color) | A_BOLD) : 0;
        safe_addstr(scr, row_y, cx, parts[i].text, attr, border_x);
        cx += u8_len(parts[i].text);
    }
}

/* Content rows carry their own │ ends painted with no attribute, which
 * would otherwise leave the rails terminal-default while header/footer/rule
 * rows are border-colored. box_footer therefore gives every row of the
 * finished box a final border-colored │ on each end, so remembering the
 * header row is enough. */
static int box_open_y, box_open_x, box_open_bw;

static void blank_row(WINDOW *scr, int y, int x, int bw, int right_edge)
{
    char line[BUF];
    rule_row(line, sizeof line, "│", " ", bw - 2, "│");
    safe_addstr(scr, y, x, line, COLOR_PAIR(COLOR_BORDER), right_edge);
}

static void box_header(WINDOW *scr, int y, int x, int bw, int right_edge)
{
    char line[BUF];
    rule_row(line, sizeof line, "┌", "─", bw - 2, "┐");
    safe_addstr(scr, y, x, line, COLOR_PAIR(COLOR_BORDER), right_edge);
    box_open_y = y;
    box_open_x = x;
    box_open_bw = bw;
}

static void box_rule(WINDOW *scr, int y, int x, int bw, int right_edge)
{
    char line[BUF];
    rule_row(line, sizeof line, "│", "─", bw - 2, "│");
    safe_addstr(scr, y, x, line, COLOR_PAIR(COLOR_BORDER), right_edge);
}

static void box_footer(WINDOW *scr, int y, int x, int bw, int right_edge)
{
    char line[BUF];
    rule_row(line, sizeof line, "└", "─", bw - 2, "┘");
    safe_addstr(scr, y, x, line, COLOR_PAIR(COLOR_BORDER), right_edge);
    for (int yy = box_open_y + 1; yy < y; yy++) {
        safe_addstr(scr, yy, box_open_x, "│", COLOR_PAIR(COLOR_BORDER),
                    box_open_x + 2);
        safe_addstr(scr, yy, box_open_x + box_open_bw - 1, "│",
                    COLOR_PAIR(COLOR_BORDER), box_open_x + box_open_bw);
    }
}

/* ---- System memory section (mirrors _draw_memory_section) ---- */

static void legend_spec(int which, const MemSegs *m, char out[3][64])
{
    switch (which) {
    case 0:
        snprintf(out[0], 64, "Used: %5.1f GB", m->used);
        snprintf(out[1], 64, "Cache: %5.1f GB", m->cache);
        snprintf(out[2], 64, "Free: %5.1f GB", m->free);
        break;
    case 1:
        snprintf(out[0], 64, "Used %5.1fG", m->used);
        snprintf(out[1], 64, "Cache %5.1fG", m->cache);
        snprintf(out[2], 64, "Free %5.1fG", m->free);
        break;
    case 2:
        snprintf(out[0], 64, "U %4.1f", m->used);
        snprintf(out[1], 64, "C %4.1f", m->cache);
        snprintf(out[2], 64, "F %4.1fG", m->free);
        break;
    default:
        snprintf(out[0], 64, "U%3.1f", m->used);
        snprintf(out[1], 64, "C%3.1f", m->cache);
        snprintf(out[2], 64, "F%3.1f", m->free);
        break;
    }
}

static int legend_parts(int which, const MemSegs *m, Part parts[MAX_PARTS])
{
    char txt[3][64];
    static const int seg_colors[3] = { COLOR_MEMORY, COLOR_MEM_CACHE,
                                       COLOR_MEM_FREE };
    const char *sep = which == 3 ? "  " : " | ";
    int n = 0;

    legend_spec(which, m, txt);
    for (int i = 0; i < 3; i++) {
        if (i) {
            snprintf(parts[n].text, sizeof parts[n].text, "%s", sep);
            parts[n].color = 0;
            n++;
        }
        snprintf(parts[n].text, sizeof parts[n].text, "%.63s", txt[i]);
        parts[n].color = seg_colors[i];
        n++;
    }
    return n;
}

static int parts_len(const Part *parts, int nparts)
{
    int total = 0;
    for (int i = 0; i < nparts; i++)
        total += u8_len(parts[i].text);
    return total;
}

typedef struct {
    enum { ROW_LEGEND, ROW_SUMMARY, ROW_SWAP } kind;
    Part parts[MAX_PARTS];
    int nparts;
    char text[160];
} MemRow;

static int draw_memory_section(App *app, WINDOW *scr, int y, int x, int height,
                               const Snapshot *snap, int bw, int gap)
{
    int right_edge = x + bw;
    int border_x = x + bw - 1;
    const SysData *s = &snap->sys;
    MemSegs m = mem_segments(s);
    double avail_gb = s->avail_mem_gb;
    double swap_pct = s->swap_percent;
    double swap_used_gb = s->swap_used_mb / 1024.0;
    double swap_total_gb = s->swap_total_mb / 1024.0;
    static const int seg_colors[3] = { COLOR_MEMORY, COLOR_MEM_CACHE,
                                       COLOR_MEM_FREE };
    char line[BUF];

    box_header(scr, y, x, bw, right_edge);
    y += 1;
    snprintf(line, sizeof line, "│ SYSTEM MEMORY");
    u8_fit(line, sizeof line, line, bw - 1);
    strncat(line, "│", BUF - strlen(line) - 1);
    safe_addstr(scr, y, x, line, 0, right_edge);
    safe_addstr(scr, y, x + 1, " SYSTEM MEMORY",
                COLOR_PAIR(COLOR_HEADER) | A_BOLD, border_x);
    y += 1;
    box_rule(scr, y, x, bw, right_edge);
    y += 1;

    Part inline_parts[MAX_PARTS];
    int n_inline = -1;
    Part legend_row_parts[MAX_PARTS];
    int n_legend = -1;
    int inline_len = 0;

    for (int spec = 0; spec < 4; spec++) {
        Part parts[MAX_PARTS];
        int n = legend_parts(spec, &m, parts);
        if (bw - 2 - 7 - 1 - parts_len(parts, n) >= MIN_BAR_WIDTH) {
            memcpy(inline_parts, parts, sizeof parts);
            n_inline = n;
            inline_len = parts_len(parts, n);
            break;
        }
    }
    int bar_w;
    if (n_inline >= 0) {
        bar_w = bar_width(bw, 0, 7 + 1 + inline_len);
    } else {
        bar_w = bar_width(bw, 0, 7 + 1);
        for (int spec = 0; spec < 4; spec++) {
            Part parts[MAX_PARTS];
            int n = legend_parts(spec, &m, parts);
            if (parts_len(parts, n) <= bw - 4) {
                memcpy(legend_row_parts, parts, sizeof parts);
                n_legend = n;
                break;
            }
        }
        if (n_legend < 0)
            n_legend = legend_parts(3, &m, legend_row_parts);
    }

    if (y <= height - 2) {
        blank_row(scr, y, x, bw, right_edge);
        safe_addstr(scr, y, x, "│ Mem:", 0, right_edge);
        double vals[3] = { m.used, m.cache, m.free };
        draw_stacked_bar(scr, y, x + 7, vals, seg_colors, 3, bar_w, border_x);
        if (n_inline >= 0)
            draw_parts(scr, y, x + 7 + bar_w + 1, inline_parts, n_inline,
                       border_x);
        safe_addstr(scr, y, border_x, "│", 0, right_edge);
        y += 1;
    }

    char summ[4][128];
    snprintf(summ[0], 128, "Total: %6.1f GB | Available: %6.1f GB", m.total,
             avail_gb);
    snprintf(summ[1], 128, "Total: %5.1fG | Available: %5.1fG", m.total,
             avail_gb);
    snprintf(summ[2], 128, "Total %5.1fG | Avail %5.1fG", m.total, avail_gb);
    snprintf(summ[3], 128, "T %4.1fG A %4.1fG", m.total, avail_gb);
    const char *summary = summ[3];
    for (int i = 0; i < 4; i++) {
        if ((int)strlen(summ[i]) <= bw - 4) {
            summary = summ[i];
            break;
        }
    }

    char sw[3][96];
    snprintf(sw[0], 96, " %4.1f/%4.1fGB %5.1f%%", swap_used_gb, swap_total_gb,
             swap_pct);
    snprintf(sw[1], 96, " %4.1f/%4.1fG %4.0f%%", swap_used_gb, swap_total_gb,
             swap_pct);
    snprintf(sw[2], 96, " %.0f%%", swap_pct);
    const char *swap_info = sw[2];
    for (int i = 0; i < 3; i++) {
        if (bw - 2 - 7 - 1 - (int)strlen(sw[i]) >= MIN_BAR_WIDTH) {
            swap_info = sw[i];
            break;
        }
    }
    int swap_bar_w = bar_width(bw, 0, 7 + 1 + (int)strlen(swap_info));

    MemRow rows[3];
    int nrows = 0;
    if (n_legend >= 0) {
        rows[nrows].kind = ROW_LEGEND;
        memcpy(rows[nrows].parts, legend_row_parts, sizeof legend_row_parts);
        rows[nrows].nparts = n_legend;
        nrows++;
    }
    rows[nrows].kind = ROW_SUMMARY;
    rows[nrows].nparts = 0;
    snprintf(rows[nrows].text, sizeof rows[nrows].text, "%s", summary);
    nrows++;
    rows[nrows].kind = ROW_SWAP;
    rows[nrows].nparts = 0;
    snprintf(rows[nrows].text, sizeof rows[nrows].text, "%s", swap_info);
    nrows++;

    int budget = (height - 2) - y;
    if (budget < 0)
        budget = 0;
    while (nrows > budget)
        nrows--;

    for (int r = 0; r < nrows; r++) {
        blank_row(scr, y, x, bw, right_edge);
        if (rows[r].kind == ROW_LEGEND) {
            draw_parts(scr, y, x + 2, rows[r].parts, rows[r].nparts, border_x);
        } else if (rows[r].kind == ROW_SUMMARY) {
            safe_addstr(scr, y, x + 2, rows[r].text, 0, border_x);
        } else {
            safe_addstr(scr, y, x, "│ Swap:", 0, right_edge);
            draw_bar(scr, y, x + 7, swap_pct, swap_bar_w, COLOR_SWAP,
                     border_x, 1);
            safe_addstr(scr, y, x + 7 + swap_bar_w, swap_info, 0, border_x);
        }
        safe_addstr(scr, y, border_x, "│", 0, right_edge);
        y += 1;
    }

    box_footer(scr, y, x, bw, right_edge);
    y += gap;
    (void)app;
    return y;
}

/* ---- CPU section (mirrors _draw_cpu_section) ---- */

static void bar_string(char *dst, size_t cap, int filled, int total)
{
    size_t pos = 0;
    for (int i = 0; i < filled; i++) {
        if (pos + 3 >= cap)
            break;
        memcpy(dst + pos, "█", 3);
        pos += 3;
    }
    for (int i = filled; i < total; i++) {
        if (pos + 3 >= cap)
            break;
        memcpy(dst + pos, "░", 3);
        pos += 3;
    }
    dst[pos] = '\0';
}

static void core_cell(int core_id, double core_pct, int width,
                      int label_width, char *text, size_t cap, int *bar_start,
                      int *filled_out, int *bar_w_out)
{
    char label[64];
    char pct_text[32];
    char bar[512];

    snprintf(label, sizeof label, "Core %d:", core_id);
    u8_fit(label, sizeof label, label, label_width);
    snprintf(pct_text, sizeof pct_text, " %5.1f%%", core_pct);
    if (width < (int)strlen(label) + MIN_BAR_WIDTH + (int)strlen(pct_text)) {
        snprintf(label, sizeof label, "%d:", core_id);
        u8_fit(label, sizeof label, label,
               label_width < 4 ? label_width : 4);
    }
    if (width < (int)strlen(label) + MIN_BAR_WIDTH + (int)strlen(pct_text)) {
        /* Tighter still: integer percentage before no percentage at all. */
        snprintf(pct_text, sizeof pct_text, " %3.0f%%", core_pct);
        if (width < (int)strlen(label) + MIN_BAR_WIDTH + (int)strlen(pct_text))
            pct_text[0] = '\0';
    }
    int micro = 0;
    if (width < (int)strlen(label) + MIN_BAR_WIDTH) {
        if (width >= 6) {
            /* Slim rung (gate SLIM_CELL): unpadded "79:" label plus a
             * 3-to-5-block bar — still a labeled, live cell, unlike the
             * micro wall below. */
            snprintf(label, sizeof label, "%d:", core_id);
        } else {
        /* Last-resort micro cell: bare integer percentage, no label and no
         * bar — lets a wide-but-short terminal pack every core into a
         * couple of rows instead of clipping the grid into an empty box. */
        micro = 1;
        label[0] = '\0';
        snprintf(pct_text, sizeof pct_text,
                 width >= 4 ? " %2.0f%%" : "%2.0f%%", core_pct);
        }
    }

    int bar_w = 0;
    int filled = 0;
    if (!micro) {
        bar_w = width - (int)strlen(label) - (int)strlen(pct_text);
        if (bar_w < 1)
            bar_w = 1;
        filled = bar_filled(core_pct, bar_w);
    }
    bar_string(bar, sizeof bar, filled, bar_w);
    snprintf(text, cap, "%.63s%s%.7s", label, bar, pct_text);
    u8_fit(text, cap, text, width);
    *bar_start = (int)strlen(label);
    *filled_out = filled;
    *bar_w_out = bar_w;
}

static int draw_cpu_section(App *app, WINDOW *scr, int y, int x, int height,
                            const Snapshot *snap, int bw, int gap)
{
    int right_edge = x + bw;
    int border_x = x + bw - 1;
    const SysData *s = &snap->sys;
    int core_count = s->core_count > MAX_CORES ? MAX_CORES : s->core_count;
    double cpu_pct = s->cpu_usage;
    char title[256];
    char line[BUF];

    box_header(scr, y, x, bw, right_edge);
    y += 1;

    /* Decide the displayed set BEFORE the title: count the rows every core
     * needs at the slimmest cell tier. If they do not all fit, the box
     * degrades to ONE overall-usage bar row instead of a partial grid — on
     * a short terminal a truncated grid reads as broken ("where are the
     * other cores?"), while a single honest bar answers the only question
     * the tight space can afford. */
    int avail_rows = (height - 3) - (y + 2); /* title + rule */
    if (avail_rows < 0)
        avail_rows = 0;
    int content_width = bw - 4;
    int gap_width = 2;
    int pct_len = (int)strlen(" 100.0%");
    char probe[64];
    snprintf(probe, sizeof probe, "Core %d:",
             core_count - 1 > 0 ? core_count - 1 : 0);
    int label_width = (int)strlen(probe) + 1;

    /* A cell needs label + a usable bar + percentage. Pack cores into as many
     * columns as the width allows; when the current columns' rows would not
     * fit the height we were given, add (shorter) columns so no core row is
     * ever clipped out of existence — see cpu_core_columns(). The grid only
     * earns its rows if EVERY core can show a real bar cell: bar tier first
     * ("79:" + MIN_BAR_WIDTH), then the slim rung (unpadded "79:" + 3-block
     * bar); if even that cannot fit, the box shows the summary row instead —
     * a wall of bare percentages is the "broken layout" reading the fallback
     * exists to avoid. */
    int n_cols = cpu_core_columns_bar_tier(content_width, label_width, pct_len,
                                           gap_width, core_count, avail_rows);
    int rows = n_cols > 0 ? (core_count + n_cols - 1) / n_cols : 0;
    int summary = core_count > 0 && (rows == 0 || rows > avail_rows);

    if (s->has_temp)
        snprintf(title, sizeof title,
                 " CPU: %d Cores | Usage: %.1f%% | Temp: %.0f°C", core_count,
                 cpu_pct, s->cpu_temp);
    else
        snprintf(title, sizeof title, " CPU: %d Cores | Usage: %.1f%%",
                 core_count, cpu_pct);
    if (u8_len(title) > bw - 2)
        snprintf(title, sizeof title, " CPU: %d Cores | %.1f%%", core_count,
                 cpu_pct);
    if (u8_len(title) > bw - 2)
        snprintf(title, sizeof title, " CPU %.1f%%", cpu_pct);
    snprintf(line, sizeof line, "│%s", title);
    u8_fit(line, sizeof line, line, bw - 1);
    strncat(line, "│", BUF - strlen(line) - 1);
    safe_addstr(scr, y, x, line, 0, right_edge);
    safe_addstr(scr, y, x + 1, title, COLOR_PAIR(COLOR_HEADER) | A_BOLD,
                border_x);
    y += 1;
    box_rule(scr, y, x, bw, right_edge);
    y += 1;

    if (summary) {
        /* One honest row. On a multi-socket box it shows the aggregate of
         * each CPU (socket) side by side — the single overall figure stays
         * in the box title, so no third total bar here. Otherwise the row
         * is the overall usage bar. Socket bars are all-or-nothing: if
         * every socket cannot get a usable bar, fall back to the plain
         * aggregate rather than a partial set. */
        if (y < height - 3) {
            char pct_info[32];
            snprintf(pct_info, sizeof pct_info, " %5.1f%%", cpu_pct);

            int n_sock = s->pkg_count;
            double spct[8];
            int show_sock = n_sock >= 2 &&
                            n_sock <= (int)(sizeof spct / sizeof spct[0]);
            if (show_sock && core_count > 0) {
                double sum[8] = { 0 };
                int cnt[8] = { 0 };
                for (int i = 0; i < core_count; i++) {
                    int g = s->pkg_of[i];
                    if (g >= 0 && g < n_sock) {
                        sum[g] += s->per_core[i];
                        cnt[g]++;
                    }
                }
                for (int g = 0; g < n_sock; g++) {
                    if (cnt[g] == 0) {
                        show_sock = 0;
                        break;
                    }
                    spct[g] = sum[g] / (double)cnt[g];
                }
            }
            int sock_bar = 0;
            if (show_sock) {
                /* " CPU0: <bar> <pct>" + " | CPU1: <bar> <pct>" ...
                 * first label has no " | " prefix; probe carries the
                 * worst-case digit count for the later ones. */
                char probe[32];
                snprintf(probe, sizeof probe, " | CPU%d: ", n_sock - 1);
                int fixed = 2 + 6 + 7 + (n_sock - 1) * ((int)strlen(probe) + 7);
                for (int tryb = BAR_WIDTH; tryb >= 4; tryb -= 2) {
                    if (fixed + n_sock * tryb <= bw - 1) {
                        sock_bar = tryb;
                        break;
                    }
                }
                if (sock_bar == 0)
                    show_sock = 0;
            }

            blank_row(scr, y, x, bw, right_edge);
            if (show_sock) {
                int cx = x + 2;
                for (int g = 0; g < n_sock; g++) {
                    char seg[32];
                    snprintf(seg, sizeof seg, g ? " | CPU%d: " : "CPU%d: ",
                             g);
                    safe_addstr(scr, y, cx, seg, 0, border_x);
                    cx += (int)strlen(seg);
                    draw_bar(scr, y, cx, spct[g], sock_bar, COLOR_CPU,
                             border_x, 1);
                    cx += sock_bar;
                    snprintf(seg, sizeof seg, " %5.1f%%", spct[g]);
                    safe_addstr(scr, y, cx, seg, 0, border_x);
                    cx += (int)strlen(seg);
                }
            } else {
                int bar_w =
                    bar_width(bw, 0, 7 + (int)strlen(pct_info) + 1);
                safe_addstr(scr, y, x, "│ CPU:", 0, right_edge);
                draw_bar(scr, y, x + 7, cpu_pct, bar_w, COLOR_CPU, border_x,
                         1);
                safe_addstr(scr, y, x + 7 + bar_w, pct_info, 0, border_x);
            }
            safe_addstr(scr, y, border_x, "│", 0, right_edge);
            y += 1;
        }
        box_footer(scr, y, x, bw, right_edge);
        y += gap;
        (void)app;
        return y;
    }

    int col_w[MAX_CORE_COLS], col_x[MAX_CORE_COLS];
    int rem = content_width - gap_width * (n_cols - 1);
    for (int c = 0; c < n_cols; c++)
        col_w[c] = rem / n_cols;
    /* odd remainder widens the right-hand cells, matching the old 2-col rule */
    for (int c = n_cols - 1, extra = rem - (rem / n_cols) * n_cols;
         c >= 0 && extra > 0; c--, extra--)
        col_w[c] += 1;
    col_x[0] = 0;
    for (int c = 1; c < n_cols; c++)
        col_x[c] = col_x[c - 1] + col_w[c - 1] + gap_width;

    for (int i = 0; i < rows; i++) {
        if (y >= height - 3)
            break;
        char cell[BUF];
        int bar_start[MAX_CORE_COLS] = { 0 };
        int filled[MAX_CORE_COLS] = { 0 };
        int bar_w[MAX_CORE_COLS] = { 0 };
        size_t pos = 0;
        pos += (size_t)snprintf(line + pos, sizeof line - pos, "│ ");
        for (int c = 0; c < n_cols; c++) {
            int idx = i + c * rows;
            cell[0] = '\0';
            if (idx < core_count)
                core_cell(idx, s->per_core[idx], col_w[c], label_width, cell,
                          sizeof cell, &bar_start[c], &filled[c],
                          &bar_w[c]);
            if (!cell[0])
                u8_fit(cell, sizeof cell, "", col_w[c]);
            pos += (size_t)snprintf(line + pos, sizeof line - pos, "%s", cell);
            if (c + 1 < n_cols)
                pos += (size_t)snprintf(line + pos, sizeof line - pos, "  ");
        }
        snprintf(line + pos, sizeof line - pos, " │");
        safe_addstr(scr, y, x, line, 0, right_edge);

        for (int c = 0; c < n_cols; c++) {
            if (filled[c] > 0) {
                /* Heat gradient: recolor the filled blocks by cell
                 * position (same rule as every other util bar). */
                paint_bar_gradient(scr, y, x + 2 + col_x[c] + bar_start[c],
                                   filled[c], bar_w[c], x + bw - 1);
            }
        }
        y += 1;
    }

    box_footer(scr, y, x, bw, right_edge);
    y += gap;
    (void)app;
    return y;
}

/* ---- GPU section (mirrors _draw_gpu_section, NVIDIA only) ---- */

static const char *gpu_section_title(const Snapshot *snap)
{
    if (snap->n_gpus == 0) {
        if (gpu_backend_nvidia())
            return "NVIDIA GPU(s)";
        if (gpu_backend_apple())
            return "Apple GPU";
        return "GPU";
    }
    return "GPUs";
}

static const char *gpu_no_data_message(void)
{
    if (gpu_backend_nvidia())
        return "No NVIDIA GPUs found or nvidia-smi not available";
    if (gpu_backend_apple())
        return "No GPU data available (powermetrics may need entitlements)";
    return "No GPU detected or GPU monitoring unavailable";
}

static int draw_gpu_section(App *app, WINDOW *scr, int y, int x, int height,
                            const Snapshot *snap, int bw, int gap,
                            int compact)
{
    int right_edge = x + bw;
    int border_x = x + bw - 1;
    /* Inline mini-bar length for compact lines: on tight boxes a 10-block
     * bar plus the GPU name would not fit at all and the drop loop would
     * kill the whole Util segment, so shrink the bar before that happens. */
    const int mini = compact ? (bw - 3 >= 50 ? GPU_MINI_BAR : 6) : 0;
    char line[BUF];

    box_header(scr, y, x, bw, right_edge);
    y += 1;
    const char *gpu_title = gpu_section_title(snap);
    snprintf(line, sizeof line, "│ %s", gpu_title);
    u8_fit(line, sizeof line, line, bw - 1);
    strncat(line, "│", BUF - strlen(line) - 1);
    safe_addstr(scr, y, x, line, 0, right_edge);
    safe_addstr(scr, y, x + 2, gpu_title, COLOR_PAIR(COLOR_HEADER) | A_BOLD,
                border_x);
    y += 1;
    box_rule(scr, y, x, bw, right_edge);
    y += 1;

    if (snap->n_gpus == 0) {
        snprintf(line, sizeof line, "│ %s", gpu_no_data_message());
        u8_fit(line, sizeof line, line, bw - 1);
        strncat(line, "│", BUF - strlen(line) - 1);
        safe_addstr(scr, y, x, line, 0, right_edge);
        y += 1;
    } else {
        for (int g = 0; g < snap->n_gpus; g++) {
            const Gpu *gpu = &snap->gpus[g];
            if (y >= height - 2)
                break;

            /* Row 1: name | Util | Temp | Power, dropping segments to fit.
             * In compact mode VRAM joins this row and the bar row below is
             * skipped: one line per GPU keeps both cards visible when the
             * terminal is too short for the full two-row treatment. */
            char segs[5][160];
            int nsegs = 0;
            if (gpu->is_uma) {
                if (gpu->gpu_cores > 0)
                    snprintf(segs[nsegs++], 160, "%s (%d-core GPU)",
                             gpu->name, gpu->gpu_cores);
                else
                    snprintf(segs[nsegs++], 160, "%s", gpu->name);
            } else {
                snprintf(segs[nsegs++], 160, "GPU %s: %s", gpu->idx,
                         gpu->name);
            }
            if (compact) {
                /* Compact lines carry an inline mini bar so the single row
                 * keeps a visual gauge, not just a number. On tight boxes a
                 * 10-block bar plus the name would not fit at all and the
                 * drop loop would kill the whole Util segment, so shrink the
                 * bar before that happens. */
                char mbar[4 * GPU_MINI_BAR + 1];
                bar_string(mbar, sizeof mbar,
                           bar_filled(gpu->gpu_util, mini), mini);
                snprintf(segs[nsegs++], 160, "Util: %s %5.1f%%", mbar,
                         gpu->gpu_util);
                if (!gpu->is_uma && gpu->mem_total > 0) {
                    double mp = gpu->mem_used / gpu->mem_total * 100.0;
                    bar_string(mbar, sizeof mbar, bar_filled(mp, mini), mini);
                    snprintf(segs[nsegs++], 160, "VRAM: %s %.1f/%.1fG", mbar,
                             gpu->mem_used / 1024.0, gpu->mem_total / 1024.0);
                }
            } else {
                snprintf(segs[nsegs++], 160, "Util: %.1f%%", gpu->gpu_util);
            }
            if (gpu->temp > 0)
                snprintf(segs[nsegs++], 160, "Temp: %.0f°C", gpu->temp);
            if (gpu->power > 0)
                snprintf(segs[nsegs++], 160, "Power: %.1fW", gpu->power);

            int content_width = bw - 3;
            char joined[512];
            for (;;) {
                joined[0] = '\0';
                size_t pos = 0;
                for (int i = 0; i < nsegs; i++) {
                    int w = snprintf(joined + pos, sizeof joined - pos,
                                     i ? " | %s" : "%s", segs[i]);
                    if (w > 0 && (size_t)w < sizeof joined - pos)
                        pos += (size_t)w;
                }
                if (nsegs <= 1 || u8_len(joined) <= content_width)
                    break;
                nsegs--;
            }
            char header[512];
            u8_clip(header, sizeof header, joined, content_width);

            blank_row(scr, y, x, bw, right_edge);
            snprintf(line, sizeof line, "│ %s", header);
            safe_addstr(scr, y, x, line, 0, border_x);
            safe_addstr(scr, y, border_x, "│", 0, right_edge);
            if (compact) {
                /* Recolor the inline mini bars with the same heat gradient
                 * the full-size bars carry (util and VRAM alike). */
                const char *up = strstr(header, "Util: ");
                if (up) {
                    int f = bar_filled(gpu->gpu_util, mini);
                    if (f > 0) {
                        paint_bar_gradient(scr, y,
                                           x + 2 + u8_span(header, up) + 6,
                                           f, mini, border_x);
                    }
                }
                const char *vp = strstr(header, "VRAM: ");
                if (vp && !gpu->is_uma && gpu->mem_total > 0) {
                    double mp = gpu->mem_used / gpu->mem_total * 100.0;
                    int f = bar_filled(mp, mini);
                    if (f > 0) {
                        paint_bar_gradient(scr, y,
                                           x + 2 + u8_span(header, vp) + 6,
                                           f, mini, border_x);
                    }
                }
            }
            y += 1;
            if (compact || y >= height - 2)
                continue;

            /* Row 2: Util bar (left) | VRAM or UMA info (right, when wide) */
            char util_info[32];
            snprintf(util_info, sizeof util_info, " %6.1f%%", gpu->gpu_util);

            if (gpu->is_uma) {
                const char *uma_text = "UMA: shared w/ system memory";
                int uma_overhead = 7 + (int)strlen(util_info) + 2 +
                                   (int)strlen(uma_text) + 1;
                int uma_two_col = (bw - 2 - uma_overhead) >= MIN_BAR_WIDTH;
                int uma_bar_w = bar_width(
                    bw, 0,
                    uma_two_col ? uma_overhead
                                : 7 + (int)strlen(util_info) + 1);

                blank_row(scr, y, x, bw, right_edge);
                safe_addstr(scr, y, x, "│ Util:", 0, right_edge);
                draw_bar(scr, y, x + 7, gpu->gpu_util, uma_bar_w, COLOR_CPU,
                         border_x, 1);
                safe_addstr(scr, y, x + 7 + uma_bar_w, util_info, 0,
                            border_x);
                if (uma_two_col) {
                    safe_addstr(scr, y, x + 7 + uma_bar_w +
                                        (int)strlen(util_info) + 2,
                                uma_text, 0, border_x);
                    safe_addstr(scr, y, border_x, "│", 0, right_edge);
                    y += 1;
                } else {
                    safe_addstr(scr, y, border_x, "│", 0, right_edge);
                    y += 1;
                    if (y < height - 2) {
                        char uma_clip[160];
                        u8_clip(uma_clip, sizeof uma_clip, uma_text, bw - 4);
                        blank_row(scr, y, x, bw, right_edge);
                        snprintf(line, sizeof line, "│ %s", uma_clip);
                        safe_addstr(scr, y, x, line, 0, border_x);
                        y += 1;
                    }
                }
            } else {
                double mem_pct = gpu->mem_total > 0
                                     ? gpu->mem_used / gpu->mem_total * 100.0
                                     : 0.0;
                double mem_used_gb = gpu->mem_used / 1024.0;
                double mem_total_gb = gpu->mem_total / 1024.0;
                char vram_info[64];
                snprintf(vram_info, sizeof vram_info, " %5.1fGB/%4.1fG %5.1f%%",
                         mem_used_gb, mem_total_gb, mem_pct);

                int two_col = bw >= GPU_TWO_COL_MIN;
                int bar_w;
                if (two_col) {
                    int overhead = 7 + (int)strlen(util_info) + 2 + 5 +
                                   (int)strlen(vram_info) + 1;
                    bar_w = bar_width(bw, 1, overhead);
                } else {
                    int overhead = 7 + (int)strlen(util_info) + 1;
                    bar_w = bar_width(bw, 0, overhead);
                }

                blank_row(scr, y, x, bw, right_edge);
                safe_addstr(scr, y, x, "│ Util:", 0, right_edge);
                draw_bar(scr, y, x + 7, gpu->gpu_util, bar_w, COLOR_CPU,
                         border_x, 1);
                safe_addstr(scr, y, x + 7 + bar_w, util_info, 0, border_x);

                if (two_col) {
                    int rcs = x + 7 + bar_w + (int)strlen(util_info) + 2;
                    safe_addstr(scr, y, rcs, "VRAM:", 0, border_x);
                    draw_bar(scr, y, rcs + 5, mem_pct, bar_w, COLOR_VRAM,
                             border_x, 1);
                    safe_addstr(scr, y, rcs + 5 + bar_w, vram_info, 0,
                                border_x);
                    safe_addstr(scr, y, border_x, "│", 0, right_edge);
                    y += 1;
                } else {
                    safe_addstr(scr, y, border_x, "│", 0, right_edge);
                    y += 1;
                    if (y < height - 2) {
                        int vram_overhead = 7 + (int)strlen(vram_info) + 1;
                        int vram_bar_w = bar_width(bw, 0, vram_overhead);
                        blank_row(scr, y, x, bw, right_edge);
                        safe_addstr(scr, y, x, "│ VRAM:", 0, right_edge);
                        draw_bar(scr, y, x + 7, mem_pct, vram_bar_w,
                                 COLOR_VRAM, border_x, 1);
                        safe_addstr(scr, y, x + 7 + vram_bar_w, vram_info, 0,
                                    border_x);
                        safe_addstr(scr, y, border_x, "│", 0, right_edge);
                        y += 1;
                    }
                }
            }

            if (!compact && y < height - 2 && atoi(gpu->idx) < snap->n_gpus - 1) {
                box_rule(scr, y, x, bw, right_edge);
                y += 1;
            }
        }
    }

    box_footer(scr, y, x, bw, right_edge);
    y += gap;
    (void)app;
    return y;
}

/* ---- GPU processes section (mirrors _draw_gpu_processes_section) ---- */

static void draw_scrolled_process_line(WINDOW *scr, int y, int x, int scroll_x,
                                       const char *fixed, const char *command,
                                       int width)
{
    int view_width = width - 4 > 1 ? width - 4 : 1;
    char fixed_visible[160];
    char cmd_slice[512];
    char visible[700];
    char line[BUF];

    u8_clip(fixed_visible, sizeof fixed_visible, fixed, view_width);
    int cmd_width = view_width - u8_len(fixed_visible);
    if (cmd_width < 0)
        cmd_width = 0;
    int scroll = scroll_x > 0 ? scroll_x : 0;
    u8_slice(cmd_slice, sizeof cmd_slice, command, scroll, cmd_width);
    snprintf(visible, sizeof visible, "%s%s", fixed_visible, cmd_slice);
    u8_fit(visible, sizeof visible, visible, view_width);
    snprintf(line, sizeof line, "│ %s │", visible);
    safe_addstr(scr, y, x, line, 0, x + width);
}

static int draw_gpu_processes_section(App *app, WINDOW *scr, int y, int x,
                                      int height, const Snapshot *snap, int bw,
                                      int gap)
{
    int right_edge = x + bw;
    char line[BUF];
    char hdr[128];

    int max_scroll = max_process_scroll(bw, snap->procs, snap->n_procs);
    if (app->process_scroll_x < 0)
        app->process_scroll_x = 0;
    if (app->process_scroll_x > max_scroll)
        app->process_scroll_x = max_scroll;

    box_header(scr, y, x, bw, right_edge);
    y += 1;

    char inner[64];
    snprintf(inner, sizeof inner, " GPU PROCESSES  ←/→ scroll %d",
             app->process_scroll_x);
    snprintf(line, sizeof line, "│%s", inner);
    u8_fit(line, sizeof line, line, bw - 1);
    strncat(line, "│", BUF - strlen(line) - 1);
    safe_addstr(scr, y, x, line, 0, right_edge);
    safe_addstr(scr, y, x + 1, inner, COLOR_PAIR(COLOR_HEADER) | A_BOLD,
                x + bw - 1);
    y += 1;

    box_rule(scr, y, x, bw, right_edge);
    y += 1;

    gpu_process_header(hdr, sizeof hdr);
    snprintf(line, sizeof line, "│ %s", hdr);
    u8_fit(line, sizeof line, line, bw - 1);
    strncat(line, "│", BUF - strlen(line) - 1);
    safe_addstr(scr, y, x, line, 0, right_edge);
    y += 1;

    /* The app footer needs only the last row, so content may use height-2. */
    if (y < height - 2) {
        box_rule(scr, y, x, bw, right_edge);
        y += 1;
    }

    if (snap->n_procs == 0) {
        if (y < height - 2) {
            draw_scrolled_process_line(scr, y, x, app->process_scroll_x, "",
                                       "No active GPU compute processes", bw);
            y += 1;
        }
    } else {
        for (int i = 0; i < snap->n_procs; i++) {
            char fixed[128];
            char command[1024];
            if (y >= height - 2)
                break;
            gpu_process_fixed_prefix(fixed, sizeof fixed, &snap->procs[i]);
            proc_command(command, sizeof command, &snap->procs[i]);
            draw_scrolled_process_line(scr, y, x, app->process_scroll_x, fixed,
                                       command, bw);
            y += 1;
        }
    }

    box_footer(scr, y, x, bw, right_edge);
    y += gap;
    return y;
}

/* ---- frame (mirrors _draw_frame) ---- */

/* Header/footer status bars in the footer-bar palette (see
 * COLOR_CHROME_* in termmon.h): a full-width blue panel row carrying bold
 * periwinkle brand/key glyphs, dim slate labels and darker separators. */
typedef struct {
    const char *text;
    chtype attr;
} BarSeg;

static void chrome_bar(WINDOW *scr, int y, int width, const BarSeg *segs, int n)
{
    /* Paint the row first so the bar spans the screen, not just the text.
     * mvwhline is deliberately NOT used: on the last screen row it hit the
     * bottom-right corner, ERRed and scrolled frames. safe_addstr clips at
     * width-1, the same corner-avoiding convention the legacy bars use. */
    static char pad[1024];
    int fill = width > 1023 ? 1023 : width - 1;
    memset(pad, ' ', (size_t)fill);
    pad[fill] = '\0';
    safe_addstr(scr, y, 0, pad, COLOR_PAIR(COLOR_CHROME_BG), 0);
    int x = 0;
    for (int i = 0; i < n; i++) {
        safe_addstr(scr, y, x, segs[i].text, segs[i].attr, width - 1);
        x += u8_len(segs[i].text);
    }
}

static void add_combo(BarSeg *segs, int *n, const char *key, const char *label)
{
    segs[(*n)++] = (BarSeg){key, COLOR_PAIR(COLOR_CHROME_KEY) | A_BOLD};
    segs[(*n)++] = (BarSeg){label, COLOR_PAIR(COLOR_CHROME_LABEL)};
}

/* full=0 renders the compact "termmon x.y.z | clock" header */
static void draw_header(WINDOW *scr, int width, const char *clockstr, int full)
{
    char brand[64];
    snprintf(brand, sizeof brand, full ? " termmon %s - System Monitor"
                                       : " termmon %s",
             TERMMON_VERSION);
    BarSeg segs[10];
    int n = 0;
    segs[n++] = (BarSeg){brand, COLOR_PAIR(COLOR_CHROME_KEY) | A_BOLD};
    segs[n++] = (BarSeg){" | ", COLOR_PAIR(COLOR_CHROME_STATUS)};
    segs[n++] = (BarSeg){clockstr, COLOR_PAIR(COLOR_CHROME_LABEL)};
    segs[n++] =
        (BarSeg){full ? " | " : " ", COLOR_PAIR(COLOR_CHROME_STATUS)};
    if (full) {
        add_combo(segs, &n, "q", ":quit ");
        add_combo(segs, &n, "r", ":rate ");
        add_combo(segs, &n, "h", ":help ");
    }
    chrome_bar(scr, 0, width, segs, n);
}

/* 0 full, 1 = no refresh prefix, 2 = quit+help only (same ladder as the
 * legacy single-string footer). row = last screen row, same value the
 * legacy A_REVERSE path uses (stdscr's getmaxy can lag a resize). */
static void draw_footer(WINDOW *scr, int row, int width, const char *iv,
                        int variant)
{
    char status[48];
    BarSeg segs[10];
    int n = 0;
    if (variant == 0) {
        snprintf(status, sizeof status, " Refresh: %ss | ", iv);
        segs[n++] = (BarSeg){status, COLOR_PAIR(COLOR_CHROME_STATUS)};
        add_combo(segs, &n, "q", ":quit ");
        add_combo(segs, &n, "r", ":rate ");
        add_combo(segs, &n, "h", ":help ");
        add_combo(segs, &n, "←/→", ":process scroll ");
    } else {
        segs[n++] = (BarSeg){" ", COLOR_PAIR(COLOR_CHROME_STATUS)};
        add_combo(segs, &n, "q", ":quit ");
        if (variant == 1) {
            add_combo(segs, &n, "r", ":rate ");
            add_combo(segs, &n, "h", ":help ");
            add_combo(segs, &n, "←/→", ":scroll ");
        } else {
            add_combo(segs, &n, "h", ":help ");
        }
    }
    chrome_bar(scr, row, width, segs, n);
}


void draw(App *app, WINDOW *scr)
{
    Snapshot snap;
    snapshot(app, &snap);

    int height, width;
    getmaxyx(scr, height, width);

    curs_set(0);
    werase(scr);

    if (width < MIN_BOX_WIDTH || height < 6) {
        char msg[64];
        snprintf(msg, sizeof msg, "Terminal too small");
        u8_clip(msg, sizeof msg, msg, width - 1 > 0 ? width - 1 : 0);
        safe_addstr(scr, 0, 0, msg, 0, 0);
        if (height > 1) {
            snprintf(msg, sizeof msg, "%dx%d", width, height);
            u8_clip(msg, sizeof msg, msg, width - 1 > 0 ? width - 1 : 0);
            safe_addstr(scr, 1, 0, msg, 0, 0);
        }
        wrefresh(scr);
        return;
    }

    int bw = width - 2;
    if (bw > MAX_BOX_WIDTH)
        bw = MAX_BOX_WIDTH;
    if (bw < MIN_BOX_WIDTH)
        bw = MIN_BOX_WIDTH;
    app->box_width = bw;

    time_t t = time(NULL);
    struct tm *tm = localtime(&t);
    char clockstr[16];
    strftime(clockstr, sizeof clockstr, "%H:%M:%S", tm);

    char title[256];
    int hdr_full = 1;
    snprintf(title, sizeof title,
             " termmon %s - System Monitor | %s | q:quit r:rate h:help ",
             TERMMON_VERSION, clockstr);
    if (u8_len(title) > width - 1) {
        snprintf(title, sizeof title, " termmon %s | %s ", TERMMON_VERSION,
                 clockstr);
        hdr_full = 0;
    }
    u8_fit(title, sizeof title, title, width - 1);
    if (COLORS >= 256)
        draw_header(scr, width, clockstr, hdr_full);
    else
        safe_addstr(scr, 0, 0, title, A_REVERSE, 0);

    int y = 2;
    int x = (width - bw) / 2;
    if (x < 1)
        x = 1;
    if (x + bw > width) {
        x = width - bw;
        if (x < 0)
            x = 0;
    }

    /* Vertical budget: the process table is the point of this dashboard, so
     * reserve its minimum viable height (chrome + up to 3 rows + footers)
     * and let the CPU/GPU sections clip against that. Without the reserve a
     * short terminal (e.g. Termius on an iPad) lets the CPU core rows eat
     * every line and the process table silently degrades to just its header. */
    int want = snap.n_procs > 3 ? 3 : (snap.n_procs < 1 ? 1 : snap.n_procs);
    int proc_min = 7 + want; /* header+title+rule+colhdr+rule+rows+box footer + app footer */
    int n_gpus = snap.n_gpus;
    /* Full GPU section: chrome 4 + per-GPU rows + inter-GPU rules. Below
     * GPU_TWO_COL_MIN the Util and VRAM bars stack, so each GPU costs THREE
     * rows there, not two — under-counting that was what crushed the process
     * table at 50 cols. */
    int gpu_full =
        n_gpus > 0 ? 3 + n_gpus * ((bw >= GPU_TWO_COL_MIN) ? 3 : 4) : 6;

    /* Inter-section spacing: one blank row between boxes (gap 2) whenever
     * everything fits comfortably; on short terminals drop the blank rows
     * (gap 1) and hand the three reclaimed rows back to the budget.
     * 12 = title rows + memory section in full + the three blank rows. */
    int cpu_full = 4 + (snap.sys.core_count + 1) / 2; /* chrome + 2-col rows + footer */
    int gap = height >= 12 + cpu_full + gpu_full + proc_min ? 2 : 1;

    /* Each section gets an ABSOLUTE bottom limit: everything up to the exact
     * minimum needs of the sections below it. (The old scheme handed every
     * section a fixed budget measured from the top of the screen, so a
     * section that ended early — e.g. an empty CPU grid — stranded its slack
     * and later sections clipped content even though free rows sat above
     * them.) A section that ends early now hands its slack to the next one
     * automatically, because the next one starts where the previous ended.
     * The +2 paddings on cpu/gpu compensate their internal one-row
     * conservatism so the limit really is the limit. */
    int gpu_compact = 0;
    int gpu_exact = gpu_full;
    /* Rows the per-core grid needs at the slimmest cell tier, so the budget
     * reserves a real grid when one can show EVERY core, and just the one
     * summary bar row the CPU section falls back to otherwise. (v1.28
     * semantics kept verbatim: the golden parity with the frozen oracle
     * rides on this number.) */
    int cc = snap.sys.core_count > MAX_CORES ? MAX_CORES : snap.sys.core_count;
    int probe_w = cc > 1 ? cc - 1 : 0;
    char probe[64];
    snprintf(probe, sizeof probe, "Core %d:", probe_w);
    int cpu_content = 1;
    if (cc > 0) {
        int n_micro = cpu_core_columns(bw - 4, (int)strlen(probe) + 1, 7, 2,
                                       cc, 1);
        int grid_rows_min = (cc + n_micro - 1) / n_micro;
        /* 2 rows only when a grid can actually show every core in 2;
         * otherwise the section falls back to the 1-row summary bar. */
        cpu_content = grid_rows_min <= 2 ? grid_rows_min : 1;
    }
    if (n_gpus > 0 && gap == 1 &&
        height < 2 + 4 + 4 + cpu_content + gpu_full + proc_min) {
        /* Too short for full GPU rows AND the CPU content: one line per GPU
         * (name + util + VRAM merged, no separators) buys it back. */
        gpu_compact = 1;
        gpu_exact = 4 + n_gpus; /* chrome + one row per GPU, no rules */
    }
    while (cpu_content > 0 &&
           2 + 4 + 4 + cpu_content + gpu_exact + proc_min > height)
        cpu_content--;

    int mem_h = height - gpu_exact - proc_min - 4 - cpu_content;
    if (mem_h < 6)
        mem_h = 6;
    int cpu_h = height - gpu_exact - proc_min + 2;
    int gpu_h = height - proc_min + 2;
    if (cpu_h < 1)
        cpu_h = 1;
    if (gpu_h < 1)
        gpu_h = 1;

    y = draw_memory_section(app, scr, y, x, mem_h, &snap, bw, gap);
    y = draw_cpu_section(app, scr, y, x, cpu_h, &snap, bw, gap);
    y = draw_gpu_section(app, scr, y, x, gpu_h, &snap, bw, gap, gpu_compact);
    y = draw_gpu_processes_section(app, scr, y, x, height, &snap, bw, gap);

    char footer[256];
    char iv[32];
    fmt_interval(iv, sizeof iv, get_refresh_interval());
    int ftr_variant = 0;
    snprintf(footer, sizeof footer,
             " Refresh: %ss | q:quit r:rate h:help ←/→:process scroll ", iv);
    if (u8_len(footer) > width - 1) {
        snprintf(footer, sizeof footer, " q:quit r:rate h:help ←/→:scroll ");
        ftr_variant = 1;
    }
    if (u8_len(footer) > width - 1) {
        snprintf(footer, sizeof footer, " q:quit h:help ");
        ftr_variant = 2;
    }
    u8_fit(footer, sizeof footer, footer, width - 1);
    if (COLORS >= 256)
        draw_footer(scr, height - 1, width, iv, ftr_variant);
    else
        safe_addstr(scr, height - 1, 0, footer, A_REVERSE, 0);

    wrefresh(scr);
}

/* ---- help popup (mirrors _show_help) ---- */

void show_help(App *app, WINDOW *scr)
{
    static const char *help_lines[] = {
        " q  - Quit",
        " r  - Cycle refresh rate",
        " h  - Show help (this)",
        " ←→ - Scroll process table",
    };
    const int n_help = 4;

    draw(app, scr);

    int h, w;
    getmaxyx(scr, h, w);

    int box_w = w - 2 > 0 ? w - 2 : 0;
    if (box_w > 36)
        box_w = 36;
    int max_h = h - 2 > 0 ? h - 2 : 0;
    int box_h = n_help + 6 < max_h ? n_help + 6 : max_h;
    if (box_w < 12 || box_h < 6)
        return;
    int visible = box_h - 6;

    int start_y = (h - box_h) / 2;
    if (start_y < 0)
        start_y = 0;
    int start_x = (w - box_w) / 2;
    if (start_x < 0)
        start_x = 0;

    chtype popup_attr = COLOR_PAIR(COLOR_POPUP);

    timeout(-1);

    char blanks[64];
    char border[64];
    rep_utf8(blanks, sizeof blanks, " ", box_w);
    for (int row = 0; row < box_h; row++)
        safe_addstr(scr, start_y + row, start_x, blanks, popup_attr, 0);

    rep_utf8(border, sizeof border, "-", box_w - 2);
    char bt[72];
    snprintf(bt, sizeof bt, "+%s+", border);
    safe_addstr(scr, start_y, start_x, bt, popup_attr, 0);
    safe_addstr(scr, start_y + box_h - 1, start_x, bt, popup_attr, 0);
    for (int row = 1; row < box_h - 1; row++) {
        safe_addstr(scr, start_y + row, start_x, "|", popup_attr, 0);
        safe_addstr(scr, start_y + row, start_x + box_w - 1, "|", popup_attr,
                    0);
    }

    const char *title = " KEYBINDINGS ";
    int title_x = start_x + (box_w - u8_len(title)) / 2;
    if ((box_w - u8_len(title)) / 2 < 0)
        title_x = start_x;
    safe_addstr(scr, start_y + 1, title_x, title,
                COLOR_PAIR(COLOR_SWAP) | A_BOLD, start_x + box_w - 1);

    safe_addstr(scr, start_y + 2, start_x + 1, border, popup_attr,
                start_x + box_w - 1);

    for (int i = 0; i < visible && i < n_help; i++) {
        char pad[128];
        char tmp[128];
        snprintf(tmp, sizeof tmp, " %s", help_lines[i]);
        u8_fit(pad, sizeof pad, tmp, box_w - 2);
        safe_addstr(scr, start_y + 3 + i, start_x + 1, pad, popup_attr,
                    start_x + box_w - 1);
    }

    char prompt[128];
    char centered[128];
    u8_center(centered, sizeof centered, " Press any key ", box_w - 2);
    u8_fit(prompt, sizeof prompt, centered, box_w - 2);
    safe_addstr(scr, start_y + box_h - 2, start_x + 1, prompt, popup_attr,
                start_x + box_w - 1);

    wrefresh(scr);
    wgetch(scr);

    timeout(50);
}
