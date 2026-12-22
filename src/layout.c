/* Pure layout math and UTF-8 text ops. The C renderer measures terminal
 * cells, not codepoints: ASCII and single-width UTF-8 retain the Python
 * oracle's behavior, while wide/combining text is intentionally cell-aware. */
#include "termmon.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#define MAX_SEGMENTS 8

/* Decode one well-formed UTF-8 codepoint. Invalid input returns zero and is
 * handled as a one-byte replacement character by the callers. */
static size_t utf8_decode(const unsigned char *s, size_t remaining,
                          unsigned long *cp)
{
    if (remaining == 0)
        return 0;
    if (s[0] < 0x80) {
        *cp = s[0];
        return 1;
    }
    if (s[0] >= 0xC2 && s[0] <= 0xDF) {
        if (remaining < 2 || (s[1] & 0xC0) != 0x80)
            return 0;
        *cp = ((unsigned long)(s[0] & 0x1F) << 6) | (s[1] & 0x3F);
        return 2;
    }
    if (s[0] >= 0xE0 && s[0] <= 0xEF) {
        if (remaining < 3 || (s[1] & 0xC0) != 0x80 ||
            (s[2] & 0xC0) != 0x80)
            return 0;
        unsigned long value = ((unsigned long)(s[0] & 0x0F) << 12) |
                              ((unsigned long)(s[1] & 0x3F) << 6) |
                              (s[2] & 0x3F);
        if (value < 0x800 || (value >= 0xD800 && value <= 0xDFFF))
            return 0;
        *cp = value;
        return 3;
    }
    if (s[0] >= 0xF0 && s[0] <= 0xF4) {
        if (remaining < 4 || (s[1] & 0xC0) != 0x80 ||
            (s[2] & 0xC0) != 0x80 || (s[3] & 0xC0) != 0x80)
            return 0;
        unsigned long value = ((unsigned long)(s[0] & 0x07) << 18) |
                              ((unsigned long)(s[1] & 0x3F) << 12) |
                              ((unsigned long)(s[2] & 0x3F) << 6) |
                              (s[3] & 0x3F);
        if (value < 0x10000 || value > 0x10FFFF)
            return 0;
        *cp = value;
        return 4;
    }
    return 0;
}

/* wcwidth() is locale-dependent: in the C locale it rejects every non-ASCII
 * codepoint. Use common Unicode ranges as a deterministic, approximate
 * fallback where wcwidth() lacks usable locale data. */
static int unicode_cell_width(unsigned long cp)
{
    if ((cp >= 0x0300 && cp <= 0x036F) ||
        (cp >= 0x1AB0 && cp <= 0x1AFF) ||
        (cp >= 0x1DC0 && cp <= 0x1DFF) ||
        (cp >= 0x20D0 && cp <= 0x20FF) ||
        (cp >= 0xFE20 && cp <= 0xFE2F) ||
        (cp >= 0xFE00 && cp <= 0xFE0F) ||
        (cp >= 0xE0100 && cp <= 0xE01EF) ||
        cp == 0x200B || cp == 0x200C || cp == 0x200D ||
        cp == 0x2060 || cp == 0xFEFF)
        return 0;
    if ((cp >= 0x1100 && cp <= 0x115F) ||
        (cp >= 0x2E80 && cp <= 0xA4CF) ||
        (cp >= 0xAC00 && cp <= 0xD7A3) ||
        (cp >= 0xF900 && cp <= 0xFAFF) ||
        (cp >= 0xFE10 && cp <= 0xFE19) ||
        (cp >= 0xFE30 && cp <= 0xFE6F) ||
        (cp >= 0xFF00 && cp <= 0xFF60) ||
        (cp >= 0xFFE0 && cp <= 0xFFE6) ||
        (cp >= 0x1F300 && cp <= 0x1FAFF) ||
        (cp >= 0x20000 && cp <= 0x3FFFD))
        return 2;
    return 1;
}

/* Return the terminal-cell width of one codepoint. A ZWJ joins the following
 * visible codepoint into the preceding emoji cluster instead of charging for
 * every emoji in the sequence. */
static int utf8_width(unsigned long cp, int *join)
{
    if (cp == 0x200D) {
        *join = 1;
        return 0;
    }
    if (cp < 0x20 || cp == 0x7F || (cp >= 0x80 && cp < 0xA0)) {
        *join = 0;
        return 1;
    }
    int width = wcwidth((wchar_t)cp);
    if (width < 0)
        width = unicode_cell_width(cp);
    if (width == 0)
        return 0; /* combining mark/variation selector: preserve join state */
    if (*join) {
        *join = 0;
        return 0;
    }
    *join = 0;
    return width;
}

static size_t utf8_next(const unsigned char **p, size_t remaining,
                        unsigned long *cp, int *width, int *join, int *valid)
{
    const unsigned char *s = *p;
    size_t len = utf8_decode(s, remaining, cp);
    *valid = len != 0;
    if (len == 0) {
        len = 1;
        *cp = *s;
    }
    *width = utf8_width(*cp, join);
    *p = s + len;
    return len;
}

static int utf8_append(char *dst, size_t cap, size_t *used,
                       const unsigned char *src, size_t len,
                       unsigned long cp, int valid)
{
    if (!valid || cp < 0x20 || cp == 0x7F ||
        (cp >= 0x80 && cp < 0xA0)) {
        if (*used + 1 >= cap)
            return 0;
        dst[(*used)++] = '?';
        return 1;
    }
    if (*used + len >= cap)
        return 0;
    memmove(dst + *used, src, len);
    *used += len;
    return 1;
}

int u8_len(const char *s)
{
    int cells = 0;
    int join = 0;
    const unsigned char *p = (const unsigned char *)s;
    size_t remaining = strlen(s);
    while (*p) {
        unsigned long cp;
        int width, valid;
        remaining -= utf8_next(&p, remaining, &cp, &width, &join, &valid);
        if (width > 0)
            cells += width;
    }
    return cells;
}

const char *u8_skip(const char *s, int n)
{
    if (n <= 0)
        return s;
    const unsigned char *p = (const unsigned char *)s;
    size_t remaining = strlen(s);
    int cells = 0;
    int join = 0;
    while (*p) {
        const unsigned char *next = p;
        unsigned long cp;
        int width, valid, next_join = join;
        size_t len = utf8_next(&next, remaining, &cp, &width, &next_join,
                               &valid);
        if (cells >= n && width > 0)
            break;
        p = next;
        remaining -= len;
        join = next_join;
        if (width > 0)
            cells += width;
    }
    return (const char *)p;
}

void u8_clip(char *dst, size_t cap, const char *src, int max_cells)
{
    if (cap == 0)
        return;
    if (max_cells <= 0) {
        dst[0] = '\0';
        return;
    }

    size_t used = 0;
    int cells = 0;
    int join = 0;
    const unsigned char *p = (const unsigned char *)src;
    size_t remaining = strlen(src);
    while (*p) {
        const unsigned char *s = p;
        unsigned long cp;
        int width, valid;
        size_t len = utf8_next(&p, remaining, &cp, &width, &join, &valid);
        remaining -= len;
        if (width > 0 && cells + width > max_cells)
            break;
        if (!utf8_append(dst, cap, &used, s, len, cp, valid))
            break;
        if (width > 0)
            cells += width;
    }
    dst[used] = '\0';
}

void u8_slice(char *dst, size_t cap, const char *src, int skip, int count)
{
    u8_clip(dst, cap, u8_skip(src, skip > 0 ? skip : 0), count);
}

void u8_fit(char *dst, size_t cap, const char *src, int n)
{
    if (cap == 0)
        return;
    u8_clip(dst, cap, src, n);
    size_t i = strlen(dst);
    int cells = u8_len(dst);
    while (cells < n && i + 1 < cap) {
        dst[i++] = ' ';
        cells++;
    }
    dst[i] = '\0';
}

void u8_center(char *dst, size_t cap, const char *src, int width)
{
    if (cap == 0)
        return;
    int len = u8_len(src);
    if (width <= len) {
        /* Preserve the existing center helper's behavior: when the source
         * is already too wide, clip only by the destination byte capacity. */
        u8_clip(dst, cap, src, u8_len(src));
        return;
    }

    int marg = width - len;
    int left = marg / 2 + (marg & width & 1); /* CPython str.center rule */
    int right = marg - left;
    /* Center is infrequent; a copy makes in-place calls safe even when the
     * destination and source are the same buffer. */
    char *copy = malloc(strlen(src) + 1);
    if (copy == NULL) {
        u8_clip(dst, cap, src, width);
        return;
    }
    strcpy(copy, src);

    size_t used = 0;
    for (int k = 0; k < left && used + 1 < cap; k++)
        dst[used++] = ' ';
    const unsigned char *p = (const unsigned char *)copy;
    size_t remaining = strlen(copy);
    int join = 0;
    while (*p) {
        const unsigned char *s = p;
        unsigned long cp;
        int width, valid;
        size_t n = utf8_next(&p, remaining, &cp, &width, &join, &valid);
        remaining -= n;
        if (!utf8_append(dst, cap, &used, s, n, cp, valid))
            break;
    }
    for (int k = 0; k < right && used + 1 < cap; k++)
        dst[used++] = ' ';
    dst[used] = '\0';
    free(copy);
}

int bar_width(int bw, int two_col, int overhead)
{
    int available = bw - 2 - overhead;
    if (two_col)
        available /= 2;
    if (available < MIN_BAR_WIDTH)
        available = MIN_BAR_WIDTH;
    if (available > BAR_WIDTH)
        available = BAR_WIDTH;
    return available;
}

int bar_filled(double percent, int width)
{
    if (percent < 0)
        percent = 0;
    if (percent > 100)
        percent = 100;
    int filled = percent > 0 ? (int)(percent / 100.0 * width) : 0;
    if (percent > 0 && filled < 1)
        filled = 1;
    if (filled > width)
        filled = width;
    return filled;
}

void stacked_segment_widths(const double *values, int n, int width, int *out)
{
    double shares[MAX_SEGMENTS];
    double total = 0.0;
    int order[MAX_SEGMENTS];
    int sum_floor = 0;

    for (int i = 0; i < n; i++)
        out[i] = 0;
    if (width <= 0 || n <= 0 || n > MAX_SEGMENTS)
        return;
    for (int i = 0; i < n; i++)
        if (values[i] > 0)
            total += values[i];
    if (total <= 0)
        return;
    for (int i = 0; i < n; i++) {
        double v = values[i] > 0 ? values[i] : 0.0;
        shares[i] = v / total * (double)width;
        out[i] = (int)shares[i];
        sum_floor += out[i];
        order[i] = i;
    }
    int leftover = width - sum_floor;
    /* sort by (fraction desc, index asc) — Python key (frac, -i), reverse */
    for (int a = 1; a < n; a++) {
        int key = order[a];
        int b = a - 1;
        double fkey = shares[key] - (double)out[key];
        while (b >= 0) {
            int cand = order[b];
            double fcand = shares[cand] - (double)out[cand];
            int after = fcand < fkey || (fcand == fkey && cand > key);
            if (!after)
                break;
            order[b + 1] = order[b];
            b--;
        }
        order[b + 1] = key;
    }
    if (leftover > n)
        leftover = n;
    for (int k = 0; k < leftover; k++)
        out[order[k]] += 1;
}

MemSegs mem_segments(const SysData *s)
{
    MemSegs m = { 0.0, 0.0, 0.0, 0.0 };
    double total = s->total_mem_gb;
    double used = s->used_mem_gb;
    double cache = s->cache_mem_gb;
    if (total <= 0)
        return m;
    used = fmin(fmax(0.0, used), total);
    cache = fmin(fmax(0.0, cache), total - used);
    m.used = used;
    m.cache = cache;
    m.free = fmax(0.0, total - used - cache);
    m.total = total;
    return m;
}

/* Column count for the per-core grid. The grid splits cores column-major
 * (column c holds cores [c*rows, (c+1)*rows)), so any row the height budget
 * clips hides one tail slice per column — on a 2-socket box (80 threads,
 * 3 columns, ~17 rows) that silently dropped cores 17-26, 44-53, 71-79.
 * So: start from what the width allows (2 columns if they fit), then add
 * columns while the rows do not fit the height budget and the width still
 * fits another cell. First pass keeps the normal cell (full "Core 79:"
 * label + a usable bar + percentage); if the rows still do not fit, four
 * slimmer passes follow, matching the degrade stages core_cell applies to
 * tight cells: bare "79:" label (4) with the decimal percentage, then an
 * integer percentage (" 13%", 5), then a bare "79:" label + bar with the
 * percentage dropped entirely, and — only as a last resort — a micro cell
 * that is just the integer percentage ("23%", 3: no label, no bar) so a
 * wide-but-short terminal can still pack every core into a couple of rows.
 * If even that cannot reach avail_rows the width simply caps the columns and
 * the last row(s) clip; only the final cores are hidden, never middle
 * slices.
 *
 * The renderer does NOT plan with this: it uses cpu_core_columns_bar_tier(),
 * which never lets the ladder reach the micro tier (see below). */
/* Cell widths for the five core_cell() degrade stages, widest first. */
#define TIER_BAR 3 /* last tier that still renders a real bar */
static void core_cell_tiers(int label_width, int pct_len, int tiers[5])
{
    int slim_label = label_width < 4 ? label_width : 4;
    tiers[0] = label_width + MIN_BAR_WIDTH + pct_len; /* full label + bar + pct */
    tiers[1] = slim_label + MIN_BAR_WIDTH + pct_len;  /* "79:" + bar + 23.4%   */
    tiers[2] = slim_label + MIN_BAR_WIDTH + 5;        /* "79:" + bar + " 23%"  */
    tiers[3] = slim_label + MIN_BAR_WIDTH;            /* "79:" + bar           */
    tiers[4] = 3; /* micro: bare "23%", no label/bar                          */
}

/* Columns a cell tier supports in this width: with n columns draw() splits
 * the content into floor((content - gaps) / n) (odd remainders widen the
 * RIGHT cells), so the binding cell is the LEFTMOST one. */
static int columns_for_cell(int content_width, int cell, int gap_width)
{
    if (cell <= 0 || content_width < cell)
        return 0;
    int n = (content_width + gap_width) / (cell + gap_width);
    return n < 1 ? 1 : n;
}

int cpu_core_columns(int content_width, int label_width, int pct_len,
                     int gap_width, int core_count, int avail_rows)
{
    int tiers[5];
    core_cell_tiers(label_width, pct_len, tiers);
    int n_cols = content_width >= tiers[0] * 2 + gap_width ? 2 : 1;
    if (avail_rows < 1)
        avail_rows = 1;
    for (int tier = 1; tier < 5; tier++) {
        int cap = columns_for_cell(content_width, tiers[tier], gap_width);
        if (cap > MAX_CORE_COLS)
            cap = MAX_CORE_COLS;
        while (n_cols < cap &&
               (core_count + n_cols - 1) / n_cols > avail_rows)
            n_cols++;
    }
    return n_cols;
}

/* Grid viability gate for the renderer: the column count of the best grid
 * in which every cell keeps a real bar — a leftmost cell at least as wide
 * as the bar tier ("79:" + MIN_BAR_WIDTH), so core_cell() can never fall
 * through to the micro "23%" cell — and every core fits within avail_rows.
 * Returns 0 when that is impossible; the caller must then draw the summary
 * bar. A wall of unlabeled percentages reads as broken (user report,
 * 132x38 iPad): with real bars starved away, one honest bar per socket is
 * the better picture. The grid is otherwise all-or-nothing: never clipped
 * mid-cores.
 *
 * Slim rung (v1.29.1): when even the bar tier cannot pack enough columns
 * (80 cores on a 120-wide box need 14 columns; the bar tier caps at 10),
 * the gate accepts the next rung down instead of collapsing to the
 * summary: an unpadded "79:" label plus a >=3-block bar, cell width 6.
 * Cells stay labeled with a live bar — nothing like the micro wall — and
 * the alternative was losing the whole grid on wide terminals whose only
 * sin is not being wide enough. (User report, 158x38: the 3-process
 * reserve cost the grid 2 rows, the width cap cost it 4 columns, and the
 * box silently degraded to the socket-summary line.) */
#define SLIM_CELL 6 /* "79:" + a 3-block bar, no padding */
int cpu_core_columns_bar_tier(int content_width, int label_width, int pct_len,
                              int gap_width, int core_count, int avail_rows)
{
    int tiers[5];
    core_cell_tiers(label_width, pct_len, tiers);
    if (avail_rows < 1)
        avail_rows = 1;
    int n = (core_count + avail_rows - 1) / avail_rows;
    if (n < 2 && content_width >= tiers[0] * 2 + gap_width)
        n = 2;
    int cap = columns_for_cell(content_width, tiers[TIER_BAR], gap_width);
    if (cap > MAX_CORE_COLS)
        cap = MAX_CORE_COLS;
    if (cap >= 1 && n <= cap)
        return n;
    int cap_slim = columns_for_cell(content_width, SLIM_CELL, gap_width);
    if (cap_slim > MAX_CORE_COLS)
        cap_slim = MAX_CORE_COLS;
    return n <= cap_slim ? n : 0;
}

static const char *basename_of(const char *s)
{
    const char *slash = strrchr(s, '/');
    return slash ? slash + 1 : s;
}

int proc_command(char *dst, size_t cap, const GpuProc *p)
{
    if (cap == 0)
        return 0;
    char tmp[1024];
    size_t pos = 0;
    char copy[544];

    if (p->cmdline[0] != '\0') {
        snprintf(copy, sizeof copy, "%s", p->cmdline);
        /* Tokenize on whitespace runs like Python str.split(), but do not
         * impose a token-count limit: every argument remains scrollable. */
        char *save = NULL;
        char *first = strtok_r(copy, " \t\n\v\f\r", &save);
        if (first != NULL) {
            const char *base = basename_of(first);
            int w = snprintf(tmp, sizeof tmp, "%s", base);
            if (w < 0) {
                tmp[0] = '\0';
            } else {
                pos = (size_t)w < sizeof tmp ? (size_t)w : sizeof tmp - 1;
            }
            for (char *t = strtok_r(NULL, " \t\n\v\f\r", &save);
                 t != NULL && pos + 1 < sizeof tmp;
                 t = strtok_r(NULL, " \t\n\v\f\r", &save)) {
                w = snprintf(tmp + pos, sizeof tmp - pos, " %s", t);
                if (w < 0 || (size_t)w >= sizeof tmp - pos)
                    break;
                pos += (size_t)w;
            }
            u8_clip(dst, cap, tmp, u8_len(tmp));
            return u8_len(dst);
        }
    }
    {
        char name[160];
        const char *comma;
        size_t keeplen;
        snprintf(name, sizeof name, "%s",
                 p->process_name[0] ? p->process_name : "unknown");
        comma = strchr(name, ',');
        keeplen = comma ? (size_t)(comma - name) : strlen(name);
        name[keeplen < sizeof name ? keeplen : sizeof name - 1] = '\0';
        /* strip surrounding whitespace (Python .strip() on the first field) */
        char *start = name;
        while (*start == ' ' || *start == '\t')
            start++;
        size_t slen = strlen(start);
        while (slen > 0 && (start[slen - 1] == ' ' || start[slen - 1] == '\t'))
            start[--slen] = '\0';
        const char *base = basename_of(start);
        u8_clip(dst, cap, base, u8_len(base));
        return u8_len(dst);
    }
}

int gpu_process_fixed_prefix(char *dst, size_t cap, const GpuProc *p)
{
    char user8[96];
    char memtxt[32];
    char cputxt[32];
    char hosttxt[32];
    char tmp[512];

    if (cap == 0)
        return 0;
    u8_fit(user8, sizeof user8, p->user, 8);
    snprintf(memtxt, sizeof memtxt, "%.0fM", p->gpu_mem_mb);
    snprintf(cputxt, sizeof cputxt, "%5.1f%%", p->cpu_pct);
    snprintf(hosttxt, sizeof hosttxt, "%.0fM", p->host_mem_mb);
    /* user8 is already padded to eight terminal cells; using %-8s here
     * would count its UTF-8 bytes instead of those cells. Format into a
     * temporary buffer so a small destination can never split UTF-8. */
    snprintf(tmp, sizeof tmp,
             "%-7d %s %-3s %-4s %5s %8s %6s %8s ",
             p->pid, user8, "0", "C", "--", memtxt, cputxt, hosttxt);
    u8_clip(dst, cap, tmp, u8_len(tmp));
    return u8_len(dst);
}

int gpu_process_header(char *dst, size_t cap)
{
    if (cap == 0)
        return 0;
    snprintf(dst, cap,
             "%-7s %-8s %-3s %-4s %5s %8s %6s %8s %s",
             "PID", "USER", "DEV", "TYPE", "GPU", "GPU MEM", "CPU",
             "HOST MEM", "Command");
    return (int)strlen(dst);
}

int gpu_process_header_len(void)
{
    return 57;
}

static int max_scroll_for_command(const char *cmd, int cmd_width)
{
    if (cmd_width <= 0)
        return 0;
    int len = u8_len(cmd);
    int max = len - cmd_width;
    if (max < 0)
        max = 0;

    /* A skip can land inside a wide glyph, and u8_skip() then advances past
     * that glyph.  At the nominal maximum this can leave an empty viewport
     * (for example, a one-cell viewport with "A界").  Back off to the last
     * offset that actually renders some command cells. */
    char slice[1024];
    while (max > 0) {
        u8_slice(slice, sizeof slice, cmd, max, cmd_width);
        if (u8_len(slice) > 0)
            break;
        max--;
    }
    return max;
}

int max_process_scroll(int bw, const GpuProc *procs, int n_procs)
{
    int view_width = bw - 4 > 1 ? bw - 4 : 1;
    int best = 0;
    for (int i = 0; i < n_procs; i++) {
        char fixed[128];
        char fixed_visible[160];
        char cmd[1024];
        gpu_process_fixed_prefix(fixed, sizeof fixed, &procs[i]);
        proc_command(cmd, sizeof cmd, &procs[i]);
        /* Match draw_scrolled_process_line(): clip the actual prefix first,
         * then derive the command area. If no command cell is visible,
         * scrolling cannot reveal anything and must stay at zero. */
        u8_clip(fixed_visible, sizeof fixed_visible, fixed, view_width);
        int cmd_width = view_width - u8_len(fixed_visible);
        int row_max = max_scroll_for_command(cmd, cmd_width);
        if (row_max > best)
            best = row_max;
    }
    return best;
}

void fmt_interval(char *dst, size_t cap, double v)
{
    snprintf(dst, cap, "%g", v);
}

double next_refresh_interval(double cur)
{
    static const double ladder[] = { 0.5, 1, 2, 5, 10, 30, 60 };
    size_t n = sizeof ladder / sizeof ladder[0];
    for (size_t i = 0; i < n; i++) {
        if (ladder[i] > cur)
            return ladder[i];
    }
    return ladder[0];
}
