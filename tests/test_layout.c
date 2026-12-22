/* Unit tests for the pure layout math (layout.c). No curses, no terminal:
 * these lock the invariants that keep the box borders closed at any width
 * (largest-remainder stacking, clamped bar widths, codepoint-exact UTF-8
 * clipping) — the same math the Python oracle performs. */
#include "termmon.h"

#include <assert.h>
#include <locale.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            failures++;                                                   \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,       \
                    #cond);                                               \
        }                                                                 \
    } while (0)

static void test_utf8_helpers(void)
{
    char buf[64];

    CHECK(u8_len("abc") == 3);
    CHECK(u8_len("┌──┐") == 4);
    CHECK(u8_len("←/→") == 3);
    CHECK(u8_len("") == 0);

    /* clip stops exactly at maxcp codepoints, never a partial sequence */
    u8_clip(buf, sizeof buf, "┌──┐", 3);
    CHECK(strcmp(buf, "┌──") == 0);
    u8_clip(buf, sizeof buf, "┌──┐", 0);
    CHECK(strcmp(buf, "") == 0);
    u8_clip(buf, sizeof buf, "┌──┐", 10);
    CHECK(strcmp(buf, "┌──┐") == 0);

    u8_slice(buf, sizeof buf, "llama-server --host 1.2.3.4", 6, 6);
    CHECK(strcmp(buf, "server") == 0);

    u8_fit(buf, sizeof buf, "┌x", 5);
    CHECK(u8_len(buf) == 5 && strcmp(buf, "┌x   ") == 0);
    u8_fit(buf, sizeof buf, "abcdef", 3);
    CHECK(strcmp(buf, "abc") == 0);

    /* CPython str.center: extra pad on the LEFT when both gaps are odd */
    u8_center(buf, sizeof buf, "ab", 5);
    CHECK(strcmp(buf, "  ab ") == 0);
    u8_center(buf, sizeof buf, " Press any key ", 34);
    CHECK(u8_len(buf) == 34);
    u8_center(buf, sizeof buf, "012345678901234567890", 10); /* width <= len */
    CHECK(strcmp(buf, "012345678901234567890") == 0);

    /* Terminal cells, not codepoints: U+754C (界) occupies two cells. */
    CHECK(u8_len("A\xE7\x95\x8C" "B") == 4);
    u8_clip(buf, sizeof buf, "A\xE7\x95\x8C" "B", 3);
    CHECK(strcmp(buf, "A\xE7\x95\x8C") == 0);
    u8_fit(buf, sizeof buf, "\xE7\x95\x8C", 3);
    CHECK(strcmp(buf, "\xE7\x95\x8C ") == 0);
    u8_slice(buf, sizeof buf, "A\xE7\x95\x8C" "B", 1, 2);
    CHECK(strcmp(buf, "\xE7\x95\x8C") == 0);

    /* Combining marks add no cells and remain attached to their base. */
    CHECK(u8_len("e\xCC\x81") == 1);
    u8_clip(buf, sizeof buf, "e\xCC\x81", 1);
    CHECK(strcmp(buf, "e\xCC\x81") == 0);

    /* Wide glyphs are never split at clip or slice boundaries.  Skipping
     * into a two-cell glyph advances to the next whole glyph. */
    u8_clip(buf, sizeof buf, "A\xE7\x95\x8C" "B", 2);
    CHECK(strcmp(buf, "A") == 0);
    u8_slice(buf, sizeof buf, "A\xE7\x95\x8C" "B", 2, 2);
    CHECK(strcmp(buf, "B") == 0);
    u8_slice(buf, sizeof buf, "A\xE7\x95\x8C" "B", 3, 2);
    CHECK(strcmp(buf, "B") == 0);
    u8_slice(buf, sizeof buf, "A\xE7\x95\x8C" "B", 4, 2);
    CHECK(strcmp(buf, "") == 0);

    /* Combining marks and ZWJ sequences stay intact when their base fits. */
    u8_slice(buf, sizeof buf, "e\xCC\x81x", 1, 1);
    CHECK(strcmp(buf, "x") == 0);
    CHECK(u8_len("\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA9") == 2);
    u8_clip(buf, sizeof buf,
            "\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA9", 2);
    CHECK(strcmp(buf, "\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA9") == 0);

    /* In-place operations must not leave a partial UTF-8 sequence. */
    snprintf(buf, sizeof buf, "%s", "A\xE7\x95\x8C" "B");
    u8_clip(buf, sizeof buf, buf, 2);
    CHECK(strcmp(buf, "A") == 0);
    snprintf(buf, sizeof buf, "%s", "A\xE7\x95\x8C" "B");
    u8_fit(buf, sizeof buf, buf, 3);
    CHECK(strcmp(buf, "A\xE7\x95\x8C") == 0);
    snprintf(buf, sizeof buf, "%s", "A\xE7\x95\x8C" "B");
    u8_slice(buf, sizeof buf, buf, 2, 2);
    CHECK(strcmp(buf, "B") == 0);
    snprintf(buf, sizeof buf, "%s", "A\xE7\x95\x8C" "B");
    u8_center(buf, sizeof buf, buf, 6);
    CHECK(u8_len(buf) == 6);

    /* Truncated and malformed input is replaced, never emitted as UTF-8
     * fragments or read past the terminating NUL. */
    const char invalid[] = { (char)0xF0, '(', 0 };
    u8_clip(buf, sizeof buf, invalid, 10);
    CHECK(strcmp(buf, "?(") == 0);
    const char truncated[] = { (char)0xF0, (char)0x9F, (char)0x91, 0 };
    u8_clip(buf, sizeof buf, truncated, 10);
    CHECK(strcmp(buf, "???") == 0);
    const char continuation[] = { (char)0x80, 0 };
    u8_clip(buf, sizeof buf, continuation, 10);
    CHECK(strcmp(buf, "?") == 0);

    /* Tiny destinations stop before a codepoint rather than truncating it. */
    char small[2];
    u8_clip(small, sizeof small, "\xE7\x95\x8C", 2);
    CHECK(small[0] == '\0');
    u8_clip(small, sizeof small, "A\xE7\x95\x8C", 2);
    CHECK(strcmp(small, "A") == 0);
    small[0] = 'x';
    u8_fit(small, 0, small, 4);
    CHECK(small[0] == 'x'); /* cap zero is a no-op */
}

static void test_bar_width(void)
{
    CHECK(bar_width(120, 0, 8) == BAR_WIDTH);   /* plenty → capped at 20  */
    CHECK(bar_width(30, 0, 8) == 20);           /* 30-2-8=20              */
    CHECK(bar_width(26, 0, 8) == 16);           /* 26-2-8=16              */
    CHECK(bar_width(20, 0, 8) == 10);           /* 20-2-8=10              */
    CHECK(bar_width(8, 0, 2) == MIN_BAR_WIDTH); /* 8-2-2=4 → clamps up    */
    /* two_col halves the available space before clamping */
    CHECK(bar_width(120, 1, 30) == BAR_WIDTH);  /* (120-2-30)/2=44→20     */
    CHECK(bar_width(70, 1, 30) == 19);          /* (70-2-30)/2=19         */
    CHECK(bar_width(60, 1, 40) == 9);           /* (60-2-40)/2=9          */
    CHECK(bar_width(16, 1, 8) == MIN_BAR_WIDTH);/* (16-2-8)/2=3 → clamps  */
}

static void test_bar_filled(void)
{
    CHECK(bar_filled(0.0, 20) == 0);
    CHECK(bar_filled(0.1, 20) == 1);   /* percent>0 ⇒ at least one block */
    CHECK(bar_filled(100.0, 20) == 20);
    CHECK(bar_filled(120.0, 20) == 20); /* clamps high                   */
    CHECK(bar_filled(-5.0, 20) == 0);   /* clamps low                    */
    CHECK(bar_filled(23.4, 20) == 4);   /* truncation, not rounding      */
    CHECK(bar_filled(59.9, 20) == 11);
}

static void test_stacked_widths(void)
{
    int out[3];
    double vals[3] = { 12.5, 2.4, 0.5 };

    stacked_segment_widths(vals, 3, 20, out);
    CHECK(out[0] + out[1] + out[2] == 20); /* invariant: always sums      */
    CHECK(out[0] == 16 && out[1] == 3 && out[2] == 1);

    double zero[3] = { 0, 0, 0 };
    stacked_segment_widths(zero, 3, 20, out);
    CHECK(out[0] == 0 && out[1] == 0 && out[2] == 0);

    double neg[3] = { -5, 0, 3 };
    stacked_segment_widths(neg, 3, 10, out);
    CHECK(out[0] + out[1] + out[2] == 10);
    CHECK(out[0] == 0);

    /* ties on fractional parts resolve to the earlier segment */
    double tie[3] = { 1, 1, 1 };
    stacked_segment_widths(tie, 3, 5, out);
    CHECK(out[0] + out[1] + out[2] == 5);
    CHECK(out[0] == 2 && out[1] == 2 && out[2] == 1);

    double even[3] = { 1, 1, 1 };
    stacked_segment_widths(even, 3, 9, out);
    CHECK(out[0] == 3 && out[1] == 3 && out[2] == 3);

    stacked_segment_widths(vals, 3, 0, out);
    CHECK(out[0] == 0 && out[1] == 0 && out[2] == 0);
}

static void test_mem_segments(void)
{
    SysData s;
    memset(&s, 0, sizeof s);
    s.total_mem_gb = 15.4;
    s.used_mem_gb = 12.5;
    s.cache_mem_gb = 2.4;
    MemSegs m = mem_segments(&s);
    CHECK(fabs(m.free - 0.5) < 1e-9);
    CHECK(m.used + m.cache + m.free == m.total ||
          fabs((m.used + m.cache + m.free) - m.total) < 1e-9);

    s.used_mem_gb = 20.0; /* over-total used clamps to total */
    m = mem_segments(&s);
    CHECK(m.used == 15.4 && m.cache == 0.0 && m.free == 0.0);

    s.used_mem_gb = 12.5;
    s.cache_mem_gb = 99.0; /* cache clamps to the residual */
    m = mem_segments(&s);
    CHECK(fabs(m.cache - 2.9) < 1e-9 && m.free == 0.0);

    s.total_mem_gb = 0.0; /* no total ⇒ everything zero */
    m = mem_segments(&s);
    CHECK(m.used == 0 && m.cache == 0 && m.free == 0 && m.total == 0);
}

static void test_proc_command(void)
{
    GpuProc p;
    char cmd[1024];

    memset(&p, 0, sizeof p);
    snprintf(p.cmdline, sizeof p.cmdline,
             "/usr/bin/llama-server   --host 127.0.0.1  --port 8080");
    proc_command(cmd, sizeof cmd, &p);
    CHECK(strcmp(cmd, "llama-server --host 127.0.0.1 --port 8080") == 0);

    snprintf(p.cmdline, sizeof p.cmdline, "python3 -m foo");
    proc_command(cmd, sizeof cmd, &p);
    CHECK(strcmp(cmd, "python3 -m foo") == 0);

    p.cmdline[0] = '\0';
    snprintf(p.process_name, sizeof p.process_name, "some-app,sibling");
    proc_command(cmd, sizeof cmd, &p);
    CHECK(strcmp(cmd, "some-app") == 0);

    p.cmdline[0] = '\0';
    p.process_name[0] = '\0';
    proc_command(cmd, sizeof cmd, &p);
    CHECK(strcmp(cmd, "unknown") == 0);

    /* More than the old 64-token limit must remain reachable by scrolling. */
    char long_cmd[512] = "app";
    for (int i = 0; i < 80; i++) {
        char arg[16];
        snprintf(arg, sizeof arg, " arg%02d", i);
        strcat(long_cmd, arg);
    }
    snprintf(p.cmdline, sizeof p.cmdline, "%s", long_cmd);
    proc_command(cmd, sizeof cmd, &p);
    CHECK(strstr(cmd, "arg79") != NULL);
    CHECK(u8_len(cmd) == (int)strlen(cmd));
}

static void test_process_table(void)
{
    GpuProc p;
    char prefix[128];
    char hdr[128];

    CHECK(gpu_process_header_len() == 57); /* fixed columns, no "Command" */
    int hlen = gpu_process_header(hdr, sizeof hdr);
    CHECK(hlen == 64); /* 57 + strlen("Command") */
    CHECK(strcmp(hdr, "PID     USER     DEV TYPE   GPU  GPU MEM    CPU "
                      "HOST MEM Command") == 0);

    memset(&p, 0, sizeof p);
    p.pid = 54321;
    snprintf(p.user, sizeof p.user, "iforevan");
    p.gpu_mem_mb = 39506.0;
    p.host_mem_mb = 7768.0;
    p.cpu_pct = 12.0;
    snprintf(p.cmdline, sizeof p.cmdline, "llama-server --host 127.0.0.1");
    int plen = gpu_process_fixed_prefix(prefix, sizeof prefix, &p);
    CHECK(plen == 57);
    CHECK(strcmp(prefix, "54321   iforevan 0   C       --   39506M  12.0% "
                         "   7768M ") == 0);

    /* Scroll clamp follows the rendered prefix: the 57-cell prefix leaves the
     * remaining view width for the command, but cannot enter a negative or
     * zero-width command area. */
    snprintf(p.cmdline, sizeof p.cmdline,
             "llama-server --this-command-is-long-enough-to-need-scrolling-"
             "padding-abcdef-0123456789-abcdefghijklmnop");
    char cmd[512];
    proc_command(cmd, sizeof cmd, &p);
    int longlen = u8_len(cmd);
    GpuProc procs[1];
    memcpy(procs, &p, sizeof procs);
    int ms = max_process_scroll(120, procs, 1); /* view 116, area 59 */
    CHECK(ms == (longlen > 59 ? longlen - 59 : 0));
    ms = max_process_scroll(30, procs, 1); /* no command cells are visible */
    CHECK(ms == 0);
    ms = max_process_scroll(61, procs, 1); /* 57-cell prefix fills the view */
    CHECK(ms == 0);

    /* Match the renderer when a wide glyph cannot fit in the command area.
     * At bw=62 the prefix leaves one cell; the nominal tail offset for "A界"
     * is empty, so the clamp must back off to the offset showing "A". */
    memset(&p, 0, sizeof p);
    p.pid = 1;
    snprintf(p.user, sizeof p.user, "u");
    snprintf(p.cmdline, sizeof p.cmdline, "A\xE7\x95\x8C");
    memcpy(procs, &p, sizeof procs);
    proc_command(cmd, sizeof cmd, &p);
    ms = max_process_scroll(62, procs, 1);
    CHECK(ms == 0);
    char slice[512];
    u8_slice(slice, sizeof slice, cmd, ms, 1);
    CHECK(strcmp(slice, "A") == 0);

    /* With two command cells the same command can show the whole glyph at
     * the final offset. */
    ms = max_process_scroll(63, procs, 1);
    CHECK(ms == 1);
    u8_slice(slice, sizeof slice, cmd, ms, 2);
    CHECK(strcmp(slice, "\xE7\x95\x8C") == 0);

    /* A following ASCII cell remains reachable at the maximum offset. */
    snprintf(p.cmdline, sizeof p.cmdline, "A\xE7\x95\x8C" "B");
    memcpy(procs, &p, sizeof procs);
    proc_command(cmd, sizeof cmd, &p);
    ms = max_process_scroll(62, procs, 1);
    CHECK(ms == 3);
    u8_slice(slice, sizeof slice, cmd, ms, 1);
    CHECK(strcmp(slice, "B") == 0);
}

static void test_fmt_interval(void)
{
    char b[32];
    fmt_interval(b, sizeof b, 1.0);
    CHECK(strcmp(b, "1") == 0);
    fmt_interval(b, sizeof b, 2.0);
    CHECK(strcmp(b, "2") == 0);
    fmt_interval(b, sizeof b, 0.5);
    CHECK(strcmp(b, "0.5") == 0);
    fmt_interval(b, sizeof b, 1.5);
    CHECK(strcmp(b, "1.5") == 0);
    fmt_interval(b, sizeof b, 0.2);
    CHECK(strcmp(b, "0.2") == 0);
    fmt_interval(b, sizeof b, 60.0);
    CHECK(strcmp(b, "60") == 0);
}

static void test_next_refresh_interval(void)
{
    CHECK(next_refresh_interval(1.0) == 2.0);
    CHECK(next_refresh_interval(2.0) == 5.0);
    CHECK(next_refresh_interval(5.0) == 10.0);
    CHECK(next_refresh_interval(10.0) == 30.0);
    CHECK(next_refresh_interval(30.0) == 60.0);
    CHECK(next_refresh_interval(60.0) == 0.5);  /* wraps to the floor */
    CHECK(next_refresh_interval(0.5) == 1.0);
    CHECK(next_refresh_interval(0.2) == 0.5);   /* below ladder */
    CHECK(next_refresh_interval(2.5) == 5.0);   /* custom value */
    CHECK(next_refresh_interval(59.9) == 60.0);
}

static void test_cpu_core_columns(void)
{
    /* 80 threads (2x Xeon), 120-col box: content 116, full cell 9+5+7=21 */
    CHECK(cpu_core_columns(116, 9, 7, 2, 80, 17) == 5); /* user report: 3-col
        * hid cores 17-26/44-53/71-79; 5 cols x 16 rows shows all 80 */
    CHECK(cpu_core_columns(116, 9, 7, 2, 80, 25) == 4); /* 20 rows fit 25 */
    CHECK(cpu_core_columns(116, 9, 7, 2, 80, 40) == 2); /* roomy: wide bars */
    CHECK(cpu_core_columns(116, 9, 7, 2, 80, 10) == 8); /* full tier caps at
        * 5 cols (6x21+10=136>116); slim (16) adds a 6th, int-pct (14) a 7th,
        * bar-only (9) an 8th */
    CHECK(cpu_core_columns(116, 9, 7, 2, 80, 1) == 23); /* best effort:
        * micro cells ("23%") keep growing to what the width allows
        * (23 cells + 22 gaps = 113 <= 116), never past MAX_CORE_COLS */
    CHECK(cpu_core_columns(116, 9, 7, 2, 80, 13) == 7); /* live 132x44 w/ 2
                                                           GPUs: all 80 fit  */
    /* same case at the bar tier: the fewest-fit plan is 7 cols x 14-wide
     * cells ("79:" + 6-bar + " 23%"), all 80 cores in 12 rows; the plan is
     * rejected only when no split can keep label + 5-wide bar on every cell
     * (below 7 cols 13 rows cannot hold 80 cores, at 8 cols the 132-wide
     * box would have to micro-degrade) */
    CHECK(cpu_core_columns_bar_tier(116, 9, 7, 2, 80, 13) == 7);
    CHECK(cpu_core_columns_bar_tier(116, 9, 7, 2, 80, 11) == 8);
    /* v1.29.1 slim rung: at 7 rows the bar tier caps at 10 cols but 80
     * cores need 12; the gate now accepts 6-wide cells ("79:" + 3-bar)
     * instead of collapsing to the socket summary (user report 158x38) */
    CHECK(cpu_core_columns_bar_tier(116, 9, 7, 2, 80, 7) == 12);
    /* below 6 rows even the slim rung cannot pack enough columns:
     * 16 cols x 6-wide + gaps = 106 > 116 is fine, but 27 cols (80/3)
     * overshoot the slim cap of 14 — summary bar it is */
    CHECK(cpu_core_columns_bar_tier(116, 9, 7, 2, 80, 3) == 0);
    /* 132-col box (content 126): bar tier caps at 11, slim rung packs the
     * 14 columns the 6-row grid needs (the v1.29 iPad report, revisited) */
    CHECK(cpu_core_columns_bar_tier(126, 9, 7, 2, 80, 6) == 14);
    CHECK(cpu_core_columns_bar_tier(116, 9, 7, 2, 80, 40) == 2);

    /* 16-core regression: old ladder was 2 cols, 3 only under pressure */
    CHECK(cpu_core_columns(106, 9, 7, 2, 16, 8) == 2);  /* 8 rows fit      */
    CHECK(cpu_core_columns(106, 9, 7, 2, 16, 6) == 3);  /* v1.25.0 110x34  */
    CHECK(cpu_core_columns(106, 9, 7, 2, 16, 5) == 4);  /* 3 cols would
                                                           clip 4 cores    */

    /* too narrow for two int-pct cells (2x14+2=30 > 24) but two bar-only
     * cells (2x9+2=20) fit: single column would clip, two do not. The micro
     * tier then grows to 4 cols so all 16 cores fit 4 rows (" 23%" cells) */
    CHECK(cpu_core_columns(24, 9, 7, 2, 16, 4) == 4);

    /* column cap protects the draw arrays regardless of width/count */
    CHECK(cpu_core_columns(170, 9, 7, 2, 256, 1) == MAX_CORE_COLS);
}

int main(void)
{
    setlocale(LC_ALL, "");
    setlocale(LC_NUMERIC, "C");
    test_utf8_helpers();
    test_bar_width();
    test_bar_filled();
    test_stacked_widths();
    test_mem_segments();
    test_cpu_core_columns();
    test_proc_command();
    test_process_table();
    test_fmt_interval();
    test_next_refresh_interval();
    if (failures == 0) {
        printf("layout unit tests: all passed\n");
        return 0;
    }
    printf("layout unit tests: %d FAILED\n", failures);
    return 1;
}
