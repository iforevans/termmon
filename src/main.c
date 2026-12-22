#include "termmon.h"

#include <locale.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/ioctl.h>

static volatile sig_atomic_t g_resized = 0;
static volatile sig_atomic_t g_sigint = 0;

static void usage(const char *prog)
{
    fprintf(stderr, "Usage: %s [-i|--interval SECONDS]\n"
                    "  Refresh cadence in seconds (%g-%g, default %g)\n",
            prog, REFRESH_INTERVAL_MIN, REFRESH_INTERVAL_MAX,
            REFRESH_INTERVAL_DEFAULT);
}

static int parse_args(int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *val;
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            usage(argv[0]);
            return 1;
        }
        if (strcmp(a, "-i") == 0 || strcmp(a, "--interval") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s: %s requires a value\n", a, a);
                usage(argv[0]);
                return -1;
            }
            val = argv[++i];
        } else if (strncmp(a, "--interval=", 11) == 0) {
            val = a + 11;
        } else {
            fprintf(stderr, "%s: unknown argument '%s'\n", argv[0], a);
            usage(argv[0]);
            return -1;
        }
        char *end;
        double v = strtod(val, &end);
        if (end == val || *end != '\0' || v != v) {
            fprintf(stderr, "%s: invalid interval '%s'\n", argv[0], val);
            usage(argv[0]);
            return -1;
        }
        if (v < REFRESH_INTERVAL_MIN)
            v = REFRESH_INTERVAL_MIN;
        if (v > REFRESH_INTERVAL_MAX)
            v = REFRESH_INTERVAL_MAX;
        set_refresh_interval(v);
    }
    return 0;
}

static void on_sigwinch(int sig)
{
    (void)sig;
    g_resized = 1;
}

static void on_sigint(int sig)
{
    (void)sig;
    g_sigint = 1;
}

double now_mono(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

int true_terminal_size(int *rows, int *cols)
{
    static const int fds[3] = { STDOUT_FILENO, STDIN_FILENO, STDERR_FILENO };
    for (size_t i = 0; i < sizeof fds / sizeof fds[0]; i++) {
        struct winsize ws;
        if (ioctl(fds[i], TIOCGWINSZ, &ws) == 0 &&
            ws.ws_row > 0 && ws.ws_col > 0) {
            *rows = (int)ws.ws_row;
            *cols = (int)ws.ws_col;
            return 1;
        }
    }
    return 0;
}

/* Re-synchronise curses with the kernel's window size.

 * Mobile terminals (e.g. Termius on iPad) sometimes change the PTY geometry
 * without delivering SIGWINCH to the app — toggling the on-screen keyboard,
 * backgrounding/foregrounding, rotating — which leaves us laying out for a
 * stale, taller screen and the bottom rows get cut off. Polling TIOCGWINSZ
 * every frame (one cheap ioctl) self-heals within one frame; the SIGWINCH
 * flag is kept only to wake getch() and force a refresh sooner. */
static void sync_terminal_size(WINDOW *scr)
{
    int rows = 0, cols = 0;
    if (!true_terminal_size(&rows, &cols))
        return;
    int h, w;
    getmaxyx(scr, h, w);
    if (rows == h && cols == w)
        return;
    resizeterm(rows, cols);
    werase(scr);
}

int main(int argc, char **argv)
{
    /* Keep machine-readable numbers and footer formatting locale-independent
     * while retaining the terminal's UTF-8 character locale. */
    setlocale(LC_ALL, "");
    setlocale(LC_NUMERIC, "C");

    int pr = parse_args(argc, argv);
    if (pr != 0)
        return pr > 0 ? 0 : 1;

    App app;
    memset(&app, 0, sizeof app);
    stats_init(&app.stats);
    app.box_width = 80;

    WINDOW *scr = initscr();
    start_color();
    use_default_colors();
    init_pair(COLOR_TITLE, COLOR_WHITE, -1);
    init_pair(COLOR_MEMORY, COLOR_GREEN, -1);
    init_pair(COLOR_SWAP, COLOR_YELLOW, -1);
    init_pair(COLOR_CPU, COLOR_CYAN, -1);
    init_pair(COLOR_VRAM, COLOR_MAGENTA, -1);
    init_pair(COLOR_POPUP, COLOR_WHITE, COLOR_BLUE);
    init_pair(COLOR_MEM_CACHE, COLOR_CYAN, -1);
    init_pair(COLOR_MEM_FREE, COLOR_WHITE, -1);
    /* Bar heat gradient. Orange is not in the base 8-color palette; use
     * xterm color 208 when the terminal has 256 colors, else fall back to
     * yellow (bold keeps the tiers distinguishable on 8-color terms). */
    init_pair(COLOR_BAR_LO, COLOR_GREEN, -1);
    init_pair(COLOR_BAR_MID, COLOR_YELLOW, -1);
    init_pair(COLOR_BAR_HIGH, COLORS >= 256 ? 208 : COLOR_YELLOW, -1);
    init_pair(COLOR_BAR_CRIT, COLOR_RED, -1);
    /* Box section titles in azure (see COLOR_HEADER in termmon.h). */
    init_pair(COLOR_HEADER, COLORS >= 256 ? 45 : COLOR_CYAN, -1);
    /* Box borders in slate-blue (see COLOR_BORDER in termmon.h). */
    init_pair(COLOR_BORDER, COLORS >= 256 ? 60 : -1, -1);
    /* Header/footer bars in the blue footer-bar palette (see
     * COLOR_CHROME_* in termmon.h); draw.c falls back to A_REVERSE when
     * the terminal lacks 256 colors. */
    if (COLORS >= 256) {
        /* Blue ground, light periwinkle text (see termmon.h). */
        init_pair(COLOR_CHROME_BG, 17, 17); /* fill: bg only, fg invisible */
        init_pair(COLOR_CHROME_KEY, 189, 17);
        init_pair(COLOR_CHROME_LABEL, 109, 17);
        init_pair(COLOR_CHROME_STATUS, 66, 17);
    } else {
        init_pair(COLOR_CHROME_BG, COLOR_WHITE, COLOR_BLUE);
        init_pair(COLOR_CHROME_KEY, COLOR_WHITE, COLOR_BLUE);
        init_pair(COLOR_CHROME_LABEL, COLOR_CYAN, COLOR_BLUE);
        init_pair(COLOR_CHROME_STATUS, COLOR_BLUE, COLOR_BLUE);
    }
    cbreak();
    noecho();
    keypad(scr, TRUE);
    timeout(50);

    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sigwinch;
    sigaction(SIGWINCH, &sa, NULL);
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sigint;
    sigaction(SIGINT, &sa, NULL);

    const char *fixture = getenv("TERMMON_FIXTURE");
    if (fixture == NULL || stats_load_fixture(&app.stats, fixture) != 0)
        stats_start(&app.stats);

    int quit = 0;

    while (!quit) {
        if (g_sigint)
            break;

        /* Collection cadence is driven by the worker thread itself
         * (stats_thread throttles on g_refresh_interval); the main loop
         * only redraws. SIGWINCH's real job is waking getch() sooner —
         * sync_terminal_size() re-syncs geometry every frame regardless. */
        g_resized = 0;
        sync_terminal_size(scr);

        draw(&app, scr);

        int key = getch();

        if (g_sigint)
            break;

        switch (key) {
        case 'q':
        case 'Q':
            quit = 1;
            break;
        case 'r':
        case 'R':
            set_refresh_interval(next_refresh_interval(get_refresh_interval()));
            stats_request(&app.stats);
            break;
        case 'h':
        case 'H':
            show_help(&app, scr);
            break;
        case KEY_RIGHT:
            app.process_scroll_x += 16;
            draw(&app, scr);
            break;
        case KEY_LEFT:
            app.process_scroll_x -= 16;
            if (app.process_scroll_x < 0)
                app.process_scroll_x = 0;
            draw(&app, scr);
            break;
        default:
            break;
        }
    }

    stats_stop(&app.stats);

    curs_set(1);
    nocbreak();
    keypad(scr, FALSE);
    echo();
    endwin();

    fputs("\x1b[H\x1b[2J", stdout);
    fflush(stdout);
    ssize_t ignored = write(STDERR_FILENO, "\x1b[?25h\n", 6);
    (void)ignored;
    return 0;
}
