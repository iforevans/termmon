/* White-box tests for collection and subprocess lifecycle.
 * Including collect.c gives the tests access to its static parsers without
 * expanding the production API just for testing. */
#include "termmon.h"
#include <stdio.h>

#if defined(__APPLE__)
int main(void)
{
    printf("collector unit tests: skipped on macOS\n");
    return 0;
}
#else

#include <string.h>
#include <time.h>

/* collect.c uses the application's monotonic clock; provide it here rather
 * than linking main.c and pulling in curses startup. */
double now_mono(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

#include "../src/collect.c"

static int failures = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            failures++;                                                   \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,       \
                    #cond);                                               \
        }                                                                 \
    } while (0)

static void test_gpu_parser_bounds(void)
{
    char text[2048];
    size_t pos = 0;
    for (int i = 0; i < MAX_GPUS + 1; i++) {
        int n = snprintf(text + pos, sizeof text - pos,
                         "%d,GPU %d,1024,512,512,10,50,100\n", i, i);
        if (n < 0 || (size_t)n >= sizeof text - pos)
            return;
        pos += (size_t)n;
    }

    /* Extra storage makes the old out-of-bounds write observable without
     * corrupting the test's own stack. */
    Gpu storage[MAX_GPUS + 1];
    memset(storage, 0xA5, sizeof storage);
    int count = -1;
    parse_gpu_stats(text, storage, &count);
    CHECK(count == MAX_GPUS);
    for (int i = 0; i < MAX_GPUS; i++) {
        char expected_idx[8];
        snprintf(expected_idx, sizeof expected_idx, "%d", i);
        CHECK(strcmp(storage[i].idx, expected_idx) == 0);
    }

    unsigned char expected[sizeof(Gpu)];
    memset(expected, 0xA5, sizeof expected);
    CHECK(memcmp(&storage[MAX_GPUS], expected, sizeof expected) == 0);
}

static void test_proc_stat_cpu_parser(void)
{
    /* After the state token, fields 4–15 are:
     * 1 2 3 4 5 6 7 8 9 10 100 200. utime + stime = 300. */
    const char *stat =
        "123 (llama-server) S 1 2 3 4 5 6 7 8 9 10 100 200 300 400\n";
    CHECK(proc_stat_cpu_jiffies(stat) == 300);

    /* A ')' in comm must not confuse the parser: the last ')' closes comm. */
    const char *odd_name =
        "123 (odd)name) S 1 2 3 4 5 6 7 8 9 10 100 200 300 400\n";
    CHECK(proc_stat_cpu_jiffies(odd_name) == 300);
    CHECK(proc_stat_cpu_jiffies("not a proc stat") == 0);
}

static void test_command_capture(void)
{
    atomic_store(&g_stopping, 0);
    char buf[128];
    char *argv[] = { "printf", "hello", NULL };
    int n = run_cmd_capture(argv, buf, sizeof buf, 1000);
    CHECK(n == 5);
    CHECK(strcmp(buf, "hello") == 0);
}

static void test_command_timeout_closes_stdout(void)
{
    atomic_store(&g_stopping, 0);
    char buf[128];
    /* Close stdout, then keep the same child alive. EOF must not turn into
     * an unbounded waitpid; the command deadline must kill and reap it. */
    char *argv[] = { "sh", "-c", "exec 1>&-; exec sleep 3", NULL };
    double start = now_mono();
    int result = run_cmd_capture(argv, buf, sizeof buf, 100);
    double elapsed = now_mono() - start;
    CHECK(result == -1);
    CHECK(elapsed < 2.0);
}

typedef struct {
    char *const *argv;
    char *buf;
    size_t cap;
    int timeout_ms;
    int result;
} CaptureCall;

static void *capture_thread(void *arg)
{
    CaptureCall *call = arg;
    call->result = run_cmd_capture(call->argv, call->buf, call->cap,
                                   call->timeout_ms);
    return NULL;
}

static void test_command_shutdown_cancellation(void)
{
    atomic_store(&g_stopping, 0);
    char buf[128];
    char *argv[] = { "sh", "-c", "exec sleep 3", NULL };
    CaptureCall call = { argv, buf, sizeof buf, 5000, -2 };
    pthread_t thread;
    CHECK(pthread_create(&thread, NULL, capture_thread, &call) == 0);

    struct timespec delay = { 0, 100 * 1000 * 1000L };
    nanosleep(&delay, NULL);
    double start = now_mono();
    atomic_store(&g_stopping, 1);
    CHECK(pthread_join(thread, NULL) == 0);
    double elapsed = now_mono() - start;
    CHECK(call.result == -1);
    CHECK(elapsed < 2.0);
    atomic_store(&g_stopping, 0);
}

static void test_command_shutdown_after_eof(void)
{
    atomic_store(&g_stopping, 0);
    char buf[128];
    char *argv[] = { "sh", "-c", "exec 1>&-; exec sleep 3", NULL };
    CaptureCall call = { argv, buf, sizeof buf, 5000, -2 };
    pthread_t thread;
    CHECK(pthread_create(&thread, NULL, capture_thread, &call) == 0);

    struct timespec delay = { 0, 100 * 1000 * 1000L };
    nanosleep(&delay, NULL);
    double start = now_mono();
    atomic_store(&g_stopping, 1);
    CHECK(pthread_join(thread, NULL) == 0);
    double elapsed = now_mono() - start;
    CHECK(call.result == -1);
    CHECK(elapsed < 2.0);
    atomic_store(&g_stopping, 0);
}

int main(void)
{
    test_gpu_parser_bounds();
    test_proc_stat_cpu_parser();
    test_command_capture();
    test_command_timeout_closes_stdout();
    test_command_shutdown_cancellation();
    test_command_shutdown_after_eof();
    if (failures == 0) {
        printf("collector unit tests: all passed\n");
        return 0;
    }
    printf("collector unit tests: %d FAILED\n", failures);
    return 1;
}
#endif
