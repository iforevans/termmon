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

#include <math.h>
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
        char expected_idx[16];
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

static void test_cpu_accounting(void)
{
    unsigned long long v[10] = { 100, 20, 30, 40, 5, 1, 2, 3, 50, 60 };
    unsigned long long total = 0;
    unsigned long long idle = 0;
    CHECK(cpu_stat_totals(v, 10, &total, &idle));
    CHECK(total == 201); /* guest fields are not counted twice */
    CHECK(idle == 45);
    CHECK(fabs(cpu_delta_percent(100, 50, 200, 60, 1) - 90.0) < 1e-9);
    CHECK(cpu_delta_percent(100, 50, 200, 40, 1) == 0.0); /* idle reset */
    CHECK(cpu_delta_percent(100, 50, 200, 150, 1) == 0.0); /* invalid delta */
    CHECK(cpu_delta_percent(200, 50, 100, 60, 1) == 0.0); /* total reset */
    CHECK(cpu_delta_percent(200, 60, 100, 50, 1) == 0.0); /* both reset */
    CHECK(cpu_delta_percent(100, 50, 100, 50, 1) == 0.0); /* no elapsed time */
    CHECK(cpu_delta_percent(100, 50, 200, 60, 0) == 0.0);
}

static void test_gpu_optional_metrics(void)
{
    char text[] = "0,GPU,1024,512,512,10,[N/A],[Not Supported]\n";
    Gpu storage[1];
    int count = 0;
    parse_gpu_stats(text, storage, &count);
    CHECK(count == 1);
    CHECK(storage[0].mem_total == 1024);
    CHECK(storage[0].temp == 0 && storage[0].power == 0);

    /* Every required field is independently fatal, including non-finite
     * numbers.  Temperature and power are the only optional fields. */
    const char *values[6] = { "1024", "512", "512", "10", "50", "100" };
    const char *bad_values[] = { "[N/A]", "nan", "inf" };
    for (int field = 0; field < 6; field++) {
        for (size_t j = 0; j < sizeof bad_values / sizeof bad_values[0]; j++) {
            char line[256];
            const char *v[6];
            for (int k = 0; k < 6; k++)
                v[k] = values[k];
            v[field] = bad_values[j];
            snprintf(line, sizeof line, "0,GPU,%s,%s,%s,%s,%s,%s\n",
                     v[0], v[1], v[2], v[3], v[4], v[5]);
            count = -1;
            parse_gpu_stats(line, storage, &count);
            if (field < 4) {
                CHECK(count == 0);
            } else {
                CHECK(count == 1);
                if (count == 1) {
                    CHECK((field == 4 ? storage[0].temp : storage[0].power) == 0);
                    CHECK(storage[0].temp == (field == 4 ? 0 : 50));
                    CHECK(storage[0].power == (field == 5 ? 0 : 100));
                }
            }
        }
    }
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
    test_gpu_optional_metrics();
    test_proc_stat_cpu_parser();
    test_cpu_accounting();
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
