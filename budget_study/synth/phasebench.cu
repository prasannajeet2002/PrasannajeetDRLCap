// phasebench v2: a synthetic GPU program with controlled phases, for
// evaluating online frequency/power controllers under a slowdown budget.
//
// Design goals (see DESIGN.md):
//  * FIXED WORK. A phase is an amount of work, not of time, so a lower
//    clock makes it take longer, exactly as for a real program.
//  * CONTROLLED CLOCK SENSITIVITY. Kernel kinds span fully clock-bound to
//    clock-insensitive, with a continuous knob (operational intensity, as in
//    mixbench) in between.
//  * TELEMETRY BLIND SPOTS ON PURPOSE. Kinds that look alike to NVML but
//    react differently to the clock (low-occupancy compute, L2-resident
//    traffic, launch-bound work, PCIe copies).
//  * GROUND TRUTH. Heartbeat ticks every few milliseconds give the true
//    progress, so the true slowdown against a default-clock run is known
//    at any moment; an optional shared progress record lets a controller
//    (or an oracle) read progress live.
//
// Usage
//   phasebench run <phase_file> <tick_log.csv>
//   phasebench calibrate <kind> <units> [p1 [p2]]   time units of one kind -> ms/unit
//   phasebench info                                 device properties
//
// Phase file: one phase per line, '#' starts a comment.
//   <kind> <units> [p1 [p2]]
//   fma     units iters [blocks]      FMA chains in registers, full occupancy unless blocks given
//   ai      units k n4                load float4 from DRAM, k FMA rounds each, store (k = intensity)
//   l2      units n4 reps             stream a buffer that fits in L2, reps passes per unit
//   lowocc  units iters blocks        FMA on only `blocks` thread blocks (most SMs idle)
//   launch  units count               `count` tiny kernels per unit (launch-overhead bound)
//   pcie    units bytes dir           pinned copy per unit, dir 0 = host->device, 1 = device->host
//   host    units us                  CPU busy work per unit, GPU idle
//   aiw     units k n                 like ai, but n float4 per unit may exceed the buffer (wraps):
//                                     one long kernel per unit (100 ms to seconds), same intensity dial
//   overlap units iters n4            two kernels at once on two streams: fma (half the SMs' blocks)
//                                     and ai k=0 (memory stream); they overlap in time
//   idle    ms                        sleep (wall time, no work, no ticks counted as work)
// Defaults for missing parameters are printed by `info`; generator scripts
// normally write every parameter explicitly from a calibration file.
//
// Environment
//   PHASEBENCH_PROGRESS=<file>  shared progress record (see progress layout below), updated each tick
//   PHASEBENCH_TICK=<units>     sync and log every this many units (default 5)
//
// Tick log: first line '# epoch0 <time.time() at start> ...', then
//   tick,line,kind,units_done,t_s
#include <cuda_runtime.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "phasebench: CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(2); } } while (0)

// ---------------------------------------------------------------- kernels
__global__ void k_fma(float *out, int iters)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float x = idx * 1e-7f, y = 1.0f, z = 0.5f, w = 0.25f;
    for (int i = 0; i < iters; i++) {           // four independent chains fill the FMA pipes
        x = fmaf(x, 0.9999991f, y);
        y = fmaf(y, 0.9999993f, z);
        z = fmaf(z, 0.9999995f, w);
        w = fmaf(w, 0.9999997f, x);
    }
    out[idx] = x + y + z + w;
}

// Operational-intensity knob: 16 bytes loaded and stored per element and
// 4*k FMAs on it, i.e. k/2 FLOP per byte moved (mixbench-style).
__global__ void k_ai(const float4 *in, float4 *out, size_t n4, int k)
{
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 v = in[i];
        for (int j = 0; j < k; j++) {
            v.x = fmaf(v.x, 0.9999991f, 0.1f);
            v.y = fmaf(v.y, 0.9999993f, 0.1f);
            v.z = fmaf(v.z, 0.9999995f, 0.1f);
            v.w = fmaf(v.w, 0.9999997f, 0.1f);
        }
        out[i] = v;
    }
}

// L2-resident streaming: the same small buffer read and written `reps` times.
__global__ void k_l2(float4 *buf, size_t n4, int reps)
{
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (int r = 0; r < reps; r++)
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
            float4 v = buf[i];
            v.x += 1e-7f; v.y += 1e-7f; v.z += 1e-7f; v.w += 1e-7f;
            buf[i] = v;
        }
}

__global__ void k_tiny(float *out) { if (threadIdx.x == 0) out[blockIdx.x] += 1.0f; }

// Same work per element as k_ai, but the index wraps around the buffer, so one
// launch can stream far more data than fits (a long kernel of chosen length).
__global__ void k_ai_wrap(const float4 *in, float4 *out, size_t n_total, size_t n_buf, int k)
{
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_total; i += stride) {
        size_t j = i % n_buf;
        float4 v = in[j];
        for (int r = 0; r < k; r++) {
            v.x = fmaf(v.x, 0.9999991f, 0.1f);
            v.y = fmaf(v.y, 0.9999993f, 0.1f);
            v.z = fmaf(v.z, 0.9999995f, 0.1f);
            v.w = fmaf(v.w, 0.9999997f, 0.1f);
        }
        out[j] = v;
    }
}

// ---------------------------------------------------------------- device state
struct Dev {
    int sms = 0, l2_bytes = 0;
    float *fma_out = nullptr, *tiny_out = nullptr;
    float4 *ai_in = nullptr, *ai_out = nullptr, *l2_buf = nullptr;
    size_t ai_n4 = 0, l2_n4 = 0;
    char *host_pinned = nullptr, *dev_copy = nullptr;
    size_t copy_bytes = 0;
    cudaStream_t s_a = nullptr, s_b = nullptr;   // blocking streams: serialise with the legacy default stream
};
static Dev D;
static const int THREADS = 256;

static void dev_init()
{
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, dev));
    D.sms = p.multiProcessorCount;
    D.l2_bytes = p.l2CacheSize;
    CK(cudaMalloc(&D.fma_out, (size_t)D.sms * 64 * THREADS * sizeof(float)));
    CK(cudaMalloc(&D.tiny_out, 1024 * sizeof(float)));
    D.ai_n4 = (size_t)12 << 20;                 // 12 M float4 = 192 MB in, 192 MB out
    CK(cudaMalloc(&D.ai_in, D.ai_n4 * sizeof(float4)));
    CK(cudaMalloc(&D.ai_out, D.ai_n4 * sizeof(float4)));
    CK(cudaMemset(D.ai_in, 0, D.ai_n4 * sizeof(float4)));
    D.l2_n4 = (size_t)D.l2_bytes / sizeof(float4) / 2;   // half of L2
    CK(cudaMalloc(&D.l2_buf, D.l2_n4 * sizeof(float4)));
    CK(cudaMemset(D.l2_buf, 0, D.l2_n4 * sizeof(float4)));
    D.copy_bytes = (size_t)64 << 20;
    CK(cudaMallocHost(&D.host_pinned, D.copy_bytes));
    CK(cudaMalloc(&D.dev_copy, D.copy_bytes));
    memset(D.host_pinned, 1, D.copy_bytes);
    CK(cudaStreamCreate(&D.s_a));
    CK(cudaStreamCreate(&D.s_b));
}

// ---------------------------------------------------------------- phases
enum Kind { FMA, AI, L2, LOWOCC, LAUNCH, PCIE, HOST, IDLE, AIW, OVERLAP, NKIND };
static const char *KN[NKIND] = {"fma", "ai", "l2", "lowocc", "launch", "pcie", "host", "idle", "aiw", "overlap"};
// default parameters, roughly 1 ms per unit on an RTX 4070 Ti at default clocks
static const double DEF[NKIND][2] = {
    {20000, 0}, {8, 4 << 20}, {0, 8}, {400000, 2}, {50, 0}, {8 << 20, 0}, {1000, 0}, {0, 0},
    {384, 100 << 20}, {20000, 2 << 20}};

struct Phase { int kind; long units; double p1, p2; int line; };

static int kind_of(const char *s)
{
    for (int k = 0; k < NKIND; k++) if (!strcmp(s, KN[k])) return k;
    return -1;
}

static void unit(const Phase &q)
{
    switch (q.kind) {
    case FMA: {
        int blocks = q.p2 > 0 ? (int)q.p2 : D.sms * 16;
        if (blocks > D.sms * 64) blocks = D.sms * 64;
        k_fma<<<blocks, THREADS>>>(D.fma_out, (int)q.p1);
        break; }
    case AI: {
        size_t n4 = (size_t)q.p2;
        if (n4 > D.ai_n4) n4 = D.ai_n4;
        k_ai<<<D.sms * 32, THREADS>>>(D.ai_in, D.ai_out, n4, (int)q.p1);
        break; }
    case L2: {
        size_t n4 = q.p1 > 0 ? (size_t)q.p1 : D.l2_n4;
        if (n4 > D.l2_n4) n4 = D.l2_n4;
        k_l2<<<D.sms * 8, THREADS>>>(D.l2_buf, n4, (int)q.p2);
        break; }
    case LOWOCC: {
        int blocks = (int)q.p2;
        if (blocks < 1) blocks = 1;
        k_fma<<<blocks, THREADS>>>(D.fma_out, (int)q.p1);
        break; }
    case LAUNCH:
        for (int i = 0; i < (int)q.p1; i++) k_tiny<<<1, 32>>>(D.tiny_out);
        break;
    case PCIE: {
        size_t b = (size_t)q.p1;
        if (b > D.copy_bytes) b = D.copy_bytes;
        if (q.p2 == 0) CK(cudaMemcpyAsync(D.dev_copy, D.host_pinned, b, cudaMemcpyHostToDevice));
        else CK(cudaMemcpyAsync(D.host_pinned, D.dev_copy, b, cudaMemcpyDeviceToHost));
        break; }
    case AIW:
        k_ai_wrap<<<D.sms * 32, THREADS>>>(D.ai_in, D.ai_out, (size_t)q.p2, D.ai_n4, (int)q.p1);
        break;
    case OVERLAP: {
        size_t n4 = (size_t)q.p2;
        if (n4 > D.ai_n4) n4 = D.ai_n4;
        k_fma<<<D.sms * 8, THREADS, 0, D.s_a>>>(D.fma_out, (int)q.p1);
        k_ai<<<D.sms * 16, THREADS, 0, D.s_b>>>(D.ai_in, D.ai_out, n4, 0);
        break; }
    case HOST: {
        auto t0 = std::chrono::steady_clock::now();
        volatile double acc = 0;
        while (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() < q.p1)
            acc = acc + 1.0;
        break; }
    }
}

static std::vector<Phase> read_phases(const char *path)
{
    std::vector<Phase> ph;
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(1); }
    char line[512];
    int ln = 0;
    while (fgets(line, sizeof line, f)) {
        ln++;
        char *hash = strchr(line, '#');
        if (hash) *hash = 0;
        char name[32];
        double a = -1, p1 = -1, p2 = -1;
        int n = sscanf(line, " %31s %lf %lf %lf", name, &a, &p1, &p2);
        if (n < 1) continue;
        int k = kind_of(name);
        if (k < 0 || n < 2 || a < 0) { fprintf(stderr, "%s:%d: bad phase line\n", path, ln); exit(1); }
        Phase q = {k, (long)(a + 0.5), n >= 3 ? p1 : DEF[k][0], n >= 4 ? p2 : DEF[k][1], ln};
        if (k == IDLE) q.p1 = a;                // idle: amount is milliseconds
        if ((k == FMA || k == LOWOCC) && q.p1 < 1) { fprintf(stderr, "%s:%d: iters must be >= 1\n", path, ln); exit(1); }
        if ((k == AIW || k == OVERLAP) && (q.p1 < 0 || q.p2 < 1)) { fprintf(stderr, "%s:%d: %s needs p1 >= 0, p2 >= 1\n", path, ln, name); exit(1); }
        if (k == AI && (q.p1 < 0 || q.p2 < 1)) { fprintf(stderr, "%s:%d: ai needs k >= 0, n4 >= 1\n", path, ln); exit(1); }
        if (k == L2 && q.p2 < 1) { fprintf(stderr, "%s:%d: l2 needs reps >= 1\n", path, ln); exit(1); }
        if (k == PCIE && (q.p1 < 1 || (q.p2 != 0 && q.p2 != 1))) { fprintf(stderr, "%s:%d: pcie needs bytes, dir 0/1\n", path, ln); exit(1); }
        ph.push_back(q);
    }
    fclose(f);
    if (ph.empty()) { fprintf(stderr, "%s: no phases\n", path); exit(1); }
    return ph;
}

// ---------------------------------------------------------------- progress record
// 64-byte record, seqlock: seq is odd while being written.
struct Progress { std::atomic<uint64_t> seq; double t_s; int64_t units; int32_t line, kind; double epoch0; int32_t done, pad; };
static Progress *P = nullptr;

static void progress_open()
{
    const char *path = getenv("PHASEBENCH_PROGRESS");
    if (!path) return;
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0 || ftruncate(fd, 64) != 0) { perror(path); exit(1); }
    void *m = mmap(nullptr, 64, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) { perror("mmap"); exit(1); }
    close(fd);
    memset(m, 0, 64);
    P = (Progress *)m;
}

static void progress_put(double t, long units, int line, int kind, double epoch0, int done)
{
    if (!P) return;
    uint64_t s = P->seq.load(std::memory_order_relaxed);
    P->seq.store(s + 1, std::memory_order_release);
    P->t_s = t; P->units = units; P->line = line; P->kind = kind; P->epoch0 = epoch0; P->done = done;
    P->seq.store(s + 2, std::memory_order_release);
}

// ---------------------------------------------------------------- run
struct Tick { int tick, line, kind; long units; double t; };
static double since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
static volatile sig_atomic_t g_stop = 0;
static void on_sig(int) { g_stop = 1; }

static int cmd_run(const char *phase_file, const char *log_path)
{
    std::vector<Phase> ph = read_phases(phase_file);
    const char *te = getenv("PHASEBENCH_TICK");
    int tick_units = te ? atoi(te) : 5;
    if (tick_units < 1) tick_units = 1;
    dev_init();
    progress_open();
    signal(SIGTERM, on_sig);
    signal(SIGINT, on_sig);
    // warm up every kind used, so first-launch costs fall outside the timing
    for (const Phase &q : ph) if (q.kind != IDLE && q.kind != HOST) unit(q);
    CK(cudaDeviceSynchronize());

    std::vector<Tick> ticks;
    ticks.reserve(1 << 20);
    struct timeval tv; gettimeofday(&tv, nullptr);
    double epoch0 = tv.tv_sec + tv.tv_usec * 1e-6;
    auto t0 = std::chrono::steady_clock::now();
    long units = 0, since_tick = 0;
    int tick = 0;
    ticks.push_back({tick++, 0, -1, 0, 0.0});
    progress_put(0.0, 0, 0, -1, epoch0, 0);
    for (const Phase &q : ph) {
        if (g_stop) break;
        if (q.kind == IDLE) {
            CK(cudaDeviceSynchronize());
            std::this_thread::sleep_for(std::chrono::microseconds((long)(q.p1 * 1000)));
            double t = since(t0);
            ticks.push_back({tick++, q.line, q.kind, units, t});
            progress_put(t, units, q.line, q.kind, epoch0, 0);
            continue;
        }
        for (long i = 0; i < q.units && !g_stop; i++) {
            unit(q);
            units++;
            if (++since_tick >= tick_units) {
                CK(cudaDeviceSynchronize());
                double t = since(t0);
                ticks.push_back({tick++, q.line, q.kind, units, t});
                progress_put(t, units, q.line, q.kind, epoch0, 0);
                since_tick = 0;
            }
        }
    }
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    double total = since(t0);
    if (since_tick) ticks.push_back({tick++, ph.back().line, ph.back().kind, units, total});
    progress_put(total, units, ph.back().line, ph.back().kind, epoch0, g_stop ? 2 : 1);
    float chk = 0;
    CK(cudaMemcpy(&chk, D.fma_out, sizeof(float), cudaMemcpyDeviceToHost));
    FILE *f = fopen(log_path, "w");
    if (!f) { perror(log_path); return 1; }
    fprintf(f, "# epoch0 %.6f version 2 phases %zu tick_units %d stopped %d checksum %g\n",
            epoch0, ph.size(), tick_units, (int)g_stop, chk);
    fprintf(f, "tick,line,kind,units_done,t_s\n");
    for (const Tick &k : ticks)
        fprintf(f, "%d,%d,%s,%ld,%.6f\n", k.tick, k.line, k.kind < 0 ? "start" : KN[k.kind], k.units, k.t);
    fclose(f);
    printf("phasebench: %zu phases, %ld units, %.3f s%s\n", ph.size(), units, total, g_stop ? " (stopped)" : "");
    return g_stop ? 3 : 0;
}

static int cmd_calibrate(int argc, char **argv)
{
    int k = kind_of(argv[2]);
    if (k < 0 || k == IDLE) { fprintf(stderr, "unknown or untimable kind %s\n", argv[2]); return 1; }
    long n = argc > 3 ? atol(argv[3]) : 500;
    Phase q = {k, n, argc > 4 ? atof(argv[4]) : DEF[k][0], argc > 5 ? atof(argv[5]) : DEF[k][1], 0};
    dev_init();
    for (int i = 0; i < 50; i++) unit(q);        // warm up, let the clock rise
    CK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    for (long i = 0; i < n; i++) unit(q);
    CK(cudaDeviceSynchronize());
    double ms = since(t0) * 1000.0 / n;
    printf("{\"kind\": \"%s\", \"p1\": %.0f, \"p2\": %.0f, \"units\": %ld, \"ms_per_unit\": %.5f}\n",
           KN[k], q.p1, q.p2, n, ms);
    return 0;
}

static int cmd_info()
{
    dev_init();
    cudaDeviceProp p;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&p, dev));
    printf("{\"name\": \"%s\", \"sms\": %d, \"l2_bytes\": %d, \"mem_bytes\": %zu, \"l2_n4\": %zu, \"ai_n4_max\": %zu, "
           "\"copy_bytes_max\": %zu, \"defaults\": {", p.name, D.sms, D.l2_bytes, p.totalGlobalMem, D.l2_n4, D.ai_n4,
           D.copy_bytes);
    for (int k = 0; k < NKIND; k++)
        printf("%s\"%s\": [%.0f, %.0f]", k ? ", " : "", KN[k], DEF[k][0], DEF[k][1]);
    printf("}}\n");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 4 && !strcmp(argv[1], "run")) return cmd_run(argv[2], argv[3]);
    if (argc >= 3 && !strcmp(argv[1], "calibrate")) return cmd_calibrate(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "info")) return cmd_info();
    fprintf(stderr, "usage: phasebench run <phase_file> <tick_log.csv> | calibrate <kind> [units [p1 [p2]]] | info\n");
    return 1;
}
