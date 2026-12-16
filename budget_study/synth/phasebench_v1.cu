// phasebench: synthetic GPU program with controlled phases, for studying
// slowdown-budget controllers (monitoring interval, safety margin, rate).
//
// The program does a FIXED amount of work, described in a phase file, so a
// lower clock cap makes it take longer, as for a real program. Every few
// milliseconds it records how much work is done and when, so the true
// slowdown against a run at default clocks is known at any moment (finer
// than the controller's 300 ms sampling).
//
//   phasebench <phase_file> <tick_log.csv>     run a program
//   phasebench --calibrate                     time one unit of each kind
//
// Phase file, one phase per line ('#' starts a comment):
//   C <units>          compute-bound: FMA chains in registers (scales with clock)
//   M <units>          memory-bound: streaming triad over 384 MB (barely scales)
//   X <units> <frac>   mixed: frac of the units compute, the rest memory, interleaved
//   I <ms>             idle: host sleeps, GPU idle (fixed wall time, not work)
// One unit is about 1 ms at the default clock (see --calibrate).
//
// Tick log columns: tick,phase,kind,units_done,t_s
//   units_done counts C and M units together (idle adds none); t_s is seconds
//   since the start of the first phase. The first line is a comment with the
//   wall-clock start time (time.time() epoch) to align with controller traces.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <thread>
#include <vector>
#include <string>
#include <sys/time.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(2); } } while (0)

static const int C_BLOCKS = 60 * 16, C_THREADS = 256;   // 60 SMs on the RTX 4070 Ti
static int C_ITERS = 20000;                              // set so one C unit ~ 1 ms at default
static const size_t M_N = 32u << 20;                     // 32 M floats per array, 3 arrays = 384 MB
static const int TICK_UNITS = 5;                         // log every 5 units (~5 ms)

__global__ void compute_unit(float *out, int iters)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float x = idx * 1e-7f, y = 1.0f, z = 0.5f, w = 0.25f;
    for (int i = 0; i < iters; i++) {           // four independent chains keep the FMA units busy
        x = fmaf(x, 0.9999991f, y);
        y = fmaf(y, 0.9999993f, z);
        z = fmaf(z, 0.9999995f, w);
        w = fmaf(w, 0.9999997f, x);
    }
    out[idx] = x + y + z + w;
}

__global__ void memory_unit(float *a, const float *b, const float *c, size_t n)
{
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        a[i] = b[i] + 1.0001f * c[i];
}

struct Phase { char kind; double amount; double frac; };
struct Tick { int tick, phase; char kind; long units; double t; };

static float *g_out, *g_a, *g_b, *g_c;

static void launch(char kind)
{
    if (kind == 'C') compute_unit<<<C_BLOCKS, C_THREADS>>>(g_out, C_ITERS);
    else memory_unit<<<60 * 32, 256>>>(g_a, g_b, g_c, M_N);
}

static double now_s(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

static std::vector<Phase> read_phases(const char *path)
{
    std::vector<Phase> ph;
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(1); }
    char line[256];
    while (fgets(line, sizeof line, f)) {
        char *hash = strchr(line, '#');
        if (hash) *hash = 0;
        Phase p = {0, 0, 0};
        int n = sscanf(line, " %c %lf %lf", &p.kind, &p.amount, &p.frac);
        if (n < 2) continue;
        if (!strchr("CMXI", p.kind) || p.amount < 0 || (p.kind == 'X' && (n < 3 || p.frac < 0 || p.frac > 1))) {
            fprintf(stderr, "bad phase line: %s\n", line); exit(1);
        }
        ph.push_back(p);
    }
    fclose(f);
    return ph;
}

static double time_units(char kind, int n)
{
    CK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; i++) launch(kind);
    CK(cudaDeviceSynchronize());
    return now_s(t0) * 1000.0 / n;
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: phasebench <phase_file> <tick_log.csv> | --calibrate\n"); return 1; }
    const char *it = getenv("PHASEBENCH_C_ITERS");
    if (it) C_ITERS = atoi(it);
    CK(cudaMalloc(&g_out, (size_t)C_BLOCKS * C_THREADS * sizeof(float)));
    CK(cudaMalloc(&g_a, M_N * sizeof(float)));
    CK(cudaMalloc(&g_b, M_N * sizeof(float)));
    CK(cudaMalloc(&g_c, M_N * sizeof(float)));
    CK(cudaMemset(g_b, 0, M_N * sizeof(float)));
    CK(cudaMemset(g_c, 0, M_N * sizeof(float)));

    if (!strcmp(argv[1], "--calibrate")) {
        time_units('C', 200); time_units('M', 200);           // warm up, let clocks rise
        double c = time_units('C', 2000), m = time_units('M', 2000);
        printf("{\"c_iters\": %d, \"ms_per_C\": %.4f, \"ms_per_M\": %.4f}\n", C_ITERS, c, m);
        return 0;
    }
    if (argc < 3) { fprintf(stderr, "need a tick log path\n"); return 1; }
    std::vector<Phase> ph = read_phases(argv[1]);
    std::vector<Tick> ticks;
    ticks.reserve(1 << 20);
    for (int i = 0; i < 20; i++) launch('C');                 // load the kernels before timing
    CK(cudaDeviceSynchronize());

    struct timeval tv; gettimeofday(&tv, nullptr);
    double epoch0 = tv.tv_sec + tv.tv_usec * 1e-6;
    auto t0 = std::chrono::steady_clock::now();
    long units = 0; int tick = 0;
    ticks.push_back({tick++, -1, 'S', 0, 0.0});
    for (size_t p = 0; p < ph.size(); p++) {
        const Phase &q = ph[p];
        if (q.kind == 'I') {
            std::this_thread::sleep_for(std::chrono::microseconds((long)(q.amount * 1000)));
            ticks.push_back({tick++, (int)p, 'I', units, now_s(t0)});
            continue;
        }
        long n = (long)(q.amount + 0.5);
        double acc = 0;
        for (long i = 0; i < n; i++) {
            char k = q.kind;
            if (k == 'X') { acc += q.frac; if (acc >= 1.0) { acc -= 1.0; k = 'C'; } else k = 'M'; }
            launch(k);
            units++;
            if ((i + 1) % TICK_UNITS == 0 || i + 1 == n) {
                CK(cudaDeviceSynchronize());
                ticks.push_back({tick++, (int)p, q.kind, units, now_s(t0)});
            }
        }
    }
    CK(cudaGetLastError());
    double total = now_s(t0);
    FILE *f = fopen(argv[2], "w");
    if (!f) { perror(argv[2]); return 1; }
    fprintf(f, "# epoch0 %.6f c_iters %d phases %zu\n", epoch0, C_ITERS, ph.size());
    fprintf(f, "tick,phase,kind,units_done,t_s\n");
    for (const Tick &k : ticks) fprintf(f, "%d,%d,%c,%ld,%.6f\n", k.tick, k.phase, k.kind, k.units, k.t);
    fclose(f);
    printf("phasebench: %zu phases, %ld units, %.3f s\n", ph.size(), units, total);
    return 0;
}
