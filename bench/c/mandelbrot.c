/*
 * JX-IR benchmark suite — ASCII Mandelbrot (C / gcc -O2 baseline)
 *
 * Kernel class: numeric, double-precision inner loop.
 * AGENTS.md §10: "mandelbrot (numeric, must reach hot_path_pins = 0)".
 *
 * This is the C-speed baseline for bench/mandelbrot.js. The arithmetic is
 * performed in exactly the same order as the JS version so that the
 * accumulated iteration count matches bit-for-bit.
 *
 * Build: gcc -O2 -o mandelbrot mandelbrot.c
 */

#include <stdio.h>
#include <time.h>

/* ------------------------------------------------------------------------- */
/* Kernel parameters. MUST stay identical to bench/mandelbrot.js.            */
/* ------------------------------------------------------------------------- */

#define W        8
#define H        8
#define MAX_ITER 1000
#define REPEAT   6000

static const double X0 = -2.0, X1 = 0.5;
static const double Y0 = -1.25, Y1 = 1.25;

/* Ten-level ASCII ramp; index 9 is reserved for interior points. */
static const char RAMP[] = " .:-=+*#%@";

/* ------------------------------------------------------------------------- */
/* Timing                                                                    */
/* ------------------------------------------------------------------------- */

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

/* ------------------------------------------------------------------------- */
/* Kernel                                                                    */
/* ------------------------------------------------------------------------- */

/* Renders one 8x8 frame into rows and returns the sum of all escape-time
 * iteration counts. */
static long long mandelbrot(char rows[H][W + 1])
{
    long long total = 0;
    int j, i;

    for (j = 0; j < H; j++) {
        /* Row coordinate, matching the JS expression tree exactly:
         * ((double)j * (Y1 - Y0)) / (double)H + Y0                          */
        double ci = Y0 + ((double)j * (Y1 - Y0)) / (double)H;

        for (i = 0; i < W; i++) {
            double cr = X0 + ((double)i * (X1 - X0)) / (double)W;

            double zr = 0.0, zi = 0.0;
            int k = 0;

            /* Escape-time loop. Note: `<= 4.0` (not `< 4.0`) — the classic
             * form, identical to the JS version. */
            while (k < MAX_ITER && (zr * zr + zi * zi) <= 4.0) {
                double tr = zr * zr - zi * zi + cr;
                zi = 2.0 * zr * zi + ci;
                zr = tr;
                k = k + 1;
            }

            total += k;

            /* Interior points saturate at MAX_ITER -> last ramp character. */
            {
                int idx = (k == MAX_ITER) ? 9 : (k * 9) / MAX_ITER;
                rows[j][i] = RAMP[idx];
            }
        }

        rows[j][W] = '\0';
    }

    return total;
}

/* ------------------------------------------------------------------------- */
/* Driver                                                                    */
/* ------------------------------------------------------------------------- */

int main(void)
{
    static char rows[H][W + 1];
    long long checksum = 0;
    int r, j;
    double t0, t1;

    t0 = now_ms();

    for (r = 0; r < REPEAT; r++) {
        checksum += mandelbrot(rows);
    }

    t1 = now_ms();

    /* Human-readable output: the 8x8 frame plus the accumulated count. */
    printf("mandelbrot: %dx%d max_iter=%d repeat=%d\n", W, H, MAX_ITER, REPEAT);
    for (j = 0; j < H; j++) {
        printf("  %s\n", rows[j]);
    }
    printf("  iteration-sum = %lld\n", checksum);

    /* Machine-readable protocol consumed by bench/run.py. */
    printf("BENCH mandelbrot checksum=%lld\n", checksum);
    printf("BENCH mandelbrot time_ms=%f\n", t1 - t0);

    return 0;
}
