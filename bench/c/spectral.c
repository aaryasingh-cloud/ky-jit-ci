/*
 * JX-IR benchmark suite — Spectral Norm (C / gcc -O2 baseline)
 *
 * Kernel class: float + array, power-method iteration.
 * AGENTS.md §10: "spectral-norm (float + array)".
 * CI gate P1: nbody/spectral <= 1.15x gcc -O2.
 *
 * This is the C-speed baseline for bench/spectral.js. The arithmetic is
 * performed in exactly the same order as the JS version, so the result matches
 * bit-for-bit. The checksum is therefore the raw IEEE-754 bit pattern.
 *
 * Note on the inner expression: (i+j)*(i+j+1) is always even, so the integer
 * division by 2 in C and the floating division by 2 in JS produce the same
 * exact value. Both engines therefore evaluate an identical denominator.
 *
 * Build: gcc -O2 -o spectral spectral.c
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ------------------------------------------------------------------------- */
/* Kernel parameters. MUST stay identical to bench/spectral.js.              */
/* ------------------------------------------------------------------------- */

#define N           1000
#define ITERATIONS  10
#define REPEAT      8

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

/* v = A * u */
static void a_times_u(const double *u, double *v, int n)
{
    int i, j;

    for (i = 0; i < n; i++) {
        double sum = 0.0;
        for (j = 0; j < n; j++) {
            sum = sum + u[j] / (double)(((i + j) * (i + j + 1)) / 2 + i + 1);
        }
        v[i] = sum;
    }
}

/* v = A^T * u */
static void at_times_u(const double *u, double *v, int n)
{
    int i, j;

    for (i = 0; i < n; i++) {
        double sum = 0.0;
        for (j = 0; j < n; j++) {
            sum = sum + u[j] / (double)(((j + i) * (j + i + 1)) / 2 + j + 1);
        }
        v[i] = sum;
    }
}

static double dot(const double *x, const double *y, int n)
{
    double s = 0.0;
    int i;

    for (i = 0; i < n; i++) {
        s = s + x[i] * y[i];
    }
    return s;
}

/* Reinterpret a double as its IEEE-754 bit pattern, 16 lowercase hex digits. */
static void print_f64bits(double d)
{
    unsigned long long b;
    memcpy(&b, &d, sizeof b);
    printf("0x%016llx", b);
}

/* One full power-method run. */
static double spectral_norm(double *u, double *v)
{
    int i;

    for (i = 0; i < N; i++) {
        u[i] = 1.0;
        v[i] = 1.0;
    }

    for (i = 0; i < ITERATIONS; i++) {
        a_times_u(u, v, N);    /* v = A u   */
        at_times_u(v, u, N);   /* u = A^T v */
    }

    return sqrt(dot(u, u, N) / dot(v, v, N));
}

/* ------------------------------------------------------------------------- */
/* Driver                                                                    */
/* ------------------------------------------------------------------------- */

int main(void)
{
    double *u = malloc(sizeof(double) * N);
    double *v = malloc(sizeof(double) * N);
    double result = 0.0;
    int r;
    double t0, t1;

    if (u == NULL || v == NULL) {
        fprintf(stderr, "spectral: allocation failed\n");
        return 1;
    }

    t0 = now_ms();

    for (r = 0; r < REPEAT; r++) {
        result = spectral_norm(u, v);
    }

    t1 = now_ms();

    printf("spectral: n=%d iterations=%d repeat=%d\n", N, ITERATIONS, REPEAT);
    printf("  spectral norm = %.9f\n", result);

    printf("BENCH spectral checksum=");
    print_f64bits(result);
    printf("\n");
    printf("BENCH spectral time_ms=%f\n", t1 - t0);

    free(u);
    free(v);
    return 0;
}
