/*
 * JX-IR benchmark suite — Fannkuch Redux (C / gcc -O2 baseline)
 *
 * Kernel class: numeric + array indexing + tight inner loops.
 * AGENTS.md §10: "fannkuch (numeric + array)".
 *
 * This is the C-speed baseline for bench/fannkuch.js. It enumerates the same
 * permutation sequence (lexicographic) with the same flip counting, so the
 * signed checksum and the maximum flip count match the JS version exactly.
 *
 * Build: gcc -O2 -o fannkuch fannkuch.c
 */

#include <stdio.h>
#include <time.h>

/* ------------------------------------------------------------------------- */
/* Kernel parameters. MUST stay identical to bench/fannkuch.js.              */
/* ------------------------------------------------------------------------- */

#define N 10   /* 10! = 3628800 permutations */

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

/* Counts the pancake flips that bring perm[0] to 0.
 * Each step reverses the prefix perm[0..perm[0]]. Destructive on `perm`. */
static int count_flips(int *perm, int n)
{
    int k = 0;

    while (perm[0] != 0) {
        int s = perm[0];
        int i = 0;
        int j = s;

        while (i < j) {
            int t = perm[i];
            perm[i] = perm[j];
            perm[j] = t;
            i = i + 1;
            j = j - 1;
        }
        k = k + 1;
    }

    return k;
}

/* Advances `perm` to the next lexicographic permutation.
 * Returns 0 once the last permutation has been consumed. */
static int next_permutation(int *perm, int n)
{
    int i = n - 2;
    int j, lo, hi;

    while (i >= 0 && perm[i] >= perm[i + 1]) {
        i = i - 1;
    }
    if (i < 0) {
        return 0;
    }

    j = n - 1;
    while (perm[j] <= perm[i]) {
        j = j - 1;
    }

    {
        int t = perm[i];
        perm[i] = perm[j];
        perm[j] = t;
    }

    lo = i + 1;
    hi = n - 1;
    while (lo < hi) {
        int t2 = perm[lo];
        perm[lo] = perm[hi];
        perm[hi] = t2;
        lo = lo + 1;
        hi = hi - 1;
    }

    return 1;
}

/* ------------------------------------------------------------------------- */
/* Driver                                                                    */
/* ------------------------------------------------------------------------- */

int main(void)
{
    int perm[N];
    int work[N];
    int i;
    long long checksum = 0;
    int maxflips = 0;
    long long count = 0;
    double t0, t1;

    for (i = 0; i < N; i++) {
        perm[i] = i;
    }

    t0 = now_ms();

    for (;;) {
        int k;

        for (i = 0; i < N; i++) {
            work[i] = perm[i];
        }

        k = count_flips(work, N);

        if (k > maxflips) {
            maxflips = k;
        }

        /* Signed fold: even flip counts add, odd flip counts subtract. */
        if ((k & 1) == 0) {
            checksum += (k + 1);
        } else {
            checksum -= (k + 1);
        }
        count = count + 1;

        if (!next_permutation(perm, N)) {
            break;
        }
    }

    t1 = now_ms();

    printf("fannkuch: n=%d permutations=%lld\n", N, count);
    printf("  maxflips  = %d\n", maxflips);
    printf("  checksum  = %lld\n", checksum);

    printf("BENCH fannkuch checksum=%lld\n", checksum);
    printf("BENCH fannkuch time_ms=%f\n", t1 - t0);

    return 0;
}
