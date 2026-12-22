/*
 * JX-IR benchmark suite — N-body simulation (C / gcc -O2 baseline)
 *
 * Kernel class: float-heavy, struct-of-doubles field access.
 * AGENTS.md §10: "nbody (float-heavy)".
 * CI gate P1: nbody/spectral <= 1.15x gcc -O2.
 *
 * This is the C-speed baseline for bench/nbody.js. The arithmetic is performed
 * in exactly the same order as the JS version, so the final energy matches
 * bit-for-bit. The checksum is therefore the raw IEEE-754 bit pattern.
 *
 * Build: gcc -O2 -o nbody nbody.c
 */

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

/* ------------------------------------------------------------------------- */
/* Kernel parameters. MUST stay identical to bench/nbody.js.                 */
/* ------------------------------------------------------------------------- */

#define STEPS 3000000
#define DT    0.01

#define NBODIES 5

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

typedef struct {
    double x, y, z;
    double vx, vy, vz;
    double mass;
} Body;

static Body bodies[NBODIES];

/* Pairwise gravitational impulse + position update. */
static void advance(double dt)
{
    int n = NBODIES;
    int i, j;

    for (i = 0; i < n; i++) {
        Body *bi = &bodies[i];
        for (j = i + 1; j < n; j++) {
            Body *bj = &bodies[j];
            double dx = bi->x - bj->x;
            double dy = bi->y - bj->y;
            double dz = bi->z - bj->z;
            double distance = sqrt(dx * dx + dy * dy + dz * dz);
            double mag = dt / (distance * distance * distance);

            bi->vx = bi->vx - dx * bj->mass * mag;
            bi->vy = bi->vy - dy * bj->mass * mag;
            bi->vz = bi->vz - dz * bj->mass * mag;
            bj->vx = bj->vx + dx * bi->mass * mag;
            bj->vy = bj->vy + dy * bi->mass * mag;
            bj->vz = bj->vz + dz * bi->mass * mag;
        }
    }

    for (i = 0; i < n; i++) {
        Body *b = &bodies[i];
        b->x = b->x + dt * b->vx;
        b->y = b->y + dt * b->vy;
        b->z = b->z + dt * b->vz;
    }
}

/* Total system energy: kinetic + pairwise gravitational potential. */
static double energy(void)
{
    int n = NBODIES;
    double e = 0.0;
    int i, j;

    for (i = 0; i < n; i++) {
        Body *b = &bodies[i];
        e = e + 0.5 * b->mass * (b->vx * b->vx + b->vy * b->vy + b->vz * b->vz);
    }

    for (i = 0; i < n; i++) {
        Body *bi = &bodies[i];
        for (j = i + 1; j < n; j++) {
            Body *bj = &bodies[j];
            double dx = bi->x - bj->x;
            double dy = bi->y - bj->y;
            double dz = bi->z - bj->z;
            double distance = sqrt(dx * dx + dy * dy + dz * dz);
            e = e - (bi->mass * bj->mass) / distance;
        }
    }

    return e;
}

/* Reinterpret a double as its IEEE-754 bit pattern, 16 lowercase hex digits. */
static void print_f64bits(double d)
{
    unsigned long long b;
    memcpy(&b, &d, sizeof b);
    printf("0x%016llx", b);
}

/* ------------------------------------------------------------------------- */
/* Driver                                                                    */
/* ------------------------------------------------------------------------- */

int main(void)
{
    /* Computed at runtime, exactly as the JS version does, so the initial
     * conditions are bit-identical. M_PI is the same double as Math.PI. */
    const double solar_mass  = 4.0 * M_PI * M_PI;
    const double days_per_yr = 365.24;
    double e0, e1;
    int i;
    double t0, t1;

    bodies[0].x = 0.0; bodies[0].y = 0.0; bodies[0].z = 0.0;
    bodies[0].vx = 0.0; bodies[0].vy = 0.0; bodies[0].vz = 0.0;
    bodies[0].mass = solar_mass;

    /* Jupiter */
    bodies[1].x = 4.84143144246472090e+00;
    bodies[1].y = -1.16032004402742839e+00;
    bodies[1].z = -1.03622044471123109e-01;
    bodies[1].vx = 1.66407656207436682e-03 * days_per_yr;
    bodies[1].vy = 7.69901118419740425e-03 * days_per_yr;
    bodies[1].vz = -6.90460016972063023e-05 * days_per_yr;
    bodies[1].mass = 9.54791938424326609e-04 * solar_mass;

    /* Saturn */
    bodies[2].x = 8.34336671824457987e+00;
    bodies[2].y = 4.12479856412430479e+00;
    bodies[2].z = -4.03523417114321381e-01;
    bodies[2].vx = -2.76742510726852011e-03 * days_per_yr;
    bodies[2].vy = 4.99852801234917238e-03 * days_per_yr;
    bodies[2].vz = 2.30417297573763929e-05 * days_per_yr;
    bodies[2].mass = 2.85885980666130812e-04 * solar_mass;

    /* Uranus */
    bodies[3].x = 1.28943695621391310e+01;
    bodies[3].y = -1.51111514016986312e+01;
    bodies[3].z = -2.23307578892655734e-01;
    bodies[3].vx = 2.96460137564761618e-03 * days_per_yr;
    bodies[3].vy = 2.37847173959780950e-03 * days_per_yr;
    bodies[3].vz = -2.96589568540272156e-05 * days_per_yr;
    bodies[3].mass = 4.36624404335156298e-05 * solar_mass;

    /* Neptune */
    bodies[4].x = 1.53796971148509165e+01;
    bodies[4].y = -2.59193146099879641e+01;
    bodies[4].z = 1.79258772950390681e-01;
    bodies[4].vx = 2.68067772490389322e-03 * days_per_yr;
    bodies[4].vy = 1.62824170038242295e-03 * days_per_yr;
    bodies[4].vz = -9.51592254519715870e-05 * days_per_yr;
    bodies[4].mass = 5.15138902046611651e-05 * solar_mass;

    t0 = now_ms();

    e0 = energy();
    for (i = 0; i < STEPS; i++) {
        advance(DT);
    }
    e1 = energy();

    t1 = now_ms();

    printf("nbody: bodies=%d steps=%d dt=%g\n", NBODIES, STEPS, DT);
    printf("  energy before = %.9f\n", e0);
    printf("  energy after  = %.9f\n", e1);
    printf("  delta         = %.9f\n", e1 - e0);

    printf("BENCH nbody checksum=");
    print_f64bits(e1);
    printf("\n");
    printf("BENCH nbody time_ms=%f\n", t1 - t0);

    return 0;
}
