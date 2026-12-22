const t = new Temporal.Instant(217175010123456789n);
(t instanceof Temporal.Instant && t.epochMilliseconds === 217175010123 && t.epochNanoseconds === 217175010123456789n)?42:-1;
