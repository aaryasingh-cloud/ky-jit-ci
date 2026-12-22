const t = new Temporal.Instant(0n);
(t.epochMilliseconds === 0 && t.toString() === "1970-01-01T00:00:00Z") ? 42 : -1;
