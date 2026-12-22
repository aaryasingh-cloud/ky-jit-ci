print(String(Temporal.Now));
print(Temporal.Now.zonedDateTimeISO("UtC").timeZoneId);
print(Temporal.Now.zonedDateTimeISO("+01:30").timeZoneId);
print(Temporal.Now.zonedDateTimeISO("1970-01-01T00:00[UTC]").timeZoneId);
