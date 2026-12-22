const instants=[new Temporal.Instant(0n),new Temporal.Instant(-1n),new Temporal.Instant(957270896987650000n)];
const locales=["en-US","en-GB","fr-FR","ja-JP","hi-IN","ar-EG"];
const options=[{dateStyle:"full",timeZone:"UTC"},{timeStyle:"short",timeZone:"Asia/Kolkata"},{year:"numeric",month:"long",day:"numeric",timeZone:"America/New_York"},{hour:"2-digit",minute:"2-digit",second:"2-digit",fractionalSecondDigits:3,hourCycle:"h24",timeZone:"+05:30"}];
for(const i of instants)for(const l of locales)for(const o of options)print(i.toLocaleString(l,o));
