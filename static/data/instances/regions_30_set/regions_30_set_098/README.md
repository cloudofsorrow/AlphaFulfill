# Instance: `regions_30_set_098`

**Generated**: 2026-06-05T14:33:44.337076
**Seed**: 98

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 20 |
| Regions (|J|) | 30 |
| Facilities (|K|) | 5 (incl. fictitious) |
| Order types (|Q|) | 26 |
| Horizon T | 10000 |
| Base T | 100 |
| Theta | 100 |

## Generation Strategies

| Strategy | Value |
|----------|-------|
| City selection | random |
| Order size | fixed |
| Lambda | fixed |
| Inventory | poisson |
| Arrival rate | 0.9 |
| p_stock | 0.5 |
| CSL | 0.9 |
| Max order size | 7 |

## Cities Used

Indianapolis, Wichita, Richmond, Columbus, Washington, Kansas City, North Las Vegas, Cleveland, Fresno, Norfolk, Philadelphia, Fort Worth, Cincinnati, Seattle, Chandler, Anaheim, Orlando, Arlington, Phoenix, San Francisco, St. Petersburg, Chula Vista, Austin, Riverside, Bakersfield, Corpus Christi, Omaha, Mesa, Toledo, Laredo

## Facilities

Richmond, Phoenix, Arlington, San Francisco

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
