# Instance: `regions_30_set_048`

**Generated**: 2026-06-05T14:33:43.906669
**Seed**: 48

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

Scottsdale, Phoenix, Jersey City, San Jose, Indianapolis, Durham, Lincoln, Dallas, Lexington-Fayette, St. Paul, Atlanta, Glendale, Garland, Cincinnati, Tampa, Detroit, Boise City, Stockton, Nashville, St. Petersburg, Colorado Springs, Philadelphia, Norfolk, Winston-Salem, St. Louis, Plano, San Bernardino, Austin, Fresno, Virginia Beach

## Facilities

Plano, San Bernardino, Philadelphia, Lexington-Fayette

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
