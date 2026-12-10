# Instance: `regions_30_set_078`

**Generated**: 2026-06-05T14:33:44.168932
**Seed**: 78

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

San Jose, Tulsa, San Diego, St. Paul, Charlotte, Chicago, Orlando, Albuquerque, Phoenix, Kansas City, El Paso, Riverside, Raleigh, New Orleans, Sacramento, Bakersfield, Scottsdale, Philadelphia, Denver, Mesa, Fort Wayne, Los Angeles, St. Petersburg, North Las Vegas, Winston-Salem, Chandler, Chula Vista, Memphis, Austin, Indianapolis

## Facilities

Indianapolis, Riverside, Raleigh, Albuquerque

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
