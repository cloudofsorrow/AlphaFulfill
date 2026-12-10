# Instance: `regions_30_set_046`

**Generated**: 2026-06-05T14:33:43.889702
**Seed**: 46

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

Tulsa, Toledo, Mesa, Atlanta, Austin, Nashville, Henderson, Seattle, Fort Wayne, Jersey City, San Bernardino, Tampa, San Francisco, Buffalo, New Orleans, Indianapolis, Miami, Fremont, Charlotte, Fresno, Bakersfield, Baton Rouge, Boise City, Las Vegas, Dallas, Minneapolis, Aurora, Columbus, Raleigh, Philadelphia

## Facilities

Fresno, Charlotte, Dallas, Philadelphia

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
