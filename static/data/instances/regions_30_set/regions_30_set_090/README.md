# Instance: `regions_30_set_090`

**Generated**: 2026-06-05T14:33:44.270368
**Seed**: 90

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

Baltimore, Chandler, Lincoln, Chesapeake, Greensboro, Boise City, Phoenix, Long Beach, Kansas City, Birmingham, Fort Wayne, Tampa, Nashville, Fort Worth, Pittsburgh, Durham, Aurora, San Bernardino, Cleveland, Arlington, Charlotte, Omaha, Scottsdale, Stockton, Hialeah, Dallas, Fremont, Denver, Garland, Detroit

## Facilities

Lincoln, San Bernardino, Greensboro, Arlington

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
