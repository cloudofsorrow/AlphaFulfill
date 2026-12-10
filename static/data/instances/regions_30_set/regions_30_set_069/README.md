# Instance: `regions_30_set_069`

**Generated**: 2026-06-05T14:33:44.093356
**Seed**: 69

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

Chula Vista, Albuquerque, San Francisco, Winston-Salem, Fresno, Dallas, Oklahoma City, Chesapeake, Toledo, Richmond, North Las Vegas, Glendale, Austin, Detroit, Fremont, Durham, Milwaukee, Cincinnati, Irving, Gilbert, Kansas City, Portland, Phoenix, Colorado Springs, Corpus Christi, Norfolk, San Antonio, Jersey City, Charlotte, Reno

## Facilities

Cincinnati, Gilbert, Irving, Reno

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
