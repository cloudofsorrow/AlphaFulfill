# Instance: `regions_30_set_002`

**Generated**: 2026-06-05T14:33:43.434508
**Seed**: 2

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

North Las Vegas, Milwaukee, St. Louis, Nashville, Fort Worth, Boston, Chicago, Louisville, Portland, San Francisco, Birmingham, Irving, Chesapeake, Columbus, New York, Denver, Houston, Las Vegas, Stockton, Norfolk, Long Beach, Indianapolis, Winston-Salem, Oakland, Richmond, Phoenix, Baltimore, Chandler, Fort Wayne, Cincinnati

## Facilities

New York, Fort Worth, Indianapolis, Las Vegas

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
