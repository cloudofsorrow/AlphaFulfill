# Instance: `regions_30_set_094`

**Generated**: 2026-06-05T14:33:44.303491
**Seed**: 94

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

San Francisco, Fort Wayne, Phoenix, El Paso, Birmingham, Wichita, Boston, Philadelphia, Long Beach, Detroit, Cleveland, Portland, Aurora, Indianapolis, Gilbert, Oakland, Tulsa, Winston-Salem, Denver, Scottsdale, Chandler, Baltimore, Chula Vista, Jacksonville, Norfolk, New York, Oklahoma City, Stockton, Reno, Lubbock

## Facilities

Lubbock, New York, Long Beach, Indianapolis

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
