# Instance: `regions_30_set_006`

**Generated**: 2026-06-05T14:33:43.521798
**Seed**: 6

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

Fremont, Boston, Plano, Detroit, Corpus Christi, New York, Milwaukee, Pittsburgh, Greensboro, Oakland, Orlando, Virginia Beach, Wichita, Seattle, Cleveland, Tulsa, Atlanta, Irvine, Anaheim, Scottsdale, San Francisco, Winston-Salem, Aurora, Tucson, Fort Worth, San Jose, San Bernardino, St. Louis, Louisville, Bakersfield

## Facilities

San Jose, New York, Fort Worth, Louisville

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
