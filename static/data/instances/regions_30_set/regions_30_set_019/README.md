# Instance: `regions_30_set_019`

**Generated**: 2026-06-05T14:33:43.662112
**Seed**: 19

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

Garland, Chula Vista, Fort Worth, El Paso, Chicago, Virginia Beach, Baton Rouge, Milwaukee, Winston-Salem, Stockton, Dallas, Oakland, Irving, San Francisco, Mesa, Tulsa, Portland, Corpus Christi, Wichita, Chandler, Lexington-Fayette, Columbus, Cleveland, Lubbock, Gilbert, Buffalo, Boise City, Fresno, Greensboro, San Antonio

## Facilities

Gilbert, Columbus, Stockton, Fort Worth

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
