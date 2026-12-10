# Instance: `regions_30_set_072`

**Generated**: 2026-06-05T14:33:44.118302
**Seed**: 72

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

Kansas City, Nashville, Lexington-Fayette, Santa Ana, Fort Worth, Milwaukee, Scottsdale, Baton Rouge, Winston-Salem, Los Angeles, Fort Wayne, Boston, Long Beach, Phoenix, Garland, El Paso, Pittsburgh, Columbus, Boise City, Gilbert, San Jose, Cincinnati, Baltimore, Buffalo, Seattle, Louisville, St. Petersburg, Laredo, Philadelphia, Austin

## Facilities

Los Angeles, Lexington-Fayette, Philadelphia, Fort Worth

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
