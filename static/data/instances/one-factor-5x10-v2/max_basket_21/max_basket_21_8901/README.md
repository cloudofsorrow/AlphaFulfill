# Instance: `max_basket_21_8901`

**Generated**: 2026-12-14T16:44:44.877314
**Seed**: 8901

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 90 |
| Regions (|J|) | 10 |
| Facilities (|K|) | 5 (incl. fictitious) |
| Order types (|Q|) | 26 |
| Horizon T | 10000 |
| Base T | 100 |
| Theta | 100 |

## Generation Strategies

| Strategy | Value |
|----------|-------|
| City selection | random |
| Order size | fixed-size-strata |
| Lambda | fixed |
| Inventory | poisson |
| Arrival rate | 0.9 |
| p_stock | 0.5 |
| CSL | 0.9 |
| Max order size | 21 |

## Cities Used

Baton Rouge, Kansas City, Columbus, Lexington-Fayette, Wichita, Fort Worth, Cincinnati, San Bernardino, Minneapolis, Winston-Salem

## Facilities

Fort Worth, Columbus, San Bernardino, Kansas City

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
