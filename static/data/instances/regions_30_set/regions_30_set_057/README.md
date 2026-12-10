# Instance: `regions_30_set_057`

**Generated**: 2026-06-05T14:33:43.985837
**Seed**: 57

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

Tampa, Detroit, Omaha, Houston, Dallas, San Bernardino, Lexington-Fayette, Seattle, Plano, San Diego, Minneapolis, Tucson, Reno, Chesapeake, Winston-Salem, Norfolk, Stockton, Orlando, Lincoln, Nashville, Atlanta, Cincinnati, Jersey City, Sacramento, Gilbert, New York, Long Beach, Kansas City, Arlington, Cleveland

## Facilities

San Bernardino, Lexington-Fayette, Jersey City, Plano

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
