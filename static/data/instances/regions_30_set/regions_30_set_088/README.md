# Instance: `regions_30_set_088`

**Generated**: 2026-06-05T14:33:44.253955
**Seed**: 88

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

Fremont, Aurora, Miami, Winston-Salem, Chicago, Orlando, Santa Ana, Albuquerque, Anaheim, Norfolk, Lexington-Fayette, Garland, Irving, Chula Vista, Minneapolis, Jacksonville, Glendale, Stockton, Scottsdale, New Orleans, San Jose, Oklahoma City, Oakland, El Paso, Dallas, Reno, Fresno, Memphis, St. Louis, Greensboro

## Facilities

Chicago, Fresno, Jacksonville, Oklahoma City

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
