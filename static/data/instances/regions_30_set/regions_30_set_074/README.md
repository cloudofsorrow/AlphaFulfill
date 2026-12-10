# Instance: `regions_30_set_074`

**Generated**: 2026-06-05T14:33:44.135158
**Seed**: 74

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

Glendale, Toledo, St. Paul, Durham, San Antonio, Jacksonville, Miami, Detroit, San Diego, Dallas, Oakland, Fresno, Reno, Kansas City, Virginia Beach, Fort Worth, North Las Vegas, Nashville, Winston-Salem, Columbus, Santa Ana, Plano, Cleveland, Madison, Norfolk, Phoenix, Oklahoma City, Charlotte, St. Petersburg, Birmingham

## Facilities

Toledo, Santa Ana, Fort Worth, Charlotte

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
