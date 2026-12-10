# Instance: `regions_30_set_023`

**Generated**: 2026-06-05T14:33:43.696707
**Seed**: 23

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

Nashville, Aurora, Glendale, Houston, Chesapeake, New Orleans, Madison, Chula Vista, Detroit, San Jose, Birmingham, San Bernardino, Durham, Hialeah, Mesa, Las Vegas, Dallas, Oklahoma City, Philadelphia, North Las Vegas, Phoenix, Henderson, Portland, Cleveland, San Diego, Santa Ana, Indianapolis, Seattle, Orlando, Louisville

## Facilities

Louisville, Glendale, Houston, Portland

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
