# Instance: `regions_30_set_066`

**Generated**: 2026-06-05T14:33:44.068117
**Seed**: 66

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

Irving, New York, Chula Vista, Fort Wayne, Winston-Salem, Dallas, Corpus Christi, Oklahoma City, Las Vegas, Baltimore, Fresno, Fremont, Arlington, Phoenix, El Paso, Jersey City, Minneapolis, Virginia Beach, Scottsdale, Anaheim, Buffalo, Hialeah, Charlotte, Houston, St. Paul, Lubbock, Cincinnati, Nashville, Birmingham, Omaha

## Facilities

Jersey City, Phoenix, Dallas, Nashville

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
