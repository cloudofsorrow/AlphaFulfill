# Instance: `regions_30_set_026`

**Generated**: 2026-06-05T14:33:43.722685
**Seed**: 26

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

Dallas, Gilbert, North Las Vegas, Omaha, Baltimore, Phoenix, San Bernardino, Corpus Christi, Fresno, Lincoln, Albuquerque, St. Paul, El Paso, Irvine, Philadelphia, Oklahoma City, Fremont, Seattle, Houston, Arlington, Sacramento, Chicago, Kansas City, San Diego, Miami, Garland, Scottsdale, Riverside, New Orleans, Buffalo

## Facilities

North Las Vegas, Chicago, Dallas, Baltimore

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
