# Instance: `regions_30_set_095`

**Generated**: 2026-06-05T14:33:44.312089
**Seed**: 95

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

Irving, Jersey City, Los Angeles, Charlotte, Buffalo, San Jose, Fremont, Fort Worth, Orlando, Riverside, Lubbock, Denver, Raleigh, Santa Ana, Toledo, Corpus Christi, San Francisco, Lincoln, Cleveland, Glendale, Colorado Springs, Austin, Fort Wayne, St. Paul, Oklahoma City, Portland, St. Petersburg, New York, Newark, El Paso

## Facilities

Lubbock, Newark, Los Angeles, Charlotte

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
