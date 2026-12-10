# Instance: `regions_30_set_099`

**Generated**: 2026-06-05T14:33:44.345864
**Seed**: 99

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

Columbus, Sacramento, Milwaukee, Laredo, Fort Worth, Charlotte, Bakersfield, Virginia Beach, Austin, Orlando, Stockton, Buffalo, San Antonio, San Diego, Mesa, Raleigh, Garland, Jersey City, Kansas City, Corpus Christi, St. Louis, Philadelphia, Hialeah, Glendale, Baltimore, Scottsdale, Minneapolis, Houston, Lubbock, Richmond

## Facilities

Richmond, Austin, San Diego, Milwaukee

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
