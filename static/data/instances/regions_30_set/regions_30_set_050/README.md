# Instance: `regions_30_set_050`

**Generated**: 2026-06-05T14:33:43.922594
**Seed**: 50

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

Garland, Reno, Riverside, Tampa, New Orleans, Fort Worth, El Paso, Birmingham, Atlanta, Detroit, Greensboro, Hialeah, Charlotte, Durham, Houston, Baltimore, St. Louis, Dallas, Boise City, Oakland, Sacramento, Corpus Christi, Baton Rouge, Anaheim, Columbus, Denver, Jacksonville, Virginia Beach, Lubbock, North Las Vegas

## Facilities

Houston, Charlotte, Sacramento, Lubbock

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
