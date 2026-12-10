# Instance: `regions_30_set_065`

**Generated**: 2026-06-05T14:33:44.059485
**Seed**: 65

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

Mesa, Lubbock, Atlanta, Stockton, Chandler, Baton Rouge, Louisville, Hialeah, Portland, Lincoln, Chula Vista, Long Beach, Albuquerque, Irving, Miami, Tampa, Columbus, Reno, Bakersfield, Omaha, Plano, San Francisco, Laredo, Newark, Baltimore, Glendale, Norfolk, New Orleans, Santa Ana, Pittsburgh

## Facilities

Tampa, Bakersfield, Lubbock, Pittsburgh

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
