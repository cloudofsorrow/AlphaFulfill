# Instance: `regions_30_set_089`

**Generated**: 2026-06-05T14:33:44.262479
**Seed**: 89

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

Greensboro, Denver, Reno, San Antonio, Tulsa, Orlando, Oakland, Pittsburgh, Chula Vista, Phoenix, Wichita, Columbus, Richmond, Cleveland, Santa Ana, Garland, Bakersfield, Omaha, Baltimore, Atlanta, Tucson, Laredo, Scottsdale, Henderson, Detroit, Durham, Fort Wayne, Madison, Chesapeake, Chandler

## Facilities

Columbus, Henderson, San Antonio, Wichita

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
