# Instance: `regions_30_set_091`

**Generated**: 2026-06-05T14:33:44.278662
**Seed**: 91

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

Orlando, Baltimore, Houston, Tampa, Laredo, Anaheim, Lexington-Fayette, Oklahoma City, Cincinnati, Lubbock, Glendale, Norfolk, Mesa, Nashville, Denver, San Diego, Memphis, Fresno, San Jose, Minneapolis, Boise City, Fort Worth, Lincoln, St. Louis, Garland, Chula Vista, Phoenix, Indianapolis, San Francisco, Oakland

## Facilities

San Jose, Fort Worth, Lexington-Fayette, Glendale

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
