# Instance: `regions_30_set_003`

**Generated**: 2026-06-05T14:33:43.484718
**Seed**: 3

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

Scottsdale, Laredo, San Antonio, Minneapolis, Jersey City, Irvine, San Bernardino, Sacramento, Baltimore, Charlotte, Corpus Christi, San Jose, Chandler, Richmond, Cleveland, New Orleans, Madison, Boston, Colorado Springs, Garland, Boise City, Jacksonville, Dallas, Philadelphia, Norfolk, Aurora, Detroit, Toledo, Durham, Raleigh

## Facilities

San Antonio, Richmond, San Jose, Aurora

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
