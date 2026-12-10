# Instance: `regions_30_set_051`

**Generated**: 2026-06-05T14:33:43.930458
**Seed**: 51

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

Henderson, Miami, Indianapolis, Irvine, Chandler, Memphis, Durham, Philadelphia, Norfolk, Orlando, Jersey City, Oakland, Tulsa, Gilbert, St. Louis, Chicago, Cleveland, Bakersfield, New York, Chula Vista, Greensboro, Jacksonville, Tucson, Lubbock, Newark, Columbus, Madison, Baton Rouge, Charlotte, San Bernardino

## Facilities

Newark, Henderson, Indianapolis, Jacksonville

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
