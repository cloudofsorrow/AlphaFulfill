# Instance: `regions_30_set_056`

**Generated**: 2026-06-05T14:33:43.975678
**Seed**: 56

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

Boston, Norfolk, Raleigh, Cincinnati, Wichita, New Orleans, Corpus Christi, Pittsburgh, Philadelphia, Virginia Beach, Irvine, San Antonio, North Las Vegas, Louisville, St. Louis, Henderson, Chicago, Colorado Springs, Atlanta, Phoenix, Cleveland, Tampa, San Diego, Orlando, Minneapolis, Tulsa, New York, Scottsdale, Oklahoma City, Gilbert

## Facilities

Oklahoma City, New York, Phoenix, Louisville

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
