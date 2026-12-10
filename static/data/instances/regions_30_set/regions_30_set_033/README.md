# Instance: `regions_30_set_033`

**Generated**: 2026-06-05T14:33:43.783367
**Seed**: 33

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

Scottsdale, Pittsburgh, Greensboro, Birmingham, Madison, Buffalo, San Antonio, Atlanta, Chicago, Lincoln, Anaheim, Garland, Fremont, Corpus Christi, Virginia Beach, Philadelphia, Omaha, Boise City, Irvine, Gilbert, Sacramento, Miami, Chandler, Mesa, Reno, Hialeah, Phoenix, Las Vegas, Baton Rouge, Louisville

## Facilities

Chicago, Las Vegas, Greensboro, San Antonio

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
