# Instance: `regions_30_set_014`

**Generated**: 2026-06-05T14:33:43.615312
**Seed**: 14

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

Nashville, Atlanta, Long Beach, Oakland, Santa Ana, Buffalo, Lubbock, Colorado Springs, Baton Rouge, Greensboro, Chicago, Gilbert, El Paso, Fort Wayne, Richmond, Lincoln, Tampa, Dallas, Las Vegas, San Antonio, Sacramento, Toledo, Virginia Beach, Seattle, New Orleans, Birmingham, San Diego, Orlando, Anaheim, Raleigh

## Facilities

Anaheim, Dallas, Fort Wayne, Greensboro

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
