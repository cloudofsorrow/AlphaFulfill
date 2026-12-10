# Instance: `regions_30_set_092`

**Generated**: 2026-06-05T14:33:44.287027
**Seed**: 92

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

Baltimore, Birmingham, Fort Wayne, Stockton, Newark, Kansas City, Boston, Irvine, Laredo, San Antonio, New Orleans, Nashville, Albuquerque, Mesa, Santa Ana, Milwaukee, Washington, Fremont, Cincinnati, Chicago, North Las Vegas, Anaheim, Memphis, San Bernardino, Virginia Beach, Lincoln, Wichita, Winston-Salem, Denver, San Francisco

## Facilities

Baltimore, Wichita, Chicago, San Bernardino

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
