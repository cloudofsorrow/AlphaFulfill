# Instance: `regions_30_set_020`

**Generated**: 2026-06-05T14:33:43.671510
**Seed**: 20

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

Buffalo, Orlando, Chicago, Oakland, St. Louis, Wichita, Jacksonville, Kansas City, New York, Arlington, Chandler, North Las Vegas, Chesapeake, Scottsdale, Phoenix, Laredo, Boston, St. Paul, Reno, Virginia Beach, Mesa, Bakersfield, Long Beach, Greensboro, Albuquerque, Denver, Los Angeles, Richmond, Lincoln, Memphis

## Facilities

Los Angeles, New York, Wichita, Chicago

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
