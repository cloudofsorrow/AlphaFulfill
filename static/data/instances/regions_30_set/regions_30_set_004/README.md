# Instance: `regions_30_set_004`

**Generated**: 2026-06-05T14:33:43.495244
**Seed**: 4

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

Seattle, Austin, Boise City, Fort Worth, Cincinnati, Nashville, Richmond, Atlanta, Greensboro, North Las Vegas, Toledo, Chicago, Hialeah, Oklahoma City, San Francisco, Mesa, Columbus, Las Vegas, Long Beach, Aurora, Anaheim, Philadelphia, Madison, St. Petersburg, Miami, Lexington-Fayette, Phoenix, Irvine, Buffalo, Memphis

## Facilities

Fort Worth, Las Vegas, Richmond, Cincinnati

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
