# Instance: `regions_30_set_008`

**Generated**: 2026-06-05T14:33:43.562476
**Seed**: 8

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

Detroit, Boston, Los Angeles, Miami, Anaheim, St. Petersburg, Boise City, Las Vegas, North Las Vegas, Fresno, Gilbert, Jacksonville, Indianapolis, Atlanta, Houston, Colorado Springs, Richmond, Milwaukee, Corpus Christi, Norfolk, Tulsa, Greensboro, Durham, Nashville, Lincoln, Long Beach, Fort Worth, Oakland, Memphis, Santa Ana

## Facilities

Los Angeles, Indianapolis, Fort Worth, Durham

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
