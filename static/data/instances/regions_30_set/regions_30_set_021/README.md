# Instance: `regions_30_set_021`

**Generated**: 2026-06-05T14:33:43.680212
**Seed**: 21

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

Boston, Madison, Corpus Christi, Sacramento, Reno, Tulsa, Raleigh, Albuquerque, Birmingham, Indianapolis, Washington, Arlington, Greensboro, San Francisco, Austin, Plano, Louisville, Kansas City, Winston-Salem, Colorado Springs, Memphis, Los Angeles, Houston, Fort Worth, Detroit, Las Vegas, Irving, Minneapolis, Scottsdale, Mesa

## Facilities

Fort Worth, Los Angeles, Washington, Indianapolis

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
