# Instance: `regions_30_set_059`

**Generated**: 2026-06-05T14:33:44.006169
**Seed**: 59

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

St. Paul, Milwaukee, Chandler, Boise City, Albuquerque, Cleveland, Washington, Fort Worth, Fremont, El Paso, Tampa, Nashville, Gilbert, Charlotte, Austin, Corpus Christi, Chesapeake, Jacksonville, Jersey City, Hialeah, Oklahoma City, Memphis, Sacramento, Birmingham, Irving, Richmond, San Francisco, Los Angeles, Raleigh, Tulsa

## Facilities

Los Angeles, Nashville, Fort Worth, Charlotte

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
