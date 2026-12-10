# Instance: `regions_30_set_042`

**Generated**: 2026-06-05T14:33:43.857176
**Seed**: 42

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

Cincinnati, Colorado Springs, Boise City, El Paso, San Bernardino, Glendale, Toledo, Raleigh, Austin, New York, Albuquerque, Chandler, Cleveland, Oklahoma City, Oakland, Philadelphia, Washington, Jacksonville, Chesapeake, Fort Wayne, Arlington, Buffalo, Henderson, Charlotte, Atlanta, Fresno, San Jose, Lubbock, Indianapolis, Greensboro

## Facilities

New York, Fresno, Lubbock, Charlotte

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
