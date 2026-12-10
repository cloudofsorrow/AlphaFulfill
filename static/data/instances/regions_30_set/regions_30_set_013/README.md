# Instance: `regions_30_set_013`

**Generated**: 2026-06-05T14:33:43.605287
**Seed**: 13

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

Mesa, Cincinnati, Birmingham, Columbus, Miami, San Jose, Oakland, Albuquerque, Henderson, Riverside, Fresno, Chula Vista, Jacksonville, Baton Rouge, Omaha, Boston, Chesapeake, Las Vegas, New Orleans, Plano, Houston, Philadelphia, Gilbert, Jersey City, Seattle, Lexington-Fayette, Scottsdale, Boise City, Chandler, Cleveland

## Facilities

Chesapeake, Oakland, Houston, Scottsdale

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
