# Instance: `regions_30_set_044`

**Generated**: 2026-06-05T14:33:43.872694
**Seed**: 44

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

Raleigh, Anaheim, Louisville, Scottsdale, Atlanta, Greensboro, San Diego, Oklahoma City, Nashville, Pittsburgh, Hialeah, Milwaukee, Mesa, Buffalo, Memphis, Birmingham, Boise City, Fresno, Newark, Henderson, Durham, Virginia Beach, Phoenix, Lincoln, Tulsa, Gilbert, Reno, Irving, Baton Rouge, Chandler

## Facilities

Henderson, Durham, Tulsa, Nashville

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
