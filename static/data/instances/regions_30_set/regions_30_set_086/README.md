# Instance: `regions_30_set_086`

**Generated**: 2026-06-05T14:33:44.236975
**Seed**: 86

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

Reno, Pittsburgh, Memphis, Baltimore, Tucson, New York, Mesa, Charlotte, Dallas, Houston, Henderson, St. Paul, Tampa, Greensboro, Cleveland, Gilbert, Cincinnati, Santa Ana, Glendale, Chula Vista, Baton Rouge, Denver, Birmingham, Lexington-Fayette, Sacramento, Indianapolis, Buffalo, Raleigh, St. Petersburg, Long Beach

## Facilities

New York, Henderson, Houston, Lexington-Fayette

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
