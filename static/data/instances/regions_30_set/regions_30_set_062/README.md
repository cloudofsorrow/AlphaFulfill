# Instance: `regions_30_set_062`

**Generated**: 2026-06-05T14:33:44.033510
**Seed**: 62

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

St. Petersburg, Pittsburgh, Stockton, Laredo, Las Vegas, Birmingham, Lexington-Fayette, Chesapeake, Atlanta, Henderson, Columbus, Arlington, Miami, Toledo, Anaheim, Colorado Springs, Orlando, Scottsdale, Irving, San Diego, San Antonio, Tucson, Chandler, Louisville, Cincinnati, Boise City, Fresno, Wichita, Baltimore, Plano

## Facilities

Columbus, Henderson, Arlington, Orlando

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
