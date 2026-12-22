# Instance: `warehouses_20_8903`

**Generated**: 2026-12-14T16:44:45.195972
**Seed**: 8903

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 20 |
| Regions (|J|) | 40 |
| Facilities (|K|) | 21 (incl. fictitious) |
| Order types (|Q|) | 26 |
| Horizon T | 10000 |
| Base T | 100 |
| Theta | 100 |

## Generation Strategies

| Strategy | Value |
|----------|-------|
| City selection | random |
| Order size | fixed-size-strata |
| Lambda | fixed |
| Inventory | poisson |
| Arrival rate | 0.9 |
| p_stock | 0.5 |
| CSL | 0.9 |
| Max order size | 7 |

## Cities Used

Detroit, Chicago, Baton Rouge, Toledo, Irving, Cincinnati, San Bernardino, Phoenix, Omaha, Norfolk, Corpus Christi, San Antonio, Minneapolis, Fremont, Wichita, Denver, New York, Albuquerque, Sacramento, San Francisco, Nashville, Austin, St. Louis, Cleveland, Orlando, Kansas City, Houston, Jersey City, Chula Vista, Reno, Lexington-Fayette, Miami, Raleigh, Boise City, Colorado Springs, Madison, Laredo, Henderson, Durham, Richmond

## Facilities

New York, San Antonio, San Bernardino, Chicago, Denver, Omaha, Miami, Detroit, Sacramento, Nashville, Raleigh, Phoenix, Albuquerque, Houston, Boise City, Minneapolis, St. Louis, Lexington-Fayette, Baton Rouge, Kansas City

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
