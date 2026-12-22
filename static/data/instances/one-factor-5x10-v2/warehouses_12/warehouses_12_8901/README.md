# Instance: `warehouses_12_8901`

**Generated**: 2026-12-14T16:36:58.596588
**Seed**: 8901

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 20 |
| Regions (|J|) | 40 |
| Facilities (|K|) | 13 (incl. fictitious) |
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

Baton Rouge, Kansas City, Columbus, Lexington-Fayette, Wichita, Fort Worth, Cincinnati, San Bernardino, Minneapolis, Winston-Salem, Omaha, Portland, Birmingham, Bakersfield, Fresno, Detroit, Corpus Christi, Lubbock, Louisville, Cleveland, Arlington, Colorado Springs, Albuquerque, Las Vegas, Sacramento, Tucson, San Jose, Seattle, Chicago, Plano, Baltimore, Chandler, Houston, Austin, Laredo, San Francisco, Scottsdale, Richmond, Milwaukee, Chula Vista

## Facilities

Albuquerque, Chicago, San Jose, Houston, Seattle, Richmond, Chandler, Omaha, Louisville, San Bernardino, Cleveland, Fort Worth

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
