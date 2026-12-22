# Instance: `warehouses_20_8904`

**Generated**: 2026-12-14T16:44:45.251108
**Seed**: 8904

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

Seattle, Scottsdale, San Bernardino, Atlanta, Fresno, San Antonio, Lubbock, Louisville, Miami, Albuquerque, Jacksonville, Plano, Chicago, Boise City, Mesa, Dallas, Tampa, Laredo, Cincinnati, Austin, Tucson, Portland, Las Vegas, Hialeah, Denver, Stockton, Chesapeake, Oakland, San Diego, Pittsburgh, St. Petersburg, Fort Wayne, Los Angeles, Virginia Beach, Baton Rouge, Oklahoma City, Columbus, Norfolk, Minneapolis, Bakersfield

## Facilities

Plano, Stockton, Columbus, Albuquerque, Jacksonville, Chicago, Seattle, Los Angeles, Norfolk, San Antonio, Mesa, Atlanta, Boise City, Minneapolis, Las Vegas, Denver, Baton Rouge, Miami, Lubbock, Louisville

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
