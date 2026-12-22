# Instance: `warehouses_12_8905`

**Generated**: 2026-12-14T16:36:58.858354
**Seed**: 8905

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

Pittsburgh, Lexington-Fayette, Lubbock, Miami, Houston, Virginia Beach, Glendale, Boise City, Kansas City, Colorado Springs, Greensboro, St. Paul, Louisville, Chula Vista, Lincoln, Portland, Indianapolis, Omaha, Minneapolis, Laredo, Tucson, New York, Nashville, Scottsdale, Aurora, Corpus Christi, Madison, Birmingham, Las Vegas, Newark, Milwaukee, Tulsa, Atlanta, Memphis, Phoenix, Norfolk, St. Louis, Charlotte, San Antonio, New Orleans

## Facilities

Houston, Greensboro, Glendale, Madison, Louisville, Portland, New York, Miami, Kansas City, Colorado Springs, Memphis, San Antonio

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
