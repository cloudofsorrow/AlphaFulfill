# Instance: `regions_30_set_063`

**Generated**: 2026-06-05T14:33:44.042180
**Seed**: 63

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

Toledo, Lexington-Fayette, St. Paul, Chicago, Madison, Seattle, El Paso, Wichita, Chula Vista, Bakersfield, Gilbert, St. Petersburg, Laredo, Fresno, Newark, Albuquerque, Jacksonville, North Las Vegas, Irving, Santa Ana, Garland, San Jose, Durham, Jersey City, Louisville, Kansas City, San Bernardino, Baton Rouge, Boston, Corpus Christi

## Facilities

Chicago, Fresno, Durham, Irving

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
