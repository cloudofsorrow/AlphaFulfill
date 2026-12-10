# Instance: `regions_30_set_037`

**Generated**: 2026-06-05T14:33:43.814296
**Seed**: 37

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

Fresno, Pittsburgh, Phoenix, Baton Rouge, Oakland, Tucson, Glendale, Buffalo, El Paso, Jersey City, Hialeah, Madison, Omaha, Wichita, Cleveland, Tampa, San Jose, Fort Wayne, St. Petersburg, Fremont, Louisville, Lexington-Fayette, Atlanta, Milwaukee, Gilbert, Mesa, Arlington, Boston, Virginia Beach, Lubbock

## Facilities

Tucson, Louisville, San Jose, Jersey City

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
