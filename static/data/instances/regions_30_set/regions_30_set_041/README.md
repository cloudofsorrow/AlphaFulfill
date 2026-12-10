# Instance: `regions_30_set_041`

**Generated**: 2026-06-05T14:33:43.848946
**Seed**: 41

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

Omaha, Chesapeake, Durham, San Antonio, Norfolk, Tucson, Nashville, New York, Fresno, Scottsdale, Plano, Lincoln, Pittsburgh, Chicago, Chandler, North Las Vegas, Laredo, Fort Worth, Baltimore, Louisville, Jersey City, Arlington, Wichita, St. Paul, Colorado Springs, El Paso, Mesa, Cincinnati, Baton Rouge, Newark

## Facilities

Newark, Fort Worth, Chicago, Scottsdale

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
