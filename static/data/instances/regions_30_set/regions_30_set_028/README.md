# Instance: `regions_30_set_028`

**Generated**: 2026-06-05T14:33:43.740335
**Seed**: 28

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

Jersey City, Milwaukee, Columbus, Fremont, New York, Kansas City, Chula Vista, San Francisco, Chandler, Garland, Denver, Fresno, Las Vegas, Newark, San Antonio, Arlington, El Paso, Atlanta, Omaha, Madison, Stockton, Plano, Lubbock, Gilbert, San Jose, Greensboro, Colorado Springs, Seattle, Aurora, Fort Wayne

## Facilities

Lubbock, New York, Fresno, Columbus

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
