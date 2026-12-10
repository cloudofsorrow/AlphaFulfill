# Instance: `regions_30_set_087`

**Generated**: 2026-06-05T14:33:44.245518
**Seed**: 87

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

Oklahoma City, Fort Worth, Newark, Baltimore, Glendale, Chandler, Portland, Madison, San Diego, Oakland, Tampa, Atlanta, Greensboro, St. Louis, Plano, Houston, New York, Gilbert, Tucson, Fresno, Irving, Las Vegas, Norfolk, Santa Ana, Los Angeles, Irvine, Jersey City, Toledo, Chicago, Jacksonville

## Facilities

Irving, Newark, Los Angeles, St. Louis

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
