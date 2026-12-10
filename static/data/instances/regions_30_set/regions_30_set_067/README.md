# Instance: `regions_30_set_067`

**Generated**: 2026-06-05T14:33:44.076587
**Seed**: 67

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

Detroit, Nashville, Toledo, Scottsdale, Richmond, Las Vegas, Houston, Buffalo, Irvine, Indianapolis, Newark, Lexington-Fayette, Wichita, Columbus, Winston-Salem, New York, Colorado Springs, Miami, Durham, Philadelphia, Austin, Birmingham, Greensboro, Milwaukee, Cleveland, Charlotte, Chicago, Denver, Baltimore, Phoenix

## Facilities

Indianapolis, Scottsdale, Newark, Houston

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
