# Instance: `regions_30_set_040`

**Generated**: 2026-06-05T14:33:43.841251
**Seed**: 40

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

Bakersfield, Madison, Minneapolis, Charlotte, Plano, Indianapolis, Atlanta, Toledo, Virginia Beach, Stockton, Wichita, Philadelphia, Cincinnati, Louisville, Chula Vista, Detroit, Norfolk, Fresno, San Jose, San Bernardino, Anaheim, Scottsdale, Henderson, Irvine, Oklahoma City, Kansas City, Chandler, Chicago, Cleveland, Durham

## Facilities

Indianapolis, Bakersfield, Wichita, Norfolk

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
