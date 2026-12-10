# Instance: `regions_30_set_049`

**Generated**: 2026-06-05T14:33:43.914446
**Seed**: 49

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

Madison, Baltimore, Portland, Orlando, Norfolk, Cleveland, Omaha, Washington, Las Vegas, Los Angeles, Newark, Plano, Denver, New York, North Las Vegas, Tulsa, Baton Rouge, Boston, Chandler, Greensboro, Bakersfield, St. Louis, San Francisco, Birmingham, New Orleans, Memphis, Nashville, Indianapolis, Toledo, Detroit

## Facilities

Newark, Bakersfield, Nashville, Tulsa

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
