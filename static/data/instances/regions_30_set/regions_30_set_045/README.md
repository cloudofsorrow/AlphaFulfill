# Instance: `regions_30_set_045`

**Generated**: 2026-06-05T14:33:43.880601
**Seed**: 45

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

New York, Los Angeles, Cincinnati, Chandler, Mesa, Birmingham, Norfolk, Virginia Beach, Chicago, Glendale, Pittsburgh, Oklahoma City, Lincoln, Fresno, Bakersfield, Philadelphia, Scottsdale, San Diego, Austin, Orlando, Minneapolis, San Jose, Seattle, El Paso, Fort Wayne, Memphis, Baltimore, Denver, Buffalo, Boston

## Facilities

New York, Bakersfield, Oklahoma City, Chicago

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
