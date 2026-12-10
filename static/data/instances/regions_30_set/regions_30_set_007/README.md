# Instance: `regions_30_set_007`

**Generated**: 2026-06-05T14:33:43.531424
**Seed**: 7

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

Seattle, Buffalo, Laredo, Cincinnati, Boise City, Charlotte, Anaheim, Mesa, Oklahoma City, Greensboro, San Francisco, Washington, Arlington, Jacksonville, Garland, Reno, Indianapolis, Colorado Springs, El Paso, Richmond, Chicago, Detroit, Corpus Christi, Phoenix, Birmingham, Kansas City, Durham, Milwaukee, Glendale, Bakersfield

## Facilities

Garland, Reno, Cincinnati, Mesa

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
