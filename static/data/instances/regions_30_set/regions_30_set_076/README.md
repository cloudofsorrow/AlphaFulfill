# Instance: `regions_30_set_076`

**Generated**: 2026-06-05T14:33:44.152144
**Seed**: 76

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

Virginia Beach, Mesa, Tucson, New Orleans, Austin, North Las Vegas, Memphis, Oakland, Garland, Boston, Lubbock, San Antonio, Newark, Fort Worth, Cleveland, Glendale, Arlington, El Paso, Wichita, Birmingham, Lexington-Fayette, Tulsa, Fremont, Bakersfield, Scottsdale, San Francisco, Philadelphia, Buffalo, Richmond, Stockton

## Facilities

Tucson, Philadelphia, Garland, Fremont

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
