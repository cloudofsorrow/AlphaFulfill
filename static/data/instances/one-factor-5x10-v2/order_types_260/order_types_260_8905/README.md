# Instance: `order_types_260_8905`

**Generated**: 2026-12-14T16:36:57.626236
**Seed**: 8905

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 20 |
| Regions (|J|) | 10 |
| Facilities (|K|) | 5 (incl. fictitious) |
| Order types (|Q|) | 260 |
| Horizon T | 10000 |
| Base T | 100 |
| Theta | 100 |

## Generation Strategies

| Strategy | Value |
|----------|-------|
| City selection | random |
| Order size | fixed-size-strata |
| Lambda | fixed |
| Inventory | poisson |
| Arrival rate | 0.9 |
| p_stock | 0.5 |
| CSL | 0.9 |
| Max order size | 7 |

## Cities Used

Pittsburgh, Lexington-Fayette, Lubbock, Miami, Houston, Virginia Beach, Glendale, Boise City, Kansas City, Colorado Springs

## Facilities

Houston, Pittsburgh, Colorado Springs, Miami

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
