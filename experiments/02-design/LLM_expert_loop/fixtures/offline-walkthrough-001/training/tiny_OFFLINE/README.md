# Instance: `tiny_OFFLINE`

**Generated**: 2026-11-11T17:55:33.603494
**Seed**: 88001

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 3 |
| Regions (|J|) | 2 |
| Facilities (|K|) | 2 (incl. fictitious) |
| Order types (|Q|) | 3 |
| Horizon T | 20 |
| Base T | 20 |
| Theta | 1 |

## Generation Strategies

| Strategy | Value |
|----------|-------|
| City selection | top |
| Order size | fixed |
| Lambda | fixed |
| Inventory | poisson |
| Arrival rate | 0.9 |
| p_stock | 0.5 |
| CSL | 0.9 |
| Max order size | 2 |

## Cities Used

New York, Los Angeles

## Facilities

New York

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
