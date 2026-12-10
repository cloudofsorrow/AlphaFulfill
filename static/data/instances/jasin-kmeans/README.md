# Instance: `jasin-kmeans`

**Generated**: 2026-05-21T16:52:53.452154
**Seed**: 1

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 20 |
| Regions (|J|) | 10 |
| Facilities (|K|) | 5 (incl. fictitious) |
| Order types (|Q|) | 26 |
| Horizon T | 10000 |
| Base T | 100 |
| Theta | 100 |

## Generation Strategies

| Strategy | Value |
|----------|-------|
| City selection | random |
| Order size | dirichlet |
| Lambda | dirichlet |
| Inventory | binomial |
| Arrival rate | 0.9 |
| p_stock | 0.5 |
| CSL | 0.5 |
| Max order size | 7 |

## Cities Used

Scottsdale, Winston-Salem, Tucson, Madison, Norfolk, Detroit, Long Beach, Lubbock, Chesapeake, Irving

## Facilities

Chesapeake, Scottsdale, Detroit, Lubbock

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
