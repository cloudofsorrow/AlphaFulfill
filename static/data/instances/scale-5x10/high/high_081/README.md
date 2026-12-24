# Instance: `high_081`

**Generated**: 2026-12-14T14:28:00.496470
**Seed**: 81

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 60 |
| Regions (|J|) | 20 |
| Facilities (|K|) | 5 (incl. fictitious) |
| Order types (|Q|) | 120 |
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

Chula Vista, Chesapeake, Oklahoma City, Norfolk, Boise City, Riverside, Orlando, Atlanta, Dallas, Phoenix, Milwaukee, Omaha, San Diego, Boston, Columbus, Denver, Lubbock, Chandler, Nashville, Garland

## Facilities

Riverside, Nashville, Oklahoma City, Boston

## Files

- `arrays.npz` — serialized arrays (lam, S, costs, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
