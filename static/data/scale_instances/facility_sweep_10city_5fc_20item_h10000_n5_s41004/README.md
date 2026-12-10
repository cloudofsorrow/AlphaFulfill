# Instance: `facility_sweep_10city_5fc_20item_h10000_n5_s41004`

**Generated**: 2026-09-08T15:09:42.489049
**Seed**: 41004

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 20 |
| Regions (|J|) | 10 |
| Facilities (|K|) | 6 (incl. fictitious) |
| Order types (|Q|) | 25 |
| Horizon T | 10000 |
| Base T | 10000 |
| Theta | 1 |

## Generation Strategies

| Strategy | Value |
|----------|-------|
| City selection | top |
| Order size | dirichlet |
| Lambda | dirichlet |
| Inventory | binomial |
| Arrival rate | 1.0 |
| p_stock | 0.75 |
| CSL | 0.6914624612740131 |
| Max order size | 5 |

## Cities Used

New York, Los Angeles, Chicago, Miami, Dallas, Houston, Philadelphia, Atlanta, Washington, Boston

## Facilities

OAK4, IND1, AVP3, CAE1, DFW7

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
