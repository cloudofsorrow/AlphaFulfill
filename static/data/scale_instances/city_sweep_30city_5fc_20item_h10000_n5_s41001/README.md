# Instance: `city_sweep_30city_5fc_20item_h10000_n5_s41001`

**Generated**: 2026-09-08T15:09:41.207564
**Seed**: 41001

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 20 |
| Regions (|J|) | 30 |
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

New York, Los Angeles, Chicago, Miami, Dallas, Houston, Philadelphia, Atlanta, Washington, Boston, Phoenix, Detroit, San Francisco, Seattle, San Diego, Minneapolis, Tampa, Brooklyn, Denver, Queens, Baltimore, Las Vegas, St. Louis, Riverside, Portland, San Antonio, Sacramento, San Juan, San Jose, Orlando

## Facilities

OAK4, ONT6, PHX6, IND1, AVP3

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
