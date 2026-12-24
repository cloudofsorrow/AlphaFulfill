# Instance: `high_084`

**Generated**: 2026-12-14T14:55:59.529059
**Seed**: 84

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 60 |
| Regions (|J|) | 20 |
| Facilities (|K|) | 5 (incl. fictitious) |
| Order types (|Q|) | 78 |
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

Fort Wayne, Santa Ana, Durham, Los Angeles, Chandler, Indianapolis, Tucson, Dallas, San Antonio, Plano, Glendale, Arlington, Lexington-Fayette, San Diego, Long Beach, Greensboro, Reno, Baltimore, Denver, Irving

## Facilities

Arlington, Long Beach, Lexington-Fayette, Chandler

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
