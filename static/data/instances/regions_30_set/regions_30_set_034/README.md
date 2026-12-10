# Instance: `regions_30_set_034`

**Generated**: 2026-06-05T14:33:43.790840
**Seed**: 34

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

Columbus, Orlando, Charlotte, Philadelphia, Tucson, Lexington-Fayette, Baton Rouge, Austin, New Orleans, Aurora, St. Petersburg, Fort Worth, Anaheim, Atlanta, Jacksonville, Washington, Birmingham, Nashville, Jersey City, Arlington, Colorado Springs, Pittsburgh, Portland, Toledo, Lubbock, Omaha, Houston, San Diego, North Las Vegas, Winston-Salem

## Facilities

Fort Worth, Washington, North Las Vegas, Atlanta

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
