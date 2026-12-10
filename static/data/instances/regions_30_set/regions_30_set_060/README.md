# Instance: `regions_30_set_060`

**Generated**: 2026-06-05T14:33:44.016325
**Seed**: 60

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

San Bernardino, Houston, Corpus Christi, North Las Vegas, Columbus, San Francisco, Portland, Hialeah, Gilbert, Henderson, Arlington, Memphis, Baltimore, Philadelphia, Norfolk, Las Vegas, Bakersfield, Baton Rouge, Long Beach, Milwaukee, Denver, Fort Wayne, St. Petersburg, Chandler, Durham, Fort Worth, Lexington-Fayette, Santa Ana, Boise City, Orlando

## Facilities

Bakersfield, Lexington-Fayette, Baltimore, Arlington

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
