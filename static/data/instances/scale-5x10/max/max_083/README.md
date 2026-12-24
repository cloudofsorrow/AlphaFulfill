# Instance: `max_083`

**Generated**: 2026-12-14T14:28:00.739118
**Seed**: 83

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 200 |
| Regions (|J|) | 40 |
| Facilities (|K|) | 5 (incl. fictitious) |
| Order types (|Q|) | 600 |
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

San Antonio, Garland, Fremont, Winston-Salem, Irving, Jacksonville, Milwaukee, Henderson, Long Beach, Los Angeles, Lincoln, Lubbock, Riverside, St. Petersburg, Jersey City, Chula Vista, St. Paul, North Las Vegas, Bakersfield, St. Louis, Virginia Beach, Santa Ana, Plano, Phoenix, Albuquerque, Minneapolis, Sacramento, Arlington, Oklahoma City, Hialeah, Indianapolis, Durham, Miami, Richmond, New Orleans, Oakland, Tulsa, Chicago, Denver, Portland

## Facilities

Bakersfield, Chicago, Arlington, Jacksonville

## Files

- `arrays.npz` — serialized arrays (lam, S, costs, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
