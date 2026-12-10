# Instance: `regions_30_set_083`

**Generated**: 2026-06-05T14:33:44.211014
**Seed**: 83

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

San Antonio, Garland, Fremont, Winston-Salem, Irving, Jacksonville, Milwaukee, Henderson, Long Beach, Los Angeles, Lincoln, Lubbock, Riverside, St. Petersburg, Jersey City, Chula Vista, St. Paul, North Las Vegas, Bakersfield, St. Louis, Virginia Beach, Santa Ana, Plano, Phoenix, Albuquerque, Minneapolis, Sacramento, Arlington, Oklahoma City, Hialeah

## Facilities

Riverside, St. Paul, Jacksonville, Arlington

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
