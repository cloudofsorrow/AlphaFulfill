# Instance: `max_081`

**Generated**: 2026-12-14T14:28:00.621553
**Seed**: 81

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

Chula Vista, Chesapeake, Oklahoma City, Norfolk, Boise City, Riverside, Orlando, Atlanta, Dallas, Phoenix, Milwaukee, Omaha, San Diego, Boston, Columbus, Denver, Lubbock, Chandler, Nashville, Garland, Fort Worth, Durham, Tucson, San Francisco, Long Beach, Corpus Christi, El Paso, Aurora, Cleveland, North Las Vegas, Indianapolis, Detroit, Jersey City, Bakersfield, Henderson, Colorado Springs, Albuquerque, Toledo, Kansas City, St. Paul

## Facilities

Albuquerque, Columbus, Bakersfield, Oklahoma City

## Files

- `arrays.npz` — serialized arrays (lam, S, costs, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
