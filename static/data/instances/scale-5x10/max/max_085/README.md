# Instance: `max_085`

**Generated**: 2026-12-14T14:55:59.645965
**Seed**: 85

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 200 |
| Regions (|J|) | 40 |
| Facilities (|K|) | 5 (incl. fictitious) |
| Order types (|Q|) | 260 |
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

Madison, Baltimore, Colorado Springs, Hialeah, Omaha, Boston, Austin, Chesapeake, New Orleans, Anaheim, Gilbert, Scottsdale, Raleigh, Greensboro, Seattle, Detroit, Irvine, Boise City, Newark, Phoenix, Miami, Irving, Tulsa, Fremont, Aurora, Norfolk, Birmingham, Virginia Beach, Los Angeles, Wichita, Chula Vista, Chandler, Garland, Plano, El Paso, Columbus, Washington, Las Vegas, Philadelphia, North Las Vegas

## Facilities

Washington, Gilbert, Tulsa, Los Angeles

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
