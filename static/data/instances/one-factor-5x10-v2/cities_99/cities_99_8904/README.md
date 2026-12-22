# Instance: `cities_99_8904`

**Generated**: 2026-12-14T16:36:57.812246
**Seed**: 8904

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 20 |
| Regions (|J|) | 99 |
| Facilities (|K|) | 5 (incl. fictitious) |
| Order types (|Q|) | 26 |
| Horizon T | 10000 |
| Base T | 100 |
| Theta | 100 |

## Generation Strategies

| Strategy | Value |
|----------|-------|
| City selection | random |
| Order size | fixed-size-strata |
| Lambda | fixed |
| Inventory | poisson |
| Arrival rate | 0.9 |
| p_stock | 0.5 |
| CSL | 0.9 |
| Max order size | 7 |

## Cities Used

Seattle, Scottsdale, San Bernardino, Atlanta, Fresno, San Antonio, Lubbock, Louisville, Miami, Albuquerque, Jacksonville, Plano, Chicago, Boise City, Mesa, Dallas, Tampa, Laredo, Cincinnati, Austin, Tucson, Portland, Las Vegas, Hialeah, Denver, Stockton, Chesapeake, Oakland, San Diego, Pittsburgh, St. Petersburg, Fort Wayne, Los Angeles, Virginia Beach, Baton Rouge, Oklahoma City, Columbus, Norfolk, Minneapolis, Bakersfield, Wichita, Anaheim, Buffalo, Riverside, New York, Omaha, Milwaukee, Corpus Christi, Baltimore, Richmond, Aurora, Philadelphia, North Las Vegas, Washington, St. Louis, Toledo, San Francisco, Winston-Salem, El Paso, Colorado Springs, Arlington, Gilbert, Nashville, Detroit, St. Paul, Madison, Irvine, Memphis, Lincoln, Chula Vista, Raleigh, Cleveland, Long Beach, Boston, Phoenix, Charlotte, Greensboro, Houston, Garland, Fort Worth, Fremont, Santa Ana, New Orleans, Henderson, Birmingham, Indianapolis, Newark, Reno, Glendale, Kansas City, Jersey City, Orlando, Sacramento, Durham, Lexington-Fayette, Chandler, Irving, Tulsa, San Jose

## Facilities

Lubbock, San Bernardino, Atlanta, Seattle

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
