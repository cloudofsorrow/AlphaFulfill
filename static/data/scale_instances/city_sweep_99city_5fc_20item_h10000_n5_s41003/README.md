# Instance: `city_sweep_99city_5fc_20item_h10000_n5_s41003`

**Generated**: 2026-09-08T15:09:42.054488
**Seed**: 41003

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 20 |
| Regions (|J|) | 99 |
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

New York, Los Angeles, Chicago, Miami, Dallas, Houston, Philadelphia, Atlanta, Washington, Boston, Phoenix, Detroit, San Francisco, Seattle, San Diego, Minneapolis, Tampa, Brooklyn, Denver, Queens, Baltimore, Las Vegas, St. Louis, Riverside, Portland, San Antonio, Sacramento, San Juan, San Jose, Orlando, Cleveland, Pittsburgh, Manhattan, Austin, Cincinnati, Indianapolis, Kansas City, Columbus, Charlotte, Virginia Beach, Bronx, Milwaukee, Providence, Jacksonville, Salt Lake City, Nashville, Raleigh, Memphis, Richmond, Louisville, New Orleans, Bridgeport, Oklahoma City, Buffalo, Hartford, Fort Worth, Tucson, McAllen, El Paso, Omaha, Albuquerque, Birmingham, Sarasota, Dayton, Rochester, Fresno, Tulsa, Allentown, Concord, Cape Coral, Charleston, Colorado Springs, Springfield, Grand Rapids, Ogden, Columbia, Baton Rouge, Knoxville, Mission Viejo, Albany, Akron, New Haven, Provo, Bakersfield, Murrieta, Des Moines, Worcester, Mesa, Toledo, Palm Bay, Staten Island, Wichita, Harrisburg, Long Beach, Little Rock, Madison, Greenville, Reno, Port St. Lucie

## Facilities

OAK4, ONT6, PHX6, IND1, AVP3

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
