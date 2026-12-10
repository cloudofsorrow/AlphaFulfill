# Instance: `large_99city_10fc_100item_h1000000_n10_s41001`

**Generated**: 2026-09-08T15:09:41.189915
**Seed**: 41001

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 100 |
| Regions (|J|) | 99 |
| Facilities (|K|) | 11 (incl. fictitious) |
| Order types (|Q|) | 100 |
| Horizon T | 1000000 |
| Base T | 1000000 |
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
| Max order size | 10 |

## Cities Used

New York, Los Angeles, Chicago, Miami, Dallas, Houston, Philadelphia, Atlanta, Washington, Boston, Phoenix, Detroit, San Francisco, Seattle, San Diego, Minneapolis, Tampa, Brooklyn, Denver, Queens, Baltimore, Las Vegas, St. Louis, Riverside, Portland, San Antonio, Sacramento, San Juan, San Jose, Orlando, Cleveland, Pittsburgh, Manhattan, Austin, Cincinnati, Indianapolis, Kansas City, Columbus, Charlotte, Virginia Beach, Bronx, Milwaukee, Providence, Jacksonville, Salt Lake City, Nashville, Raleigh, Memphis, Richmond, Louisville, New Orleans, Bridgeport, Oklahoma City, Buffalo, Hartford, Fort Worth, Tucson, McAllen, El Paso, Omaha, Albuquerque, Birmingham, Sarasota, Dayton, Rochester, Fresno, Tulsa, Allentown, Concord, Cape Coral, Charleston, Colorado Springs, Springfield, Grand Rapids, Ogden, Columbia, Baton Rouge, Knoxville, Mission Viejo, Albany, Akron, New Haven, Provo, Bakersfield, Murrieta, Des Moines, Worcester, Mesa, Toledo, Palm Bay, Staten Island, Wichita, Harrisburg, Long Beach, Little Rock, Madison, Greenville, Reno, Port St. Lucie

## Facilities

OAK4, ONT6, PHX6, IND1, AVP3, CAE1, BNA2, DFW7, SAT1, RIC2

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
