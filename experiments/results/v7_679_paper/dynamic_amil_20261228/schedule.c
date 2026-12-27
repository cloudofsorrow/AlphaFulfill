#include <stdint.h>
#include <stdlib.h>
/* Original threshold recurrence with the same sequential CDF sum and
   subtraction/addition order. Above the boundary, no mass can move. */
int schedule(int T, int cap, double mu, double gamma, int32_t *threshold, double *prob) {
    double *d = calloc((size_t)cap + 1, sizeof(double));
    if (!d) return -1;
    d[0] = 1.;
    for (int t=0; t<T; ++t) {
        int i=0;
        double below=0.;
        while (i<cap && below+d[i]<gamma) {
            below += d[i++];
        }
        threshold[t]=i;
        double p=d[i]>1e-15 ? (gamma-below)/d[i] : 0.;
        prob[t]=p<0.?0.:(p>1.?1.:p);
        double boundary=d[i]*prob[t]*mu;
        if (i<cap) d[i+1]+=boundary;
        d[i]-=boundary;
        if (i>0) d[i]+=d[i-1]*mu;
        if (i==cap) d[i]+=boundary;
        for(int k=i-1;k>0;--k) d[k]=(d[k]-d[k]*mu)+d[k-1]*mu;
        if (i>0) d[0]-=d[0]*mu;
    }
    free(d);
    return 0;
}
