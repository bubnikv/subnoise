/* Partial CTC ([*] fragment [*]) forward-backward with the analytic gradient: the fast path of
 * subnoise/partial_ctc.py (same graph and numbers; the PyTorch loop there is the reference and the test oracle).
 *
 * pctc(lp [B][T][C] log-probs, B, T, C, frag (concatenated), flen [B], wild (log-score per wildcard frame), blank,
 *      edge (1: the fragment has leading / trailing blank states), loss [B] (-log Z), grad [B][T][C] (d loss / d lp;
 *      zero where no fragment state emits))
 * States per item: P (prefix wildcard), the extended fragment 0..S-1, Q (suffix wildcard). edge = 0 (the default
 * graph): c1 blank c2 ... blank cn, the wildcards adjacent to the first and last character. edge = 1 (the first
 * version): blank c1 blank ... blank: a frame next to the fragment is then covered both by the wildcard (weight 1)
 * and by the edge blank (weight P(blank)), and the sum over both rewards blank posteriors everywhere outside the
 * fragment (a model trained so learns to delete the words around a call).
 * Built by subnoise/partial_ctc.py on first use (cc -O2 -shared) into engine/kernel/build/libpctc.so.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define NEG (-1e300)

static double lse2(double a, double b) {
    if (a < b) { double t = a; a = b; b = t; }
    return b <= NEG ? a : a + log1p(exp(b - a));
}

__attribute__((visibility("default")))
int pctc(const float *lp, int B, int T, int C, const int *frag, const int *flen, float wild, int blank, int edge,
         double *loss, float *grad) {
    memset(grad, 0, sizeof(float) * (size_t)B * T * C);
    int off = 0;
    for (int b = 0; b < B; b++) {
        const int L = flen[b], S = edge ? 2 * L + 1 : 2 * L - 1;
        const int n_in = edge ? 2 : 1;      /* entry states 0..n_in-1, final states S-n_in..S-1 */
        const int *fr = frag + off;
        off += L;
        const float *e = lp + (size_t)b * T * C;
        float *g = grad + (size_t)b * T * C;
        if (L <= 0) { loss[b] = 0.0; continue; }
        int *ext = malloc(sizeof(int) * S);
        char *skip = malloc(S);
        double *A = malloc(sizeof(double) * (size_t)T * S), *Bt = malloc(sizeof(double) * (size_t)T * S);
        double *AP = malloc(sizeof(double) * T), *AQ = malloc(sizeof(double) * T);
        double *BP = malloc(sizeof(double) * T), *BQ = malloc(sizeof(double) * T);
        if (!ext || !skip || !A || !Bt || !AP || !AQ || !BP || !BQ) {
            free(ext); free(skip); free(A); free(Bt); free(AP); free(AQ); free(BP); free(BQ);
            return -1;
        }
        for (int s = 0; s < S; s++) {
            const int is_char = edge ? (s & 1) : !(s & 1);
            ext[s] = is_char ? fr[edge ? (s - 1) / 2 : s / 2] : blank;
            skip[s] = (s >= 2) && is_char && ext[s] != ext[s - 2];
        }
#define E(t, s) ((double)e[(size_t)(t) * C + ext[s]])
        /* forward */
        for (int s = 0; s < S; s++) A[s] = NEG;
        A[0] = E(0, 0);
        if (n_in > 1 && S > 1) A[1] = E(0, 1);
        AP[0] = wild;
        AQ[0] = NEG;
        for (int t = 1; t < T; t++) {
            const double *a = A + (size_t)(t - 1) * S;
            double *n = A + (size_t)t * S;
            for (int s = 0; s < S; s++) {
                double v = a[s];
                if (s >= 1) v = lse2(v, a[s - 1]);
                if (skip[s]) v = lse2(v, a[s - 2]);
                if (s < n_in) v = lse2(v, AP[t - 1]);
                n[s] = v + E(t, s);
            }
            AP[t] = AP[t - 1] + wild;
            double fin = lse2(a[S - 1], n_in > 1 && S >= 2 ? a[S - 2] : NEG);
            AQ[t] = lse2(AQ[t - 1], fin) + wild;
        }
        const double *aT = A + (size_t)(T - 1) * S;
        const double Z = lse2(AQ[T - 1], lse2(aT[S - 1], n_in > 1 && S >= 2 ? aT[S - 2] : NEG));
        if (Z <= NEG / 2) {                 /* the fragment cannot fit in T frames: as CTCLoss(zero_infinity) */
            loss[b] = 0.0;
            free(ext); free(skip); free(A); free(Bt); free(AP); free(AQ); free(BP); free(BQ);
            continue;
        }
        loss[b] = -Z;
        /* backward: completion log-probability from a state after frame t */
        double *bT = Bt + (size_t)(T - 1) * S;
        for (int s = 0; s < S; s++) bT[s] = NEG;
        bT[S - 1] = 0.0;
        if (n_in > 1 && S >= 2) bT[S - 2] = 0.0;
        BQ[T - 1] = 0.0;
        BP[T - 1] = NEG;
        for (int t = T - 2; t >= 0; t--) {
            const double *nb = Bt + (size_t)(t + 1) * S;
            double *cb = Bt + (size_t)t * S;
            BQ[t] = BQ[t + 1] + wild;
            for (int s = 0; s < S; s++) {
                double v = nb[s] + E(t + 1, s);
                if (s + 1 < S) v = lse2(v, nb[s + 1] + E(t + 1, s + 1));
                if (s + 2 < S && skip[s + 2]) v = lse2(v, nb[s + 2] + E(t + 1, s + 2));
                if (s >= S - n_in) v = lse2(v, BQ[t + 1] + wild);
                cb[s] = v;
            }
            double v = BP[t + 1] + wild;
            v = lse2(v, nb[0] + E(t + 1, 0));
            if (n_in > 1 && S > 1) v = lse2(v, nb[1] + E(t + 1, 1));
            BP[t] = v;
        }
        /* gradient: minus the occupancy of each emitting state */
        for (int t = 0; t < T; t++)
            for (int s = 0; s < S; s++) {
                const double a_ = A[(size_t)t * S + s], b_ = Bt[(size_t)t * S + s];
                if (a_ <= NEG / 2 || b_ <= NEG / 2) continue;
                const double gm = a_ + b_ - Z;
                if (gm > -60) g[(size_t)t * C + ext[s]] -= (float)exp(gm);
            }
#undef E
        free(ext); free(skip); free(A); free(Bt); free(AP); free(AQ); free(BP); free(BQ);
    }
    return 0;
}
