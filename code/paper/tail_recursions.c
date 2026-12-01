/* tail_recursions.c -- the two recursions of tools/r119_published_designs.py, in C for speed (compiled at run time
   with gcc and called through ctypes; nothing here is fitted, these are the loops only).

   caviar_as: the asymmetric-slope CAViaR of Engle and Manganelli (2004),
       q[t+1] = b0 + b1 q[t] + b2 max(y[t], 0) + b3 max(-y[t], 0),   q[0] = q0.
     Returns the sum of the quantile loss over the first nl observations. If q is not NULL it receives n + 1 values
     (the last is the forecast for the day after the sample).

   gas1f: the one-factor score-driven model for VaR and ES of Patton, Ziegel and Chen (2019),
       v[t] = a exp(k[t]),  e[t] = b exp(k[t]),  b < a < 0,
       k[t+1] = beta k[t] + gamma lam[t],   lam[t] = (1/alpha) 1{y[t] <= v[t]} y[t] / e[t] - 1,   k[0] = k0,
     where lam is minus the derivative of the FZ0 loss with respect to k (the VaR part of the score drops out and
     the Hessian is a constant, absorbed in gamma). Returns the sum of the FZ0 loss over the first nl observations,
       L = -(1/(alpha e)) 1{y <= v} (v - y) + v/e + log(-e) - 1.
     k is held inside [-6, 6] (a guard against overflow, not part of the model). If kap is not NULL it receives
     n + 1 values. */
#include <math.h>

double caviar_as(const double *y, int n, const double *b, double q0, double alpha, int nl, double *q) {
    double s = 0.0, f = q0;
    for (int t = 0; t < n; t++) {
        if (q) q[t] = f;
        if (t < nl) { double u = y[t] - f; s += u >= 0 ? alpha * u : (alpha - 1.0) * u; }
        double yp = y[t] > 0 ? y[t] : 0.0, ym = y[t] < 0 ? -y[t] : 0.0;
        f = b[0] + b[1] * f + b[2] * yp + b[3] * ym;
        if (!(f > -1e6 && f < 1e6)) { if (!q) return 1e300; f = f > 0 ? 1e6 : -1e6; }
    }
    if (q) q[n] = f;
    return s;
}

double gas1f(const double *y, int n, double a, double b, double beta, double gamma, double k0, double alpha, int nl, double *kap) {
    double s = 0.0, k = k0;
    for (int t = 0; t < n; t++) {
        if (kap) kap[t] = k;
        double ek = exp(k), v = a * ek, e = b * ek; int hit = y[t] <= v;
        if (t < nl) s += (hit ? -(v - y[t]) / (alpha * e) : 0.0) + v / e + log(-e) - 1.0;
        k = beta * k + gamma * ((hit ? y[t] / (alpha * e) : 0.0) - 1.0);
        if (!(k == k)) { if (!kap) return 1e300; k = 0.0; }
        if (k > 6.0) k = 6.0;
        if (k < -6.0) k = -6.0;
    }
    if (kap) kap[n] = k;
    return s;
}
