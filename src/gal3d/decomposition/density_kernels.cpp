#include "density_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gal3d {
namespace decomposition {
namespace {

using std::abs;
using std::exp;
using std::log;
using std::min;
using std::max;
using Vec = std::array<double, 3>;
constexpr int fields = 13;
constexpr int stride = fields * 4;

double value(const double* c, double x) {
    return ((c[3] * x + c[2]) * x + c[1]) * x + c[0];
}

double slope(const double* c, double x) {
    return (3 * c[3] * x + 2 * c[2]) * x + c[1];
}

struct Shell {
    double z[fields], d[fields];

    // s is measured in spans. Continue both endpoints self-similarly,
    // with a finite core and a power-law density outside the last surface.
    Shell(const double* coeff, int spans, double dt, double s) {
        const int j = static_cast<int>(max(0., min(double(spans - 1), s)));
        const double u = max(0., min(1., s - j));
        for (int k = 0; k < fields; ++k) {
            const double* c = coeff + std::size_t(j) * stride + 4 * k;
            z[k] = value(c, u);
            d[k] = slope(c, u) / dt;
        }
        if (s < 0 || s > spans) {
            const double offset = (s - j - u) * dt;
            std::fill_n(d, fields, 0.);
            for (int k = 0; k < 3; ++k) {
                z[k] += offset;
                d[k] = 1.;
            }
            if (s < 0) {
                const double r2 = exp(2 * offset);
                z[3] += .035 * (1 - r2);
                d[3] = -.07 * r2;
            } else {
                z[3] -= 4.5 * offset;
                d[3] = -4.5;
            }
        }
    }
};

// Rotate a vector into the principal frame, Q = Rz(yaw) Ry(pitch) Rx(roll).
template<class T>
struct Frame {
    T cz, sz, cy, sy, cx, sx;

    void rotate(T x, T y, T z, T* out) const {
        const T a = cz*x + sz*y, b = -sz*x + cz*y, c = sy*a + cy*z;
        out[0] = cy*a + -sy*z;
        out[1] = cx*b + sx*c;
        out[2] = -sx*b + cx*c;
    }

    void angular_velocity(const T* d, T* out) const {
        out[0] = d[9] + -sy*d[7];
        out[1] = cx*d[8] + sx*cy*d[7];
        out[2] = -sx*d[8] + cx*cy*d[7];
    }
};

Frame<double> frame(const double* z) {
    return {std::cos(z[7]), std::sin(z[7]), std::cos(z[8]),
            std::sin(z[8]), std::cos(z[9]), std::sin(z[9])};
}

// Implicit surface F(x,t) = sum |y_i / a_i|^p_i = 1.
// Compute F and its partial derivatives at fixed world position.
double level(const double* point, const double* z, double* grad) {
    const auto q = frame(z);
    Vec y, eta;
    q.rotate(point[0]-z[4], point[1]-z[5], point[2]-z[6], y.data());
    double sum = 0.;
    for (int k = 0; k < 3; ++k) {
        const double power = z[10+k];
        if (!(power > 1.)) throw std::domain_error("superellipsoid powers must exceed one");
        const double lr = y[k] == 0. ? 0. : log(abs(y[k])) - z[k];
        const double w = y[k] == 0. ? 0. : exp(power * lr);
        sum += w;
        grad[k] = -power * w;
        grad[k+10] = w * lr;
        eta[k] = y[k] == 0. ? 0. : power * w / y[k];
    }
    const double a = q.cx*eta[1] - q.sx*eta[2];
    const double b = q.sx*eta[1] + q.cx*eta[2];
    const double c = q.cy*eta[0] + q.sy*b;
    grad[3] = 0.;
    grad[4] = -q.cz*c + q.sz*a;
    grad[5] = -q.sz*c - q.cz*a;
    grad[6] = q.sy*eta[0] - q.cy*b;

    const double rx = eta[1]*y[2] - eta[2]*y[1];
    const double ry = eta[2]*y[0] - eta[0]*y[2];
    const double rz = eta[0]*y[1] - eta[1]*y[0];
    grad[7] = -q.sy*rx + q.cy*(q.sx*ry + q.cx*rz);
    grad[8] = q.cx*ry - q.sx*rz;
    grad[9] = rx;
    return sum;
}

void invert(const double* point, const double* coeff, int spans,
            double start, double dt, double& t, double* pred) {
    if (!std::isfinite(t) || !std::isfinite(point[0]) ||
        !std::isfinite(point[1]) || !std::isfinite(point[2])) {
        throw std::invalid_argument("positions and initial radii must be finite");
    }
    // At the core center there is no positive-radius root. Evaluate the
    // finite limit directly, using a finite sentinel for spline clipping.
    if (point[0] == coeff[16] && point[1] == coeff[20] && point[2] == coeff[24]) {
        t = start - 50.;
        pred[0] = exp(coeff[12] + .035);
        std::fill_n(pred + 1, fields, 0.);
        pred[4] = 1.;
        return;
    }

    double lo = start - 750., hi = start + spans * dt + 750.;
    t = max(lo, min(hi, t));
    for (int iter = 0; iter < 80; ++iter) {
        const Shell shell(coeff, spans, dt, (t - start) / dt);
        double grad[fields];
        const double f = level(point, shell.z, grad);
        double speed = 0.;
        for (int k = 0; k < fields; ++k) speed -= grad[k] * shell.d[k];
        if (abs(f - 1) < 2.e-12) {
            if (!(speed > 0.) || !std::isfinite(speed))
                throw std::domain_error("non-positive or invalid outward speed");
            pred[0] = exp(shell.z[3]);
            for (int k = 0; k < fields; ++k)
                pred[k+1] = k == 3 ? 1. : shell.d[3] * grad[k] / speed;
            return;
        }
        // Safeguarded Newton step for log F, with a bisection fallback.
        if (f > 1.) lo = t;
        else hi = t;
        const double next = speed > 0. && f > 0. ? t + log(f)*f/speed : lo;
        t = iter < 14 && lo < next && next < hi ? next : (lo + hi) / 2.;
    }
    throw std::runtime_error("failed to invert the nested superellipsoid radius");
}

// The SQP search only needs local minima of -F_t. On F=1 the barycentric
// weights w_i = |y_i / a_i|^p_i form a simplex, one copy per octant.
struct Speed {
    Shell shell;
    Vec center, omega, ratio;

    Speed(const double* coeff, int spans, double dt, double s) : shell(coeff, spans, dt, s) {
        const auto q = frame(shell.z);
        q.rotate(shell.d[4], shell.d[5], shell.d[6], center.data());
        q.angular_velocity(shell.d, omega.data());
        for (int k = 0; k < 3; ++k) {
            center[k] *= exp(-shell.z[k]);
            ratio[k] = exp(shell.z[(k+2)%3] - shell.z[(k+1)%3]);
        }
    }

    std::array<double, 8> values(const Vec& w) const {
        double dilation = 0.;
        Vec y, g, translation, rotation;
        for (int k = 0; k < 3; ++k) {
            const double p = shell.z[10+k];
            const double lw = w[k] > 0. ? log(w[k]) : 0.;
            y[k] = w[k] > 0. ? exp(lw / p) : 0.;
            g[k] = w[k] > 0. ? p * w[k] / y[k] : 0.;
            dilation += w[k] * (p*shell.d[k] - shell.d[10+k]*lw/p);
            translation[k] = center[k] * g[k];
        }
        for (int k = 0; k < 3; ++k) {
            const int i = (k+1)%3, j = (k+2)%3;
            rotation[k] = -omega[k] * (ratio[k]*g[i]*y[j] - g[j]*y[i]/ratio[k]);
        }
        std::array<double, 8> result;
        for (int oct = 0; oct < 8; ++oct) {
            const int x = oct & 1 ? -1 : 1, ysign = oct & 2 ? -1 : 1, z = oct & 4 ? -1 : 1;
            result[oct] = dilation + x*translation[0] + ysign*translation[1] + z*translation[2]
                        + ysign*z*rotation[0] + z*x*rotation[1] + x*ysign*rotation[2];
        }
        return result;
    }
};

struct Minimum {
    double speed = std::numeric_limits<double>::infinity();
    double s = 0.;
    Vec weights{};

    void consider(double candidate, double position, const Vec& w) {
        if (candidate < speed) {
            speed = candidate;
            s = position;
            weights = w;
        }
    }

    void refine(int oct, const double* coeff, int spans, double dt, double step, double delta) {
        for (int iter = 0; iter < 13; ++iter) {
            const double initial = s;
            for (double position : {initial - step, initial + step}) {
                if (position >= 0 && position <= spans) {
                    const Speed trial(coeff, spans, dt, position);
                    consider(trial.values(weights)[oct], position, weights);
                }
            }
            const Speed trial(coeff, spans, dt, s);
            for (int k = 0; k < 3; ++k) {
                const Vec base = weights;
                for (double shift : {-delta, delta}) {
                    Vec w = base;
                    const double r = max(0., std::sqrt(w[k]) + shift);
                    w[k] = r*r;
                    const double norm = w[0] + w[1] + w[2];
                    if (norm == 0.) continue;
                    for (double& x : w) x /= norm;
                    consider(trial.values(w)[oct], s, w);
                }
            }
            step *= .64;
            delta *= .64;
        }
    }
};

// Interval enclosures for the same speed are used for acceptance. The
// floating-point bounds are padded, not directed-rounding interval arithmetic.
struct Range {
    double lo, hi;
    double middle() const { return (lo + hi) * .5; }
    double radius() const { return (hi - lo) * .5; }
    double magnitude() const { return abs(lo) + abs(hi); }
};

Range operator+(Range a, Range b) { return {a.lo+b.lo, a.hi+b.hi}; }
Range operator-(Range a) { return {-a.hi, -a.lo}; }
Range operator*(Range a, Range b) {
    const auto endpoints = std::minmax({a.lo*b.lo, a.lo*b.hi, a.hi*b.lo, a.hi*b.hi});
    return {endpoints.first, endpoints.second};
}

Range exponential(Range a) { return {exp(a.lo), exp(a.hi)}; }
Range trig(Range a, bool sine) {
    const double mid = sine ? std::sin(a.middle()) : std::cos(a.middle());
    const double width = a.radius() + 2.e-12;
    return {max(-1., mid-width), min(1., mid+width)};
}

Range envelope(const double* c, double l, double r, double dt, Range& derivative) {
    // The extrema of the Bernstein coefficients enclose the polynomial
    // over the entire subinterval. The derivative has degree two.
    const double f = value(c, l), g = value(c, r), s = (r-l)/3.;
    const double h = slope(c, l), k = slope(c, r);
    const double mid = c[1] + c[2]*(l+r) + 3*c[3]*l*r;
    const double pad = 2.e-12 * (1 + abs(c[0]) + abs(c[1]) + abs(c[2]) + abs(c[3]));
    const double dpad = 2.e-12 * (1 + (abs(c[1]) + 2*abs(c[2]) + 3*abs(c[3])) / dt);
    derivative = {min({h, k, mid}) / dt - dpad, max({h, k, mid}) / dt + dpad};
    return {min({f, g, f+h*s, g-k*s}) - pad, max({f, g, f+h*s, g-k*s}) + pad};
}

double power(double w, double p) {
    if (w == 0.) return p == 0. ? 1. : 0.;
    return w == 1. ? 1. : exp(log(w)*p);
}

double entropy(double w) { return w == 0. ? 0. : -w*log(w); }

struct Triangle { Vec a, b, c; };
Vec midpoint(Vec a, Vec b) {
    return {(a[0]+b[0])*.5, (a[1]+b[1])*.5, (a[2]+b[2])*.5};
}

struct Envelope {
    Range center[3], omega[3], ratio[3], powers[3], dilation[3], dlogp[3];
    double scale;

    void setup(const double* coeff, double dt, double l, double r) {
        Range z[fields], d[fields];
        for (int k = 0; k < fields; ++k)
            z[k] = envelope(coeff + k*4, l, r, dt, d[k]);
        const Frame<Range> q{trig(z[7], false), trig(z[7], true), trig(z[8], false),
                             trig(z[8], true), trig(z[9], false), trig(z[9], true)};
        q.rotate(d[4], d[5], d[6], center);
        q.angular_velocity(d, omega);
        scale = 1.;
        for (int k = 0; k < 3; ++k) {
            // Subtract the log-axis polynomials before bounding. This preserves
            // cancellation when two equal axes rotate about the remaining one.
            const int i = (k+1)%3, j = (k+2)%3;
            double c[4];
            for (int a = 0; a < 4; ++a) c[a] = coeff[4*j+a] - coeff[4*i+a];
            Range unused;
            ratio[k] = exponential(envelope(c, l, r, dt, unused));
            center[k] = center[k] * exponential(-z[k]);
            powers[k] = z[10+k];
            dilation[k] = powers[k] * d[k];
            dlogp[k] = d[10+k] * Range{1./powers[k].hi, 1./powers[k].lo};
            scale += dilation[k].magnitude() + dlogp[k].magnitude();
            scale += powers[k].hi * center[k].magnitude()
                   + omega[k].magnitude() * (z[10+i].hi*ratio[k].hi + z[10+j].hi/ratio[k].lo);
        }
    }

    double lower_bound(const Triangle& tri) const {
        Range y[3], g[3], common[3], norm_g[3], norm_y[3];
        Vec center_mid, rotation_mid, dilation_at{};
        double shape = 0., width = 0.;
        for (int i = 0; i < 3; ++i) {
            const double l = min({tri.a[i], tri.b[i], tri.c[i]});
            const double h = max({tri.a[i], tri.b[i], tri.c[i]});
            const double a = powers[i].lo, b = powers[i].hi;
            if (a <= 1.) return -std::numeric_limits<double>::infinity();
            dilation_at[0] += dilation[i].lo * tri.a[i];
            dilation_at[1] += dilation[i].lo * tri.b[i];
            dilation_at[2] += dilation[i].lo * tri.c[i];
            // -w log(w) is concave with a maximum at 1/e.
            const Range entropy_range{min(entropy(l), entropy(h)),
                                      entropy(min(h, max(l, 0.36787944117144233)))};
            shape += (dlogp[i] * entropy_range).lo;
            y[i] = {power(l, 1/a), power(h, 1/b)};
            g[i] = {a*power(l, 1-1/b), b*power(h, 1-1/a)};
            const Range motion = center[i] * g[i];
            width += motion.radius();
            center_mid[i] = motion.middle();

            // Factor w^min(1/p,1-1/p) out of y and its gradient.
            common[i] = {power(l, min({.5, 1/a, 1-1/b})), power(h, min(1/b, 1-1/a))};
            norm_g[i] = {a*power(l, max(0., 1-2/b)), b*power(h, max(0., 1-2/a))};
            norm_y[i] = {power(l, max(0., 2/a-1)), power(h, max(0., 2/b-1))};
        }
        for (int k = 0; k < 3; ++k) {
            const int i = (k+1)%3, j = (k+2)%3;
            const double l = ratio[k].lo, h = ratio[k].hi;
            // Intersect the direct and common-factor bounds on each pair.
            const Range factor{norm_g[i].lo*norm_y[j].lo*l - norm_g[j].hi*norm_y[i].hi/l,
                               norm_g[i].hi*norm_y[j].hi*h - norm_g[j].lo*norm_y[i].lo/h};
            const Range pair = factor * common[i] * common[j];
            const Range diff{max(pair.lo, g[i].lo*y[j].lo*l - g[j].hi*y[i].hi/l),
                             min(pair.hi, g[i].hi*y[j].hi*h - g[j].lo*y[i].lo/h)};
            const Range rotation = -omega[k] * diff;
            width += rotation.radius();
            rotation_mid[k] = rotation.middle();
        }
        // Antipodal directions have identical rotation and opposite translation.
        double motion = std::numeric_limits<double>::infinity();
        for (int a : {-1, 1}) {
            for (int b : {-1, 1}) {
                const double rotation = rotation_mid[0]*a*b + rotation_mid[1]*b + rotation_mid[2]*a;
                motion = min(motion, rotation - abs(center_mid[0] + a*center_mid[1] + b*center_mid[2]));
            }
        }
        return *std::min_element(dilation_at.begin(), dilation_at.end())
             + shape + motion - width - 2.e-10*scale;
    }
};

class Subdivision {
    double dt;
    int depth, remaining;
    const double* coeff;
    std::vector<Envelope> cache;
    std::vector<unsigned char> cached;

    bool visit(int level, int index, int angle, const Triangle& w) {
        if (--remaining < 0) return false;
        const int size = 1 << level, id = size + index;
        if (!cached[id]) {
            cache[id].setup(coeff, dt, double(index)/size, double(index+1)/size);
            cached[id] = 1;
        }
        const double bound = cache[id].lower_bound(w);
        if (std::isfinite(bound) && bound >= 1.e-5) return true;
        if (level == depth && angle == depth) return false;
        if (level <= angle) {
            return visit(level+1, 2*index, angle, w) &&
                   visit(level+1, 2*index+1, angle, w);
        }
        const Vec ab = midpoint(w.a,w.b), bc = midpoint(w.b,w.c), ac = midpoint(w.a,w.c);
        return visit(level, index, angle+1, {w.a, ab, ac}) &&
               visit(level, index, angle+1, {ab, w.b, bc}) &&
               visit(level, index, angle+1, {ac, bc, w.c}) &&
               visit(level, index, angle+1, {ab, bc, ac});
    }

public:
    Subdivision(double step, int levels)
        : dt(step), depth(levels), cache(2 << depth), cached(cache.size()) {}

    bool check(const double* piece, int budget) {
        coeff = piece;
        remaining = budget;
        std::fill(cached.begin(), cached.end(), static_cast<unsigned char>(0));
        return visit(0, 0, 0, {{1.,0.,0.}, {0.,1.,0.}, {0.,0.,1.}});
    }
};

}  // namespace

void evaluate(const double* points, std::size_t n, const double* coeff, int spans,
              double start, double dt, double* ts, double* predictions) {
    for (std::size_t i = 0; i < n; ++i) {
        invert(points + 5*i, coeff, spans, start, dt, ts[i], predictions + 14*i);
        for (int k = 0; k < 14; ++k)
            if (!std::isfinite(predictions[14*i + k]))
                throw std::overflow_error("non-finite density or derivative");
    }
}

void normal(const double* rows, const std::int32_t* indices, std::size_t n,
            std::size_t dim, double* output) {
    // Each cubic has four active controls for each of the twelve parameters.
    // Assemble the lower triangle directly without a dense N x dim Jacobian.
    for (std::size_t row = 0; row < n; ++row) {
        const double* a = rows + row*48;
        const std::int32_t* cols = indices + row*48;
        for (int i = 0; i < 48; ++i) {
            if (std::size_t(cols[i]) >= dim || (i && cols[i-1] >= cols[i]))
                throw std::invalid_argument("Jacobian column indices must be in range and strictly increasing");
            double* dst = output + dim*cols[i];
            for (int k = 0; k <= i; ++k) dst[cols[k]] += a[i] * a[k];
        }
    }
    for (std::size_t i = 0; i < dim; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            output[i*dim+j] *= 2.;
            output[j*dim+i] = output[i*dim+j];
        }
    }
}

void certify(const double* coeff, int spans, double dt, int depth, int budget,
             unsigned char* output) {
    Subdivision check(dt, depth);
    for (int k = 0; k < spans; ++k) {
        const double* piece = coeff + std::size_t(k)*stride;
        if (k > 0) {
            for (int j = 0; j < fields; ++j) {
                const double right = value(piece-stride+4*j, 1.);
                if (abs(right-piece[4*j]) > 1.e-10*(1+abs(piece[4*j])))
                    throw std::invalid_argument("discontinuous polynomial pieces");
            }
        }
        output[k] = check.check(piece, budget);
    }
}

std::size_t witness(const double* coeff, int spans, double dt, double limit,
                    int resolution, int divisions, double* output) {
    const int count = spans*resolution + 1;
    std::vector<std::array<Minimum, 8>> best(count);
    std::vector<Vec> grid;
    for (int i = 0; i <= divisions; ++i) {
        for (int j = 0; j <= divisions-i; ++j) {
            const double x = i, y = j, z = divisions-i-j;
            const double norm = x*x + y*y + z*z;
            grid.push_back({x*x/norm, y*y/norm, z*z/norm});
        }
    }
    for (int i = 0; i < count; ++i) {
        const double s = double(i)/resolution;
        const Speed surface(coeff, spans, dt, s);
        for (const Vec& w : grid) {
            const auto speed = surface.values(w);
            for (int oct = 0; oct < 8; ++oct) best[i][oct].consider(speed[oct], s, w);
        }
    }

    std::size_t num = 0;
    for (int i = 0; i < count; ++i) {
        for (int oct = 0; oct < 8; ++oct) {
            auto record = best[i][oct];
            if (record.speed > limit+.29 ||
                (i > 0 && record.speed >= best[i-1][oct].speed) ||
                (i+1 < count && record.speed > best[i+1][oct].speed)) continue;
            record.refine(oct, coeff, spans, dt, 1./resolution, 1.35/divisions);
            if (record.speed > limit) continue;
            output[0] = record.s;
            output[1] = record.speed;
            for (int j = 0; j < 3; ++j) {
                output[2+j] = record.weights[j];
                output[5+j] = oct & (1 << j) ? -1. : 1.;
            }
            ++num;
            output += 8;
        }
    }
    return num;
}

}  // namespace decomposition
}  // namespace gal3d
