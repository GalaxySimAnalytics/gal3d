#pragma once

#include <cstddef>
#include <cstdint>

namespace gal3d {
namespace decomposition {

// Each span stores ascending cubic coefficients in the order
// log(a,b,c), log(rho), center XYZ, rotation ZYX, powers XYZ.
void evaluate(const double* points, std::size_t n, const double* coeff, int spans,
              double start, double dt, double* ts, double* predictions);
void normal(const double* rows, const std::int32_t* indices, std::size_t n,
            std::size_t dim, double* output);
void certify(const double* coeff, int spans, double dt, int depth, int budget,
             unsigned char* output);
std::size_t witness(const double* coeff, int spans, double dt, double limit,
                    int resolution, int divisions, double* output);

}  // namespace decomposition
}  // namespace gal3d
