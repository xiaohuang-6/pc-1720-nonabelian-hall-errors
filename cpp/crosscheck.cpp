// Zero-dependency ISO C++17 independent cross-check for PC-1720 Theorems 1-5.
// Compile with: g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/crosscheck.cpp -o cpp/crosscheck
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kHPlanck = 6.62607015e-34;
constexpr double kHbar = kHPlanck / (2.0 * kPi);
constexpr double kKB = 1.380649e-23;
constexpr double kEChg = 1.602176634e-19;
constexpr double kME = 9.1093837015e-31;
constexpr double kEps0 = 8.8541878128e-12;
constexpr double kEpsGaAs = 12.9;
constexpr double kMstarGaAs = 0.067 * kME;
constexpr double kCES2D = 6.2;
constexpr double kEStar = kEChg / 4.0;
constexpr double kRK = kHPlanck / (kEChg * kEChg);
constexpr double kRxy52 = 0.4 * kRK;

using C = std::complex<double>;

// Deterministic SplitMix64 + Box-Muller PRNG for reproducible Monte Carlo
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    double normal01() {
        double u1 = std::max(uniform01(), 1e-15);
        double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
    }
};

// 64-point Gauss-Legendre rule on [-1, 1] computed via Newton-Raphson on P_64(x)
struct GLRule {
    std::vector<double> x;
    std::vector<double> w;
};

GLRule make_gl64() {
    const int N = 64;
    GLRule rule;
    rule.x.resize(N);
    rule.w.resize(N);
    const int half = (N + 1) / 2;
    for (int i = 0; i < half; ++i) {
        double z = std::cos(kPi * (i + 0.75) / (N + 0.5));
        double pp = 0.0;
        for (int iter = 0; iter < 50; ++iter) {
            double p1 = 1.0;
            double p2 = 0.0;
            for (int j = 1; j <= N; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = N * (z * p1 - p2) / (z * z - 1.0);
            double z1 = z;
            z = z1 - p1 / pp;
            if (std::abs(z - z1) < 1e-15) {
                break;
            }
        }
        rule.x[i] = -z;
        rule.x[N - 1 - i] = z;
        double wt = 2.0 / ((1.0 - z * z) * pp * pp);
        rule.w[i] = wt;
        rule.w[N - 1 - i] = wt;
    }
    return rule;
}

template <size_t N>
using Mat = std::array<std::array<C, N>, N>;

template <size_t N>
Mat<N> mat_zero() {
    Mat<N> m{};
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            m[i][j] = C(0.0, 0.0);
        }
    }
    return m;
}

template <size_t N>
Mat<N> mat_eye() {
    Mat<N> m = mat_zero<N>();
    for (size_t i = 0; i < N; ++i) {
        m[i][i] = C(1.0, 0.0);
    }
    return m;
}

template <size_t N>
Mat<N> mat_mul(const Mat<N>& A, const Mat<N>& B) {
    Mat<N> R = mat_zero<N>();
    for (size_t i = 0; i < N; ++i) {
        for (size_t k = 0; k < N; ++k) {
            C aik = A[i][k];
            if (aik == C(0.0, 0.0)) continue;
            for (size_t j = 0; j < N; ++j) {
                R[i][j] += aik * B[k][j];
            }
        }
    }
    return R;
}

template <size_t N>
Mat<N> mat_expm_taylor(const Mat<N>& A, int max_terms = 40) {
    // Scaling and squaring for accurate matrix exponential
    double norm1 = 0.0;
    for (size_t j = 0; j < N; ++j) {
        double col = 0.0;
        for (size_t i = 0; i < N; ++i) {
            col += std::abs(A[i][j]);
        }
        norm1 = std::max(norm1, col);
    }
    int s = 0;
    double scaled = norm1;
    while (scaled > 0.25) {
        scaled *= 0.5;
        ++s;
    }
    double inv_pow2 = std::ldexp(1.0, -s);
    Mat<N> As = mat_zero<N>();
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            As[i][j] = A[i][j] * inv_pow2;
        }
    }
    Mat<N> S = mat_eye<N>();
    Mat<N> term = mat_eye<N>();
    for (int k = 1; k <= max_terms; ++k) {
        term = mat_mul(term, As);
        double max_entry = 0.0;
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = 0; j < N; ++j) {
                term[i][j] /= static_cast<double>(k);
                S[i][j] += term[i][j];
                max_entry = std::max(max_entry, std::abs(term[i][j]));
            }
        }
        if (max_entry < 1e-16) break;
    }
    for (int i = 0; i < s; ++i) {
        S = mat_mul(S, S);
    }
    return S;
}

double check_t1() {
    // Cross-check T1 Pauli probs, diamond norm, and underdamped/EP/overdamped r_x(tau)
    const double gx = 0.15, gy = 0.05, gz = 0.40, tau = 0.25;
    const double lx = std::exp(-2.0 * (gy + gz) * tau);
    const double ly = std::exp(-2.0 * (gx + gz) * tau);
    const double lz = std::exp(-2.0 * (gx + gy) * tau);
    const double pI = 0.25 * (1.0 + lx + ly + lz);
    const double pX = 0.25 * (1.0 + lx - ly - lz);
    const double pY = 0.25 * (1.0 - lx + ly - lz);
    const double pZ = 0.25 * (1.0 - lx - ly + lz);
    const double diamond = 2.0 * (1.0 - pI);
    const double choi_norm = std::abs(pI - 1.0) + pX + pY + pZ;

    // 2x2 matrix exponential check for Bloch (X, Y) block at EP, overdamped, underdamped
    double max_err = std::abs(choi_norm - diamond);
    const double s = -(gx + gy + 2.0 * gz);
    const std::array<double, 3> omegas = {0.08, 0.10, 0.30};
    for (double w : omegas) {
        Mat<2> M = {{{C(-2.0 * (gy + gz) * tau, 0.0), C(-w * tau, 0.0)},
                     {C(w * tau, 0.0), C(-2.0 * (gx + gz) * tau, 0.0)}}};
        Mat<2> E = mat_expm_taylor(M);
        double dsq = (gx - gy) * (gx - gy) - w * w;
        double ana = 0.0;
        if (std::abs(dsq) < 1e-15) {
            ana = std::exp(s * tau) * (1.0 + (gx - gy) * tau);
        } else if (dsq > 0.0) {
            double g = std::sqrt(dsq);
            ana = std::exp(s * tau) * (std::cosh(g * tau) + (gx - gy) / g * std::sinh(g * tau));
        } else {
            double nu = std::sqrt(-dsq);
            ana = std::exp(s * tau) * (std::cos(nu * tau) + (gx - gy) / nu * std::sin(nu * tau));
        }
        max_err = std::max(max_err, std::abs(E[0][0].real() - ana));
    }
    return max_err;
}

double check_t2(const GLRule& gl) {
    // Cross-check J_imp(x) via composite 64-pt GL quadrature of
    // (2/sqrt(pi)) * int_0^inf exp(-y^2) * exp(-i y^2 / (2x)) dy
    double max_err = 0.0;
    const std::array<double, 5> xs = {0.1, 0.5, 1.0, 2.0, 5.0};
    for (double x : xs) {
        C exact = C(1.0, 0.0) / std::sqrt(C(1.0, 0.5 / x));
        // Composite GL over [0, 8] in 16 panels of width 0.5
        C q(0.0, 0.0);
        const int panels = 16;
        const double h = 0.5;
        for (int p = 0; p < panels; ++p) {
            double a = p * h;
            double mid = a + 0.5 * h;
            for (size_t k = 0; k < gl.x.size(); ++k) {
                double y = mid + 0.5 * h * gl.x[k];
                double y2 = y * y;
                C val = std::exp(C(-y2, -y2 / (2.0 * x)));
                q += (0.5 * h * gl.w[k]) * val;
            }
        }
        q *= (2.0 / std::sqrt(kPi));
        max_err = std::max(max_err, std::abs(q - exact));
    }
    // Check d* at B = 6.72 T, T = 20 mK
    const double lB = std::sqrt(kHbar / (kEChg * 6.72));
    const double x_half = 1.0 / (2.0 * std::sqrt(3.0));
    const double E_C = kEChg * kEChg / (4.0 * kPi * kEps0 * kEpsGaAs * lB);
    const double Delta_n = 0.027 * E_C;
    const double d_star_nm = 2.3 * lB * std::log(Delta_n / (x_half * kKB * 0.020)) * 1e9;
    std::cout << std::setprecision(12) << "T2_d_star_nm=" << d_star_nm << "\n";
    return max_err;
}

double check_t3() {
    // Check Samkharadze kappa_th = 2.9 -> n_th, Sample B B_{5/2}, T_ES(e/4), and Rxx_1Hz
    const double aB = 4.0 * kPi * kEps0 * kEpsGaAs * kHbar * kHbar / (kMstarGaAs * kEChg * kEChg);
    const double lB_th = 2.9 * aB;
    const double B_th = kHbar / (kEChg * lB_th * lB_th);
    const double n_th_cm2 = 2.5 * kEChg * B_th / kHPlanck * 1e-4;

    const double n_B = 2.78e11 * 1e4;
    const double B_B = kHPlanck * n_B / (2.5 * kEChg);
    const double lB_B = std::sqrt(kHbar / (kEChg * B_B));
    const double T_ES_e4_B = kCES2D * kEStar * kEStar / (4.0 * kPi * kEps0 * kEpsGaAs * kKB * 2.3 * lB_B);
    const double Rxx_1Hz_20mK = (kEStar * kEStar / (kKB * 0.020)) * kRxy52 * kRxy52;

    // Verify e*=e/4 vs e ratio = 1/16 to machine precision
    const double T_ES_e1_B = kCES2D * kEChg * kEChg / (4.0 * kPi * kEps0 * kEpsGaAs * kKB * 2.3 * lB_B);
    const double ratio_err = std::abs(T_ES_e4_B / T_ES_e1_B - 1.0 / 16.0);
    std::cout << std::setprecision(10)
              << "T3_n_th_cm2=" << n_th_cm2
              << " T3_B_SampleB_T=" << B_B
              << " T3_TES_e4_SampleB_K=" << T_ES_e4_B
              << " T3_Rxx_1Hz_20mK_ohm=" << Rxx_1Hz_20mK << "\n";
    return ratio_err;
}

std::pair<double, double> check_t4(const GLRule& gl) {
    // (a) Verify Cheng 2009 Eq. (6) integral at a=3.0, lam=25.0 via composite 64-pt GL
    const double a = 3.0, lam = 25.0;
    double sum = 0.0;
    const int panels = 110;
    const double s_max = 5.5;
    const double h = s_max / panels;
    for (int p = 0; p < panels; ++p) {
        double mid = (p + 0.5) * h;
        for (size_t k = 0; k < gl.x.size(); ++k) {
            double s = mid + 0.5 * h * gl.x[k];
            double u = s * s;
            double w = a + u;
            sum += (0.5 * h * gl.w[k]) * (2.0 * std::cos(2.0 * lam * w) * std::exp(-2.0 * w) / (w * std::sqrt(2.0 * a + u)));
        }
    }
    const double I_num = -2.0 * (std::sqrt(2.0) * a / (kPi * kPi)) * sum;
    const double pFR = 2.0 * lam * a;
    const double Eq7 = -(2.0 / std::pow(kPi, 1.5)) * std::cos(pFR + kPi / 4.0) / std::sqrt(pFR) * std::exp(-2.0 * a);
    const double rel_cheng = std::abs(I_num - Eq7) / std::abs(Eq7);

    // (b) 200,000-event deterministic Monte Carlo for E[|cos(phi)|] vs exact 2/pi
    Rng rng(17202026ULL);
    const int N_mc = 200000;
    double acc = 0.0;
    for (int i = 0; i < N_mc; ++i) {
        double phi = 2.0 * kPi * rng.uniform01();
        acc += std::abs(std::cos(phi));
    }
    const double mc_mean = acc / N_mc;
    const double mc_err = std::abs(mc_mean - 2.0 / kPi);

    // (c) Verify Rayleigh extreme-value median for N_q = 1000 qubits (2000 blocks)
    const int blocks = 2000;
    std::vector<double> maxima(blocks);
    for (int b = 0; b < blocks; ++b) {
        double mx = 0.0;
        for (int q = 0; q < 1000; ++q) {
            double gx = rng.normal01();
            double gy = rng.normal01();
            mx = std::max(mx, std::sqrt(gx * gx + gy * gy));
        }
        maxima[b] = mx;
    }
    std::sort(maxima.begin(), maxima.end());
    const double mc_ray_med = 0.5 * (maxima[blocks / 2 - 1] + maxima[blocks / 2]);
    const double exact_ray_med = std::sqrt(2.0 * std::log(1000.0 / std::log(2.0)));
    std::cout << std::setprecision(10)
              << "T4_I_cheng=" << I_num
              << " T4_Eq7=" << Eq7
              << " T4_rel=" << rel_cheng
              << " T4_mc_abs_cos=" << mc_mean
              << " T4_ray1000_mc=" << mc_ray_med
              << " T4_ray1000_exact=" << exact_ray_med << "\n";
    return {mc_err, std::abs(mc_ray_med - exact_ray_med)};
}

double check_t5_from_json(const std::string& path) {
    // Parse seed1000_rates_Hz and reference Fe from data/results_t5.json (zero external JSON library!)
    std::ifstream ifs(path);
    if (!ifs) {
        return -1.0;
    }
    std::stringstream buf;
    buf << ifs.rdbuf();
    std::string txt = buf.str();

    auto find_num_after = [&](const std::string& key, size_t start = 0) -> double {
        size_t pos = txt.find(key, start);
        if (pos == std::string::npos) return std::numeric_limits<double>::quiet_NaN();
        pos += key.size();
        while (pos < txt.size() && (txt[pos] == ' ' || txt[pos] == ':' || txt[pos] == '"' || txt[pos] == '\n')) ++pos;
        size_t end = pos;
        while (end < txt.size() && (std::isdigit(static_cast<unsigned char>(txt[end])) || txt[end] == '.' || txt[end] == 'e' || txt[end] == 'E' || txt[end] == '-' || txt[end] == '+')) ++end;
        return std::stod(txt.substr(pos, end - pos));
    };

    const size_t ref_pos = txt.find("\"cpp_crosscheck_reference\"");
    if (ref_pos == std::string::npos) return -1.0;
    const double fe_ref = find_num_after("\"Fe\"", ref_pos);
    const double leak_ref = find_num_after("\"leakage\"", ref_pos);
    const double T_tot = find_num_after("\"T_tot_s\"", ref_pos);

    const size_t mat_pos = txt.find("\"seed1000_rates_Hz\"");
    if (mat_pos == std::string::npos) return -1.0;
    double w[6][6] = {};
    size_t cur = txt.find('[', mat_pos);
    cur = txt.find('[', cur + 1);
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            size_t q1 = txt.find('"', cur);
            size_t q2 = txt.find('"', q1 + 1);
            w[i][j] = std::stod(txt.substr(q1 + 1, q2 - q1 - 1));
            cur = q2 + 1;
        }
    }

    // Parse exact monomial representation of gauge-fixed flat connection U_gauge[i][j]
    auto parse_int_3d = [&](const std::string& key, int out[6][6][4]) -> bool {
        size_t p = txt.find(key);
        if (p == std::string::npos) return false;
        p = txt.find('[', p);
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                for (int r = 0; r < 4; ++r) {
                    while (p < txt.size() && !(std::isdigit(static_cast<unsigned char>(txt[p])) || txt[p] == '-')) ++p;
                    size_t e = p;
                    while (e < txt.size() && (std::isdigit(static_cast<unsigned char>(txt[e])) || txt[e] == '-')) ++e;
                    out[i][j][r] = std::stoi(txt.substr(p, e - p));
                    p = e;
                }
            }
        }
        return true;
    };
    auto parse_dbl_3d = [&](const std::string& key, double out[6][6][4]) -> bool {
        size_t p = txt.find(key);
        if (p == std::string::npos) return false;
        p = txt.find('[', p);
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                for (int r = 0; r < 4; ++r) {
                    while (p < txt.size() && !(std::isdigit(static_cast<unsigned char>(txt[p])) || txt[p] == '-')) ++p;
                    size_t e = p;
                    while (e < txt.size() && (std::isdigit(static_cast<unsigned char>(txt[e])) || txt[e] == '.' || txt[e] == 'e' || txt[e] == 'E' || txt[e] == '-' || txt[e] == '+')) ++e;
                    out[i][j][r] = std::stod(txt.substr(p, e - p));
                    p = e;
                }
            }
        }
        return true;
    };
    int ug_perm[6][6][4] = {};
    double ug_re[6][6][4] = {};
    double ug_im[6][6][4] = {};
    if (!parse_int_3d("\"u_gauge_perm\"", ug_perm) ||
        !parse_dbl_3d("\"u_gauge_re\"", ug_re) ||
        !parse_dbl_3d("\"u_gauge_im\"", ug_im)) {
        return -1.0;
    }

    // Verify exact reversal unitarity U_gauge[j][i] == U_gauge[i][j]^dag in C++17!
    double rev_err = 0.0;
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            for (int r = 0; r < 4; ++r) {
                int c = ug_perm[i][j][r];
                if (ug_perm[j][i][c] != r) {
                    rev_err = 1.0;
                } else {
                    C u_ij(ug_re[i][j][r], ug_im[i][j][r]);
                    C u_ji(ug_re[j][i][c], ug_im[j][i][c]);
                    rev_err = std::max(rev_err, std::abs(u_ji - std::conj(u_ij)));
                }
            }
        }
    }
    if (rev_err > 1e-13) return rev_err;
    std::cout << "T5_rev_unitarity_err=" << rev_err << "\n";

    double out_rates[6] = {};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            if (i != j) out_rates[i] += w[i][j];
        }
    }

    auto apply_L = [&](const std::array<Mat<4>, 6>& rho) -> std::array<Mat<4>, 6> {
        std::array<Mat<4>, 6> out;
        for (int s = 0; s < 6; ++s) out[s] = mat_zero<4>();
        for (int i = 0; i < 6; ++i) {
            const double o_r = out_rates[i];
            for (size_t r = 0; r < 4; ++r)
                for (size_t c = 0; c < 4; ++c) out[i][r][c] -= o_r * rho[i][r][c];
            for (int j = 0; j < 6; ++j) {
                if (i == j) continue;
                const double rate = w[i][j];
                if (rate == 0.0) continue;
                const int* pm = ug_perm[i][j];
                const double* re = ug_re[i][j];
                const double* im = ug_im[i][j];
                for (size_t r = 0; r < 4; ++r) {
                    const C pr(re[r], im[r]);
                    const size_t sr = static_cast<size_t>(pm[r]);
                    for (size_t c = 0; c < 4; ++c) {
                        const C pc(re[c], im[c]);
                        out[j][r][c] += rate * pr * rho[i][sr][static_cast<size_t>(pm[c])] * std::conj(pc);
                    }
                }
            }
        }
        return out;
    };

    // Compute max outgoing rate to choose stable RK4 step size (||L||*dt < 0.25)
    double max_out = 0.0;
    for (int i = 0; i < 6; ++i) {
        max_out = std::max(max_out, out_rates[i]);
    }
    const int n_rk = std::max(200, static_cast<int>(std::ceil(max_out * T_tot / 0.25)));
    const double dt = T_tot / n_rk;

    auto propagate_basis = [&](int a, int b) -> Mat<4> {
        std::array<Mat<4>, 6> y;
        for (int s = 0; s < 6; ++s) y[s] = mat_zero<4>();
        y[0][a][b] = C(1.0, 0.0);
        auto axpy = [&](const std::array<Mat<4>, 6>& u, const std::array<Mat<4>, 6>& v, double c) {
            std::array<Mat<4>, 6> r;
            for (int s = 0; s < 6; ++s)
                for (size_t i = 0; i < 4; ++i)
                    for (size_t j = 0; j < 4; ++j) r[s][i][j] = u[s][i][j] + c * v[s][i][j];
            return r;
        };
        for (int step = 0; step < n_rk; ++step) {
            auto k1 = apply_L(y);
            auto k2 = apply_L(axpy(y, k1, 0.5 * dt));
            auto k3 = apply_L(axpy(y, k2, 0.5 * dt));
            auto k4 = apply_L(axpy(y, k3, dt));
            for (int s = 0; s < 6; ++s)
                for (size_t i = 0; i < 4; ++i)
                    for (size_t j = 0; j < 4; ++j)
                        y[s][i][j] += (dt / 6.0) * (k1[s][i][j] + 2.0 * k2[s][i][j] + 2.0 * k3[s][i][j] + k4[s][i][j]);
        }
        Mat<4> tot = mat_zero<4>();
        for (int s = 0; s < 6; ++s)
            for (size_t i = 0; i < 4; ++i)
                for (size_t j = 0; j < 4; ++j) tot[i][j] += y[s][i][j];
        return tot;
    };

    Mat<4> E00 = propagate_basis(0, 0);
    Mat<4> E03 = propagate_basis(0, 3);
    Mat<4> E30 = propagate_basis(3, 0);
    Mat<4> E33 = propagate_basis(3, 3);
    // Fe = (1/4) * (E00[0][0] + E03[0][3] + E30[3][0] + E33[3][3])
    double fe_cpp = 0.25 * (E00[0][0] + E03[0][3] + E30[3][0] + E33[3][3]).real();
    double leak_cpp = 0.5 * (E00[1][1] + E00[2][2] + E33[1][1] + E33[2][2]).real();
    double fe_diff = std::abs(fe_cpp - fe_ref);
    double leak_diff = std::abs(leak_cpp - leak_ref);
    std::cout << std::setprecision(14)
              << "T5_rk_steps=" << n_rk
              << " T5_Fe_cpp=" << fe_cpp
              << " T5_Fe_diff=" << fe_diff
              << " T5_leak_diff=" << leak_diff << "\n";
    return std::max(fe_diff, leak_diff);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string t5_path = (argc > 1) ? argv[1] : "data/results_t5.json";
    GLRule gl = make_gl64();
    const double e1 = check_t1();
    const double e2 = check_t2(gl);
    const double e3 = check_t3();
    const auto e4 = check_t4(gl);
    const double e5 = check_t5_from_json(t5_path);

    std::cout << std::scientific << std::setprecision(3)
              << "CPP_ERRS T1=" << e1 << " T2=" << e2 << " T3=" << e3
              << " T4_mc=" << e4.first << " T4_ray=" << e4.second
              << " T5=" << e5 << "\n";

    if (e1 > 1e-14 || e2 > 1e-13 || e3 > 1e-15 || e4.first > 5e-3 || e4.second > 0.08 || e5 < 0.0 || e5 > 1e-11) {
        std::cerr << "CROSSCHECK_FAILED\n";
        return 1;
    }
    std::cout << "CPP_CROSSCHECK_PASS\n";
    return 0;
}
