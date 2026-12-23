"""Symbolic verification of the algebra behind the comparison and barrier proofs.

Each check builds both sides of an identity with SymPy and reports the residual
before and after simplification. Section, lemma and equation numbers are those of
Li (2026).
"""

from typing import NamedTuple

import sympy as sp


class CheckResult(NamedTuple):
    """Outcome of one identity check."""

    group: str
    name: str
    reference: str
    residual: str
    simplified: str
    passed: bool


def _simplify(expression: sp.Expr) -> sp.Expr:
    """Cancel an expression containing powers and exponentials of positive symbols."""
    reduced = sp.powsimp(sp.expand(sp.powsimp(sp.expand(expression), force=False)))
    if reduced != 0:
        reduced = sp.simplify(sp.factor_terms(reduced))
    return reduced


def _identity(group: str, name: str, reference: str, lhs: sp.Expr, rhs: sp.Expr) -> CheckResult:
    """Check lhs - rhs == 0."""
    residual = lhs - rhs
    reduced = _simplify(residual)
    return CheckResult(group, name, reference, str(residual), str(reduced), reduced == 0)


def _claim(group: str, name: str, reference: str, statement: str, holds: bool) -> CheckResult:
    """Record a sign or ordering claim established by the caller."""
    return CheckResult(group, name, reference, statement, str(holds), holds)


def check_homogeneity_chain() -> list[CheckResult]:
    """Derivatives of Phi = y^gamma e^{gamma w(x/y,t)}/gamma, eqs. (3.7)-(3.9)."""
    x, y, z, t = sp.symbols("x y z t", positive=True)
    gamma = sp.symbols("gamma", nonzero=True)
    w = sp.Function("w")
    value = y**gamma * sp.exp(gamma * w(x / y, t)) / gamma

    def at_ratio(expression: sp.Expr) -> sp.Expr:
        return expression.subs(x, z * y).doit()

    v = w(z, t).diff(z)
    common = sp.exp(gamma * w(z, t))
    targets = (
        ("Phi_x", "(3.7)", value.diff(x), y ** (gamma - 1) * common * v),
        ("Phi_y", "(3.8)", value.diff(y), y ** (gamma - 1) * common * (1 - z * v)),
        (
            "Phi_yy",
            "(3.9)",
            value.diff(y, 2),
            y ** (gamma - 2)
            * common
            * ((gamma - 1) * (1 - 2 * z * v) + z**2 * v.diff(z) + gamma * z**2 * v**2),
        ),
    )
    return [
        _identity("homogeneity", name, ref, at_ratio(derivative), target)
        for name, ref, derivative, target in targets
    ]


def _level_operator(w: sp.Expr, z: sp.Symbol, gamma: sp.Expr, sigma: sp.Symbol, m: sp.Symbol) -> sp.Expr:
    """L0^gamma w, eq. (3.13), with m = alpha - r."""
    return (
        sigma**2 * z**2 * w.diff(z, 2) / 2
        - (m - (1 - gamma) * sigma**2) * z * w.diff(z)
        + gamma * sigma**2 * z**2 * w.diff(z) ** 2 / 2
    )


def _marginal_operator(
    v: sp.Expr, z: sp.Symbol, gamma: sp.Expr, sigma: sp.Symbol, m: sp.Expr
) -> sp.Expr:
    """L1^gamma v, eq. (3.17), with m = alpha - r."""
    return (
        sigma**2 * z**2 * v.diff(z, 2) / 2
        - (m - (2 - gamma) * sigma**2) * z * v.diff(z)
        - (m - (1 - gamma) * sigma**2) * v
        + gamma * sigma**2 * (z**2 * v * v.diff(z) + z * v**2)
    )


def check_level_marginal_identity() -> list[CheckResult]:
    """d/dz(-w_t - L0 w + C0) = -v_t - L1 v + C1 in the no-trade region (Section 3.2)."""
    z, t = sp.symbols("z t")
    sigma, g_t = sp.symbols("sigma g", positive=True)
    gamma, m, alpha, beta = sp.symbols("gamma m alpha beta")
    w = sp.Function("w")(z, t)
    v = w.diff(z)
    # A positive stand-in for v = w_z keeps powers of v combinable.
    q = sp.Function("q", positive=True)(z, t)
    a = gamma / (1 - gamma)

    power_consumption = (
        beta / gamma
        - alpha
        - (gamma - 1) * sigma**2 / 2
        - (1 - gamma) / gamma * sp.exp(-a * w) * v ** (-a)
    )
    power_level = -w.diff(t) - _level_operator(w, z, gamma, sigma, m) + power_consumption
    power_lhs = power_level.diff(z).subs(v, q).doit()
    power_rhs = (
        -q.diff(t)
        - _marginal_operator(q, z, gamma, sigma, m)
        + sp.exp(-a * w) * q ** (-1 / (1 - gamma)) * (q**2 + q.diff(z))
    )

    # g(t) does not depend on z, so it enters the differentiation as a constant.
    log_consumption = -alpha + sigma**2 / 2 + (w + sp.log(g_t * v) + 1) / g_t
    log_level = -w.diff(t) - _level_operator(w, z, sp.Integer(0), sigma, m) + log_consumption
    log_lhs = log_level.diff(z).subs(v, q).doit()
    log_rhs = (
        -q.diff(t)
        - _marginal_operator(q, z, sp.Integer(0), sigma, m)
        + (q + q.diff(z) / q) / g_t
    )
    return [
        _identity("level_marginal", "power utility", "(3.13)-(3.18)", power_lhs, power_rhs),
        _identity("level_marginal", "logarithmic utility", "(3.13)-(3.18), R=1", log_lhs, log_rhs),
    ]


def check_coupling_decomposition() -> list[CheckResult]:
    """C1(w1,q1) - C1(w2,q2) in divergence form, eqs. (5.5)-(5.6)."""
    z = sp.symbols("z")
    a = sp.symbols("a", nonzero=True)
    p = 1 + a
    q1 = sp.Function("q1", positive=True)(z)
    q2 = sp.Function("q2", positive=True)(z)
    w1, w2 = sp.Function("w1")(z), sp.Function("w2")(z)
    u = q1 - q2
    # B_H = int_0^1 (q_xi*)^{-p} dxi in closed form, verified below.
    b_h_u = (q2 ** (-a) - q1 ** (-a)) / a

    def coupling(w: sp.Expr, q: sp.Expr) -> sp.Expr:
        return sp.exp(-a * w) * q ** (-p) * (q**2 + q.diff(z))

    h1 = q1 ** (-p) * (q1**2 + q1.diff(z))
    h2 = q2 ** (-p) * (q2**2 + q2.diff(z))
    remainder = (sp.exp(-a * w1) - sp.exp(-a * w2)) * h1
    flux = sp.exp(-a * w2) * b_h_u
    flux_derivative = flux.diff(z).subs(w2.diff(z), q2)

    xi, start, end = sp.symbols("xi start end", positive=True)
    path = (1 - xi) * end + xi * start
    # Fundamental theorem of calculus: d/dxi (q_xi*)^{-a} = -a (q_xi*)^{-p} (q1 - q2).
    derivative_check = _identity(
        "coupling",
        "d/dxi (q_xi*)^(-a) integrand of B_H",
        "Section 5",
        sp.diff(path ** (-a), xi),
        -a * path ** (-p) * (start - end),
    )
    endpoint_check = _identity(
        "coupling",
        "a B_H u = q2^(-a) - q1^(-a)",
        "Section 5",
        -(path.subs(xi, 1) ** (-a) - path.subs(xi, 0) ** (-a)),
        end ** (-a) - start ** (-a),
    )

    log_limit = sp.limit((end ** (-a) - start ** (-a)) / a, a, 0)
    limit_check = _identity(
        "coupling",
        "a=0 limit B_H u = log q1 - log q2",
        "Section 5",
        sp.expand_log(log_limit, force=True),
        sp.log(start) - sp.log(end),
    )
    log_derivative = _identity(
        "coupling",
        "a=0 derivative (B_H u)_z = q1_z/q1 - q2_z/q2",
        "Section 5",
        (sp.log(q1) - sp.log(q2)).diff(z),
        q1 ** (-1) * q1.diff(z) - q2 ** (-1) * q2.diff(z),
    )
    return [
        derivative_check,
        endpoint_check,
        limit_check,
        log_derivative,
        _identity(
            "coupling",
            "(B_H u)_z = q1^(-p) q1_z - q2^(-p) q2_z",
            "Section 5",
            b_h_u.diff(z),
            q1 ** (-p) * q1.diff(z) - q2 ** (-p) * q2.diff(z),
        ),
        _identity(
            "coupling",
            "C1 difference = e^(-a w2)(H1 - H2) + remainder",
            "(5.5)",
            coupling(w1, q1) - coupling(w2, q2),
            sp.exp(-a * w2) * (h1 - h2) + remainder,
        ),
        _identity(
            "coupling",
            "e^(-a w2)(H1 - H2) = d/dz(e^(-a w2) B_H u) + e^(-a w2) q1^(-a) u",
            "(5.6)",
            sp.exp(-a * w2) * (h1 - h2),
            flux_derivative + sp.exp(-a * w2) * q1 ** (-a) * u,
        ),
    ]


def check_remainder_sign() -> list[CheckResult]:
    """sgn R = sgn gamma given w1 >= w2 and Q(q1) <= 0 (Lemma 5.2)."""
    delta, deficit = sp.symbols("delta deficit", nonnegative=True)
    q1, magnitude = sp.symbols("q1 magnitude", positive=True)
    w2, a_sign = sp.symbols("w2"), sp.symbols("k", positive=True)
    results = []
    # gamma < 0 gives a = gamma/(1-gamma) in (-1, 0); 0 < gamma < 1 gives a > 0.
    for case, a, gamma_case in (
        ("gamma<0", -a_sign / (1 + a_sign), -a_sign),
        ("0<gamma<1", a_sign, a_sign / (1 + a_sign)),
    ):
        expected_a = _identity(
            "remainder_sign",
            f"{case}: a = gamma/(1-gamma)",
            "Section 5",
            gamma_case / (1 - gamma_case),
            a,
        )
        # e^{-a w1} - e^{-a w2} with w1 = w2 + delta factorizes into e^{-a w2} * bracket.
        factorization = _identity(
            "remainder_sign",
            f"{case}: level factorization",
            "Lemma 5.2",
            sp.exp(-a * (w2 + delta)) - sp.exp(-a * w2),
            sp.exp(-a * w2) * (sp.exp(-a * delta) - 1),
        )
        bracket = sp.exp(-a * delta) - 1
        slope = sp.simplify(sp.diff(bracket, delta))
        bracket_nonnegative = bracket.subs(delta, 0) == 0 and bool(slope.is_positive)
        bracket_nonpositive = bracket.subs(delta, 0) == 0 and bool(slope.is_negative)
        remainder = sp.exp(-a * w2) * bracket * q1 ** (-(1 + a)) * (-deficit * magnitude)
        positive_factor = sp.exp(-a * w2) * q1 ** (-(1 + a)) * deficit * magnitude
        product = _identity(
            "remainder_sign",
            f"{case}: R = -(positive factor) * bracket",
            "Lemma 5.2",
            remainder,
            -positive_factor * bracket,
        )
        if case == "gamma<0":
            sign_holds = bracket_nonnegative
            statement = "bracket >= 0 for delta >= 0, hence R <= 0"
        else:
            sign_holds = bracket_nonpositive
            statement = "bracket <= 0 for delta >= 0, hence R >= 0"
        results += [
            expected_a,
            factorization,
            product,
            _claim("remainder_sign", f"{case}: sgn R = sgn gamma", "Lemma 5.2", statement, sign_holds),
        ]
    return results


def check_barrier_identities() -> list[CheckResult]:
    """Action of P0 = d/ds - L1^gamma on h_j = 1/(z+j), eq. (B.2), and its uses."""
    z, s = sp.symbols("z s")
    risk, sigma, m = sp.symbols("R sigma m", positive=True)
    d = m - risk * sigma**2
    gamma = 1 - risk
    j_path = sp.Function("j")(s)

    def p0(function: sp.Expr) -> sp.Expr:
        return function.diff(s) - _marginal_operator(function, z, gamma, sigma, m)

    def residual(j: sp.Expr) -> sp.Expr:
        h = 1 / (z + j)
        return (m * j - j.diff(s)) * h**2 - risk * sigma**2 * j**2 * h**3

    h_j = 1 / (z + j_path)
    exp_d, exp_m = sp.exp(d * s), sp.exp(m * s)
    h_d, h_m = 1 / (z + exp_d), 1 / (z + exp_m)
    identities = [
        _identity(
            "barrier",
            "P0(h_j) = (m j - j') h_j^2 - R sigma^2 j^2 h_j^3",
            "(B.2)",
            sp.together(p0(h_j)),
            sp.together(residual(j_path)),
        ),
        _identity(
            "barrier",
            "P0(h_exp(ds)) = R sigma^2 e^(ds) z h^3",
            "Appendix B.2",
            sp.together(p0(h_d)),
            risk * sigma**2 * exp_d * z * h_d**3,
        ),
        _identity(
            "barrier",
            "P0(h_exp(ms)) = -R sigma^2 e^(2ms) h^3",
            "Appendix B, pre-cutoff barrier",
            sp.together(p0(h_m)),
            -risk * sigma**2 * exp_m**2 * h_m**3,
        ),
        _identity(
            "barrier",
            "h_j^2 + d h_j/dz = 0",
            "Appendix B.2",
            h_j**2 + h_j.diff(z),
            sp.Integer(0),
        ),
        _identity(
            "barrier",
            "P(h_j) = P0(h_j) for P(F) = P0(F) + D (F^2 + F_z)",
            "Appendix B.2",
            p0(h_j) + sp.Function("D")(z, s) * (h_j**2 + h_j.diff(z)),
            p0(h_j),
        ),
    ]
    # On z = -u, 0 < u < 1, and J = e^{ds} = 1 + k with k >= 0 (d > 0, s >= 0).
    u = sp.symbols("u", positive=True)
    k = sp.symbols("k", nonnegative=True)
    base = sp.symbols("base", positive=True)  # base = J - u = z + J > 0
    expression = risk * sigma**2 * (1 + k) * (-u) / base**3
    identities.append(
        _claim(
            "barrier",
            "P0(h_exp(ds)) <= 0 for z < 0",
            "Appendix B.2",
            f"{expression} <= 0 with z + J > 0",
            bool(expression.is_nonpositive),
        )
    )
    return identities


def check_purchase_elimination() -> list[CheckResult]:
    """Portfolio identities used to remove purchases (Theorem 8.1, Step 3)."""
    x0, y0, buy, sale, theta = sp.symbols("x0 y0 L M theta", positive=True)
    x_post = x0 - theta * buy + sale
    y_post = y0 + buy - sale
    h = x0 + theta * y0
    weight = y0 / y_post
    return [
        _identity(
            "purchase_elimination",
            "net sale keeps the stock and saves (theta-1) L of cash",
            "Theorem 8.1, Step 3",
            x0 + (y0 - y_post),
            x_post + (theta - 1) * buy,
        ),
        _identity(
            "purchase_elimination",
            "h = x' + theta y' + (theta-1) M",
            "Theorem 8.1, Step 3",
            h,
            x_post + theta * y_post + (theta - 1) * sale,
        ),
        _identity(
            "purchase_elimination",
            "mixture of (x',y') and (h,0) reproduces the stock holding",
            "Theorem 8.1, Step 3",
            weight * y_post,
            y0,
        ),
        _identity(
            "purchase_elimination",
            "mixture cash plus w (theta-1) M equals x0",
            "Theorem 8.1, Step 3",
            weight * x_post + (1 - weight) * h + weight * (theta - 1) * sale,
            x0,
        ),
    ]


def run_all_checks() -> list[CheckResult]:
    """All identity groups in the order of the paper."""
    checks = (
        check_homogeneity_chain,
        check_level_marginal_identity,
        check_coupling_decomposition,
        check_remainder_sign,
        check_barrier_identities,
        check_purchase_elimination,
    )
    return [result for check in checks for result in check()]
