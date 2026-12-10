#
# This computes the traces from section 4 of "On a Fiber Conjecture of Wan"
#
#

using Nemo
using Plots, LazySets
using Printf
using Base.Iterators
using AbstractAlgebra

# Define $\mathbb{F}_{p^a}$
p = 5
a = 2
Fq, xi = FiniteField(p, a, "xi")

# Matrices related to Dwork theory will be computed to precision x precison size.
matrix_size = 8*3 # D*N

# All power series will also be computed to precision ps_prec
# Compute the Artin-Hasse exponential E(x)=\sum_{k=0}^ps_prec u_k x^k
#
# All p-adics will be computed to precision padic_prec.
AH_prec = p*matrix_size
ps_prec = p*matrix_size
padic_prec = 4

ZZq, q = QadicField(p, a, padic_prec)

# Computes the Teichmuller lift of an element of Fq, g.
function teich_lift(g::fq_nmod)
    ZZqY, Y = PolynomialRing(ZZq, "Y")
    fq_poly = sum([ZZq(coeff(g, i)) * Y^i for i = 0:(a-1)])

    return teichmuller(fq_poly(q))
end

# The array u contains the Artin-Hasse coefficients.
# Note that the 0th coefficient is u[1] by Julia numbering.
u = [ZZq(1), ZZq(1)]

function un_comp(n)
    un = 0
    k = Int(floor(log(p, n)))

    for i = 0:n
        index = n - p^i + 1
        if index > 0
            un = un + u[index]
        else
            break
        end
    end

    un = un // n
    push!(u, un)
end

for n = 2:AH_prec
    un_comp(n)
end

# Zpi = Z_q[xpi, t] / (t^2 - 1, xpi^(p-1) + t*p).
# Built in two steps: first Zt = Z_q[t]/(t^2 - 1), then adjoin xpi with
# xpi^(p-1) = -t*p.  Elements of Zpi are  sum_{i=0}^{p-2} (a_i + b_i t) xpi^i
# with a_i, b_i in Z_q.
Rt, t_var = PolynomialRing(ZZq, "t")
Zt = ResidueRing(Rt, t_var^2 - 1)
t_el = Zt(t_var)

R, xpi = PolynomialRing(Zt, "xpi")
Zpi = ResidueRing(R, xpi^(p - 1) + p * t_el)

# t as an element of Zpi
t = Zpi(R(t_el))

# Embeds an element of Z_q (or an Int) into Zpi.
embed(c) = Zpi(R(Zt(Rt(c))))
# The uniformizer pi (= xpi) as an element of Zpi.
pi_el = Zpi(xpi)

Zpi_Fq, W = PolynomialRing(Fq, "W")
L, x = PowerSeriesRing(Zpi, ps_prec, "x")


lambda = 0
for l in Fq
    #if l^((p-1)^2) + l^(2(p-1)) == -1
    if l^(p-1) == -1
        global lambda = l
    end
end
println(lambda)
#Xi = teich_lift(lambda)
Xi = 1

# Xi_el is Xi as an element of Zpi. To use the formal variable t, set e.g.
#   Xi_el = t            or            Xi_el = embed(Xi) * t
Xi_el = embed(Xi)

B = sum(embed(u[i+1]) * (pi_el * Xi_el * x^8)^(i) for i = 0:ps_prec-1) *
    sum(embed(u[i+1]) * (pi_el * Xi_el * x^6)^(i) for i = 0:ps_prec-1) *
    sum(embed(u[i+1]) * (pi_el * Xi_el * x^2)^(i) for i = 0:ps_prec-1)

# B_t is B with t*xpi in place of every xpi.
B_t = sum(embed(u[i+1]) * (t * pi_el * Xi_el * x^8)^(i) for i = 0:ps_prec-1) *
      sum(embed(u[i+1]) * (t * pi_el * Xi_el * x^6)^(i) for i = 0:ps_prec-1) *
      sum(embed(u[i+1]) * (t * pi_el * Xi_el * x^2)^(i) for i = 0:ps_prec-1)

# Computes the valuation of an element sum (a_i + b_i t) xpi^i of Zpi, in units
# where v(p) = 1 (so v(xpi) = 1/(p-1)): the minimum of v_p(coeff) + i/(p-1)
# over all coefficients in the basis xpi^i * {1, t}.
function pi_val(g)
    vals = []

    if g == 0
        return 1000
    end

    for i = 0:degree(g.data)
        ci = coeff(g.data, i)            # element of Zt = Z_q[t]/(t^2-1)
        for j = 0:degree(ci.data)
            cij = coeff(ci.data, j)      # element of Z_q
            if cij != 0
                push!(vals, valuation(cij) + i / (p - 1))
            end
        end
    end

    return minimum(vals)
end

# Frobenius^(-k) on Zpi: acts on the Z_q coefficients, fixes xpi and t.
function tau_inv(g, k = 1)
    # Explicit element type: an empty comprehension (g == 0) would give Vector{Any}.
    cs = typeof(Zt(0))[
        Zt(map_coefficients(c -> frobenius(c, -k), coeff(g.data, i).data)) for
        i = 0:degree(g.data)
    ]
    return Zpi(R(cs))
end

# Returns tau^(-k)M, some matrix M of size mxm and integer k
function matrix_tau_inv_k(Mat, m::Int64, k::Int64)
    nM::Array = Array{typeof(Zpi(0))}(undef, m * m)

    for i = 1:m
        for j = 1:m
            nM[m*(i-1)+(j-1)+1] = tau_inv(getindex(Mat, i, j), k)
        end
    end

    return Matrix_sp(nM)
end

# Prints an element g = g_0 + g_1 t (g_0, g_1 in Fp[pi]) in a Latex friendly format,
# grouped by powers of pi: (a + b t)\pi^{i}. Coefficients are mod p^m.
Qw, w = FlintQQ["w"]
function print_lifted(g, m)
    # j-th coefficient (of t^j) of the element zt of Zt, reduced mod p^m, as an integer
    function cf(zt, j)
        fmp_coeff = lift(Qw, coeff(zt.data, j))
        return BigInt(numerator(fmp_coeff(0))) % p^m
    end

    terms = String[]
    for i in 0:degree(g.data)
        gi = coeff(g.data, i)
        c0 = cf(gi, 0)
        c1 = cf(gi, 1)
        if c0 == 0 && c1 == 0
            continue
        end

        pi_part = "\\pi^{" * string(i) * "}"
        if c1 == 0
            push!(terms, (c0 == 1 ? "" : string(c0)) * pi_part)
        elseif c0 == 0
            push!(terms, (c1 == 1 ? "" : string(c1)) * "t" * pi_part)
        else
            push!(terms, "(" * string(c0) * " + " *
                         (c1 == 1 ? "" : string(c1)) * "t)" * pi_part)
        end
    end

    print(isempty(terms) ? "0" : join(terms, " + "))
end

# Builds the matrix [F_{pi-j}]_{i,j} from the power series F.
function build_nM(F)
    M = Array{typeof(Zpi(0))}(undef, matrix_size * matrix_size)
    for i = 1:matrix_size
        for j = 1:matrix_size
            if p * i - j < 0
                M[matrix_size*(i-1)+(j-1)+1] = Zpi(0)
            else
                M[matrix_size*(i-1)+(j-1)+1] = F.coeffs[p*i-j+1]
            end
        end
    end
    return M
end

Matrix_sp = MatrixSpace(Zpi, matrix_size, matrix_size)

# nM is the matrix for B; nM_t is the same matrix with t*xpi in place of every xpi.
nM = build_nM(B)
nM_t = build_nM(B_t)

# MMM = nM * nM_t  (no Frobenius twist)
MMM = Matrix_sp(nM) * Matrix_sp(nM_t)

c1 = -tr(MMM)
# 1//2, 1//6, 1//3 as elements of Zpi (p > 3)
half = embed(ZZq(1) // 2)
sixth = embed(ZZq(1) // 6)
third = embed(ZZq(1) // 3)

c2 = -half * tr(MMM^2) + half * (tr(MMM))^2
c3 =
    -sixth * tr(MMM)^3 + half * tr(MMM^2) * tr(MMM) -
    third * (tr(MMM^3))

# Specializes t to s (s = 1 or -1): the map Zpi -> Z_q[xpi]/(xpi^(p-1) + s*p),
# sum (a_i + b_i t) xpi^i |-> sum (a_i + s b_i) xpi^i.
# The result is returned as an element of Zpi (with no t in it), so that
# print_lifted and pi_val can be reused.
function spec_t(g, sgn)
    cs = typeof(Zt(0))[
        Zt(coeff(coeff(g.data, i).data, 0) + sgn * coeff(coeff(g.data, i).data, 1))
        for i = 0:degree(g.data)
    ]
    return Zpi(R(cs))
end

# ---------------------------------------------------------------------------
# General case: traces and c_i as elements of Zpi[t]/(t^2 - 1)
# ---------------------------------------------------------------------------
println("*******************")
println("General case (t formal, t^2 = 1)\n")
print("\\Tr(\\phi) &\\equiv ")
print_lifted(tr(MMM),3)
print("\\bmod p\\\\\n\\\\\n")
print("\\Tr(\\phi^2) &\\equiv ")
print_lifted(tr(MMM^2),3)
print("\\bmod p^2\\\\\n\\\\\n")
print("\\Tr(\\phi^3) &\\equiv ")
print_lifted(tr(MMM^3),3)
print("\\bmod p^3\n")

print("\nc_1 = ")
print_lifted(c1,1)
print("\nc_2 = ")
print_lifted(c2,2)
print("\nc_3 = ")
print_lifted(c3,3)
println()

# ---------------------------------------------------------------------------
# Specializations t = 1 and t = -1
# ---------------------------------------------------------------------------
for sgn in (1, -1)
    println("\n*******************")
    println("Case t = ", sgn, "\n")

    c1s = spec_t(c1, sgn)
    c2s = spec_t(c2, sgn)
    c3s = spec_t(c3, sgn)

    print("c_1 = ")
    print_lifted(c1s, 1)
    print("\nc_2 = ")
    print_lifted(c2s, 2)
    print("\nc_3 = ")
    print_lifted(c3s, 3)

    println("\n\nord c_1 = ", pi_val(c1s))
    println("ord c_2 = ", pi_val(c2s))
    println("ord c_3 = ", pi_val(c3s))
end
