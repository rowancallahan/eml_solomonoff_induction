"""Each breadth truth written in our grammar: TRUTH[id] = (top, trees, true inner constants in evaluation order).  mean = a + sum b_k tree_k (top 0) or exp(a + sum b_k tree_k) (top 1).
Used only by `breadth_run.py express` (no search): is the truth expressible at all."""
x = lambda j: ("x", j - 1); sc = lambda e: ("sc", e); sh = lambda e: ("sh", e); U1 = lambda o: (lambda e: (o, e)); B2 = lambda o: (lambda a, b: (o, a, b))
sq, inv, sqrt, cube, exp, ln, sin, cos, neg = map(U1, ("sq", "inv", "sqrt", "cube", "exp", "ln", "sin", "cos", "neg")); add, mul, sub, div = map(B2, ("add", "mul", "sub", "div")); L = lambda *j: [ln(x(k)) for k in j]
TRUTH = {
 "P1_coulomb": (1, L(1, 2, 3), []), "P2_ideal_gas": (1, L(1, 2, 3), []), "P3_joule": (1, L(1, 2), []), "P4_reynolds": (1, L(1, 2, 3, 4), []),
 "Q1_kinematics": (0, [mul(x(1), x(2)), mul(x(3), sq(x(2)))], []), "Q2_virial": (0, [x(1), sq(x(1))], []), "Q3_mech_energy": (0, [mul(x(1), sq(x(2))), mul(x(1), x(3))], []),
 "Q4_bernoulli": (0, [x(1), mul(x(2), sq(x(3))), mul(x(2), x(4))], []),
 "R1_kleiber": (1, L(1), []), "R2_manning": (1, L(1, 2, 3), []), "R3_adiabatic": (1, L(1, 2, 3), []), "R4_cobb_douglas": (1, L(1, 2), []),
 "E1_decay": (1, [ln(x(1)), x(2)], []), "E2_cooling": (0, [x(1), mul(sub(x(2), x(1)), exp(sc(x(3))))], [-.4]), "E3_rocket": (0, [mul(x(1), ln(div(x(2), x(3))))], []), "E4_henderson": (0, [x(1), ln(x(2)), ln(x(3))], []),
 "S1_shm": (0, [mul(x(1), cos(sh(sc(x(2)))))], [.4, 2.3]), "S2_range": (0, [mul(sq(x(1)), sin(sc(x(2))))], [2.]), "S3_damped": (0, [mul(mul(x(1), exp(sc(x(2)))), cos(sc(x(2))))], [-.3, 2.]), "S4_malus": (0, [mul(x(1), sq(cos(x(2))))], []),
 "H1_michaelis": (0, [div(mul(x(1), x(2)), sh(x(2)))], [1.3]), "H2_hill": (0, [div(mul(x(2), sq(x(1))), sh(sq(x(1))))], [2.25]), "H3_parallel": (0, [div(mul(x(1), x(2)), add(x(1), x(2)))], []),
 "H4_haldane": (0, [div(x(1), sh(add(x(1), sc(sq(x(1))))))], [.8, .25]),
 "N1_arrhenius": (1, [ln(x(1)), div(x(2), x(3))], []), "N2_fermi": (0, [inv(sh(exp(div(sh(x(1)), x(2)))))], [1., -1.]), "N3_antoine": (1, [inv(sh(x(1)))], [233.426]), "N4_two_level": (0, [mul(x(1), ln(sh(exp(neg(div(x(2), x(1)))))))], [1.]),
 "L1_uptake": (0, [div(mul(x(1), x(2)), sh(x(2))), x(2)], [2.]), "L2_van_deemter": (0, [inv(x(1)), x(1)], []), "L3_diode_shunt": (0, [exp(sc(x(1))), x(1)], [2.5]), "L4_rocket_grav": (0, [mul(x(1), ln(div(x(2), x(3)))), x(4)], []),
 "T1_lennard_jones": (0, [mul(x(1), inv(sq(sq(cube(x(2)))))), mul(x(1), inv(sq(cube(x(2)))))], []), "T2_effective_pot": (0, [sq(div(x(1), x(2))), inv(x(2))], []),
 "T3_biexponential": (0, [exp(sc(x(1))), exp(sc(x(1)))], [-1.2, -.15]), "T4_buckingham": (0, [exp(sc(x(1))), inv(sq(cube(x(1))))], [-3.]),
 "W1_gravitation": (1, L(1, 2, 3), []), "W2_pendulum": (1, L(1, 2), []), "W3_beer_lambert": (1, [ln(x(1)), mul(x(2), x(3))], []), "W4_kinetic": (1, L(1, 2), []),
 "C1_decay_counts": (1, [x(1)], []), "C2_inverse_sq": (1, L(1), []), "C3_species_area": (1, L(1), []), "C4_holling2": (0, [div(x(1), sh(x(1)))], [2.5]),
 "M1_stokes": (1, [ln(sub(x(1), x(2))), ln(x(3)), ln(x(4))], []), "M2_darcy": (1, L(1, 2, 3, 4), []), "M3_growth": (1, [ln(x(1)), x(2)], []), "M4_poiseuille": (1, L(1, 2, 3, 4), []),
}
