import numpy as np
import math

def calculate_natural_frequency():
    # ==========================================
    # 1. PARAMETERS
    # ==========================================
    # Geometry
    L = 0.75              # Length (m)
    ID = 0.095           # Inner Diameter (m)
    OD = 0.10125         # Outer Diameter (m)
    
    # Material Properties (Aluminium Standard)
    E = 69e9             # Young's Modulus (Pa) - Approx for Al
    nu = 0.33            # Poisson's Ratio
    
    # Mass Configuration
    # Theoretical volume of the shell
    R_outer = OD / 2.0
    R_inner = ID / 2.0
    vol_shell = math.pi * (R_outer**2 - R_inner**2) * L
    
    # User specified total weight (7.1kg). 
    # NOTE: We calculate an 'effective density' to account for the 
    # heavy point mass within the continuous shell theory.
    mass_total = 7.8     # kg
    rho = mass_total / vol_shell  # Effective density [cite: 10] context implies uniform rho
    
    # Derived Shell Constants
    h = (OD - ID) / 2.0  # Thickness [cite: 60]
    a = (ID + h) / 2.0 + (h/2.0) # Mean Radius (approx average radius)
    # Correct Mean Radius formulation: (OD + ID) / 4
    a = (OD + ID) / 4.0
    
    # Stiffness Constants [cite: 60]
    # K = Extensional Stiffness, D = Bending Stiffness
    K = (E * h) / (1 - nu**2)
    D = (E * h**3) / (12 * (1 - nu**2))

    print(f"--- Shell Properties ---")
    print(f"Dimensions: L={L}m, Mean Radius a={a:.4f}m, Thickness h={h:.4f}m")
    print(f"Effective Density: {rho:.1f} kg/m^3 (Standard Al is ~2700)")
    print(f"------------------------\n")

    # ==========================================
    # 2. BOUNDARY CONDITIONS (Beam Functions)
    # ==========================================
    # The paper suggests using beam functions to estimate axial wavenumber kz.
    # We will simulate 'Free-Free' (tube hanging/lying) or 'Simply-Supported'.
    # Change 'bc_type' to explore.
    
    bc_type = "free-free" 
    
    def get_axial_wavenumber(m, L, bc):
        # Estimates for kz based on [cite: 198-208]
        if bc == "simply-supported":
            # Eq (17) [cite: 199]
            return (m * math.pi) / L
        elif bc == "clamped-clamped":
            # Eq (18) [cite: 203] approx
            return ((m + 0.5) * math.pi) / L
        elif bc == "free-free":
            # [cite: 207] Similar to clamped for high m, but m starts at 2
            # Beam roots beta*L approx: 4.730 (m=1 equivalent), 7.853 (m=2)
            # Paper notation starts m=2 for free-free.
            if m == 1: 
                return 4.730 / L 
            elif m == 2:
                return 7.853 / L
            else:
                return ((m + 0.5) * math.pi) / L
        return 0

    # ==========================================
    # 3. FREQUENCY CALCULATION (Eq 12, 13)
    # ==========================================
    # We calculate for a range of modes:
    # m = Axial half-waves (1, 2, 3...)
    # n = Circumferential waves (1, 2, 3...) (n=0 is breathing/torsional, n=1 beam-like)
    
    results = []

    for n in range(1, 5):      # Circumferential modes
        for m in range(1, 4):  # Axial modes
            
            # Wavenumbers
            k_theta = n / a                # Eq (5) [cite: 79]
            kz = get_axial_wavenumber(m, L, bc_type) 
            k2 = kz**2 + k_theta**2        # Eq (10) [cite: 110]
            
            # Stiffness Matrix Elements (k_ij) 
            # Transcribed from 
            
            # k11 [cite: 128]
            k11 = K * (kz**2 + ((1 - nu) / 2) * k_theta**2)
            
            # k22
            # Derived from Eq 100 coefficient for u_theta
            term_22_z = (K * (1 - nu) / 2) + (D * (1 - nu) / (2 * a**2))
            term_22_theta = K + (D / a**2)
            k22 = term_22_z * kz**2 + term_22_theta * k_theta**2
            
            # k33 [cite: 137]
            k33 = D * k2**2 + (K / a**2)
            
            # Cross terms [cite: 138]
            k12 = (K * (1 + nu) / 2) * kz * k_theta
            k13 = (K * nu / a) * kz
            k23 = (K / a) * k_theta + (D / a) * k2 * k_theta
            
            # Characteristic Equation Coefficients 
            # M = rho * h
            M = rho * h 
            
            a1 = -1 * (k11 + k22 + k33) / M
            
            a2 = (k11*k33 + k22*k33 + k11*k22 - k23**2 - k13**2 - k12**2) / M**2
            
            a3 = (k11 * k23**2 + k22 * k13**2 + k33 * k12**2 + \
                  2 * k12 * k23 * k13 - k11 * k22 * k33) / M**3
            
            # Solve Cubic for Omega^2 (Eq 13) [cite: 148, 151]
            # We want the lowest root (Flexural mode)
            
            # Alpha calculation [cite: 151]
            numerator = 27 * a3 + 2 * a1**3 - 9 * a1 * a2
            denominator = 2 * math.sqrt((a1**2 - 3 * a2)**3)
            
            # Safety check for acos domain
            val = numerator / denominator
            val = max(min(val, 1), -1) 
            alpha = math.acos(val)
            
            # Three roots for omega^2 [cite: 148, 149]
            # Usually omega1 (Eq 13) is the lowest, representing flexural.
            w_sq_1 = - (2/3) * math.sqrt(a1**2 - 3*a2) * math.cos(alpha / 3) - (a1 / 3)
            w_sq_2 = - (2/3) * math.sqrt(a1**2 - 3*a2) * math.cos((alpha + 2*math.pi) / 3) - (a1 / 3)
            w_sq_3 = - (2/3) * math.sqrt(a1**2 - 3*a2) * math.cos((alpha + 4*math.pi) / 3) - (a1 / 3)
            
            # Get valid frequencies (real positive)
            freqs = []
            for w_sq in [w_sq_1, w_sq_2, w_sq_3]:
                if w_sq > 0:
                    freqs.append(math.sqrt(w_sq) / (2 * math.pi)) # Convert rad/s to Hz
            
            if freqs:
                min_freq = min(freqs)
                results.append((m, n, min_freq))

    # Output Results
    print(f"Estimated Natural Frequencies ({bc_type})")
    print("Mode (m=axial, n=circ) | Frequency (Hz)")
    print("---------------------------------------")
    for m, n, f in sorted(results, key=lambda x: x[2]):
        print(f"m={m}, n={n}             | {f:.2f} Hz")

if __name__ == "__main__":
    calculate_natural_frequency()