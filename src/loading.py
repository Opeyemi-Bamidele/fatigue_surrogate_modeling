import numpy as np

# Physical constants
RHO_WATER = 1025.0        # kg/m^3, seawater density
RHO_AIR = 1.225           # kg/m^3, air density at sea level
G = 9.81                  # m/s^2

# Monopile geometry
# D=7.0m, wall thickness=0.07m (D/t=100, at the conservative/thick-walled end of the conventional 100-120 slenderness range 
# for driven monopiles). This diameter is representative of a ~4-6 MW class turbine

D = 7.0                  # pile diameter, m
WALL_THICKNESS = 0.07    # m
CD = 1.0                 # drag coefficient (matches standard offshore engineering references, e.g. MIT OCW Morison equation notes)
CM = 2.0                 # inertia coefficient (matches theoretical added-mass coefficient for a smooth circular cylinder

# Wind / rotor parameters
ROTOR_AREA = 15000.0     # m^2, implies ~138m rotor diameter -- consistent with a ~5-6 MW class turbine 

def wave_number(omega, depth, tol=1e-6, max_iter=100):
   
    k = omega**2 / G  # deep-water initial guess
    for _ in range(max_iter):
        k_new = omega**2 / (G * np.tanh(k * depth))
        if abs(k_new - k) < tol:
            break
        k = k_new
    return k


def orbital_velocity(z, t, Hs, Tp, water_depth):
   
    a = Hs / 2.0
    omega = 2 * np.pi / Tp
    k = wave_number(omega, water_depth)
    depth_factor = np.cosh(k * (z + water_depth)) / np.sinh(k * water_depth)
    depth_factor = np.clip(depth_factor, 0, 10)  # numerical guard near k*depth -> 0
    return a * omega * depth_factor * np.cos(omega * t)


def orbital_acceleration(z, t, Hs, Tp, water_depth):
   
    a = Hs / 2.0
    omega = 2 * np.pi / Tp
    k = wave_number(omega, water_depth)
    depth_factor = np.cosh(k * (z + water_depth)) / np.sinh(k * water_depth)
    depth_factor = np.clip(depth_factor, 0, 10)
    return -a * omega**2 * depth_factor * np.sin(omega * t)


def morison_force_per_length(z, t, Hs, Tp, water_depth):
   
    u = orbital_velocity(z, t, Hs, Tp, water_depth)
    du_dt = orbital_acceleration(z, t, Hs, Tp, water_depth)
    drag = 0.5 * RHO_WATER * CD * D * u * np.abs(u)
    inertia = RHO_WATER * CM * (np.pi * D**2 / 4) * du_dt
    return drag + inertia


def compute_mudline_moment(t, Hs, Tp, water_depth, n_z=15):
   
    z_levels = np.linspace(-water_depth, 0, n_z)
    dz = z_levels[1] - z_levels[0]

    moment = np.zeros_like(t)
    for z in z_levels:
        f_per_length = morison_force_per_length(z, t, Hs, Tp, water_depth)
        lever_arm = z + water_depth  # distance from this depth up to the mudline
        moment += f_per_length * lever_arm * dz
    return moment


def compute_wind_moment(t, U, water_depth, hub_height_above_mudline):
   
    Ct = np.clip(0.8 - 0.01 * U, 0.15, 0.8)  # crude thrust coefficient curve
    thrust = 0.5 * RHO_AIR * Ct * ROTOR_AREA * U**2
    wind_moment = thrust * hub_height_above_mudline
    wind_fluctuation = wind_moment * 0.1 * np.sin(2 * np.pi * t / 6.0)
    return wind_moment + wind_fluctuation


def compute_section_modulus(D, wall_thickness):

    D_inner = D - 2 * wall_thickness
    return (np.pi / 32) * (D**4 - D_inner**4) / D


def compute_bending_stress(moment, D, wall_thickness):

    S = compute_section_modulus(D, wall_thickness)
    return moment / S


def mudline_bending_stress_timeseries(Hs, Tp, U, water_depth, duration_s=600, dt=0.5):
   
    t = np.arange(0, duration_s, dt)
    hub_height_above_mudline = water_depth + 100.0  # m

    moment_wave = compute_mudline_moment(t, Hs, Tp, water_depth)
    moment_wind = compute_wind_moment(t, U, water_depth, hub_height_above_mudline)
    total_moment = moment_wave + moment_wind

    sigma = compute_bending_stress(total_moment, D, WALL_THICKNESS)
    return t, sigma
