# DynamicPumps

## Introduction

Hi,

Welcome to DynamicPumps, a Python library for sizing and analysis of centrifugal pumps and axial inducers. It was
created to quickly size impellers and volutes based on on-design point requirements, as well as to create preliminary
performance maps. I hope you will find it useful.

With kind regards, Jan

## General Overview

DynamicPumps provides objects for sizing hydraulic components of pumps and a class to gather preliminary performance
data for single- or multi- stage pump system. A pump is first sized at a design point and may then be analysed at
other mass flow rates and rotational speeds. Sizing results are stored in stage objects, which can be used by
the system class. This class passes the outlet state of one stage to the inlet of the next, adds stage head,
pressure rise and power, and can generate a performance map over prescribed mass-flow and speed ranges.

The repository is organised as follows:

- `DynamicPumps/BarskePump.py` defines the `BarskePump` geometry, sizing, analysis, verification, reporting and
  geometry-plotting methods.
- `DynamicPumps/PumpSystem.py` defines `PumpSystem`, which analyses an ordered list of stages and generates pump system
performance maps.
- `DynamicPumps/Fluid.py` defines the `Fluid` property interface used by the hydraulic models.
- `DynamicPumps/functions.py` converts between pressure rise and head for constant- or variable-density fluids.
- `DynamicPumps/example.py` demonstrates sizing one Barske pump, placing it in a `PumpSystem`, sweeping mass flow and
  speed, and plotting a map.

The current implemented hydraulic stage is `BarskePump`, but full emission impellers and axial inducers will be added
in the future. `PumpSystem` is stage-oriented: pump stages can be added to its ordered
`stages` list when they provide the same `analyse(fluid, mdot, RPM, p_upstream, T_upstream)` interface and result
outputs.

All dimensional inputs and outputs use SI units unless a method description states otherwise. Pressure-like inputs
are in Pa, temperature is in K, mass flow is in kg/s, rotational speed is in RPM and lengths are in m.

## Installation

Install the package directly from GitHub:

```text
pip3 install git+https://github.com/janstruzinski/DynamicPumps
```

## Disclaimer

I wrote this whole library by myself. LLM was only used for the generation of this README.

## Documentation

### BarskePump

`BarskePump` in `DynamicPumps/BarskePump.py` represents a partial-emission centrifugal pump. Its principal workflow is:

1. Construct an empty `BarskePump` object.
2. Call `size_dimensions(...)` once at the design point. This calculates and stores the pump geometry and design
   coefficients.
3. Call `analyse(...)` at the design point or at off-design combinations of mass flow and speed.
4. Optionally call `verify_design()`, `print_dimensions()`, `plot_geometry_2D()`, `plot_geometry_3D()` or
   `print_analysis_results(...)`.

#### Literature represented in the implementation

Following literature was used when creating `BarskePump`:

- *The Design of Open Impeller Centrifugal Pumps*, Barske.
- *A Forced Vortex Pump for High Speed, High Pressure, Low Flow Applications*, Lock.
- *Centrifugal Pumps*, Lobanoff et al.
- *Centrifugal Pumps*, Gülich, 4th edition.
- *Rotating And Positive-Displacement For Low-Thrust Rocket Engines Pumps*, Rocketdyne.

The code comments relevant equations, figures, tables and design limits from these works.

#### Design-point quantities

`size_dimensions(...)` takes the fluid, design speed `RPM`, required total-to-static pressure rise `dp_total_to_static`,
mass flow `mdot`, upstream total pressure `p_upstream` and temperature `T_upstream`. It also allows to choose various
design methods for inlet, impeller-diameter, blade-width, diffuser-outlet and hub sizing.

The inlet density defines the design volumetric flow:

$$
Q_{\mathrm{design}} = \frac{\dot{m}}{\rho(p_{\mathrm{upstream}},T_{\mathrm{upstream}})}.
$$

The required head is not approximated only as $\Delta p/(\rho g)$. `functions.get_H_from_dp(...)` integrates
specific volume, which permits density to vary with pressure:

$$
H_{\mathrm{required}} = \frac{1}{g}\int_{p_{\mathrm{inlet}}}^{p_{\mathrm{upstream}}+\Delta p}
\frac{dp}{\rho(p,T_{\mathrm{upstream}})}.
$$

The design assumes inlet volumetric flow based on upstream density. Static inlet pressure is obtained from the
upstream total pressure with a Bernoulli dynamic-pressure correction. The specific speed is

$$
n_q = \frac{N\sqrt{Q_{\mathrm{design}}}}{H_{\mathrm{required}}^{3/4}},
$$

where $N$ is in RPM.

#### Inlet and passage sizing

The `inlet_sizing_method` selects one of four routes:

- `"Lobanoff"` uses equation 11-22 recalled in the comments,
  $D_0=5.1(Q_{\mathrm{GPM}}/N)^{0.333}$ in inches, and then applies `D_1_over_D_0`.
- `"flow velocity"` uses the specified eye velocity `v_0`:

$$
D_0 = \sqrt{\frac{4Q}{\pi v_0}}.
$$

- `"blade velocity"` uses $D_1=2u_1/\omega$.
- `"flow coefficient"` uses the assigned inlet flow coefficient $\phi_1$:

$$
D_1 = \left(\frac{8Q}{\pi\omega\phi_1}\right)^{1/3}.
$$

Here $\omega=2\pi N/60$. Methods that first determine $D_1$ recover the eye diameter from `D_1_over_D_0`.

$D_2$ is chosen iteratively until requirement the on pump head is met. For every trial outer diameter $D_2$,
the code calculates $u_2=\omega D_2/2$. The diffuser-throat velocity follows from `flow_coefficient_outlet`,
$v_3=\phi_3u_2$, and its diameter follows from continuity. The diffuser outlet is
then sized either with `diffuser_area_ratio` or a prescribed `D_diffuser_outlet`; its length follows from the
diameter change and `diffuser_angle`.

`widths_sizing_method="Gulich"` obtains outlet width from equation 7-1a from Gülich and computes inlet
width from the selected meridional-velocity ratio. `"Rocketdyne"` starts from the modified equation 26 relation

$$
L_1 = \frac{0.25\pi D_1^2}{r\left(\pi D_1-n_b t_1\right)},
$$

where `r_factor` is $r$. `"diameter fraction"` instead sets $L_1=(L_1/D_1)D_1$. In all cases the open flow areas
account for blade blockage:

$$
A_i = L_i\left(\pi D_i-n_b t_i\right).
$$

The inlet and outlet widths are coupled through `V_r_ratio`, the outlet-to-inlet meridional velocity ratio.
It equals $A_1/A_2$ using the open flow areas. The remaining blade angles, hub dimensions and casing
clearances are derived after the impeller diameter is known.

#### Solving for impeller diameter

`diameter_sizing_method` selects the head model used while sizing $D_2$:

- `"Lobanoff"` evaluates the Lobanoff design-point relation.
- `"Lock"` evaluates the Lock forced-vortex model, including digitised Figure 10a and 10b data from his paper
represented by interpolation functions for $h_0$ and $C_h$.

The inner function `get_impeller_head(D_2)` reconstructs all dimensions that depend on a trial diameter and returns
its predicted design head. SciPy's TOMS 748 root finder solves

$$
H_{\mathrm{required}}-H_{\mathrm{model}}(D_2)=0.
$$

`bracket_multiplier` sets the lower and upper diameter bounds. Its default values are `[1.1, 2]`, so the bracket runs
from $1.1D_1$ to twice the diameter estimate based on a typical head coefficient of 1.4. The first multiplier scales
$D_1$ and the second scales that estimate. If the solve fails, sizing prints the bracket and solver error and raises
the original exception. 

The object stores the converged geometry and the design-point total-head coefficients for Barske and Lock.
Lobanoff sizing selects Barske as the default off-design analysis method. Lock sizing selects Lock approach.

#### Manual geometry assignment

`assign_dimensions(...)` can be used instead of `size_dimensions(...)` when the pump geometry is already known. The
method accepts the physical diameters, widths, clearances, thicknesses and angles, then calculates all stored geometry
ratios and flow areas. Blade blockage from the main blades and optional splitter blades is included when calculating
`V_r_ratio`. Splitter dimensions are required only when `splitter_blades=True`, while `s_rad_hub` is required only for
a full-diameter hub.

The method uses Lock as the default analysis approach. Starting from the user-given `Q_start`, SciPy iteratively finds
the volumetric flow with the highest total-to-total efficiency at the design RPM. The search caps the starting flow and
subsequent trials so the inlet pipe and impeller eye stay above the fluid's vapor pressure. The resulting BEP flow,
head, efficiency and full analysis dictionary are stored in `analysis_results_design`, and the design flow and head
coefficients are calculated from that operating point.

#### Hydraulic analysis

`analyse(...)` accepts `fluid`, `mdot`, `RPM`, `p_upstream`, `T_upstream`, `analysis_method`, `K_factor`, `eta_losses`,
`no_prerotation`, `C_friction`, `C_head` and `C_breakdown`. It recalculates density, viscosity, flow, static inlet conditions
and velocities at the eye, impeller inlet and outlet, diffuser throat and diffuser outlet for off-design conditions.

The analysis routes are:

- `__analysis_Lobanoff(...)`, used for design-point sizing, separates forced-vortex static head and recovered diffuser
  head. With prerotation, the static contribution is $u_2^2/(2g)$; with `no_prerotation=True`, it is
  $(u_2^2-u_1^2)/(2g)$.
- `__analysis_Barske(...)` uses the stored design-point total-head coefficient off design. It derives static head
  from total head using the inlet and outlet velocity heads, calculates breakdown volumetric flow from maximum throat velocity,
  and scales that flow with `C_breakdown`.
- `__analysis_Lock(...)` obtains the ideal Euler head, the operating flow at peak power, the empirical $h_0$ and
  $C_h$ terms, prerotation through `K_factor`, and diffuser loss through `eta_losses`. It numerically finds the flow
  at which throat pressure reaches vapor pressure and causes head breakdown, and then applies `C_breakdown`.

For all routes, head is converted back to pressure with `functions.get_dP_from_H(...)`. That function numerically
inverts the head integral with the TOMS 748 method. The result dictionary distinguishes static pressure rise `dp`
from total pressure rise `dp_total` and includes the outlet total pressure `p_total_outlet`.

#### Losses, power, temperature and loads

The power balance is

$$
P_{h,\mathrm{useful}}=\dot{m}gH_{\mathrm{total,real}}, \qquad
P_{h,\mathrm{loss}}=\dot{m}gH_{\mathrm{loss}},
$$

$$
P_{\mathrm{total}}=\dot{m}gH_{\mathrm{total,ideal}}+P_{f,\mathrm{impeller}}.
$$

Total and static efficiencies divide their respective useful hydraulic powers by `P_total`. Hydraulic and friction
losses heat the fluid according to

$$
T_4=T_{\mathrm{upstream}}+
\frac{P_{h,\mathrm{loss}}+P_{f,\mathrm{total}}}{c_p\max\!\left(\dot{m},10^{-3}\,\mathrm{kg/s}\right)}.
$$

The calculation evaluates $c_p$ at the static inlet pressure and upstream temperature. The mass-flow floor avoids
division by zero at shutoff.

Torque is `P_total/omega`. Axial load follows the procedure cited from section 9.2 and Tables 9.1-9.3 of Gülich,
with hub and casing-step effects. Radial load follows the procedure cited from Table 9.7.
`verify_design()` checks stored geometry against the Barske and Gülich guidelines described in the comments and
records the pass/fail flags.

The analysis dictionary also exposes head components, coefficients, pressures, velocities, temperature, power
components, efficiencies and axial and radial loads. `print_analysis_results(...)` formats these fields as a table.

#### Geometry plots

After calling `size_dimensions(...)` or `assign_dimensions(...)` on a `BarskePump` instance, use
`pump.plot_geometry_2D()` for Matplotlib top and side views in millimeters.

![Barske pump top and side views from the example](images/barske-pump-geometry-2d.png)

Use `pump.plot_geometry_3D()` to open an interactive Plotly view in your browser. The blue impeller is visible
through the transparent grey volute, and the diffuser is drawn as a separate truncated cone.

![Barske pump 3D geometry from the example](images/barske-pump-geometry-3d.png)

### PumpSystem

`PumpSystem` in `DynamicPumps/PumpSystem.py` coordinates one or more hydraulic stages. Construct it with an ordered
list, for example `PumpSystem(stages=[pump])` for one pump or `PumpSystem(stages=[stage_1, stage_2])` for a multistage
assembly.

`analyse(fluid, mdot, RPM, p_upstream, T_upstream)` calls every stage's `analyse(...)` method in list order. All
stages receive the same mass flow and RPM. After a stage is evaluated, its `p_total_outlet` becomes the next stage's
upstream pressure and its `T_4` becomes the next stage's upstream temperature.

The system adds stage total heads, total pressure rises, useful hydraulic power and shaft power. It calculates the
static pressure rise from the system inlet and outlet pressures and adjusts total head for the inlet and outlet
velocity heads to obtain static head. It calculates total and static efficiency and returns a tuple containing the
system result dictionary and a list of individual stage result dictionaries.

A performance map is generated in this order:

1. Call `sweep_over_RPM_and_mdot(fluid, p_upstream, T_upstream, mdot_range, RPM_range)`.
2. The method creates an RPM-by-mass-flow mesh and calls `analyse(...)` at every grid point, retaining both system
   and per-stage results in `sweep_results`.
3. Call `extract_sweep_results(flattened=False)` to obtain grids of pressure rise, head, efficiencies, power and
   inlet volumetric flow. Use `flattened=True` when one-dimensional arrays are more convenient.
4. Call `plot_pump_map(...)` to plot one curve per RPM and total-efficiency contours. With `QH_map=False`, axes are
   mass flow and static pressure rise; with `QH_map=True`, axes are volumetric flow and static head. Axis limits and
   the contour-count input are accepted by the plotting interface. By default, the maximum-efficiency point and its
   efficiency value are shown on each RPM curve; set `max_efficiency_point=False` to hide them. Set
   `additional_isolines=True` to connect equal-efficiency points interpolated on the lower-flow side of successively
   higher RPM curves, starting from the maximum efficiency of each curve except the highest-RPM curve. Set
   `shaft_power=True` to show the pump shaft power in kW on the right axis, with dashed curves matching the
   colors in the RPM legend below the map.

The current `DynamicPumps/example.py` follows this exact sequence for a single Barske pump. The same sequence applies
to a multistage list because the map is generated from aggregate system results.

### Fluid

`Fluid` in `DynamicPumps/Fluid.py` provides one property interface to the pump models. It can be constructed in
either of two modes:

- Give `CoolProp_name` to create a CoolProp `AbstractState` using the `TTSE&HEOS` backend. Properties are evaluated
  at the pressure and temperature supplied by the hydraulic analysis.
- Omit `CoolProp_name` and provide constant `density`, `dynamic_viscosity`, `vapor_pressure` and `specific_heat` values.

The constructor always takes a human-readable `name`. The public methods are `get_density(p, T)`,
`get_dynamic_viscosity(p, T)`, `get_kinematic_viscosity(p, T)`, `get_vapor_pressure(T)` and
`get_specific_heat(p, T)`. Kinematic viscosity is calculated from dynamic viscosity and density. Vapor pressure in
CoolProp mode is evaluated on the saturated-vapor line at the requested temperature.

Other classes can use these methods for volumetric flow, head-pressure conversion, Reynolds-dependent friction,
vapor-pressure breakdown checks and loss-induced temperature rise. `PumpSystem` uses density at the system inlet to
report volumetric flow and otherwise passes the same `Fluid` object through every stage.

Constant-property fluids are useful when a compact engineering approximation is adequate or when CoolProp does not
contain the working fluid.

## Model Calibration & Code Validation

### Calibration

`C_head`, `C_friction` and `C_breakdown` adjust the models to experimental or CFD data. These positive, dimensionless
multipliers default to `1` in `size_dimensions(...)` and `assign_dimensions(...)`; `analyse(...)` uses the stored values
unless the user overrides them.

$$
h_{0,\mathrm{used}}(r,n)=C_{\mathrm{head}}h_{0,\mathrm{chart}}(r,n),\qquad
P_{f,\mathrm{used}}=C_{\mathrm{friction}}P_{f,\mathrm{model}},\qquad
Q_{\max}=C_{\mathrm{breakdown}}Q_{\mathrm{breakdown}}.
$$

`C_head` scales Lock's head coefficient; `C_friction` scales paddle-friction power. Diffuser loss `eta_losses` and
Lock's prerotation factor `K_factor` can be also used to fit experimental or CFD data. Both Lock and Barske analysis
methods apply `C_breakdown` to the calculated volumetric flow that causes the head curve breakdown:

$$
\begin{aligned}
\text{Barske's method:}\quad &Q_{\mathrm{breakdown}}=A_3v_{\max},\qquad
v_{\max}=\sqrt{2gH_{\mathrm{total,real}}+v_{\mathrm{inlet}}^2},\\
\text{Lock's method:}\quad &H_3(Q_{\mathrm{breakdown}})-H_{vp}(Q_{\mathrm{breakdown}})=0,\qquad
\end{aligned}
$$

Lock assumes that the head breaks down when pressure in the throat reaches the vapor pressure of the fluid. Barske
assumes the head breaks down when dynamic head in the throat is equal to the total pump head. `C_breakdown=1` preserves
the original assumptions by Lock and Barske; smaller values move the breakdown earlier and larger values move it later
on the QH curve.

### Validation

The comparison uses data from **Figure 16, p. 446** of
[Barske (1960), *Development of Some Unconventional Centrifugal Pumps*](https://doi.org/10.1243/PIME_PROC_1960_174_037_02).
The pump geometry is introduced in the table below, which lists geometry inputs to `assign_dimensions(...)`. Tests were
performed with water at 12,000 RPM. Inlet conditions are assumed to be 15°C and 3 bar absolute total pressure.

| Input name                            |     Value | Source                                                                                                                                                                                                        |
|---------------------------------------|----------:|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Impeller inlet diameter, `D_1`        | 34.036 mm | Barske (1960), Fig. 16                                                                                                                                                                                        |
| Impeller tip diameter, `D_2`          | 99.568 mm | Barske (1960), Fig. 16                                                                                                                                                                                        |
| Main blades, `n_blades`               |         3 | Barske (1960), Fig. 16                                                                                                                                                                                        |
| Inlet blade width, `L_1`              |    9.5 mm | Barske (1960), Fig. 7, scaled estimate                                                                                                                                                                        |
| Outlet blade width, `L_2`             |    6.5 mm | Barske (1960), Fig. 7, scaled estimate                                                                                                                                                                        |
| Hub web thickness, `t_hub`            |      7 mm | Barske (1960), Fig. 7, scaled estimate                                                                                                                                                                        |
| Blade tip thickness, `t_TE`           |      4 mm | Barske (1960), Fig. 7, scaled estimate                                                                                                                                                                        |
| Shaft diameter, `D_shaft`             |     14 mm | Barske (1960), Fig. 7 scaled estimate                                                                                                                                                                         |
| Blade inlet thickness, `t_LE`         |     20 mm | Barske (1960), Fig. 7, scaled estimate                                                                                                                                                                        |
| Inlet pipe diameter, `D_inlet`        |  19.05 mm | Assumed dimension based on the volumetric flow                                                                                                                                                                |
| Eye diameter, `D_0`                   |  30.94 mm | Barske (1953), *The Design of Open Impeller Centrifugal Pumps*, p. 7 recommends `D_1` slightly larger than `D_0`, so ratio 1.1 was assumed                                                                    |
| Hub diameter, `D_hub`                 |  37.44 mm | Assumed `D_hub_over_D_1=1.1`                                                                                                                                                                                  |
| Diffuser throat diameter, `D_3`       |   6.27 mm | Assumed `flow_coefficient_outlet=0.8` at the plotted BEP. This is a common value according to Lobanoff and Ross (1992), *Centrifugal Pumps: Design and Application*, p. 180                                   |
| Diffuser outlet diameter, `D_4`       |  19.05 mm | Equal to `D_inlet`                                                                                                                                                                                            |
| Axial clearance, `s_ax`               |  0.996 mm | Barske (1953), *The Design of Open Impeller Centrifugal Pumps*, p. 7 recommends `s_ax_over_D_2=0.01`                                                                                                          |
| Radial clearance, `s_rad`             |   3.13 mm | `D_3/2` was assumed to fit the throat diameter in the annular casing                                                                                                                                          |
| Diffuser full angle, `diffuser_angle` |        8° | Common angle for diffusers                                                                                                                                                                                    |
| Rear blade angle, `alpha_1`           |       90° | Barske (1960), Fig. 7                                                                                  |

Figure 7 dimensions are scaled to the reported tip diameter of the "similar" impeller, which test data is in Figure 16 in Barske (1960).

Head and shaft power of the model were fitted with calibration coefficients and settings to the nine test data points from
Figure 16. `C_breakdown` remains a very rough because throat geometry and inlet total pressure are assumed.
The table below introduces calibrated settings.

| Method | `C_head` | `K_factor` | `C_friction` | `eta_losses` | `C_breakdown` (rough) | `no_prerotation` | Head absolute error | Shaft-power absolute error | Efficiency absolute error |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Barske | Inactive | Inactive | 1.4310 | 0.5183 | ≈0.8069 | `True` | 2.89% | 3.24% | 3.24% |
| Lock | 1.2478 | 1.0000 | 1.7422 | 0.3743 | ≈0.7166 | Inactive | 1.50% | 2.46% | 1.67% |

Errors are averages of the absolute relative differences over the nine paired readings, expressed in %. The QH and
efficiency curves are compared in the diagrams below between experimental data from Barske and the DynamicPumps

![Comparison of static QH curves between experimental data from Barske (1960) and calibrated DynamicPumps models](images/barske-calibrated-head-flow.png)


![Comparison of the pump static efficiency against volumetric flow between experimental data from Barske (1960) and calibrated DynamicPumps models](images/barske-calibrated-efficiency-flow.png)

The models overpredict efficiency without loss calibration. For comparison, [Lobanoff and Ross, *Centrifugal Pumps:
Design and Application*, 2nd ed., ch. 11, p. 180](https://www.sciencedirect.com/book/9780872012004/centrifugal-pumps)
use about 20% diffuser loss, while calibrated values of `eta_loss` vary from 37% to 52% depending on analysis method.
Similarly, friction power must be increased by 43%-74% depending on analysis method to match the experimental data. 
Preferably, these values should be similar for both models, but too little experimental data is available online to 
choose some general values that fit many designs and both analysis methods. Furthermore, the fitted coefficients depend
on the assumed geometry, so the values above have some degree of uncertainty when applied to other designs. Nevertheless,
after calibration both efficiency curve, head breakdown are matched well. QH curve is also matched well enough for
preliminary design in the case of Lock's approach. Consequently, these settings may serve as initial estimates for new
designs.  

Additional experimental or CFD data with geometry, fluid properties and test conditions would be very useful to further
calibrate and validate DynamicPumps. If you are using my tools and have such data, I would appreciate help to make 
DynamicPumps better for everyone! 
