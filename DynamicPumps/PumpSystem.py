import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

class PumpSystem:
    def __init__(self, stages):
        """A class to analyse pump system consisting of one or multiple stages like inducers, partial emission or full
         emission impellers.

         :param list stages: A list containing objects representing pump stages.
         """

        # Stage list
        self.stages = stages
        # RPM - mdot sweep results list. First object is meshgrid array with RPM, second one is meshgrid array with
        # mdot, third one is meshgrid array with results. Each element of the last array is a tuple - its first element
        # is a dictionary with the results for the whole system, while its second element is a dictionary with the
        # results for the individual stages.
        self.sweep_results = None
        # Constants
        self.g = 9.80665  # gravitational acceleration m/s^2

    def analyse(self, fluid, mdot, RPM, p_upstream, T_upstream):
        """A method to analyse connected pump stages.

        :param Fluid fluid: Object representing pumped fluid.
        :param float or int mdot: Massflow through the pump, kg/s
        :param float or int RPM: Design Rotations Per Minute at BEP, 1 / minute
        :param float or int p_upstream: Upstream total (tank/reservoir) pressure, Pa
        :param float or int T_upstream: Upstream temperature, K

        :return: A tuple with the analysis results. First dictionary holds analysis results for the whole pump system.
            Second dictionary holds list with analysis results for individual stages.
        :rtype: tuple
        """

        # Create upstream conditions
        T_0 = T_upstream
        p_0 = p_upstream

        # Calculate volumetric flow
        Q = mdot / fluid.get_density(p_0, T_0)

        # Create analysis_results list to store analysis_results for each stage
        stages_results = []

        # Initialize the sums for total head, total pressure rise and powers
        H_total = 0 # m
        dp_total = 0 # Pa
        P_h_useful = 0 # W
        P_total = 0 # W

        # Iterate over each stage and get results
        for stage in self.stages:
            analysis_results = stage.analyse(fluid, mdot, RPM, p_0, T_0)
            stages_results.append(analysis_results)
            # Update upstream conditions for the next stage
            p_0 = analysis_results["p_total_outlet"]
            T_0 = analysis_results["T_4"]
            # Update pump system variables
            H_total += analysis_results["H_total_real"]
            dp_total += analysis_results["dp_total"]
            P_h_useful += analysis_results["P_h_useful"]
            P_total += analysis_results["P_total"]

        # Update outlet variables
        p_total_outlet = p_0
        T_outlet = T_0

        # Calculate total to total efficiency for the whole pump system
        eta_total = P_h_useful / P_total # -

        # Calculate static pressure rise, head and efficiency using the system inlet and outlet
        first_stage = stages_results[0]
        last_stage = stages_results[-1]
        dp_static = last_stage["p_4"] - first_stage["p_inlet"] # Pa
        H_static = H_total + (first_stage["v_inlet"]**2 - last_stage["v_4"]**2) / (2 * self.g) # m
        eta_static = mdot * H_static * self.g / P_total # -

        # Assemble pump system results dictionary
        analysis_results = {"fluid": fluid.name, "RPM": RPM, "mdot": mdot, "Q": Q, "H_static_real": H_static,
                            "H_total_real": H_total, "dp": dp_static, "dp_total": dp_total, "P_h_useful": P_h_useful,
                            "P_total": P_total, "eta_total": eta_total, "eta_static": eta_static,
                            "T_upstream": T_upstream, "p_upstream": p_upstream, "T_outlet": T_outlet,
                            "p_total_outlet": p_total_outlet}

        # Return results
        return analysis_results, stages_results

    def sweep_over_RPM_and_mdot(self, fluid, p_upstream, T_upstream, mdot_range, RPM_range):
        """A method to sweep over RPM and mdot to get results at different operating conditions for the pump system.

        :param Fluid fluid: Object representing pumped fluid.
        :param float or int p_upstream: Upstream total (tank/reservoir) pressure, Pa
        :param float or int T_upstream: Upstream temperature, K
        :param np.ndarray or list mdot_range: A list of mass flows (kg/s) over which to do sweep
        :param np.ndarray or list RPM_range: A list of RPM (-) over which to do sweep
        """

        # Create meshgrid of operating conditions. Each row represents different RPM, while each column represents
        # different massflow.
        mdot_range = np.array(mdot_range)
        RPM_range = np.array(RPM_range)

        # Ensure that RPM cannot be zero
        if np.any(RPM_range == 0):
            raise ValueError("RPM_range must not contain zero.")
        # Ensure that all ranges have increasing values
        if not np.all(RPM_range[1:] > RPM_range[:-1]):
            raise ValueError("RPM_range must be strictly increasing.")
        if not np.all(mdot_range[1:] > mdot_range[:-1]):
            raise ValueError("mdot_range must be strictly increasing.")

        RPM_grid, mdot_grid = np.meshgrid(RPM_range, mdot_range, indexing='ij')

        # Create an array to store results for these operating conditions.
        results_grid = np.empty_like(RPM_grid, dtype=object)

        # Sweep over mdot and RPM ranges and get results.
        for i in range(len(RPM_range)):
            for j in range(len(mdot_range)):
                RPM = RPM_grid[i, j]
                mdot = mdot_grid[i, j]
                tuple_results = self.analyse(fluid, mdot, RPM, p_upstream, T_upstream)
                results_grid[i, j] = tuple_results

        # Assign sweep results to class property
        self.sweep_results = [RPM_grid, mdot_grid, results_grid]

    def extract_sweep_results(self, flattened=False):
        """A method to extract pressure rise, efficiency and shaft power arrays from sweep results over operating
         conditions.

        :param bool flattened: Boolean whether arrays should be returned flattened. If False, 2D arrays will be returned
            where rows correspond to different RPM and columns correspond to different mdot. If True, these arrays will
            be flattened. By default, False.
        """

        # Extract operating conditions (RPM & mdot) and results array
        RPM_grid = self.sweep_results[0]
        mdot_grid = self.sweep_results[1]
        results_grid = self.sweep_results[2]
        shape = RPM_grid.shape

        # Initialize arrays to store data
        dp_total = np.empty(shape)
        dp_static = np.empty(shape)
        H_total = np.empty(shape)
        H_static = np.empty(shape)
        eta_total = np.empty(shape)
        eta_static = np.empty(shape)
        P_total = np.empty(shape)
        Q = np.empty(shape)

        # Fill arrays
        for i in range(shape[0]):
            for j in range(shape[1]):
                analysis_results = results_grid[i, j][0]
                # Get total and static pressure increase arrays
                dp_total[i, j] = analysis_results["dp_total"]
                dp_static[i, j] = analysis_results["dp"]
                # Get total and static pump head arrays
                H_total[i, j] = analysis_results["H_total_real"]
                H_static[i, j] = analysis_results["H_static_real"]
                # Get total and static efficiency arrays
                eta_total[i, j] = analysis_results["eta_total"]
                eta_static[i, j] = analysis_results["eta_static"]
                # Get shaft power array
                P_total[i, j] = analysis_results["P_total"]
                # Get volumetric flow array
                Q[i, j] = analysis_results["Q"]

        # Flatten if requested
        if flattened:
            return (RPM_grid.ravel(), mdot_grid.ravel(), dp_total.ravel(), dp_static.ravel(), H_total.ravel(),
                    H_static.ravel(), eta_total.ravel(), eta_static.ravel(), P_total.ravel(), Q.ravel())

        # Otherwise return as is
        return RPM_grid, mdot_grid, dp_total, dp_static, H_total, H_static, eta_total, eta_static, P_total, Q

    def plot_pump_map(self, QH_map=False, x_min=None, y_min=None, y_max=None, efficiency="tt"):
        """"A method to plot pump performance map (either mdot-dP or Q-H) with efficiency and power curves.

        :param bool QH_map: If True, plots volumetric flow rate Q (L/s) versus static head H (m).
            If False, plots mass flow rate mdot (kg/s) versus static pressure rise dp (bar).
        :param int or float x_min: Optional lower limit for x-axis.
        :param int or float y_min: Optional lower limit for y-axis.
        :param int or float y_max: Optional higher limit for y-axis.
        :param str efficiency: Efficiency convention, 'tt' (total-to-total, default) or 'ts' (total-to-static).
        :raises ValueError: If no sweep was run, the sweep has fewer than one RPM or two mass-flow values,
            or the efficiency convention is invalid.
        """

        # Select the efficiency convention independently of the flow and pressure axes.
        if efficiency not in ("tt", "ts"):
            raise ValueError("efficiency must be 'tt' or 'ts'.")
        efficiency_label = "Total-to-total" if efficiency == "tt" else "Total-to-static"

        # Check that the sweep has enough points to draw flow curves.
        if (self.sweep_results is None or self.sweep_results[0].shape[0] < 1
                or self.sweep_results[0].shape[1] < 2):
            raise ValueError("A pump map requires a sweep with at least one RPM value and two mass-flow values.")

        # Extract sweep data
        RPM_grid, mdot_grid, dp_total, dp_static, H_total, H_static, eta_total, eta_static, P_total, Q = \
            self.extract_sweep_results(flattened=False)
        eta = eta_total if efficiency == "tt" else eta_static

        # Select axes
        if QH_map:
            x = Q * 1000  # L/s
            y = H_static
            x_label = "Volumetric flow rate [L/s]"
            y_label = "Static head [m]"
            curve_label = "Static head"
        else:
            x = mdot_grid
            y = dp_static / 1e5  # bar
            x_label = "Mass flow rate [kg/s]"
            y_label = "Static pressure rise [bar]"
            curve_label = "Static pressure rise"

        # Create the power axis and place the efficiency axis outside it.
        _, ax = plt.subplots(figsize=(10, 6), layout="constrained")
        power_ax = ax.twinx()
        efficiency_ax = ax.twinx()
        efficiency_ax.spines["right"].set_position(("outward", 65))

        # Plot each RPM in one color with solid pressure, dashed power and dotted efficiency curves.
        n_RPM = RPM_grid.shape[0]
        for i in range(n_RPM):
            # Stop all three curves at the first nonpositive total head operating point, including that point.
            invalid_idx = np.flatnonzero(H_total[i, :] <= 0)
            end = invalid_idx[0] + 1 if invalid_idx.size else x.shape[1]
            x_i, y_i = x[i, :end], y[i, :end]
            line, = ax.plot(x_i, y_i, "-")
            power_ax.plot(x_i, P_total[i, :end] * 1e-3, "--", color=line.get_color())
            efficiency_ax.plot(x_i, eta[i, :end] * 100, ":", color=line.get_color(),
                               linewidth=line.get_linewidth())
            # Label each speed directly on its pressure-rise or head curve
            # Find points with finite flow and pressure-rise or head values.
            valid = np.flatnonzero(np.isfinite(x_i) & np.isfinite(y_i))
            if valid.size:
                # Stagger label positions along the curves by RPM row.
                index = valid[int((i + 0.5) / n_RPM * (valid.size - 1))]
                # Right-align labels for the upper half of the RPM rows.
                align_right = i >= n_RPM / 2
                # Place a whole-number RPM label above the curve in its matching color.
                ax.annotate(f"{RPM_grid[i, index]:.0f} RPM", (x_i[index], y_i[index]),
                            xytext=(-3 if align_right else 3, 5), ha="right" if align_right else "left",
                            textcoords="offset points", color=line.get_color(), fontsize=8)

        # Axis labels
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        power_ax.set_ylabel("Shaft power [kW]")
        efficiency_ax.set_ylabel(f"{efficiency_label} isentropic efficiency [%]")
        ax.set_title("Pump Map")
        # Grid
        ax.minorticks_on()
        ax.grid(True, which="major", alpha=0.6)
        ax.grid(True, which="minor", linestyle="--", alpha=0.25)
        # Axis limits
        if x_min is not None:
            ax.set_xlim(left=x_min)
        if y_min is not None:
            ax.set_ylim(bottom=y_min)
        else:
            ax.set_ylim(bottom=0)
        if y_max is not None:
            ax.set_ylim(top=y_max)
        # Explain line styles in the legend and identify RPM by the labels beside the curves.
        ax.legend(handles=[Line2D([], [], color="0.35", label=curve_label),
                           Line2D([], [], color="0.35", linestyle="--", label="Shaft power"),
                           Line2D([], [], color="0.35", linestyle=":", label="Efficiency")], fontsize=8)
        plt.show()
