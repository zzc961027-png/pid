import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.widgets import Slider, Button, RadioButtons


class CruiseVehicle:
    """Standalone longitudinal vehicle dynamics with delay queue and RK4 integration."""

    def __init__(
        self,
        mass: float = 1500.0,
        f_max: float = 6000.0,
        c_rr: float = 0.015,
        drag_coeff: float = 0.42,
        theta: float = 0.6,
        dt: float = 0.1,
    ):
        self.g = 9.81
        self.dt = dt
        self.set_params(mass, f_max, c_rr, drag_coeff, theta)

    def set_params(self, mass: float, f_max: float, c_rr: float, drag_coeff: float, theta: float):
        self.mass = float(mass)
        self.f_max = float(f_max)
        self.c_rr = float(c_rr)
        self.drag_coeff = float(drag_coeff)
        self.theta = float(theta)
        self.delay_steps = max(0, int(round(self.theta / self.dt)))

    def _accel_mps2(self, v_mps: float, throttle_pct: float, grade_pct: float) -> float:
        v_safe = max(0.0, v_mps)
        alpha = np.arctan(grade_pct / 100.0)
        f_drive = (np.clip(throttle_pct, 0.0, 100.0) / 100.0) * self.f_max
        f_aero = self.drag_coeff * v_safe * v_safe
        f_roll = self.mass * self.g * self.c_rr * np.cos(alpha)
        f_grade = self.mass * self.g * np.sin(alpha)
        return (f_drive - f_aero - f_roll - f_grade) / self.mass

    def _rk4_step(self, v_mps: float, throttle_pct: float, grade_pct: float) -> float:
        h = self.dt
        k1 = self._accel_mps2(v_mps, throttle_pct, grade_pct)
        k2 = self._accel_mps2(v_mps + 0.5 * h * k1, throttle_pct, grade_pct)
        k3 = self._accel_mps2(v_mps + 0.5 * h * k2, throttle_pct, grade_pct)
        k4 = self._accel_mps2(v_mps + h * k3, throttle_pct, grade_pct)
        return max(0.0, v_mps + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))

    def estimate_pid_from_step_test(self, v_op_kmh: float = 90.0):
        """Open-loop step test to estimate dead-time L and max slope R."""
        horizon = 40.0
        steps = int(horizon / self.dt)
        t_test = np.arange(steps) * self.dt
        v_test = np.zeros(steps)
        v_mps = v_op_kmh / 3.6

        eq_drag = self.drag_coeff * v_mps * v_mps + self.mass * self.g * self.c_rr
        u_base = np.clip((eq_drag / self.f_max) * 100.0, 5.0, 80.0)
        u_step = np.clip(u_base + 15.0, 0.0, 100.0)

        buf = np.full(self.delay_steps + 1, u_base)
        for k in range(steps):
            v_test[k] = v_mps * 3.6
            u_cmd = u_step if t_test[k] >= 2.0 else u_base
            if self.delay_steps > 0:
                u_eff = buf[0]
                buf[:-1] = buf[1:]
                buf[-1] = u_cmd
            else:
                u_eff = u_cmd
            v_mps = self._rk4_step(v_mps, u_eff, 0.0)

        dv = np.gradient(v_test, self.dt)
        idx_max = int(np.argmax(dv))
        slope_max = max(float(dv[idx_max]), 0.05)
        t_peak = t_test[idx_max]
        v_at_peak = v_test[idx_max]
        t_intercept = t_peak - (v_at_peak - v_op_kmh) / slope_max
        l_eff = max(self.theta, t_intercept - 2.0, 0.25)

        a_eff = slope_max * l_eff
        kp = np.clip(1.0 / max(a_eff, 0.2), 0.2, 20.0)
        ti = np.clip(2.4 * l_eff, 0.5, 25.0)
        td = np.clip(0.4 * l_eff, 0.0, 6.0)
        return float(kp), float(ti), float(td), float(l_eff), float(slope_max)

    def simulate(self, t, sp_kmh, grade_pct, kp, ti, td, v_init_kmh=60.0):
        n = len(t)
        v_kmh = np.zeros(n)
        mv_pct = np.zeros(n)
        err_hist = np.zeros(n)

        v_kmh[0] = v_init_kmh
        delay_buf = np.zeros(self.delay_steps + 1)

        integral = 0.0
        prev_v = v_kmh[0]
        deriv_filt = 0.0
        alpha_d = self.dt / (self.dt + 0.25)

        for k in range(n):
            err = sp_kmh[k] - v_kmh[k]
            err_hist[k] = err

            p_term = kp * err
            if ti > 1e-6:
                integral += (kp / ti) * err * self.dt
                integral = np.clip(integral, 0.0, 100.0)
            i_term = integral

            if k > 0 and td > 0:
                raw_deriv = -kp * td * (v_kmh[k] - prev_v) / self.dt
                deriv_filt = (1.0 - alpha_d) * deriv_filt + alpha_d * raw_deriv
            else:
                deriv_filt = 0.0

            u_clamped = float(np.clip(p_term + i_term + deriv_filt, 0.0, 100.0))
            mv_pct[k] = u_clamped

            if self.delay_steps > 0:
                u_delayed = delay_buf[0]
                delay_buf[:-1] = delay_buf[1:]
                delay_buf[-1] = u_clamped
            else:
                u_delayed = u_clamped

            if k < n - 1:
                v_next_mps = self._rk4_step(v_kmh[k] / 3.6, u_delayed, grade_pct[k])
                v_kmh[k + 1] = v_next_mps * 3.6
                prev_v = v_kmh[k]

        iae = float(np.trapezoid(np.abs(err_hist), t)) if hasattr(np, "trapezoid") else float(np.trapz(np.abs(err_hist), t))
        step = sp_kmh[-1] - sp_kmh[0]
        if abs(step) > 1e-6:
            overshoot = max(0.0, (np.max(v_kmh) - sp_kmh[-1]) / abs(step) * 100.0) if step > 0 else 0.0
        else:
            overshoot = float(np.max(np.abs(v_kmh - sp_kmh)))

        return v_kmh, mv_pct, {"overshoot": overshoot, "iae": iae}


def build_profiles(t, scenario):
    sp = np.full_like(t, 90.0)
    grade = np.zeros_like(t)

    if scenario == "Speed Step (60->100)":
        sp[:] = 60.0
        sp[t >= 10.0] = 100.0
    elif scenario == "Uphill Grade (+6%)":
        grade[(t >= 15.0) & (t <= 45.0)] = 6.0
    else:
        grade[(t >= 15.0) & (t <= 40.0)] = -5.0

    return sp, grade


def main():
    dt = 0.1
    t = np.arange(0.0, 80.0 + dt, dt)

    vehicles = {
        "Sedan (1.5t)": (1500.0, 6000.0, 0.015, 0.42, 0.6),
        "Heavy Truck (12t)": (12000.0, 28000.0, 0.018, 1.35, 1.4),
    }
    scenarios = ("Speed Step (60->100)", "Uphill Grade (+6%)", "Downhill Grade (-5%)")

    current_vehicle = "Sedan (1.5t)"
    current_scenario = scenarios[0]

    car = CruiseVehicle(*vehicles[current_vehicle], dt=dt)

    fig = plt.figure(figsize=(12.4, 8.2))
    fig.canvas.manager.set_window_title("Cruise Control PID Simulator")
    plt.subplots_adjust(left=0.08, right=0.72, top=0.92, bottom=0.25, hspace=0.50)

    ax_v = fig.add_subplot(3, 1, 1)
    ax_mv = fig.add_subplot(3, 1, 2, sharex=ax_v)
    ax_road = fig.add_subplot(3, 1, 3)

    # Show x-axis ticks on both upper plots
    ax_v.tick_params(axis="x", which="both", labelbottom=True)
    ax_mv.tick_params(axis="x", which="both", labelbottom=True)

    sp0, _ = build_profiles(t, current_scenario)
    (line_sp,) = ax_v.plot(t, sp0, "--", color="tab:gray", label="Target Speed (SP)")
    (line_v,) = ax_v.plot(t, np.zeros_like(t), color="tab:blue", linewidth=2.0, label="Actual Speed (PV)")
    cursor_v = ax_v.axvline(0.0, color="red", lw=1.0, alpha=0.6)
    ax_v.set_ylabel("Speed (km/h)")
    ax_v.grid(True, linestyle=":", alpha=0.6)
    ax_v.legend(loc="lower right", fontsize=8.5)

    info_text = ax_v.text(
        0.02, 0.93, "", transform=ax_v.transAxes,
        fontsize=8.6, verticalalignment="top",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor=(0.96, 0.97, 0.98, 0.62),
            edgecolor=(0.72, 0.72, 0.72, 0.7),
        ),
    )

    (line_mv,) = ax_mv.plot(t, np.zeros_like(t), color="tab:orange", linewidth=1.8, label="Throttle (MV)")
    cursor_mv = ax_mv.axvline(0.0, color="red", lw=1.0, alpha=0.6)
    ax_mv.set_xlabel("Time (s)", labelpad=4)
    ax_mv.set_ylabel("Throttle (%)")
    ax_mv.set_ylim(-5, 105)
    ax_mv.grid(True, linestyle=":", alpha=0.6)
    ax_mv.legend(loc="lower right", fontsize=8.5)

    # Road & moving vehicle subplot
    ax_road.set_title("Vehicle Motion Preview (Road Grade & Throttle Thrust)", fontsize=9.5)
    ax_road.set_xlabel("Relative Distance (m)")
    ax_road.set_ylabel("Elevation (m)")
    ax_road.set_xlim(-35, 35)
    ax_road.grid(True, linestyle=":", alpha=0.6)

    (road_line,) = ax_road.plot([], [], color="saddlebrown", lw=2.2)
    car_body = FancyBboxPatch((-4.2, 0.7), 8.4, 2.2, boxstyle="round,pad=0.2", fc="tab:blue", ec="black")
    (road_marks,) = ax_road.plot([], [], "|", color="dimgray", markersize=10)
    dist_text = ax_road.text(
        0.02, 0.88, "", transform=ax_road.transAxes,
        fontsize=8.5, verticalalignment="top"
    )

    wheel_l = Circle((-2.4, 0.7), 0.75, fc="dimgray", ec="black")
    wheel_r = Circle((2.4, 0.7), 0.75, fc="dimgray", ec="black")
    ax_road.add_patch(car_body)
    ax_road.add_patch(wheel_l)
    ax_road.add_patch(wheel_r)
    thrust_bar = ax_road.annotate(
        "", xy=(-4.5, 1.8), xytext=(-4.5, 1.8),
        arrowprops=dict(arrowstyle="<-", color="tab:orange", lw=3),
    )

    ax_kp = plt.axes([0.12, 0.14, 0.54, 0.025])
    ax_ti = plt.axes([0.12, 0.095, 0.54, 0.025])
    ax_td = plt.axes([0.12, 0.05, 0.54, 0.025])

    slider_kp = slider_ti = slider_td = None
    is_updating = False
    auto_meta = (0.0, 0.0)
    sim_cache = {
        "v": np.zeros_like(t),
        "mv": np.zeros_like(t),
        "grade": np.zeros_like(t),
        "dist": np.zeros_like(t),
        "elev": np.zeros_like(t),
        "frame": 0,
    }

    def refresh_plot(_=None):
        if is_updating or slider_kp is None:
            return

        sp_p, grade_p = build_profiles(t, current_scenario)
        v_sim, mv_sim, metrics = car.simulate(
            t, sp_p, grade_p,
            slider_kp.val, slider_ti.val, slider_td.val, v_init_kmh=sp_p[0]
        )

        v_mps = v_sim / 3.6
        dx = v_mps * dt
        sim_cache["v"] = v_sim
        sim_cache["mv"] = mv_sim
        sim_cache["grade"] = grade_p
        sim_cache["dist"] = np.cumsum(dx)
        sim_cache["elev"] = np.cumsum(np.tan(np.radians(grade_p)) * dx)
        sim_cache["frame"] = 0

        line_sp.set_ydata(sp_p)
        line_v.set_ydata(v_sim)
        line_mv.set_ydata(mv_sim)

        y_min = max(0.0, min(np.min(v_sim), np.min(sp_p)) - 5.0)
        y_max = max(np.max(v_sim), np.max(sp_p)) + 18.0
        ax_v.set_ylim(y_min, y_max)
        ax_v.set_title(f"Cruise Control PID Simulator — {current_vehicle}")

        is_step = "Step" in current_scenario
        metric_label = "Overshoot" if is_step else "Max Dev"
        unit = "%" if is_step else " km/h"
        l_eff, r_eff = auto_meta
        info_text.set_text(
            f"{current_vehicle} (delay={car.theta}s, est_L={l_eff:.2f}s, R={r_eff:.2f}) | "
            f"PID=({slider_kp.val:.2f}, {slider_ti.val:.1f}, {slider_td.val:.2f})\n"
            f"{current_scenario} | {metric_label}: {metrics['overshoot']:.1f}{unit} | IAE: {metrics['iae']:.1f}"
        )
        fig.canvas.draw_idle()

    def update_anim(_i):
        k = sim_cache["frame"]
        dist = sim_cache["dist"]
        elev = sim_cache["elev"]
        grade = sim_cache["grade"]
        mv = sim_cache["mv"]

        x0 = dist[k]
        y0 = elev[k]
        slope_rad = np.arctan(grade[k] / 100.0)

        mask = (dist >= x0 - 45) & (dist <= x0 + 45)
        rel_x = dist[mask] - x0
        rel_y = elev[mask] - y0

        ax_road.set_ylim(-8, 14)
        road_line.set_data(rel_x, rel_y)

        mark_x = np.arange(np.floor((x0 - 45) / 15) * 15, np.ceil((x0 + 45) / 15) * 15 + 1, 15)
        mark_y = np.interp(mark_x, dist, elev) - y0
        road_marks.set_data(mark_x - x0, mark_y)

        dx_c = -1.6 * np.sin(slope_rad)
        car_body.set_x(-4.2 - dx_c)
        car_body.set_y(0.7)
        wheel_l.center = (-2.4 * np.cos(slope_rad), 0.7 - 2.4 * np.sin(slope_rad))
        wheel_r.center = (2.4 * np.cos(slope_rad), 0.7 + 2.4 * np.sin(slope_rad))

        thrust_len = 2.0 + 10.0 * (mv[k] / 100.0)
        thrust_bar.xy = (-4.5 - thrust_len, 1.8)
        thrust_bar.xyann = (-4.5, 1.8)

        dist_text.set_text(f"t={t[k]:.1f}s | dist={x0/1000:.2f} km | grade={grade[k]:+.1f}%")


        cursor_v.set_xdata([t[k], t[k]])
        cursor_mv.set_xdata([t[k], t[k]])

        sim_cache["frame"] = (k + 2) % len(t)
        return road_line, car_body, wheel_l, wheel_r, thrust_bar, cursor_v, cursor_mv

    def rebuild_sliders(override=None):
        nonlocal slider_kp, slider_ti, slider_td, is_updating, auto_meta
        kp_auto, ti_auto, td_auto, l_eff, r_eff = car.estimate_pid_from_step_test(90.0)
        auto_meta = (l_eff, r_eff)

        kp_max = round(max(6.0, kp_auto * 2.5), 2)
        ti_min = round(max(0.3, 0.25 * l_eff), 2)
        ti_max = round(max(15.0, ti_auto * 2.5), 1)
        td_max = round(max(3.0, td_auto * 2.5), 2)

        k_init, i_init, d_init = override if override is not None else (kp_auto, ti_auto, td_auto)
        k_init = round(np.clip(k_init, 0.05, kp_max), 2)
        i_init = round(np.clip(i_init, ti_min, ti_max), 1)
        d_init = round(np.clip(d_init, 0.0, td_max), 2)

        is_updating = True
        for ax in (ax_kp, ax_ti, ax_td):
            ax.clear()
        slider_kp = Slider(ax_kp, "Kp", 0.05, kp_max, valinit=k_init, valstep=0.05)
        slider_ti = Slider(ax_ti, "Ti (s)", ti_min, ti_max, valinit=i_init, valstep=0.1)
        slider_td = Slider(ax_td, "Td (s)", 0.0, td_max, valinit=d_init, valstep=0.05)
        slider_kp.on_changed(refresh_plot)
        slider_ti.on_changed(refresh_plot)
        slider_td.on_changed(refresh_plot)
        is_updating = False
        refresh_plot()

    def on_scenario(label):
        nonlocal current_scenario
        current_scenario = label
        refresh_plot()

    def on_vehicle(label):
        nonlocal current_vehicle
        current_vehicle = label
        car.set_params(*vehicles[label])
        rebuild_sliders()

    def on_autotune(_event):
        kp_auto, ti_auto, td_auto, _, _ = car.estimate_pid_from_step_test(90.0)
        rebuild_sliders((kp_auto, ti_auto, td_auto))

    ax_sc = plt.axes([0.75, 0.72, 0.22, 0.18])
    ax_sc.set_title("Cruise Scenario", fontsize=9.5, loc="left")
    radio_sc = RadioButtons(ax_sc, scenarios)

    ax_vh = plt.axes([0.75, 0.52, 0.22, 0.13])
    ax_vh.set_title("Vehicle Preset", fontsize=9.5, loc="left")
    radio_vh = RadioButtons(ax_vh, tuple(vehicles.keys()))

    btn_tune = Button(plt.axes([0.75, 0.40, 0.22, 0.055]), "Auto-Tune (Step Test)")
    btn_reset = Button(plt.axes([0.75, 0.32, 0.22, 0.055]), "Reset Auto-Tune")

    radio_sc.on_clicked(on_scenario)
    radio_vh.on_clicked(on_vehicle)
    btn_tune.on_clicked(on_autotune)
    btn_reset.on_clicked(on_autotune)

    rebuild_sliders()
    ani = FuncAnimation(fig, update_anim, interval=50, blit=False, cache_frame_data=False)
    fig._ani = ani
    plt.show()


if __name__ == "__main__":
    main()

