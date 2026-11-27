import time
import warnings

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D
from scipy.spatial.transform import Rotation


def plot_localization_pf(frames, map_, vehicles, pf, pred_or_update="update", c="m"):
    # Suppress specific warnings
    warnings.filterwarnings("ignore", message="I have run into*")

    # Setup plot
    fig, ax = plt.subplots(figsize=(8, 8))

    def update(frame):
        """Update the plot for a given step."""
        # Alternate between plotting the prediction and update steps if pred_or_update is 'both'
        if pred_or_update == "both":
            mode = "predict" if frame % 2 == 0 else "update"
        else:
            mode = pred_or_update
        # If we are plotting both pred and update, we need to divide the frame number by 2
        step = frame // 2 if pred_or_update == "both" else frame

        ax.cla()
        ax.set_title(f"{mode.capitalize()} at timestep {step}")
        plot_setup_selfloc(map_, ax)

        m_pos = pf["mean"][step]
        S_pos = pf["cov"][step]
        vehicle_state = vehicles[step]

        particles = pf[mode][step]
        color = "g" if mode == "predict" else "m"
        ax.scatter(particles[0, :], particles[1, :], c=color, marker=".")

        for particle in particles.T:
            ax.arrow(particle[0], particle[1], 2 * np.sin(particle[2]), 2 * np.cos(particle[2]))

        plot_gauss2d(m_pos, S_pos, c="c", ax=ax)
        plot_vehicle_state(ax, vehicle_state)
        ax.set_xlim(-25.0, 25.0)
        ax.set_ylim(-5.0, 45.0)

        return []

    # if plotting both pred and update, we need twice as many frames as we have timesteps
    frame_count = len(frames) * 2 if pred_or_update == "both" else len(frames)

    ani = FuncAnimation(fig, update, frames=np.arange(frame_count), blit=True)
    plt.close()

    return ani


def plot_localization_particles_only(frames, map_, veh_init, particles_steps):
    # setup plot
    fig, ax = plt.subplots(figsize=(8, 8))

    def init():
        ax.set_xlim(-25.0, 25.0)
        ax.set_ylim(-5.0, 45.0)
        return []

    def update(step):
        ax.cla()
        ax.set_title(f"predicting {step+1} time steps ahead")
        plot_setup_selfloc(map_, ax)

        # show particles
        particles = particles_steps[step]
        ax.scatter(particles[0,:], particles[1,:], c='m', marker='.')
        
        for particle in particles.T:
            ax.arrow(particle[0], particle[1], 2*np.sin(particle[2]), 2*np.cos(particle[2]))

        # show the actual vehicle
        plot_vehicle_state(ax, veh_init)
        ax.set(xlim=(-25.0, 25.0), ylim=(-5.0, 45.0))
        return []

    ani = FuncAnimation(fig, update, frames=frames, init_func=init, blit=True)
    plt.close()

    return ani


def plot_localization_measurements(frames, map_, vehicles, sensors, measurements):
    # setup plot
    fig, ax = plt.subplots(figsize=(8, 8))

    def init():
        ax.set_xlim(-25.0, 25.0)
        ax.set_ylim(-5.0, 45.0)
        return []

    def update(step):
        ax.cla()
        ax.set_title(f"Measurements at timestep {step}")
        plot_setup_selfloc(map_, ax)

        veh = vehicles[step]
        sensor = sensors[step]
        meas = measurements[step]

        # plot sensor rays
        plot_sensor_rays(ax, sensor)

        # plot the vehicle state
        plot_vehicle_state(ax, veh)

        # plot measurements
        plot_measurements(step, sensor, measurements, c="r", marker="x", ax=ax)

        ax.set(xlim=(-25.0, 25.0), ylim=(-5.0, 45.0))

        return []

    ani = FuncAnimation(fig, update, frames=frames, init_func=init, blit=True)
    plt.close()

    return ani


def plot_targets(frames, objects, sensor, kfs=None, measurements=None, title=None, xlim=None, ylim=None):
    # setup plot
    fig, ax = plt.subplots(figsize=(8, 8))

    def init():
        if xlim is not None:
            ax.set_xlim(xlim[0], xlim[1])
        if ylim is not None:
            ax.set_ylim(ylim[0], ylim[1])
        return []

    def update(step):
        ax.cla()

        if title is not None:
            ax.set_title(title)
        plot_setup_mot(sensor, ax=ax)
        if kfs is not None:
            plot_kfs(step, kfs, ax=ax)
        # draw the true object positions as a '*' mark
        plot_true_target_position(step, objects, ax=ax)
        if measurements is not None:
            plot_measurements(step, sensor, measurements, ax=ax)

        if xlim is not None:
            ax.set_xlim(xlim[0], xlim[1])
        if ylim is not None:
            ax.set_ylim(ylim[0], ylim[1])
        return []

    ani = FuncAnimation(fig, update, frames=frames, init_func=init, blit=True)
    plt.close()

    return ani


def plot_measurement_matrix(measurements):
    """
    Visualize all the measurments over time in a single figure
    This function first concatenate the measurements of all time
    steps in a single T x M matrix, such that row t in this matrix
    contains the measurements of time t
    """
    assert type(measurements) == list
    D = np.array([x.dists for x in measurements])
    assert len(D.shape) == 2

    plt.figure()
    plt.imshow(D.T, origin="lower")
    plt.xlabel("time -->")
    plt.ylabel("sensor ray")
    plt.title("measured distance by sensor rays over time")
    plt.colorbar()
    plt.show()


def plot_setup_mot(sensor, xlim=None, ylim=None, ax=None):
    # setup the figure, draw the vehicle and the sensors
    ax = plt.gca() if ax is None else ax
    ax.set_aspect('equal', adjustable='box')
    if xlim is None:
        xlim = [-15, 15]
    if ylim is None:
        ylim = [-5, 20]

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("lateral - x (meters)")
    ax.set_ylabel("longitudinal - y (meters)")
    ax.grid(True, alpha=0.5)

    # plot sensor rays
    plot_sensor_rays(ax, sensor)

    # define vehicle state, located at origin
    veh = {"x": 0, "y": 0, "theta": 0, "kappa": 0, "v": 0, "a": 0}
    plot_vehicle_state(ax, veh)

    return ax


def plot_vehicle_state(ax, s):
    # rotation, translation
    ct = np.cos(s["theta"])
    st = np.sin(s["theta"])
    R = np.array([[ct, st], [-st, ct]])
    T = np.array([s["x"], s["y"]])

    slong = 4.5  # longitudinal size (meter)
    slat = 2  # lateral size (meter)

    # car outset
    lines = box_in_frame(ax, 0, 0, slat, slong, R, T, c="k")
    return lines


def box_in_frame(ax, cx, cy, w, h, R, T, c="k"):
    # car outset
    points = np.array([[1, -1, -1, 1, 1], [-1, -1, 1, 1, -1]])
    points[0, :] = points[0, :] * w / 2.0 + cx
    points[1, :] = points[1, :] * h / 2.0 + cy
    lines = plot_in_frame(ax, points, R, T, c=c)
    return lines


def plot_in_frame(ax, points, R, T, c):
    # apply transformation
    points = R.dot(points)
    (lines,) = ax.plot(points[0, :] + T[0], points[1, :] + T[1], c=c)
    return lines


def plot_sensor_rays(ax, sensor):
    if sensor.max_range is None:
        return []

    # (x,y) coordinates of the sensor
    center_pos = sensor.ray_center

    # (x,y) coordinates of end positions of all M rays
    end_pos = sensor.dist_to_pos(sensor.max_range)
    assert len(end_pos.shape) == 2

    # number of rays
    M = end_pos.shape[1]
    lines = []
    for m in range(M):
        (line,) = ax.plot([center_pos[0], end_pos[0, m]], [center_pos[1], end_pos[1, m]], alpha=0.5, c="#BFBFBF")
        lines = lines + [line]
    return lines


def plot_true_target_position(t, objects, ax=None):
    assert type(objects) == list
    # plot true target positions
    ax = plt.gca() if ax is None else ax
    lines = []
    for obj in objects:
        ts = np.asarray(obj.ts, dtype=np.uint32)
        line = ax.scatter(
            obj.pos[0, ts == t], obj.pos[1, ts == t], color=obj.plot_color, marker="*", s=500, alpha=1, zorder=100
        )
        lines.append(line)
    return lines


def plot_measurements(t, sensor, measurements, c="k", marker="x", ax=None):
    # get the measured distances at time t
    assert type(measurements) == list
    meas_dists = measurements[t].dists  # the distances at the current time step

    # get x,y coordinates of measurements
    meas_pos = sensor.dist_to_pos(meas_dists)

    # plot measurements
    ax = plt.gca() if ax is None else ax
    if len(meas_pos) > 0:
        line = ax.scatter(meas_pos[0, :], meas_pos[1, :], c=c, marker=marker, zorder=200)
    else:
        line = ax.scatter(meas_pos, meas_pos, c=c, marker=marker, zorder=200)
    return line


def plot_kfs(t, kfs, ax=None, show_var=True):
    assert type(kfs) == list

    # plot tracker results
    lines = []
    for j, kf in enumerate(kfs):
        assert type(kf.ts) == list
        if t not in kf.ts:
            continue
        ts = np.array(kf.ts)
        assert len(kf.ts) == len(kf.mu_upds)

        # grab the positional mean and covariance
        # of the filtered state up to time t
        #
        # (note that dimensions 0 & 1 of the state
        # correspond to the filtered position,
        # and the dimensions 2 & 3 to the filtered
        # velocity).
        tmask = ts <= t

        assert type(kf.mu_upds) == list
        assert type(kf.Sigma_upds) == list
        mus = np.array(kf.mu_upds)[tmask, :2]
        Sigmas = np.array(kf.Sigma_upds)[tmask, :2, :2]
        assert mus.shape[0] != 0
        assert Sigmas.shape[0] != 0

        # plot the filtered mean position up to the current time
        ax = plt.gca() if ax is None else ax
        ax.plot(mus[:, 0, :].flatten(), mus[:, 1, :].flatten(), "-")

        if show_var:
            # plot the state distribution of the last time step
            #  (i.e. time t)
            lines = lines + plot_gauss2d(mus[-1, :2], Sigmas[-1, :2, :2], c="b", ax=ax)

            # also plot the observation likelihood
            # note: int() on a 1-element array is a TypeError since numpy 2.0
            idx = int(np.flatnonzero(ts == t)[0])
            z_mu = kf.H.dot(np.array(kf.mu_upds)[idx, :])
            z_Sigma = kf.H.dot(np.array(kf.Sigma_upds)[idx, :, :]).dot(kf.H.T) + kf.Sigma_z
            lines = lines + plot_gauss2d(z_mu, z_Sigma, c="r", ax=ax)

        legend_elements = [
            Line2D(
                [0],
                [0],
                marker="*",
                color="w",
                markerfacecolor="blue",
                markeredgecolor="blue",
                markersize=20,
                alpha=0.5,
                label="True Position",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="white",
                markeredgecolor="blue",
                markersize=10,
                label="Estimated Position (1 SD)",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="white",
                markeredgecolor="red",
                markersize=10,
                label="Expected Sensor Noise (1 SD)",
            ),
        ]
        if not show_var:
            legend_elements = legend_elements[0:1]
        ax.legend(handles=legend_elements, loc="upper left")

    return lines


def plot_object_pos(t, objects, ax=None):
    assert type(objects) == list

    # plot tracker results
    lines = []
    for j, obj in enumerate(objects):
        assert type(obj.ts) == list
        if t not in obj.ts or t < 1.0:
            continue
        ts = np.array(obj.ts)
        poss = obj.pos.T
        assert len(obj.ts) == len(poss)

        # grab the positional mean
        # of the filtered state up to time t
        tmask = (ts <= t) & (ts > 0)

        assert type(poss) == list or type(poss) == np.ndarray
        mus = np.array(poss)[tmask, :2]
        assert mus.shape[0] != 0

        # plot the filtered mean position up to the current time
        ax = plt.gca() if ax is None else ax
        ax.plot(mus[:, 0], mus[:, 1], "-", color=obj.plot_color, zorder=20)

    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="*",
            color="w",
            markerfacecolor="blue",
            markeredgecolor="blue",
            markersize=20,
            alpha=0.5,
            label="True Position",
        ),
    ]

    return lines, legend_elements


def plot_tracked_objects(t, objects, ax, visualisation_type="gaussian"):
    _, legend_elements = plot_object_pos(t, objects, ax)
    if visualisation_type == "gaussian":
        _, uncertainty_legend_elements = plot_cov(t, objects, ax)
        legend_elements += uncertainty_legend_elements
    elif visualisation_type == "sample-based":
        legend_elements += plot_samples(t, objects, ax)
    else:
        raise ValueError("Visualisation type not recognised.")

    ax.legend(handles=legend_elements, loc="upper left")


def plot_samples(t, objects, ax=None):
    assert type(objects) == list

    for obj in objects:
        assert type(obj.ts) == list
        if t not in obj.ts or t < 1.0:
            continue

        ts = np.array(obj.ts)
        tmask = (ts <= t) & (ts > 0)

        samples = np.transpose(obj.samples, (2, 0, 1))
        t_samples = samples[tmask]
        color = obj.plot_color

        ax.scatter(t_samples[-1, :, 0], t_samples[-1, :, 1], color=color, alpha=0.2, zorder=1)

    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="blue",
            markeredgecolor="blue",
            alpha=0.2,
            markersize=10,
            label="Sample",
        ),
    ]

    return legend_elements


def plot_cov(t, objects, ax=None):
    assert type(objects) == list

    # plot tracker results
    lines = []
    for j, obj in enumerate(objects):
        assert type(obj.ts) == list
        if t not in obj.ts or t < 1.0:
            continue
        ts = np.array(obj.ts)
        poss = obj.pos.T
        covs = np.transpose(obj.cov, (2, 0, 1))
        assert len(obj.ts) == len(poss)
        assert len(obj.ts) == len(covs)

        # grab the positional mean and covariance
        # of the filtered state up to time t
        tmask = (ts <= t) & (ts > 0)

        assert type(poss) == list or type(poss) == np.ndarray
        assert type(covs) == list or type(covs) == np.ndarray
        mus = np.array(poss)[tmask, :2]
        Sigmas = np.array(covs)[tmask, :2, :2]
        assert mus.shape[0] != 0
        assert Sigmas.shape[0] != 0

        # plot the state distribution of the last time step
        #  (i.e. time t)
        lines = lines + plot_gauss2d(mus[-1, :2], Sigmas[-1, :2, :2], c="b", ax=ax)

    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="white",
            markeredgecolor="blue",
            markersize=10,
            label="Estimated Position (1 SD)",
        ),
    ]

    return lines, legend_elements


def plot_gauss2d(mu, Sigma, radii=[1.0], c="b", ax=None):
    hs = []
    ax = plt.gca() if ax is None else ax

    # Sigma needs to be positive definite. Otherwise, cholesky decomposition
    # throws error
    assert len(Sigma.shape) == 2
    assert Sigma.shape[0] == Sigma.shape[1]
    try:
        C = np.linalg.cholesky(Sigma).T
    except np.linalg.LinAlgError:
        warnings.warn("I have run into a Sigma matrix that is not positive definite.")
        return [None]
    L = np.linspace(0.0, 2 * np.pi, 100)
    L = np.array([np.cos(L), np.sin(L)])
    lines = []
    for radius in radii:
        X = C.T.dot(L * radius)
        (l,) = ax.plot(X[0, :] + mu[0], X[1, :] + mu[1], c=c, alpha=0.5)
        lines.append(l)
    return lines


def animate_kf_uncertainty_regions(frames, kf, dims):
    assert type(dims) == list
    assert len(dims) == 2
    assert all([x in [0, 1, 2, 3] for x in dims])
    dim_names = ["state dim 0 - x", "state dim 1 - y", "state dim 2 - vel. x", "state dim 3 - vel. y"]

    # setup plot
    fig, ax = plt.subplots(figsize=(10, 10))

    def init():
        # setup figure
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlim([-4, 4])
        ax.set_ylim([-4, 4])
        ax.set_xlabel(dim_names[dims[0]])
        ax.set_ylabel(dim_names[dims[1]])
        ax.set_title("KF state distribution")
        return []

    def update(step):
        ax.cla()
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlim([-4, 4])
        ax.set_ylim([-4, 4])
        ax.set_xlabel(dim_names[dims[0]])
        ax.set_ylabel(dim_names[dims[1]])
        ax.set_title("KF state distribution")
        t = kf.ts[step]
        # get the updated
        mu = kf.mu_upds[step]
        Sigma = kf.Sigma_upds[step]

        # plot the uncertainty region of the two given dimensions
        plot_gauss2d(mu[dims], Sigma[dims][:, dims], ax=ax)

        return []

    ani = FuncAnimation(fig, update, frames=frames, init_func=init, blit=True)
    plt.close()

    return ani


def plot_setup_selfloc(m, ax=None):
    # Draw the occupancy grid, setup axes, etc.
    ax = plt.gca() if ax is None else ax
    extent = [m["xs"].min(), m["xs"].max(), m["ys"].min(), m["ys"].max()]
    ax.imshow(np.abs(m["grid"] - 1.0), extent=extent, origin="lower")
    ax.set_xlabel("world - x (meters)")
    ax.set_ylabel("world - y (meters)")
    ax.axis(extent)
    ax.axis("square")


def plot_current_measurements(ax, sensor, measurement):
    # Plot the measurements at time t in the (x,y) plane.
    # get the measured distances at time t
    meas_dists = measurement.dists  # the distances at the current time step

    # get x,y coordinates of measurements
    meas_pos = sensor.dist_to_pos(meas_dists)

    # plot measurements
    ax.scatter(meas_pos[0, :], meas_pos[1, :], c="k", marker="x")


def bbox3d_to_vertices_edges(bottom_center, orientation, size):
    bottom_center = np.array(bottom_center)
    orientation = orientation
    size = np.array(size)

    x1, y1 = -size[:2] / 2.0
    x2, y2 = +size[:2] / 2.0
    z1, z2 = 0.0, size[2]
    # x1, y1, z1 = -size / 2.0
    # x2, y2, z2 = +size / 2.0

    # build all vertices
    vertices = np.array(
        [
            [x1, y1, z1],  # bottom
            [x2, y1, z1],
            [x2, y2, z1],
            [x1, y2, z1],
            [x1, y1, z2],  # top
            [x2, y1, z2],
            [x2, y2, z2],
            [x1, y2, z2],
        ]
    )

    # rotate around origin
    orientation = Rotation.from_euler("z", orientation)
    rotmat = orientation.as_matrix()
    vertices = (rotmat @ vertices.T).T

    # add center of bottom of box as translation
    vertices += bottom_center

    # define edges in corner indices
    edges = [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],  # bottom
        [4, 5],
        [5, 6],
        [6, 7],
        [7, 4],  # top
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],  # verticals
    ]

    return vertices, edges


def plot_bbox3d_on_image(image, center, orientation, size, P2, T=None, color=(0, 0, 0)):
    vertices, edges = bbox3d_to_vertices_edges(center, orientation, size)
    vertices = np.hstack((vertices, np.ones((len(vertices), 1))))  # make homogeneous

    # plot 3D bounding box on image
    if T is not None:
        vertices = T.dot(vertices.T).T
    vertices_img = P2.dot(vertices.T).T
    vertices_img[:, :2] /= vertices_img[:, 2:]
    vertices_img = vertices_img[:, :2]

    line_start = np.array([tuple(vertices_img[c]) for c, _ in edges])
    line_end = np.array([tuple(vertices_img[c]) for _, c in edges])

    for start, end in zip(line_start, line_end):
        cv2.line(image, start.astype(int), end.astype(int), color=color, thickness=3)


def plot_track_on_image(image, track, P2, color=(0, 0, 0)):
    # plot track
    track_img = P2.dot(track.T).T
    track_img[:, :2] /= track_img[:, 2:]
    track_img[track_img[:, 2] < 0] = None  # remove points behind camera

    for start, end in zip(track_img[:-1, :2], track_img[1:, :2]):
        if np.isnan(start[0]) or np.isnan(end[0]):
            # skip lines with points behind camera
            continue
        cv2.line(image, start.astype(int), end.astype(int), color=color, thickness=20)


def plot_objects3d_on_image(
    ax,
    step,
    T_cam_vehicle,
    T_cam_lidar,
    tracked_objects,
    image,
    T_start_vehicle,
    P2,
):
    T_lidar_vehicle = np.linalg.inv(T_cam_lidar).dot(T_cam_vehicle)

    T_lidar_start = T_lidar_vehicle.dot(np.linalg.inv(T_start_vehicle))
    for obj in tracked_objects:
        if step not in obj.ts:
            continue

        cv2_plot_color = tuple(255 * np.array(obj.plot_color))  # RGB, like the image

        ts = np.array(obj.ts)
        poss_start = obj.pos.T  # (N, 2)

        # Get track up until this timestep
        tmask = (ts >= 0) & (ts <= step)
        poss_start = poss_start[tmask]
        # revert coordinate swapping
        poss_start *= np.array([-1, 1])  # reverse x-axis
        poss_start = poss_start[:, [1, 0]]  # swap x- and y-axis

        poss_start = np.hstack(
            (poss_start, np.zeros((len(poss_start), 1)), np.ones((len(poss_start), 1)))
        )  # (N, 4) homogeneous

        # define 3D bounding box in LiDAR coordinate frame
        poss_lidar = T_lidar_start.dot(poss_start.T).T
        size_lidar = np.array([1.0, 1.0, 2.0])
        if len(poss_lidar) >= 2:
            orientation_lidar = np.arctan2(poss_lidar[-1, 1] - poss_lidar[-2, 1], poss_lidar[-1, 0] - poss_lidar[-2, 0])
        else:
            orientation_lidar = 0.0

        # plot 3D bounding box
        plot_bbox3d_on_image(image, poss_lidar[-1, :3], orientation_lidar, size_lidar, P2, T_cam_lidar, cv2_plot_color)

        # plot track
        poss_cam = T_cam_lidar.dot(poss_lidar.T).T
        plot_track_on_image(image, poss_cam, P2, cv2_plot_color)

    ax.imshow(image)  # image is RGB
