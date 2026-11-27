import contextlib
import io

import numpy as np
from Object import Object
from Sensor import Sensor

def mot_scenario_single_target(scenario_id=0):
    assert type(scenario_id) is int
    scenario_id = scenario_id if scenario_id > 0 else 1

    # number of timesteps
    T = 50

    # trajectory (x1, y1) of object 1 
    o1_pos = [
        np.linspace(-13, 9, T), # x1
        np.linspace(10, 5, T)  # y1
    ]
    o1_pos = np.array(o1_pos)
    
    if scenario_id == 1:
        desc = '1 person walking straight'
        # nothing to change to trajectory
    elif scenario_id == 2:
        desc = '1 person walking and stopping'
        t_stop = 34
        o1_pos[0, t_stop:] = o1_pos[0, t_stop]
        o1_pos[1, t_stop:] = o1_pos[1, t_stop]
    else:
        raise ValueError(f"incorrect scenario id ({scenario_id}) given")
    
    objects = [Object(pos=o1_pos, plot_color='b')]
    
    print(f"** single target scenario {scenario_id}: {desc}\n")

    return objects, T

def mot_scenario_multi_target(scenario_id=0):

    assert type(scenario_id) is int
    scenario_id = scenario_id if scenario_id > 0 else 1

    # number of timesteps
    T = 50

    # trajectory (x1, y1) of object 1 
    o1_pos = [
        np.linspace(-13, 9, T), # x1
        np.linspace(10, 5, T)  # y1
    ]
    o1_pos = np.array(o1_pos)

    # trajectory (x2, y2) if object 2
    o2_pos = [
        np.linspace(5, -9, T), # x2
        np.linspace(7, 5, T)  # y2
    ]
    o2_pos = np.array(o2_pos)

    if scenario_id == 1:
        desc = '2 persons, crossing'
        # nothing to change to trajectory
    elif scenario_id == 2:
        desc = '2 persons crossing,one stopping'
        t_stop = 29
        o1_pos[0, t_stop:] = o1_pos[0, t_stop]
        o1_pos[1, t_stop:] = o1_pos[1, t_stop]
    else:
        raise ValueError(f"incorrect scenario id ({scenario_id}) given")
    
    objects = [
                Object(pos=o1_pos, plot_color='b'),
                Object(pos=o2_pos, plot_color='r')
                ]

    print(f"** MULTI-target scenario {scenario_id}: {desc}\n")

    return objects, T


def simulate_measurements(sensor, objects, n_timesteps, outlier_ratio=None):
    """Simulate the sensor measurements of the objects for all time steps, as the notebook cells do."""
    measurements = []
    for step in range(n_timesteps):
        meas = sensor.new_meas()
        if outlier_ratio is not None:
            meas = sensor.observe_false_positives(meas, outlier_ratio)
        for idx, obj in enumerate(objects):
            meas = sensor.observe_point(meas, [obj.pos[:, step]], radius=1., idx=idx)
        measurements.append(meas)
    return measurements


def mot_test_data(seed=42):
    """Make the data of Exercises 1.2 to 1.6 again, with a fixed seed and scenario version 1.

    The autograder tests use this data, so the tests do not depend on the seed or the
    scenario versions that you choose in the notebook. The data is made in the same order as
    in the notebook. Thus, with np.random.seed(42) and scenario version 1 in both scenario
    cells, the notebook has the same data. The state of np.random does not change.
    """
    rng_state = np.random.get_state()
    try:
        np.random.seed(seed)
        sensor = Sensor(np.pi/2. + np.pi/4., np.pi/2. - np.pi/4., 50)
        with contextlib.redirect_stdout(io.StringIO()):
            objects, n_timesteps = mot_scenario_single_target(1)
            objects_multi, _ = mot_scenario_multi_target(1)
        data = {
            "sensor": sensor,
            "n_timesteps": n_timesteps,
            "objects": objects,
            "objects_multi": objects_multi,
            "measurements": simulate_measurements(sensor, objects, n_timesteps),
            "measurements_outliers": simulate_measurements(sensor, objects, n_timesteps, .02),
            "measurements_multi": simulate_measurements(sensor, objects_multi, n_timesteps, .02),
        }
    finally:
        np.random.set_state(rng_state)
    return data
