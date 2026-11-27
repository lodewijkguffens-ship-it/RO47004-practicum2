import numpy as np
from tqdm.notebook import tqdm

def run_pf(sensors, 
           measurements, 
           vehicles, 
           control_inputs, 
           map_,
           veh_init, 
           N, 
           n_timesteps,
           dt,
           INITIAL_POSITION_KNOWN, 
           frac_reinit,
           pf_init_around_state,
           pf_init_freespace,
           pf_predict_step,
           pf_update_step=None,
           reinit_particles=None):

    N_reinit = np.ceil(N * frac_reinit) # number of particles to reinitialize
    N_reinit = int(N_reinit)

    # -- initialize particle filter --
    if INITIAL_POSITION_KNOWN:
        # initial position known
        print('** informed initialization **\n')
        particles = pf_init_around_state(N, veh_init['x'], veh_init['y'],\
                                            veh_init['theta'])
    else:
        # init random on freespace
        print('** random initialization **\n')
        particles = pf_init_freespace(N, map_)

    assert particles.shape == (3,N)
    # -- run particle filtering --
    pf = {
        'predict' : [],
        'update' : [],
        'mean' : [],
        'cov' : []
        }

    for t in tqdm(range(n_timesteps)):
        sens = sensors[t]
        meas = measurements[t]
        veh = vehicles[t]

        ## Predict step: move the particles from time t-1 to time t with
        ## control input u_{t-1}, and add noise. At t = 0 the particles
        ## are already at time 0 (initialization), so there is no predict step.
        if t > 0:
            control_input = control_inputs[:,t-1]
            particles = pf_predict_step(particles, control_input, dt)
        assert particles.shape == (3,N)

        if reinit_particles is not None:
            particles = reinit_particles(particles, map_, N_reinit)

        ## store
        pf['predict'].append(particles)

        ## Update step: evaluate particle likelihood and resample
        if pf_update_step is not None:
            particles = pf_update_step(particles, meas, map_, sens)
        ## store
        pf['update'].append(particles)
        ## particle statistics
        assert particles.shape == (3,N)
        m_pos = np.mean(particles[:2,:], axis=1)
        S_pos = np.cov(particles[:2,:])

        ## store
        pf['mean'].append(m_pos)
        pf['cov'].append(S_pos)

    return pf
