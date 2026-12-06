"""Static urban air-to-ground channel. All excess losses and sigmas are in dB."""

import numpy as np


# Urban LoS sigmoid, using elevation in degrees (Alzenad et al., IEEE WCL 2018).
URBAN_A = 9.61
URBAN_B = 0.16
# Urban mean excess losses and conditional shadowing fits from Table II,
# 2 GHz column, Al-Hourani et al., GLOBECOM 2014, doi:10.1109/GLOCOM.2014.7037248.
# These empirical parameters are a proxy for the 3.5 GHz simulator.
LOS_MEAN_DB, NLOS_MEAN_DB = 1.0, 20.0
LOS_SIGMA_SCALE, LOS_SIGMA_DECAY = 10.39, 0.05
NLOS_SIGMA_SCALE, NLOS_SIGMA_DECAY = 29.6, 0.03


def parameters():
    return dict(environment="urban", los_a=URBAN_A, los_b=URBAN_B,
                mean_excess_loss_db=[LOS_MEAN_DB, NLOS_MEAN_DB],
                sigma_scale_db=[LOS_SIGMA_SCALE, NLOS_SIGMA_SCALE],
                sigma_decay_per_degree=[LOS_SIGMA_DECAY, NLOS_SIGMA_DECAY],
                excess_loss_fit_ghz=2.0, state_order=["LoS", "NLoS"])


def los_probability(elevation_deg):
    return 1.0 / (1.0 + URBAN_A * np.exp(-URBAN_B * (elevation_deg - URBAN_A)))


def urban_loss_db(position, ues, *, map_seed, channel_seed, site_index):
    """Sample the links for a physical XY grid site, independent of actor/UE order.

    A UE and a horizontal site share latent draws across heights and beam angles.
    Increasing height can clear a blocked path as its LoS probability rises.
    Separate sites use independent draws; this is a statistical map.
    """
    rng = np.random.default_rng(np.random.SeedSequence([channel_seed, map_seed, site_index]))
    ids = np.asarray([ue.id for ue in ues], dtype=np.intp)
    uniform = rng.random(len(ues))[ids]
    normal = rng.standard_normal(len(ues))[ids]
    rho = np.hypot([ue.x_m - position.x_u for ue in ues],
                   [ue.y_m - position.y_u for ue in ues])
    elevation = np.degrees(np.arctan2(position.h_u, rho))
    los = uniform < los_probability(elevation)
    sigma = np.where(los, LOS_SIGMA_SCALE * np.exp(-LOS_SIGMA_DECAY * elevation),
                     NLOS_SIGMA_SCALE * np.exp(-NLOS_SIGMA_DECAY * elevation))
    return np.where(los, LOS_MEAN_DB, NLOS_MEAN_DB) + sigma * normal
