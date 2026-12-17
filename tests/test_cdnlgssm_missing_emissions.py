import jax.numpy as jnp
import numpy as np
import pytest

from cd_dynamax import (
    ContDiscreteNonlinearGaussianSSM,
    EKFHyperParams,
    EnKFHyperParams,
    UKFHyperParams,
    cdnlgssm_filter,
)
from cd_dynamax.src.continuous_discrete_nonlinear_gaussian_ssm.cdnlgssm_utils import (
    LearnableLinear,
    LearnableMatrix,
)


@pytest.fixture
def problem():
    model = ContDiscreteNonlinearGaussianSSM(state_dim=2, emission_dim=3)
    params, _ = model.initialize()
    params = params._replace(
        emissions=params.emissions._replace(
            emission_function=LearnableLinear(
                weights=jnp.array([[1.0, 0.4], [0.2, -0.9], [-0.3, 0.8]]),
                bias=jnp.array([0.2, -0.1, 0.6]),
            ),
            emission_cov=LearnableMatrix(
                params=jnp.array([[0.5, 0.2, -0.1], [0.2, 0.8, 0.3], [-0.1, 0.3, 0.6]])
            ),
        )
    )
    times = jnp.array([[0.0], [0.1], [0.25]])
    emissions = jnp.array([[0.7, 0.9, -0.2], [0.2, -1.0, 0.4], [-0.3, 0.1, 0.5]])
    return model, params, times, emissions


@pytest.mark.parametrize(
    "hyperparams",
    [
        EKFHyperParams(),
        UKFHyperParams(),
        EnKFHyperParams(
            N_particles=12, perturb_measurements=False, inflation_delta=0.2
        ),
    ],
    ids=["iekf", "ukf", "enkf"],
)
def test_partial_mask_matches_reduced_observation_model(problem, hyperparams):
    _, params, times, emissions = problem
    observed = jnp.array([0, 2])
    timestep_mask = jnp.array([True, False, True])
    mask = timestep_mask[:, None] & jnp.array([True, False, True])
    h = params.emissions.emission_function
    R = params.emissions.emission_cov.params
    reduced_params = params._replace(
        emissions=params.emissions._replace(
            emission_function=LearnableLinear(h.weights[observed], h.bias[observed]),
            emission_cov=LearnableMatrix(R[jnp.ix_(observed, observed)]),
        )
    )
    options = dict(
        t_emissions=times, filter_hyperparams=hyperparams, num_iter=2, warn=False
    )
    posterior = cdnlgssm_filter(
        params,
        jnp.where(mask, emissions, jnp.nan),
        emission_mask=mask,
        output_fields=[
            "filtered_means",
            "filtered_covariances",
            "predicted_means",
            "predicted_covariances",
            "y_obs_pred_mean",
        ],
        **options,
    )
    reference = cdnlgssm_filter(
        reduced_params, emissions[:, observed], emission_mask=timestep_mask, **options
    )

    for field in ("filtered_means", "filtered_covariances"):
        np.testing.assert_allclose(
            getattr(posterior, field), getattr(reference, field), rtol=1e-5, atol=1e-6
        )
    np.testing.assert_allclose(
        posterior.marginal_loglik, reference.marginal_loglik, rtol=1e-6
    )
    np.testing.assert_allclose(
        posterior.filtered_means[1], posterior.predicted_means[0]
    )
    np.testing.assert_allclose(
        posterior.filtered_covariances[1], posterior.predicted_covariances[0]
    )
    assert posterior.y_obs_pred_mean.shape == emissions.shape
    np.testing.assert_allclose(
        posterior.y_obs_pred_mean[1, 1], h.f(posterior.predicted_means[0])[1], rtol=1e-6
    )


def test_enkf_skips_missing_measurements_with_perturbation_and_inflation(problem):
    _, params, times, emissions = problem
    options = dict(
        t_emissions=times,
        filter_hyperparams=EnKFHyperParams(N_particles=12, inflation_delta=0.2),
        output_fields=["filtered_ensembles", "predicted_ensembles", "posterior_extras"],
        warn=False,
    )
    posterior = cdnlgssm_filter(
        params,
        jnp.full_like(emissions, jnp.nan),
        emission_mask=jnp.zeros((len(emissions), 1), dtype=bool),
        **options,
    )
    np.testing.assert_array_equal(
        posterior.filtered_ensembles[1:], posterior.predicted_ensembles[:-1]
    )
    np.testing.assert_array_equal(posterior.posterior_extras["loglik_step"], 0)
    np.testing.assert_array_equal(posterior.posterior_extras["nis"], 0)
    assert posterior.marginal_loglik == 0

    all_observed = cdnlgssm_filter(
        params, emissions, emission_mask=jnp.ones(len(emissions), dtype=bool), **options
    )
    unmasked = cdnlgssm_filter(params, emissions, **options)
    np.testing.assert_allclose(
        all_observed.filtered_ensembles, unmasked.filtered_ensembles
    )
    np.testing.assert_allclose(all_observed.marginal_loglik, unmasked.marginal_loglik)


def test_enkf_ignores_missing_noiseless_sensor():
    model = ContDiscreteNonlinearGaussianSSM(state_dim=1, emission_dim=2)
    params, _ = model.initialize()
    params = params._replace(
        emissions=params.emissions._replace(
            emission_function=LearnableLinear(
                weights=jnp.ones((2, 1)), bias=jnp.zeros(2)
            ),
            emission_cov=LearnableMatrix(jnp.diag(jnp.array([0.0, 0.8]))),
        )
    )

    posterior = cdnlgssm_filter(
        params,
        emissions=jnp.array([[jnp.nan, 0.3]]),
        t_emissions=jnp.array([[0.0]]),
        emission_mask=jnp.array([[False, True]]),
        filter_hyperparams=EnKFHyperParams(N_particles=12, perturb_measurements=True),
        output_fields=[
            "filtered_means",
            "filtered_covariances",
            "y_ens_pred",
            "y_obs_ens_pred",
        ],
        warn=False,
    )

    assert jnp.isfinite(posterior.marginal_loglik)
    assert jnp.all(jnp.isfinite(posterior.filtered_means))
    assert jnp.all(jnp.isfinite(posterior.filtered_covariances))
    assert jnp.all(jnp.isfinite(posterior.y_obs_ens_pred))
    np.testing.assert_array_equal(
        posterior.y_obs_ens_pred[..., 0], posterior.y_ens_pred[..., 0]
    )
    assert jnp.any(posterior.y_obs_ens_pred[..., 1] != posterior.y_ens_pred[..., 1])


def test_model_methods_forward_emission_mask(problem):
    model, params, times, emissions = problem
    emissions = jnp.full_like(emissions, jnp.nan)
    mask = jnp.zeros(len(emissions), dtype=bool)
    posterior = model.filter(
        params, emissions, times, filter_type="EKF", emission_mask=mask, warn=False
    )
    smoothed = model.smoother(params, emissions, times, emission_mask=mask, warn=False)
    filtered, _ = model.filter_and_forecast(
        params,
        emissions,
        times,
        times[-1:] + 0.1,
        filter_type="EKF",
        emission_mask_filter=mask,
        warn=False,
    )

    assert posterior.marginal_loglik == 0
    assert (
        model.marginal_log_prob(
            params, emissions, times, emission_mask=mask, warn=False
        )
        == 0
    )
    assert smoothed.marginal_loglik == 0
    assert filtered.marginal_loglik == 0
    np.testing.assert_allclose(smoothed.filtered_means, posterior.filtered_means)
    np.testing.assert_allclose(
        filtered.filtered_covariances, posterior.filtered_covariances
    )
    with pytest.raises(ValueError, match="emission_mask must have shape"):
        model.filter(params, emissions, times, emission_mask=mask[:-1], warn=False)
