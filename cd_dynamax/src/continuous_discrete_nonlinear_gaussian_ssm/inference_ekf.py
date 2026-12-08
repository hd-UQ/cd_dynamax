# JAX imports
import jax.numpy as jnp
import jax.random as jr
from jax import lax
from jax import jacfwd, jacrev
from jax.tree_util import tree_map

# Type annotations
from jaxtyping import Array, Float
from typing import NamedTuple, List, Optional, Tuple

# Distributions, compatible with JAX, from TensorFlow Probability
import tensorflow_probability.substrates.jax as tfp
import tensorflow_probability.substrates.jax.distributions as tfd
from tensorflow_probability.substrates.jax.distributions import (
    MultivariateNormalFullCovariance as MVN,
)

# Dynamax shared code
from cd_dynamax.dynamax.types import PRNGKey
from cd_dynamax.dynamax.utils.utils import psd_solve

# To avoid unnecessary redefinitions of code,
# We import those posterior filtering and smoothing equivalent classes that can be reused from dynamax
from cd_dynamax.dynamax.linear_gaussian_ssm.inference import (
    PosteriorGSSMFiltered,
    PosteriorGSSMSmoothed,
    validate_filtered_posterior_output_fields,
)

# Our codebase
# CDLGSSM forecasting definition is reused
from ..continuous_discrete_linear_gaussian_ssm.cdlgssm_utils import GSSMForecast

# CDNLGSSM specific param and function definitions
from .cdnlgssm_utils import ParamsCDNLGSSM

# Diffrax based diff-eq solver
from ..utils.diffrax_utils import diffeqsolve

# Debugging utilities
from ..utils.debug_utils import psd, lax_scan
from ..utils.gaussian_emissions import (
    gaussian_emission_log_prob,
    mask_emission_covariance,
    normalize_emission_mask,
)

tfb = tfp.bijectors

DEBUG = False


EKF_FILTER_OUTPUT_FIELDS = (
    "marginal_loglik",
    "filtered_means",
    "filtered_covariances",
    "predicted_means",
    "predicted_covariances",
    "y_pred_mean",
    "y_pred_cov",
    "y_obs_pred_mean",
    "y_obs_pred_cov",
)

#### Helper functions
# Helper functions --- from dynamax
_process_fn = lambda f, u: (lambda x, y: f(x)) if u is None else f
_process_input = lambda x, y: jnp.zeros((y, 1)) if x is None else x

#### CD-NLGSSM filtering: Extended Kalman Filter (EKF)


# Default EKF filtering hyperparameters, as class
class EKFHyperParams(NamedTuple):
    """Lightweight container for EKF hyperparameters."""

    dt_final: float = (
        1e-4  # Small dt_final for predicted mean and covariance at the end of sequence
    )
    state_order: str = "first"
    emission_order: str = "first"
    smooth_order: str = "first"
    cov_rescaling: float = 1.0
    diffeqsolve_settings: dict = {}
    dt_average: float = 0.1  # Average timestep for discrete state order, if applicable


## CD-NLGSSM filtering key functions: predict and condition_on
# Predict next mean and covariance, under EKF approximations
def _predict(
    m,
    P,  # Current mean and covariance
    params: ParamsCDNLGSSM,
    t0: Float,
    t1: Float,
    u,
    filter_hyperparams,
    warn: bool = True,
):
    r"""Predict next mean and covariance using EKF equations
        p(z_{t+1}) = N(z_{t+1} | m_{t+1}, P_{t+1})

        where the evolution of m and P are computed based on
            First order approximation to model SDE as in Equation 3.158
            Second order approximation to model SDE as in Equation 3.159

    Args:
        m (D_hid,): prior mean.
        P (D_hid,D_hid): prior covariance.
        params: CD-NLGSSM parameters, containing
            - dynamics RHS drift function
            - diffusion coefficient matrix L
            - Brownian covariance matrix Q
        t0: initial time-instant
        t1: final time-instant
        u (D_in,): inputs.
        filter_hyperparams: EKF hyperparameters
        warn: whether to issue warnings during prediction (e.g., PSD issues).

    Returns:
        mu_pred (D_hid,): predicted mean.
        Sigma_pred (D_hid,D_hid): predicted covariance.

    """

    # Predicted mean and covariance evolution
    # using the EKF state order approximations
    # following Sarkka thesis eq. 3.158
    def rhs_all(t, y, args):
        # Unpack state in y
        if filter_hyperparams.state_order in ["zeroth", "discrete"]:
            (m,) = y
        else:
            m, P = y

        # TODO: possibly time- and parameter-dependent functions
        f = params.dynamics.drift.f

        # Get time-varying parameters
        Qc_t = params.dynamics.diffusion_cov.f(m, u, t)
        L_t = (
            params.dynamics.diffusion_coefficient.f(m, u, t)
            * filter_hyperparams.cov_rescaling
        )

        # Evaluate the jacobian of the dynamics function
        # at current mean, inputs and time
        F_t = jacfwd(f)(m, u, t)

        # Different orders of EKF prediction
        if filter_hyperparams.state_order in ["zeroth", "discrete"]:
            # Mean evolution
            dmdt = f(m, u, t)
        elif filter_hyperparams.state_order == "first":
            # Mean evolution
            dmdt = f(m, u, t)
            # Covariance evolution
            dPdt = F_t @ P + P @ F_t.T + L_t @ Qc_t @ L_t.T
        elif filter_hyperparams.state_order == "second":
            # Evaluate the Hessian of the dynamics function
            # at current mean, inputs and time
            # Based on these recommendations https://jax.readthedocs.io/en/latest/notebooks/autodiff_cookbook.html#jacobians-and-hessians-using-jacfwd-and-jacrev
            H_t = jacfwd(jacrev(f))(m, u, t)

            # Mean evolution
            dmdt = f(m, u, t) + 0.5 * jnp.trace(H_t @ P)
            # Covariance evolution
            dPdt = F_t @ P + P @ F_t.T + L_t @ Qc_t @ L_t.T
        else:
            raise ValueError(
                "EKF filter_hyperparams.state_order = {} not implemented yet".format(
                    filter_hyperparams.state_order
                )
            )

        # Return appropriate derivatives
        if filter_hyperparams.state_order in ["zeroth", "discrete"]:
            # Only mean evolution
            return (dmdt,)
        else:
            # Mean and covariance evolution
            return (dmdt, dPdt)

    # Zero-th approach, only mean is pushed via RHS ODE
    if filter_hyperparams.state_order in ["zeroth", "discrete"]:
        # Initialize with mean only
        y0 = (m,)

        # Compute predicted mean, according to RHS ODE
        sol = diffeqsolve(
            rhs_all, t0=t0, t1=t1, y0=y0, **filter_hyperparams.diffeqsolve_settings
        )
        m_final = sol[0][-1]

        # Predicted covariance
        if filter_hyperparams.state_order == "zeroth":
            # For zeroth order, we use the timestep at each step
            dt = t1 - t0
        else:
            # For discrete state order, we use a user-specified average timestep
            # This maps us into a discrete setting where the deterministic dynamics still map from t0 to t1
            # but the same amount of noise is added after each measurement.
            dt = filter_hyperparams.dt_average

        # Covariance parameters at time t0
        Qc_t = params.dynamics.diffusion_cov.f(m, u, t0)
        L_t = (
            params.dynamics.diffusion_coefficient.f(m, u, t0)
            * filter_hyperparams.cov_rescaling
        )
        # Covariance update
        P_final = P + jnp.sqrt(dt) * L_t @ Qc_t @ L_t.T

    # Otherwise, both mean and covariance pushed via RHS ODE
    else:
        # Initialize both mean and covariance
        y0 = (m, P)

        # Compute predicted mean and covariance, via RHS SDE
        sol = diffeqsolve(
            rhs_all, t0=t0, t1=t1, y0=y0, **filter_hyperparams.diffeqsolve_settings
        )
        # Extract final mean and covariance
        m_final = sol[0][-1]
        P_final = sol[1][-1]

    # Return predicted mean and covariance
    return m_final, psd(P_final, warn=warn)


# Condition on a new observation, under EKF approximations
def _condition_on(
    m, P, h, H, R, u, y, t, num_iter, filter_hyperparams, warn: bool = True, mask=None
):
    r"""Condition a Gaussian potential on a new observation.
        where the update of m and P are computed based on
            First order approximation, as in Equation 3.59
                TODO: implement second order EKF, as in Equation 3.63

       $$p(z_t | y_t, u_t, y_{1:t-1}, u_{1:t-1})
            \propto p(z_t | y_{1:t-1}, u_{1:t-1}) p(y_t | z_t, u_t)
            = N(z_t | m, S) N(y_t | h_t(z_t, u_t), R_t)
            = N(z_t | mm, SS)$$
    where
            mm = m + K*(y - yhat) = mu_cond
            yhat = h(m, u)
            S = R + H(m,u) * P * H(m,u)'
            K = P * H(m, u)' * S^{-1}
            SS = P - K * S * K' = Sigma_cond

    **Note! This can be done more efficiently when R is diagonal.**

    Args:
        m (D_hid,): prior mean.
        P (D_hid,D_hid): prior covariance.
        h (Callable): emission function.
        H (Callable): Jacobian of emission function.
        R (D_obs,D_obs): emission covariance matrix.
        u (D_in,): inputs.
        y (D_obs,): observation.
        t () : time instant to condition on
        num_iter (int): number of re-linearizations around posterior for update step.
        mask: optional Boolean mask of observed coordinates at this time.

     Returns:
        mu_cond (D_hid,): filtered mean.
        Sigma_cond (D_hid,D_hid): filtered covariance.
    """

    if mask is not None:
        R = mask_emission_covariance(R, mask)

    # Define one step of EKF-linearization
    def _step(carry, _):
        # Unpack prior mean and covariance
        prior_mean, prior_cov = carry

        # Evaluate Jacobian at prior mean, inputs and time
        H_x = H(prior_mean, u, t)
        innovation = y - h(prior_mean, u, t)
        if mask is not None:
            H_x = jnp.where(mask[:, None], H_x, 0)
            innovation = jnp.where(mask, innovation, 0)
        # Compute EKF update matrix S
        S = psd(R + H_x @ prior_cov @ H_x.T, warn=warn)
        # Compute Kalman gain K
        K = psd_solve(S, H_x @ prior_cov).T

        # Compute posterior mean and covariance
        posterior_cov = psd(prior_cov - K @ S @ K.T, warn=warn)
        posterior_mean = prior_mean + K @ innovation
        # Return
        return (posterior_mean, posterior_cov), None

    # Initialize with current mean and covariance
    carry = (m, P)
    # Iterate EKF-linearization over posterior mean and covariance, via lax.scan
    (mu_cond, Sigma_cond), _ = lax_scan(_step, carry, jnp.arange(num_iter), debug=DEBUG)

    # Return computed sufficient statistics
    return mu_cond, psd(Sigma_cond, warn=warn)


def _emission_predicted_moments(m, P, h, H, u, t, warn: bool = True):
    """Compute the EKF Gaussian approximation to the predictive emission moments."""

    H_x = H(m, u, t)
    y_pred_mean = h(m, u, t)
    y_pred_cov = psd(H_x @ P @ H_x.T, warn=warn)
    return y_pred_mean, y_pred_cov


# EKF filtering main function
def extended_kalman_filter(
    params: ParamsCDNLGSSM,
    emissions: Float[Array, "ntime emission_dim"],
    t_emissions: Optional[Float[Array, "num_timesteps 1"]] = None,
    filter_hyperparams: EKFHyperParams = EKFHyperParams(),
    inputs: Optional[Float[Array, "ntime input_dim"]] = None,
    num_iter: int = 1,
    output_fields: Optional[List[str]] = [
        "filtered_means",
        "filtered_covariances",
        "predicted_means",
        "predicted_covariances",
    ],
    warn: bool = True,
    emission_mask: Optional[Array] = None,
) -> PosteriorGSSMFiltered:
    r"""Run an (iterated) extended Kalman filter
        to produce the marginal likelihood and filtered state estimates.

        Two implementations are available,
            based on first- and second-order approximations
                i.e. Algorithms 3.21 and 3.22 in Sarkka's thesis

    Args:
        params: CD-NLGSSM parameters, containing
            - dynamics RHS drift function
            - diffusion coefficient matrix L
            - Brownian covariance matrix Q
        emissions: observation sequence.
        t_emissions: continuous-time specific time instants of observations: if not None, it is an array
        filter_hyperparams: hyper-parameters of the EKF, related to the approximation order
        inputs: optional array of inputs.
        num_iter: number of linearizations around posterior for update step (default 1).
        output_fields: list of top-level posterior fields to return.
            Options:
            `"filtered_means"` (default)
            `"filtered_covariances"` (default)
            `"predicted_means"` (default)
            `"predicted_covariances"` (default)
            `"marginal_loglik"`
            `"y_pred_mean"`
            `"y_pred_cov"`
            `"y_obs_pred_mean"`
            `"y_obs_pred_cov"`
        warn: whether to issue warnings during filtering (e.g., PSD issues).
        emission_mask: optional Boolean mask of observed emissions with shape
            `(num_timesteps,)`, `(num_timesteps, 1)`, or `emissions.shape`.
            Masked entries may contain NaN. Predictive emission outputs retain all coordinates.

    Returns:
        filtered_posterior: posterior object.

    """

    # Figure out timestamps, as vectors to scan over
    validate_filtered_posterior_output_fields(
        "extended_kalman_filter", output_fields, EKF_FILTER_OUTPUT_FIELDS
    )
    emission_mask = normalize_emission_mask(emissions, emission_mask)

    # Figure out timestamps, as vectors to scan over
    # t_emissions is of shape num_timesteps \times 1
    # t0 and t1 are num_timesteps \times 0
    if t_emissions is not None:
        num_timesteps = t_emissions.shape[0]
        t0 = tree_map(lambda x: x[:, 0], t_emissions)
        t1 = tree_map(
            lambda x: jnp.concatenate(
                (
                    t_emissions[1:, 0],
                    jnp.array(
                        [t_emissions[-1, 0] + filter_hyperparams.dt_final]
                    ),  # NB: t_{N+1} is simply t_{N}+dt_final
                )
            ),
            t_emissions,
        )
    else:
        num_timesteps = len(emissions)
        t0 = jnp.arange(num_timesteps)
        t1 = jnp.arange(1, num_timesteps + 1)

    # Set-up indexing
    t0_idx = jnp.arange(num_timesteps)

    # Process inputs
    inputs = _process_input(inputs, num_timesteps)

    # First order EKF update implemented for now
    # Collect emission function
    h = params.emissions.emission_function.f
    # Compute its Jacobian
    H = jacfwd(h)

    # Define one step of EKF filtering
    def _step(carry, args):
        # Unpack the inputs
        ll, pred_mean, pred_cov = carry
        t0, t1, t0_idx = args

        # Get parameters and inputs for time t0
        u = inputs[t0_idx]
        y = emissions[t0_idx]
        mask = None if emission_mask is None else emission_mask[t0_idx]
        R = params.emissions.emission_cov.f(None, u, t0)

        y_pred_mean, y_pred_cov = _emission_predicted_moments(
            pred_mean, pred_cov, h, H, u, t0, warn=warn
        )
        y_obs_pred_mean = y_pred_mean
        y_obs_pred_cov = psd(y_pred_cov + R, warn=warn)

        # Log likelihood increment under the Gaussianized predictive emission model.
        ll += gaussian_emission_log_prob(
            jnp.atleast_1d(y), y_obs_pred_mean, y_obs_pred_cov, mask
        )

        # Condition on this emission
        filtered_mean, filtered_cov = _condition_on(
            pred_mean,
            pred_cov,
            h,
            H,
            R,
            u,
            y,
            t0,
            num_iter,
            filter_hyperparams,
            warn=warn,
            mask=mask,
        )

        # Predict the next state based on EKF approximations
        pred_mean, pred_cov = _predict(
            filtered_mean,
            filtered_cov,
            params,
            t0,
            t1,
            u,
            filter_hyperparams,
            warn=warn,
        )

        # Build carry and output states
        carry = (ll, pred_mean, pred_cov)
        outputs = {
            "filtered_means": filtered_mean,
            "filtered_covariances": filtered_cov,
            "predicted_means": pred_mean,
            "predicted_covariances": pred_cov,
            "y_pred_mean": y_pred_mean,
            "y_pred_cov": y_pred_cov,
            "y_obs_pred_mean": y_obs_pred_mean,
            "y_obs_pred_cov": y_obs_pred_cov,
        }
        outputs = {key: val for key, val in outputs.items() if key in output_fields}

        # Return carry and outputs
        return carry, outputs

    # Initialize carry with initial distribution
    carry = (0.0, params.initial.mean.f(), params.initial.cov.f())
    # Run the extended Kalman filter, via lax.scan
    (ll, *_), outputs = lax_scan(_step, carry, (t0, t1, t0_idx), debug=DEBUG)
    # Build and return posterior object
    outputs = {"marginal_loglik": ll, **outputs}
    posterior_filtered = PosteriorGSSMFiltered(
        **outputs,
    )
    return posterior_filtered


# Iterated-EKF filtering: multiple linearizations around posterior
def iterated_extended_kalman_filter(
    params: ParamsCDNLGSSM,
    emissions: Float[Array, "ntime emission_dim"],
    t_emissions: Optional[Float[Array, "num_timesteps 1"]] = None,
    filter_hyperparams: EKFHyperParams = EKFHyperParams(),
    inputs: Optional[Float[Array, "ntime input_dim"]] = None,
    num_iter: int = 2,
    output_fields: Optional[List[str]] = [
        "filtered_means",
        "filtered_covariances",
        "predicted_means",
        "predicted_covariances",
    ],
    warn: bool = True,
    emission_mask: Optional[Array] = None,
) -> PosteriorGSSMFiltered:
    r"""Run an iterated extended Kalman filter
        to produce the marginal likelihood and filtered state estimates.

        It simply calls the extended_kalman_filter multiple times,
        re-linearizing around the posterior from the previous iteration.

    Args:
        params: CD-NLGSSM parameters, containing
            - dynamics RHS drift function
            - diffusion coefficient matrix L
            - Brownian covariance matrix Q
        emissions: observation sequence.
        t_emissions: continuous-time specific time instants of observations: if not None, it is an array
        filter_hyperparams: hyper-parameters of the EKF, related to the approximation order
        inputs: optional array of inputs.
        num_iter: number of linearizations around posterior for update step (default 2).
        output_fields: list of top-level posterior fields to return.
            Options:
            `"filtered_means"` (default)
            `"filtered_covariances"` (default)
            `"predicted_means"` (default)
            `"predicted_covariances"` (default)
            `"marginal_loglik"`
            `"y_pred_mean"`
            `"y_pred_cov"`
            `"y_obs_pred_mean"`
            `"y_obs_pred_cov"`
        warn: whether to issue warnings during filtering (e.g., PSD issues).
        emission_mask: optional Boolean mask of observed emissions, as in
            `extended_kalman_filter`.
    Returns:
        post: posterior object.

    """

    # Run the extended Kalman filter, iteratively for num_iter times
    filtered_posterior = extended_kalman_filter(
        params,
        emissions,
        t_emissions,
        filter_hyperparams,
        inputs,
        num_iter,
        output_fields,
        warn=warn,
        emission_mask=emission_mask,
    )
    return filtered_posterior


# EKF smoothing equations, in continuous-discrete setting
def _smooth(
    m_filter,
    P_filter,  # Filtered mean and covariance
    m_smooth,
    P_smooth,  # Smoothed mean and covariance
    params: ParamsCDNLGSSM,
    t0: Float,
    t1: Float,
    u: Float[Array, " D_in"],
    filter_hyperparams: EKFHyperParams = EKFHyperParams(),
    warn: bool = True,
):
    r"""Smooth the next mean and covariance using EKF smoothing equations
        where the evolution of m and P are computed based on
            First order smoothing approximation
                as in Algorithm 3.23 in Sarkka

    Args:
        m_filter (D_hid,): filtered mean at t1.
        P_filter (D_hid,D_hid): filtered covariance at t1.
        m_smooth (D_hid,): smooth mean at t1.
        P_smooth (D_hid,D_hid): smoothed covariance at t1.
        params: CD-NLGSSM parameters, containing
            - dynamics RHS drift function
            - diffusion coefficient matrix L
            - Brownian covariance matrix Q
        t0: initial time-instant
        t1: final time-instant
        u (D_in,): inputs.
            NB: these are currently ignored, need to incorporate them in the dynamics RHS
        filter_hyperparams: EKF hyperparameters
        warn: whether to issue warnings during smoothing (e.g., PSD issues).

    Returns:
        mu_smooth (D_hid,): smoothed mean at t0.
        Sigma_smooth (D_hid,D_hid): smoothed covariance at t0.
    """

    # Initialize
    y0 = (m_smooth, P_smooth)

    # Smoothed mean and covariance evolution
    # by using the EKF state order approximations
    def rhs_all(t, y, args):
        # Unpack state in y and args
        m_smooth, P_smooth = y
        m_filter, P_filter = args

        f = params.dynamics.drift.f
        # Get time-varying parameters
        Qc_t = params.dynamics.diffusion_cov.f(m_filter, u, t)
        L_t = (
            params.dynamics.diffusion_coefficient.f(m_filter, u, t)
            * filter_hyperparams.cov_rescaling
        )

        # following Sarkka thesis eq. 3.163
        if filter_hyperparams.smooth_order == "first":
            # Evaluate the jacobian of the dynamics function at m and inputs
            F_t = jacfwd(f)(m_filter, u, t)

            """
            # Direct implementation of Equations 3.163
            # Auxiliary matrix, used in both mean and covariance
            # Inverse product computed via psd_solve
            aux_matrix=psd_solve(P_filter, (P_filter @ F_t.T + L_t @ Qc_t @ L_t.T))

            # Mean evolution
            dmsmoothdt = f(m_filter,u,t) + aux_matrix.T @ (m_smooth-m_filter)
            # Covariance evolution
            dPsmoothdt = aux_matrix.T @ P_smooth + P_smooth @ aux_matrix - L_t @ Qc_t @ L_t.T
            """
            # Revised implementation,
            # where we avoid numerical P @ P^{-1} computations

            # Auxiliary matrix, used in both mean and covariance
            # Inverse product computed via psd_solve
            aux_matrix = psd_solve(P_filter, L_t @ Qc_t @ L_t.T).T

            # Mean evolution
            dmsmoothdt = f(m_filter, u, t) + (F_t + aux_matrix) @ (m_smooth - m_filter)
            # Covariance evolution
            dPsmoothdt = (
                (F_t + aux_matrix) @ P_smooth
                + P_smooth @ (F_t + aux_matrix).T
                - L_t @ Qc_t @ L_t.T
            )

        else:
            raise ValueError(
                "EKF filter_hyperparams.smooth_order = {} not implemented yet".format(
                    filter_hyperparams.smooth_order
                )
            )

        return (dmsmoothdt, dPsmoothdt)

    # We solve the rhs in reverse:
    # from t1 to t0, BUT y0 contains initial conditions at t1
    sol = diffeqsolve(
        rhs_all,
        t0=t0,
        t1=t1,
        y0=y0,
        reverse=True,
        args=(m_filter, P_filter),
        **filter_hyperparams.diffeqsolve_settings,
    )
    # Extract and return smoothed mean and covariance, ensure PSD covariance
    m_smooth, P_smooth = sol[0][-1], psd(sol[1][-1], warn=warn)
    return m_smooth, P_smooth


# CD-NLGSSM smoother: Extended Kalman Smoother
def extended_kalman_smoother(
    params: ParamsCDNLGSSM,
    emissions: Float[Array, "ntime emission_dim"],
    filter_hyperparams: EKFHyperParams = EKFHyperParams(),
    t_emissions: Optional[Float[Array, "num_timesteps 1"]] = None,
    filtered_posterior: Optional[PosteriorGSSMFiltered] = None,
    inputs: Optional[Float[Array, "ntime input_dim"]] = None,
    warn: bool = True,
    emission_mask: Optional[Array] = None,
) -> PosteriorGSSMSmoothed:
    r"""Run forward-filtering, backward-smoother based on extended Kalman equations,
        to produce the smoothed state estimates.
            as described in Algorithm 3.23 in Sarkka's thesis

    Args:
        params: CD-NLGSSM parameters, containing
            - dynamics RHS drift function
            - diffusion coefficient matrix L
            - Brownian covariance matrix Q
        emissions: observation sequence.
        filter_hyperparams: hyper-parameters of the EKF, related to the approximation order
        t_emissions: continuous-time specific time instants of observations: if not None, it is an array
        filtered_posterior: optional output from filtering step.
        inputs: optional array of inputs.
        warn: whether to issue warnings during smoothing (e.g., PSD issues).
        emission_mask: optional Boolean mask of observed emissions, used when
            computing the filtered posterior.

    Returns:
        post: posterior object.

    """

    # Figure out timestamps, as vectors to scan over
    # t_emissions is of shape num_timesteps \times 1
    # t0 and t1 are num_timesteps-1 \times 0
    if t_emissions is not None:
        num_timesteps = t_emissions.shape[0]
        t0 = tree_map(lambda x: x[0:-1, 0], t_emissions)
        t1 = tree_map(lambda x: x[1:, 0], t_emissions)
    else:
        num_timesteps = len(emissions)
        t0 = jnp.arange(num_timesteps - 1)
        t1 = jnp.arange(1, num_timesteps)

    # Indices for inputs and emissions
    t0_idx = jnp.arange(num_timesteps - 1)

    # Get filtered EKF posterior
    if filtered_posterior is None:
        # Run the extended Kalman filter first
        filtered_posterior = extended_kalman_filter(
            params,
            emissions,
            t_emissions=t_emissions,
            filter_hyperparams=filter_hyperparams,
            inputs=inputs,
            warn=warn,
            emission_mask=emission_mask,
        )
    # Extract filtered sufficient statistics
    ll = filtered_posterior.marginal_loglik
    filtered_means = filtered_posterior.filtered_means
    filtered_covs = filtered_posterior.filtered_covariances

    # Process inputs
    inputs = _process_input(inputs, num_timesteps)

    # Run the smoother backward in time
    def _step(carry, args):
        # Unpack the inputs
        smoothed_mean_next, smoothed_cov_next = carry
        t0, t1, t0_idx, filtered_mean, filtered_cov = args

        # Smooth mean and covariance based on continuous-time solution
        smoothed_mean, smoothed_cov = _smooth(
            m_filter=filtered_mean,
            P_filter=filtered_cov,  # Filtered
            m_smooth=smoothed_mean_next,
            P_smooth=smoothed_cov_next,  # Smoothed
            params=params,
            t0=t0,
            t1=t1,
            u=inputs[t0_idx],
            filter_hyperparams=filter_hyperparams,
            warn=warn,
        )

        # Return carry and outputs
        return (smoothed_mean, smoothed_cov), (smoothed_mean, smoothed_cov)

    # Run the extended Kalman smoother via lax.scan, using reverse mode
    _, (smoothed_means, smoothed_covs) = lax.scan(
        _step,
        (filtered_means[-1], filtered_covs[-1]),
        (t0, t1, t0_idx, filtered_means[:-1], filtered_covs[:-1]),
        reverse=True,
    )

    # Concatenate the arrays
    smoothed_means = jnp.vstack((smoothed_means, filtered_means[-1][None, ...]))
    smoothed_covs = jnp.vstack((smoothed_covs, filtered_covs[-1][None, ...]))

    # Return posterior object
    return PosteriorGSSMSmoothed(
        marginal_loglik=ll,
        filtered_means=filtered_means,
        filtered_covariances=filtered_covs,
        smoothed_means=smoothed_means,
        smoothed_covariances=smoothed_covs,
    )


# Iterated-EKF smoothing: multiple linearizations around posterior
def iterated_extended_kalman_smoother(
    params: ParamsCDNLGSSM,
    emissions: Float[Array, "ntime emission_dim"],
    filter_hyperparams: EKFHyperParams = EKFHyperParams(),
    t_emissions: Optional[Float[Array, "num_timesteps 1"]] = None,
    num_iter: int = 2,
    inputs: Optional[Float[Array, "ntime input_dim"]] = None,
    warn: bool = True,
    emission_mask: Optional[Array] = None,
) -> PosteriorGSSMSmoothed:
    r"""Run an iterated extended Kalman smoother (IEKS).

    Args:
        params: CD-NLGSSM parameters, containing
            - dynamics RHS drift function
            - diffusion coefficient matrix L
            - Brownian covariance matrix Q
        emissions: observation sequence.
        filter_hyperparams: EKFHyperParams = EKFHyperParams(),
        t_emissions: continuous-time specific time instants of observations: if not None, it is an array
        num_iter: number of linearizations around posterior for update step (default 2).
        inputs: optional array of inputs.
        warn: whether to issue warnings during smoothing (e.g., PSD issues).
        emission_mask: optional Boolean mask of observed emissions, as in
            `extended_kalman_filter`.

    Returns:
        post: posterior object.

    """

    def _step(carry, _):
        # Relinearize around smoothed posterior from previous iteration
        smoothed_prior = carry
        smoothed_posterior = extended_kalman_smoother(
            params,
            emissions,
            filter_hyperparams,
            t_emissions,
            smoothed_prior,
            inputs,
            warn=warn,
        )
        return smoothed_posterior, None

    # TODO: replace single call with _step
    print(
        "WARNING: We are not running iterated_EKF, until we figure out how to scan over _steps with different input-output carry variables"
    )
    smoothed_posterior = extended_kalman_smoother(
        params,
        emissions,
        filter_hyperparams,
        t_emissions,
        None,
        inputs,
        warn=warn,
        emission_mask=emission_mask,
    )

    return smoothed_posterior


# CD-NLGSSM Posterior Sampling function: Extended Kalman Posterior Sample
def extended_kalman_posterior_sample(
    key: PRNGKey,
    params: ParamsCDNLGSSM,
    emissions: Float[Array, "ntime emission_dim"],
    filter_hyperparams: EKFHyperParams = EKFHyperParams(),
    t_emissions: Optional[Float[Array, "num_timesteps 1"]] = None,
    inputs: Optional[Float[Array, "ntime input_dim"]] = None,
    warn: bool = True,
) -> Float[Array, "ntime state_dim"]:
    r"""Run forward-filtering, backward-sampling to draw samples.

    Args:
        key: random number key.
        params: CD-NLGSSM parameters, containing
            - dynamics RHS drift function
            - diffusion coefficient matrix L
            - Brownian covariance matrix Q
        emissions: observation sequence.
        t_emissions: continuous-time specific time instants of observations: if not None, it is an array
        inputs: optional array of inputs
        warn: whether to issue warnings during filtering (e.g., PSD issues).

    Returns:
        Float[Array, "ntime state_dim"]: one sample of $z_{1:T}$ from the posterior distribution on latent states.

    """
    # Figure out timestamps, as vectors to scan over
    # t_emissions is of shape num_timesteps \times 1
    # t0 and t1 are num_timesteps \times 0
    if t_emissions is not None:
        num_timesteps = t_emissions.shape[0]
        t0 = tree_map(lambda x: x[:, 0], t_emissions)
        t1 = tree_map(
            lambda x: jnp.concatenate(
                (
                    t_emissions[1:, 0],
                    jnp.array([t_emissions[-1, 0] + filter_hyperparams.dt_final]),
                )  # NB: t_{N+1} is simply t_{N}+dt_final
            ),
            t_emissions,
        )
    else:
        num_timesteps = len(emissions)
        t0 = jnp.arange(num_timesteps)
        t1 = jnp.arange(1, num_timesteps + 1)

    # Indices for inputs and emissions
    t0_idx = jnp.arange(num_timesteps)

    # Get filtered posterior
    filtered_posterior = extended_kalman_filter(
        params, emissions, t_emissions, inputs=inputs, warn=warn
    )
    # Extract filtered sufficient statistics
    filtered_means = filtered_posterior.filtered_means
    filtered_covs = filtered_posterior.filtered_covariances

    # Dynamics functions and their Jacobians
    f = params.dynamics_function
    F = jacfwd(f)
    f, F = (_process_fn(fn, inputs) for fn in (f, F))

    # Process inputs
    inputs = _process_input(inputs, num_timesteps)

    # Define one step of backward sampling
    def _step(carry, args):
        # Unpack the inputs
        next_state = carry
        key, t0, t1, t0_idx, filtered_mean, filtered_cov = args

        # Get parameters and inputs for time t0
        u = inputs[t0_idx]
        Q = params.dynamics.diffusion_cov.f(filtered_mean, u, t0)

        # Condition on next state
        smoothed_mean, smoothed_cov = _condition_on(
            filtered_mean, filtered_cov, f, F, Q, u, next_state, t0, 1, warn=warn
        )
        # Sample state at time t0
        state = MVN(smoothed_mean, smoothed_cov).sample(seed=key)

        # Return carry and outputs
        return state, state

    # Split key for sampling last state
    key, this_key = jr.split(key, 2)

    # Sample last state from filtered distribution
    last_state = MVN(filtered_means[-1], filtered_covs[-1]).sample(seed=this_key)

    # Run the extended Kalman smoother, in reverse mode
    _, states = lax.scan(
        _step,
        last_state,
        (
            jr.split(key, num_timesteps - 1),
            t0,
            t1,
            t0_idx,
            filtered_means[:-1],
            filtered_covs[:-1],
        ),
        reverse=True,
    )

    # Concatenate the sampled states and return
    return jnp.vstack([states, last_state])


# CD-NLGSSM forecast function: Extended Kalman Filter Forecast
def forecast_extended_kalman_filter(
    params: ParamsCDNLGSSM,
    init_forecast: tfd.Distribution,
    t_init: Float[Array, "1 1"],
    t_forecast: Float[Array, "num_timesteps 1"],
    filter_hyperparams: EKFHyperParams = EKFHyperParams(),
    inputs: Optional[Float[Array, "ntime input_dim"]] = None,
    output_fields: Optional[List[str]] = [
        "forecasted_state_means",
        "forecasted_state_covariances",
    ],
    warn: bool = True,
) -> GSSMForecast:
    r"""Run an extended Kalman filter to forecast states
        Two implementations are available,
        based on first- and second-order approximations
            i.e. Algorithms 3.21 and 3.22 in Sarkka's thesis

    Args:
        params: CD-NLGSSM parameters, containing
            - dynamics RHS drift function
            - diffusion coefficient matrix L
            - Brownian covariance matrix Q
        init_forecast: initial distribution to forecast with.
        t_init: time-instant of the initial condition of forecast
        t_forecast: continuous-time specific time instants to forecast
        filter_hyperparams: hyper-parameters of the EKF, related to the approximation order
        inputs: optional array of inputs.
        output_fields: list of fields to return.
            Options:
            `"forecasted_state_means"` (default)
            `"forecasted_state_covariances"` (default)
        warn: whether to issue warnings (e.g., about PSD issues)

    Returns:
        forecast: forecast object.

    """

    # Figure out timestamps, as vectors to scan over
    # t_forecast is of shape num_timesteps \times 1
    # t0 and t1 are num_timesteps \times 0
    if t_forecast is not None:
        num_timesteps = t_forecast.shape[0]
        t0 = tree_map(
            lambda x: jnp.concatenate((t_init, t_forecast[:-1, 0])),
            t_forecast,
        )
        t1 = tree_map(lambda x: x[:, 0], t_forecast)
    else:
        raise ValueError("t_forecast must be provided for forecasting")

    # Set-up indexing and inputs
    t0_idx = jnp.arange(num_timesteps)
    inputs = _process_input(inputs, num_timesteps)

    # Define one step of EKF forecasting
    def _step(carry, args):
        # Unpack the inputs
        current_state_mean, current_state_cov = carry
        t0, t1, t0_idx = args

        # Predict the next state based on EKF
        pred_state_mean, pred_state_cov = _predict(
            current_state_mean,
            current_state_cov,
            params,
            t0,
            t1,
            inputs[t0_idx],  # Inputs impact state at t0
            filter_hyperparams,
            warn=warn,
        )

        # Build carry and output states
        carry = (pred_state_mean, pred_state_cov)
        outputs = {
            "forecasted_state_means": pred_state_mean,
            "forecasted_state_covariances": pred_state_cov,
        }
        outputs = {key: val for key, val in outputs.items() if key in output_fields}

        return carry, outputs

    # Initialize the state,
    # based on provided initial distribution's mean and covariance
    carry = (init_forecast.mean(), init_forecast.covariance())
    # Run the extended Kalman filter, via lax.scan
    _, outputs = lax_scan(_step, carry, (t0, t1, t0_idx), debug=DEBUG)

    # Build the forecast object
    forecast = GSSMForecast(
        **outputs,
    )
    return forecast


# CD-NLGSSM emission function: Emissions from EKF linearization
def emissions_extended_kalman_filter(
    params: ParamsCDNLGSSM,
    t_states: Float[Array, "num_timesteps 1"],
    state_means: Float[Array, "num_timesteps state_dim"],
    state_covs: Optional[Float[Array, "num_timesteps state_dim state_dim"]] = None,
    inputs: Optional[Float[Array, "num_timesteps input_dim"]] = None,
    filter_hyperparams: EKFHyperParams = EKFHyperParams(),
    warn: bool = True,
) -> Tuple[
    Float[Array, "num_timesteps emission_dim"],
    Optional[Float[Array, "num_timesteps emission_dim emission_dim"]],
]:
    r"""Compute the emissions corresponding to
        the EKF linearization of the CD-NLGSSM model.

    Args:
        params: CD-NLGSSM parameters, containing
            - dynamics RHS drift function
            - diffusion coefficient matrix L
            - Brownian covariance matrix Q
        t_states: continuous-time specific time instants of states
        state_means: state means at time instants t_states, always required
        state_covs: state covariances at time instants t_states, optional
            - if None, then we assume that the states are point estimates, and simply push through emission function
        inputs: optional array of inputs, of shape (1 + num_timesteps) \times input_dim
            - The extra input is needed for the initial emission, i.e., it should be at time t_init
        filter_hyperparams: hyper-parameters of the filter
        warn: whether to issue warnings (e.g., about PSD issues)

    Returns:
        emissions_mean: mean of emissions
        emissions_covariance: covariance of emissions, if available

    """

    # Figure out timestamps, as vectors to scan over
    # t_states is of shape num_timesteps \times 1
    # t0 and t1 are num_timesteps \times 0
    if t_states is not None:
        num_timesteps = t_states.shape[0]
        t0 = tree_map(lambda x: x[:, 0], t_states)
    else:
        raise ValueError("t_states must be provided for forecasting")

    # Set-up indexing and inputs
    t0_idx = jnp.arange(num_timesteps)
    inputs = _process_input(inputs, num_timesteps)

    # First order EKF update implemented for now
    # Emission function
    h = params.emissions.emission_function.f
    # Its Jacobian
    H = jacfwd(h)

    # Define one step of EKF emissions
    def _step(carry, args):
        # Unpack the inputs
        state_mean, state_cov, t0, t0_idx = args

        # Emission covariance
        R = params.emissions.emission_cov.f(None, inputs[t0_idx], t0)
        # Push the state through the emission function
        emission_mean = h(state_mean, inputs[t0_idx], t0)

        # Emission covariance, according to first order EKF update
        # Evaluate Jacobian at state mean, inputs and time
        H_x = H(state_mean, inputs[t0_idx], t0)
        # Compute emission covariance
        if state_cov is None:
            emission_cov = R
        else:
            emission_cov = psd(H_x @ state_cov @ H_x.T + R, warn=warn)

        # Return carry and output states
        return (state_mean, state_cov), (emission_mean, emission_cov)

    # Initialize the state,
    # based on provided initial distribution's mean and covariance
    carry = (state_means[0], state_covs[0])
    # Run the Extended Kalman filter, via lax.scan
    _, (emissions_mean, emissions_covariance) = lax_scan(
        _step, carry, (state_means, state_covs, t0, t0_idx), debug=DEBUG
    )  # type: ignore

    # Return emissions mean and covariance
    return emissions_mean, emissions_covariance
