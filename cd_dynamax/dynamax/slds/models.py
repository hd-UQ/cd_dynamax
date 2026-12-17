from fastprogress.fastprogress import progress_bar
from functools import partial
from jax import jit, lax
import jax.numpy as jnp
import jax.random as jr
from jax.tree_util import tree_map
from jaxtyping import Array, Float, PyTree
import tensorflow_probability.substrates.jax.distributions as tfd
from tensorflow_probability.substrates.jax.distributions import MultivariateNormalFullCovariance as MVN
from typing import Any, Optional, Tuple, Union
from typing_extensions import Protocol

from cd_dynamax.dynamax.ssm import SSM
from cd_dynamax.dynamax.linear_gaussian_ssm.models import LinearGaussianSSM
from cd_dynamax.dynamax.linear_gaussian_ssm.inference import lgssm_filter, lgssm_smoother, lgssm_posterior_sample
from cd_dynamax.dynamax.slds.inference import ParamsSLDS
from cd_dynamax.dynamax.linear_gaussian_ssm.inference import PosteriorGSSMFiltered, PosteriorGSSMSmoothed
from cd_dynamax.dynamax.parameters import ParameterProperties, ParameterSet
from cd_dynamax.dynamax.types import PRNGKey, Scalar
from cd_dynamax.dynamax.utils.bijectors import RealToPSDBijector
from cd_dynamax.dynamax.utils.distributions import MatrixNormalInverseWishart as MNIW
from cd_dynamax.dynamax.utils.distributions import NormalInverseWishart as NIW
from cd_dynamax.dynamax.utils.distributions import mniw_posterior_update, niw_posterior_update
from cd_dynamax.dynamax.utils.utils import pytree_stack, psd_solve

class SLDS(SSM):
    r"""Switching linear dynamical system with discrete regime $m_t$,
    continuous state $z_t$, emissions $y_t$ and optional inputs $u_t$,
    for $t = 0, \dots, T-1$:

    $$m_0 \sim \mathrm{Cat}(\pi), \qquad m_{t+1} \mid m_t \sim \mathrm{Cat}(A_{m_t})$$
    $$z_0 \mid m_0 \sim N(\mu_{m_0}, \Sigma_{m_0})$$
    $$z_{t+1} = F_{m_{t+1}} z_t + B_{m_{t+1}} u_t + b_{m_{t+1}} + q_t, \quad q_t \sim N(0, Q_{m_{t+1}})$$
    $$y_t = H_{m_t} z_t + D_{m_t} u_t + d_{m_t} + r_t, \quad r_t \sim N(0, R_{m_t})$$

    where $\pi$ is `initial_distribution`, $A_{m}$ is row $m$ of
    `transition_matrix`, and $\mu_m$, $\Sigma_m$ are `initial_mean[m]`,
    `initial_cov[m]`.

    The input $u_t$ (row `t` of `inputs`) is applied at time $t$: it enters the
    emission $y_t$ and the transition from $z_t$ to $z_{t+1}$. This is the
    standard discrete-time control form, matches a zero-order-hold
    discretization, and is the convention of `lgssm_filter`. The last row of
    `inputs` only enters the last emission.

    Note: `LinearGaussianSSM.sample` (`lgssm_joint_sample`) uses the other
    convention, $z_t = F z_{t-1} + B u_t + b$, so the two samplers produce
    different trajectories for the same non-zero inputs.
    """

    def __init__(
        self,
        num_states: int,
        state_dim: int,
        emission_dim: int,
        input_dim: int=1
    ):
        self.num_states = num_states
        self.state_dim = state_dim
        self.emission_dim = emission_dim
        self.input_dim = input_dim

    @property
    def emission_shape(self):
        return (self.emission_dim,)

    @property
    def inputs_shape(self):
        return (self.input_dim,) if self.input_dim > 0 else None

    def initial_distribution(
        self,
        params: ParamsSLDS,
        dstate = int
    ) -> tfd.Distribution:
        params = params.linear_gaussian
        return MVN(params.initial_mean[dstate], params.initial_cov[dstate])

    def transition_distribution(
        self,
        params: ParamsSLDS,
        dstate: int,
        cstate: Float[Array, "state_dim"],
        inputs: Optional[Float[Array, "ntime input_dim"]]=None
    ) -> tfd.Distribution:
        params = params.linear_gaussian
        inputs = inputs if inputs is not None else jnp.zeros(self.input_dim)
        dynamics_input_weights = params.dynamics_input_weights if params.dynamics_input_weights is not None else jnp.zeros((self.num_states, self.state_dim, self.input_dim))
        mean = params.dynamics_weights[dstate] @ cstate + dynamics_input_weights[dstate] @ inputs + params.dynamics_bias[dstate]
        return MVN(mean, params.dynamics_cov[dstate])

    def emission_distribution(
        self,
        params: ParamsSLDS,
        dstate: int,
        cstate: Float[Array, "state_dim"],
        inputs: Optional[Float[Array, "ntime input_dim"]]=None
    ) -> tfd.Distribution:
        params = params.linear_gaussian
        inputs = inputs if inputs is not None else jnp.zeros(self.input_dim)
        emission_input_weights = params.emission_input_weights if params.emission_input_weights is not None else jnp.zeros((self.num_states, self.emission_dim, self.input_dim))
        mean = params.emission_weights[dstate] @ cstate + emission_input_weights[dstate] @ inputs + params.emission_bias[dstate]
        return MVN(mean, params.emission_cov[dstate])

    def sample(
        self,
        params: ParamsSLDS,
        key: PRNGKey,
        num_timesteps: int,
        inputs: Optional[Float[Array, "num_timesteps input_dim"]]=None
    ) -> Tuple[Float[Array, "num_timesteps state_dim"],
            Float[Array, "num_timesteps emission_dim"]]:
        r"""Sample states $z_{1:T}$ and emissions $y_{1:T}$ given parameters $\theta$ and (optionally) inputs $u_{1:T}$.

        Args:
            params: model parameters $\theta$
            key: random number generator
            num_timesteps: number of timesteps $T$
            inputs: `inputs[t]` drives the observation at row `t` and, when
                present, the transition from row `t` to row `t + 1`.

        Returns:
            latent states and emissions

        """

        if not params.linear_gaussian.initialized: raise ValueError("ParamsSLDS must be initialized")


        def _step(prev_states, args):
            key, transition_input, observation_input = args
            key0, key1, key2 = jr.split(key, 3)
            dstate, cstate = prev_states
            dstate = jr.choice(key0, jnp.arange(self.num_states), p = params.discrete.transition_matrix[dstate,:])
            cstate = self.transition_distribution(
                params, dstate, cstate, transition_input
            ).sample(seed=key2)
            emission = self.emission_distribution(
                params, dstate, cstate, observation_input
            ).sample(seed=key1)
            return (dstate, cstate), (dstate, cstate, emission)

        # Sample the initial state
        key0, key1, key2, key = jr.split(key, 4)
        initial_input = tree_map(lambda x: x[0], inputs)
        initial_dstate = jr.choice(key0, jnp.arange(self.num_states), p = params.discrete.initial_distribution)
        initial_cstate = self.initial_distribution(params, initial_dstate).sample(seed=key1)
        initial_emission = self.emission_distribution(params, initial_dstate, initial_cstate, initial_input).sample(seed=key2)

        # Sample the remaining emissions and states
        next_keys = jr.split(key, num_timesteps - 1)
        transition_inputs = tree_map(lambda x: x[:-1], inputs)
        observation_inputs = tree_map(lambda x: x[1:], inputs)
        _, (next_dstates, next_cstates, next_emissions) = lax.scan(
            _step,
            (initial_dstate, initial_cstate),
            (next_keys, transition_inputs, observation_inputs),
        )

        # Concatenate the initial state and emission with the following ones
        expand_and_cat = lambda x0, x1T: jnp.concatenate((jnp.expand_dims(x0, 0), x1T))
        dstates = tree_map(expand_and_cat, initial_dstate, next_dstates)
        cstates = tree_map(expand_and_cat, initial_cstate, next_cstates)
        emissions = tree_map(expand_and_cat, initial_emission, next_emissions)
        return dstates, cstates, emissions
