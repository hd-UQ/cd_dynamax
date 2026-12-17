import jax.numpy as jnp
from tensorflow_probability.substrates.jax.distributions import (
    MultivariateNormalFullCovariance as MVN,
)


def normalize_emission_mask(emissions, emission_mask):
    """Broadcast an optional mask of observed time steps or coordinates."""
    if emission_mask is None:
        return None

    emission_shape = (len(emissions), 1) if emissions.ndim == 1 else emissions.shape
    emission_mask = jnp.asarray(emission_mask, dtype=bool)
    if emission_mask.shape == (len(emissions),):
        emission_mask = emission_mask[:, None]
    if emission_mask.shape not in ((len(emissions), 1), emission_shape):
        raise ValueError(
            "emission_mask must have shape (num_timesteps,), "
            "(num_timesteps, 1), or match emissions; "
            f"got {emission_mask.shape}."
        )
    return jnp.broadcast_to(emission_mask, emission_shape)


def mask_emission_covariance(cov, mask):
    """Keep the observed covariance block at a fixed shape for JAX scans."""
    observed_pairs = mask[:, None] & mask[None, :]
    # The independent missing coordinates give log N(0; 0, 1/(2*pi)) = 0.
    missing_variance = jnp.asarray(
        1.0 / (2.0 * jnp.pi), dtype=jnp.result_type(cov, 1.0)
    )
    return jnp.where(observed_pairs, cov, 0) + jnp.diag(~mask) * missing_variance


def gaussian_emission_log_prob(y, mean, cov, mask):
    """Score the observed coordinates of a Gaussian predictive distribution."""
    if mask is None:
        return MVN(mean, cov).log_prob(y)

    y = jnp.where(mask, y, 0)
    mean = jnp.where(mask, mean, 0)
    cov = mask_emission_covariance(cov, mask)
    return jnp.where(jnp.any(mask), MVN(mean, cov).log_prob(y), 0)
