# Copyright 2023 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS-IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Loss functions (and terms for use in loss functions) used for weather."""

from typing import Mapping, Optional

import chex
import xarray
from graphcast import xarray_tree
from jax.scipy.linalg import solve_triangular
from typing_extensions import Protocol
import numpy as np
import jax.numpy as jnp


# (total loss per sample, loss per variable per sample)
LossAndDiagnostics = tuple[xarray.DataArray, xarray.Dataset]

# (total loss per sample, loss per channel per sample)
StackedLossAndDiagnostics = tuple[chex.Array, chex.Array]


class LossFunction(Protocol):
  """A loss function.

  This is a protocol so it's fine to use a plain function which 'quacks like'
  this. This is just to document the interface.
  """

  def __call__(self,
               predictions: xarray.Dataset,
               targets: xarray.Dataset,
               **optional_kwargs) -> LossAndDiagnostics:
    """Computes a loss function.

    Args:
      predictions: Dataset of predictions.
      targets: Dataset of targets.
      **optional_kwargs: Implementations may support extra optional kwargs.

    Returns:
      loss: A DataArray with dimensions ('batch',) containing losses for each
        element of the batch. These will be averaged to give the final
        loss, locally and across replicas.
      diagnostics: Mapping of additional quantities to log by name alongside the
        loss. These will will typically correspond to terms in the loss. They
        should also have dimensions ('batch',) and will be averaged over the
        batch before logging.
    """

def stacked_mse(
    predictions: chex.Array,
    targets: chex.Array,
    weights: Optional[chex.Array | None] = None,
    binary_mask: Optional[chex.Array | None] = None,
    use_mahalanobis_loss: Optional[bool] = False,
    covariance: Optional[chex.Array | None] = None,
    covariance_cholesky_factor_L: Optional[chex.Array | None] = None,
) -> StackedLossAndDiagnostics:
    """A very streamlined MSE loss function
    preserves final channel dimension

    Returns:
        loss_per_sample (chex.Array): total loss per sample within batch
        loss_per_sample_channel (chex.Array): total loss per channel and per sample

    """
    def mahalanobis_loss(pred, target, L):
        """
        pred, target:
        L: [ch, ch] (global) OR [lat, lon, ch, ch] (spatially-varying)
            (lower triangular component of the cholesky decomp of cov)

        Returns:
            mahalanobis_sq: [batch, lat, lon, ch]
            cov_invalid: [lat, lon] bool, True where L was NaN (e.g. land /
                missing-data grid cells) and had to be substituted with the
                identity to compute a finite (but meaningless) result there.
                Callers must mask these locations out explicitly -- see the
                comment below on why the loss *value* alone can't be trusted
                to signal this anymore.
        """
        diff = pred - target  # shape: [(b)atch, lat, lon, (ch)annels]
        b, nlat, nlon, ch = diff.shape
        eye = jnp.eye(ch, dtype=L.dtype)

        # Check if L is spatially varying
        if L.ndim == 4: # [lat, lon, ch, ch]
            # Some grid cells (e.g. land / missing-data locations) can have
            # NaN entries in L. Inverting those unconditionally and only
            # masking the resulting loss *value* downstream still leaks NaN
            # into the gradient: jax.grad(where(mask, f(x), 0)) computes
            # mask * grad(f(x)), and 0 * nan == nan. Since parameters are
            # shared across every grid cell, one poisoned cell would NaN the
            # whole model's gradient on the first step. Swap in the identity
            # (safely invertible) before inverting, so no NaN ever enters the
            # graph -- but that also means the loss value at these locations
            # is no longer NaN, so we must return `cov_invalid` explicitly
            # for the caller to mask, instead of relying on NaN-detection.
            cov_invalid = jnp.isnan(L).any(axis=(-2, -1))  # [lat, lon]
            safe_L = jnp.where(cov_invalid[..., None, None], eye, L)
            L_inv = jnp.linalg.inv(safe_L)  # [lat, lon, ch, ch]

            # Einsum to apply different L_inv at each spatial location
            # diff: [b, lat, lon, ch]
            # L_inv.T: [lat, lon, ch, ch] -> we want [lat, lon, ch_out, ch_in]
            z = jnp.einsum('bijk,ijlk->bijl', diff, L_inv)  # [b, lat, lon, ch]
            # Note: note the indexing ijlk instead of ijkl to make sure that
            # diff @ L_inv.T is computed instead of diff @ L_inv

        else:
            diff_flat = diff.reshape(-1, ch)  # [N, ch] where N = b*lat*lon
            # Apply L^{-1} to each error vector: Mahalanobis transform
            # (see the cov_invalid comment above -- same reasoning applies
            # here, even though a global covariance is not expected to
            # contain NaN)
            cov_invalid = jnp.isnan(L).any()
            safe_L = jnp.where(cov_invalid, eye, L)
            L_inv = jnp.linalg.inv(safe_L) # (ch, ch)
            z = diff_flat @ L_inv.T   # (N, ch)
            z = z.reshape(b, nlat, nlon, ch)  # [b, lat, lon, ch]
            cov_invalid = jnp.broadcast_to(cov_invalid, (nlat, nlon))

        # Square (per-channel contribution) — keep same shape as input
        mahalanobis_sq = z**2  # [N, Ch]

        return mahalanobis_sq, cov_invalid

    # handle potential broadcasting to batch dimension
    if predictions.ndim == 3:
        latlon = (0, 1)
    else:
        latlon = (1, 2)
        if weights is not None and weights.ndim == 3:
            weights = weights[None]

    # compute loss
    cov_invalid = None
    if use_mahalanobis_loss and covariance is not None:
        # If both are satisfied, then covariance_cholesky_factor_L would not be None
        loss, cov_invalid = mahalanobis_loss(predictions, targets, covariance_cholesky_factor_L)
    else:
        loss = (predictions - targets)**2

    # Create a mask for valid (non-NaN) loss values
    # Check across the channel dimension - if ANY channel has NaN at this
    # (lat, lon), mask out that location
    valid_loss_mask = ~jnp.isnan(loss).any(axis=-1, keepdims=True)  # [batch, lat, lon, 1]
    if cov_invalid is not None:
        # mahalanobis_loss substitutes a safe placeholder for NaN covariance
        # entries so gradients stay finite, which means `loss` itself is no
        # longer NaN at those locations -- so isnan(loss) alone can't catch
        # them anymore. Mask them out explicitly instead.
        valid_loss_mask = valid_loss_mask & ~cov_invalid[None, :, :, None]

    # Combine with the existing binary_mask
    if binary_mask is not None:
        enhanced_mask = binary_mask * valid_loss_mask
    else:
        enhanced_mask = valid_loss_mask

    # Apply the enhanced mask
    loss = jnp.where(enhanced_mask, loss, 0.0)

    # weight the loss, if provided
    if weights is not None:
        loss *= weights

    # recall prediction shape is (samples (batch), lat, lon, channels)
    loss_per_sample_channel = loss.sum(axis=latlon)

    # Normalize appropriately
    denom = enhanced_mask
    denom_sum = denom.sum(axis=latlon)

    # Avoid division by zero
    loss_per_sample_channel = jnp.where(
        denom_sum > 0,
        loss_per_sample_channel/denom_sum,
        0.0,
    )
    loss_per_sample = loss_per_sample_channel.sum(axis=-1)

    return loss_per_sample, loss_per_sample_channel

def weighted_mse_per_level(
    predictions: xarray.Dataset,
    targets: xarray.Dataset,
    per_variable_weights: Mapping[str, float],
    landsea_mask: Optional[xarray.DataArray | None] = None,
    land: Optional[xarray.Dataset | None] = None, 
) -> LossAndDiagnostics:
  """Latitude- and pressure-level-weighted MSE loss."""

  def loss(prediction, target):
    loss = (prediction - target)**2
    loss *= normalized_latitude_weights(target).astype(loss.dtype)
    if 'level' in target.dims:
      loss *= normalized_level_weights(target).astype(loss.dtype)
    elif 'z_l' in target.dims:
      loss *= normalized_ocn_level_weights(target).astype(loss.dtype)
    return _mean_preserving_batch(loss)

  losses = xarray_tree.map_structure(loss, predictions, targets)
  return sum_per_variable_losses(losses, per_variable_weights)


def _mean_preserving_batch(x: xarray.DataArray) -> xarray.DataArray:
  return x.mean([d for d in x.dims if d != 'batch'], skipna=True)


def sum_per_variable_losses(
    per_variable_losses: Mapping[str, xarray.DataArray],
    weights: Mapping[str, float],
) -> LossAndDiagnostics:
  """Weighted sum of per-variable losses."""
  if not set(weights.keys()).issubset(set(per_variable_losses.keys())):
    raise ValueError(
        'Passing a weight that does not correspond to any variable '
        f'{set(weights.keys())-set(per_variable_losses.keys())}')

  weighted_per_variable_losses = {
      name: loss * weights.get(name, 1)
      for name, loss in per_variable_losses.items()
  }
  total = xarray.concat(
      weighted_per_variable_losses.values(), dim='variable', join='exact').sum(
          'variable', skipna=True)
  return total, per_variable_losses  # pytype: disable=bad-return-type


def normalized_level_weights(data: xarray.DataArray) -> xarray.DataArray:
  """Weights proportional to pressure at each level."""
  level = data.coords['level']
  #print('Normalized atmosphere level weights:', level / level.mean(skipna=True))
  return level / level.mean(skipna=True)

def normalized_ocn_level_weights(data: xarray.DataArray) -> xarray.DataArray:
  """Weights inversely proportional to the layer depth (relative to surface) 
  at each level."""
  z_l = data.coords['z_l']
  # compute harmonic mean of the layer depth to provide higher weights 
  # near surface
  z_l_rec = 1./z_l
  harmean = 1./z_l_rec.mean(skipna=True)
  weights = z_l_rec/harmean
  #print('Normalized ocean level weights:', weights)
  return weights

def normalized_latitude_weights(data: xarray.DataArray) -> xarray.DataArray:
  """Weights based on latitude, roughly proportional to grid cell area.

  This method supports two use cases only (both for equispaced values):
  * Latitude values such that the closest value to the pole is at latitude
    (90 - d_lat/2), where d_lat is the difference between contiguous latitudes.
    For example: [-89, -87, -85, ..., 85, 87, 89]) (d_lat = 2)
    In this case each point with `lat` value represents a sphere slice between
    `lat - d_lat/2` and `lat + d_lat/2`, and the area of this slice would be
    proportional to:
    `sin(lat + d_lat/2) - sin(lat - d_lat/2) = 2 * sin(d_lat/2) * cos(lat)`, and
    we can simply omit the term `2 * sin(d_lat/2)` which is just a constant
    that cancels during normalization.
  * Latitude values that fall exactly at the poles.
    For example: [-90, -88, -86, ..., 86, 88, 90]) (d_lat = 2)
    In this case each point with `lat` value also represents
    a sphere slice between `lat - d_lat/2` and `lat + d_lat/2`,
    except for the points at the poles, that represent a slice between
    `90 - d_lat/2` and `90` or, `-90` and  `-90 + d_lat/2`.
    The areas of the first type of point are still proportional to:
    * sin(lat + d_lat/2) - sin(lat - d_lat/2) = 2 * sin(d_lat/2) * cos(lat)
    but for the points at the poles now is:
    * sin(90) - sin(90 - d_lat/2) = 2 * sin(d_lat/4) ^ 2
    and we will be using these weights, depending on whether we are looking at
    pole cells, or non-pole cells (omitting the common factor of 2 which will be
    absorbed by the normalization).

    It can be shown via a limit, or simple geometry, that in the small angles
    regime, the proportion of area per pole-point is equal to 1/8th
    the proportion of area covered by each of the nearest non-pole point, and we
    test for this in the test.

  For a nonuniform grid
    1. assume latitude (length N) is at cell center
    2. compute what would be the "cell bounds" (length N+1)

           | --- x --- |
      (left)  (center) (right)

    3. compute the difference, this is delta_latitude (length N)

  Args:
    data: `DataArray` with latitude coordinates.
  Returns:
    Unit mean latitude weights.
  """
  latitude = data.coords['lat']

  if np.any(np.isclose(np.abs(latitude), 90.)):
    weights = _weight_for_latitude_vector_with_poles(latitude)
  else:
    try:
      _check_uniform_spacing_and_get_delta(latitude)
      weights = _weight_for_latitude_vector_without_poles(latitude)
    except ValueError:
      weights = _unequal_weight_for_latitude_vector_without_poles(latitude)

  return weights / weights.mean(skipna=True)


def _unequal_weight_for_latitude_vector_without_poles(latitude):
  """Weights for non-uniform latitudes"""
  delta_latitude_c = np.deg2rad(latitude).diff('lat').values
  boundaries = np.deg2rad(latitude).values[:-1] + delta_latitude_c/2
  left = [np.deg2rad( 90)] if latitude[0] > 0 else [np.deg2rad(-90)]
  right= [np.deg2rad(-90)] if latitude[0] > 0 else [np.deg2rad( 90)]
  boundaries = np.concatenate([left, boundaries, right])
  delta_latitude = xarray.DataArray(
    np.abs(np.sin(boundaries[:-1]) - np.sin(boundaries[1:])),
    coords=latitude.coords,
    dims=latitude.dims,
  )
  return delta_latitude


def _weight_for_latitude_vector_without_poles(latitude):
  """Weights for uniform latitudes of the form [+-90-+d/2, ..., -+90+-d/2]."""
  delta_latitude = np.abs(_check_uniform_spacing_and_get_delta(latitude))
  if (not np.isclose(np.max(latitude), 90 - delta_latitude/2) or
      not np.isclose(np.min(latitude), -90 + delta_latitude/2)):
    raise ValueError(
        f'Latitude vector {latitude} does not start/end at '
        '+- (90 - delta_latitude/2) degrees.')
  return np.cos(np.deg2rad(latitude))


def _weight_for_latitude_vector_with_poles(latitude):
  """Weights for uniform latitudes of the form [+- 90, ..., -+90]."""
  delta_latitude = np.abs(_check_uniform_spacing_and_get_delta(latitude))
  if (not np.isclose(np.max(latitude), 90.) or
      not np.isclose(np.min(latitude), -90.)):
    raise ValueError(
        f'Latitude vector {latitude} does not start/end at +- 90 degrees.')
  weights = np.cos(np.deg2rad(latitude)) * np.sin(np.deg2rad(delta_latitude/2))
  # The two checks above enough to guarantee that latitudes are sorted, so
  # the extremes are the poles
  weights[[0, -1]] = np.sin(np.deg2rad(delta_latitude/4)) ** 2
  return weights


def _check_uniform_spacing_and_get_delta(vector):
  diff = np.diff(vector)
  if not np.all(np.isclose(diff[0], diff)):
    raise ValueError(f'Vector {diff} is not uniformly spaced.')
  return diff[0]
