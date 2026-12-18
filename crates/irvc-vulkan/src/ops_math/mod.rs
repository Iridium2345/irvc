//! Vulkan elementwise, reduction, normalization, pooling and resize kernels
//! over device-resident tensors.

mod elem;
mod norm;
mod pool;
mod select;

pub(crate) use elem::{binary_op, unary_op};
pub(crate) use norm::{instance_norm_op, layer_norm_op, reduce_op, softmax_op};
pub(crate) use pool::{average_pool_op, resize_op};
pub(crate) use select::{compare_op, cumsum_op, select_op};

const MAX_RANK: usize = irvc_backend::DEVICE_MAX_RANK;
