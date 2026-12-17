use irvc_backend::DevTensor;
use irvc_core::DType;
use irvc_core::Tensor;

/// A tensor value in the graph environment.
pub(crate) enum Val {
    Host(Tensor),
    Dev(DevTensor),
}

/// Where an input name resolves for the current node.
pub(crate) enum Src<'a> {
    Env(&'a str, &'a Val),
    Feed(&'a str, &'a Tensor),
    Init(&'a str, &'a Tensor),
}

impl Src<'_> {
    pub(crate) fn dtype(&self) -> DType {
        match self {
            Self::Env(_, Val::Host(t)) => t.dtype(),
            Self::Env(_, Val::Dev(_)) => DType::F32,
            Self::Feed(_, t) | Self::Init(_, t) => t.dtype(),
        }
    }

    pub(crate) fn host(&self) -> Option<&Tensor> {
        match self {
            Self::Env(_, Val::Host(t)) => Some(t),
            Self::Env(_, Val::Dev(_)) => None,
            Self::Feed(_, t) | Self::Init(_, t) => Some(t),
        }
    }

    /// Logical shape of the value, host- or device-resident.
    pub(crate) fn shape(&self) -> Option<&[usize]> {
        match self {
            Self::Env(_, Val::Host(t)) => Some(&t.shape),
            Self::Env(_, Val::Dev(d)) => Some(&d.shape),
            Self::Feed(_, t) | Self::Init(_, t) => Some(&t.shape),
        }
    }
}
