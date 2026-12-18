use std::collections::HashMap;

use irvc_backend::{DevTensor, DeviceExec};
use irvc_core::{Error, Result, Tensor};

use super::{Src, Val};

/// Drop cached device handles that belong to another device context.
///
/// A handle from a different device cannot be released through `dev` (its
/// slots live in that device's table), so the entries are dropped here and
/// their buffers are freed when that device's shared state is torn down.
pub(crate) fn prune_caches(
    weights: &mut HashMap<(u64, String), DevTensor>,
    small: &mut super::SmallCache,
    dev: &dyn DeviceExec,
) {
    let owner = dev.device_id();
    weights.retain(|(o, _), _| *o == owner);
    small.retain(|(o, _), _| *o == owner);
}

/// Per-run device state: persistent weight handles plus uploads of host values
/// consumed by device nodes (released at the end of the run).
///
/// Host-computed small constants (scalar shape arithmetic, per-head vectors)
/// are cached across runs by value: a re-upload happens only when the bits
/// change. Graph feeds are never cached: they are uploaded per run. Larger
/// host values stay per-run temps.
pub(crate) struct DevCtx<'a> {
    pub(crate) dev: &'a dyn DeviceExec,
    pub(crate) owner: u64,
    pub(crate) weights: &'a mut HashMap<(u64, String), DevTensor>,
    pub(crate) small: &'a mut super::SmallCache,
    pub(crate) temps: HashMap<String, DevTensor>,
}

/// Element cap for the value-addressed small-constant cache.
const SMALL_MAX: usize = 4096;

fn small_bits(t: &Tensor) -> Option<Vec<u32>> {
    if t.numel() > SMALL_MAX {
        return None;
    }
    let v = t.as_f32().ok()?;
    Some(v.iter().map(|x| x.to_bits()).collect())
}

impl<'a> DevCtx<'a> {
    pub(crate) fn new(
        dev: &'a dyn DeviceExec,
        weights: &'a mut HashMap<(u64, String), DevTensor>,
        small: &'a mut super::SmallCache,
    ) -> Self {
        let owner = dev.device_id();
        Self {
            dev,
            owner,
            weights,
            small,
            temps: HashMap::new(),
        }
    }

    fn upload_temp(&mut self, name: &str, t: &Tensor) -> Result<()> {
        if self.temps.contains_key(name) {
            return Ok(());
        }
        let key = (self.owner, name.to_string());
        if let Some(bits) = small_bits(t)
            && let Some((cached, d)) = self.small.get(&key)
            && *cached == bits
        {
            let shape = d.shape.clone();
            let h = self.dev.view(d, shape)?;
            self.temps.insert(name.to_string(), h);
            return Ok(());
        }
        let d = self.dev.upload(t)?;
        if let Some(bits) = small_bits(t) {
            let prev = self.small.insert(key.clone(), (bits, d));
            if let Some((_, old)) = prev {
                self.dev.release(old);
            }
            let Some((_, cached)) = self.small.get(&key) else {
                return Err(Error::backend(format!(
                    "small-constant cache lost `{name}` after insert"
                )));
            };
            let shape = cached.shape.clone();
            let h = self.dev.view(cached, shape)?;
            self.temps.insert(name.to_string(), h);
            return Ok(());
        }
        self.temps.insert(name.to_string(), d);
        Ok(())
    }

    /// Upload a graph feed for this run only; feeds change every run.
    fn upload_feed(&mut self, name: &str, t: &Tensor) -> Result<()> {
        if self.temps.contains_key(name) {
            return Ok(());
        }
        let d = self.dev.upload(t)?;
        self.temps.insert(name.to_string(), d);
        Ok(())
    }

    fn upload_weight(&mut self, name: &str, t: &Tensor) -> Result<()> {
        let key = (self.owner, name.to_string());
        if self.weights.contains_key(&key) {
            return Ok(());
        }
        let d = self.dev.upload(t)?;
        self.weights.insert(key, d);
        Ok(())
    }

    /// Upload a derived constant (not a model initializer) under `name` once;
    /// later runs reuse the cached handle.
    pub(crate) fn upload_derived(&mut self, name: &str, t: &Tensor) -> Result<()> {
        self.upload_weight(name, t)
    }

    /// Cached device handle for a derived weight uploaded under `name`.
    pub(crate) fn weight(&self, name: &str) -> Result<&DevTensor> {
        self.weights
            .get(&(self.owner, name.to_string()))
            .ok_or_else(|| Error::backend(format!("device weight `{name}` missing")))
    }

    /// Ensure the data inputs at `idxs` have device handles.
    pub(crate) fn ensure(&mut self, idxs: &[usize], srcs: &[Option<Src<'_>>]) -> Result<()> {
        for &i in idxs {
            match srcs.get(i) {
                Some(Some(Src::Env(name, Val::Host(t)))) => self.upload_temp(name, t)?,
                Some(Some(Src::Feed(name, t))) => self.upload_feed(name, t)?,
                Some(Some(Src::Init(name, t))) => self.upload_weight(name, t)?,
                _ => {}
            }
        }
        Ok(())
    }

    fn get<'b>(&'b self, src: &'b Option<Src<'_>>) -> Result<&'b DevTensor> {
        match src {
            Some(Src::Env(_, Val::Dev(d))) => Ok(d),
            Some(Src::Env(n, Val::Host(_))) | Some(Src::Feed(n, _)) => self
                .temps
                .get(*n)
                .ok_or_else(|| Error::backend(format!("device upload `{n}` missing"))),
            Some(Src::Init(n, _)) => self
                .weights
                .get(&(self.owner, n.to_string()))
                .ok_or_else(|| Error::backend(format!("device weight `{n}` missing"))),
            None => Err(Error::inference("missing device input")),
        }
    }

    pub(crate) fn req<'b>(
        &'b self,
        srcs: &'b [Option<Src<'_>>],
        i: usize,
        op: &str,
        name: &str,
    ) -> Result<&'b DevTensor> {
        match srcs.get(i) {
            Some(d) => self.get(d),
            None => Err(Error::inference(format!(
                "{op} `{name}`: missing input {i}"
            ))),
        }
    }

    /// Release the per-run upload for `name` once its value is dead.
    pub(crate) fn release_temp(&mut self, name: &str) {
        if let Some(d) = self.temps.remove(name) {
            self.dev.release(d);
        }
    }

    /// Release every per-run upload; cached weights stay resident.
    pub(crate) fn finish(&mut self) {
        for (_, d) in self.temps.drain() {
            self.dev.release(d);
        }
    }
}
