//! Host/device tensor transfers and slot lifetime management.

use irvc_backend::DevTensor;
use irvc_core::{Error, Result, Tensor};

use super::shared::SharedStats;
use super::{Buf, VkCtx};

impl VkCtx {
    pub fn upload(&mut self, t: &Tensor) -> Result<DevTensor> {
        let data = t.as_f32()?;
        let (id, buf) = self.new_slot(data.len())?;
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, buf.mapped, data.len() * 4);
        }
        SharedStats::bump(&self.dev.stats.uploads);
        Ok(self.handle(id, t.shape.clone()))
    }

    /// Upload `words` into a device slot, one `u32` word per slot element.
    ///
    /// Invariant: a word slot holds raw integers, never floats, so it may only
    /// be bound to a shader's integer-index binding; `download` on such a slot
    /// would reinterpret words as `f32`. Gather indices use this slot and their
    /// handle is released right after the dispatch is recorded.
    pub(crate) fn upload_words(&mut self, words: &[u32]) -> Result<DevTensor> {
        let (id, buf) = self.new_slot(words.len())?;
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, buf.mapped, words.len() * 4);
        }
        SharedStats::bump(&self.dev.stats.uploads);
        Ok(self.handle(id, vec![words.len()]))
    }

    /// Copy a device tensor to host memory. Flushes the open batch first so the
    /// buffer holds the results of all recorded dispatches.
    pub fn download(&mut self, t: &DevTensor) -> Result<Tensor> {
        let s = self.slot(t)?;
        self.flush()?;
        let mut v = vec![0f32; s.elems];
        unsafe {
            std::ptr::copy_nonoverlapping(s.buf.mapped as *const f32, v.as_mut_ptr(), s.elems);
        }
        SharedStats::bump(&self.dev.stats.downloads);
        Tensor::new_f32(t.shape.clone(), v)
    }

    /// New owning handle for the same buffer under `shape` (no data copy).
    pub fn view(&mut self, t: &DevTensor, shape: Vec<usize>) -> Result<DevTensor> {
        let elems: usize = shape.iter().product();
        let s = self.slot(t)?;
        if elems != s.elems {
            return Err(Error::backend(format!(
                "view shape {shape:?} has {elems} elems, tensor {} has {}",
                t.id, s.elems
            )));
        }
        self.dev.slots.add_ref(t.id)?;
        Ok(self.handle(t.id, shape))
    }

    /// Return a released buffer to this context's pool, or to its pending list
    /// while its batch is open so the submission still using it is not
    /// overwritten.
    fn recycle(&mut self, buf: Buf) {
        if self.batch_open {
            self.pending_free.push(buf);
        } else {
            self.free_bufs.push(buf);
        }
    }

    /// Remove a slot unconditionally (rollback of a partially created launch).
    pub(crate) fn drop_slot(&mut self, id: u64) {
        if let Ok(Some(slot)) = self.dev.slots.remove(id) {
            self.recycle(slot.buf);
        }
    }

    /// Drop one owning reference; the buffer returns to the pool at zero.
    ///
    /// Precondition: the caller releases a handle only after every batch that
    /// may reference its buffer is this context's own open batch. The graph
    /// executor creates and releases handles inside one run on one thread, and
    /// cached weights / small constants are released under the graph's run lock
    /// (including replacement inside the value-addressed small cache, which
    /// releases the replaced handle on the context that runs the graph), so no
    /// other context has the buffer in flight.
    pub fn release(&mut self, t: DevTensor) {
        if t.owner != self.dev.owner {
            return;
        }
        if let Ok(Some(slot)) = self.dev.slots.release_ref(t.id) {
            self.recycle(slot.buf);
        }
    }
}
