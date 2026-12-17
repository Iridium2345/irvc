//! Host/device tensor transfers and slot lifetime management.

use irvc_backend::DevTensor;
use irvc_core::{Error, Result, Tensor};

use super::VkCtx;

impl VkCtx {
    pub fn upload(&mut self, t: &Tensor) -> Result<DevTensor> {
        let data = t.as_f32()?;
        let (id, buf) = self.new_slot(data.len())?;
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, buf.mapped, data.len() * 4);
        }
        self.stats.uploads += 1;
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
        self.stats.uploads += 1;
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
        self.stats.downloads += 1;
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
        let slot = self.slots.get_mut(&t.id).expect("slot checked");
        slot.refs += 1;
        Ok(self.handle(t.id, shape))
    }

    /// Remove a slot unconditionally (rollback of a partially created launch).
    pub(crate) fn drop_slot(&mut self, id: u64) {
        if let Some(slot) = self.slots.remove(&id) {
            if self.batch_open {
                self.pending_free.push(slot.buf);
            } else {
                self.free_bufs.push(slot.buf);
            }
        }
    }

    /// Drop one owning reference; the buffer returns to the pool at zero.
    pub fn release(&mut self, t: DevTensor) {
        if t.owner != self.owner {
            return;
        }
        let Some(slot) = self.slots.get_mut(&t.id) else {
            return;
        };
        if slot.refs > 1 {
            slot.refs -= 1;
            return;
        }
        let slot = self.slots.remove(&t.id).expect("slot present");
        if self.batch_open {
            self.pending_free.push(slot.buf);
        } else {
            self.free_bufs.push(slot.buf);
        }
    }
}
