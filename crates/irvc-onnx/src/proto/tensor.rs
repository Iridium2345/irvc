//! TensorProto → dense host tensor conversion.

use irvc_core::{Error, Result, Tensor};

use crate::proto::TensorProto;

impl TensorProto {
    /// Convert to a dense host tensor (little-endian raw_data or typed fields).
    pub fn to_tensor(&self) -> Result<Tensor> {
        let shape = self
            .dims
            .iter()
            .map(|&d| usize::try_from(d).map_err(|_| Error::model(format!("bad dim {d}"))))
            .collect::<Result<Vec<_>>>()?;
        let n: usize = shape.iter().product();
        match self.data_type {
            1 => Tensor::new_f32(shape, self.f32_data(n)?),
            6 => Tensor::new_i32(shape, self.i32_data(n)?),
            7 => Tensor::new_i64(shape, self.i64_data(n)?),
            9 => {
                let raw = self.bool_data(n)?;
                Tensor::new_bool(shape, raw)
            }
            2 => Tensor::new_u8(shape, self.u8_data(n)?),
            other => Err(Error::model(format!(
                "unsupported tensor dtype {other} for `{}`",
                self.name
            ))),
        }
    }

    fn f32_data(&self, n: usize) -> Result<Vec<f32>> {
        if !self.raw_data.is_empty() {
            if self.raw_data.len() != n * 4 {
                return Err(Error::model(format!(
                    "raw_data len {} != {n} * 4 for `{}`",
                    self.raw_data.len(),
                    self.name
                )));
            }
            return Ok(self
                .raw_data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect());
        }
        if self.float_data.len() != n {
            return Err(Error::model(format!(
                "float_data len {} != {n} for `{}`",
                self.float_data.len(),
                self.name
            )));
        }
        Ok(self.float_data.clone())
    }

    fn i32_data(&self, n: usize) -> Result<Vec<i32>> {
        if !self.raw_data.is_empty() {
            let data = self.i32_from_raw(n)?;
            return Ok(data);
        }
        if self.int32_data.len() != n {
            return Err(Error::model(format!(
                "int32_data len {} != {n} for `{}`",
                self.int32_data.len(),
                self.name
            )));
        }
        Ok(self.int32_data.iter().map(|&v| v as i32).collect())
    }

    fn i32_from_raw(&self, n: usize) -> Result<Vec<i32>> {
        if self.raw_data.len() != n * 4 {
            return Err(Error::model(format!(
                "raw_data len {} != {n} * 4 for `{}`",
                self.raw_data.len(),
                self.name
            )));
        }
        Ok(self
            .raw_data
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn i64_data(&self, n: usize) -> Result<Vec<i64>> {
        if !self.raw_data.is_empty() {
            if self.raw_data.len() != n * 8 {
                return Err(Error::model(format!(
                    "raw_data len {} != {n} * 8 for `{}`",
                    self.raw_data.len(),
                    self.name
                )));
            }
            return Ok(self
                .raw_data
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect());
        }
        if self.int64_data.len() != n {
            return Err(Error::model(format!(
                "int64_data len {} != {n} for `{}`",
                self.int64_data.len(),
                self.name
            )));
        }
        Ok(self.int64_data.clone())
    }

    fn bool_data(&self, n: usize) -> Result<Vec<bool>> {
        if !self.raw_data.is_empty() {
            if self.raw_data.len() != n {
                return Err(Error::model(format!(
                    "raw_data len {} != {n} for bool `{}`",
                    self.raw_data.len(),
                    self.name
                )));
            }
            return Ok(self.raw_data.iter().map(|&b| b != 0).collect());
        }
        if self.int32_data.len() != n {
            return Err(Error::model(format!(
                "int32_data len {} != {n} for bool `{}`",
                self.int32_data.len(),
                self.name
            )));
        }
        Ok(self.int32_data.iter().map(|&v| v != 0).collect())
    }

    fn u8_data(&self, n: usize) -> Result<Vec<u8>> {
        if !self.raw_data.is_empty() {
            if self.raw_data.len() != n {
                return Err(Error::model(format!(
                    "raw_data len {} != {n} for u8 `{}`",
                    self.raw_data.len(),
                    self.name
                )));
            }
            return Ok(self.raw_data.clone());
        }
        if self.int32_data.len() != n {
            return Err(Error::model(format!(
                "int32_data len {} != {n} for u8 `{}`",
                self.int32_data.len(),
                self.name
            )));
        }
        Ok(self.int32_data.iter().map(|&v| v as u8).collect())
    }
}
