//! ONNX proto subset: ModelProto, GraphProto, NodeProto, AttributeProto, TensorProto.

use irvc_core::{Error, Result, Tensor};

use crate::wire::{Reader, packed_f32, packed_i64};

#[derive(Debug, Clone, Default)]
pub struct ModelProto {
    pub ir_version: i64,
    pub opset: i64,
    pub graph: GraphProto,
}

#[derive(Debug, Clone, Default)]
pub struct GraphProto {
    pub name: String,
    pub nodes: Vec<NodeProto>,
    pub initializers: Vec<TensorProto>,
    pub inputs: Vec<ValueInfoProto>,
    pub outputs: Vec<ValueInfoProto>,
}

#[derive(Debug, Clone, Default)]
pub struct NodeProto {
    pub name: String,
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attributes: Vec<AttributeProto>,
}

#[derive(Debug, Clone)]
pub struct AttributeProto {
    pub name: String,
    pub value: AttrValue,
}

#[derive(Debug, Clone)]
pub enum AttrValue {
    Float(f32),
    Int(i64),
    String(Vec<u8>),
    Tensor(TensorProto),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
}

#[derive(Debug, Clone, Default)]
pub struct TensorProto {
    pub name: String,
    pub dims: Vec<i64>,
    pub data_type: i32,
    pub raw_data: Vec<u8>,
    pub float_data: Vec<f32>,
    pub int32_data: Vec<i64>,
    pub int64_data: Vec<i64>,
}

#[derive(Debug, Clone, Default)]
pub struct ValueInfoProto {
    pub name: String,
    pub dims: Vec<Option<i64>>,
}

pub fn parse_model(bytes: &[u8]) -> Result<ModelProto> {
    let mut m = ModelProto::default();
    let mut r = Reader::new(bytes);
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 0) => m.ir_version = r.varint()? as i64,
            (7, 2) => m.graph = parse_graph(r.bytes()?)?,
            (8, 2) => m.opset = parse_opset(r.bytes()?)?,
            _ => r.skip(wire)?,
        }
    }
    Ok(m)
}

fn parse_opset(bytes: &[u8]) -> Result<i64> {
    let mut r = Reader::new(bytes);
    let mut version = 0i64;
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (2, 0) => version = r.varint()? as i64,
            _ => r.skip(wire)?,
        }
    }
    Ok(version)
}

fn parse_graph(bytes: &[u8]) -> Result<GraphProto> {
    let mut g = GraphProto::default();
    let mut r = Reader::new(bytes);
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => g.nodes.push(parse_node(r.bytes()?)?),
            (2, 2) => g.name = r.string()?,
            (5, 2) => g.initializers.push(parse_tensor(r.bytes()?)?),
            (11, 2) => g.inputs.push(parse_value_info(r.bytes()?)?),
            (12, 2) => g.outputs.push(parse_value_info(r.bytes()?)?),
            _ => r.skip(wire)?,
        }
    }
    Ok(g)
}

fn parse_node(bytes: &[u8]) -> Result<NodeProto> {
    let mut n = NodeProto::default();
    let mut r = Reader::new(bytes);
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => n.inputs.push(r.string()?),
            (2, 2) => n.outputs.push(r.string()?),
            (3, 2) => n.name = r.string()?,
            (4, 2) => n.op_type = r.string()?,
            (5, 2) => n.attributes.push(parse_attribute(r.bytes()?)?),
            _ => r.skip(wire)?,
        }
    }
    Ok(n)
}

fn parse_attribute(bytes: &[u8]) -> Result<AttributeProto> {
    let mut r = Reader::new(bytes);
    let mut name = String::new();
    let mut val: Option<AttrValue> = None;
    let mut floats: Vec<f32> = Vec::new();
    let mut ints: Vec<i64> = Vec::new();
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => name = r.string()?,
            (2, 5) => val = Some(AttrValue::Float(f32::from_bits(r.fixed32()?))),
            (3, 0) => val = Some(AttrValue::Int(r.varint()? as i64)),
            (4, 2) => val = Some(AttrValue::String(r.bytes()?.to_vec())),
            (5, 2) => val = Some(AttrValue::Tensor(parse_tensor(r.bytes()?)?)),
            (7, 2) => floats.extend(packed_f32(r.bytes()?)?),
            (7, 5) => floats.push(f32::from_bits(r.fixed32()?)),
            (8, 2) => ints.extend(packed_i64(r.bytes()?)?),
            (8, 0) => ints.push(r.varint()? as i64),
            _ => r.skip(wire)?,
        }
    }
    let value = val.unwrap_or({
        if ints.is_empty() {
            AttrValue::Floats(floats)
        } else {
            AttrValue::Ints(ints)
        }
    });
    Ok(AttributeProto { name, value })
}

fn parse_tensor(bytes: &[u8]) -> Result<TensorProto> {
    let mut t = TensorProto::default();
    let mut r = Reader::new(bytes);
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => t.dims.extend(packed_i64(r.bytes()?)?),
            (1, 0) => t.dims.push(r.varint()? as i64),
            (2, 0) => t.data_type = r.varint()? as i32,
            (4, 2) => t.float_data.extend(packed_f32(r.bytes()?)?),
            (4, 5) => t.float_data.push(f32::from_bits(r.fixed32()?)),
            (5, 2) => t.int32_data.extend(packed_i64(r.bytes()?)?),
            (5, 0) => t.int32_data.push(r.varint()? as i64),
            (7, 2) => t.int64_data.extend(packed_i64(r.bytes()?)?),
            (7, 0) => t.int64_data.push(r.varint()? as i64),
            (8, 2) => t.name = r.string()?,
            (9, 2) => t.raw_data = r.bytes()?.to_vec(),
            _ => r.skip(wire)?,
        }
    }
    Ok(t)
}

fn parse_value_info(bytes: &[u8]) -> Result<ValueInfoProto> {
    let mut v = ValueInfoProto::default();
    let mut r = Reader::new(bytes);
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => v.name = r.string()?,
            (2, 2) => v.dims = parse_type_dims(r.bytes()?)?,
            _ => r.skip(wire)?,
        }
    }
    Ok(v)
}

fn parse_type_dims(bytes: &[u8]) -> Result<Vec<Option<i64>>> {
    let mut r = Reader::new(bytes);
    let mut dims = Vec::new();
    while !r.eof() {
        let (field, wire) = r.tag()?;
        if field == 1 && wire == 2 {
            dims = parse_tensor_type_dims(r.bytes()?)?;
        } else {
            r.skip(wire)?;
        }
    }
    Ok(dims)
}

fn parse_tensor_type_dims(bytes: &[u8]) -> Result<Vec<Option<i64>>> {
    let mut r = Reader::new(bytes);
    let mut dims = Vec::new();
    while !r.eof() {
        let (field, wire) = r.tag()?;
        if field == 2 && wire == 2 {
            dims = parse_shape_dims(r.bytes()?)?;
        } else {
            r.skip(wire)?;
        }
    }
    Ok(dims)
}

fn parse_shape_dims(bytes: &[u8]) -> Result<Vec<Option<i64>>> {
    let mut r = Reader::new(bytes);
    let mut dims = Vec::new();
    while !r.eof() {
        let (field, wire) = r.tag()?;
        if field == 1 && wire == 2 {
            dims.push(parse_dim(r.bytes()?)?);
        } else {
            r.skip(wire)?;
        }
    }
    Ok(dims)
}

fn parse_dim(bytes: &[u8]) -> Result<Option<i64>> {
    let mut r = Reader::new(bytes);
    let mut value = None;
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 0) => value = Some(r.varint()? as i64),
            (2, 2) => {
                let _ = r.string()?;
                value = None;
            }
            _ => r.skip(wire)?,
        }
    }
    Ok(value)
}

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
