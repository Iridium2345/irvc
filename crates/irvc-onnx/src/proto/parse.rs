//! Protobuf message decoders for the ONNX proto subset.

use irvc_core::Result;

use crate::proto::{
    AttrValue, AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto,
};
use crate::wire::{Reader, packed_f32, packed_i64};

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
