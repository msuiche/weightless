/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! GLP (GGUF Layer Projection) control-vector reader.
//!
//! A GLP file is a GGUF v3 container with a `glp.*` metadata namespace and
//! `direction.N` / `direction.N.j` F32 tensors. The operation is **projective**:
//! `h <- h - alpha * (h . d_hat) d_hat`, NOT llama.cpp's additive `h <- h + v`.
//! The operation travels with the data in `glp.mode` and anything other than
//! `project` is fatal for this consumer.
//!
//! This is a reader-only implementation for GLP v1, v2 and v3. It validates the
//! container, metadata and directions. It does not implement the runtime apply
//! path. GLP v4 (clamping, stream conventions, probes, biases) is rejected.
//!
//! Spec: https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md

use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};
use std::io;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION: u32 = 3;
const DEFAULT_ALIGNMENT: u32 = 32;
const MAX_ARRAY_DEPTH: u32 = 64;
const UNIT_TOLERANCE: f64 = 1e-3;
const ORTHOGONALITY_TOLERANCE: f64 = 1e-3;
const MAX_ORTHOGONALITY_WORK: u128 = 100_000_000;

type Result<T, E = io::Error> = std::result::Result<T, E>;

fn invalid<T>(msg: impl Into<String>) -> Result<T> {
    Err(io::Error::new(io::ErrorKind::InvalidData, msg.into()))
}

/// A typed GGUF metadata value. Arrays are structurally validated and skipped
/// rather than materialized, which keeps allocation proportional to input.
#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array { elem_type: u32, len: u64 },
}

impl MetaValue {
    fn type_name(&self) -> &'static str {
        match self {
            Self::U8(_) => "uint8",
            Self::I8(_) => "int8",
            Self::U16(_) => "uint16",
            Self::I16(_) => "int16",
            Self::U32(_) => "uint32",
            Self::I32(_) => "int32",
            Self::U64(_) => "uint64",
            Self::I64(_) => "int64",
            Self::F32(_) => "float32",
            Self::F64(_) => "float64",
            Self::Bool(_) => "bool",
            Self::String(_) => "string",
            Self::Array { .. } => "array",
        }
    }
}

/// A supported GLP hook point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookPoint {
    ResidualStreamPostLayer,
    HcFoldPreEngram,
}

/// Where a fold-site direction is applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoldSite {
    /// Start-fold of the given layer (the fold that consumes layer N's FFN
    /// write when N is below the final layer).
    StartFold(usize),
    /// The fold after the decoder loop, consuming the final layer's FFN write.
    PostLoop,
}

/// A parsed GLP file: typed metadata and the per-layer rank-k directions.
#[derive(Debug, Clone)]
pub struct GlpFile {
    pub meta: BTreeMap<String, MetaValue>,
    pub spec_version: u32,
    pub hook_point: HookPoint,
    pub alpha_default: f64,
    pub rank: u32,
    pub orthonormal: bool,
    pub dir_scales: Option<Vec<f64>>,
    pub layer_scales: Option<BTreeMap<usize, f64>>,
    /// Layer -> rank-k basis (`[j][n_embd]`, j = 0..rank-1).
    pub directions: BTreeMap<usize, Vec<Vec<f32>>>,
    pub width: usize,
}

fn effective_alpha(
    alpha_default: f64,
    dir_scales: Option<&[f64]>,
    layer_scales: Option<&BTreeMap<usize, f64>>,
    layer: usize,
    direction: usize,
) -> f64 {
    let dir_scale = dir_scales
        .and_then(|scales| scales.get(direction).copied())
        .unwrap_or(1.0);
    let layer_scale = layer_scales
        .and_then(|scales| scales.get(&layer).copied())
        .unwrap_or(1.0);
    alpha_default * dir_scale * layer_scale
}

impl GlpFile {
    /// Effective alpha for a layer/direction coordinate:
    /// `alpha_default * dir_scales[j] * layer_scales[L]`.
    pub fn alpha_for(&self, layer: usize, direction: usize) -> Option<f64> {
        let basis = self.directions.get(&layer)?;
        if direction >= basis.len() {
            return None;
        }
        let alpha = effective_alpha(
            self.alpha_default,
            self.dir_scales.as_deref(),
            self.layer_scales.as_ref(),
            layer,
            direction,
        );
        alpha.is_finite().then_some(alpha)
    }

    /// Validate the reader's directions against a model's hidden size and depth.
    pub fn validate_for_model(&self, model_width: usize, total_layers: usize) -> Result<()> {
        if self.width != model_width {
            return invalid(format!(
                "direction width {} does not match model hidden size {model_width}",
                self.width
            ));
        }
        if total_layers == 0 {
            return invalid("total_layers must be nonzero");
        }
        for &layer in self.directions.keys() {
            if layer >= total_layers {
                return invalid(format!(
                    "direction.{layer} is out of range for total_layers={total_layers}"
                ));
            }
        }
        Ok(())
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "range overflow"))?;
        if end > self.data.len() {
            return invalid("unexpected end of GGUF data");
        }
        let out = &self.data[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16> {
        let b = self.take(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    fn read_len_bytes(&mut self, len: u64, what: &str) -> Result<&'a [u8]> {
        let n = usize::try_from(len).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{what} length overflows"),
            )
        })?;
        self.take(n)
    }

    fn read_string(&mut self, what: &str) -> Result<&'a str> {
        let len = self.read_u64()?;
        let bytes = self.read_len_bytes(len, what)?;
        std::str::from_utf8(bytes).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, format!("{what}: invalid UTF-8"))
        })
    }

    fn read_string_owned(&mut self, what: &str) -> Result<String> {
        Ok(self.read_string(what)?.to_owned())
    }
}

fn min_element_size(vtype: u32) -> Result<u64> {
    match vtype {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        8 => Ok(8),
        9 => Ok(12),
        10..=12 => Ok(8),
        _ => invalid(format!("unsupported GGUF metadata type {vtype}")),
    }
}

fn read_meta_value_typed(c: &mut Cursor<'_>, vtype: u32, depth: u32) -> Result<MetaValue> {
    match vtype {
        0 => Ok(MetaValue::U8(c.read_u8()?)),
        1 => Ok(MetaValue::I8(c.read_i8()?)),
        2 => Ok(MetaValue::U16(c.read_u16()?)),
        3 => Ok(MetaValue::I16(c.read_i16()?)),
        4 => Ok(MetaValue::U32(c.read_u32()?)),
        5 => Ok(MetaValue::I32(c.read_i32()?)),
        6 => Ok(MetaValue::F32(c.read_f32()?)),
        7 => {
            let b = c.read_u8()?;
            match b {
                0 => Ok(MetaValue::Bool(false)),
                1 => Ok(MetaValue::Bool(true)),
                _ => invalid(format!("invalid bool metadata byte {b}")),
            }
        }
        8 => Ok(MetaValue::String(c.read_string_owned("metadata string")?)),
        9 => {
            if depth >= MAX_ARRAY_DEPTH {
                return invalid("metadata array nesting too deep");
            }
            let elem_type = c.read_u32()?;
            let min_size = min_element_size(elem_type)?;
            let len = c.read_u64()?;
            let remaining = c.remaining() as u64;
            if len > remaining / min_size {
                return invalid("metadata array length exceeds remaining input");
            }
            for _ in 0..len {
                skip_meta_value(c, elem_type, depth + 1)?;
            }
            Ok(MetaValue::Array { elem_type, len })
        }
        10 => Ok(MetaValue::U64(c.read_u64()?)),
        11 => Ok(MetaValue::I64(c.read_i64()?)),
        12 => Ok(MetaValue::F64(c.read_f64()?)),
        _ => invalid(format!("unsupported GGUF metadata type {vtype}")),
    }
}

fn skip_meta_value(c: &mut Cursor<'_>, vtype: u32, depth: u32) -> Result<()> {
    match vtype {
        0 | 1 => {
            c.read_u8()?;
        }
        2 | 3 => {
            c.read_u16()?;
        }
        4..=6 => {
            c.read_u32()?;
        }
        7 => match c.read_u8()? {
            0 | 1 => {}
            b => return invalid(format!("invalid bool metadata byte {b}")),
        },
        8 => {
            c.read_string("metadata array string")?;
        }
        9 => {
            if depth >= MAX_ARRAY_DEPTH {
                return invalid("metadata array nesting too deep");
            }
            let elem_type = c.read_u32()?;
            let min_size = min_element_size(elem_type)?;
            let len = c.read_u64()?;
            let remaining = c.remaining() as u64;
            if len > remaining / min_size {
                return invalid("metadata array length exceeds remaining input");
            }
            for _ in 0..len {
                skip_meta_value(c, elem_type, depth + 1)?;
            }
        }
        10..=12 => {
            c.read_u64()?;
        }
        _ => return invalid(format!("unsupported GGUF metadata type {vtype}")),
    }
    Ok(())
}

struct TensorInfo {
    dims: Vec<u64>,
    dtype: u32,
    offset: u64,
}

struct ParsedMeta {
    spec_version: u32,
    hook_point: HookPoint,
    alpha_default: f64,
    rank: u32,
    orthonormal: bool,
    dir_scales: Option<Vec<f64>>,
    layer_scales: Option<BTreeMap<usize, f64>>,
    layer_ids: Option<BTreeSet<usize>>,
    content_sha256: Option<String>,
    alignment: usize,
}

fn get_string<'a>(meta: &'a BTreeMap<String, MetaValue>, key: &str) -> Result<Option<&'a str>> {
    match meta.get(key) {
        None => Ok(None),
        Some(MetaValue::String(s)) => Ok(Some(s.as_str())),
        Some(other) => invalid(format!("{key}: expected string, got {}", other.type_name())),
    }
}

fn get_u32(meta: &BTreeMap<String, MetaValue>, key: &str) -> Result<Option<u32>> {
    match meta.get(key) {
        None => Ok(None),
        Some(MetaValue::U32(v)) => Ok(Some(*v)),
        Some(other) => invalid(format!("{key}: expected uint32, got {}", other.type_name())),
    }
}

fn get_f32(meta: &BTreeMap<String, MetaValue>, key: &str) -> Result<Option<f32>> {
    match meta.get(key) {
        None => Ok(None),
        Some(MetaValue::F32(v)) => Ok(Some(*v)),
        Some(other) => invalid(format!(
            "{key}: expected float32, got {}",
            other.type_name()
        )),
    }
}

fn get_bool(meta: &BTreeMap<String, MetaValue>, key: &str) -> Result<Option<bool>> {
    match meta.get(key) {
        None => Ok(None),
        Some(MetaValue::Bool(v)) => Ok(Some(*v)),
        Some(other) => invalid(format!("{key}: expected bool, got {}", other.type_name())),
    }
}

fn parse_canonical_usize(s: &str, what: &str) -> Result<usize> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return invalid(format!("{what}: invalid integer token {s:?}"));
    }
    if s.len() > 1 && s.starts_with('0') {
        return invalid(format!("{what}: non-canonical integer token {s:?}"));
    }
    s.parse::<usize>().map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{what}: integer overflow {s:?}"),
        )
    })
}

fn parse_finite_f64(s: &str, what: &str) -> Result<f64> {
    let token = s.trim();
    if token.is_empty() {
        return invalid(format!("{what}: empty numeric token"));
    }
    let value = token.parse::<f64>().map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{what}: invalid number {token:?}"),
        )
    })?;
    if !value.is_finite() {
        return invalid(format!("{what}: non-finite number {token:?}"));
    }
    Ok(value)
}

fn parse_dir_scales(s: &str, rank: usize) -> Result<Vec<f64>> {
    let tokens: Vec<&str> = s.split(',').collect();
    if tokens.len() != rank {
        return invalid(format!(
            "glp.dir_scales: expected {rank} values, got {}",
            tokens.len()
        ));
    }
    let mut scales = Vec::with_capacity(tokens.len());
    for token in tokens {
        scales.push(parse_finite_f64(token, "glp.dir_scales")?);
    }
    Ok(scales)
}

fn parse_layer_scales(s: &str) -> Result<BTreeMap<usize, f64>> {
    let mut scales = BTreeMap::new();
    for token in s.split(',') {
        let token = token.trim();
        let (layer_str, mult_str) = token.split_once(':').ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("glp.layer_scales: bad pair {token:?}"),
            )
        })?;
        if mult_str.contains(':') {
            return invalid(format!("glp.layer_scales: bad pair {token:?}"));
        }
        let layer = parse_canonical_usize(layer_str, "glp.layer_scales")?;
        let mult = parse_finite_f64(mult_str, "glp.layer_scales")?;
        if scales.insert(layer, mult).is_some() {
            return invalid(format!("glp.layer_scales: duplicate layer {layer}"));
        }
    }
    Ok(scales)
}

fn parse_layer_ids(s: &str) -> Result<BTreeSet<usize>> {
    let mut ids = BTreeSet::new();
    for token in s.split(',') {
        let token = token.trim();
        let id = parse_canonical_usize(token, "glp.layer_ids_zero_based")?;
        if !ids.insert(id) {
            return invalid(format!("glp.layer_ids_zero_based: duplicate layer id {id}"));
        }
    }
    Ok(ids)
}

fn normalize_sha256(s: &str) -> Result<String> {
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return invalid("glp.content_sha256: expected 64 hex characters");
    }
    Ok(s.to_ascii_lowercase())
}

fn is_v4_metadata_key(key: &str) -> bool {
    matches!(
        key,
        "glp.clamp"
            | "glp.stream_convention"
            | "glp.layer_biases"
            | "glp.orientation_margin"
            | "glp.clamp_tau"
            | "glp.layer_taus"
    ) || key.starts_with("glp.probe")
}

fn parse_meta(meta: &BTreeMap<String, MetaValue>) -> Result<ParsedMeta> {
    for key in meta.keys() {
        if is_v4_metadata_key(key) {
            return invalid(format!(
                "GLP v4 metadata key {key} is not supported by this v1-v3 reader"
            ));
        }
    }

    let mode = get_string(meta, "glp.mode")?.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "glp.mode missing: this projective consumer requires glp.mode=project",
        )
    })?;
    if mode != "project" {
        return invalid(format!(
            "glp.mode={mode:?}: unrecognised mode; this consumer implements only project"
        ));
    }

    let spec_version = get_u32(meta, "glp.spec_version")?
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "glp.spec_version missing"))?;
    if spec_version == 0 {
        return invalid("glp.spec_version=0 is invalid");
    }
    if spec_version >= 4 {
        return invalid(format!(
            "glp.spec_version={spec_version}: GLP v4+ is not supported by this v1-v3 reader"
        ));
    }

    let hook_str = get_string(meta, "glp.hook_point")?
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "glp.hook_point missing"))?;
    let hook_point = match (spec_version, hook_str) {
        (1..=3, "residual_stream_post_layer") => HookPoint::ResidualStreamPostLayer,
        (3, "hc_fold_pre_engram") => HookPoint::HcFoldPreEngram,
        (1 | 2, "hc_fold_pre_engram") => {
            return invalid("glp.hook_point=hc_fold_pre_engram requires glp.spec_version=3");
        }
        _ => {
            return invalid(format!(
                "glp.hook_point={hook_str:?}: unsupported hook point"
            ));
        }
    };

    let alpha_default = match get_f32(meta, "glp.alpha_default")? {
        None => 1.0,
        Some(v) if v.is_finite() => f64::from(v),
        Some(v) => return invalid(format!("glp.alpha_default is not finite: {v}")),
    };

    let rank = get_u32(meta, "glp.rank")?.unwrap_or(1);
    if rank == 0 {
        return invalid("glp.rank=0 is invalid; rank must be >= 1");
    }
    let rank_usize = usize::try_from(rank)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "glp.rank overflows usize"))?;
    if spec_version == 1 && rank > 1 {
        return invalid(format!("glp.rank={rank} requires glp.spec_version >= 2"));
    }

    let orthonormal = get_bool(meta, "glp.orthonormal")?.unwrap_or(false);
    if rank > 1 && !orthonormal {
        return invalid("glp.rank > 1 requires typed glp.orthonormal=true");
    }

    let has_dir_scales = meta.contains_key("glp.dir_scales");
    let has_layer_scales = meta.contains_key("glp.layer_scales");
    if spec_version == 1 && (has_dir_scales || has_layer_scales) {
        return invalid("glp.dir_scales/glp.layer_scales require glp.spec_version >= 2");
    }
    let dir_scales = match get_string(meta, "glp.dir_scales")? {
        None => None,
        Some(s) => Some(parse_dir_scales(s, rank_usize)?),
    };
    let layer_scales = match get_string(meta, "glp.layer_scales")? {
        None => None,
        Some(s) => Some(parse_layer_scales(s)?),
    };

    let layer_ids = match get_string(meta, "glp.layer_ids_zero_based")? {
        None => None,
        Some(s) => Some(parse_layer_ids(s)?),
    };

    let content_sha256 = match get_string(meta, "glp.content_sha256")? {
        None => None,
        Some(s) => Some(normalize_sha256(s)?),
    };

    let alignment = match get_u32(meta, "general.alignment")? {
        None => DEFAULT_ALIGNMENT as usize,
        Some(0) => return invalid("general.alignment=0 is invalid"),
        Some(v) if v % 8 != 0 => {
            return invalid(format!(
                "general.alignment={v} must be a nonzero multiple of 8"
            ));
        }
        Some(v) => usize::try_from(v).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "general.alignment overflows usize",
            )
        })?,
    };

    Ok(ParsedMeta {
        spec_version,
        hook_point,
        alpha_default,
        rank,
        orthonormal,
        dir_scales,
        layer_scales,
        layer_ids,
        content_sha256,
        alignment,
    })
}

fn parse_direction_name(name: &str, rank: usize) -> Result<(usize, usize)> {
    let rest = name.strip_prefix("direction.").ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: not a direction tensor"),
        )
    })?;
    let mut parts = rest.split('.');
    let layer_str = parts.next().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: malformed direction name"),
        )
    })?;
    let layer = parse_canonical_usize(layer_str, name)?;
    let second = parts.next();
    let third = parts.next();
    if third.is_some() {
        return invalid(format!("{name}: malformed direction name"));
    }
    let j = match second {
        None => 0,
        Some(j_str) => {
            let j = parse_canonical_usize(j_str, name)?;
            if j == 0 {
                return invalid(format!(
                    "{name}: non-canonical rank index; use direction.N for j=0"
                ));
            }
            j
        }
    };
    if layer == 0 {
        return invalid(format!(
            "{name}: direction.0 is rejected by this consumer (no layer-0 apply)"
        ));
    }
    if j >= rank {
        return invalid(format!(
            "{name}: direction index {j} is out of range for rank {rank}"
        ));
    }
    Ok((layer, j))
}

fn align_up(pos: usize, align: usize) -> Result<usize> {
    if align == 0 {
        return invalid("alignment must be nonzero");
    }
    let rem = pos % align;
    if rem == 0 {
        Ok(pos)
    } else {
        pos.checked_add(align - rem)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "alignment overflow"))
    }
}

fn validate_orthogonality_work(rank: u32, width: usize, layers: usize) -> Result<()> {
    if rank <= 1 {
        return Ok(());
    }
    let pairs = u128::from(rank) * u128::from(rank - 1) / 2;
    let work = pairs
        .checked_mul(width as u128)
        .and_then(|work| work.checked_mul(layers as u128))
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "orthogonality validation work overflows",
            )
        })?;
    if work > MAX_ORTHOGONALITY_WORK {
        return invalid(format!(
            "orthogonality validation work {work} exceeds limit {MAX_ORTHOGONALITY_WORK}"
        ));
    }
    Ok(())
}

/// Read a GLP GGUF file from a byte slice.
///
/// Only GLP v1, v2 and v3 are accepted. v4 keys and tensors are rejected.
/// All checks fail closed with `io::ErrorKind::InvalidData`.
pub fn read_glp(data: &[u8]) -> Result<GlpFile> {
    let mut cursor = Cursor::new(data);
    if data.len() < 4 || cursor.take(4)? != GGUF_MAGIC {
        return invalid("not a GGUF file");
    }
    let version = cursor.read_u32()?;
    if version != GGUF_VERSION {
        return invalid(format!(
            "GGUF version {version} is not supported; expected v3"
        ));
    }
    let n_tensors = cursor.read_u64()?;
    let n_kv = cursor.read_u64()?;

    let mut meta = BTreeMap::new();
    for _ in 0..n_kv {
        let key = cursor.read_string_owned("metadata key")?;
        let vtype = cursor.read_u32()?;
        let value = read_meta_value_typed(&mut cursor, vtype, 0)?;
        match meta.entry(key) {
            Entry::Vacant(entry) => {
                entry.insert(value);
            }
            Entry::Occupied(entry) => {
                return invalid(format!("duplicate metadata key {:?}", entry.key()));
            }
        }
    }

    // Metadata gates run before any tensor data allocation.
    let parsed = parse_meta(&meta)?;
    let rank_usize = usize::try_from(parsed.rank)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "glp.rank overflows usize"))?;

    let mut tensors = BTreeMap::new();
    for _ in 0..n_tensors {
        let name = cursor.read_string_owned("tensor name")?;
        let ndim = cursor.read_u32()?;
        let dim_bytes = u64::from(ndim).checked_mul(8).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "tensor dimension count overflow",
            )
        })?;
        if dim_bytes > cursor.remaining() as u64 {
            return invalid("tensor dimension count exceeds remaining input");
        }
        let mut dims = Vec::new();
        for _ in 0..ndim {
            dims.push(cursor.read_u64()?);
        }
        let dtype = cursor.read_u32()?;
        let offset = cursor.read_u64()?;
        match tensors.entry(name) {
            Entry::Vacant(entry) => {
                entry.insert(TensorInfo {
                    dims,
                    dtype,
                    offset,
                });
            }
            Entry::Occupied(entry) => {
                return invalid(format!("duplicate tensor name {:?}", entry.key()));
            }
        }
    }
    let metadata_end = cursor.pos;

    let mut layers: BTreeMap<usize, BTreeMap<usize, &TensorInfo>> = BTreeMap::new();
    let mut width: Option<usize> = None;
    for (name, tensor) in &tensors {
        if name == "probe" || name.starts_with("probe.") {
            return invalid(format!(
                "tensor {name}: GLP v4 probe tensors are not supported by this v1-v3 reader"
            ));
        }
        if name == "direction" {
            return invalid("malformed direction tensor name \"direction\"");
        }
        if !name.starts_with("direction.") {
            // Non-direction tensors are not materialized.
            continue;
        }
        let (layer, j) = parse_direction_name(name, rank_usize)?;
        if tensor.dtype != 0 {
            return invalid(format!(
                "{name}: expected F32 dtype (0), got {}",
                tensor.dtype
            ));
        }
        if tensor.dims.len() != 1 {
            return invalid(format!(
                "{name}: expected a 1-D direction, got {} dimensions",
                tensor.dims.len()
            ));
        }
        let dim = tensor.dims[0];
        if dim == 0 {
            return invalid(format!("{name}: direction must be nonempty"));
        }
        let w = usize::try_from(dim).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{name}: dimension overflows usize"),
            )
        })?;
        if w.checked_mul(4).is_none() {
            return invalid(format!("{name}: byte size overflow"));
        }
        match width {
            None => width = Some(w),
            Some(existing) if existing == w => {}
            Some(existing) => {
                return invalid(format!(
                    "inconsistent direction widths: {name} has {w}, expected {existing}"
                ));
            }
        }
        let comp = layers.entry(layer).or_default();
        if comp.insert(j, tensor).is_some() {
            return invalid(format!("{name}: duplicate direction coordinate"));
        }
    }

    let width = match width {
        Some(w) => w,
        None => return invalid("no direction.N tensors found"),
    };
    if layers.is_empty() {
        return invalid("no direction.N tensors found");
    }
    if rank_usize > width {
        return invalid(format!(
            "glp.rank={} exceeds direction width {width}",
            parsed.rank
        ));
    }
    for (layer, comp) in &layers {
        if comp.len() != rank_usize {
            return invalid(format!(
                "layer {layer}: incomplete rank basis: expected {rank_usize} directions, got {}",
                comp.len()
            ));
        }
        for (expected, j) in comp.keys().enumerate() {
            if *j != expected {
                return invalid(format!(
                    "layer {layer}: non-contiguous rank basis at direction index {}",
                    expected
                ));
            }
        }
    }

    validate_orthogonality_work(parsed.rank, width, layers.len())?;

    if let Some(declared) = &parsed.layer_ids {
        let actual: BTreeSet<usize> = layers.keys().copied().collect();
        if *declared != actual {
            return invalid(format!(
                "glp.layer_ids_zero_based declares {:?} but tensors resolve to {:?}",
                declared, actual
            ));
        }
    }

    for &layer in layers.keys() {
        for j in 0..rank_usize {
            let alpha = effective_alpha(
                parsed.alpha_default,
                parsed.dir_scales.as_deref(),
                parsed.layer_scales.as_ref(),
                layer,
                j,
            );
            if !alpha.is_finite() {
                return invalid(format!(
                    "effective alpha for layer {layer} direction {j} is not finite"
                ));
            }
        }
    }

    let byte_len = width.checked_mul(4).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "direction byte size overflow")
    })?;
    let data_start = align_up(metadata_end, parsed.alignment)?;
    let mut spans: BTreeMap<(usize, usize), (usize, usize)> = BTreeMap::new();
    for (layer, comp) in &layers {
        for (&j, tensor) in comp {
            let off = usize::try_from(tensor.offset).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "tensor offset overflows usize")
            })?;
            if off % parsed.alignment != 0 {
                return invalid(format!(
                    "direction.{layer} (j={j}): tensor offset {off} is not aligned to general.alignment {}",
                    parsed.alignment
                ));
            }
            let start = data_start.checked_add(off).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "tensor data range overflow")
            })?;
            let end = start.checked_add(byte_len).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "tensor data range overflow")
            })?;
            if end > data.len() {
                return invalid(format!(
                    "direction.{layer} (j={j}): tensor data out of bounds"
                ));
            }
            spans.insert((*layer, j), (start, end));
        }
    }
    let mut ordered: Vec<(usize, usize)> = spans.values().copied().collect();
    ordered.sort_unstable();
    for pair in ordered.windows(2) {
        if pair[1].0 < pair[0].1 {
            return invalid("overlapping direction tensor data ranges");
        }
    }

    // Verify the content hash over the raw tensor spans before expensive
    // norm and orthogonality checks.
    if let Some(expected) = &parsed.content_sha256 {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        for (&layer, comp) in &layers {
            for &j in comp.keys() {
                let (start, end) = *spans.get(&(layer, j)).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "internal missing direction span",
                    )
                })?;
                hasher.update(&data[start..end]);
            }
        }
        let computed = format!("{:x}", hasher.finalize());
        if computed != *expected {
            return invalid(format!(
                "glp.content_sha256 mismatch: computed {computed} vs declared {expected}"
            ));
        }
    }

    // Materialize only the validated, non-overlapping direction ranges.
    let mut directions: BTreeMap<usize, Vec<Vec<f32>>> = BTreeMap::new();
    for (&layer, comp) in &layers {
        let mut basis = Vec::with_capacity(comp.len());
        for &j in comp.keys() {
            let (start, end) = *spans.get(&(layer, j)).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "internal missing direction span",
                )
            })?;
            let bytes = &data[start..end];
            let mut values = Vec::with_capacity(width);
            for chunk in bytes.as_chunks::<4>().0 {
                let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !value.is_finite() {
                    return invalid(format!(
                        "direction.{layer} (j={j}): non-finite value {value}"
                    ));
                }
                values.push(value);
            }
            let norm_sq: f64 = values
                .iter()
                .fold(0.0f64, |acc, &v| acc + f64::from(v) * f64::from(v));
            let norm = norm_sq.sqrt();
            if !norm.is_finite() || (norm - 1.0).abs() > UNIT_TOLERANCE {
                return invalid(format!(
                    "direction.{layer} (j={j}): unit norm violated (norm={norm})"
                ));
            }
            basis.push(values);
        }
        if parsed.rank > 1 {
            for a in 0..basis.len() {
                for b in (a + 1)..basis.len() {
                    let dot: f64 = basis[a]
                        .iter()
                        .zip(&basis[b])
                        .fold(0.0f64, |acc, (&x, &y)| acc + f64::from(x) * f64::from(y));
                    if !dot.is_finite() || dot.abs() > ORTHOGONALITY_TOLERANCE {
                        return invalid(format!(
                            "layer {layer}: basis is not orthonormal (dot({a},{b})={dot})"
                        ));
                    }
                }
            }
        }
        directions.insert(layer, basis);
    }

    Ok(GlpFile {
        meta,
        spec_version: parsed.spec_version,
        hook_point: parsed.hook_point,
        alpha_default: parsed.alpha_default,
        rank: parsed.rank,
        orthonormal: parsed.orthonormal,
        dir_scales: parsed.dir_scales,
        layer_scales: parsed.layer_scales,
        directions,
        width,
    })
}

/// Map a fold-site direction index to the fold site it steers.
///
/// `direction.N` steers the fold consuming layer N's FFN write: the start-fold
/// of layer N+1 when N is below the final layer, otherwise the post-loop fold.
pub fn fold_site_for_direction(direction_idx: usize, total_layers: usize) -> Result<FoldSite> {
    if total_layers == 0 {
        return invalid("total_layers must be nonzero");
    }
    if direction_idx == 0 {
        return invalid("direction.0 is rejected by this consumer");
    }
    if direction_idx >= total_layers {
        return invalid(format!(
            "direction.{direction_idx} is out of range for total_layers={total_layers}"
        ));
    }
    let next = direction_idx
        .checked_add(1)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "fold site overflow"))?;
    if next < total_layers {
        Ok(FoldSite::StartFold(next))
    } else {
        Ok(FoldSite::PostLoop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::catch_unwind;

    const WIDTH: usize = 4;

    #[derive(Clone)]
    enum Val {
        U8(u8),
        I8(i8),
        U16(u16),
        I16(i16),
        U32(u32),
        I32(i32),
        F32(f32),
        Bool(bool),
        Str(String),
        U64(u64),
        I64(i64),
        F64(f64),
        ArrayU32(Vec<u32>),
        ArrayStr(Vec<&'static str>),
        Raw(u32, Vec<u8>),
    }

    impl Val {
        fn vtype(&self) -> u32 {
            match self {
                Val::U8(_) => 0,
                Val::I8(_) => 1,
                Val::U16(_) => 2,
                Val::I16(_) => 3,
                Val::U32(_) => 4,
                Val::I32(_) => 5,
                Val::F32(_) => 6,
                Val::Bool(_) => 7,
                Val::Str(_) => 8,
                Val::ArrayU32(_) | Val::ArrayStr(_) => 9,
                Val::Raw(vtype, _) => *vtype,
                Val::U64(_) => 10,
                Val::I64(_) => 11,
                Val::F64(_) => 12,
            }
        }

        fn write_payload(&self, buf: &mut Vec<u8>) {
            fn push_str(buf: &mut Vec<u8>, s: &str) {
                buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
                buf.extend_from_slice(s.as_bytes());
            }
            match self {
                Val::U8(v) => buf.push(*v),
                Val::I8(v) => buf.extend_from_slice(&v.to_le_bytes()),
                Val::U16(v) => buf.extend_from_slice(&v.to_le_bytes()),
                Val::I16(v) => buf.extend_from_slice(&v.to_le_bytes()),
                Val::U32(v) => buf.extend_from_slice(&v.to_le_bytes()),
                Val::I32(v) => buf.extend_from_slice(&v.to_le_bytes()),
                Val::F32(v) => buf.extend_from_slice(&v.to_le_bytes()),
                Val::Bool(v) => buf.push(u8::from(*v)),
                Val::Str(v) => push_str(buf, v),
                Val::U64(v) => buf.extend_from_slice(&v.to_le_bytes()),
                Val::I64(v) => buf.extend_from_slice(&v.to_le_bytes()),
                Val::F64(v) => buf.extend_from_slice(&v.to_le_bytes()),
                Val::ArrayU32(items) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for v in items {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
                Val::ArrayStr(items) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for s in items {
                        push_str(buf, s);
                    }
                }
                Val::Raw(_, bytes) => buf.extend_from_slice(bytes),
            }
        }
    }

    #[derive(Clone)]
    struct TensorSpec {
        name: String,
        dims: Vec<u64>,
        dtype: u32,
        data: Vec<u8>,
        offset: Option<u64>,
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn tensor_from_vals(name: impl Into<String>, vals: &[f32]) -> TensorSpec {
        TensorSpec {
            name: name.into(),
            dims: vec![vals.len() as u64],
            dtype: 0,
            data: f32_bytes(vals),
            offset: None,
        }
    }

    fn dir_tensor(layer: usize, j: Option<usize>, vals: &[f32]) -> TensorSpec {
        let name = match j {
            None => format!("direction.{layer}"),
            Some(j) => format!("direction.{layer}.{j}"),
        };
        tensor_from_vals(name, vals)
    }

    fn delta(i: usize) -> Vec<f32> {
        delta_width(WIDTH, i)
    }

    fn delta_width(width: usize, i: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; width];
        v[i] = 1.0;
        v
    }

    fn unit_scaled(i: usize, scale: f32) -> Vec<f32> {
        let mut v = delta(i);
        for x in &mut v {
            *x *= scale;
        }
        v
    }

    fn build_gguf(
        version: u32,
        alignment: usize,
        meta: &[(&str, Val)],
        tensors: &[TensorSpec],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (key, value) in meta {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&value.vtype().to_le_bytes());
            value.write_payload(&mut out);
        }
        let mut offsets = Vec::with_capacity(tensors.len());
        let mut data_buf = Vec::new();
        for tensor in tensors {
            let off = match tensor.offset {
                Some(off) => {
                    data_buf.extend_from_slice(&tensor.data);
                    off
                }
                None => {
                    let rem = data_buf.len() % alignment;
                    if rem != 0 {
                        data_buf.resize(data_buf.len() + (alignment - rem), 0);
                    }
                    let off = data_buf.len() as u64;
                    data_buf.extend_from_slice(&tensor.data);
                    off
                }
            };
            offsets.push(off);
        }
        for (tensor, offset) in tensors.iter().zip(&offsets) {
            out.extend_from_slice(&(tensor.name.len() as u64).to_le_bytes());
            out.extend_from_slice(tensor.name.as_bytes());
            out.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
            for d in &tensor.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&tensor.dtype.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
        }
        let rem = out.len() % alignment;
        if rem != 0 {
            out.resize(out.len() + (alignment - rem), 0);
        }
        out.extend_from_slice(&data_buf);
        out
    }

    fn base_meta(version: u32, hook: &'static str) -> Vec<(&'static str, Val)> {
        vec![
            ("glp.mode", Val::Str("project".into())),
            ("glp.spec_version", Val::U32(version)),
            ("glp.hook_point", Val::Str(hook.into())),
        ]
    }

    fn read_ok(data: &[u8]) -> GlpFile {
        read_glp(data).expect("valid GLP")
    }

    fn assert_invalid(data: &[u8]) {
        let err = read_glp(data).expect_err("expected InvalidData");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    fn raw_array(elem_type: u32, len: u64, payload: Vec<u8>) -> Vec<u8> {
        let mut out = elem_type.to_le_bytes().to_vec();
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    fn find_bytes(haystack: &[u8], needle: &[u8]) -> usize {
        haystack
            .windows(needle.len())
            .position(|window| window == needle)
            .expect("fixture bytes not found")
    }

    fn sha256_chunks(chunks: &[&[u8]]) -> String {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        for chunk in chunks {
            hasher.update(chunk);
        }
        format!("{:x}", hasher.finalize())
    }

    fn v1_fixture() -> Vec<u8> {
        let mut meta = base_meta(1, "residual_stream_post_layer");
        meta.push(("glp.layer_ids_zero_based", Val::Str("2,1".into())));
        let tensors = vec![
            dir_tensor(1, None, &delta(0)),
            dir_tensor(2, None, &delta(1)),
        ];
        build_gguf(3, 32, &meta, &tensors)
    }

    fn v2_fixture() -> Vec<u8> {
        let d10 = delta(0);
        let d11 = delta(1);
        let d20 = delta(0);
        let d21 = delta(2);
        let hash = sha256_chunks(&[
            &f32_bytes(&d10),
            &f32_bytes(&d11),
            &f32_bytes(&d20),
            &f32_bytes(&d21),
        ])
        .to_uppercase();
        let mut meta = base_meta(2, "residual_stream_post_layer");
        meta.extend([
            ("glp.rank", Val::U32(2)),
            ("glp.orthonormal", Val::Bool(true)),
            ("glp.alpha_default", Val::F32(4.0)),
            ("glp.dir_scales", Val::Str("1.0,0.5".into())),
            ("glp.layer_scales", Val::Str("1:0.25".into())),
            ("glp.layer_ids_zero_based", Val::Str("2,1".into())),
            ("glp.content_sha256", Val::Str(hash)),
        ]);
        // Declared out of canonical order: hash and directions must still follow (layer, j).
        let tensors = vec![
            dir_tensor(2, None, &d20),
            dir_tensor(2, Some(1), &d21),
            dir_tensor(1, None, &d10),
            dir_tensor(1, Some(1), &d11),
        ];
        build_gguf(3, 32, &meta, &tensors)
    }

    fn v3_fixture(hook: &'static str) -> Vec<u8> {
        let meta = base_meta(3, hook);
        let tensors = vec![
            dir_tensor(38, None, &delta(0)),
            dir_tensor(39, None, &delta(1)),
        ];
        build_gguf(3, 32, &meta, &tensors)
    }

    #[test]
    fn valid_v1_reads_typed_metadata_and_directions() {
        let glp = read_ok(&v1_fixture());
        assert_eq!(glp.spec_version, 1);
        assert_eq!(glp.hook_point, HookPoint::ResidualStreamPostLayer);
        assert_eq!(glp.alpha_default, 1.0);
        assert_eq!(glp.rank, 1);
        assert_eq!(glp.width, WIDTH);
        assert_eq!(glp.meta.get("glp.spec_version"), Some(&MetaValue::U32(1)));
        assert_eq!(glp.directions.len(), 2);
        assert_eq!(glp.directions[&1], vec![delta(0)]);
        assert_eq!(glp.directions[&2], vec![delta(1)]);
        assert_eq!(glp.alpha_for(1, 0), Some(1.0));
        assert_eq!(glp.alpha_for(1, 1), None);
    }

    #[test]
    fn valid_v2_rank_k_scales_and_hash() {
        let glp = read_ok(&v2_fixture());
        assert_eq!(glp.spec_version, 2);
        assert_eq!(glp.rank, 2);
        assert!(glp.orthonormal);
        assert_eq!(glp.alpha_default, 4.0);
        assert_eq!(glp.dir_scales, Some(vec![1.0, 0.5]));
        assert_eq!(glp.layer_scales, Some(BTreeMap::from([(1, 0.25)])));
        assert_eq!(glp.directions[&1], vec![delta(0), delta(1)]);
        assert_eq!(glp.directions[&2], vec![delta(0), delta(2)]);
        assert_eq!(glp.alpha_for(1, 0), Some(1.0));
        assert_eq!(glp.alpha_for(1, 1), Some(0.5));
        assert_eq!(glp.alpha_for(2, 0), Some(4.0));
        assert_eq!(glp.alpha_for(2, 1), Some(2.0));
        assert_eq!(glp.alpha_for(9, 0), None);
    }

    #[test]
    fn valid_v3_fold_and_residual_hooks() {
        let fold = read_ok(&v3_fixture("hc_fold_pre_engram"));
        assert_eq!(fold.spec_version, 3);
        assert_eq!(fold.hook_point, HookPoint::HcFoldPreEngram);
        assert_eq!(
            fold.directions.keys().copied().collect::<Vec<_>>(),
            vec![38, 39]
        );

        let residual = read_ok(&v3_fixture("residual_stream_post_layer"));
        assert_eq!(residual.hook_point, HookPoint::ResidualStreamPostLayer);
    }

    #[test]
    fn fold_site_mapping_is_distinct_for_layer_38_and_39() {
        assert_eq!(
            fold_site_for_direction(38, 40).expect("layer 38"),
            FoldSite::StartFold(39)
        );
        assert_eq!(
            fold_site_for_direction(39, 40).expect("layer 39"),
            FoldSite::PostLoop
        );
        assert_eq!(
            fold_site_for_direction(1, 40).expect("layer 1"),
            FoldSite::StartFold(2)
        );
        assert_eq!(
            fold_site_for_direction(1, 2).expect("penultimate"),
            FoldSite::PostLoop
        );
        assert_eq!(
            fold_site_for_direction(0, 40).expect_err("layer 0").kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            fold_site_for_direction(40, 40)
                .expect_err("out of range")
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            fold_site_for_direction(1, 0).expect_err("no layers").kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn parses_or_skips_all_gguf_metadata_types_and_skips_unrelated_tensors() {
        let mut meta = base_meta(1, "residual_stream_post_layer");
        meta.extend([
            ("general.u8", Val::U8(1)),
            ("general.i8", Val::I8(-2)),
            ("general.u16", Val::U16(3)),
            ("general.i16", Val::I16(-4)),
            ("general.u32", Val::U32(5)),
            ("general.i32", Val::I32(-6)),
            ("general.f32", Val::F32(7.5)),
            ("general.bool", Val::Bool(true)),
            ("general.str", Val::Str("hello".into())),
            ("general.u64", Val::U64(8)),
            ("general.i64", Val::I64(-9)),
            ("general.f64", Val::F64(10.5)),
            ("general.arr.u32", Val::ArrayU32(vec![1, 2, 3])),
            ("general.arr.str", Val::ArrayStr(vec!["a", "b"])),
        ]);
        let mut extra = tensor_from_vals("unrelated.tensor", &[0.0f32; WIDTH]);
        extra.dtype = 1; // non-direction tensor is not materialized or dtype-checked
        let tensors = vec![extra, dir_tensor(1, None, &delta(0))];
        let glp = read_ok(&build_gguf(3, 32, &meta, &tensors));
        assert_eq!(glp.meta.get("general.i8"), Some(&MetaValue::I8(-2)));
        assert_eq!(glp.meta.get("general.f64"), Some(&MetaValue::F64(10.5)));
        assert!(matches!(
            glp.meta.get("general.arr.str"),
            Some(MetaValue::Array {
                elem_type: 8,
                len: 2
            })
        ));
        assert_eq!(glp.directions[&1], vec![delta(0)]);
    }

    #[test]
    fn rejects_bad_spec_version_and_v4() {
        let tensors = vec![dir_tensor(1, None, &delta(0))];
        for spec in [
            Val::U32(4),
            Val::U32(5),
            Val::U32(u32::MAX),
            Val::U32(0),
            Val::I32(-1),
            Val::I32(3),
            Val::I64(3),
            Val::F32(3.0),
            Val::F64(3.0),
            Val::U64(3),
            Val::Str("3".into()),
        ] {
            let mut meta = base_meta(1, "residual_stream_post_layer");
            meta[1] = ("glp.spec_version", spec);
            assert_invalid(&build_gguf(3, 32, &meta, &tensors));
        }
        let mut missing = base_meta(1, "residual_stream_post_layer");
        missing.remove(1);
        assert_invalid(&build_gguf(3, 32, &missing, &tensors));

        for version in [1, 2, 3] {
            let meta = base_meta(version, "residual_stream_post_layer");
            read_ok(&build_gguf(3, 32, &meta, &tensors));
        }
        // GGUF container version must be v3.
        let meta = base_meta(1, "residual_stream_post_layer");
        assert_invalid(&build_gguf(2, 32, &meta, &tensors));
        assert_invalid(&build_gguf(4, 32, &meta, &tensors));
    }

    #[test]
    fn rejects_v4_keys_and_probe_tensors() {
        let tensors = vec![dir_tensor(1, None, &delta(0))];
        for (key, value) in [
            ("glp.clamp", Val::Str("none".into())),
            ("glp.stream_convention", Val::Str("single".into())),
            ("glp.layer_biases", Val::Str("1:0.0".into())),
            ("glp.probe_sha256", Val::Str("0".repeat(64))),
            ("glp.orientation_margin", Val::Str("1:1.0".into())),
            ("glp.clamp_tau", Val::Str("1:0.0".into())),
            ("glp.layer_taus", Val::Str("1:0.0".into())),
            ("glp.probe.extra", Val::Str("x".into())),
        ] {
            let mut meta = base_meta(3, "residual_stream_post_layer");
            meta.push((key, value));
            assert_invalid(&build_gguf(3, 32, &meta, &tensors));
        }
        for name in ["probe", "probe.1", "probe.1.0"] {
            let meta = base_meta(3, "residual_stream_post_layer");
            let probe = tensor_from_vals(name, &delta(0));
            assert_invalid(&build_gguf(3, 32, &meta, &[probe]));
        }
    }

    #[test]
    fn rejects_bad_mode_and_hook_points() {
        let tensors = vec![dir_tensor(1, None, &delta(0))];
        for mode in [
            Val::Str("add".into()),
            Val::Str("ablate".into()),
            Val::U32(1),
        ] {
            let mut meta = base_meta(1, "residual_stream_post_layer");
            meta[0] = ("glp.mode", mode);
            assert_invalid(&build_gguf(3, 32, &meta, &tensors));
        }
        let mut missing = base_meta(1, "residual_stream_post_layer");
        missing.remove(0);
        assert_invalid(&build_gguf(3, 32, &missing, &tensors));

        for hook in [
            "ffn_out_pre_residual",
            "attn_out_pre_residual",
            "other_hook",
            "hc_fold_pre_engram",
        ] {
            let version = if hook == "hc_fold_pre_engram" { 2 } else { 3 };
            let meta = base_meta(version, hook);
            assert_invalid(&build_gguf(3, 32, &meta, &tensors));
        }
        let mut no_hook = base_meta(3, "residual_stream_post_layer");
        no_hook.remove(2);
        assert_invalid(&build_gguf(3, 32, &no_hook, &tensors));
    }

    #[test]
    fn rejects_bad_rank_and_direction_names() {
        let rank2_meta = || {
            let mut meta = base_meta(2, "residual_stream_post_layer");
            meta.push(("glp.rank", Val::U32(2)));
            meta.push(("glp.orthonormal", Val::Bool(true)));
            meta
        };
        let one_dir = vec![dir_tensor(1, None, &delta(0))];

        for bad_rank in [
            Val::U32(0),
            Val::I32(-1),
            Val::I32(2),
            Val::U64(2),
            Val::F32(2.0),
            Val::Str("2".into()),
        ] {
            let mut meta = base_meta(2, "residual_stream_post_layer");
            meta.push(("glp.rank", bad_rank));
            meta.push(("glp.orthonormal", Val::Bool(true)));
            assert_invalid(&build_gguf(3, 32, &meta, &one_dir));
        }

        // v1 rejects rank > 1 even with a complete orthonormal basis.
        let mut v1_rank2 = base_meta(1, "residual_stream_post_layer");
        v1_rank2.push(("glp.rank", Val::U32(2)));
        v1_rank2.push(("glp.orthonormal", Val::Bool(true)));
        let basis = vec![
            dir_tensor(1, None, &delta(0)),
            dir_tensor(1, Some(1), &delta(1)),
        ];
        assert_invalid(&build_gguf(3, 32, &v1_rank2, &basis));

        // Missing / false / wrong-typed orthonormal for rank > 1.
        let mut missing_orth = rank2_meta();
        missing_orth.pop();
        assert_invalid(&build_gguf(3, 32, &missing_orth, &basis));
        let mut false_orth = rank2_meta();
        false_orth[4] = ("glp.orthonormal", Val::Bool(false));
        assert_invalid(&build_gguf(3, 32, &false_orth, &basis));
        let mut string_orth = rank2_meta();
        string_orth[4] = ("glp.orthonormal", Val::Str("true".into()));
        assert_invalid(&build_gguf(3, 32, &string_orth, &basis));

        // Incomplete rank basis and out-of-range / non-canonical names.
        let only_j0 = vec![dir_tensor(1, None, &delta(0))];
        assert_invalid(&build_gguf(3, 32, &rank2_meta(), &only_j0));

        for name in [
            "direction.0",
            "direction.01",
            "direction.x",
            "direction.1.0",
            "direction.1.2",
            "direction.1.0.1",
            "direction.",
            "direction.1.",
            "direction",
        ] {
            let meta = base_meta(2, "residual_stream_post_layer");
            let mut meta = meta;
            meta.push(("glp.rank", Val::U32(2)));
            meta.push(("glp.orthonormal", Val::Bool(true)));
            let tensors = vec![
                dir_tensor(1, None, &delta(0)),
                tensor_from_vals(name, &delta(1)),
            ];
            assert_invalid(&build_gguf(3, 32, &meta, &tensors));
        }
    }

    #[test]
    fn rejects_nonfinite_nonunit_nonorthonormal_and_bad_shapes() {
        let meta = || base_meta(1, "residual_stream_post_layer");
        for bad in [
            vec![f32::NAN, 0.0, 0.0, 0.0],
            vec![f32::INFINITY, 0.0, 0.0, 0.0],
            vec![f32::NEG_INFINITY, 0.0, 0.0, 0.0],
            vec![2.0, 0.0, 0.0, 0.0],
            vec![1.01, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 0.0],
        ] {
            let tensors = vec![dir_tensor(1, None, &bad)];
            assert_invalid(&build_gguf(3, 32, &meta(), &tensors));
        }
        // Unit norm within 1e-3 is accepted and never renormalized.
        let near_unit = unit_scaled(0, 1.0005);
        let glp = read_ok(&build_gguf(
            3,
            32,
            &meta(),
            &[dir_tensor(1, None, &near_unit)],
        ));
        assert_eq!(glp.directions[&1][0], near_unit);

        let mut rank2 = base_meta(2, "residual_stream_post_layer");
        rank2.push(("glp.rank", Val::U32(2)));
        rank2.push(("glp.orthonormal", Val::Bool(true)));
        let s = 2.0f32.sqrt().recip();
        let non_ortho = vec![
            dir_tensor(1, None, &delta(0)),
            dir_tensor(1, Some(1), &[s, s, 0.0, 0.0]),
        ];
        assert_invalid(&build_gguf(3, 32, &rank2, &non_ortho));

        let mut two_d = dir_tensor(1, None, &delta(0));
        two_d.dims = vec![4, 1];
        assert_invalid(&build_gguf(3, 32, &meta(), &[two_d]));

        let mut empty = dir_tensor(1, None, &[]);
        empty.dims = vec![0];
        assert_invalid(&build_gguf(3, 32, &meta(), &[empty]));

        let mut huge_dim = dir_tensor(1, None, &delta(0));
        huge_dim.dims = vec![u64::MAX];
        assert_invalid(&build_gguf(3, 32, &meta(), &[huge_dim]));

        let mut wrong_dtype = dir_tensor(1, None, &delta(0));
        wrong_dtype.dtype = 1;
        assert_invalid(&build_gguf(3, 32, &meta(), &[wrong_dtype]));

        let narrow = tensor_from_vals("direction.2", &[1.0, 0.0]);
        let mismatched = vec![dir_tensor(1, None, &delta(0)), narrow];
        assert_invalid(&build_gguf(3, 32, &meta(), &mismatched));
    }

    #[test]
    fn rejects_bad_scales_and_alpha() {
        let one = vec![dir_tensor(1, None, &delta(0))];
        for key in ["glp.dir_scales", "glp.layer_scales"] {
            let mut meta = base_meta(1, "residual_stream_post_layer");
            let value = if key == "glp.dir_scales" {
                "1.0"
            } else {
                "1:1.0"
            };
            meta.push((key, Val::Str(value.into())));
            assert_invalid(&build_gguf(3, 32, &meta, &one));
        }

        let rank2_meta = || {
            let mut meta = base_meta(2, "residual_stream_post_layer");
            meta.push(("glp.rank", Val::U32(2)));
            meta.push(("glp.orthonormal", Val::Bool(true)));
            meta
        };
        let basis = vec![
            dir_tensor(1, None, &delta(0)),
            dir_tensor(1, Some(1), &delta(1)),
        ];

        for value in [
            "1.0",
            "1.0,0.5,2.0",
            "1.0,NaN",
            "1.0,inf",
            "1.0,,0.5",
            "1.0,abc",
            "",
        ] {
            let mut meta = rank2_meta();
            meta.push(("glp.dir_scales", Val::Str(value.into())));
            assert_invalid(&build_gguf(3, 32, &meta, &basis));
        }
        let mut wrong_type = rank2_meta();
        wrong_type.push(("glp.dir_scales", Val::U32(1)));
        assert_invalid(&build_gguf(3, 32, &wrong_type, &basis));

        for value in [
            "1:1.0,1:2.0",
            "1",
            "1:2:3",
            "x:1",
            "1:NaN",
            "1:inf",
            "18446744073709551616:1.0",
            "",
        ] {
            let mut meta = rank2_meta();
            meta.push(("glp.layer_scales", Val::Str(value.into())));
            assert_invalid(&build_gguf(3, 32, &meta, &basis));
        }
        let mut wrong_type = rank2_meta();
        wrong_type.push(("glp.layer_scales", Val::U32(1)));
        assert_invalid(&build_gguf(3, 32, &wrong_type, &basis));

        // layer_scales may name layers that carry no direction; lookup is per
        // steered layer and missing layers default to 1.0.
        let mut unsteered = base_meta(2, "residual_stream_post_layer");
        unsteered.push(("glp.layer_scales", Val::Str("1:0.5,9:2.0".into())));
        let glp = read_ok(&build_gguf(3, 32, &unsteered, &one));
        assert_eq!(glp.layer_scales, Some(BTreeMap::from([(1, 0.5), (9, 2.0)])));
        assert_eq!(glp.alpha_for(1, 0), Some(0.5));
        assert_eq!(glp.alpha_for(9, 0), None);

        for alpha in [Val::Str("1.0".into()), Val::U32(1)] {
            let mut meta = base_meta(2, "residual_stream_post_layer");
            meta.push(("glp.alpha_default", alpha));
            assert_invalid(&build_gguf(3, 32, &meta, &one));
        }
        for alpha in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut meta = base_meta(2, "residual_stream_post_layer");
            meta.push(("glp.alpha_default", Val::F32(alpha)));
            assert_invalid(&build_gguf(3, 32, &meta, &one));
        }

        let mut valid = base_meta(2, "residual_stream_post_layer");
        valid.push(("glp.dir_scales", Val::Str("2.0".into())));
        let glp = read_ok(&build_gguf(3, 32, &valid, &one));
        assert_eq!(glp.alpha_for(1, 0), Some(2.0));

        // Effective alpha products must stay finite and be rejected at load.
        let mut overflow_default_dir = base_meta(2, "residual_stream_post_layer");
        overflow_default_dir.push(("glp.alpha_default", Val::F32(f32::MAX)));
        overflow_default_dir.push(("glp.dir_scales", Val::Str("1e300".into())));
        assert_invalid(&build_gguf(3, 32, &overflow_default_dir, &one));

        let mut overflow_all = base_meta(2, "residual_stream_post_layer");
        overflow_all.push(("glp.alpha_default", Val::F32(4.0)));
        overflow_all.push(("glp.dir_scales", Val::Str("1e200".into())));
        overflow_all.push(("glp.layer_scales", Val::Str("1:1e200".into())));
        assert_invalid(&build_gguf(3, 32, &overflow_all, &one));

        let mut huge_finite = base_meta(2, "residual_stream_post_layer");
        huge_finite.push(("glp.alpha_default", Val::F32(2.0)));
        huge_finite.push(("glp.dir_scales", Val::Str("1e100".into())));
        huge_finite.push(("glp.layer_scales", Val::Str("1:1e100".into())));
        let glp = read_ok(&build_gguf(3, 32, &huge_finite, &one));
        let alpha = glp.alpha_for(1, 0).expect("finite huge alpha");
        assert!(alpha.is_finite());
        assert!(alpha > 1e199);

        let mut mutated = read_ok(&build_gguf(3, 32, &valid, &one));
        mutated.alpha_default = f64::MAX;
        mutated.dir_scales = Some(vec![f64::MAX]);
        assert_eq!(mutated.alpha_for(1, 0), None);
    }

    #[test]
    fn validates_layer_ids_as_sorted_sets() {
        let one = vec![dir_tensor(1, None, &delta(0))];
        for declared in ["1,1", "1,x", "", "1,2", "01", "0", "18446744073709551616"] {
            let mut meta = base_meta(1, "residual_stream_post_layer");
            meta.push(("glp.layer_ids_zero_based", Val::Str(declared.into())));
            assert_invalid(&build_gguf(3, 32, &meta, &one));
        }
        let mut wrong_type = base_meta(1, "residual_stream_post_layer");
        wrong_type.push(("glp.layer_ids_zero_based", Val::U32(1)));
        assert_invalid(&build_gguf(3, 32, &wrong_type, &one));

        let two = vec![
            dir_tensor(1, None, &delta(0)),
            dir_tensor(2, None, &delta(1)),
        ];
        for declared in ["2,1", "1,2", " 2 , 1 "] {
            let mut meta = base_meta(1, "residual_stream_post_layer");
            meta.push(("glp.layer_ids_zero_based", Val::Str(declared.into())));
            read_ok(&build_gguf(3, 32, &meta, &two));
        }
    }

    #[test]
    fn validates_content_sha256_strictly() {
        let one = vec![dir_tensor(1, None, &delta(0))];
        let good = sha256_chunks(&[&f32_bytes(&delta(0))]);
        let mut meta = base_meta(1, "residual_stream_post_layer");
        meta.push(("glp.content_sha256", Val::Str(good.clone())));
        read_ok(&build_gguf(3, 32, &meta, &one));

        for bad in [
            "0".repeat(64),
            good[..63].to_string(),
            "g".repeat(64),
            format!("{good}0"),
        ] {
            let mut meta = base_meta(1, "residual_stream_post_layer");
            meta.push(("glp.content_sha256", Val::Str(bad)));
            assert_invalid(&build_gguf(3, 32, &meta, &one));
        }
        let mut wrong_type = base_meta(1, "residual_stream_post_layer");
        wrong_type.push(("glp.content_sha256", Val::U32(1)));
        assert_invalid(&build_gguf(3, 32, &wrong_type, &one));
    }

    #[test]
    fn honors_general_alignment() {
        let one = vec![dir_tensor(1, None, &delta(0))];
        let mut meta = base_meta(1, "residual_stream_post_layer");
        meta.push(("general.alignment", Val::U32(64)));
        let glp = read_ok(&build_gguf(3, 64, &meta, &one));
        assert_eq!(glp.directions[&1], vec![delta(0)]);

        let mut zero = base_meta(1, "residual_stream_post_layer");
        zero.push(("general.alignment", Val::U32(0)));
        assert_invalid(&build_gguf(3, 32, &zero, &one));

        for bad_alignment in [1, 4, 12, 31] {
            let mut meta = base_meta(1, "residual_stream_post_layer");
            meta.push(("general.alignment", Val::U32(bad_alignment)));
            assert_invalid(&build_gguf(3, 32, &meta, &one));
        }

        let mut eight = base_meta(1, "residual_stream_post_layer");
        eight.push(("general.alignment", Val::U32(8)));
        let glp = read_ok(&build_gguf(3, 8, &eight, &one));
        assert_eq!(glp.directions[&1], vec![delta(0)]);

        // Direction offsets must be aligned to general.alignment.
        let two = vec![dir_tensor(1, None, &delta(0)), {
            let mut second = dir_tensor(2, None, &delta(1));
            second.offset = Some(16);
            second
        }];
        let mut aligned = base_meta(1, "residual_stream_post_layer");
        aligned.push(("general.alignment", Val::U32(32)));
        assert_invalid(&build_gguf(3, 32, &aligned, &two));

        let mut wrong_type = base_meta(1, "residual_stream_post_layer");
        wrong_type.push(("general.alignment", Val::U64(64)));
        assert_invalid(&build_gguf(3, 32, &wrong_type, &one));

        // File laid out with 32-byte alignment while declaring 64 must not parse.
        let mut found_misaligned = false;
        for pad in 0..64 {
            let mut lying = base_meta(1, "residual_stream_post_layer");
            lying.push(("general.alignment", Val::U32(64)));
            lying.push(("general.pad", Val::Str("x".repeat(pad))));
            if read_glp(&build_gguf(3, 32, &lying, &one)).is_err() {
                let honest = read_ok(&build_gguf(3, 64, &lying, &one));
                assert_eq!(honest.directions[&1], vec![delta(0)]);
                found_misaligned = true;
                break;
            }
        }
        assert!(found_misaligned, "expected an alignment-sensitive fixture");
    }

    #[test]
    fn enforces_rank_width_and_orthogonality_work_budget() {
        let mut meta = base_meta(2, "residual_stream_post_layer");
        meta.push(("glp.rank", Val::U32(5)));
        meta.push(("glp.orthonormal", Val::Bool(true)));
        let tensors = vec![
            dir_tensor(1, None, &delta(0)),
            dir_tensor(1, Some(1), &delta(1)),
            dir_tensor(1, Some(2), &delta(2)),
            dir_tensor(1, Some(3), &delta(3)),
            dir_tensor(1, Some(4), &delta(0)),
        ];
        let err = read_glp(&build_gguf(3, 32, &meta, &tensors)).expect_err("rank > width");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("exceeds direction width"), "{err}");

        // Rank above 4 is valid when it fits within the direction width.
        let width = 8;
        let mut meta = base_meta(2, "residual_stream_post_layer");
        meta.push(("glp.rank", Val::U32(7)));
        meta.push(("glp.orthonormal", Val::Bool(true)));
        let mut tensors = vec![tensor_from_vals("direction.1", &delta_width(width, 0))];
        for j in 1..7 {
            tensors.push(tensor_from_vals(
                format!("direction.1.{j}"),
                &delta_width(width, j),
            ));
        }
        let glp = read_ok(&build_gguf(3, 32, &meta, &tensors));
        assert_eq!(glp.rank, 7);
        assert_eq!(glp.width, width);
        assert_eq!(glp.directions[&1].len(), 7);
        glp.validate_for_model(width, 2).expect("fits model");

        validate_orthogonality_work(7, width, 1).expect("ordinary rank fits work budget");
        let err = validate_orthogonality_work(u32::MAX, usize::MAX, usize::MAX)
            .expect_err("extreme work is rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn validates_for_model_width_depth_and_layer_range() {
        let glp = read_ok(&v1_fixture());
        glp.validate_for_model(4, 3).expect("fits model");

        for (width, total_layers) in [(8, 3), (4, 2), (4, 0)] {
            let err = glp
                .validate_for_model(width, total_layers)
                .expect_err("model mismatch");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }

    #[test]
    fn verifies_content_hash_before_norm_and_orthogonality() {
        let wrong_hash = "0".repeat(64);

        let mut meta = base_meta(1, "residual_stream_post_layer");
        meta.push(("glp.content_sha256", Val::Str(wrong_hash.clone())));
        let bad_norm = vec![2.0, 0.0, 0.0, 0.0];
        let err = read_glp(&build_gguf(3, 32, &meta, &[dir_tensor(1, None, &bad_norm)]))
            .expect_err("bad hash");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("content_sha256"), "{err}");

        let mut meta = base_meta(2, "residual_stream_post_layer");
        meta.push(("glp.rank", Val::U32(2)));
        meta.push(("glp.orthonormal", Val::Bool(true)));
        meta.push(("glp.content_sha256", Val::Str(wrong_hash)));
        let s = 2.0f32.sqrt().recip();
        let non_ortho = vec![
            dir_tensor(1, None, &delta(0)),
            dir_tensor(1, Some(1), &[s, s, 0.0, 0.0]),
        ];
        let err = read_glp(&build_gguf(3, 32, &meta, &non_ortho)).expect_err("bad hash");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("content_sha256"), "{err}");
    }

    #[test]
    fn rejects_duplicate_metadata_and_tensor_names() {
        let one = vec![dir_tensor(1, None, &delta(0))];
        let mut dup_meta = base_meta(1, "residual_stream_post_layer");
        dup_meta.push(("glp.mode", Val::Str("project".into())));
        assert_invalid(&build_gguf(3, 32, &dup_meta, &one));

        let mut dup_other = base_meta(1, "residual_stream_post_layer");
        dup_other.push(("general.foo", Val::U32(1)));
        dup_other.push(("general.foo", Val::U32(2)));
        assert_invalid(&build_gguf(3, 32, &dup_other, &one));

        let meta = base_meta(1, "residual_stream_post_layer");
        let dup_tensor = vec![
            dir_tensor(1, None, &delta(0)),
            dir_tensor(1, None, &delta(1)),
        ];
        assert_invalid(&build_gguf(3, 32, &meta, &dup_tensor));
    }

    #[test]
    fn rejects_overlapping_and_out_of_bounds_direction_ranges() {
        let meta = base_meta(1, "residual_stream_post_layer");
        let mut a = dir_tensor(1, None, &delta(0));
        let mut b = dir_tensor(2, None, &delta(1));
        a.offset = Some(0);
        b.offset = Some(0);
        assert_invalid(&build_gguf(3, 32, &meta, &[a, b]));

        let mut oob = dir_tensor(1, None, &delta(0));
        oob.offset = Some(1_000_000);
        assert_invalid(&build_gguf(3, 32, &meta, &[oob]));

        let mut overflow = dir_tensor(1, None, &delta(0));
        overflow.offset = Some(u64::MAX - 31);
        assert_invalid(&build_gguf(3, 32, &meta, &[overflow]));
    }

    #[test]
    fn rejects_malformed_metadata_encodings() {
        let tensors = vec![dir_tensor(1, None, &delta(0))];
        let array_with_bad_type = raw_array(13, 0, vec![]);
        let array_with_bad_len = raw_array(4, u64::MAX, vec![]);
        let mut nested = Vec::new();
        for _ in 0..=MAX_ARRAY_DEPTH {
            nested = raw_array(9, 1, nested);
        }
        for (key, value) in [
            ("general.bad_bool", Val::Raw(7, vec![2])),
            (
                "general.bad_bool_array",
                Val::Raw(9, raw_array(7, 1, vec![2])),
            ),
            ("general.bad_type", Val::Raw(13, vec![])),
            ("general.bad_array_type", Val::Raw(9, array_with_bad_type)),
            ("general.bad_array_len", Val::Raw(9, array_with_bad_len)),
            ("general.deep_array", Val::Raw(9, nested)),
        ] {
            let mut meta = base_meta(1, "residual_stream_post_layer");
            meta.push((key, value));
            assert_invalid(&build_gguf(3, 32, &meta, &tensors));
        }

        let mut bad_key = v1_fixture();
        bad_key[32] = 0xff;
        assert_invalid(&bad_key);

        let mut bad_value = v1_fixture();
        let value_pos = find_bytes(&bad_value, b"project");
        bad_value[value_pos] = 0xff;
        assert_invalid(&bad_value);

        let mut bad_tensor_name = v1_fixture();
        let name_pos = find_bytes(&bad_tensor_name, b"direction.1");
        bad_tensor_name[name_pos] = 0xff;
        assert_invalid(&bad_tensor_name);
    }

    #[test]
    fn rejects_missing_direction_tensors_and_oversized_tensor_headers() {
        let meta = base_meta(1, "residual_stream_post_layer");
        assert_invalid(&build_gguf(3, 32, &meta, &[]));

        let unrelated = tensor_from_vals("unrelated.tensor", &delta(0));
        assert_invalid(&build_gguf(3, 32, &meta, &[unrelated]));

        let mut oversized = v1_fixture();
        let name_pos = find_bytes(&oversized, b"direction.1");
        let ndim_pos = name_pos + b"direction.1".len();
        oversized[ndim_pos..ndim_pos + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_invalid(&oversized);
    }

    #[test]
    fn truncation_at_every_byte_never_panics() {
        for data in [v1_fixture(), v2_fixture(), v3_fixture("hc_fold_pre_engram")] {
            for len in 0..=data.len() {
                let prefix = &data[..len];
                let outcome = catch_unwind(|| read_glp(prefix));
                match outcome {
                    Ok(Ok(_glp)) => assert_eq!(len, data.len(), "short prefix {len} parsed"),
                    Ok(Err(err)) => {
                        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
                        assert!(len < data.len(), "full fixture failed: {err}");
                    }
                    Err(_) => panic!("panic on prefix of length {len}"),
                }
            }
        }
    }

    #[test]
    fn malformed_lengths_fail_closed_without_panicking() {
        let valid = v1_fixture();
        for (offset, bytes) in [(8usize, u64::MAX), (16usize, u64::MAX)] {
            let mut bad = valid.clone();
            bad[offset..offset + 8].copy_from_slice(&bytes.to_le_bytes());
            let outcome = catch_unwind(|| read_glp(&bad));
            match outcome {
                Ok(Ok(_)) => panic!("malformed length accepted"),
                Ok(Err(err)) => assert_eq!(err.kind(), io::ErrorKind::InvalidData),
                Err(_) => panic!("panic on malformed length at {offset}"),
            }
        }
        let mut bad = Vec::new();
        bad.extend_from_slice(b"GGUF");
        bad.extend_from_slice(&3u32.to_le_bytes());
        bad.extend_from_slice(&0u64.to_le_bytes());
        bad.extend_from_slice(&1u64.to_le_bytes());
        bad.extend_from_slice(&u64::MAX.to_le_bytes());
        let outcome = catch_unwind(|| read_glp(&bad));
        assert!(matches!(outcome, Ok(Err(err)) if err.kind() == io::ErrorKind::InvalidData));
    }
}
