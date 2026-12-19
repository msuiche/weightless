/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Python bindings for the `weightless-glp` checked GLP v1-v3 reader.
//!
//! Parsing, validation, effective-alpha calculation and fold-site mapping all
//! stay in the `weightless-glp` crate. This extension only converts arguments
//! and results across the Python boundary.

use std::collections::BTreeMap;
use std::io;

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyDict};
use weightless_glp::{FoldSite, GlpFile, HookPoint, MetaValue};

create_exception!(
    _weightless_glp,
    GlpError,
    PyException,
    "Raised when GLP data or a validation check fails."
);

fn glp_error(err: io::Error) -> PyErr {
    GlpError::new_err(err.to_string())
}

fn invalid<T>(msg: impl Into<String>) -> PyResult<T> {
    Err(GlpError::new_err(msg.into()))
}

fn hook_point_name(hook: HookPoint) -> &'static str {
    match hook {
        HookPoint::ResidualStreamPostLayer => "residual_stream_post_layer",
        HookPoint::HcFoldPreEngram => "hc_fold_pre_engram",
    }
}

fn meta_to_py(py: Python<'_>, meta: &BTreeMap<String, MetaValue>) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    for (key, value) in meta {
        match value {
            MetaValue::U8(v) => out.set_item(key, *v)?,
            MetaValue::I8(v) => out.set_item(key, *v)?,
            MetaValue::U16(v) => out.set_item(key, *v)?,
            MetaValue::I16(v) => out.set_item(key, *v)?,
            MetaValue::U32(v) => out.set_item(key, *v)?,
            MetaValue::I32(v) => out.set_item(key, *v)?,
            MetaValue::U64(v) => out.set_item(key, *v)?,
            MetaValue::I64(v) => out.set_item(key, *v)?,
            MetaValue::F32(v) => out.set_item(key, f64::from(*v))?,
            MetaValue::F64(v) => out.set_item(key, *v)?,
            MetaValue::Bool(v) => out.set_item(key, *v)?,
            MetaValue::String(v) => out.set_item(key, v.as_str())?,
            MetaValue::Array { elem_type, len } => out.set_item(key, (*elem_type, *len))?,
        }
    }
    Ok(out.unbind())
}

#[pyclass(name = "GlpFile", module = "_weightless_glp")]
struct PyGlpFile {
    inner: GlpFile,
}

#[pymethods]
impl PyGlpFile {
    #[getter]
    fn spec_version(&self) -> u32 {
        self.inner.spec_version
    }

    #[getter]
    fn hook_point(&self) -> &'static str {
        hook_point_name(self.inner.hook_point)
    }

    #[getter]
    fn alpha_default(&self) -> f64 {
        self.inner.alpha_default
    }

    #[getter]
    fn rank(&self) -> u32 {
        self.inner.rank
    }

    #[getter]
    fn orthonormal(&self) -> bool {
        self.inner.orthonormal
    }

    #[getter]
    fn dir_scales(&self) -> Option<Vec<f64>> {
        self.inner.dir_scales.clone()
    }

    #[getter]
    fn layer_scales(&self) -> Option<BTreeMap<usize, f64>> {
        self.inner.layer_scales.clone()
    }

    #[getter]
    fn directions(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let out = PyDict::new(py);
        for (&layer, basis) in &self.inner.directions {
            let byte_len = basis
                .len()
                .checked_mul(self.inner.width)
                .and_then(|count| count.checked_mul(4))
                .ok_or_else(|| GlpError::new_err("direction data size overflows"))?;
            let raw = PyByteArray::new_with(py, byte_len, |buf| {
                let mut offset = 0;
                for direction in basis {
                    for value in direction {
                        buf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                        offset += 4;
                    }
                }
                Ok(())
            })?;
            out.set_item(layer, raw)?;
        }
        Ok(out.unbind())
    }

    #[getter]
    fn width(&self) -> usize {
        self.inner.width
    }

    #[getter]
    fn meta(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        meta_to_py(py, &self.inner.meta)
    }

    #[pyo3(signature = (layer, direction = 0))]
    fn alpha_for(&self, layer: i64, direction: i64) -> Option<f64> {
        let layer = usize::try_from(layer).ok()?;
        let direction = usize::try_from(direction).ok()?;
        self.inner.alpha_for(layer, direction)
    }

    fn validate_for_model(&self, model_width: i64, total_layers: i64) -> PyResult<()> {
        if model_width < 0 {
            return invalid("model_width must be nonnegative");
        }
        if total_layers < 0 {
            return invalid("total_layers must be nonnegative");
        }
        let model_width = usize::try_from(model_width)
            .map_err(|_| GlpError::new_err("model_width overflows usize"))?;
        let total_layers = usize::try_from(total_layers)
            .map_err(|_| GlpError::new_err("total_layers overflows usize"))?;
        self.inner
            .validate_for_model(model_width, total_layers)
            .map_err(glp_error)
    }
}

#[pyfunction]
fn read_glp(py: Python<'_>, data: &[u8]) -> PyResult<Py<PyGlpFile>> {
    let inner = py
        .detach(|| weightless_glp::read_glp(data))
        .map_err(glp_error)?;
    Py::new(py, PyGlpFile { inner })
}

#[pyfunction]
fn fold_site_for_direction(
    direction_idx: i64,
    total_layers: i64,
) -> PyResult<(&'static str, Option<usize>)> {
    if direction_idx < 0 {
        return invalid("direction index must be nonnegative");
    }
    if total_layers < 0 {
        return invalid("total_layers must be nonnegative");
    }
    let direction_idx = usize::try_from(direction_idx)
        .map_err(|_| GlpError::new_err("direction index overflows usize"))?;
    let total_layers = usize::try_from(total_layers)
        .map_err(|_| GlpError::new_err("total_layers overflows usize"))?;
    match weightless_glp::fold_site_for_direction(direction_idx, total_layers).map_err(glp_error)? {
        FoldSite::StartFold(layer) => Ok(("start_fold", Some(layer))),
        FoldSite::PostLoop => Ok(("post_loop", None)),
    }
}

#[pymodule]
fn _weightless_glp(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("GlpError", m.py().get_type::<GlpError>())?;
    m.add_class::<PyGlpFile>()?;
    m.add_function(wrap_pyfunction!(read_glp, m)?)?;
    m.add_function(wrap_pyfunction!(fold_site_for_direction, m)?)?;
    Ok(())
}
