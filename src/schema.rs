//! Schema-only helpers for the MCP output models.
//!
//! schemars maps `u32` → `format: "uint32"`, `u64` → `"uint64"` and `usize` →
//! `"uint"`. JSON Schema has no such formats, and strict Ajv-based MCP clients
//! (DeepSeek Harness, Claude Code, ...) log `unknown format "uint32" ignored in
//! schema` for every field that uses them. Duration and count fields therefore
//! carry `#[schemars(with = "PlainU32")]`: the schema stays a plain
//! non-negative integer, the JSON wire value is unchanged.

use std::borrow::Cow;

use schemars::{JsonSchema, Schema, SchemaGenerator};

/// A non-negative integer with no `format` keyword.
pub struct PlainU32;

impl JsonSchema for PlainU32 {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        "integer".into()
    }

    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        schemars::json_schema!({ "type": "integer", "minimum": 0 })
    }
}
