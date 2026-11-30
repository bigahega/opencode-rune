//! `Office`: Word, Excel and PowerPoint files opened and laid out by the host (`crate::office`),
//! each on a thread of its own, for the Microsoft Office plugin's viewers to draw with
//! `ui.officePages` and `ui.officeSheet`.

use std::rc::Rc;

use super::{
    Completer, Data, HostCtx, JsError, JsResult, Val, arg_i64, arg_str, arg_val, async_method,
    map, method,
};
use crate::App;
use crate::office::registry;
use crate::plugin_host::cx::{self, Dep};
use crate::plugin_host::vm::Vmx;

/// Every Office Open XML file is a zip archive.
const ZIP: &[u8] = &[0x50, 0x4b, 0x03, 0x04];
/// A Compound File: an encrypted Office file, or one saved in the binary .doc, .xls or .ppt formats.
const COMPOUND: &[u8] = &[0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1];

pub fn build(ctx: &mut HostCtx<'_>, vmx: &Rc<Vmx>, obj: Val) -> JsResult<()> {
    async_method(ctx, obj, "OpenAsync", open)?;
    method(ctx, obj, "Version", |ctx, args| {
        let id = document_id(ctx, arg_val(args, 0))?;
        cx::read(Dep::Office(id));
        Ok(Val::num(registry::version(id) as f64))
    });
    let plugin = vmx.half.id.clone();
    method(ctx, obj, "SetSheet", move |ctx, args| {
        let id = document_id(ctx, arg_val(args, 0))?;
        let index = arg_i64(args, 1)?;
        registry::set_sheet(id, usize::try_from(index.saturating_sub(1)).unwrap_or(0));
        cx::ask(&plugin, cx::Request::Redraw);
        Ok(Val::UNDEFINED)
    });
    method(ctx, obj, "Sheet", |ctx, args| {
        let id = document_id(ctx, arg_val(args, 0))?;
        cx::read(Dep::Office(id));
        Ok(Val::from(registry::sheet(id) as i64 + 1))
    });
    method(ctx, obj, "Close", |ctx, args| {
        let id = document_id(ctx, arg_val(args, 0))?;
        registry::close(id);
        Ok(Val::UNDEFINED)
    });
    Ok(())
}

/// An `OfficeDocument` record's id.
pub fn document_id(ctx: &mut HostCtx<'_>, doc: Val) -> JsResult<u64> {
    if !ctx.is_object(doc) {
        return Err(JsError::runtime("not an OfficeDocument"));
    }
    let k_id = ctx.key("id");
    ctx.obj_get_f64(doc, k_id)
        .filter(|n| n.is_finite() && *n >= 0.0)
        .map(|n| n as u64)
        .ok_or_else(|| JsError::runtime("not an OfficeDocument"))
}

/// `Office.OpenAsync(path, directory, kind)`: reads the file through the window's server (from
/// disk for a window without one), then opens it when it is a zip archive.
fn open(ctx: &mut HostCtx<'_>, args: &[Val], done: Completer) -> JsResult<()> {
    let path = arg_str(ctx, args, 0)?;
    let directory = arg_str(ctx, args, 1)?;
    let kind = arg_str(ctx, args, 2)?;
    let kind = match kind.as_str() {
        "docx" => crate::office::Kind::Document,
        "xlsx" => crate::office::Kind::Spreadsheet,
        "pptx" => crate::office::Kind::Presentation,
        other => return Err(JsError::runtime(format!("unknown OfficeKind {other:?}"))),
    };
    cx::with_app(|app| {
        let waker = (*app.waker).clone();
        let opened = move |bytes: Result<Vec<u8>, String>| {
            let bytes = match bytes {
                Ok(bytes) => bytes,
                Err(e) => return done.complete(answer(0, "unreadable", Some(&e))),
            };
            let size = bytes.len();
            if bytes.starts_with(ZIP) {
                registry::open(kind, bytes, size, waker, done);
            } else {
                done.complete(answer(
                    size,
                    if bytes.starts_with(COMPOUND) { "compound" } else { "other" },
                    None,
                ));
            }
        };
        if !app.live() {
            let file = std::path::Path::new(&directory).join(&path);
            let bytes = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()));
            opened(bytes);
            return;
        }
        let url = format!(
            "/api/fs/read/{}?location%5Bdirectory%5D={}",
            crate::review::data::encode_fs_path(&relative(&path, &directory)),
            crate::switcher::encode(&directory)
        );
        app.job(move |srv| {
            let bytes = srv.get_bytes(&url).map_err(|e| e.to_string());
            Box::new(move |_: &mut App, _: &mut rune::Tx| opened(bytes)) as crate::jobs::Apply
        });
    })
    .ok_or_else(|| JsError::runtime("Office.OpenAsync needs a window"))?;
    Ok(())
}

fn answer(size: usize, signature: &str, error: Option<&str>) -> Data {
    map([
        ("size", Data::Integer(size as i64)),
        ("signature", Data::String(signature.to_owned())),
        ("error", error.map_or(Data::Nil, |e| Data::String(e.to_owned()))),
    ])
}

/// `path` under `directory` with forward slashes, as the server's file routes take it.
fn relative(path: &str, directory: &str) -> String {
    let (path, directory) = (path.replace('\\', "/"), directory.replace('\\', "/"));
    path.strip_prefix(directory.trim_end_matches('/'))
        .filter(|r| r.starts_with('/'))
        .map_or(path.clone(), |r| r.trim_start_matches('/').to_owned())
}
