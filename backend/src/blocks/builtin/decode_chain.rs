//! Shared helpers for decoded-video chains in source blocks.
//!
//! Source blocks that decode H.264 to raw video feed the GL-based vision mixer,
//! which rejects interlaced frames at `glupload`. Interlaced broadcast feeds
//! (e.g. 1080i50) must therefore be deinterlaced in the source.

use gstreamer as gst;
use gstreamer::prelude::*;
use tracing::{debug, warn};

/// Whether `caps` say the video is progressive.
///
/// No `interlace-mode` field means progressive, as in GStreamer's own video
/// info. No caps at all is not an answer: the caller cannot know yet.
fn is_progressive(caps: Option<&gst::CapsRef>) -> bool {
    let Some(structure) = caps.and_then(|c| c.structure(0)) else {
        return false;
    };
    match structure.get::<&str>("interlace-mode") {
        Ok(mode) => mode == "progressive",
        Err(gst::structure::GetError::FieldNotFound { .. }) => true,
        Err(_) => false,
    }
}

/// Whether `caps` explicitly declare an interlaced mode (`interleaved` or
/// `mixed`), so the decoded stream will go through CPU `deinterlace` and must
/// not be steered into GPU-only memory during `decodebin` autoplugging.
fn is_explicitly_interlaced(caps: &gst::CapsRef) -> bool {
    caps.iter().any(|s| {
        matches!(
            s.get::<&str>("interlace-mode").ok(),
            Some("interleaved") | Some("mixed")
        )
    })
}

/// True when `element` is a video decoder (`Codec/Decoder/Video*`).
fn is_video_decoder(element: &gst::Element) -> bool {
    element
        .factory()
        .and_then(|f| f.metadata(gst::ELEMENT_METADATA_KLASS).map(str::to_owned))
        .is_some_and(|klass| klass.contains("Decoder") && klass.contains("Video"))
}

/// Forward downstream `CAPS` queries from a video decoder inside `decodebin`
/// to the consumer linked behind `downstream_pad`, before `decodebin` emits
/// `pad-added`.
///
/// `decodebin` runs the decoder's first output negotiation before exposing its
/// ghost pad. While the pad is unlinked, peer caps queries return `ANY`, so VA
/// decoders (`vah264dec`, `vah265dec`, `vaav1dec`) settle on system memory.
/// Once `pad-added` links to a GL consumer (`glupload`), GStreamer sends
/// `RECONFIGURE`, but `gst_va_base_dec_negotiate` short-circuits when the
/// input state has not changed ("Input state hasn't changed, no need to
/// (re-)open the decoder"), leaving the decoder permanently on system memory
/// instead of zero-copy `memory:DMABuf`.
///
/// Answering `autoplug-query` for progressive video decoders lets the decoder
/// see downstream's real memory features (`DMABuf`, `CUDAMemory`, `GLMemory`)
/// on its initial negotiation. Interlaced inputs are left unanswered so the
/// decoder keeps system memory for CPU `deinterlace`.
///
/// `downstream_pad` must hold only weak references (the signal handler is
/// owned by `decodebin`) and return a linked consumer pad (never an unlinked
/// pad whose caps query would return `ANY`).
fn handle_autoplug_video_caps_query<F>(
    child: &gst::Element,
    query: &mut gst::QueryRef,
    downstream_pad: &F,
) -> bool
where
    F: Fn() -> Option<gst::Pad>,
{
    if !is_video_decoder(child) {
        return false;
    }
    if child
        .static_pad("sink")
        .and_then(|p| p.current_caps())
        .is_some_and(|c| is_explicitly_interlaced(&c))
    {
        return false;
    }
    let gst::QueryViewMut::Caps(caps_query) = query.view_mut() else {
        return false;
    };
    let filter = caps_query.filter_owned();
    if let Some(ref f) = filter {
        if !f.iter().any(|s| s.name() == "video/x-raw") || is_explicitly_interlaced(f) {
            return false;
        }
    }
    let Some(target) = downstream_pad() else {
        return false;
    };
    let caps = target.query_caps(filter.as_ref());
    if caps.is_empty() || caps.is_any() {
        return false;
    }
    debug!(
        "decodebin autoplug-query: forwarding downstream video caps to {}: {}",
        child.name(),
        caps
    );
    caps_query.set_result(&caps);
    true
}

pub(crate) fn forward_autoplug_video_caps<F>(decodebin: &gst::Element, downstream_pad: F)
where
    F: Fn() -> Option<gst::Pad> + Send + Sync + 'static,
{
    decodebin.connect("autoplug-query", false, move |args| {
        let Some(child) = args.get(2).and_then(|v| v.get::<gst::Element>().ok()) else {
            return Some(false.to_value());
        };
        // `autoplug-query` registers GST_TYPE_QUERY | G_SIGNAL_TYPE_STATIC_SCOPE,
        // so the boxed GstQuery pointer is passed without adding a ref. Read it
        // directly to avoid bumping the refcount (which would make it unwritable).
        let Some(query_val) = args.get(3) else {
            return Some(false.to_value());
        };
        let query_ptr = unsafe {
            gst::glib::gobject_ffi::g_value_get_boxed(query_val.as_ptr()) as *mut gst::ffi::GstQuery
        };
        if query_ptr.is_null() {
            return Some(false.to_value());
        }
        let is_writable = unsafe {
            gst::ffi::gst_mini_object_is_writable(query_ptr as *mut gst::ffi::GstMiniObject)
                != gst::glib::ffi::GFALSE
        };
        if !is_writable {
            return Some(false.to_value());
        }
        let query = unsafe { gst::QueryRef::from_mut_ptr(query_ptr) };
        let handled = handle_autoplug_video_caps_query(&child, query, &downstream_pad);
        Some(handled.to_value())
    });
}

/// Link a decoded raw-video source pad into the block's video output
/// `identity`, deinterlacing only when the stream may need it.
///
/// `deinterlace` runs on the CPU and takes system memory only, so a decoder in
/// front of it (`nvh264dec`) downloads every frame - even in passthrough, for a
/// progressive stream. When `raw_src` already has progressive caps, which a
/// `decodebin` pad has when it is added, the pad goes straight to `identity`
/// and the decoder can keep its frames in GPU memory for the consumer to adapt
/// (see CLAUDE.md, GStreamer Memory Formats). Interlaced caps, and a pad with
/// no caps yet (an explicit decoder before data flows), go through
/// [`link_raw_video_through_deinterlace`] as before.
///
/// A stream that turns interlaced on the same pad later is not deinterlaced; a
/// warning says so, and restarting the flow picks `deinterlace` again.
pub(crate) fn link_raw_video(
    bin: &gst::Bin,
    raw_src: &gst::Pad,
    identity: &gst::Element,
    instance_id: &str,
    pad_label: &str,
) -> Result<(), String> {
    if !is_progressive(raw_src.current_caps().as_deref()) {
        return link_raw_video_through_deinterlace(bin, raw_src, identity, instance_id, pad_label);
    }

    let identity_sink = identity
        .static_pad("sink")
        .ok_or("identity has no sink pad")?;
    // EVENT probe: fires per event, never per buffer. Captures nothing but an
    // owned string.
    let label = format!("{}:{}", instance_id, pad_label);
    identity_sink.add_probe(gst::PadProbeType::EVENT_DOWNSTREAM, move |_, info| {
        if let Some(gst::PadProbeData::Event(event)) = &info.data {
            if let gst::EventView::Caps(caps_event) = event.view() {
                if !is_progressive(Some(caps_event.caps())) {
                    warn!(
                        "{}: the stream turned interlaced after it started progressive, and is \
                         not deinterlaced. Restart the flow to deinterlace it",
                        label
                    );
                    return gst::PadProbeReturn::Remove;
                }
            }
        }
        gst::PadProbeReturn::Ok
    });
    raw_src
        .link(&identity_sink)
        .map(|_| ())
        .map_err(|e| format!("link pad -> identity: {:?}", e))?;
    debug!(
        "{}: progressive video, linked {} straight to its output (no deinterlace)",
        instance_id, pad_label
    );
    Ok(())
}

/// Link a decoded raw-video source pad into the block's video output `identity`
/// through a `deinterlace` element.
///
/// A one-shot CAPS-event probe pins the deinterlace mode from the negotiated
/// `interlace-mode`: `interleaved`/`mixed` -> `mode=interlaced` (force),
/// everything else -> `mode=disabled` (explicit passthrough). Forcing is
/// required because H.264 `mixed` streams report mixed caps without flagging
/// individual buffers as interlaced, so `mode=auto` would silently pass
/// everything through (relabelling to progressive) and leave visible combing.
/// Progressive sources use `disabled` rather than `auto` so a source marked
/// progressive is never deinterlaced, even if a stray buffer is flagged.
///
/// The probe reads the element from the pad itself, so its closure captures no
/// GStreamer references — no circular-ref leak (see CLAUDE.md). EVENT probes
/// fire infrequently. Because the decision is driven by the CAPS event rather
/// than caps-at-link-time, this works for both decodebin pads (caps known at
/// pad-added) and explicit decoder pads (caps known only once data flows).
///
/// Links downstream first (`deinterlace -> identity`), syncs state, then links
/// `raw_src` last so data only flows once the chain is fully connected.
///
/// `pad_label` is used only to build a unique element name.
pub(crate) fn link_raw_video_through_deinterlace(
    bin: &gst::Bin,
    raw_src: &gst::Pad,
    identity: &gst::Element,
    instance_id: &str,
    pad_label: &str,
) -> Result<(), String> {
    let name = format!("{}:deinterlace_{}", instance_id, pad_label);
    let deinterlace = gst::ElementFactory::make("deinterlace")
        .name(&name)
        .property_from_str("mode", "auto")
        // High-quality motion-adaptive method; the default `linear` softens
        // detail and leaves residual artifacts on broadcast content.
        .property_from_str("method", "yadif")
        .build()
        .map_err(|e| format!("deinterlace: {}", e))?;

    bin.add(&deinterlace)
        .map_err(|e| format!("add deinterlace: {}", e))?;

    let deinterlace_sink = deinterlace
        .static_pad("sink")
        .ok_or("deinterlace has no sink pad")?;
    let deinterlace_src = deinterlace
        .static_pad("src")
        .ok_or("deinterlace has no src pad")?;
    let identity_sink = identity
        .static_pad("sink")
        .ok_or("identity has no sink pad")?;

    // Force real deinterlacing for interlaced/mixed sources once caps arrive.
    deinterlace_sink.add_probe(gst::PadProbeType::EVENT_DOWNSTREAM, |pad, info| {
        let Some(gst::PadProbeData::Event(event)) = &info.data else {
            return gst::PadProbeReturn::Ok;
        };
        let gst::EventView::Caps(caps_event) = event.view() else {
            return gst::PadProbeReturn::Ok;
        };
        let interlace_mode = caps_event
            .caps()
            .structure(0)
            .and_then(|s| s.get::<String>("interlace-mode").ok());
        let interlaced = matches!(
            interlace_mode.as_deref(),
            Some("interleaved") | Some("mixed")
        );
        // Force deinterlacing for interlaced/mixed; explicit passthrough
        // otherwise (never deinterlace a source marked progressive).
        let mode = if interlaced { "interlaced" } else { "disabled" };
        if let Some(element) = pad.parent().and_then(|p| p.downcast::<gst::Element>().ok()) {
            element.set_property_from_str("mode", mode);
            debug!(
                "{}: deinterlace mode={} (source interlace-mode={:?})",
                element.name(),
                mode,
                interlace_mode
            );
        }
        gst::PadProbeReturn::Remove
    });

    // Link downstream first: deinterlace -> identity
    deinterlace_src
        .link(&identity_sink)
        .map_err(|e| format!("link deinterlace -> identity: {:?}", e))?;

    deinterlace
        .sync_state_with_parent()
        .map_err(|e| format!("sync deinterlace: {}", e))?;

    // Link source pad last to start data flow only when the chain is ready
    raw_src
        .link(&deinterlace_sink)
        .map_err(|e| format!("link pad -> deinterlace: {:?}", e))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    /// A bin with the block's output `identity`, and a source pad carrying
    /// `caps` as a sticky event, the way a `decodebin` pad does when added.
    fn setup(caps: Option<&str>) -> (gst::Bin, gst::Pad, gst::Element) {
        gst::init().unwrap();
        let bin = gst::Bin::new();
        let identity = gst::ElementFactory::make("identity").build().unwrap();
        bin.add(&identity).unwrap();
        let src = gst::Pad::builder(gst::PadDirection::Src)
            .name("src_0")
            .build();
        src.set_active(true).unwrap();
        if let Some(caps) = caps {
            // Sticky events are stored on the pad even while it is unlinked.
            src.push_event(gst::event::StreamStart::new("test"));
            src.push_event(gst::event::Caps::new(&gst::Caps::from_str(caps).unwrap()));
            assert!(src.current_caps().is_some());
        }
        (bin, src, identity)
    }

    fn has_deinterlace(bin: &gst::Bin) -> bool {
        bin.children()
            .iter()
            .any(|e| e.factory().is_some_and(|f| f.name() == "deinterlace"))
    }

    fn peer_element(pad: &gst::Pad) -> Option<gst::Element> {
        pad.peer().and_then(|p| p.parent_element())
    }

    /// The fix: a progressive pad goes straight to the output, so nothing on
    /// the CPU sits between a GPU decoder and the consumer.
    #[test]
    fn progressive_video_skips_deinterlace() {
        for caps in [
            "video/x-raw, format=NV12, width=1280, height=720, interlace-mode=progressive",
            "video/x-raw(memory:CUDAMemory), format=NV12, interlace-mode=progressive",
            // No interlace-mode field means progressive.
            "video/x-raw, format=NV12, width=1280, height=720",
        ] {
            let (bin, src, identity) = setup(Some(caps));
            link_raw_video(&bin, &src, &identity, "test", "src_0").unwrap();
            assert!(!has_deinterlace(&bin), "{}", caps);
            assert_eq!(peer_element(&src).as_ref(), Some(&identity), "{}", caps);
        }
    }

    #[test]
    fn interlaced_video_is_deinterlaced() {
        for mode in ["interleaved", "mixed"] {
            let caps = format!("video/x-raw, format=NV12, interlace-mode={}", mode);
            let (bin, src, identity) = setup(Some(&caps));
            link_raw_video(&bin, &src, &identity, "test", "src_0").unwrap();
            assert!(has_deinterlace(&bin), "{}", mode);
            assert_ne!(peer_element(&src).as_ref(), Some(&identity), "{}", mode);
        }
    }

    /// An explicit decoder's pad has no caps until data flows, so it keeps
    /// `deinterlace`, which decides on the CAPS event as before.
    #[test]
    fn a_pad_without_caps_is_deinterlaced() {
        let (bin, src, identity) = setup(None);
        link_raw_video(&bin, &src, &identity, "test", "src_0").unwrap();
        assert!(has_deinterlace(&bin));
    }

    /// Guard test for `forward_autoplug_video_caps`: emitting `autoplug-query`
    /// for a progressive video decoder fills the query with downstream's caps
    /// (e.g. `memory:DMABuf`), while non-decoders, audio decoders, interlaced
    /// inputs, and unlinked outputs are left unanswered (`false`).
    #[test]
    fn autoplug_query_forwards_downstream_video_caps_before_pad_added() {
        gst::init().unwrap();
        let Some(video_dec) = gst::ElementFactory::make("avdec_h264").build().ok() else {
            return;
        };
        let h264parse = gst::ElementFactory::make("h264parse").build().unwrap();
        let audio_dec = gst::ElementFactory::make("avdec_aac").build().ok();

        let decodebin = gst::ElementFactory::make("decodebin").build().unwrap();
        let video_output = gst::ElementFactory::make("identity").build().unwrap();
        let downstream = gst::ElementFactory::make("capsfilter")
            .property(
                "caps",
                gst::Caps::from_str(
                    "video/x-raw(memory:DMABuf), format=DMA_DRM, drm-format=NV12:0x0100000000000009; \
                     video/x-raw, format=NV12",
                )
                .unwrap(),
            )
            .build()
            .unwrap();
        let sink = gst::ElementFactory::make("fakesink").build().unwrap();

        let pipeline = gst::Pipeline::new();
        pipeline
            .add_many([&decodebin, &video_output, &downstream, &sink])
            .unwrap();

        let video_output_weak = video_output.downgrade();
        let target_pad = move || video_output_weak.upgrade()?.static_pad("src")?.peer();

        // 1. Unlinked downstream: returns false.
        let mut q = gst::query::Caps::new(None);
        assert!(
            !handle_autoplug_video_caps_query(&video_dec, q.query_mut(), &target_pad),
            "unlinked downstream must not answer autoplug-query"
        );

        // Link downstream (`video_output -> downstream -> sink`).
        gst::Element::link_many([&video_output, &downstream, &sink]).unwrap();

        // 2. Non-decoder (`h264parse`): ignored.
        let mut q = gst::query::Caps::new(None);
        assert!(
            !handle_autoplug_video_caps_query(&h264parse, q.query_mut(), &target_pad),
            "parser must not receive downstream raw video caps"
        );

        // 3. Audio decoder: ignored.
        if let Some(audio_dec) = audio_dec {
            let mut q = gst::query::Caps::new(None);
            assert!(
                !handle_autoplug_video_caps_query(&audio_dec, q.query_mut(), &target_pad),
                "audio decoder must not receive video caps"
            );
        }

        // 4. Progressive video decoder: forwarded and populated with DMABuf caps.
        let filter = gst::Caps::from_str(
            "video/x-raw(memory:VAMemory), format=NV12; \
             video/x-raw(memory:DMABuf), format=DMA_DRM, drm-format=NV12:0x0100000000000009; \
             video/x-raw, format=NV12",
        )
        .unwrap();
        let mut q = gst::query::Caps::new(Some(&filter));
        assert!(
            handle_autoplug_video_caps_query(&video_dec, q.query_mut(), &target_pad),
            "progressive video decoder CAPS query must be forwarded"
        );
        let result = q.result_owned().expect("query result must be populated");
        assert!(
            result
                .features(0)
                .is_some_and(|f| f.contains("memory:DMABuf")),
            "expected DMABuf caps first, got: {result}"
        );

        // 5. Interlaced filter: skipped so CPU deinterlace keeps system memory.
        let interlaced =
            gst::Caps::from_str("video/x-raw, format=NV12, interlace-mode=interleaved").unwrap();
        let mut q = gst::query::Caps::new(Some(&interlaced));
        assert!(
            !handle_autoplug_video_caps_query(&video_dec, q.query_mut(), &target_pad),
            "interlaced video must not be steered to GPU memory"
        );

        pipeline.set_state(gst::State::Null).unwrap();
    }

    /// End-to-end hardware check: on a VA-API Linux host (`vah264dec` +
    /// `glupload`), `forward_autoplug_video_caps` causes `vah264dec` inside
    /// `decodebin` to negotiate `memory:DMABuf` instead of system memory.
    #[test]
    fn autoplug_query_steers_vah264dec_inside_decodebin_to_dmabuf() {
        gst::init().unwrap();
        if gst::ElementFactory::find("vah264dec").is_none()
            || gst::ElementFactory::find("glupload").is_none()
            || gst::ElementFactory::find("x264enc").is_none()
        {
            return;
        }
        use std::sync::{Arc, Mutex};

        let pipeline = gst::Pipeline::new();
        let src = gst::ElementFactory::make("videotestsrc")
            .property("num-buffers", 10i32)
            .build()
            .unwrap();
        let in_caps = gst::ElementFactory::make("capsfilter")
            .property(
                "caps",
                gst::Caps::from_str(
                    "video/x-raw, format=NV12, width=320, height=180, framerate=30/1",
                )
                .unwrap(),
            )
            .build()
            .unwrap();
        let enc = gst::ElementFactory::make("x264enc")
            .property("key-int-max", 5u32)
            .build()
            .unwrap();
        let h264_caps = gst::ElementFactory::make("capsfilter")
            .property(
                "caps",
                gst::Caps::from_str("video/x-h264, profile=high").unwrap(),
            )
            .build()
            .unwrap();
        let parse = gst::ElementFactory::make("h264parse").build().unwrap();
        let mux = gst::ElementFactory::make("mpegtsmux").build().unwrap();
        let decodebin = gst::ElementFactory::make("decodebin").build().unwrap();
        let video_output = gst::ElementFactory::make("identity").build().unwrap();
        let queue = gst::ElementFactory::make("queue").build().unwrap();
        let upload = gst::ElementFactory::make("glupload").build().unwrap();
        let cc = gst::ElementFactory::make("glcolorconvert").build().unwrap();
        let out_caps = gst::ElementFactory::make("capsfilter")
            .property(
                "caps",
                gst::Caps::from_str("video/x-raw(memory:GLMemory), format=RGBA, texture-target=2D")
                    .unwrap(),
            )
            .build()
            .unwrap();
        let sink = gst::ElementFactory::make("fakesink")
            .property("sync", false)
            .build()
            .unwrap();

        pipeline
            .add_many([
                &src,
                &in_caps,
                &enc,
                &h264_caps,
                &parse,
                &mux,
                &decodebin,
                &video_output,
                &queue,
                &upload,
                &cc,
                &out_caps,
                &sink,
            ])
            .unwrap();
        gst::Element::link_many([&src, &in_caps, &enc, &h264_caps, &parse, &mux, &decodebin])
            .unwrap();
        gst::Element::link_many([&video_output, &queue, &upload, &cc, &out_caps, &sink]).unwrap();

        let video_output_weak = video_output.downgrade();
        forward_autoplug_video_caps(&decodebin, move || {
            video_output_weak.upgrade()?.static_pad("src")?.peer()
        });

        let negotiated_caps: Arc<Mutex<Option<gst::Caps>>> = Arc::new(Mutex::new(None));
        let caps_for_cb = negotiated_caps.clone();
        let video_output_for_cb = video_output.downgrade();
        decodebin.connect_pad_added(move |_db, pad| {
            if let Some(c) = pad.current_caps() {
                if c.structure(0)
                    .is_some_and(|s| s.name().starts_with("video/"))
                {
                    *caps_for_cb.lock().unwrap() = Some(c);
                    if let Some(id) = video_output_for_cb.upgrade() {
                        let _ = pad.link(&id.static_pad("sink").unwrap());
                    }
                }
            }
        });

        pipeline.set_state(gst::State::Playing).unwrap();
        let bus = pipeline.bus().unwrap();
        for msg in bus.iter_timed(gst::ClockTime::from_seconds(15)) {
            match msg.view() {
                gst::MessageView::Eos(_) => break,
                gst::MessageView::Error(e) => panic!("pipeline error: {}", e.error()),
                _ => {}
            }
        }
        pipeline.set_state(gst::State::Null).unwrap();

        let caps = negotiated_caps
            .lock()
            .unwrap()
            .clone()
            .expect("decodebin never exposed a video pad");
        assert!(
            caps.features(0)
                .is_some_and(|f| f.contains("memory:DMABuf")),
            "expected vah264dec inside decodebin to negotiate memory:DMABuf, got: {caps}"
        );
    }

    #[test]
    fn autoplug_query_interlaced_helper_flags_interleaved_and_mixed() {
        gst::init().unwrap();
        for c in [
            "video/x-h264, interlace-mode=interleaved",
            "video/x-raw, format=NV12, interlace-mode=mixed",
        ] {
            assert!(
                is_explicitly_interlaced(&gst::Caps::from_str(c).unwrap()),
                "{c}"
            );
        }
        for c in [
            "video/x-h264, interlace-mode=progressive",
            "video/x-raw, format=NV12, width=1280, height=720",
        ] {
            assert!(
                !is_explicitly_interlaced(&gst::Caps::from_str(c).unwrap()),
                "{c}"
            );
        }
    }
}
