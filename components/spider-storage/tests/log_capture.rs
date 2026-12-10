//! A `tracing` layer that captures every event of every target and level, and checks that the
//! captured events carry no payload in any encoding.

use std::fmt;
use std::fmt::Write;
use std::sync::Arc;
use std::sync::Mutex;

use tracing::Event;
use tracing::Level;
use tracing::Subscriber;
use tracing::field::Field;
use tracing::field::Visit;
use tracing::subscriber::DefaultGuard;
use tracing_subscriber::Layer;
use tracing_subscriber::layer::Context;
use tracing_subscriber::layer::SubscriberExt;

/// One captured event.
#[derive(Clone, Debug)]
pub struct CapturedEvent {
    pub target: String,
    pub level: Level,
    pub fields: Vec<(String, String)>,
}

impl CapturedEvent {
    /// # Returns
    ///
    /// The value of the event's field `name`, if any.
    #[must_use]
    pub fn field(&self, name: &str) -> Option<&str> {
        self.fields
            .iter()
            .find(|(field_name, _)| field_name == name)
            .map(|(_, value)| value.as_str())
    }

    /// # Returns
    ///
    /// The event's target, level and fields as one line of text.
    #[must_use]
    pub fn text(&self) -> String {
        let mut text = format!("{} {}", self.level, self.target);
        for (name, value) in &self.fields {
            write!(text, " {name}={value}").expect("writing into a `String` should succeed");
        }
        text
    }
}

/// The events captured by a test's subscriber, shared with the subscriber's layer.
#[derive(Clone, Default)]
pub struct CapturedLogs {
    events: Arc<Mutex<Vec<CapturedEvent>>>,
}

impl CapturedLogs {
    /// Captures every event of every target and level that the current thread emits until the
    /// returned guard is dropped.
    ///
    /// # Returns
    ///
    /// The guard of the capture.
    #[must_use]
    pub fn capture(&self) -> DefaultGuard {
        tracing::subscriber::set_default(tracing_subscriber::registry().with(self.clone()))
    }

    /// # Returns
    ///
    /// The events captured so far, in order.
    ///
    /// # Panics
    ///
    /// Panics if the captured events' mutex is poisoned.
    #[must_use]
    pub fn events(&self) -> Vec<CapturedEvent> {
        self.events
            .lock()
            .expect("the captured events' mutex should not be poisoned")
            .clone()
    }

    /// Checks that no captured event holds any part of `payload` as uppercase or lowercase hex, as
    /// base64, or as the decimal list of its bytes' debug output, by checking every window of
    /// [`PAYLOAD_WINDOW_SIZE`] bytes that starts at a multiple of that size.
    ///
    /// # Panics
    ///
    /// Panics if `payload` is shorter than one window, or if an event holds a window of it.
    pub fn assert_no_payload(&self, payload: &[u8]) {
        assert!(
            payload.len() >= PAYLOAD_WINDOW_SIZE,
            "a checked payload should hold at least one window"
        );
        let texts: Vec<String> = self.events().iter().map(CapturedEvent::text).collect();
        for window in payload.as_chunks::<PAYLOAD_WINDOW_SIZE>().0 {
            let upper_hex = window.iter().fold(String::new(), |mut hex, byte| {
                write!(hex, "{byte:02X}").expect("writing into a `String` should succeed");
                hex
            });
            let encodings = [
                upper_hex.to_lowercase(),
                upper_hex,
                base64(window),
                format!("{window:?}")
                    .trim_start_matches('[')
                    .trim_end_matches(']')
                    .to_owned(),
            ];
            for text in &texts {
                for encoding in &encodings {
                    assert!(
                        !text.contains(encoding.as_str()),
                        "a log event holds a payload window as `{encoding}`: {text}"
                    );
                }
            }
        }
    }
}

impl<SubscriberType: Subscriber> Layer<SubscriberType> for CapturedLogs {
    fn on_event(&self, event: &Event<'_>, _: Context<'_, SubscriberType>) {
        let mut visitor = FieldCollector::default();
        event.record(&mut visitor);
        let captured = CapturedEvent {
            target: event.metadata().target().to_owned(),
            level: *event.metadata().level(),
            fields: visitor.fields,
        };
        self.events
            .lock()
            .expect("the captured events' mutex should not be poisoned")
            .push(captured);
    }
}

/// The number of payload bytes that each checked window of a payload holds: a multiple of 3, so
/// that a window that starts at a multiple of it is encoded in base64 as a substring of the whole
/// payload's base64.
const PAYLOAD_WINDOW_SIZE: usize = 15;

/// The fields of one event, each formatted as text.
#[derive(Default)]
struct FieldCollector {
    fields: Vec<(String, String)>,
}

impl Visit for FieldCollector {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.fields
            .push((field.name().to_owned(), value.to_owned()));
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.fields
            .push((field.name().to_owned(), format!("{value:?}")));
    }
}

/// # Returns
///
/// `bytes` in the standard base64 alphabet, with padding.
fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    let mut text = String::new();
    for group in bytes.chunks(3) {
        let value = group
            .iter()
            .enumerate()
            .fold(0_u32, |value, (index, byte)| {
                value | (u32::from(*byte) << (16 - 8 * index))
            });
        for index in 0..4 {
            if index <= group.len() {
                let digit = usize::try_from((value >> (18 - 6 * index)) & 0x3f)
                    .expect("a base64 digit should fit in `usize`");
                text.push(char::from(ALPHABET[digit]));
            } else {
                text.push('=');
            }
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::base64;

    #[test]
    fn base64_pads_the_last_group() {
        assert_eq!(base64(b"Man"), "TWFu");
        assert_eq!(base64(b"Ma"), "TWE=");
        assert_eq!(base64(b"M"), "TQ==");
        assert_eq!(base64(&[0xff, 0xfe, 0xfd, 0x00]), "//79AA==");
    }
}
