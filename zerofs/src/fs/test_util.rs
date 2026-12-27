//! Shared fixture for the filesystem tests.

use crate::db::DST_PANIC_ON_WRITE_ERROR;
use crate::fs::permissions::Credentials;
use crate::test_helpers::test_helpers_mod::test_auth;
use std::sync::atomic::Ordering;

/// `DST_PANIC_ON_WRITE_ERROR` is process-global, so tests of fatal paths must not
/// toggle it concurrently.
pub(super) static FATAL_WRITE_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Makes a fatal write error panic instead of ending the process, until dropped.
pub(super) struct PanicOnFatalWrite(bool);

impl PanicOnFatalWrite {
    pub(super) fn new() -> Self {
        Self(DST_PANIC_ON_WRITE_ERROR.swap(true, Ordering::SeqCst))
    }
}

impl Drop for PanicOnFatalWrite {
    fn drop(&mut self) {
        DST_PANIC_ON_WRITE_ERROR.store(self.0, Ordering::SeqCst);
    }
}

pub(super) fn test_creds() -> Credentials {
    Credentials::from_auth_context(&(&test_auth()).into())
}
