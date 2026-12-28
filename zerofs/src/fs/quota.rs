//! Size limits for directory trees. Growth beyond a limit fails with `NoSpace`.
//!
//! An inode counts towards the closest directory above it that has a quota. If it has
//! no parent (hard links, or unlinked but open), its member key names that directory.
//! A quota starts on an empty directory and entries can't move between quotas, so an
//! inode never changes its quota.
//!
//! An unlinked inode counts until it is closed. If it is then kept to answer a
//! repeated request, it loses its data and stops counting.

use super::errors::FsError;
use super::inode::{FileInode, Inode, InodeAttrs, InodeId};
use super::key_codec::{KeyCodec, KeyPrefix, ParsedKey};
use super::lock_manager::KeyedLockGuard;
use super::stats;
use super::write_coordinator::LockedMutation;
use super::{EXTENT_SIZE, SMALL_FILE_TOMBSTONE_THRESHOLD, ZeroFS};
use crate::db::{Db, Transaction};
use arc_swap::ArcSwap;
use bytes::Bytes;
use dashmap::DashMap;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

/// Counted for every name, as empty files take space too.
pub const ENTRY_BYTES: u64 = 512;

/// Named by the member key of an inode that no longer counts.
const RELEASED: InodeId = InodeId::MAX;

/// Bounds the cache of directories.
const MAX_CACHED_DIRS: usize = 1 << 18;

/// The limit of a quota and what is in use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub limit: u64,
    pub bytes: u64,
    pub entries: u64,
}

impl Usage {
    /// The space in use, including names.
    pub fn space(&self) -> u64 {
        self.bytes
            .saturating_add(self.entries.saturating_mul(ENTRY_BYTES))
    }
}

struct State {
    /// The committed usage. Only the commit worker changes it.
    usage: Usage,
    /// Growth that was admitted and is not committed yet.
    pending: u64,
}

pub struct Quota {
    root: InodeId,
    state: Mutex<State>,
}

impl Quota {
    fn new(root: InodeId, usage: Usage) -> Arc<Self> {
        Arc::new(Self {
            root,
            state: Mutex::new(State { usage, pending: 0 }),
        })
    }

    pub fn usage(&self) -> Usage {
        self.state.lock().unwrap().usage
    }
}

/// A change to what a quota counts. Growth is held against the limit until the
/// charge is dropped, so its transaction carries it until the commit resolves.
#[must_use]
pub(crate) struct Charge {
    quota: Arc<Quota>,
    bytes: i64,
    entries: i64,
    pending: u64,
    /// The limit to set, for a quota that may be new.
    limit: Option<u64>,
}

impl Drop for Charge {
    fn drop(&mut self) {
        self.quota.state.lock().unwrap().pending -= self.pending;
    }
}

/// Admits a change of `bytes` and `entries`, or fails with `NoSpace`.
pub(crate) fn charge(
    quota: &Option<Arc<Quota>>,
    bytes: i64,
    entries: i64,
) -> Result<Option<Charge>, FsError> {
    let Some(quota) = quota else {
        return Ok(None);
    };
    let growth = i128::from(bytes) + i128::from(entries) * i128::from(ENTRY_BYTES);
    let pending = u64::try_from(growth.max(0)).map_err(|_| FsError::NoSpace)?;
    let mut state = quota.state.lock().unwrap();
    if pending > 0 {
        let held = state.pending.checked_add(pending).ok_or(FsError::NoSpace)?;
        if state.usage.space().saturating_add(held) > state.usage.limit {
            return Err(FsError::NoSpace);
        }
        state.pending = held;
    }
    drop(state);
    Ok(Some(Charge {
        quota: quota.clone(),
        bytes,
        entries,
        pending,
        limit: None,
    }))
}

/// Entries cannot move or be linked from one quota to another.
pub(crate) fn same(a: &Option<Arc<Quota>>, b: &Option<Arc<Quota>>) -> bool {
    a.as_ref().map(|q| q.root) == b.as_ref().map(|q| q.root)
}

/// The directory that tells the quota of an inode, or None if its member key does.
pub(crate) fn parent_of(inode: &Inode) -> Option<InodeId> {
    match inode {
        // An open directory keeps its parent after it is removed.
        Inode::Directory(dir) => (dir.nlink > 0).then_some(dir.parent),
        _ => inode.parent(),
    }
}

/// The usage of a quota after a batch.
pub(crate) struct Staged {
    quota: Arc<Quota>,
    limited: bool,
    usage: Usage,
    pub key: Bytes,
    pub value: Bytes,
}

pub struct Quotas {
    db: Arc<Db>,
    key_codec: Arc<KeyCodec>,
    roots: ArcSwap<HashMap<InodeId, Arc<Quota>>>,
    /// Maps directories to the root of their quota.
    dirs: DashMap<InodeId, InodeId>,
    /// The quota of released inodes. It allows nothing and is never stored.
    released: Arc<Quota>,
}

impl Quotas {
    pub fn new(db: Arc<Db>, key_codec: Arc<KeyCodec>) -> Self {
        Self {
            db,
            key_codec,
            roots: ArcSwap::default(),
            dirs: DashMap::new(),
            released: Quota::new(
                RELEASED,
                Usage {
                    limit: 0,
                    bytes: 0,
                    entries: 0,
                },
            ),
        }
    }

    /// Reads the quotas from the database.
    pub async fn load(&self) -> anyhow::Result<()> {
        let mut roots = HashMap::new();
        let (start, end) = self.key_codec.prefix_range(KeyPrefix::Quota);
        let mut stored = self.db.scan(start..end).await?;
        while let Some(entry) = stored.next().await {
            let (key, value) = entry?;
            let ParsedKey::Quota { inode_id } = self.key_codec.parse_key(&key) else {
                anyhow::bail!("malformed quota key {key:?}");
            };
            roots.insert(
                inode_id,
                Quota::new(inode_id, bincode::deserialize(&value)?),
            );
        }
        self.roots.store(Arc::new(roots));
        Ok(())
    }

    fn insert(&self, quota: &Arc<Quota>) {
        self.roots.rcu(|roots| {
            let mut roots = HashMap::clone(roots);
            roots.insert(quota.root, quota.clone());
            roots
        });
    }

    /// Forgets a quota, after the batch that removes it was written.
    pub(crate) fn remove(&self, root: InodeId) {
        self.roots.rcu(|roots| {
            let mut roots = HashMap::clone(roots);
            roots.remove(&root);
            roots
        });
    }

    /// Computes the usage after a batch, given its charges and the quotas it removes.
    /// Only the commit worker changes quotas, with this, [`publish`](Self::publish)
    /// and [`remove`](Self::remove).
    pub(crate) fn stage(&self, charges: &[Charge], removed: &[InodeId]) -> Vec<Staged> {
        if charges.is_empty() {
            return Vec::new();
        }
        let mut usages: HashMap<InodeId, (Arc<Quota>, Usage, bool)> = HashMap::new();
        for charge in charges {
            let (_, usage, limited) = usages
                .entry(charge.quota.root)
                .or_insert_with(|| (charge.quota.clone(), charge.quota.usage(), false));
            usage.bytes = usage.bytes.saturating_add_signed(charge.bytes);
            usage.entries = usage.entries.saturating_add_signed(charge.entries);
            if let Some(limit) = charge.limit {
                usage.limit = limit;
                *limited = true;
            }
        }
        let roots = self.roots.load();
        usages
            .into_iter()
            // The key of a quota that was removed must not come back.
            .filter(|(root, (_, _, limited))| {
                *limited || roots.contains_key(root) && !removed.contains(root)
            })
            .map(|(root, (quota, usage, limited))| Staged {
                quota,
                limited,
                usage,
                key: self.key_codec.quota_key(root),
                value: bincode::serialize(&usage)
                    .expect("Usage serialization cannot fail")
                    .into(),
            })
            .collect()
    }

    /// Makes staged usage visible, after its batch was written.
    pub(crate) fn publish(&self, staged: &Staged) {
        staged.quota.state.lock().unwrap().usage = staged.usage;
        if staged.limited {
            self.insert(&staged.quota);
        }
    }

    /// Records the quota of an inode that loses its parent.
    pub(crate) fn add_member(
        &self,
        txn: &mut Transaction,
        id: InodeId,
        quota: &Option<Arc<Quota>>,
    ) {
        if let Some(quota) = quota {
            txn.put_bytes(
                &self.key_codec.quota_member_key(id),
                KeyCodec::encode_u64(quota.root),
            );
        }
    }

    /// Drops the member key of an inode that is gone or has a parent again.
    pub(crate) fn remove_member(&self, txn: &mut Transaction, id: InodeId) {
        txn.delete_bytes(&self.key_codec.quota_member_key(id));
    }

    /// Removes the quota of the directory `id` along with the directory.
    pub(crate) fn retire(&self, txn: &mut Transaction, id: InodeId) {
        if self.roots.load().contains_key(&id) {
            txn.delete_bytes(&self.key_codec.quota_key(id));
            txn.remove_quota(id);
        }
    }

    /// The quota that the member key of the inode names.
    async fn of_member(&self, id: InodeId) -> Result<Option<Arc<Quota>>, FsError> {
        let member = self
            .db
            .get_bytes(&self.key_codec.quota_member_key(id))
            .await
            .map_err(|error| FsError::from_db_error(&error))?;
        let Some(member) = member else {
            return Ok(None);
        };
        let root = KeyCodec::decode_u64(&member).ok_or(FsError::InvalidData)?;
        // The directory may be gone, while the file is still open.
        let quota = self.roots.load().get(&root).cloned();
        Ok(Some(quota.unwrap_or_else(|| self.released.clone())))
    }
}

impl ZeroFS {
    /// The quota that counts what is in the directory `dir`.
    pub(crate) async fn quota_of_dir(&self, dir: InodeId) -> Result<Option<Arc<Quota>>, FsError> {
        self.find_quota(dir, |id| self.inode_store.get(id)).await
    }

    async fn find_quota<F>(
        &self,
        dir: InodeId,
        read: impl Fn(InodeId) -> F,
    ) -> Result<Option<Arc<Quota>>, FsError>
    where
        F: Future<Output = Result<Inode, FsError>>,
    {
        let roots = self.quotas.roots.load_full();
        if roots.is_empty() {
            return Ok(None);
        }
        let dirs = &self.quotas.dirs;
        let mut below = Vec::new();
        let mut current = dir;
        let mut gone = None;
        loop {
            let root = dirs.get(&current).map_or(current, |root| *root);
            if let Some(quota) = roots.get(&root) {
                if dirs.len() > MAX_CACHED_DIRS {
                    dirs.clear();
                }
                for dir in below {
                    dirs.insert(dir, root);
                }
                return Ok(Some(quota.clone()));
            }
            if current == 0 {
                return Ok(None);
            }
            let inode = match read(current).await {
                // What was in this directory moved away before it was removed. Inode IDs
                // are not reused, so it can't be in the way twice.
                Err(FsError::NotFound) if current != dir && gone != Some(current) => {
                    gone = Some(current);
                    below.clear();
                    current = dir;
                    continue;
                }
                inode => inode?,
            };
            let Inode::Directory(inode) = inode else {
                return Err(FsError::NotDirectory);
            };
            below.push(current);
            current = inode.parent;
        }
    }

    /// The quota that counts the inode `id`.
    pub(crate) async fn quota_of(
        &self,
        id: InodeId,
        inode: &Inode,
    ) -> Result<Option<Arc<Quota>>, FsError> {
        match parent_of(inode) {
            Some(parent) => self.quota_of_dir(parent).await,
            None => self.quotas.of_member(id).await,
        }
    }

    /// Stops counting an unlinked inode of `size` bytes that stays for a replay, and
    /// drops its data if it is a file.
    pub(crate) async fn release(
        &self,
        txn: &mut Transaction,
        id: InodeId,
        quota: &Option<Arc<Quota>>,
        size: u64,
        file: Option<FileInode>,
    ) -> Result<(), FsError> {
        if quota.is_none() {
            return Ok(());
        }
        txn.charge_quota(charge(quota, stats::size_delta(size, 0), -1)?);
        txn.put_bytes(
            &self.quotas.key_codec.quota_member_key(id),
            KeyCodec::encode_u64(RELEASED),
        );
        let Some(mut file) = file else {
            return Ok(());
        };
        let extents = size.div_ceil(EXTENT_SIZE as u64);
        if extents as usize <= SMALL_FILE_TOMBSTONE_THRESHOLD {
            self.extent_store.delete_range(txn, id, 0, extents).await?;
        } else {
            self.tombstone_store.add(txn, id, size);
            self.stats
                .tombstones_created
                .fetch_add(1, Ordering::Relaxed);
        }
        txn.add_stats_delta(id, stats::size_delta(size, 0), 0);
        file.size = 0;
        self.inode_store.save(txn, id, &Inode::File(file))?;
        Ok(())
    }

    /// Stops counting an inode that is unlinked and closed, but stays for a replay.
    pub(crate) async fn release_quota(
        &self,
        id: InodeId,
        inode_guard: KeyedLockGuard<InodeId>,
    ) -> Result<(), FsError> {
        let inode = match self.inode_store.get(id).await {
            Ok(inode) if inode.nlink() == 0 => inode,
            Ok(_) | Err(FsError::NotFound) => return Ok(()),
            Err(error) => return Err(error),
        };
        let quota = self.quota_of(id, &inode).await?;
        let size = inode.size();
        // If its quota is gone, it doesn't count, but still has its data.
        if quota
            .as_ref()
            .is_none_or(|quota| quota.root == RELEASED && size == 0)
        {
            return Ok(());
        }
        let mut txn = self.db.new_transaction()?;
        let file = match inode {
            Inode::File(file) => Some(file),
            _ => None,
        };
        self.release(&mut txn, id, &quota, size, file).await?;
        let mutation = LockedMutation::new(txn, inode_guard);
        self.write_coordinator.commit_locked(mutation).await
    }

    /// The usage of the quota that the inode is in, or that it has as a directory.
    pub async fn quota_usage(&self, id: InodeId) -> Result<Option<Usage>, FsError> {
        if self.quotas.roots.load().is_empty() {
            return Ok(None);
        }
        let inode = self.inode_store.get(id).await?;
        let quota = match &inode {
            Inode::Directory(dir) if dir.nlink > 0 => self.quota_of_dir(id).await?,
            _ => self.quota_of(id, &inode).await?,
        };
        Ok(quota.map(|quota| quota.usage()))
    }

    /// Limits what is below the directory `id`, which must be empty unless it has a
    /// quota already. A limit below what is in use only stops growth.
    pub async fn set_quota(&self, id: InodeId, limit: u64) -> Result<(), FsError> {
        // Changes are counted as i64.
        if limit > i64::MAX as u64 {
            return Err(FsError::InvalidArgument);
        }
        let guard = self.lock_manager.acquire(id).await;
        let Inode::Directory(dir) = self.inode_store.get(id).await? else {
            return Err(FsError::NotDirectory);
        };
        if dir.nlink == 0 {
            return Err(FsError::StaleHandle);
        }
        let known = self.quotas.roots.load().get(&id).cloned();
        let quota = match known {
            Some(quota) => quota,
            None if dir.entry_count > 0 => return Err(FsError::NotEmpty),
            // A quota inside another would hide what it holds from the outer one.
            None if id == 0 || self.quota_of_dir(id).await?.is_some() => {
                return Err(FsError::InvalidArgument);
            }
            None => Quota::new(
                id,
                Usage {
                    limit,
                    bytes: 0,
                    entries: 0,
                },
            ),
        };
        let mut txn = self.db.new_transaction()?;
        txn.charge_quota(Some(Charge {
            quota,
            bytes: 0,
            entries: 0,
            pending: 0,
            limit: Some(limit),
        }));
        self.write_coordinator
            .commit_locked(LockedMutation::new(txn, guard))
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::test_util::test_creds;
    use crate::fs::types::{AuthContext, FallocateMode, FileType, SetAttributes, SetSize};
    use crate::test_helpers::test_helpers_mod::test_auth;

    fn auth() -> AuthContext {
        (&test_auth()).into()
    }

    async fn mkdir(fs: &ZeroFS, dir: InodeId, name: &[u8]) -> InodeId {
        let attr = SetAttributes::default();
        fs.mkdir(&test_creds(), dir, name, &attr).await.unwrap().0
    }

    async fn create(fs: &ZeroFS, dir: InodeId, name: &[u8]) -> Result<InodeId, FsError> {
        let attr = SetAttributes::default();
        Ok(fs.create(&test_creds(), dir, name, &attr).await?.0)
    }

    async fn write(fs: &ZeroFS, id: InodeId, offset: u64, len: usize) -> Result<(), FsError> {
        let data = Bytes::from(vec![7; len]);
        fs.write(&auth(), id, offset, &data).await.map(|_| ())
    }

    async fn truncate(fs: &ZeroFS, id: InodeId, size: u64) -> Result<(), FsError> {
        let attr = SetAttributes {
            size: SetSize::Set(size),
            ..Default::default()
        };
        fs.setattr(&test_creds(), id, &attr).await.map(|_| ())
    }

    /// A directory `v` that may hold `limit` bytes.
    async fn volume(limit: u64) -> (ZeroFS, InodeId) {
        let fs = ZeroFS::new_in_memory().await.unwrap();
        let root = mkdir(&fs, 0, b"v").await;
        fs.set_quota(root, limit).await.unwrap();
        (fs, root)
    }

    async fn used(fs: &ZeroFS, root: InodeId) -> (u64, u64) {
        let usage = fs.quota_usage(root).await.unwrap().unwrap();
        // A restart reads the same usage.
        let stored = Quotas::new(fs.db.clone(), Arc::new(KeyCodec::new()));
        stored.load().await.unwrap();
        assert_eq!(stored.roots.load()[&root].usage(), usage);
        assert_eq!(
            fs.quotas.roots.load()[&root].state.lock().unwrap().pending,
            0
        );
        (usage.bytes, usage.entries)
    }

    async fn members(fs: &ZeroFS) -> usize {
        let (start, end) = KeyCodec::new().prefix_range(KeyPrefix::QuotaMember);
        fs.db.scan(start..end).await.unwrap().count().await
    }

    #[tokio::test]
    async fn growth_beyond_the_limit_is_refused() {
        let (fs, root) = volume(10_000 + 2 * ENTRY_BYTES).await;
        let sub = mkdir(&fs, root, b"sub").await;
        let file = create(&fs, sub, b"f").await.unwrap();

        write(&fs, file, 0, 10_000).await.unwrap();
        assert_eq!(write(&fs, file, 10_000, 1).await, Err(FsError::NoSpace));
        assert_eq!(truncate(&fs, file, 10_001).await, Err(FsError::NoSpace));
        let grown = fs
            .fallocate_opened(&auth(), file, 0, 10_001, FallocateMode::Allocate)
            .await;
        assert_eq!(grown.err(), Some(FsError::NoSpace));
        assert_eq!(create(&fs, sub, b"g").await, Err(FsError::NoSpace));
        let attr = SetAttributes::default();
        let made = fs.mkdir(&test_creds(), root, b"d", &attr).await;
        assert_eq!(made.err(), Some(FsError::NoSpace));
        let made = fs
            .mknod(&test_creds(), root, b"p", FileType::Fifo, &attr, None)
            .await;
        assert_eq!(made.err(), Some(FsError::NoSpace));
        let made = fs.symlink(&test_creds(), root, b"l", b"f", &attr).await;
        assert_eq!(made.err(), Some(FsError::NoSpace));
        let linked = fs.link(&auth(), file, root, b"h").await;
        assert_eq!(linked, Err(FsError::NoSpace));
        assert_eq!(used(&fs, root).await, (10_000, 2));

        // Existing data can still change, and freed space is usable again.
        write(&fs, file, 0, 10_000).await.unwrap();
        truncate(&fs, file, 4_000).await.unwrap();
        write(&fs, file, 4_000, 6_000).await.unwrap();
        // The rest of the filesystem has no limit.
        let other = create(&fs, 0, b"other").await.unwrap();
        write(&fs, other, 0, 100_000).await.unwrap();

        fs.remove(&auth(), sub, b"f").await.unwrap();
        assert_eq!(used(&fs, root).await, (0, 1));
    }

    #[tokio::test]
    async fn concurrent_writers_share_the_limit() {
        let (fs, root) = volume(50_000 + 20 * ENTRY_BYTES).await;
        let fs = Arc::new(fs);
        let mut writers = tokio::task::JoinSet::new();
        for i in 0..20u8 {
            let file = create(&fs, root, &[b'a' + i]).await.unwrap();
            let fs = fs.clone();
            writers.spawn(async move { write(&fs, file, 0, 5_000).await });
        }
        let results = writers.join_all().await;
        assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 10);
        assert_eq!(used(&fs, root).await, (50_000, 20));
    }

    #[tokio::test]
    async fn the_limit_can_change() {
        let (fs, root) = volume(5_000).await;
        let file = create(&fs, root, b"f").await.unwrap();
        write(&fs, file, 0, 4_000).await.unwrap();
        fs.set_quota(root, 1_000).await.unwrap();
        assert_eq!(write(&fs, file, 4_000, 1).await, Err(FsError::NoSpace));
        truncate(&fs, file, 3_000).await.unwrap();
        fs.set_quota(root, 20_000).await.unwrap();
        write(&fs, file, 3_000, 10_000).await.unwrap();
        assert_eq!(used(&fs, root).await, (13_000, 1));
    }

    #[tokio::test]
    async fn a_quota_starts_empty_and_does_not_nest() {
        let (fs, root) = volume(100_000).await;
        let sub = mkdir(&fs, root, b"sub").await;
        assert_eq!(fs.set_quota(sub, 1).await, Err(FsError::InvalidArgument));
        assert_eq!(fs.set_quota(0, 1).await, Err(FsError::NotEmpty));
        let full = mkdir(&fs, 0, b"full").await;
        let file = create(&fs, full, b"f").await.unwrap();
        assert_eq!(fs.set_quota(full, 1).await, Err(FsError::NotEmpty));
        assert_eq!(fs.set_quota(file, 1).await, Err(FsError::NotDirectory));
        assert_eq!(fs.quota_usage(full).await, Ok(None));
    }

    #[tokio::test]
    async fn entries_stay_in_their_quota() {
        let (fs, root) = volume(100_000).await;
        let other = mkdir(&fs, 0, b"w").await;
        fs.set_quota(other, 100_000).await.unwrap();
        create(&fs, root, b"f").await.unwrap();
        let outside = create(&fs, 0, b"o").await.unwrap();

        for (from, name, to) in [(root, b"f", other), (root, b"f", 0), (0, b"o", root)] {
            let moved = fs.rename(&auth(), from, name, to, b"x").await;
            assert_eq!(moved, Err(FsError::CrossDevice));
        }
        let linked = fs.link(&auth(), outside, root, b"x").await;
        assert_eq!(linked, Err(FsError::CrossDevice));
        assert_eq!(used(&fs, root).await, (0, 1));

        // The directory itself can move, and takes its quota along.
        let trash = mkdir(&fs, 0, b"trash").await;
        fs.rename(&auth(), 0, b"v", trash, b"v").await.unwrap();
        fs.remove(&auth(), root, b"f").await.unwrap();
        assert_eq!(used(&fs, root).await, (0, 0));
        fs.remove(&auth(), trash, b"v").await.unwrap();
        assert!(!fs.quotas.roots.load().contains_key(&root));
        let key = KeyCodec::new().quota_key(root);
        assert_eq!(fs.db.get_bytes(&key).await.unwrap(), None);
    }

    #[tokio::test]
    async fn a_directory_replaced_by_a_rename_loses_its_quota() {
        let (fs, root) = volume(100_000).await;
        mkdir(&fs, 0, b"w").await;
        fs.rename(&auth(), 0, b"w", 0, b"v").await.unwrap();
        assert!(!fs.quotas.roots.load().contains_key(&root));
    }

    #[tokio::test]
    async fn a_cancelled_removal_still_removes_the_quota() {
        let (fs, root) = volume(100_000).await;
        let fs = Arc::new(fs);
        let stop_writes = fs.db.flush_barrier().write_owned().await;
        let removal = tokio::spawn({
            let fs = fs.clone();
            async move { fs.remove(&auth(), 0, b"v").await }
        });
        // The worker answers until it has to write the removal.
        let wait = std::time::Duration::from_millis(50);
        while tokio::time::timeout(wait, fs.write_coordinator.barrier())
            .await
            .is_ok()
        {}
        removal.abort();
        assert!(removal.await.unwrap_err().is_cancelled());
        drop(stop_writes);
        fs.write_coordinator.barrier().await.unwrap();
        assert!(fs.inode_store.get(root).await.is_err());
        assert!(!fs.quotas.roots.load().contains_key(&root));
    }

    #[tokio::test]
    async fn a_failed_flush_keeps_what_was_written() {
        let fs = ZeroFS::new_in_memory_with_sync_writes(true).await.unwrap();
        let root = mkdir(&fs, 0, b"v").await;
        let new = mkdir(&fs, 0, b"w").await;
        fs.set_quota(root, 1_000).await.unwrap();
        let publication = fs.db.manifest_publication.get().unwrap();
        drop(publication.hold().await.unwrap()); // flushes fail from here on

        for dir in [root, new] {
            assert_eq!(fs.set_quota(dir, 5_000).await, Err(FsError::IoError));
            assert_eq!(fs.quota_usage(dir).await.unwrap().unwrap().limit, 5_000);
        }
        assert!(fs.remove(&auth(), 0, b"v").await.is_err());
        assert!(!fs.quotas.roots.load().contains_key(&root));
        fs.quotas.load().await.unwrap();
        assert_eq!(fs.quota_usage(new).await.unwrap().unwrap().limit, 5_000);
        assert_eq!(fs.quotas.roots.load().len(), 1);
    }

    #[tokio::test]
    async fn the_quota_is_found_while_a_directory_moves() {
        let (fs, root) = volume(1 << 20).await;
        let old = mkdir(&fs, root, b"old").await;
        let new = mkdir(&fs, root, b"new").await;
        let child = mkdir(&fs, old, b"child").await;
        fs.quotas.dirs.clear();
        let quota = fs
            .find_quota(child, |id| {
                let fs = &fs;
                async move {
                    if id == old {
                        // Its parent was read already.
                        fs.rename(&auth(), old, b"child", new, b"child").await?;
                        fs.remove(&auth(), root, b"old").await?;
                    }
                    fs.inode_store.get(id).await
                }
            })
            .await;
        assert_eq!(quota.unwrap().unwrap().root, root);

        // One that is really missing is an error.
        fs.quotas.dirs.clear();
        let missing = async |id| match id {
            id if id == new => Err(FsError::NotFound),
            id => fs.inode_store.get(id).await,
        };
        let quota = fs.find_quota(child, missing).await;
        assert_eq!(quota.err(), Some(FsError::NotFound));
    }

    #[tokio::test]
    async fn an_unlinked_file_counts_until_it_is_closed() {
        let (fs, root) = volume(10_000 + ENTRY_BYTES).await;
        let file = create(&fs, root, b"f").await.unwrap();
        fs.open_handle_inc(file);
        write(&fs, file, 0, 8_000).await.unwrap();
        fs.remove(&auth(), root, b"f").await.unwrap();
        assert_eq!(used(&fs, root).await, (8_000, 1));
        write(&fs, file, 8_000, 2_000).await.unwrap();
        assert_eq!(write(&fs, file, 10_000, 1).await, Err(FsError::NoSpace));
        fs.handle_closed(file).await;
        assert_eq!(used(&fs, root).await, (0, 0));
        assert_eq!(members(&fs).await, 0);
    }

    #[tokio::test]
    async fn an_open_file_does_not_grow_once_its_quota_is_gone() {
        let (fs, root) = volume(10_000).await;
        let file = create(&fs, root, b"f").await.unwrap();
        fs.open_handle_inc(file);
        fs.remove(&auth(), root, b"f").await.unwrap();
        fs.remove(&auth(), 0, b"v").await.unwrap();
        assert_eq!(write(&fs, file, 0, 1).await, Err(FsError::NoSpace));
        fs.handle_closed(file).await;
        assert!(fs.inode_store.get(file).await.is_err());
        assert_eq!(members(&fs).await, 0);
    }

    #[tokio::test]
    async fn a_file_that_stays_for_a_replay_has_no_data_once_its_quota_is_gone() {
        for other in [false, true] {
            let (fs, root) = volume(20_000).await;
            if other {
                let other = mkdir(&fs, 0, b"w").await;
                fs.set_quota(other, 1).await.unwrap();
            }
            let file = create(&fs, root, b"f").await.unwrap();
            fs.dedup.protect_for_test(file);
            write(&fs, file, 0, 10_000).await.unwrap();
            fs.open_handle_inc(file);
            fs.remove(&auth(), root, b"f").await.unwrap();
            fs.remove(&auth(), 0, b"v").await.unwrap();
            fs.handle_closed(file).await;
            assert_eq!(fs.inode_store.get(file).await.unwrap().size(), 0);
            fs.dedup.unprotect_for_test(file);
            fs.reclaim_if_unreferenced(file).await;
            assert!(fs.inode_store.get(file).await.is_err());
            assert_eq!(members(&fs).await, 0);
        }
    }

    #[tokio::test]
    async fn a_closed_file_that_stays_for_a_replay_does_not_count() {
        let (fs, root) = volume(10_000 + ENTRY_BYTES).await;
        for open in [false, true] {
            let file = create(&fs, root, b"f").await.unwrap();
            fs.dedup.protect_for_test(file);
            write(&fs, file, 0, 10_000).await.unwrap();
            if open {
                fs.open_handle_inc(file);
            }
            fs.remove(&auth(), root, b"f").await.unwrap();
            if open {
                assert_eq!(used(&fs, root).await, (10_000, 1));
                fs.handle_closed(file).await;
            }
            assert_eq!(used(&fs, root).await, (0, 0));
            assert!(fs.inode_store.get(file).await.is_ok());
            // Something may still know the inode and open it again.
            assert_eq!(fs.inode_store.get(file).await.unwrap().size(), 0);
            assert_eq!(write(&fs, file, 0, 1).await, Err(FsError::NoSpace));
            assert_eq!(truncate(&fs, file, 10_000).await, Err(FsError::NoSpace));

            let next = create(&fs, root, b"g").await.unwrap();
            write(&fs, next, 0, 10_000).await.unwrap();
            // Neither a second close nor the end of the replay counts it again.
            fs.reclaim_if_unreferenced(file).await;
            fs.dedup.unprotect_for_test(file);
            fs.reclaim_if_unreferenced(file).await;
            assert!(fs.inode_store.get(file).await.is_err());
            assert_eq!(used(&fs, root).await, (10_000, 1));
            assert_eq!(members(&fs).await, 0);
            fs.remove(&auth(), root, b"g").await.unwrap();
        }

        let file = create(&fs, root, b"f").await.unwrap();
        write(&fs, file, 0, 10_000).await.unwrap();
        fs.dedup.protect_for_test(file);
        // There is only room for the name of the file that takes its place.
        fs.set_quota(root, 10_000 + 2 * ENTRY_BYTES).await.unwrap();
        create(&fs, root, b"g").await.unwrap();
        fs.rename(&auth(), root, b"g", root, b"f").await.unwrap();
        assert_eq!(used(&fs, root).await, (0, 1));
    }

    /// Applies random operations and compares what is counted with what is there.
    #[tokio::test]
    async fn usage_matches_the_tree() {
        use rand::{Rng, SeedableRng, rngs::StdRng};

        let (fs, root) = volume(60_000).await;
        let mut rng = StdRng::seed_from_u64(1);
        let mut dirs = vec![root];
        for name in [b"a", b"b"] {
            dirs.push(mkdir(&fs, root, name).await);
        }
        dirs.push(mkdir(&fs, dirs[1], b"c").await);
        let mut open: Vec<InodeId> = Vec::new();
        let (mut refused, mut released) = (0, 0);
        for step in 0..2_000 {
            let dir = dirs[rng.gen_range(0..dirs.len())];
            let to = dirs[rng.gen_range(0..dirs.len())];
            let name = [b'0' + rng.gen_range(0..8u8)];
            let to_name = [b'0' + rng.gen_range(0..8u8)];
            let found = fs.lookup(&test_creds(), dir, &name).await.ok();
            let result = match (rng.gen_range(0..10), found) {
                (0, _) => create(&fs, dir, &name).await.map(|id| {
                    if rng.gen_bool(0.3) {
                        fs.dedup.protect_for_test(id);
                    }
                }),
                (1, _) => {
                    let attr = SetAttributes::default();
                    fs.symlink(&test_creds(), dir, &name, b"target", &attr)
                        .await
                        .map(|_| ())
                }
                (2, _) => {
                    let attr = SetAttributes::default();
                    fs.mkdir(&test_creds(), dir, &name, &attr).await.map(|_| ())
                }
                (3, Some(id)) => {
                    let offset = rng.gen_range(0..20_000);
                    write(&fs, id, offset, rng.gen_range(1..20_000)).await
                }
                (4, Some(id)) => truncate(&fs, id, rng.gen_range(0..30_000)).await,
                (5, Some(id)) => fs.link(&auth(), id, to, &to_name).await,
                (6, Some(_)) => fs.rename(&auth(), dir, &name, to, &to_name).await,
                (7, Some(_)) => fs.remove(&auth(), dir, &name).await,
                (8, Some(id)) => {
                    fs.open_handle_inc(id);
                    open.push(id);
                    Ok(())
                }
                (9, _) if !open.is_empty() => {
                    let id = open.swap_remove(rng.gen_range(0..open.len()));
                    // An open file can get a name back.
                    if rng.gen_bool(0.3) {
                        let _ = fs.link(&auth(), id, to, &to_name).await;
                    }
                    fs.handle_closed(id).await;
                    Ok(())
                }
                _ => continue,
            };
            refused += (result == Err(FsError::NoSpace)) as u32;
            assert!(
                !matches!(result, Err(FsError::IoError | FsError::CrossDevice)),
                "step {step}: {result:?}"
            );

            let (mut bytes, mut entries) = (0, 0);
            let mut seen = std::collections::HashSet::new();
            let mut without_parent = 0;
            let mut pending = vec![root];
            while let Some(dir) = pending.pop() {
                let page = fs.readdir(&auth(), dir, 0, 1_000).await.unwrap();
                for entry in page.entries {
                    if entry.name == b"." || entry.name == b".." {
                        continue;
                    }
                    entries += 1;
                    if !seen.insert(entry.fileid) {
                        continue;
                    }
                    let inode = fs.inode_store.get(entry.fileid).await.unwrap();
                    bytes += inode.size();
                    without_parent += inode.parent().is_none() as usize;
                    if inode.is_directory() {
                        pending.push(entry.fileid);
                    }
                }
            }
            for id in &open {
                if seen.insert(*id) {
                    entries += 1;
                    bytes += fs.inode_store.get(*id).await.unwrap().size();
                    without_parent += 1;
                }
            }
            // Inodes kept for a replay don't count.
            let orphans = fs.orphan_store.list().await.unwrap();
            let orphans: Vec<_> = orphans.collect().await;
            without_parent += orphans
                .iter()
                .filter(|id| !open.contains(id.as_ref().unwrap()))
                .count();
            released = released.max(orphans.len());
            assert_eq!(used(&fs, root).await, (bytes, entries), "step {step}");
            assert_eq!(members(&fs).await, without_parent, "step {step}");
        }
        assert!(refused > 20, "only {refused} operations hit the limit");
        assert!(released > 10, "only {released} files stayed for a replay");
    }
}
