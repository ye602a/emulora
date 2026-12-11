use std::{
    collections::{VecDeque, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
};

struct Entry {
    label: &'static str,
    hash: u64,
    source: Vec<Box<[u8]>>,
    buffer: wgpu::Buffer,
}

/// Small immutable profile uploads. Compare the original bits before doing
/// any scalar conversion, and compare contents on hash matches.
#[derive(Default)]
pub(super) struct StaticBufferCache {
    entries: VecDeque<Entry>,
    bytes: u64,
}

impl StaticBufferCache {
    const BUDGET: u64 = 16 * 1024 * 1024;

    pub(super) fn get(
        &mut self,
        label: &'static str,
        source: &[&[u8]],
        upload: impl FnOnce() -> wgpu::Buffer,
    ) -> wgpu::Buffer {
        let mut hasher = DefaultHasher::new();
        source.hash(&mut hasher);
        let hash = hasher.finish();
        if let Some(index) = self.entries.iter().position(|entry| {
            entry.label == label
                && entry.hash == hash
                && entry
                    .source
                    .iter()
                    .map(AsRef::as_ref)
                    .eq(source.iter().copied())
        }) {
            let entry = self.entries.remove(index).unwrap();
            let buffer = entry.buffer.clone();
            self.entries.push_back(entry);
            return buffer;
        }
        let buffer = upload();
        let bytes = buffer.size();
        if bytes <= Self::BUDGET {
            while self.bytes + bytes > Self::BUDGET {
                self.bytes -= self.entries.pop_front().unwrap().buffer.size();
            }
            self.bytes += bytes;
            self.entries.push_back(Entry {
                label,
                hash,
                source: source.iter().map(|part| (*part).into()).collect(),
                buffer: buffer.clone(),
            });
        }
        buffer
    }
}
