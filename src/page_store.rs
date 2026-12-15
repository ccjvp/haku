use super::node::{Node4, Node16, Node48, Node256, NodeKind, NodeRef, Prefix, TermInfo};
use crate::{
    args::Args,
    io::{IO, Location},
    leaf::{Leaf1K, Leaf4K, Leaf64, Leaf256},
};
use anyhow::{Result, anyhow, bail, ensure};
use bytemuck::{
    CheckedBitPattern, NoUninit,
    checked::{try_from_bytes, try_from_bytes_mut},
};
use parking_lot::Mutex;
use quick_cache::{
    Weighter,
    sync::{Cache, EntryAction, EntryResult},
};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use tokio::task::block_in_place;

pub trait NodeLayout: CheckedBitPattern + NoUninit {
    const KIND: NodeKind;
}

const PAGE_SIZE: usize = 64 * 1024;

const PAGE_SIZE_U32: u32 = PAGE_SIZE as u32;

type PageKey = (u32, u32);
pub type Page = Arc<Box<[u32]>>;
type Pages = Cache<PageKey, Page, PageWeighter>;

#[derive(Clone, Copy)]
pub struct PageWeighter {
    for_update: bool,
}

impl Weighter<PageKey, Page> for PageWeighter {
    fn weight(&self, _: &PageKey, _: &Page) -> u64 {
        1 - self.for_update as u64
    }
}

pub fn get_page_path(page_dir: &Location, (generation, page_id): PageKey) -> Result<Location> {
    Ok(page_dir
        .join(&generation.to_string())?
        .join(&page_id.to_string())?)
}

fn page_key(node_ref: NodeRef) -> PageKey {
    (node_ref.generation, node_ref.page_id)
}

type Current = BTreeMap<(u32, NodeKind), (u32, u32)>;

pub struct PageStore {
    args: Args,
    io: Arc<IO>,
    pages: Pages,
    for_update: bool,
    next_page_id: AtomicU32,
    current: Mutex<Current>,
}

impl PageStore {
    pub fn new(args: &Args, io: Arc<IO>, for_update: bool) -> Self {
        Self {
            args: args.clone(),
            io: io.clone(),
            pages: Cache::with_weighter(
                args.max_page_cache_pages,
                args.max_page_cache_pages as u64,
                PageWeighter {
                    for_update: for_update,
                },
            ),
            for_update,
            next_page_id: AtomicU32::new(0),
            current: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn with_pages<R>(&self, f: impl FnOnce(&Pages) -> R) -> R {
        f(&self.pages)
    }

    pub fn clear_current(&self) {
        self.current.lock().clear();
    }

    pub fn get_next_page_id(&self) -> u32 {
        self.next_page_id.load(Ordering::Relaxed)
    }

    pub fn make_writable(&self, node_ref: NodeRef, generation: u32) -> Result<NodeRef> {
        if node_ref.generation == generation {
            return Ok(node_ref);
        }

        match node_ref.kind()? {
            NodeKind::Node4 => self.copy::<Node4>(node_ref, generation),
            NodeKind::Node16 => self.copy::<Node16>(node_ref, generation),
            NodeKind::Node48 => self.copy::<Node48>(node_ref, generation),
            NodeKind::Node256 => self.copy::<Node256>(node_ref, generation),
            NodeKind::Leaf64 => self.copy::<Leaf64>(node_ref, generation),
            NodeKind::Leaf256 => self.copy::<Leaf256>(node_ref, generation),
            NodeKind::Leaf1K => self.copy::<Leaf1K>(node_ref, generation),
            NodeKind::Leaf4K => self.copy::<Leaf4K>(node_ref, generation),
            NodeKind::Prefix => self.copy::<Prefix>(node_ref, generation),
            NodeKind::TermInfo => self.copy::<TermInfo>(node_ref, generation),
            NodeKind::Empty | NodeKind::Inline => {
                bail!("{node_ref:?} does not point into a page")
            }
        }
    }

    pub fn copy<T: NodeLayout>(&self, node_ref: NodeRef, generation: u32) -> Result<NodeRef> {
        let node: T = self.get(node_ref)?;
        self.push(&node, generation)
    }

    pub fn push<T: NodeLayout>(&self, node: &T, generation: u32) -> Result<NodeRef> {
        ensure!(self.for_update);
        ensure!(align_of::<T>() <= align_of::<u32>());

        let data = bytemuck::bytes_of(node);
        ensure!(!data.is_empty() && data.len() <= PAGE_SIZE);

        let kind = T::KIND;
        let size = data.len() as u32;

        let mut current = self.current.lock();
        if let Some((page_id, offset)) = current.get_mut(&(generation, kind)) {
            let end = *offset + size;

            if end <= PAGE_SIZE_U32 {
                let key = (generation, *page_id);
                let slot = (*offset / size) as u16;

                return self.with_page_mut(key, |page| {
                    let bytes = bytemuck::cast_slice_mut(page);
                    bytes[*offset as usize..end as usize].copy_from_slice(data);

                    *offset = end;
                    Ok(NodeRef::new(kind, *page_id, generation, slot))
                });
            }
        }

        let page_len = PAGE_SIZE as usize / size_of::<u32>();
        let mut page = vec![0u32; page_len].into_boxed_slice();
        bytemuck::cast_slice_mut(&mut page)[..size as usize].copy_from_slice(data);

        let page_id = self.next_page_id.fetch_add(1, Ordering::Relaxed);

        current.insert((generation, kind), (page_id, size));
        self.pages.insert((generation, page_id), Arc::new(page));
        Ok(NodeRef::new(kind, page_id, generation, 0))
    }

    fn slot_range<T: NodeLayout>(&self, node_ref: NodeRef) -> Result<std::ops::Range<usize>> {
        ensure!(node_ref.is_kind(T::KIND));

        let node_size = size_of::<T>() as usize;
        let start = node_ref.slot as usize * node_size;
        let end = start + node_size;
        ensure!(end <= PAGE_SIZE as usize);

        Ok(start..end)
    }

    pub fn with_mut<T: NodeLayout, R>(
        &self,
        node_ref: NodeRef,
        f: impl FnOnce(&mut T) -> Result<R>,
    ) -> Result<R> {
        let range = self.slot_range::<T>(node_ref)?;

        self.with_page_mut(page_key(node_ref), |page| {
            let bytes = bytemuck::cast_slice_mut(page);
            let Ok(node) = try_from_bytes_mut(&mut bytes[range]) else {
                bail!("Invalid node")
            };

            f(node)
        })
    }

    pub fn get_page(&self, node_ref: NodeRef) -> Result<Page> {
        let key = page_key(node_ref);
        if let Some(page) = self.pages.get(&key) {
            return Ok(page);
        }

        let page = self.load_page(key)?;
        self.pages.insert(key, page.clone());
        Ok(page)
    }

    pub fn get<T: NodeLayout>(&self, node_ref: NodeRef) -> Result<T> {
        self.with_ref(node_ref, |node| Ok(*node))
    }

    pub fn with_ref<T: NodeLayout, R>(
        &self,
        node_ref: NodeRef,
        f: impl FnOnce(&T) -> Result<R>,
    ) -> Result<R> {
        let range = self.slot_range::<T>(node_ref)?;
        let page = self.get_page(node_ref)?;
        Self::with_ref_at(&page, range, f)
    }

    pub fn with_ref_on<T: NodeLayout, R>(
        &self,
        node_ref: NodeRef,
        page: &Page,
        f: impl FnOnce(&T) -> Result<R>,
    ) -> Result<R> {
        let range = self.slot_range::<T>(node_ref)?;
        Self::with_ref_at(page, range, f)
    }

    fn with_ref_at<T: NodeLayout, R>(
        page: &Page,
        range: std::ops::Range<usize>,
        f: impl FnOnce(&T) -> Result<R>,
    ) -> Result<R> {
        let bytes = bytemuck::cast_slice(page.as_ref().as_ref());
        let Ok(node) = try_from_bytes(&bytes[range]) else {
            bail!("Invalid node")
        };

        return f(node);
    }

    fn make_page() -> Box<[u32]> {
        vec![0u32; PAGE_SIZE / size_of::<u32>()].into_boxed_slice()
    }

    fn with_page_mut<R>(&self, key: PageKey, f: impl FnOnce(&mut [u32]) -> Result<R>) -> Result<R> {
        ensure!(self.for_update);

        let mut f = Some(f);
        let mut attempted_load = false;

        loop {
            let result = self.pages.entry(&key, None, |_, entry| {
                let Some(page) = Arc::get_mut(entry) else {
                    return EntryAction::Retain(Err(anyhow!("page {key:?} is shared")));
                };

                let f = f.take().unwrap();
                EntryAction::Retain(f(page.as_mut()))
            });

            match result {
                EntryResult::Retained(result) => return result,
                EntryResult::Vacant(guard) if !attempted_load => {
                    attempted_load = true;
                    let _ = guard.insert(self.load_page(key)?);
                }
                _ => bail!("page {key:?} not found"),
            }
        }
    }

    fn load_page(&self, key: PageKey) -> Result<Arc<Box<[u32]>>> {
        let runtime = tokio::runtime::Handle::current();
        let index_dir = self.args.index_dir.clone();
        let page_path = get_page_path(&index_dir, key)?;
        let bytes = block_in_place(|| runtime.block_on(self.io.get(&page_path)))?;

        ensure!(bytes.len() == PAGE_SIZE);

        let mut page = Self::make_page();
        bytemuck::cast_slice_mut(&mut page).copy_from_slice(&bytes);

        Ok(Arc::new(page))
    }
}
