use crate::{
    Args, BM25, IO,
    page_store::{NodeLayout, get_page_path},
    bm25::{IndexHeader, PostingPath, document_norm, tf_norm},
    leaf::{
        IntegerItem, Leaf1K, Leaf4K, Leaf64, Leaf256, SizedLeaf, TermItem, UnsizedLeaf,
        read_block_item,
    },
    node::{Node4, Node16, Node48, Node256, NodeKind, NodeRef, Prefix, TermInfo},
    wal,
};
use anyhow::{Context, Result, bail};
use hyper::body::Bytes;
use smallvec::SmallVec;
use std::{
    collections::{HashMap, hash_map::Entry},
    ops::Range,
    sync::{Arc, LazyLock},
    time::{Duration, Instant},
};
use tokio::sync::Mutex;

static UPDATE_GUARD: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

#[derive(Clone, Copy)]
enum TreeKind {
    Term,
    DocLength,
    Postings(PostingPath),
}

impl TreeKind {
    fn with_suffix(self, suffix: &[u8]) -> Result<Self> {
        match self {
            Self::Postings(path) => Ok(Self::Postings(path.with_suffix(suffix)?)),
            _ => Ok(self),
        }
    }
}

struct ScoreBounds {
    docs_root: NodeRef,
    length_weight: f32,
    doc_norms: HashMap<u32, f32>,
}

impl ScoreBounds {
    fn new(bm25: &BM25) -> Result<Self> {
        Ok(Self {
            docs_root: bm25.get_root("docs")?,
            length_weight: bm25.doc_length_weight(),
            doc_norms: HashMap::new(),
        })
    }

    fn leaf_max(&mut self, bm25: &BM25, leaf: &UnsizedLeaf, path: PostingPath) -> Result<f32> {
        let mut max_tf_norm = 0.0_f32;

        for index in 0..leaf.count as usize {
            let item: IntegerItem = read_block_item(leaf, index)?;
            let doc_id = path.doc_id(leaf.suffix(item.offset, item.len as usize))?;

            let doc_norm = match self.doc_norms.entry(doc_id) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let doc_len = bm25.get_doc_length(self.docs_root, doc_id)?;
                    *entry.insert(document_norm(self.length_weight, doc_len))
                }
            };

            max_tf_norm = max_tf_norm.max(tf_norm(item.value, doc_norm));
        }

        Ok(max_tf_norm)
    }
}

struct Progress {
    step: &'static str,
    total: u32,
    completed: u32,
    observations: u32,
    started_at: Instant,
    last_report: Instant,
}

impl Progress {
    fn new(step: &'static str, total: u32) -> Self {
        let started_at = Instant::now();
        let progress = Self {
            step,
            total,
            completed: 0,
            observations: 0,
            started_at,
            last_report: started_at,
        };

        progress.log(0.0);
        progress
    }

    fn advance(&mut self) {
        self.completed += 1;
        self.observations += 1;

        if self.last_report.elapsed() >= Duration::from_secs(1) {
            self.report();
        }
    }

    fn report(&mut self) {
        if self.completed >= self.total {
            return;
        }

        let progress = self.completed as f64 / self.total as f64;

        self.log(progress);
        self.last_report = Instant::now();
    }

    fn finish(mut self) {
        self.completed = self.total;
        self.log(1.0);
    }

    fn log(&self, progress: f64) {
        let eta_secs = if progress == 1.0 {
            Some(0.0)
        } else if self.observations < 3 {
            None
        } else {
            let remaining = self.total - self.completed;
            let elapsed_seconds = self.started_at.elapsed().as_secs_f64();
            let seconds_per_item = elapsed_seconds / self.completed as f64;

            Some(remaining as f64 * seconds_per_item)
        };

        let eta = eta_secs.map(|secs| {
            let total_secs = secs.ceil() as u64;
            let hours = total_secs / 3600;
            let minutes = total_secs / 60 % 60;
            let seconds = total_secs % 60;

            if hours > 0 {
                format!("{hours}h {minutes:02}m {seconds:02}s")
            } else if minutes > 0 {
                format!("{minutes}m {seconds:02}s")
            } else {
                format!("{seconds}s")
            }
        });

        tracing::info!(
            step = %self.step,
            progress = %format_args!("{progress:.3}"),
            eta = %eta.as_deref().unwrap_or("n/a"),
            "Progress"
        );
    }
}

pub async fn update(args: &Args) -> Result<()> {
    let _guard = UPDATE_GUARD.lock().await;
    let io = Arc::new(IO::new(args));

    let next_id = wal::read_sequence(&io, &args.wal_dir, "next_id").await?;
    let mut bm25 = BM25::open(Arc::clone(&io), args, true).await?;

    let doc_count = next_id - bm25.wal_cursor;
    if doc_count == 0 {
        return Ok(());
    }

    bm25.generation += 1;

    let mut progress = Progress::new("index", doc_count);
    for wal_id in bm25.wal_cursor..next_id {
        let doc = wal::read_document(&io, &args.wal_dir, wal_id).await?;

        bm25.upsert(doc.id, &doc.text).await?;
        progress.advance();
    }
    progress.finish();

    let page_ids = compact_generation(&mut bm25)?;
    bm25.wal_cursor = next_id;
    write_generation(&bm25, &io, args, page_ids).await
}

struct CompactFrame {
    key: Option<u8>,
    node_ref: NodeRef,
    tree_kind: TreeKind,
    next_index: usize,
    children_changed: bool,
    children: SmallVec<[(NodeRef, Option<u8>); 4]>,
}

impl CompactFrame {
    fn new(node_ref: NodeRef, tree_kind: TreeKind, key: Option<u8>) -> Self {
        Self {
            key,
            node_ref,
            tree_kind,
            next_index: 0,
            children_changed: false,
            children: SmallVec::new(),
        }
    }

    fn next(&mut self, bm25: &BM25) -> Result<Option<Self>> {
        // Doc length updates are recorded in the current generation
        let is_old = self.node_ref.generation != bm25.generation;
        let is_doc_length_tree = matches!(self.tree_kind, TreeKind::DocLength);
        if is_old && is_doc_length_tree {
            return Ok(None);
        }

        let index = self.next_index;
        match self.node_ref.kind()? {
            NodeKind::Node4 | NodeKind::Node16 | NodeKind::Node48 | NodeKind::Node256 => {
                if let Some((child_ref, key, next_index)) = bm25.next_child(self.node_ref, index)? {
                    let key = key.context("branch child missing key")?;
                    let tree_kind = self.tree_kind.with_suffix(&[key])?;

                    self.next_index = next_index;
                    return Ok(Some(Self::new(child_ref, tree_kind, Some(key))));
                } else {
                    return Ok(None);
                };
            }
            NodeKind::Prefix if index == 0 => {
                let prefix: Prefix = bm25.store.get(self.node_ref)?;
                let tree_kind = self.tree_kind.with_suffix(prefix.bytes())?;

                self.next_index = 1;
                Ok(Some(Self::new(prefix.child, tree_kind, None)))
            }
            NodeKind::TermInfo if index == 0 => {
                let info: TermInfo = bm25.store.get(self.node_ref)?;
                self.next_index = 1;

                Ok(Some(Self::new(
                    info.postings,
                    TreeKind::Postings(PostingPath::default()),
                    None,
                )))
            }
            kind if kind.is_block_leaf() => match self.tree_kind {
                TreeKind::Term => bm25.with_leaf(self.node_ref, |leaf| {
                    if index >= leaf.count as usize {
                        return Ok(None);
                    }
                    let item: TermItem = read_block_item(leaf, index)?;
                    self.next_index = index + 1;
                    Ok(Some(Self::new(item.info, TreeKind::Term, None)))
                }),
                _ => Ok(None),
            },
            _ => Ok(None),
        }
    }

    fn replace_term_items(&self, leaf: &mut UnsizedLeaf) -> Result<()> {
        for (index, &(child_ref, _)) in self.children.iter().enumerate() {
            let mut item: TermItem = read_block_item(leaf, index)?;
            item.info = child_ref;

            let item_len = size_of::<TermItem>();
            let item_start = index * item_len;
            leaf.data[item_start..item_start + item_len].copy_from_slice(bytemuck::bytes_of(&item));
        }
        Ok(())
    }

    fn finish_leaf<const CAP: usize>(
        &self,
        bm25: &BM25,
        score_bounds: Option<&mut ScoreBounds>,
    ) -> Result<NodeRef>
    where
        SizedLeaf<CAP>: NodeLayout,
    {
        match self.tree_kind {
            TreeKind::Postings(path) => {
                self.finish_postings_leaf::<CAP>(bm25, path, score_bounds.unwrap())
            }
            TreeKind::Term => {
                let mut leaf = bm25.store.get::<SizedLeaf<CAP>>(self.node_ref)?;
                self.replace_term_items(&mut leaf)?;
                bm25.store.push(&leaf, bm25.generation)
            }
            TreeKind::DocLength => bm25
                .store
                .copy::<SizedLeaf<CAP>>(self.node_ref, bm25.generation),
        }
    }

    fn finish_postings_leaf<const CAP: usize>(
        &self,
        bm25: &BM25,
        path: PostingPath,
        score_bounds: &mut ScoreBounds,
    ) -> Result<NodeRef>
    where
        SizedLeaf<CAP>: NodeLayout,
    {
        let updated = bm25
            .store
            .with_ref(self.node_ref, |leaf: &SizedLeaf<CAP>| {
                let leaf_data: &UnsizedLeaf = leaf;
                let max_tf_norm = score_bounds.leaf_max(bm25, leaf_data, path)?;
                let prev_max_tf_norm = leaf_data.header::<IntegerItem>();
                let is_old = self.node_ref.generation != bm25.generation;
                let bound_unchanged = prev_max_tf_norm == max_tf_norm;

                if is_old && bound_unchanged {
                    return Ok(None);
                }

                let mut updated = *leaf;
                let leaf_data: &mut UnsizedLeaf = &mut updated;
                leaf_data.set_header::<IntegerItem>(max_tf_norm);
                Ok(Some(updated))
            })?;

        match updated {
            Some(leaf) => bm25.store.push(&leaf, bm25.generation),
            None => Ok(self.node_ref),
        }
    }

    fn finish(&self, bm25: &BM25, score_bounds: Option<&mut ScoreBounds>) -> Result<NodeRef> {
        let generation = bm25.generation;
        let is_old = self.node_ref.generation != generation;
        let node_kind = self.node_ref.kind()?;
        let is_postings_tree = matches!(self.tree_kind, TreeKind::Postings(_));
        let needs_bound_check = is_postings_tree && node_kind.is_block_leaf();

        if is_old && !self.children_changed && !needs_bound_check {
            return Ok(self.node_ref);
        }

        match node_kind {
            NodeKind::Node4 => {
                let mut node = bm25.store.get::<Node4>(self.node_ref)?;
                for (index, &(child_ref, _)) in self.children.iter().enumerate() {
                    node.children[index] = child_ref;
                }
                bm25.store.push(&node, generation)
            }
            NodeKind::Node16 => {
                let mut node = bm25.store.get::<Node16>(self.node_ref)?;
                for (index, &(child_ref, _)) in self.children.iter().enumerate() {
                    node.children[index] = child_ref;
                }
                bm25.store.push(&node, generation)
            }
            NodeKind::Node48 => {
                let mut node = bm25.store.get::<Node48>(self.node_ref)?;
                for &(child_ref, edge_key) in &self.children {
                    let key = edge_key.unwrap();
                    let slot = node.keys[key as usize];
                    node.children[slot as usize] = child_ref;
                }
                bm25.store.push(&node, generation)
            }
            NodeKind::Node256 => {
                let mut node = bm25.store.get::<Node256>(self.node_ref)?;
                for &(child_ref, key) in &self.children {
                    let key = key.unwrap();
                    node.children[key as usize] = child_ref;
                }
                bm25.store.push(&node, generation)
            }
            NodeKind::Prefix => {
                let mut prefix = bm25.store.get::<Prefix>(self.node_ref)?;
                let (child_ref, _) = self.children[0];
                prefix.child = child_ref;
                bm25.store.push(&prefix, generation)
            }
            NodeKind::TermInfo => {
                let mut info = bm25.store.get::<TermInfo>(self.node_ref)?;
                let (postings_ref, _) = self.children[0];
                info.postings = postings_ref;
                bm25.store.push(&info, generation)
            }
            NodeKind::Leaf64 => self.finish_leaf::<{ Leaf64::CAPACITY }>(bm25, score_bounds),
            NodeKind::Leaf256 => self.finish_leaf::<{ Leaf256::CAPACITY }>(bm25, score_bounds),
            NodeKind::Leaf1K => self.finish_leaf::<{ Leaf1K::CAPACITY }>(bm25, score_bounds),
            NodeKind::Leaf4K => self.finish_leaf::<{ Leaf4K::CAPACITY }>(bm25, score_bounds),
            NodeKind::Empty | NodeKind::Inline => Ok(self.node_ref),
        }
    }
}

fn compact(
    bm25: &BM25,
    root: &str,
    tree_kind: TreeKind,
    mut score_bounds: Option<&mut ScoreBounds>,
) -> Result<NodeRef> {
    let mut stack = vec![CompactFrame::new(bm25.get_root(root)?, tree_kind, None)];

    loop {
        let frame = stack.last_mut().unwrap();
        if let Some(child_frame) = frame.next(bm25)? {
            stack.push(child_frame);
            continue;
        }

        let frame = stack.pop().unwrap();
        let compacted_ref = frame.finish(bm25, score_bounds.as_deref_mut())?;

        match stack.last_mut() {
            Some(parent) => {
                parent.children_changed |= compacted_ref != frame.node_ref;
                parent.children.push((compacted_ref, frame.key));
            }
            None => return Ok(compacted_ref),
        }
    }
}

fn compact_generation(bm25: &mut BM25) -> Result<Range<u32>> {
    let mut progress = Progress::new("compact", 2);
    let first_page_id = bm25.store.get_next_page_id();
    bm25.store.clear_current();

    let text_root = compact(
        bm25,
        "text",
        TreeKind::Term,
        Some(&mut ScoreBounds::new(bm25)?),
    )?;
    bm25.set_root("text", text_root)?;
    progress.advance();

    let docs_root = compact(bm25, "docs", TreeKind::DocLength, None)?;
    bm25.set_root("docs", docs_root)?;
    progress.finish();

    let next_page_id = bm25.store.get_next_page_id();
    Ok(first_page_id..next_page_id)
}

async fn write_generation(bm25: &BM25, io: &IO, args: &Args, page_ids: Range<u32>) -> Result<()> {
    let index_dir = &args.index_dir;

    let page_count = page_ids.len() as u32;
    let mut progress = Progress::new("write", page_count);

    for page_id in page_ids {
        let page_key = (bm25.generation, page_id);
        let page = bm25.store.with_pages(|pages| pages.get(&page_key));

        let bytes = match page {
            Some(page) => Bytes::copy_from_slice(bytemuck::cast_slice(&**page)),
            None => {
                bail!("Page not found")
            }
        };

        let page_path = get_page_path(index_dir, page_key)?;
        io.write(&page_path, &bytes).await?;
        progress.advance();
    }

    let header_path = index_dir.join("header.json")?;
    let header = IndexHeader {
        generation: bm25.generation,
        wal_cursor: bm25.wal_cursor,
        doc_count: bm25.doc_count,
        token_count: bm25.token_count,
        schema: bm25.schema.clone(),
        roots: bm25.roots.clone(),
    };

    let header_bytes = serde_json::to_vec(&header)?;
    io.write_atomic(&header_path, &header_bytes).await?;

    progress.finish();

    Ok(())
}
