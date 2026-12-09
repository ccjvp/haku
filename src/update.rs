use crate::{
    Args, BM25, IO,
    allocator::get_page_path,
    bm25::IndexHeader,
    leaf::{BlockLeaf, Leaf1K, Leaf4K, Leaf64, Leaf256, TermHeader, read_block_header},
    node::{Node4, Node16, Node48, Node256, NodeKind, NodeRef, Prefix, TermInfo},
    wal,
};
use anyhow::{Result, bail};
use hyper::body::Bytes;
use smallvec::SmallVec;
use std::{
    ops::Range,
    sync::{Arc, LazyLock},
    time::{Duration, Instant},
};
use tokio::sync::Mutex;

static UPDATE_GUARD: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

#[derive(Clone, Copy)]
enum LeafKind {
    Term,
    Integer,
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

        let progress = f64::from(self.completed) / f64::from(self.total);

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
    leaf_kind: LeafKind,
    next_index: usize,
    children: SmallVec<[(NodeRef, Option<u8>); 4]>,
}

impl CompactFrame {
    fn new(node_ref: NodeRef, leaf_kind: LeafKind, key: Option<u8>) -> Self {
        Self {
            key,
            node_ref,
            leaf_kind,
            next_index: 0,
            children: SmallVec::new(),
        }
    }

    fn next(&mut self, bm25: &BM25) -> Result<Option<Self>> {
        if self.node_ref.generation != bm25.generation {
            return Ok(None);
        }

        let index = self.next_index;
        let kind = self.node_ref.kind()?;

        match kind {
            NodeKind::Node4
            | NodeKind::Node16
            | NodeKind::Node48
            | NodeKind::Node256
            | NodeKind::Prefix
            | NodeKind::TermInfo => {
                let leaf_kind = match kind {
                    NodeKind::TermInfo => LeafKind::Integer,
                    _ => self.leaf_kind,
                };

                let child = bm25.next_child(self.node_ref, index)?;

                Ok(child.map(|(child_ref, key, next_index)| {
                    self.next_index = next_index;
                    Self::new(child_ref, leaf_kind, key)
                }))
            }
            NodeKind::Leaf64 | NodeKind::Leaf256 | NodeKind::Leaf1K | NodeKind::Leaf4K => {
                match self.leaf_kind {
                    LeafKind::Integer => Ok(None),
                    LeafKind::Term => bm25.with_leaf(self.node_ref, |leaf| {
                        if index >= leaf.count as usize {
                            return Ok(None);
                        }

                        let header: TermHeader = read_block_header(leaf, index)?;
                        self.next_index = index + 1;
                        Ok(Some(Self::new(header.info, LeafKind::Term, None)))
                    }),
                }
            }
            NodeKind::Empty | NodeKind::Inline => Ok(None),
        }
    }

    fn replace_term_headers(&self, leaf: &mut BlockLeaf<[u8]>) -> Result<()> {
        for (index, &(child_ref, _)) in self.children.iter().enumerate() {
            let mut header: TermHeader = read_block_header(leaf, index)?;
            header.info = child_ref;

            let header_len = size_of::<TermHeader>();
            let header_start = index * header_len;
            leaf.data[header_start..header_start + header_len]
                .copy_from_slice(bytemuck::bytes_of(&header));
        }
        Ok(())
    }

    fn finish_leaf(&self, bm25: &BM25, kind: NodeKind) -> Result<NodeRef> {
        let generation = bm25.generation;

        match self.leaf_kind {
            LeafKind::Integer => match kind {
                NodeKind::Leaf64 => bm25.arena.copy::<Leaf64>(self.node_ref, generation),
                NodeKind::Leaf256 => bm25.arena.copy::<Leaf256>(self.node_ref, generation),
                NodeKind::Leaf1K => bm25.arena.copy::<Leaf1K>(self.node_ref, generation),
                NodeKind::Leaf4K => bm25.arena.copy::<Leaf4K>(self.node_ref, generation),
                _ => unreachable!(),
            },
            LeafKind::Term => match kind {
                NodeKind::Leaf64 => {
                    let mut l64 = bm25.arena.get::<Leaf64>(self.node_ref)?;
                    self.replace_term_headers(&mut l64)?;
                    bm25.arena.push(&l64, bm25.generation)
                }
                NodeKind::Leaf256 => {
                    let mut l256 = bm25.arena.get::<Leaf256>(self.node_ref)?;
                    self.replace_term_headers(&mut l256)?;
                    bm25.arena.push(&l256, bm25.generation)
                }
                NodeKind::Leaf1K => {
                    let mut l1k = bm25.arena.get::<Leaf1K>(self.node_ref)?;
                    self.replace_term_headers(&mut l1k)?;
                    bm25.arena.push(&l1k, bm25.generation)
                }
                NodeKind::Leaf4K => {
                    let mut l4k = bm25.arena.get::<Leaf4K>(self.node_ref)?;
                    self.replace_term_headers(&mut l4k)?;
                    bm25.arena.push(&l4k, bm25.generation)
                }
                _ => unreachable!(),
            },
        }
    }

    fn finish(&self, bm25: &BM25) -> Result<NodeRef> {
        let generation = bm25.generation;
        if self.node_ref.generation != generation {
            return Ok(self.node_ref);
        }

        let kind = self.node_ref.kind()?;
        match kind {
            NodeKind::Node4 => {
                let mut node = bm25.arena.get::<Node4>(self.node_ref)?;
                for (index, &(child_ref, _)) in self.children.iter().enumerate() {
                    node.children[index] = child_ref;
                }
                bm25.arena.push(&node, generation)
            }
            NodeKind::Node16 => {
                let mut node = bm25.arena.get::<Node16>(self.node_ref)?;
                for (index, &(child_ref, _)) in self.children.iter().enumerate() {
                    node.children[index] = child_ref;
                }
                bm25.arena.push(&node, generation)
            }
            NodeKind::Node48 => {
                let mut node = bm25.arena.get::<Node48>(self.node_ref)?;
                for &(child_ref, edge_key) in &self.children {
                    let key = edge_key.unwrap();
                    let slot = node.keys[key as usize];
                    node.children[slot as usize] = child_ref;
                }
                bm25.arena.push(&node, generation)
            }
            NodeKind::Node256 => {
                let mut node = bm25.arena.get::<Node256>(self.node_ref)?;
                for &(child_ref, key) in &self.children {
                    let key = key.unwrap();
                    node.children[key as usize] = child_ref;
                }
                bm25.arena.push(&node, generation)
            }
            NodeKind::Prefix => {
                let mut prefix = bm25.arena.get::<Prefix>(self.node_ref)?;
                let (child_ref, _) = self.children[0];
                prefix.child = child_ref;
                bm25.arena.push(&prefix, generation)
            }
            NodeKind::TermInfo => {
                let mut info = bm25.arena.get::<TermInfo>(self.node_ref)?;
                let (postings_ref, _) = self.children[0];
                info.postings = postings_ref;
                bm25.arena.push(&info, generation)
            }
            NodeKind::Leaf64 | NodeKind::Leaf256 | NodeKind::Leaf1K | NodeKind::Leaf4K => {
                self.finish_leaf(bm25, kind)
            }
            NodeKind::Empty | NodeKind::Inline => Ok(self.node_ref),
        }
    }
}

fn compact(bm25: &BM25, root: &str, leaf_kind: LeafKind) -> Result<NodeRef> {
    let mut stack = vec![CompactFrame::new(bm25.get_root(root)?, leaf_kind, None)];

    loop {
        let frame = stack.last_mut().unwrap();
        if let Some(child_frame) = frame.next(bm25)? {
            stack.push(child_frame);
            continue;
        }

        let frame = stack.pop().unwrap();
        let compacted_ref = frame.finish(bm25)?;

        match stack.last_mut() {
            Some(parent) => {
                let child = (compacted_ref, frame.key);
                parent.children.push(child)
            }
            None => return Ok(compacted_ref),
        }
    }
}

fn compact_generation(bm25: &mut BM25) -> Result<Range<u32>> {
    let mut progress = Progress::new("compact", 2);
    let first_page_id = bm25.arena.get_next_page_id();
    bm25.arena.clear_current();

    let text_root = compact(bm25, "text", LeafKind::Term)?;
    bm25.set_root("text", text_root)?;
    progress.advance();

    let docs_root = compact(bm25, "docs", LeafKind::Integer)?;
    bm25.set_root("docs", docs_root)?;
    progress.finish();

    let next_page_id = bm25.arena.get_next_page_id();
    Ok(first_page_id..next_page_id)
}

async fn write_generation(bm25: &BM25, io: &IO, args: &Args, page_ids: Range<u32>) -> Result<()> {
    let index_dir = &args.index_dir;

    let page_count = page_ids.len() as u32;
    let mut progress = Progress::new("write", page_count);

    for page_id in page_ids {
        let page_key = (bm25.generation, page_id);
        let page = bm25.arena.with_pages(|pages| pages.get(&page_key));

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
