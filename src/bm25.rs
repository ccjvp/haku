use crate::{
    allocator::*, args::Args, io::IO, leaf::*, minheap::MinHeap, node::*, tokenizer::tokenize,
};
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use smallvec::{SmallVec, smallvec};
use std::{cmp::Ordering, collections::BTreeMap, sync::Arc, time::Instant};

const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;

//Terms are UTF-8 words which never contain a NUL byte
const TERM_SENTINEL: u8 = 0;

fn common_len(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Roots {
    // TODO: Compare with hash map
    fields: BTreeMap<String, NodeRef>,
}

impl Roots {
    fn new(schema: Schema) -> Self {
        let fields: BTreeMap<_, _> = schema
            .fields
            .iter()
            .map(|f| (f.name.clone(), NodeRef::default()))
            .collect();

        Roots { fields }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum FieldKind {
    String,
    Float,
    Bool,
    Int,
}

#[derive(Clone, Copy)]
enum FieldValue {
    Int(u32),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Field {
    #[serde(rename = "type")]
    kind: FieldKind,
    name: String,
}

impl Field {
    fn new(kind: FieldKind, name: &str) -> Self {
        Self {
            kind,
            name: name.to_string(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Schema {
    fields: Vec<Field>,
}

impl Schema {
    fn new(fields: &[Field]) -> Self {
        Self {
            fields: fields.to_vec(),
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct IndexHeader {
    pub generation: u32,
    pub wal_cursor: u32,
    pub doc_count: u32,
    pub token_count: u32,
    pub schema: Schema,
    pub roots: Roots,
}

impl IndexHeader {
    fn new() -> Self {
        let schema = Schema::new(&[
            Field::new(FieldKind::String, "text"),
            Field::new(FieldKind::Int, "docs"),
        ]);
        Self {
            generation: 0,
            wal_cursor: 0,
            doc_count: 0,
            token_count: 0,
            schema: schema.clone(),
            roots: Roots::new(schema),
        }
    }
}

#[derive(Clone, Copy, Serialize)]
pub struct ScoredDoc {
    doc_id: u32,
    score: f32,
}

impl ScoredDoc {
    fn new(doc_id: u32, score: f32) -> Self {
        Self { doc_id, score }
    }
}

impl Ord for ScoredDoc {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score.total_cmp(&other.score)
    }
}

impl PartialOrd for ScoredDoc {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for ScoredDoc {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for ScoredDoc {}

#[derive(Clone, Copy)]
struct Posting {
    pub doc_id: u32,
    pub tf: u32,
}

impl Posting {
    fn new(doc_id: u32, tf: u32) -> Self {
        Self { doc_id, tf }
    }
}

struct TokenStackFrame {
    node_ref: NodeRef,
    depth: usize,
    next_index: usize,
    path: [u8; 4],
}

struct TokenStack {
    data: SmallVec<[TokenStackFrame; 8]>,
}

impl TokenStack {
    fn new(node_ref: NodeRef) -> Self {
        Self {
            data: smallvec![TokenStackFrame {
                node_ref,
                depth: 0,
                next_index: 0,
                path: [0; 4],
            }],
        }
    }

    fn pop(&mut self) -> Option<TokenStackFrame> {
        self.data.pop()
    }

    fn push(&mut self, frame: TokenStackFrame) {
        self.data.push(frame);
    }
}

struct TokenCursor<'a> {
    bm25: &'a BM25,
    info: TermInfo,
    pub current: Option<Posting>,
    leaf: Option<(NodeRef, Page)>,
    stack: TokenStack,
    ceiling: f32,
}

impl<'a> TokenCursor<'a> {
    fn new(info: TermInfo, bm25: &'a BM25) -> Result<Self> {
        let stack = TokenStack::new(info.postings);
        let current = None;
        let ceiling = bm25.idf(info.doc_count) * (BM25_K1 + 1.0);

        let mut cursor = Self {
            bm25,
            info,
            current,
            leaf: None,
            stack,
            ceiling,
        };

        cursor.advance()?;
        Ok(cursor)
    }

    fn score(&self, tf: u32, doc_norm: f32) -> f32 {
        let tf = tf as f32;
        self.ceiling * (tf / (tf + doc_norm))
    }

    fn next(&mut self, target: Option<[u8; 4]>) -> Result<Option<Posting>> {
        while let Some(mut frame) = self.stack.pop() {
            // Skips subtrees but the returned posting can still be smaller than `target`
            if let Some(target) = target {
                if frame.path[..frame.depth] < target[..frame.depth] {
                    if let Some((leaf_ref, _)) = self.leaf {
                        if leaf_ref == frame.node_ref {
                            self.leaf = None;
                        }
                    }
                    continue;
                }
            }

            match frame.node_ref.kind()? {
                NodeKind::Inline => {
                    ensure!(frame.depth == 0);

                    let doc_id = frame.node_ref.get_inline();
                    let posting = doc_id.map(|doc_id| Posting::new(doc_id, self.info.total_freq));

                    return Ok(posting);
                }
                NodeKind::Prefix => {
                    let prefix: Prefix = self.bm25.arena.get(frame.node_ref)?;
                    let child_depth = frame.depth + prefix.len as usize;
                    frame.path[frame.depth..child_depth].copy_from_slice(prefix.bytes());

                    self.stack.push(TokenStackFrame {
                        node_ref: prefix.child,
                        depth: child_depth,
                        next_index: 0,
                        path: frame.path,
                    });
                }
                NodeKind::Node256 | NodeKind::Node48 | NodeKind::Node16 | NodeKind::Node4 => {
                    if let Some((child_ref, key, next_index)) =
                        self.bm25.next_child(frame.node_ref, frame.next_index)?
                    {
                        let mut child_path = frame.path;
                        let key = key.ok_or_else(|| anyhow::anyhow!("branch child missing key"))?;
                        child_path[frame.depth] = key;
                        let child_depth = frame.depth + 1;

                        frame.next_index = next_index;
                        self.stack.push(frame);
                        self.stack.push(TokenStackFrame {
                            node_ref: child_ref,
                            depth: child_depth,
                            next_index: 0,
                            path: child_path,
                        });
                    }
                }
                NodeKind::Leaf4K | NodeKind::Leaf1K | NodeKind::Leaf256 | NodeKind::Leaf64 => {
                    let cached_ref = self.leaf.as_ref().map(|(leaf_ref, _)| *leaf_ref);
                    if cached_ref != Some(frame.node_ref) {
                        let page = self.bm25.arena.get_page(frame.node_ref)?;
                        self.leaf = Some((frame.node_ref, page));
                    }

                    let (leaf_ref, page) = self.leaf.as_ref().unwrap();
                    let read_next = |leaf: &BlockLeaf<[u8]>| -> Result<_> {
                        let count = usize::from(leaf.count);
                        let mut index = frame.next_index;

                        // Find the next suffix >= target_suffix.
                        if let Some(target) = target {
                            if frame.path[..frame.depth] == target[..frame.depth] {
                                let target_suffix = &target[frame.depth..];
                                let mut end = count;

                                while index < end {
                                    let mid = index + (end - index) / 2;
                                    let header: IntegerItem = read_block_header(leaf, mid)?;
                                    let suffix = leaf.suffix(header.offset, header.len as usize);

                                    if suffix < target_suffix {
                                        index = mid + 1;
                                    } else {
                                        end = mid;
                                    }
                                }
                            }
                        }

                        if index >= count {
                            return Ok(None);
                        }

                        let header: IntegerItem = read_block_header(leaf, index)?;
                        let suffix = leaf.suffix(header.offset, usize::from(header.len));

                        let mut bytes = frame.path;
                        ensure!(frame.depth + suffix.len() == bytes.len());
                        bytes[frame.depth..].copy_from_slice(suffix);

                        let doc_id = u32::from_be_bytes(bytes);
                        let posting = Posting::new(doc_id, header.value);
                        Ok(Some((posting, index + 1, count)))
                    };

                    let entry = self.bm25.with_leaf_on(*leaf_ref, page, read_next)?;
                    if let Some((posting, next_index, leaf_count)) = entry {
                        frame.next_index = next_index;

                        if frame.next_index < leaf_count {
                            self.stack.push(frame);
                        } else {
                            self.leaf = None;
                        }

                        return Ok(Some(posting));
                    }
                    self.leaf = None;
                }
                NodeKind::Empty => {}
                NodeKind::TermInfo => bail!("term info in postings tree"),
            }
        }

        Ok(None)
    }

    fn seek(&mut self, doc_id: u32) -> Result<()> {
        let target = doc_id.to_be_bytes();

        while let Some(posting) = self.current {
            if posting.doc_id >= doc_id {
                break;
            }

            self.current = self.next(Some(target))?;
        }

        Ok(())
    }

    fn advance(&mut self) -> Result<()> {
        self.current = self.next(None)?;
        Ok(())
    }
}

pub struct BM25 {
    pub generation: u32,
    pub wal_cursor: u32,
    pub doc_count: u32,
    pub token_count: u32,
    pub schema: Schema,
    pub roots: Roots,
    pub arena: PageArena,
}

impl BM25 {
    pub async fn open(io: Arc<IO>, args: &Args, for_update: bool) -> Result<Self> {
        args.create_dirs().await?;

        let header_path = args.index_dir.join("header.json")?;
        let header: IndexHeader = match io.get_uncached(&header_path).await {
            Ok(bytes) => serde_json::from_slice(&bytes)?,
            // TODO: Only create a new one when not found?
            Err(_) => IndexHeader::new(),
        };

        let bm25 = Self {
            generation: header.generation,
            wal_cursor: header.wal_cursor,
            doc_count: header.doc_count,
            token_count: header.token_count,
            schema: header.schema,
            roots: header.roots,
            arena: PageArena::new(args, io.clone(), for_update),
        };

        Ok(bm25)
    }

    pub fn next_child(
        &self,
        node_ref: NodeRef,
        index: usize,
    ) -> Result<Option<(NodeRef, Option<u8>, usize)>> {
        let next_child = match node_ref.kind()? {
            NodeKind::Node4 => self.arena.with_ref(node_ref, |node: &Node4| {
                if index >= node.count as usize {
                    return Ok(None);
                }

                Ok(Some((
                    node.children[index],
                    Some(node.keys[index]),
                    index + 1,
                )))
            })?,
            NodeKind::Node16 => self.arena.with_ref(node_ref, |node: &Node16| {
                if index >= node.count as usize {
                    return Ok(None);
                }

                Ok(Some((
                    node.children[index],
                    Some(node.keys[index]),
                    index + 1,
                )))
            })?,
            NodeKind::Node48 => self.arena.with_ref(node_ref, |node: &Node48| {
                for key in index..node.keys.len() {
                    let child_index = node.keys[key];
                    if child_index == u8::MAX {
                        continue;
                    }

                    let child_ref = node.children[child_index as usize];
                    return Ok(Some((child_ref, Some(key as u8), key + 1)));
                }

                Ok(None)
            })?,
            NodeKind::Node256 => self.arena.with_ref(node_ref, |node: &Node256| {
                for key in index..node.children.len() {
                    let child_ref = node.children[key];
                    if child_ref.is_kind(NodeKind::Empty) {
                        continue;
                    }

                    return Ok(Some((child_ref, Some(key as u8), key + 1)));
                }

                Ok(None)
            })?,
            NodeKind::Prefix if index == 0 => {
                self.arena.with_ref(node_ref, |prefix: &Prefix| {
                    Ok(Some((prefix.child, None, 1)))
                })?
            }
            NodeKind::TermInfo if index == 0 => {
                self.arena.with_ref(node_ref, |info: &TermInfo| {
                    Ok(Some((info.postings, None, 1)))
                })?
            }
            NodeKind::Prefix | NodeKind::TermInfo => None,
            _ => unreachable!(),
        };

        Ok(next_child)
    }

    fn child_for(&self, edge: Edge) -> anyhow::Result<Option<NodeRef>> {
        let Edge { node_ref, key } = edge;

        match node_ref.kind()? {
            NodeKind::Node4 => self
                .arena
                .with_ref(node_ref, |node: &Node4| Ok(node.child_for(key))),
            NodeKind::Node16 => self
                .arena
                .with_ref(node_ref, |node: &Node16| Ok(node.child_for(key))),
            NodeKind::Node48 => self
                .arena
                .with_ref(node_ref, |node: &Node48| Ok(node.child_for(key))),
            NodeKind::Node256 => self
                .arena
                .with_ref(node_ref, |node: &Node256| Ok(node.child_for(key))),
            _ => unreachable!(),
        }
    }

    fn update_node(&self, edge: Edge, child_ref: NodeRef) -> anyhow::Result<()> {
        let Edge { node_ref, key } = edge;

        match node_ref.kind()? {
            NodeKind::Node4 => self.arena.with_mut(node_ref, |node: &mut Node4| {
                node.insert_child(key, child_ref)
            }),
            NodeKind::Node16 => self.arena.with_mut(node_ref, |node: &mut Node16| {
                node.insert_child(key, child_ref)
            }),
            NodeKind::Node48 => self.arena.with_mut(node_ref, |node: &mut Node48| {
                node.insert_child(key, child_ref)
            }),
            NodeKind::Node256 => self.arena.with_mut(node_ref, |node: &mut Node256| {
                node.insert_child(key, child_ref)
            }),
            _ => unreachable!(),
        }
    }

    fn insert_node(&self, edge: Edge, node_ref: NodeRef) -> anyhow::Result<()> {
        let Edge {
            node_ref: parent_ref,
            key,
        } = edge;

        match parent_ref.kind()? {
            NodeKind::Node4 => self.arena.with_mut(parent_ref, |node: &mut Node4| {
                for i in 0..node.count as usize {
                    if node.keys[i] == key {
                        node.children[i] = node_ref;
                        return Ok(());
                    }
                }
                unreachable!()
            }),
            NodeKind::Node16 => self.arena.with_mut(parent_ref, |node: &mut Node16| {
                for i in 0..node.count as usize {
                    if node.keys[i] == key {
                        node.children[i] = node_ref;
                        return Ok(());
                    }
                }

                unreachable!()
            }),
            NodeKind::Node48 => self.arena.with_mut(parent_ref, |node: &mut Node48| {
                let key_index = node.keys[key as usize];

                ensure!(key_index != u8::MAX);

                node.children[key_index as usize] = node_ref;
                Ok(())
            }),
            NodeKind::Node256 => self.arena.with_mut(parent_ref, |node: &mut Node256| {
                let slot = key as usize;

                ensure!(!node.children[slot].is_kind(NodeKind::Empty));

                node.children[slot] = node_ref;
                Ok(())
            }),
            _ => unreachable!(),
        }
    }

    fn is_full(&self, node_ref: NodeRef) -> anyhow::Result<bool> {
        match node_ref.kind()? {
            NodeKind::Node4 => self.arena.with_ref(node_ref, |node: &Node4| {
                Ok(node.count as usize == node.children.len())
            }),
            NodeKind::Node16 => self.arena.with_ref(node_ref, |node: &Node16| {
                Ok(node.count as usize == node.children.len())
            }),
            NodeKind::Node48 => self.arena.with_ref(node_ref, |node: &Node48| {
                Ok(node.count as usize == node.children.len())
            }),
            NodeKind::Node256 => self.arena.with_ref(node_ref, |node: &Node256| {
                Ok(node.count as usize == node.children.len())
            }),
            _ => unreachable!(),
        }
    }

    fn insert_child(&self, mut edge: Edge, child_ref: NodeRef) -> anyhow::Result<NodeRef> {
        anyhow::ensure!(self.child_for(edge)?.is_none());

        if self.is_full(edge.node_ref)? {
            edge.node_ref = self.grow_node(edge.node_ref)?;
        }

        self.update_node(edge, child_ref)?;
        Ok(edge.node_ref)
    }

    fn grow_node(&self, node_ref: NodeRef) -> Result<NodeRef> {
        let grown_ref = match node_ref.kind()? {
            NodeKind::Node4 => {
                let n16 = self
                    .arena
                    .with_ref(node_ref, |node| Ok(Node16::from_node4(node)))?;

                self.arena.push(&n16, self.generation)?
            }
            NodeKind::Node16 => {
                let n48 = self
                    .arena
                    .with_ref(node_ref, |node| Ok(Node48::from_node16(node)))?;

                self.arena.push(&n48, self.generation)?
            }
            NodeKind::Node48 => {
                let n256 = self
                    .arena
                    .with_ref(node_ref, |node| Ok(Node256::from_node48(node)))?;

                self.arena.push(&n256, self.generation)?
            }
            _ => unreachable!(),
        };

        Ok(grown_ref)
    }

    fn grow_leaf<H: BlockHeader>(&self, leaf_ref: NodeRef) -> Result<NodeRef> {
        match leaf_ref.kind()? {
            NodeKind::Leaf64 => {
                let l256 = self
                    .arena
                    .with_ref(leaf_ref, |leaf: &Leaf64| Leaf256::grow_from::<H, _>(leaf))?;

                self.arena.push(&l256, self.generation)
            }
            NodeKind::Leaf256 => {
                let l1k = self
                    .arena
                    .with_ref(leaf_ref, |leaf: &Leaf256| Leaf1K::grow_from::<H, _>(leaf))?;

                self.arena.push(&l1k, self.generation)
            }
            NodeKind::Leaf1K => {
                let l4k = self
                    .arena
                    .with_ref(leaf_ref, |leaf: &Leaf1K| Leaf4K::grow_from::<H, _>(leaf))?;

                self.arena.push(&l4k, self.generation)
            }
            NodeKind::Leaf4K => self.split_leaf::<H>(leaf_ref),
            _ => unreachable!(),
        }
    }

    pub fn with_leaf<R>(
        &self,
        node_ref: NodeRef,
        f: impl FnOnce(&UnsizedLeaf) -> Result<R>,
    ) -> Result<R> {
        let page = self.arena.get_page(node_ref)?;
        self.with_leaf_on(node_ref, &page, f)
    }

    fn with_leaf_on<R>(
        &self,
        node_ref: NodeRef,
        page: &Page,
        f: impl FnOnce(&UnsizedLeaf) -> Result<R>,
    ) -> Result<R> {
        match node_ref.kind()? {
            NodeKind::Leaf64 => self
                .arena
                .with_ref_on(node_ref, page, |leaf: &Leaf64| f(leaf)),
            NodeKind::Leaf256 => self
                .arena
                .with_ref_on(node_ref, page, |leaf: &Leaf256| f(leaf)),
            NodeKind::Leaf1K => self
                .arena
                .with_ref_on(node_ref, page, |leaf: &Leaf1K| f(leaf)),
            NodeKind::Leaf4K => self
                .arena
                .with_ref_on(node_ref, page, |leaf: &Leaf4K| f(leaf)),
            _ => unreachable!(),
        }
    }

    pub fn with_leaf_mut<R>(
        &self,
        node_ref: NodeRef,
        f: impl FnOnce(&mut UnsizedLeaf) -> Result<R>,
    ) -> Result<R> {
        match node_ref.kind()? {
            NodeKind::Leaf64 => self.arena.with_mut(node_ref, |leaf: &mut Leaf64| f(leaf)),
            NodeKind::Leaf256 => self.arena.with_mut(node_ref, |leaf: &mut Leaf256| f(leaf)),
            NodeKind::Leaf1K => self.arena.with_mut(node_ref, |leaf: &mut Leaf1K| f(leaf)),
            NodeKind::Leaf4K => self.arena.with_mut(node_ref, |leaf: &mut Leaf4K| f(leaf)),
            _ => unreachable!(),
        }
    }

    fn branch_from_blocks(&self, children: SmallVec<[(u8, NodeRef); 4]>) -> Result<NodeRef> {
        debug_assert!(children.is_sorted_by_key(|&(key, _)| key));
        let count = children.len();

        // A single partition is a prefix
        if count == 1 {
            let (key, child_ref) = children[0];
            return self.make_prefix(&[key], child_ref);
        }

        match count {
            0..=4 => {
                let mut keys = [0; 4];
                let mut child_slots = [NodeRef::default(); 4];

                for (index, (key, child_ref)) in children.into_iter().enumerate() {
                    keys[index] = key;
                    child_slots[index] = child_ref;
                }

                let n4 = Node4::new(count as u32, keys, child_slots);
                self.arena.push(&n4, self.generation)
            }
            5..=16 => {
                let mut keys = [0; 16];
                let mut child_slots = [NodeRef::default(); 16];

                for (index, (key, child_ref)) in children.into_iter().enumerate() {
                    keys[index] = key;
                    child_slots[index] = child_ref;
                }

                let n16 = Node16::new(count as u32, keys, child_slots);
                self.arena.push(&n16, self.generation)
            }
            17..=48 => {
                let mut keys = [u8::MAX; 256];
                let mut child_slots = [NodeRef::default(); 48];

                for (index, (key, child_ref)) in children.into_iter().enumerate() {
                    keys[key as usize] = index as u8;
                    child_slots[index] = child_ref;
                }

                let n48 = Node48::new(count as u32, keys, child_slots);
                self.arena.push(&n48, self.generation)
            }
            49..=256 => {
                let mut child_slots = [NodeRef::default(); 256];

                for (key, child_ref) in children {
                    child_slots[key as usize] = child_ref;
                }

                let n256 = Node256::new(count as u32, child_slots);
                self.arena.push(&n256, self.generation)
            }
            _ => unreachable!(),
        }
    }

    // Build a prefix chain above `child`
    fn make_prefix(&self, bytes: &[u8], child: NodeRef) -> Result<NodeRef> {
        let mut next = child;
        for chunk in bytes.rchunks(Prefix::CAP) {
            let prefix = Prefix::new(chunk, next);
            next = self.arena.push(&prefix, self.generation)?;
        }

        Ok(next)
    }

    fn make_writable(&self, node_ref: NodeRef) -> Result<NodeRef> {
        self.arena.make_writable(node_ref, self.generation)
    }

    fn replace_child(&self, parent: Parent, child_ref: NodeRef) -> Result<()> {
        match parent {
            Parent::Inner(edge) => self.insert_node(edge, child_ref),
            Parent::Prefix(prefix_ref) => self.arena.with_mut(prefix_ref, |prefix: &mut Prefix| {
                prefix.child = child_ref;
                Ok(())
            }),
        }
    }

    fn attach(&self, parent: Option<Parent>, child_ref: NodeRef) -> Result<Option<NodeRef>> {
        match parent {
            None => return Ok(Some(child_ref)),
            Some(Parent::Prefix(prefix_ref)) if child_ref.is_kind(NodeKind::Prefix) => {
                let child: Prefix = self.arena.get(child_ref)?;

                // Merge consecutive prefixes if possible
                self.arena.with_mut(prefix_ref, |parent: &mut Prefix| {
                    let len = parent.len as usize;
                    let total = len + child.len as usize;

                    if total <= Prefix::CAP {
                        parent.data[len..total].copy_from_slice(child.bytes());
                        parent.len = total as u8;
                        parent.child = child.child;
                    } else {
                        parent.child = child_ref;
                    }
                    Ok(())
                })?;
            }
            Some(parent) => self.replace_child(parent, child_ref)?,
        }
        Ok(None)
    }

    fn split_prefix(
        &self,
        prefix_ref: NodeRef,
        new_byte: u8,
        shared_len: usize,
    ) -> Result<NodeRef> {
        let prefix: Prefix = self.arena.get(prefix_ref)?;
        let bytes = prefix.bytes();

        let old_byte = bytes[shared_len];
        let old_tail = self.make_prefix(&bytes[shared_len + 1..], prefix.child)?;

        let mut branch = self.arena.push(&Node4::default(), self.generation)?;
        branch = self.insert_child(Edge::new(branch, old_byte), old_tail)?;

        let new_leaf = self.arena.push(&Leaf64::default(), self.generation)?;

        branch = self.insert_child(Edge::new(branch, new_byte), new_leaf)?;

        self.make_prefix(&bytes[..shared_len], branch)
    }

    async fn update_term_info(
        &self,
        leaf_ref: NodeRef,
        suffix: &[u8],
        doc_id: u32,
        freq: u32,
    ) -> Result<bool> {
        ensure!(suffix.len() <= u8::MAX as usize);

        let (existing_term, insert_at) = {
            match leaf_ref.kind()? {
                NodeKind::Leaf64 => self
                    .arena
                    .with_ref(leaf_ref, |leaf: &Leaf64| self.find_term(leaf, suffix))?,
                NodeKind::Leaf256 => self
                    .arena
                    .with_ref(leaf_ref, |leaf: &Leaf256| self.find_term(leaf, suffix))?,
                NodeKind::Leaf1K => self
                    .arena
                    .with_ref(leaf_ref, |leaf: &Leaf1K| self.find_term(leaf, suffix))?,
                NodeKind::Leaf4K => self
                    .arena
                    .with_ref(leaf_ref, |leaf: &Leaf4K| self.find_term(leaf, suffix))?,
                _ => unreachable!(),
            }
        };

        let info_ref = match existing_term {
            Some((_, header)) => {
                let info_ref = self.make_writable(header.info)?;
                ensure!(self.set_block_value::<TermItem>(leaf_ref, suffix, info_ref)?);
                info_ref
            }
            None => match self.insert_term(leaf_ref, suffix, insert_at)? {
                Some(info_ref) => info_ref,
                None => return Ok(false),
            },
        };

        let info: TermInfo = self.arena.get(info_ref)?;
        let postings = self.update_postings(info, doc_id, freq).await?;

        self.arena.with_mut(info_ref, |term_info: &mut TermInfo| {
            *term_info = TermInfo {
                doc_count: info.doc_count + 1,
                total_freq: info.total_freq + freq,
                max_tf: info.max_tf.max(freq),
                postings,
            };
            Ok(())
        })?;

        Ok(true)
    }

    fn find_term(
        &self,
        leaf: &UnsizedLeaf,
        lookup: &[u8],
    ) -> Result<(Option<(usize, TermItem)>, usize)> {
        let mut insert_at = leaf.count as usize;

        for index in 0..leaf.count as usize {
            let header: TermItem = read_block_header(leaf, index)?;
            let suffix = leaf.suffix(header.offset, header.len as usize);

            match lookup.cmp(suffix) {
                Ordering::Equal => return Ok((Some((index, header)), insert_at)),
                Ordering::Less => {
                    insert_at = index;
                    break;
                }
                Ordering::Greater => {}
            }
        }

        Ok((None, insert_at))
    }

    // Returns the new term's info ref, or `None` when the leaf is full.
    fn insert_term(
        &self,
        leaf_ref: NodeRef,
        suffix: &[u8],
        insert_at: usize,
    ) -> Result<Option<NodeRef>> {
        let header_len = size_of::<TermItem>();

        let Some((count, suffix_start, suffix_end)) = self.with_leaf(leaf_ref, |leaf| {
            let count = leaf.count as usize;
            if leaf.count == u16::MAX {
                return Ok(None);
            }

            let suffix_end = leaf.suffix_start as usize;
            let headers_end = (count + 1) * header_len;
            if headers_end + suffix.len() > suffix_end {
                return Ok(None);
            }

            Ok(Some((count, suffix_end - suffix.len(), suffix_end)))
        })?
        else {
            return Ok(None);
        };

        let info = self.arena.push(&TermInfo::default(), self.generation)?;
        let header = TermItem::new(info, suffix_start as u16, suffix.len() as u16);

        self.with_leaf_mut(leaf_ref, |leaf| {
            leaf.data[suffix_start..suffix_end].copy_from_slice(suffix);
            leaf.suffix_start = suffix_start as u16;

            let header_start = insert_at * header_len;
            let header_end = header_start + header_len;
            let header_shift_end = count * header_len;
            let headers_to_shift = header_start..header_shift_end;
            leaf.data.copy_within(headers_to_shift, header_end);
            leaf.data[header_start..header_end].copy_from_slice(bytemuck::bytes_of(&header));
            leaf.count += 1;
            Ok(())
        })?;

        Ok(Some(info))
    }

    fn leaf_or_create(
        &self,
        root: NodeRef,
        bytes: &[u8],
    ) -> Result<(NodeRef, Option<Parent>, NodeRef, usize)> {
        ensure!(
            !root.is_kind(NodeKind::Inline),
            "cannot walk an inline node"
        );

        let mut root = root;
        root = if root.is_kind(NodeKind::Empty) {
            self.arena.push(&Leaf256::default(), self.generation)?
        } else {
            self.make_writable(root)?
        };

        // A prefix split rewrites the path above the leaf, so restart the walk
        // from the root rather than reconcile a half-consumed key in place.
        'restart: loop {
            let mut node_ref = root;
            let mut parent = None;
            let mut byte_pos = 0;

            loop {
                match node_ref.kind()? {
                    NodeKind::Leaf4K | NodeKind::Leaf1K | NodeKind::Leaf256 | NodeKind::Leaf64 => {
                        return Ok((root, parent, node_ref, byte_pos));
                    }
                    NodeKind::Prefix => {
                        let prefix: Prefix = self.arena.get(node_ref)?;
                        let rest = &bytes[byte_pos..];
                        let shared = common_len(prefix.bytes(), rest);

                        if shared == prefix.len as usize {
                            let next_parent = Parent::Prefix(node_ref);
                            node_ref = self.make_writable(prefix.child)?;
                            self.replace_child(next_parent, node_ref)?;

                            parent = Some(next_parent);
                            byte_pos += shared;
                        } else {
                            let replacement = self.split_prefix(node_ref, rest[shared], shared)?;
                            root = self.attach(parent, replacement)?.unwrap_or(root);

                            continue 'restart;
                        }
                    }
                    NodeKind::Node4 | NodeKind::Node16 | NodeKind::Node48 | NodeKind::Node256 => {
                        let key = bytes[byte_pos];

                        let (updated_ref, child_ref, _) =
                            self.child_or_create(Edge::new(node_ref, key), NodeKind::Leaf64)?;

                        if updated_ref != node_ref {
                            root = self.attach(parent, updated_ref)?.unwrap_or(root);
                        }

                        let to_child = Edge::new(updated_ref, key);
                        let next_parent = Parent::Inner(to_child);
                        node_ref = self.make_writable(child_ref)?;
                        self.replace_child(next_parent, node_ref)?;

                        parent = Some(next_parent);
                        byte_pos += 1;
                    }
                    NodeKind::Empty | NodeKind::Inline | NodeKind::TermInfo => {
                        bail!("unexpected node kind in tree")
                    }
                }
            }
        }
    }

    fn set_value(&self, root: NodeRef, bytes: &[u8], value: FieldValue) -> Result<NodeRef> {
        match value {
            FieldValue::Int(value) => self.upsert_value::<IntegerItem>(root, bytes, value),
        }
    }

    fn upsert_value<H: BlockHeader>(
        &self,
        root: NodeRef,
        bytes: &[u8],
        value: H::Value,
    ) -> Result<NodeRef> {
        let mut root = root;
        loop {
            let (updated_root, parent, leaf_ref, byte_pos) = self.leaf_or_create(root, bytes)?;
            root = updated_root;

            let suffix = &bytes[byte_pos..];
            if self.set_block_value::<H>(leaf_ref, suffix, value)? {
                return Ok(root);
            }

            // The leaf is full and needs to grow
            let updated_ref = self.grow_leaf::<H>(leaf_ref)?;
            root = self.attach(parent, updated_ref)?.unwrap_or(root);
        }
    }

    fn set_block_value<H: BlockHeader>(
        &self,
        leaf_ref: NodeRef,
        lookup: &[u8],
        value: H::Value,
    ) -> Result<bool> {
        let header_len = size_of::<H>();
        let Ok(lookup_len) = u8::try_from(lookup.len()) else {
            bail!("value key suffix exceeds {} bytes", u8::MAX);
        };

        self.with_leaf_mut(leaf_ref, |leaf| {
            let count = usize::from(leaf.count);

            let mut insert_at = count;
            for index in 0..count {
                let header: H = read_block_header(leaf, index)?;
                let suffix = leaf.suffix(header.offset(), usize::from(header.len()));

                match lookup.cmp(suffix) {
                    Ordering::Equal => {
                        let header = H::new(value, header.offset(), header.len());
                        let header_start = index * header_len;
                        let header_range = header_start..header_start + header_len;
                        leaf.data[header_range].copy_from_slice(bytemuck::bytes_of(&header));

                        return Ok(true);
                    }
                    Ordering::Less => {
                        insert_at = index;
                        break;
                    }
                    Ordering::Greater => {}
                }
            }

            let suffix_end = usize::from(leaf.suffix_start);
            let old_headers_end = count * header_len;
            let new_headers_end = old_headers_end + header_len;
            if new_headers_end + lookup.len() > suffix_end {
                return Ok(false);
            }

            let suffix_start = suffix_end - lookup.len();
            let header = H::new(value, suffix_start as u16, u16::from(lookup_len));
            let header_start = insert_at * header_len;
            let header_end = header_start + header_len;
            let header_shift = header_start..old_headers_end;
            leaf.data.copy_within(header_shift, header_end);
            leaf.data[header_start..header_end].copy_from_slice(bytemuck::bytes_of(&header));
            leaf.data[suffix_start..suffix_end].copy_from_slice(lookup);
            leaf.suffix_start = header.offset();
            leaf.count += 1;

            Ok(true)
        })
    }

    fn split_leaf<H: BlockHeader>(&self, leaf_ref: NodeRef) -> Result<NodeRef> {
        ensure!(leaf_ref.is_kind(NodeKind::Leaf4K));

        fn pack_leaf<H: BlockHeader, const CAP: usize>(partition: Partition<H>) -> SizedLeaf<CAP> {
            let header_len = size_of::<H>();
            let entry_count = partition.entries.len();
            let used_bytes = partition.size_bytes;
            let wasted_bytes = CAP - used_bytes;

            let mut leaf = SizedLeaf::empty();
            leaf.count = entry_count as u16;

            let mut suffix_start = CAP;
            for (index, (mut header, suffix)) in partition.entries.into_iter().enumerate() {
                let suffix_end = suffix_start;
                suffix_start -= suffix.len();
                leaf.data[suffix_start..suffix_end].copy_from_slice(&suffix);

                header.set_suffix(suffix_start as u16, suffix.len() as u16);
                let header_start = index * header_len;
                leaf.data[header_start..header_start + header_len]
                    .copy_from_slice(bytemuck::bytes_of(&header));
            }

            leaf.suffix_start = suffix_start as u16;

            leaf
        }

        let partitions = self.with_leaf(leaf_ref, |leaf| {
            let mut partitions: BTreeMap<u8, Partition<H>> = BTreeMap::new();
            for index in 0..leaf.count as usize {
                let header: H = read_block_header(leaf, index)?;
                let suffix = leaf.suffix(header.offset(), header.len() as usize);

                let Some((&key, rest)) = suffix.split_first() else {
                    bail!("could not split suffix");
                };

                let partition = partitions.entry(key).or_insert_with(|| Partition {
                    size_bytes: 0,
                    entries: SmallVec::new(),
                });

                partition.size_bytes += size_of::<H>() + rest.len();
                partition.entries.push((header, Suffix::from_slice(rest)));
            }

            Ok(partitions)
        })?;

        let children: SmallVec<[(u8, NodeRef); 4]> =
            Result::from_iter(partitions.into_iter().map(|(key, partition)| {
                let leaf_ref = match partition.size_bytes {
                    0..=60 => {
                        let leaf: Leaf64 = pack_leaf(partition);
                        self.arena.push(&leaf, self.generation)
                    }
                    61..=252 => {
                        let leaf: Leaf256 = pack_leaf(partition);
                        self.arena.push(&leaf, self.generation)
                    }
                    253..=1020 => {
                        let leaf: Leaf1K = pack_leaf(partition);
                        self.arena.push(&leaf, self.generation)
                    }
                    1021..=4092 => {
                        let leaf: Leaf4K = pack_leaf(partition);
                        self.arena.push(&leaf, self.generation)
                    }
                    _ => bail!("leaf too large"),
                }?;

                Ok((key, leaf_ref))
            }))?;

        self.branch_from_blocks(children)
    }

    // A term's first posting is inlined into its postings root (`NodeKind::Inline`)
    // and moves into a `BlockLeaf` tree when a second doc arrives.
    //
    // TODO: DuckDB-style leaf types between Inline and BlockLeaf (TODO.md §5,
    // leaf size classes). DuckDB's ART stores a key's row ids as: 1 id inlined
    // in the pointer, 2-7 in a Node7Leaf (~8 B), 8-15 in a Node15Leaf (~16 B),
    // 16-256 in a Node256Leaf bitmask (~40 B), and a nested tree of those
    // beyond that. The small leaves store only the last byte of each id, since
    // the path above them holds the rest. Each grows at capacity and shrinks
    // back on delete (15 -> 7 at 6 entries, 7 -> inline at 1). Here they would
    // hold (last byte, freq) pairs, so a 2-15 posting term costs tens of bytes
    // instead of 4 KB. They only pay off below inner nodes, so a small term's
    // root would still need full 8-byte doc ids (or 4-byte ones once ids are u32).
    async fn update_postings(&self, info: TermInfo, doc_id: u32, freq: u32) -> Result<NodeRef> {
        let root = match info.postings.get_inline() {
            Some(inline_id) if inline_id == doc_id => NodeRef::default(),
            Some(inline_id) => self.set_value(
                NodeRef::default(),
                &inline_id.to_be_bytes(),
                FieldValue::Int(info.total_freq),
            )?,
            None => info.postings,
        };

        if root.is_kind(NodeKind::Empty) {
            if let Some(inline_ref) = NodeRef::inline(doc_id, self.generation) {
                return Ok(inline_ref);
            }
        }

        self.set_value(root, &doc_id.to_be_bytes(), FieldValue::Int(freq))
    }

    pub fn set_root(&mut self, key: &str, node_ref: NodeRef) -> Result<()> {
        let Some(root) = self.roots.fields.get_mut(key) else {
            bail!("Root not found");
        };

        *root = node_ref;
        Ok(())
    }

    fn get_doc_length(&self, mut node_ref: NodeRef, doc_id: u32) -> Result<u32> {
        let doc_id_bytes = doc_id.to_be_bytes();
        let mut suffix = doc_id_bytes.as_slice();

        loop {
            match node_ref.kind()? {
                NodeKind::Prefix => {
                    let prefix: Prefix = self.arena.get(node_ref)?;
                    let Some(rest) = suffix.strip_prefix(prefix.bytes()) else {
                        break;
                    };

                    suffix = rest;
                    node_ref = prefix.child;
                }
                NodeKind::Node4 | NodeKind::Node16 | NodeKind::Node48 | NodeKind::Node256 => {
                    let Some((&key, rest)) = suffix.split_first() else {
                        break;
                    };

                    let edge = Edge::new(node_ref, key);
                    let Some(child_ref) = self.child_for(edge)? else {
                        break;
                    };

                    suffix = rest;
                    node_ref = child_ref;
                }
                NodeKind::Leaf64 | NodeKind::Leaf256 | NodeKind::Leaf1K | NodeKind::Leaf4K => {
                    return self.with_leaf(node_ref, |leaf| {
                        let (mut start, mut end) = (0, leaf.count as usize);
                        while start < end {
                            let mid = start + (end - start) / 2;
                            let header: IntegerItem = read_block_header(leaf, mid)?;
                            let entry_suffix = leaf.suffix(header.offset, usize::from(header.len));
                            match entry_suffix.cmp(suffix) {
                                Ordering::Less => start = mid + 1,
                                Ordering::Greater => end = mid,
                                Ordering::Equal => return Ok(header.value),
                            }
                        }

                        bail!("missing document length for doc ID {doc_id}");
                    });
                }
                _ => break,
            }
        }

        bail!("missing document length for doc ID {doc_id}");
    }

    async fn set_doc_length(&mut self, doc_id: u32, len: u32) -> Result<()> {
        let old_root = self.get_root("docs")?;
        let doc_id_bytes = &doc_id.to_be_bytes();
        let root = self.set_value(old_root, doc_id_bytes, FieldValue::Int(len))?;

        if root != old_root {
            self.set_root("docs", root)?;
        }

        Ok(())
    }

    fn child_or_create(
        &self,
        edge: Edge,
        child_kind: NodeKind,
    ) -> Result<(NodeRef, NodeRef, bool)> {
        if let Some(child_ref) = self.child_for(edge)? {
            return Ok((edge.node_ref, child_ref, false));
        }

        let child_ref = match child_kind {
            NodeKind::Node4 => self.arena.push(&Node4::default(), self.generation)?,
            NodeKind::Leaf64 => self.arena.push(&Leaf64::default(), self.generation)?,
            _ => unreachable!(),
        };

        let updated_ref = self.insert_child(edge, child_ref)?;

        Ok((updated_ref, child_ref, true))
    }

    pub async fn upsert(&mut self, doc_id: u32, doc: &str) -> Result<()> {
        self.add(doc_id, doc).await
    }

    async fn _remove(&self, _doc_id: u32) -> Result<()> {
        todo!("If the doc exists remove all it's contribution")
    }

    // TODO: CAS
    pub async fn add(&mut self, doc_id: u32, doc: &str) -> Result<()> {
        let tokens = tokenize(doc);

        let old_root = self.get_root("text")?;
        let mut new_root = match old_root.kind()? {
            NodeKind::Empty => {
                let leaf_ref = Leaf4K::default();
                self.arena.push(&leaf_ref, self.generation)?
            }
            _ => self.make_writable(old_root)?,
        };

        let mut len = 0_u32;
        for (token, freq) in tokens {
            let mut key = token.into_bytes();
            key.push(TERM_SENTINEL);
            let bytes = key.as_slice();

            let mut node_ref = new_root;
            let mut parent = None;
            let mut pos = 0;
            loop {
                match node_ref.kind()? {
                    NodeKind::Leaf4K | NodeKind::Leaf1K | NodeKind::Leaf256 | NodeKind::Leaf64 => {
                        let suffix = &bytes[pos..];
                        if suffix.len() <= u8::MAX as usize {
                            let updated = self
                                .update_term_info(node_ref, suffix, doc_id, freq)
                                .await?;

                            if updated {
                                break;
                            }
                        }

                        let updated_ref = self.grow_leaf::<TermItem>(node_ref)?;
                        new_root = self.attach(parent, updated_ref)?.unwrap_or(new_root);

                        let path_changed = updated_ref.is_kind(NodeKind::Prefix);
                        if path_changed {
                            node_ref = new_root;
                            parent = None;
                            pos = 0;
                        } else {
                            node_ref = updated_ref;
                        }
                    }
                    NodeKind::Prefix => {
                        let prefix: Prefix = self.arena.get(node_ref)?;
                        let rest = &bytes[pos..];
                        let shared = common_len(prefix.bytes(), rest);

                        if shared == prefix.len as usize {
                            let incoming = Parent::Prefix(node_ref);
                            node_ref = self.make_writable(prefix.child)?;
                            self.replace_child(incoming, node_ref)?;
                            parent = Some(incoming);
                            pos += shared;
                        } else {
                            let replacement = self.split_prefix(node_ref, rest[shared], shared)?;
                            new_root = self.attach(parent, replacement)?.unwrap_or(new_root);

                            // The path above the leaf changed; restart the walk.
                            node_ref = new_root;
                            parent = None;
                            pos = 0;
                        }
                    }
                    NodeKind::Node4 | NodeKind::Node16 | NodeKind::Node48 | NodeKind::Node256 => {
                        let child_bytes = bytes.len() - (pos + 1);
                        let child_kind = if child_bytes > u8::MAX as usize {
                            NodeKind::Node4
                        } else {
                            NodeKind::Leaf64
                        };

                        let key = bytes[pos];

                        let (updated_ref, child_ref, _) =
                            self.child_or_create(Edge::new(node_ref, key), child_kind)?;

                        if updated_ref != node_ref {
                            new_root = self.attach(parent, updated_ref)?.unwrap_or(new_root);
                        }

                        let incoming = Parent::Inner(Edge::new(updated_ref, key));
                        node_ref = self.make_writable(child_ref)?;
                        self.replace_child(incoming, node_ref)?;
                        parent = Some(incoming);
                        pos += 1;
                    }
                    NodeKind::Empty => anyhow::bail!("empty node in the term tree"),
                    NodeKind::Inline => anyhow::bail!("inlined posting in the term tree"),
                    NodeKind::TermInfo => anyhow::bail!("term info in the term tree"),
                }
            }

            len = len + freq;
        }

        self.set_doc_length(doc_id, len).await?;
        self.update_header(new_root, len)?;

        Ok(())
    }

    fn update_header(&mut self, text_root: NodeRef, len: u32) -> Result<()> {
        self.doc_count += 1;
        self.token_count += len;
        self.set_root("text", text_root)?;

        Ok(())
    }

    fn get_term_info(&self, term: &str) -> Result<Option<TermInfo>> {
        let Some(header) = self.get_term_header(term)? else {
            return Ok(None);
        };

        Ok(Some(self.arena.get(header.info)?))
    }

    fn get_term_header(&self, s: &str) -> Result<Option<TermItem>> {
        let mut key = s.as_bytes().to_vec();
        key.push(TERM_SENTINEL);
        let b = key.as_slice();
        let mut node_ref = self.get_root("text")?;

        let mut pos = 0;
        loop {
            match node_ref.kind()? {
                NodeKind::Leaf64 | NodeKind::Leaf256 | NodeKind::Leaf1K | NodeKind::Leaf4K => {
                    return self.with_leaf(node_ref, |leaf| {
                        for i in 0..leaf.count as usize {
                            let header: TermItem = read_block_header(leaf, i)?;
                            let suffix = leaf.suffix(header.offset, header.len as usize);

                            if suffix == &b[pos..] {
                                return Ok(Some(header));
                            }
                        }

                        return Ok(None);
                    });
                }
                NodeKind::Prefix => {
                    let prefix: Prefix = self.arena.get(node_ref)?;

                    let plen = prefix.len as usize;

                    if b.len() - pos < plen || &b[pos..pos + plen] != prefix.bytes() {
                        return Ok(None);
                    }

                    pos += plen;
                    node_ref = prefix.child;
                }
                NodeKind::Node4 | NodeKind::Node16 | NodeKind::Node48 | NodeKind::Node256 => {
                    let Some(&key) = b.get(pos) else {
                        return Ok(None);
                    };

                    match self.child_for(Edge::new(node_ref, key))? {
                        Some(child_ref) => {
                            node_ref = child_ref;
                            pos += 1;
                        }
                        None => return Ok(None),
                    }
                }
                _ => return Ok(None),
            }
        }
    }

    fn idf(&self, token_doc_count: u32) -> f32 {
        let doc_count = f64::from(self.doc_count);
        let doc_freq = f64::from(token_doc_count);
        ((doc_count - doc_freq + 0.5) / (doc_freq + 0.5)).ln_1p() as f32
    }

    pub fn search(&self, query: &str, k: usize) -> Result<MinHeap<ScoredDoc>> {
        let mut hits = MinHeap::new(k);
        if k == 0 || self.doc_count == 0 || self.token_count == 0 {
            return Ok(hits);
        }

        let started_at = Instant::now();
        let tokens = tokenize(query);
        let docs_root = self.get_root("docs")?;
        let avg_doc_len = self.token_count as f32 / self.doc_count as f32;
        let doc_length_weight = BM25_K1 * BM25_B / avg_doc_len;
        let base_doc_norm = BM25_K1 * (1.0 - BM25_B);

        let mut cursors = SmallVec::<[TokenCursor; 8]>::new();
        for (token, _) in &tokens {
            if let Some(info) = self.get_term_info(token)? {
                cursors.push(TokenCursor::new(info, self)?);
            }
        }

        cursors.sort_unstable_by(|a, b| a.ceiling.total_cmp(&b.ceiling));

        let mut cumulative_ceilings: SmallVec<[f32; 9]> = smallvec![0.0];
        let mut running_ceiling = 0.0;
        for cursor in &cursors {
            running_ceiling += cursor.ceiling;
            cumulative_ceilings.push(running_ceiling);
        }

        let mut pivot = 0;
        loop {
            let heap_min = if hits.len() == k {
                hits.peek().map_or(0.0, |doc| doc.score)
            } else {
                f32::NEG_INFINITY
            };

            while pivot < cursors.len() && cumulative_ceilings[pivot + 1] <= heap_min {
                pivot += 1;
            }

            let essentail_doc_ids = cursors[pivot..]
                .iter()
                .flat_map(|c| c.current.map(|c| c.doc_id));

            let Some(doc_id) = essentail_doc_ids.min() else {
                break;
            };

            let doc_norm = if BM25_B == 0.0 {
                base_doc_norm
            } else {
                let doc_len = self.get_doc_length(docs_root, doc_id)? as f32;
                base_doc_norm + doc_length_weight * doc_len
            };

            let mut score = 0.0;
            for cursor in &mut cursors[pivot..] {
                let Some(posting) = cursor.current else {
                    continue;
                };

                if posting.doc_id == doc_id {
                    score += cursor.score(posting.tf, doc_norm);
                    cursor.advance()?;
                }
            }

            for index in (0..pivot).rev() {
                let remaining_ceiling = cumulative_ceilings[index + 1];
                if score + remaining_ceiling < heap_min {
                    break;
                }

                let cursor = &mut cursors[index];
                cursor.seek(doc_id)?;

                if let Some(posting) = cursor.current {
                    if posting.doc_id == doc_id {
                        score += cursor.score(posting.tf, doc_norm);
                    }
                }
            }

            hits.push(ScoredDoc::new(doc_id, score));
        }

        let elapsed_ms = started_at.elapsed().as_millis();
        tracing::info!(elapsed_ms, query, "Search");

        Ok(hits)
    }

    pub fn get_root(&self, key: &str) -> Result<NodeRef> {
        let Some(root) = self.roots.fields.get(key).cloned() else {
            bail!("Root not found");
        };

        Ok(root)
    }
}
