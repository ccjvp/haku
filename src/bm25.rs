use crate::{args::Args, bitmap::Bitmap, io::IO, minheap::MinHeap, tokenizer::tokenize, wal};
use anyhow::{Result, bail, ensure};
use bytemuck::{CheckedBitPattern, NoUninit, bytes_of, checked::try_pod_read_unaligned};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use smallvec::{SmallVec, smallvec};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashMap},
    sync::{
        Arc,
        atomic::{AtomicU32, AtomicUsize},
    },
    time::Instant,
};

#[derive(Clone, Copy, Debug, CheckedBitPattern, NoUninit)]
#[repr(C)]
struct IntegerHeader {
    value: u32,
    offset: u16,
    len: u16,
}

// A fixed-size header for a value stored in a block leaf,
// pointing at the key suffix that completes its lookup
trait BlockHeader: CheckedBitPattern + NoUninit {
    type Value: Copy;

    fn new(value: Self::Value, offset: u16, len: u16) -> Self;
    fn offset(&self) -> u16;
    fn set_offset(&mut self, offset: u16);
    fn len(&self) -> u16;
    fn set_suffix(&mut self, offset: u16, len: u16);
}

impl BlockHeader for IntegerHeader {
    type Value = u32;

    fn new(value: u32, offset: u16, len: u16) -> Self {
        Self { value, offset, len }
    }

    fn offset(&self) -> u16 {
        self.offset
    }

    fn len(&self) -> u16 {
        self.len
    }

    fn set_suffix(&mut self, offset: u16, len: u16) {
        self.offset = offset;
        self.len = len;
    }

    fn set_offset(&mut self, offset: u16) {
        self.offset = offset;
    }
}

#[derive(Clone, Copy, Debug, CheckedBitPattern, NoUninit)]
#[repr(C)]
struct TermHeader {
    info: NodeRef,
    offset: u16,
    len: u16,
}

impl BlockHeader for TermHeader {
    type Value = NodeRef;

    fn new(info: NodeRef, offset: u16, len: u16) -> Self {
        Self { info, offset, len }
    }

    fn offset(&self) -> u16 {
        self.offset
    }

    fn len(&self) -> u16 {
        self.len
    }

    fn set_suffix(&mut self, offset: u16, len: u16) {
        self.offset = offset;
        self.len = len;
    }

    fn set_offset(&mut self, offset: u16) {
        self.offset = offset;
    }
}

#[derive(Clone, Copy, Debug, Default, CheckedBitPattern, NoUninit)]
#[repr(C)]
struct TermInfo {
    doc_count: u32,
    total_freq: u32,
    max_tf: u32,
    postings: NodeRef,
}

#[derive(Clone, Copy)]
struct BlockLeaf<D: ?Sized> {
    count: u16,
    suffix_start: u16,
    // Headers grow from the start of `data` and
    // suffixes which complete lookups from the back
    data: D,
}

type UnsizedLeaf = BlockLeaf<[u8]>;

impl UnsizedLeaf {
    fn suffix(&self, offset: u16, len: usize) -> &[u8] {
        assert!(offset >= self.suffix_start);
        let start = usize::from(offset);
        &self.data[start..start + len]
    }
}

fn read_block_header<T: CheckedBitPattern>(leaf: &UnsizedLeaf, index: usize) -> Result<T> {
    ensure!(index < leaf.count as usize,);

    let header_len = size_of::<T>();
    let start = index * header_len;
    let end = start + header_len;

    match try_pod_read_unaligned(&leaf.data[start..end]) {
        Ok(header) => Ok(header),
        Err(error) => anyhow::bail!("invalid block header: {error:?}"),
    }
}

type SizedLeaf<const CAP: usize> = BlockLeaf<[u8; CAP]>;

impl<const CAP: usize> SizedLeaf<CAP> {
    const CAP_U16: u16 = {
        assert!(CAP <= u16::MAX as usize);
        CAP as u16
    };

    fn new(count: u16, suffix_start: u16) -> Self {
        Self {
            count,
            suffix_start,
            data: [0; CAP],
        }
    }

    fn empty() -> Self {
        Self::new(0, Self::CAP_U16)
    }

    fn grow_from<H: BlockHeader, const SRC: usize>(source: &SizedLeaf<SRC>) -> Result<Self> {
        ensure!(CAP > SRC);
        let growth = (CAP - SRC) as u16;
        let mut grown = Self::new(source.count, source.suffix_start + growth);

        for index in 0..source.count as usize {
            let mut header: H = read_block_header(source, index)?;
            header.set_offset(header.offset() + growth);

            let header_size = size_of::<H>();
            let header_start = index * header_size;
            let header_range = header_start..header_start + header_size;
            grown.data[header_range].copy_from_slice(bytes_of(&header))
        }

        let suffix_src = source.suffix_start as usize;
        let suffix_dst = grown.suffix_start as usize;
        grown.data[suffix_dst..].copy_from_slice(&source.data[suffix_src..]);

        Ok(grown)
    }
}

impl<const CAP: usize> Default for SizedLeaf<CAP> {
    fn default() -> Self {
        Self::empty()
    }
}

type Leaf64 = SizedLeaf<60>;
type Leaf256 = SizedLeaf<252>;
type Leaf1K = SizedLeaf<1020>;
type Leaf4K = SizedLeaf<4092>;

#[derive(
    Clone, Copy, PartialEq, Eq, Debug, CheckedBitPattern, NoUninit, Default, Serialize, Deserialize,
)]
#[repr(u16)]
enum NodeKind {
    #[default]
    Empty,
    Node4,
    Node16,
    Node48,
    Node256,
    Leaf64,
    Leaf256,
    Leaf1K,
    Leaf4K,
    Inline,
    Prefix,
    TermInfo,
}

#[derive(
    Clone, Copy, PartialEq, Eq, Debug, CheckedBitPattern, NoUninit, Default, Serialize, Deserialize,
)]
#[repr(C)]
struct NodeRef {
    buf_id: u32,
    slot: u16,
    kind: NodeKind,
}

#[derive(Clone, Copy)]
struct Edge {
    node_ref: NodeRef,
    key: u8,
}

impl Edge {
    fn new(node_ref: NodeRef, key: u8) -> Self {
        Self { node_ref, key }
    }
}

impl NodeRef {
    fn new(kind: NodeKind, buf_id: u32, slot: u16) -> Self {
        Self { buf_id, kind, slot }
    }

    fn inline(doc_id: u64) -> Option<Self> {
        let buf_id = u32::try_from(doc_id).ok()?;

        Some(Self {
            buf_id,
            slot: 0, // Can be used for 48 bit doc_id
            kind: NodeKind::Inline,
        })
    }

    fn get_inline(&self) -> Option<u64> {
        match self.kind {
            NodeKind::Inline => Some(self.buf_id as u64),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Default, CheckedBitPattern, NoUninit)]
#[repr(C)]
struct Prefix {
    len: u8,
    data: [u8; 15],
    child: NodeRef,
}

impl Prefix {
    const CAP: usize = 15;

    fn new(bytes: &[u8], child: NodeRef) -> Self {
        assert!(bytes.len() <= Self::CAP);
        let mut data = [0; Self::CAP];
        data[..bytes.len()].copy_from_slice(bytes);

        Self {
            len: bytes.len() as u8,
            data,
            child,
        }
    }

    fn bytes(&self) -> &[u8] {
        &self.data[..self.len as usize]
    }
}

#[derive(Clone, Copy)]
enum Parent {
    Root,
    Inner(Edge),
    Prefix(NodeRef),
}

//Terms are UTF-8 words which never contain a NUL byte
const TERM_SENTINEL: u8 = 0;

fn common_len(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[derive(Clone, Copy, Default)]
struct Node4 {
    count: u8,
    keys: [u8; 4],
    children: [NodeRef; 4],
}

impl Node4 {
    fn new(count: u8, keys: [u8; 4], children: [NodeRef; 4]) -> Self {
        Self {
            count,
            keys,
            children,
        }
    }

    fn child_for(&self, key: u8) -> Option<NodeRef> {
        for i in 0..self.count as usize {
            if self.keys[i] == key {
                return Some(self.children[i]);
            }
        }
        None
    }

    fn insert_child(&mut self, key: u8, child: NodeRef) -> Result<()> {
        let count = self.count as usize;
        ensure!(count < self.keys.len());
        ensure!(self.child_for(key).is_none());
        self.keys[count] = key;
        self.children[count] = child;
        self.count += 1;
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct Node16 {
    count: u8,
    keys: [u8; 16],
    children: [NodeRef; 16],
}

impl Node16 {
    fn from_node4(node: Node4) -> Self {
        let count = node.count as usize;

        let mut keys = [0; 16];
        keys[..count].copy_from_slice(&node.keys[..count]);

        let mut children = [NodeRef::default(); 16];
        children[..count as usize].copy_from_slice(&node.children[..count]);

        Self {
            count: node.count,
            keys,
            children,
        }
    }

    fn new(count: u8, keys: [u8; 16], children: [NodeRef; 16]) -> Self {
        Self {
            count,
            keys,
            children,
        }
    }

    fn child_for(&self, key: u8) -> Option<NodeRef> {
        for i in 0..self.count as usize {
            if self.keys[i] == key {
                return Some(self.children[i]);
            }
        }
        None
    }

    fn insert_child(&mut self, key: u8, child: NodeRef) -> Result<()> {
        let count = self.count as usize;

        ensure!(count < self.keys.len());
        ensure!(self.child_for(key).is_none());

        self.keys[count] = key;
        self.children[count] = child;
        self.count += 1;

        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Node48 {
    count: u8,
    keys: [u8; 256],
    children: [NodeRef; 48],
}

impl Node48 {
    fn from_node16(node: Node16) -> Self {
        let count = node.count as usize;

        let mut keys = [u8::MAX; 256];
        let mut children = [NodeRef::default(); 48];
        for i in 0..count {
            let key = node.keys[i] as usize;
            keys[key] = i as u8;
            children[i] = node.children[i];
        }

        Self {
            count: node.count,
            keys,
            children,
        }
    }

    fn new(count: u8, keys: [u8; 256], children: [NodeRef; 48]) -> Self {
        Self {
            count,
            keys,
            children,
        }
    }

    fn child_for(&self, key: u8) -> Option<NodeRef> {
        let child_i = self.keys[key as usize];
        if child_i != u8::MAX {
            Some(self.children[child_i as usize])
        } else {
            None
        }
    }

    fn insert_child(&mut self, key: u8, child: NodeRef) -> Result<()> {
        let child_index = self.count as usize;

        ensure!(child_index < self.children.len());
        ensure!(self.keys[key as usize] == u8::MAX);

        self.keys[key as usize] = child_index as u8;
        self.children[child_index] = child;
        self.count += 1;
        Ok(())
    }
}

impl Default for Node48 {
    fn default() -> Self {
        Self::new(0, [u8::MAX; 256], [NodeRef::default(); 48])
    }
}

#[derive(Clone, Copy)]
struct Node256 {
    count: u16,
    children: [NodeRef; 256],
}

impl Node256 {
    fn from_node48(node: Node48) -> Self {
        let mut children = [NodeRef::default(); 256];

        for (byte, key) in node.keys.iter().copied().enumerate() {
            if key != u8::MAX {
                children[byte] = node.children[key as usize];
            }
        }

        Self {
            count: u16::from(node.count),
            children,
        }
    }

    fn new(count: u16, children: [NodeRef; 256]) -> Self {
        Self { count, children }
    }

    #[inline(always)]
    fn child_for(&self, key: u8) -> Option<NodeRef> {
        let child = self.children[key as usize];
        (child.kind != NodeKind::Empty).then_some(child)
    }

    fn insert_child(&mut self, key: u8, child: NodeRef) -> Result<()> {
        let slot = key as usize;

        ensure!(self.children[slot].kind == NodeKind::Empty);

        self.children[slot] = child;
        self.count += 1;
        Ok(())
    }
}

impl Default for Node256 {
    fn default() -> Self {
        Self::new(0, [NodeRef::default(); 256])
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum BufState {
    OnDisk,
    _InMemory,
    Dirty,
}

#[repr(C)]
struct Buf<T: Copy, const N: usize, const B: usize> {
    slots: [T; N],
    free: Bitmap<B>,
    state: BufState,
}

impl<T: Copy + Default, const N: usize, const B: usize> Buf<T, N, B> {
    fn new() -> Self {
        assert!(N.div_ceil(64) == B);

        Self {
            state: BufState::OnDisk,
            slots: [T::default(); N],
            free: Bitmap::new(true, N),
        }
    }

    fn get(&self, slot: u16) -> &T {
        &self.slots[slot as usize]
    }

    fn get_mut(&mut self, slot: u16) -> &mut T {
        &mut self.slots[slot as usize]
    }
}

type Suffix = SmallVec<[u8; 16]>;

struct Partition<H> {
    size_bytes: usize,
    entries: SmallVec<[(H, Suffix); 4]>,
}

// TOOD: Other map with faster hash? Or something that doesn't hash at all
struct Allocator<T: Copy, const N: usize, const B: usize> {
    bufs: HashMap<u32, Buf<T, N, B>>,
    free: Vec<u32>,
    kind: NodeKind,
}

impl<T: Copy + Default, const N: usize, const B: usize> Allocator<T, N, B> {
    fn new(kind: NodeKind) -> Self {
        Self {
            bufs: HashMap::new(),
            free: vec![],
            kind,
        }
    }

    fn get(&self, node_ref: NodeRef) -> Result<&T> {
        let buf = self.bufs.get(&node_ref.buf_id);
        Ok(buf.unwrap().get(node_ref.slot))
    }

    fn get_mut(&mut self, node_ref: NodeRef) -> Result<&mut T> {
        ensure!(node_ref.kind == self.kind);

        let buf = self.bufs.get_mut(&node_ref.buf_id).unwrap();
        ensure!(!buf.free.get(node_ref.slot as usize));

        buf.state = BufState::Dirty;
        Ok(buf.get_mut(node_ref.slot))
    }

    fn allocate(&mut self, bm25: &BM25) -> Result<u32> {
        let buf_id = bm25.get_buf_id();

        ensure!(!self.bufs.contains_key(&buf_id));

        self.bufs.insert(buf_id, Buf::new());
        Ok(buf_id)
    }

    fn remove(&mut self, node_ref: NodeRef) -> Result<()> {
        ensure!(node_ref.kind == self.kind);

        let buf = self.bufs.get_mut(&node_ref.buf_id).unwrap();
        let slot = node_ref.slot as usize;

        ensure!(!buf.free.get(slot));

        let was_full = buf.free.words.iter().all(|&word| word == 0);

        buf.slots[slot] = T::default();
        buf.free.set(slot, true);
        buf.state = BufState::Dirty;

        if was_full {
            self.free.push(node_ref.buf_id);
        }

        Ok(())
    }

    fn add(&mut self, node: T, bm25: &BM25) -> Result<NodeRef> {
        let mut slot = None;

        if let Some(buf_id) = self.free.pop() {
            if let Some(buf) = self.bufs.get(&buf_id) {
                for (i, w) in buf.free.words.iter().enumerate() {
                    if *w == 0 {
                        continue;
                    }

                    let j = i * 64 + w.trailing_zeros() as usize;

                    if buf.free.get(j) {
                        slot = Some((buf_id, j));
                        break;
                    }
                }
            }
        }

        let (buf_id, slot) = match slot {
            Some(slot) => slot,
            None => (self.allocate(bm25)?, 0),
        };

        let buf = match self.bufs.get_mut(&buf_id) {
            Some(buf) => buf,
            None => unreachable!(),
        };

        buf.state = BufState::Dirty;
        buf.slots[slot] = node;
        buf.free.set(slot, false);

        // TODO: Cache if the bitmap has space?
        if buf.free.words.iter().any(|&word| word != 0) {
            self.free.push(buf_id);
        }

        Ok(NodeRef::new(self.kind, buf_id, slot as u16))
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct Roots {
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
struct Schema {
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
struct Header {
    doc_count: u32,
    token_count: u32,
    version: u64,
    schema: Schema,
    roots: Roots,
}

impl Header {
    fn new(schema: Schema) -> Self {
        Self {
            doc_count: 0,
            token_count: 0,
            version: 0,
            schema: schema.clone(),
            roots: Roots::new(schema),
        }
    }
}

#[derive(Clone, Copy, Serialize)]
pub struct ScoredDoc {
    doc_id: u64,
    score: f32,
}

impl ScoredDoc {
    fn new(doc_id: u64, score: f32) -> Self {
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
    pub doc_id: u64,
    pub tf: u32,
}

impl Posting {
    fn new(doc_id: u64, tf: u32) -> Self {
        Self { doc_id, tf }
    }
}

struct TokenStackFrame {
    node_ref: NodeRef,
    depth: usize,
    next_index: usize,
    path: [u8; 8],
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
                path: [0; 8],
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
    stack: TokenStack,
    idf: f32,
}

impl<'a> TokenCursor<'a> {
    fn new(info: TermInfo, bm25: &'a BM25) -> Result<Self> {
        let stack = TokenStack::new(info.postings);
        let current = None;
        let idf = bm25.idf(info.max_tf);

        let mut cursor = Self {
            bm25,
            info,
            current,
            stack,
            idf,
        };

        cursor.advance()?;
        Ok(cursor)
    }

    fn next_posting(&mut self) -> Result<Option<Posting>> {
        while let Some(mut frame) = self.stack.pop() {
            match frame.node_ref.kind {
                NodeKind::Inline => {
                    ensure!(frame.depth == 0);

                    let doc_id = frame.node_ref.get_inline();
                    let posting = doc_id.map(|doc_id| Posting::new(doc_id, self.info.total_freq));

                    return Ok(posting);
                }
                NodeKind::Prefix => {
                    let prefix = *self.bm25.prefixes.read().get(frame.node_ref)?;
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
                    let entry = self.bm25.with_leaf(frame.node_ref, |leaf| -> Result<_> {
                        if frame.next_index >= leaf.count as usize {
                            return Ok(None);
                        }

                        let header: IntegerHeader = read_block_header(leaf, frame.next_index)?;
                        let suffix = leaf.suffix(header.offset, usize::from(header.len));
                        let mut key = frame.path;

                        ensure!(frame.depth + suffix.len() == key.len());
                        key[frame.depth..].copy_from_slice(suffix);

                        let posting = Posting::new(u64::from_be_bytes(key), header.value);

                        Ok(Some((posting, leaf.count as usize)))
                    })??;

                    if let Some((posting, leaf_count)) = entry {
                        frame.next_index += 1;

                        if frame.next_index < leaf_count {
                            self.stack.push(frame);
                        }

                        return Ok(Some(posting));
                    }
                }
                NodeKind::Empty => {}
                NodeKind::TermInfo => bail!("term info in postings tree"),
            }
        }

        Ok(None)
    }

    // TOOO: Skip to instead of advancing to doc_id
    fn seek(&mut self, doc_id: u64) -> Result<()> {
        while let Some(posting) = self.current {
            if posting.doc_id >= doc_id {
                break;
            }

            self.advance()?;
        }

        Ok(())
    }

    fn advance(&mut self) -> Result<()> {
        self.current = self.next_posting()?;
        Ok(())
    }
}

pub struct BM25 {
    io: Arc<IO>,
    header: RwLock<Header>,
    to_remove: Mutex<Vec<NodeRef>>,
    update_guard: tokio::sync::Mutex<()>,
    active_readers: AtomicUsize,
    buf_id: AtomicU32,
    node4: RwLock<Allocator<Node4, 6532, 103>>,
    node16: RwLock<Allocator<Node16, 1769, 28>>,
    node48: RwLock<Allocator<Node48, 406, 7>>,
    node256: RwLock<Allocator<Node256, 127, 2>>,
    leaf4k: RwLock<Allocator<Leaf4K, 63, 1>>,
    leaf1k: RwLock<Allocator<Leaf1K, 255, 4>>,
    leaf256: RwLock<Allocator<Leaf256, 1023, 16>>,
    leaf64: RwLock<Allocator<Leaf64, 4087, 64>>,
    prefixes: RwLock<Allocator<Prefix, 10865, 170>>,
    term_infos: RwLock<Allocator<TermInfo, 16256, 254>>,
}

impl BM25 {
    pub async fn open(io: Arc<IO>, args: &Args) -> Result<Self> {
        args.create_dirs().await?;

        let path = args.index_dir.join("bm25")?;

        let schema = Schema::new(&[
            Field::new(FieldKind::String, "text"),
            Field::new(FieldKind::Int, "docs"),
        ]);

        let header = Header::new(schema);
        io.write(&path, &serde_json::to_vec(&header)?).await?;

        let bm25 = Self {
            io: io.clone(),
            header: RwLock::new(header),
            to_remove: Mutex::new(Vec::new()),
            update_guard: tokio::sync::Mutex::new(()),
            active_readers: AtomicUsize::new(0),
            buf_id: AtomicU32::new(0),
            leaf1k: RwLock::new(Allocator::new(NodeKind::Leaf1K)),
            leaf64: RwLock::new(Allocator::new(NodeKind::Leaf64)),
            leaf256: RwLock::new(Allocator::new(NodeKind::Leaf256)),
            leaf4k: RwLock::new(Allocator::new(NodeKind::Leaf4K)),
            prefixes: RwLock::new(Allocator::new(NodeKind::Prefix)),
            node4: RwLock::new(Allocator::new(NodeKind::Node4)),
            node16: RwLock::new(Allocator::new(NodeKind::Node16)),
            node48: RwLock::new(Allocator::new(NodeKind::Node48)),
            node256: RwLock::new(Allocator::new(NodeKind::Node256)),
            term_infos: RwLock::new(Allocator::new(NodeKind::TermInfo)),
        };

        Ok(bm25)
    }

    fn get_buf_id(&self) -> u32 {
        self.buf_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    fn next_child(&self, node_ref: NodeRef, index: usize) -> Result<Option<(NodeRef, u8, usize)>> {
        let next_child = match node_ref.kind {
            NodeKind::Node4 => {
                let nodes = self.node4.read();
                let node = nodes.get(node_ref)?;

                if index >= node.count as usize {
                    return Ok(None);
                }

                Some((node.children[index], node.keys[index], index + 1))
            }
            NodeKind::Node16 => {
                let nodes = self.node16.read();
                let node = nodes.get(node_ref)?;

                if index >= node.count as usize {
                    return Ok(None);
                }

                Some((node.children[index], node.keys[index], index + 1))
            }
            NodeKind::Node48 => {
                let nodes = self.node48.read();
                let node = nodes.get(node_ref)?;

                for key in index..node.keys.len() {
                    let child_index = node.keys[key];
                    if child_index == u8::MAX {
                        continue;
                    }

                    let child_ref = node.children[child_index as usize];
                    return Ok(Some((child_ref, key as u8, key + 1)));
                }

                None
            }
            NodeKind::Node256 => {
                let nodes = self.node256.read();
                let node = nodes.get(node_ref)?;

                for key in index..node.children.len() {
                    let child_ref = node.children[key];
                    if child_ref.kind == NodeKind::Empty {
                        continue;
                    }

                    return Ok(Some((child_ref, key as u8, key + 1)));
                }

                None
            }
            _ => unreachable!(),
        };

        Ok(next_child)
    }

    fn _write(&self, _path: &str) -> Result<()> {
        todo!("Save the index")
    }

    fn child_for(&self, edge: Edge) -> anyhow::Result<Option<NodeRef>> {
        let Edge { node_ref, key } = edge;

        match node_ref.kind {
            NodeKind::Node4 => {
                let nodes = self.node4.read();
                let node = nodes.get(node_ref)?;
                Ok(node.child_for(key))
            }
            NodeKind::Node16 => {
                let nodes = self.node16.read();
                let node = nodes.get(node_ref)?;
                Ok(node.child_for(key))
            }
            NodeKind::Node48 => {
                let nodes = self.node48.read();
                let node = nodes.get(node_ref)?;
                Ok(node.child_for(key))
            }
            NodeKind::Node256 => {
                let nodes = self.node256.read();
                let node = nodes.get(node_ref)?;
                Ok(node.child_for(key))
            }
            _ => unreachable!(),
        }
    }

    fn update_node(&self, edge: Edge, child_ref: NodeRef) -> anyhow::Result<()> {
        let Edge { node_ref, key } = edge;

        match node_ref.kind {
            NodeKind::Node4 => {
                let mut node4 = self.node4.write();
                let node = node4.get_mut(node_ref)?;
                node.insert_child(key, child_ref)?;
                Ok(())
            }
            NodeKind::Node16 => {
                let mut node16 = self.node16.write();
                let node = node16.get_mut(node_ref)?;
                node.insert_child(key, child_ref)?;
                Ok(())
            }
            NodeKind::Node48 => {
                let mut node48 = self.node48.write();
                let node = node48.get_mut(node_ref)?;
                node.insert_child(key, child_ref)?;
                Ok(())
            }
            NodeKind::Node256 => {
                let mut node256 = self.node256.write();
                let node = node256.get_mut(node_ref)?;
                node.insert_child(key, child_ref)?;
                Ok(())
            }
            _ => unreachable!(),
        }
    }

    fn insert_node(&self, edge: Edge, node_ref: NodeRef) -> anyhow::Result<()> {
        let Edge {
            node_ref: parent_ref,
            key,
        } = edge;

        match parent_ref.kind {
            NodeKind::Node4 => {
                let mut node4 = self.node4.write();
                let node = node4.get_mut(parent_ref)?;
                for i in 0..node.count as usize {
                    if node.keys[i] == key {
                        node.children[i] = node_ref;
                        return Ok(());
                    }
                }
                unreachable!()
            }
            NodeKind::Node16 => {
                let mut node16 = self.node16.write();
                let node = node16.get_mut(parent_ref)?;
                for i in 0..node.count as usize {
                    if node.keys[i] == key {
                        node.children[i] = node_ref;
                        return Ok(());
                    }
                }

                unreachable!()
            }
            NodeKind::Node48 => {
                let mut node48 = self.node48.write();
                let node = node48.get_mut(parent_ref)?;
                let key_index = node.keys[key as usize];

                ensure!(key_index != u8::MAX);

                node.children[key_index as usize] = node_ref;
                Ok(())
            }
            NodeKind::Node256 => {
                let mut node256 = self.node256.write();
                let node = node256.get_mut(parent_ref)?;
                let slot = key as usize;

                ensure!(node.children[slot].kind != NodeKind::Empty);

                node.children[slot] = node_ref;
                Ok(())
            }
            _ => unreachable!(),
        }
    }

    fn is_full(&self, node_ref: NodeRef) -> anyhow::Result<bool> {
        match node_ref.kind {
            NodeKind::Node4 => {
                let nodes = self.node4.read();
                let node = nodes.get(node_ref)?;
                Ok(node.count as usize == node.children.len())
            }
            NodeKind::Node16 => {
                let nodes = self.node16.read();
                let node = nodes.get(node_ref)?;
                Ok(node.count as usize == node.children.len())
            }
            NodeKind::Node48 => {
                let nodes = self.node48.read();
                let node = nodes.get(node_ref)?;
                Ok(node.count as usize == node.children.len())
            }
            NodeKind::Node256 => {
                let nodes = self.node256.read();
                let node = nodes.get(node_ref)?;
                Ok(node.count as usize == node.children.len())
            }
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
        let grown_ref = match node_ref.kind {
            NodeKind::Node4 => {
                let nodes = self.node4.read();
                let node = nodes.get(node_ref)?;
                let grown = Node16::from_node4(*node);
                self.node16.write().add(grown, self)?
            }
            NodeKind::Node16 => {
                let nodes = self.node16.read();
                let node = nodes.get(node_ref)?;
                let grown = Node48::from_node16(*node);
                self.node48.write().add(grown, self)?
            }
            NodeKind::Node48 => {
                let nodes = self.node48.read();
                let node = nodes.get(node_ref)?;
                let grown = Node256::from_node48(*node);
                self.node256.write().add(grown, self)?
            }
            _ => unreachable!(),
        };

        Ok(grown_ref)
    }

    fn grow_leaf<H: BlockHeader>(&self, leaf_ref: NodeRef) -> Result<NodeRef> {
        match leaf_ref.kind {
            NodeKind::Leaf64 => {
                let leaves = self.leaf64.read();
                let leaf = leaves.get(leaf_ref)?;
                let grown = Leaf256::grow_from::<H, _>(leaf)?;
                self.leaf256.write().add(grown, self)
            }
            NodeKind::Leaf256 => {
                let leaves = self.leaf256.read();
                let leaf = leaves.get(leaf_ref)?;
                let grown = Leaf1K::grow_from::<H, _>(leaf)?;
                self.leaf1k.write().add(grown, self)
            }
            NodeKind::Leaf1K => {
                let leaves = self.leaf1k.read();
                let leaf = leaves.get(leaf_ref)?;
                let grown = Leaf4K::grow_from::<H, _>(leaf)?;
                self.leaf4k.write().add(grown, self)
            }
            NodeKind::Leaf4K => self.split_leaf::<H>(leaf_ref),
            _ => unreachable!(),
        }
    }

    fn with_leaf<R>(&self, node_ref: NodeRef, f: impl FnOnce(&UnsizedLeaf) -> R) -> Result<R> {
        match node_ref.kind {
            NodeKind::Leaf64 => {
                let buf = self.leaf64.read();
                Ok(f(buf.get(node_ref)?))
            }
            NodeKind::Leaf256 => {
                let buf = self.leaf256.read();
                Ok(f(buf.get(node_ref)?))
            }
            NodeKind::Leaf1K => {
                let buf = self.leaf1k.read();
                Ok(f(buf.get(node_ref)?))
            }
            NodeKind::Leaf4K => {
                let buf = self.leaf4k.read();
                Ok(f(buf.get(node_ref)?))
            }
            _ => unreachable!(),
        }
    }

    fn with_leaf_mut<R>(
        &self,
        node_ref: NodeRef,
        f: impl FnOnce(&mut UnsizedLeaf) -> R,
    ) -> Result<R> {
        match node_ref.kind {
            NodeKind::Leaf64 => {
                let mut buf = self.leaf64.write();
                Ok(f(buf.get_mut(node_ref)?))
            }
            NodeKind::Leaf256 => {
                let mut buf = self.leaf256.write();
                Ok(f(buf.get_mut(node_ref)?))
            }
            NodeKind::Leaf1K => {
                let mut buf = self.leaf1k.write();
                Ok(f(buf.get_mut(node_ref)?))
            }
            NodeKind::Leaf4K => {
                let mut buf = self.leaf4k.write();
                Ok(f(buf.get_mut(node_ref)?))
            }
            _ => unreachable!(),
        }
    }

    fn branch_from_blocks(&self, children: SmallVec<[(u8, NodeRef); 4]>) -> Result<NodeRef> {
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

                let n4 = Node4::new(count as u8, keys, child_slots);
                self.node4.write().add(n4, self)
            }
            5..=16 => {
                let mut keys = [0; 16];
                let mut child_slots = [NodeRef::default(); 16];

                for (index, (key, child_ref)) in children.into_iter().enumerate() {
                    keys[index] = key;
                    child_slots[index] = child_ref;
                }

                let n16 = Node16::new(count as u8, keys, child_slots);
                self.node16.write().add(n16, self)
            }
            17..=48 => {
                let mut keys = [u8::MAX; 256];
                let mut child_slots = [NodeRef::default(); 48];

                for (index, (key, child_ref)) in children.into_iter().enumerate() {
                    keys[key as usize] = index as u8;
                    child_slots[index] = child_ref;
                }

                let n48 = Node48::new(count as u8, keys, child_slots);
                self.node48.write().add(n48, self)
            }
            49..=256 => {
                let mut child_slots = [NodeRef::default(); 256];

                for (key, child_ref) in children {
                    child_slots[key as usize] = child_ref;
                }

                let n256 = Node256::new(count as u16, child_slots);
                self.node256.write().add(n256, self)
            }
            _ => unreachable!(),
        }
    }

    // Build a prefix chain above `child`
    fn make_prefix(&self, bytes: &[u8], child: NodeRef) -> Result<NodeRef> {
        let mut next = child;
        for chunk in bytes.rchunks(Prefix::CAP) {
            let prefix = Prefix::new(chunk, next);
            next = self.prefixes.write().add(prefix, self)?;
        }

        Ok(next)
    }

    // Replace the old child with new one, retrurning the root.
    fn attach(&self, parent: Parent, child: NodeRef, root: NodeRef) -> Result<NodeRef> {
        match parent {
            Parent::Root => Ok(child),
            Parent::Inner(edge) => {
                self.insert_node(edge, child)?;
                Ok(root)
            }
            Parent::Prefix(prefix_ref) => {
                if child.kind == NodeKind::Prefix {
                    let child_prefix = *self.prefixes.read().get(child)?;

                    // Merge consecutive prefixes if possible
                    let merged = {
                        let mut prefixes = self.prefixes.write();
                        let parent_prefix = prefixes.get_mut(prefix_ref)?;
                        let len = parent_prefix.len as usize;
                        let total = len + child_prefix.len as usize;

                        if total <= Prefix::CAP {
                            parent_prefix.data[len..total].copy_from_slice(child_prefix.bytes());
                            parent_prefix.len = total as u8;
                            parent_prefix.child = child_prefix.child;
                            true
                        } else {
                            parent_prefix.child = child;
                            false
                        }
                    };

                    if merged {
                        self.to_remove.lock().push(child);
                    }

                    return Ok(root);
                }

                self.prefixes.write().get_mut(prefix_ref)?.child = child;
                Ok(root)
            }
        }
    }

    fn split_prefix(
        &self,
        prefix_ref: NodeRef,
        new_byte: u8,
        shared_len: usize,
    ) -> Result<NodeRef> {
        let prefix = *self.prefixes.read().get(prefix_ref)?;
        let bytes = prefix.bytes();

        let old_byte = bytes[shared_len];
        let old_tail = self.make_prefix(&bytes[shared_len + 1..], prefix.child)?;

        let mut branch = self.node4.write().add(Node4::default(), self)?;
        branch = self.insert_child(Edge::new(branch, old_byte), old_tail)?;

        let new_leaf = self.leaf64.write().add(Leaf64::default(), self)?;
        branch = self.insert_child(Edge::new(branch, new_byte), new_leaf)?;

        self.make_prefix(&bytes[..shared_len], branch)
    }

    async fn update_term_info(
        &self,
        leaf_ref: NodeRef,
        suffix: &[u8],
        doc_id: u64,
        freq: u32,
    ) -> Result<bool> {
        ensure!(suffix.len() <= u8::MAX as usize);

        let (existing_term, insert_at) = {
            match leaf_ref.kind {
                NodeKind::Leaf64 => {
                    let leaves = self.leaf64.read();
                    self.find_term(leaves.get(leaf_ref)?, suffix)?
                }
                NodeKind::Leaf256 => {
                    let leaves = self.leaf256.read();
                    self.find_term(leaves.get(leaf_ref)?, suffix)?
                }
                NodeKind::Leaf1K => {
                    let leaves = self.leaf1k.read();
                    self.find_term(leaves.get(leaf_ref)?, suffix)?
                }
                NodeKind::Leaf4K => {
                    let leaves = self.leaf4k.read();
                    self.find_term(leaves.get(leaf_ref)?, suffix)?
                }
                _ => unreachable!(),
            }
        };

        let info_ref = match existing_term {
            Some((_, header)) => header.info,
            None => match self.insert_term(leaf_ref, suffix, insert_at)? {
                Some(info_ref) => info_ref,
                None => return Ok(false),
            },
        };

        let info = *self.term_infos.read().get(info_ref)?;
        let postings = self.update_postings(info, doc_id, freq).await?;

        let mut term_infos = self.term_infos.write();
        *term_infos.get_mut(info_ref)? = TermInfo {
            doc_count: info.doc_count + 1,
            total_freq: info.total_freq + freq,
            max_tf: info.max_tf.max(freq),
            postings,
        };

        Ok(true)
    }

    fn find_term(
        &self,
        leaf: &UnsizedLeaf,
        lookup: &[u8],
    ) -> Result<(Option<(usize, TermHeader)>, usize)> {
        let mut insert_at = leaf.count as usize;

        for index in 0..leaf.count as usize {
            let header: TermHeader = read_block_header(leaf, index)?;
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
        let header_len = size_of::<TermHeader>();

        let Some((count, suffix_start, suffix_end)) = self.with_leaf(leaf_ref, |leaf| {
            let count = leaf.count as usize;
            if leaf.count == u16::MAX {
                return None;
            }

            let suffix_end = leaf.suffix_start as usize;
            let Some(suffix_start) = suffix_end.checked_sub(suffix.len()) else {
                return None;
            };

            let headers_end = (count + 1) * header_len;
            if headers_end > suffix_start {
                return None;
            }

            Some((count, suffix_start, suffix_end))
        })?
        else {
            return Ok(None);
        };

        let info = self.term_infos.write().add(TermInfo::default(), self)?;
        let header = TermHeader::new(info, suffix_start as u16, suffix.len() as u16);

        self.with_leaf_mut(leaf_ref, |leaf| {
            leaf.data[suffix_start..suffix_end].copy_from_slice(suffix);
            leaf.suffix_start = suffix_start as u16;

            let header_start = insert_at * header_len;
            let header_end = header_start + header_len;
            let header_shift_end = count * header_len;
            let headers_to_shift = header_start..header_shift_end;
            leaf.data.copy_within(headers_to_shift, header_end);
            leaf.data[header_start..header_end].copy_from_slice(bytes_of(&header));
            leaf.count += 1;
        })?;

        Ok(Some(info))
    }

    fn leaf_or_create(
        &self,
        root: NodeRef,
        bytes: &[u8],
    ) -> Result<(NodeRef, Parent, NodeRef, usize)> {
        ensure!(root.kind != NodeKind::Inline, "cannot walk an inline node");

        let mut root = root;
        if root.kind == NodeKind::Empty {
            root = self.leaf256.write().add(BlockLeaf::default(), self)?;
        }

        // A prefix split rewrites the path above the leaf, so restart the walk
        // from the root rather than reconcile a half-consumed key in place.
        'restart: loop {
            let mut node_ref = root;
            let mut parent = Parent::Root;
            let mut byte_pos = 0;

            loop {
                match node_ref.kind {
                    NodeKind::Leaf4K | NodeKind::Leaf1K | NodeKind::Leaf256 | NodeKind::Leaf64 => {
                        return Ok((root, parent, node_ref, byte_pos));
                    }
                    NodeKind::Prefix => {
                        let prefix = *self.prefixes.read().get(node_ref)?;
                        let rest = &bytes[byte_pos..];
                        let shared = common_len(prefix.bytes(), rest);

                        if shared == prefix.len as usize {
                            parent = Parent::Prefix(node_ref);
                            node_ref = prefix.child;
                            byte_pos += shared;
                        } else {
                            let replacement = self.split_prefix(node_ref, rest[shared], shared)?;
                            root = self.attach(parent, replacement, root)?;
                            self.to_remove.lock().push(node_ref);

                            continue 'restart;
                        }
                    }
                    NodeKind::Node4 | NodeKind::Node16 | NodeKind::Node48 | NodeKind::Node256 => {
                        let key = bytes[byte_pos];

                        let (updated_ref, child_ref, _) =
                            self.child_or_create(Edge::new(node_ref, key), NodeKind::Leaf64)?;

                        if updated_ref != node_ref {
                            root = self.attach(parent, updated_ref, root)?;
                            self.to_remove.lock().push(node_ref);
                        }

                        parent = Parent::Inner(Edge::new(updated_ref, key));
                        node_ref = child_ref;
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
            FieldValue::Int(value) => self.upsert_value::<IntegerHeader>(root, bytes, value),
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
            root = self.attach(parent, updated_ref, root)?;
            self.to_remove.lock().push(leaf_ref);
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
                        leaf.data[header_range].copy_from_slice(bytes_of(&header));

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
            let Some(suffix_start) = suffix_end.checked_sub(lookup.len()) else {
                return Ok(false);
            };

            let old_headers_end = count * header_len;
            let new_headers_end = old_headers_end + header_len;
            if new_headers_end > suffix_start {
                return Ok(false);
            }

            let header = H::new(value, suffix_start as u16, u16::from(lookup_len));
            let header_start = insert_at * header_len;
            let header_end = header_start + header_len;
            let header_shift = header_start..old_headers_end;
            leaf.data.copy_within(header_shift, header_end);
            leaf.data[header_start..header_end].copy_from_slice(bytes_of(&header));
            leaf.data[suffix_start..suffix_end].copy_from_slice(lookup);
            leaf.suffix_start = header.offset();
            leaf.count += 1;

            Ok(true)
        })?
    }

    fn split_leaf<H: BlockHeader>(&self, leaf_ref: NodeRef) -> Result<NodeRef> {
        ensure!(leaf_ref.kind == NodeKind::Leaf4K);

        fn pack_leaf<H: BlockHeader, const CAP: usize>(partition: Partition<H>) -> SizedLeaf<CAP> {
            let header_len = size_of::<H>();

            let mut leaf = SizedLeaf::empty();
            leaf.count = partition.entries.len() as u16;

            let mut suffix_start = CAP;
            for (index, (mut header, suffix)) in partition.entries.into_iter().enumerate() {
                let suffix_end = suffix_start;
                suffix_start -= suffix.len();
                leaf.data[suffix_start..suffix_end].copy_from_slice(&suffix);

                header.set_suffix(suffix_start as u16, suffix.len() as u16);
                let header_start = index * header_len;
                leaf.data[header_start..header_start + header_len]
                    .copy_from_slice(bytes_of(&header));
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
        })??;

        let children: SmallVec<[(u8, NodeRef); 4]> =
            Result::from_iter(partitions.into_iter().map(|(key, partition)| {
                let leaf_ref = match partition.size_bytes {
                    0..=60 => {
                        let leaf = pack_leaf(partition);
                        self.leaf64.write().add(leaf, self)
                    }
                    61..=252 => {
                        let leaf = pack_leaf(partition);
                        self.leaf256.write().add(leaf, self)
                    }
                    253..=1020 => {
                        let leaf = pack_leaf(partition);
                        self.leaf1k.write().add(leaf, self)
                    }
                    1021..=4092 => {
                        let leaf = pack_leaf(partition);
                        self.leaf4k.write().add(leaf, self)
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
    async fn update_postings(&self, info: TermInfo, doc_id: u64, freq: u32) -> Result<NodeRef> {
        let root = match info.postings.get_inline() {
            Some(inline_id) if inline_id == doc_id => NodeRef::default(),
            Some(inline_id) => self.set_value(
                NodeRef::default(),
                &inline_id.to_be_bytes(),
                FieldValue::Int(info.total_freq),
            )?,
            None => info.postings,
        };

        if root.kind == NodeKind::Empty {
            if let Some(inline_ref) = NodeRef::inline(doc_id) {
                return Ok(inline_ref);
            }
        }

        self.set_value(root, &doc_id.to_be_bytes(), FieldValue::Int(freq))
    }

    async fn set_doc_length(&self, doc_id: u64, len: u32) -> Result<()> {
        let old_root = self.get_root("docs")?;
        let root = self.set_value(old_root, &doc_id.to_be_bytes(), FieldValue::Int(len))?;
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
            NodeKind::Node4 => {
                let mut node4 = self.node4.write();
                node4.add(Node4::default(), self)?
            }
            NodeKind::Leaf64 => {
                let mut leaves = self.leaf64.write();
                leaves.add(BlockLeaf::default(), self)?
            }
            _ => unreachable!(),
        };

        let updated_ref = self.insert_child(edge, child_ref)?;

        Ok((updated_ref, child_ref, true))
    }

    async fn upsert(&self, doc_id: u64, doc: &str) -> Result<()> {
        self.add(doc_id, doc).await
    }

    async fn _remove(&self, _doc_id: u64) -> Result<()> {
        todo!("If the doc exists remove all it's contribution")
    }

    // TODO: CAS
    pub async fn add(&self, doc_id: u64, doc: &str) -> Result<()> {
        let tokens = tokenize(doc);

        let old_root = self.get_root("text")?;
        let mut new_root = match old_root.kind {
            NodeKind::Empty => {
                let leaf_ref = Leaf4K::default();
                self.leaf4k.write().add(leaf_ref, &self)?
            }
            _ => old_root,
        };

        let mut len = 0_u32;
        for (token, freq) in tokens {
            let mut key = token.into_bytes();
            key.push(TERM_SENTINEL);
            let bytes = key.as_slice();

            let mut node_ref = new_root;
            let mut parent = Parent::Root;
            let mut pos = 0;
            loop {
                match node_ref.kind {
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

                        let updated_ref = self.grow_leaf::<TermHeader>(node_ref)?;
                        new_root = self.attach(parent, updated_ref, new_root)?;

                        if node_ref != old_root {
                            self.to_remove.lock().push(node_ref);
                        }

                        let path_changed = updated_ref.kind == NodeKind::Prefix;
                        if path_changed {
                            node_ref = new_root;
                            parent = Parent::Root;
                            pos = 0;
                        } else {
                            node_ref = updated_ref;
                        }
                    }
                    NodeKind::Prefix => {
                        let prefix = *self.prefixes.read().get(node_ref)?;
                        let rest = &bytes[pos..];
                        let shared = common_len(prefix.bytes(), rest);

                        if shared == prefix.len as usize {
                            parent = Parent::Prefix(node_ref);
                            node_ref = prefix.child;
                            pos += shared;
                        } else {
                            let replacement = self.split_prefix(node_ref, rest[shared], shared)?;
                            new_root = self.attach(parent, replacement, new_root)?;

                            if node_ref != old_root {
                                self.to_remove.lock().push(node_ref);
                            }

                            // The path above the leaf changed; restart the walk.
                            node_ref = new_root;
                            parent = Parent::Root;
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
                            new_root = self.attach(parent, updated_ref, new_root)?;

                            if node_ref != old_root {
                                self.to_remove.lock().push(node_ref);
                            }
                        }

                        node_ref = child_ref;
                        pos += 1;
                        parent = Parent::Inner(Edge::new(updated_ref, key));
                    }
                    NodeKind::Empty => anyhow::bail!("empty node in the term tree"),
                    NodeKind::Inline => anyhow::bail!("inlined posting in the term tree"),
                    NodeKind::TermInfo => anyhow::bail!("term info in the term tree"),
                }
            }

            len = match len.checked_add(freq) {
                Some(len) => len,
                None => anyhow::bail!("document length overflow"),
            };
        }

        self.set_doc_length(doc_id, len).await?;
        self.update_header(new_root, len)?;

        // Empty nodes are not allocated
        if new_root != old_root && old_root.kind != NodeKind::Empty {
            self.to_remove.lock().push(old_root);
        }

        Ok(())
    }

    fn update_header(&self, text_root: NodeRef, len: u32) -> Result<()> {
        {
            let mut header = self.header.write();

            let doc_count = match header.doc_count.checked_add(1) {
                Some(count) => count,
                None => anyhow::bail!("document count overflow"),
            };

            let token_count = match header.token_count.checked_add(len) {
                Some(count) => count,
                None => anyhow::bail!("token count overflow"),
            };

            header.doc_count = doc_count;
            header.token_count = token_count;
        }

        self.set_root("text", text_root)?;
        Ok(())
    }

    fn get_active_readers(&self) -> usize {
        self.active_readers
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    async fn remove_nodes(&self) -> Result<()> {
        if self.get_active_readers() != 0 {
            return Ok(());
        }

        let mut to_remove = self.to_remove.lock();
        if to_remove.is_empty() {
            return Ok(());
        }

        while let Some(&node_ref) = to_remove.last() {
            match node_ref.kind {
                NodeKind::Node4 => self.node4.write().remove(node_ref)?,
                NodeKind::Node16 => self.node16.write().remove(node_ref)?,
                NodeKind::Node48 => self.node48.write().remove(node_ref)?,
                NodeKind::Node256 => self.node256.write().remove(node_ref)?,
                NodeKind::Leaf64 => self.leaf64.write().remove(node_ref)?,
                NodeKind::Leaf256 => self.leaf256.write().remove(node_ref)?,
                NodeKind::Leaf1K => self.leaf1k.write().remove(node_ref)?,
                NodeKind::Leaf4K => self.leaf4k.write().remove(node_ref)?,
                NodeKind::Prefix => self.prefixes.write().remove(node_ref)?,
                NodeKind::TermInfo => self.term_infos.write().remove(node_ref)?,
                NodeKind::Empty => anyhow::bail!("cannot remove an empty node"),
                NodeKind::Inline => anyhow::bail!("cannot remove an inlined posting"),
            }

            to_remove.pop();
        }

        Ok(())
    }

    pub async fn update(&self, args: Arc<Args>) -> Result<()> {
        let _guard = self.update_guard.lock().await;

        let mut cursor = wal::read_sequence(&self.io, &args.wal_dir, "cursor").await?;
        let next_id = wal::read_sequence(&self.io, &args.wal_dir, "next_id").await?;
        let total = (next_id - cursor) as usize;
        let started = Instant::now();
        let mut last_info = Instant::now();

        if total > 0 {
            tracing::info!(total, "Indexing documents");
        }

        let mut processed = 0usize;
        while cursor < next_id {
            let doc = wal::read_document(&self.io, &args.wal_dir, cursor).await?;

            self.upsert(doc.id, &doc.text).await?;
            self.remove_nodes().await?;

            cursor = match cursor.checked_add(1) {
                Some(c) => c,
                None => bail!("WAL document id overflow"),
            };

            wal::write_sequence(&self.io, &args.wal_dir, "cursor", cursor).await?;
            processed += 1;

            if last_info.elapsed().as_secs() >= 1 || processed == total {
                let percent = processed as f64 / total as f64 * 100.0;

                tracing::info!(
                    processed,
                    total,
                    percent = %format_args!("{:.2}", percent),
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "Documents indexed"
                );

                last_info = Instant::now();
            }
        }

        self.remove_nodes().await?;

        Ok(())
    }

    fn get_term_info(&self, term: &str) -> Result<Option<TermInfo>> {
        let Some(header) = self.get_term_header(term)? else {
            return Ok(None);
        };

        Ok(Some(*self.term_infos.read().get(header.info)?))
    }

    fn get_term_header(&self, s: &str) -> Result<Option<TermHeader>> {
        let mut key = s.as_bytes().to_vec();
        key.push(TERM_SENTINEL);
        let b = key.as_slice();
        let mut node_ref = self.get_root("text")?;

        let mut pos = 0;
        loop {
            match node_ref.kind {
                NodeKind::Leaf64 | NodeKind::Leaf256 | NodeKind::Leaf1K | NodeKind::Leaf4K => {
                    return self.with_leaf(node_ref, |leaf| {
                        for i in 0..leaf.count as usize {
                            let header: TermHeader = read_block_header(leaf, i)?;
                            let suffix = leaf.suffix(header.offset, header.len as usize);

                            if suffix == &b[pos..] {
                                return Ok(Some(header));
                            }
                        }

                        return Ok(None);
                    })?;
                }
                NodeKind::Prefix => {
                    let prefix = *self.prefixes.read().get(node_ref)?;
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
        let header = self.header.read();
        f32::ln(header.doc_count as f32 / token_doc_count as f32)
    }

    pub fn search(&self, query: &str, k: usize) -> Result<MinHeap<ScoredDoc>> {
        let started_at = Instant::now();
        let tokens = tokenize(query);

        let mut cursors = SmallVec::<[TokenCursor; 4]>::new();
        for (token, _) in &tokens {
            if let Some(info) = self.get_term_info(token)? {
                cursors.push(TokenCursor::new(info, self)?);
            }
        }

        let mut hits: MinHeap<ScoredDoc> = MinHeap::new(k);

        loop {
            cursors.sort_by_key(|cursor| cursor.current.map(|posting| posting.doc_id));

            let min = if hits.len() == k {
                hits.peek().map_or(0.0, |doc| doc.score)
            } else {
                f32::NEG_INFINITY
            };

            let mut max_sum = 0.0;
            let mut pivot: Option<u64> = None;
            for cursor in &cursors {
                let Some(posting) = cursor.current else {
                    continue;
                };

                max_sum += cursor.info.max_tf as f32 * cursor.idf;
                if max_sum > min {
                    pivot = Some(posting.doc_id);
                    break;
                }
            }

            let Some(pivot) = pivot else {
                break;
            };

            let mut did_seek = false;
            for cursor in &mut cursors {
                let Some(posting) = cursor.current else {
                    continue;
                };

                if posting.doc_id < pivot {
                    cursor.seek(pivot)?;
                    did_seek = true;
                }
            }

            if did_seek {
                continue;
            }

            let mut score = 0.0;
            for cursor in &mut cursors {
                let Some(posting) = cursor.current else {
                    continue;
                };

                if posting.doc_id != pivot {
                    break;
                }

                score += posting.tf as f32 * cursor.idf;
                cursor.advance()?;
            }

            hits.push(ScoredDoc::new(pivot, score));
        }

        let elapsed_micros = started_at.elapsed().as_micros();
        tracing::info!(elapsed_micros, query, "Search");

        Ok(hits)
    }

    fn get_root(&self, key: &str) -> Result<NodeRef> {
        let Some(root) = self.header.read().roots.fields.get(key).cloned() else {
            bail!("Root not found");
        };

        Ok(root)
    }

    fn set_root(&self, key: &str, node_ref: NodeRef) -> Result<()> {
        let mut header = self.header.write();
        let Some(field) = header.roots.fields.get_mut(key) else {
            bail!("Root not found");
        };

        *field = node_ref;
        Ok(())
    }
}
