use super::page_store::NodeLayout;
use anyhow::{Result, bail, ensure};
use bytemuck::{CheckedBitPattern, NoUninit, Pod, Zeroable};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, CheckedBitPattern, NoUninit)]
#[repr(C)]
pub struct TermInfo {
    pub doc_count: u32,
    pub tf: u32,
    pub max_tf: u32,
    pub postings: NodeRef,
}

#[derive(
    Clone,
    Copy,
    PartialEq,
    Eq,
    Debug,
    CheckedBitPattern,
    NoUninit,
    Default,
    Serialize,
    Deserialize,
    Ord,
    PartialOrd,
)]
#[repr(u16)]
pub enum NodeKind {
    #[default]
    Empty = 0,
    Node4 = 1,
    Node16 = 2,
    Node48 = 3,
    Node256 = 4,
    Leaf64 = 5,
    Leaf256 = 6,
    Leaf1K = 7,
    Leaf4K = 8,
    Inline = 9,
    Prefix = 10,
    TermInfo = 11,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LeafKind {
    Leaf64,
    Leaf256,
    Leaf1K,
    Leaf4K,
}

impl NodeKind {
    pub(crate) fn leaf_kind(self) -> Option<LeafKind> {
        match self {
            Self::Leaf64 => Some(LeafKind::Leaf64),
            Self::Leaf256 => Some(LeafKind::Leaf256),
            Self::Leaf1K => Some(LeafKind::Leaf1K),
            Self::Leaf4K => Some(LeafKind::Leaf4K),
            Self::Empty | Self::Node4 | Self::Node16 | Self::Node48 | Self::Node256
            | Self::Inline | Self::Prefix | Self::TermInfo => None,
        }
    }

    pub(crate) fn is_block_leaf(self) -> bool {
        self.leaf_kind().is_some()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Zeroable, Pod, Default, Serialize, Deserialize)]
#[repr(C)]
pub struct NodeRef {
    pub page_id: u32,
    pub generation: u32,
    pub slot: u16,
    kind: u16,
}

#[derive(Clone, Copy)]
pub struct Edge {
    pub node_ref: NodeRef,
    pub key: u8,
}

impl Edge {
    pub fn new(node_ref: NodeRef, key: u8) -> Self {
        Self { node_ref, key }
    }
}

impl NodeRef {
    pub fn new(kind: NodeKind, page_id: u32, generation: u32, slot: u16) -> Self {
        Self {
            page_id,
            generation,
            slot,
            kind: kind as u16,
        }
    }

    pub fn kind(self) -> Result<NodeKind> {
        let bytes = bytemuck::bytes_of(&self.kind);
        match bytemuck::checked::try_from_bytes::<NodeKind>(bytes) {
            Ok(kind) => Ok(*kind),
            Err(error) => bail!("invalid node: {error:?}"),
        }
    }

    pub fn is_kind(self, kind: NodeKind) -> bool {
        self.kind == kind as u16
    }

    pub fn inline(doc_id: u32, generation: u32) -> Option<Self> {
        Some(Self::new(NodeKind::Inline, doc_id, generation, 0))
    }

    pub fn get_inline(&self) -> Option<u32> {
        self.is_kind(NodeKind::Inline).then_some(self.page_id)
    }
}

#[derive(Clone, Copy, Default, CheckedBitPattern, NoUninit)]
#[repr(C)]
pub struct Prefix {
    pub len: u8,
    pub data: [u8; 15],
    pub child: NodeRef,
}

impl Prefix {
    pub const CAP: usize = 15;

    pub fn new(bytes: &[u8], child: NodeRef) -> Self {
        assert!(bytes.len() <= Self::CAP);
        let mut data = [0; Self::CAP];
        data[..bytes.len()].copy_from_slice(bytes);

        Self {
            len: bytes.len() as u8,
            data,
            child,
        }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.data[..self.len as usize]
    }
}

#[derive(Clone, Copy)]
pub enum Parent {
    Inner(Edge),
    Prefix(NodeRef),
}
// The 4-byte count keeps branch slots padding-free. It could be split into a
// narrower count and a short inline prefix to avoid a separate Prefix record.
#[derive(Clone, Copy, Default, Zeroable, Pod)]
#[repr(C)]
pub struct Node4 {
    pub count: u32,
    pub keys: [u8; 4],
    pub children: [NodeRef; 4],
}

impl Node4 {
    pub fn new(count: u32, keys: [u8; 4], children: [NodeRef; 4]) -> Self {
        Self {
            count,
            keys,
            children,
        }
    }

    pub fn child_for(&self, key: u8) -> Option<NodeRef> {
        for i in 0..self.count as usize {
            if self.keys[i] == key {
                return Some(self.children[i]);
            }
        }
        None
    }

    pub fn insert_child(&mut self, key: u8, child: NodeRef) -> Result<()> {
        let count = self.count as usize;
        ensure!(count < self.keys.len());

        let slot = self.keys[..count].partition_point(|&k| k < key);
        ensure!(slot == count || self.keys[slot] != key);

        self.keys.copy_within(slot..count, slot + 1);
        self.children.copy_within(slot..count, slot + 1);
        self.keys[slot] = key;
        self.children[slot] = child;
        self.count += 1;
        Ok(())
    }
}

#[derive(Clone, Copy, Default, Zeroable, Pod)]
#[repr(C)]
pub struct Node16 {
    pub count: u32,
    pub keys: [u8; 16],
    pub children: [NodeRef; 16],
}

impl Node16 {
    pub fn from_node4(node: &Node4) -> Self {
        let count = node.count as usize;

        let mut keys = [0; 16];
        keys[..count].copy_from_slice(&node.keys[..count]);

        let mut children = [NodeRef::default(); 16];
        children[..count as usize].copy_from_slice(&node.children[..count]);

        Self::new(node.count, keys, children)
    }

    pub fn new(count: u32, keys: [u8; 16], children: [NodeRef; 16]) -> Self {
        Self {
            count,
            keys,
            children,
        }
    }

    pub fn child_for(&self, key: u8) -> Option<NodeRef> {
        for i in 0..self.count as usize {
            if self.keys[i] == key {
                return Some(self.children[i]);
            }
        }
        None
    }

    pub fn insert_child(&mut self, key: u8, child: NodeRef) -> Result<()> {
        let count = self.count as usize;
        ensure!(count < self.keys.len());

        let slot = self.keys[..count].partition_point(|&k| k < key);
        ensure!(slot == count || self.keys[slot] != key);

        self.keys.copy_within(slot..count, slot + 1);
        self.children.copy_within(slot..count, slot + 1);
        self.keys[slot] = key;
        self.children[slot] = child;
        self.count += 1;

        Ok(())
    }
}

#[derive(Clone, Copy, Zeroable, Pod)]
#[repr(C)]
pub struct Node48 {
    pub count: u32,
    pub keys: [u8; 256],
    pub children: [NodeRef; 48],
}

impl Node48 {
    pub fn from_node16(node: &Node16) -> Self {
        let count = node.count as usize;

        let mut keys = [u8::MAX; 256];
        let mut children = [NodeRef::default(); 48];
        for i in 0..count {
            let key = node.keys[i] as usize;
            keys[key] = i as u8;
            children[i] = node.children[i];
        }

        Self::new(node.count, keys, children)
    }

    pub fn new(count: u32, keys: [u8; 256], children: [NodeRef; 48]) -> Self {
        Self {
            count,
            keys,
            children,
        }
    }

    pub fn child_for(&self, key: u8) -> Option<NodeRef> {
        let child_i = self.keys[key as usize];
        if child_i != u8::MAX {
            Some(self.children[child_i as usize])
        } else {
            None
        }
    }

    pub fn insert_child(&mut self, key: u8, child: NodeRef) -> Result<()> {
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

#[derive(Clone, Copy, Zeroable, Pod)]
#[repr(C)]
pub struct Node256 {
    pub count: u32,
    pub children: [NodeRef; 256],
}

impl Node256 {
    pub fn from_node48(node: &Node48) -> Self {
        let mut children = [NodeRef::default(); 256];

        for (byte, key) in node.keys.iter().copied().enumerate() {
            if key != u8::MAX {
                children[byte] = node.children[key as usize];
            }
        }

        Self::new(node.count, children)
    }

    pub fn new(count: u32, children: [NodeRef; 256]) -> Self {
        Self { count, children }
    }

    #[inline(always)]
    pub fn child_for(&self, key: u8) -> Option<NodeRef> {
        let child = self.children[key as usize];
        (!child.is_kind(NodeKind::Empty)).then_some(child)
    }

    pub fn insert_child(&mut self, key: u8, child: NodeRef) -> Result<()> {
        let slot = key as usize;
        ensure!(self.children[slot].is_kind(NodeKind::Empty));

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

impl NodeLayout for Node4 {
    const KIND: NodeKind = NodeKind::Node4;
}

impl NodeLayout for Node16 {
    const KIND: NodeKind = NodeKind::Node16;
}

impl NodeLayout for Node48 {
    const KIND: NodeKind = NodeKind::Node48;
}

impl NodeLayout for Node256 {
    const KIND: NodeKind = NodeKind::Node256;
}

impl NodeLayout for Prefix {
    const KIND: NodeKind = NodeKind::Prefix;
}

impl NodeLayout for TermInfo {
    const KIND: NodeKind = NodeKind::TermInfo;
}
