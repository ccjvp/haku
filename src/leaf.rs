use super::{
    page_store::NodeLayout,
    node::{NodeKind, NodeRef},
};
use anyhow::{Result, ensure};
use bytemuck::{CheckedBitPattern, NoUninit, Pod, Zeroable};
use smallvec::SmallVec;

#[derive(Clone, Copy, Debug, CheckedBitPattern, NoUninit)]
#[repr(C)]
pub struct IntegerItem {
    pub value: u32,
    pub offset: u16,
    pub len: u16,
}

// A fixed-size item for a value stored in a block leaf,
// pointing at the key suffix that completes its lookup
pub trait BlockItem: CheckedBitPattern + NoUninit {
    type Value: Copy;
    type Header: Pod;
    const ITEMS_START: usize = size_of::<Self::Header>();

    fn item_start(index: usize) -> usize {
        Self::ITEMS_START + index * size_of::<Self>()
    }

    fn new(value: Self::Value, offset: u16, len: u16) -> Self;
    fn offset(&self) -> u16;
    fn set_offset(&mut self, offset: u16);
    fn len(&self) -> u16;
    fn set_suffix(&mut self, offset: u16, len: u16);
}

impl BlockItem for IntegerItem {
    type Value = u32;
    type Header = f32;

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
pub struct TermItem {
    pub info: NodeRef,
    pub offset: u16,
    pub len: u16,
}

impl BlockItem for TermItem {
    type Value = NodeRef;
    type Header = ();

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

#[derive(Clone, Copy)]
#[repr(C)]
pub struct BlockLeaf<D: ?Sized> {
    pub count: u16,
    pub suffix_start: u16,
    // Items grow from the end of the optional leaf header and
    // suffixes which complete lookups from the back
    pub data: D,
}

pub type UnsizedLeaf = BlockLeaf<[u8]>;

impl UnsizedLeaf {
    pub fn header<I: BlockItem>(&self) -> I::Header {
        bytemuck::pod_read_unaligned(&self.data[..I::ITEMS_START])
    }

    pub fn set_header<I: BlockItem>(&mut self, header: I::Header) {
        self.data[..I::ITEMS_START].copy_from_slice(bytemuck::bytes_of(&header));
    }

    pub fn suffix(&self, offset: u16, len: usize) -> &[u8] {
        assert!(offset >= self.suffix_start);
        let start = offset as usize;
        &self.data[start..start + len]
    }
}

pub fn read_block_item<I: BlockItem>(leaf: &UnsizedLeaf, index: usize) -> Result<I> {
    ensure!(index < leaf.count as usize,);

    let start = I::item_start(index);
    let end = start + size_of::<I>();

    match bytemuck::checked::try_pod_read_unaligned(&leaf.data[start..end]) {
        Ok(item) => Ok(item),
        Err(error) => anyhow::bail!("invalid block item: {error:?}"),
    }
}

pub type SizedLeaf<const CAP: usize> = BlockLeaf<[u8; CAP]>;

impl<const CAP: usize> SizedLeaf<CAP> {
    pub const CAPACITY: usize = CAP;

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

    pub fn empty() -> Self {
        Self::new(0, Self::CAP_U16)
    }

    pub fn grow_from<H: BlockItem, const SRC: usize>(source: &SizedLeaf<SRC>) -> Result<Self> {
        ensure!(CAP > SRC);
        let growth = (CAP - SRC) as u16;
        let mut grown = Self::new(source.count, source.suffix_start + growth);

        grown.data[..H::ITEMS_START].copy_from_slice(&source.data[..H::ITEMS_START]);
        for index in 0..source.count as usize {
            let mut item: H = read_block_item(source, index)?;
            item.set_offset(item.offset() + growth);

            let item_start = H::item_start(index);
            let item_range = item_start..item_start + size_of::<H>();
            grown.data[item_range].copy_from_slice(bytemuck::bytes_of(&item));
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

pub type Leaf64 = SizedLeaf<60>;
pub type Leaf256 = SizedLeaf<252>;
pub type Leaf1K = SizedLeaf<1020>;
pub type Leaf4K = SizedLeaf<4092>;

// SAFETY: These repr(C) leaves contain only integers and byte arrays.
// The size checks rule out padding.
const _: () = {
    assert!(size_of::<Leaf64>() == 64);
    assert!(size_of::<Leaf256>() == 256);
    assert!(size_of::<Leaf1K>() == 1024);
    assert!(size_of::<Leaf4K>() == 4096);
};

unsafe impl Zeroable for Leaf64 {}
unsafe impl Pod for Leaf64 {}
unsafe impl Zeroable for Leaf256 {}
unsafe impl Pod for Leaf256 {}
unsafe impl Zeroable for Leaf1K {}
unsafe impl Pod for Leaf1K {}
unsafe impl Zeroable for Leaf4K {}
unsafe impl Pod for Leaf4K {}

pub type Suffix = SmallVec<[u8; 16]>;

pub struct Partition<H> {
    pub size_bytes: usize,
    pub entries: SmallVec<[(H, Suffix); 4]>,
}

impl NodeLayout for Leaf64 {
    const KIND: NodeKind = NodeKind::Leaf64;
}

impl NodeLayout for Leaf256 {
    const KIND: NodeKind = NodeKind::Leaf256;
}

impl NodeLayout for Leaf1K {
    const KIND: NodeKind = NodeKind::Leaf1K;
}

impl NodeLayout for Leaf4K {
    const KIND: NodeKind = NodeKind::Leaf4K;
}
