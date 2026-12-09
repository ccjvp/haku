use super::{
    allocator::NodeLayout,
    node::{NodeKind, NodeRef},
};
use anyhow::{Result, ensure};
use bytemuck::{CheckedBitPattern, NoUninit, Pod, Zeroable};
use smallvec::SmallVec;

#[derive(Clone, Copy, Debug, CheckedBitPattern, NoUninit)]
#[repr(C)]
pub struct IntegerHeader {
    pub value: u32,
    pub offset: u16,
    pub len: u16,
}

// A fixed-size header for a value stored in a block leaf,
// pointing at the key suffix that completes its lookup
pub trait BlockHeader: CheckedBitPattern + NoUninit {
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
pub struct TermHeader {
    pub info: NodeRef,
    pub offset: u16,
    pub len: u16,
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

#[derive(Clone, Copy)]
#[repr(C)]
pub struct BlockLeaf<D: ?Sized> {
    pub count: u16,
    pub suffix_start: u16,
    // Headers grow from the start of `data` and
    // suffixes which complete lookups from the back
    pub data: D,
}

pub type UnsizedLeaf = BlockLeaf<[u8]>;

impl UnsizedLeaf {
    pub fn suffix(&self, offset: u16, len: usize) -> &[u8] {
        assert!(offset >= self.suffix_start);
        let start = usize::from(offset);
        &self.data[start..start + len]
    }
}

pub fn read_block_header<T: CheckedBitPattern>(leaf: &UnsizedLeaf, index: usize) -> Result<T> {
    ensure!(index < leaf.count as usize,);

    let header_len = size_of::<T>();
    let start = index * header_len;
    let end = start + header_len;

    match bytemuck::checked::try_pod_read_unaligned(&leaf.data[start..end]) {
        Ok(header) => Ok(header),
        Err(error) => anyhow::bail!("invalid block header: {error:?}"),
    }
}

pub type SizedLeaf<const CAP: usize> = BlockLeaf<[u8; CAP]>;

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

    pub fn empty() -> Self {
        Self::new(0, Self::CAP_U16)
    }

    pub fn grow_from<H: BlockHeader, const SRC: usize>(source: &SizedLeaf<SRC>) -> Result<Self> {
        ensure!(CAP > SRC);
        let growth = (CAP - SRC) as u16;
        let mut grown = Self::new(source.count, source.suffix_start + growth);

        for index in 0..source.count as usize {
            let mut header: H = read_block_header(source, index)?;
            header.set_offset(header.offset() + growth);

            let header_size = size_of::<H>();
            let header_start = index * header_size;
            let header_range = header_start..header_start + header_size;
            let bytes = bytemuck::bytes_of(&header);
            grown.data[header_range].copy_from_slice(bytes)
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
