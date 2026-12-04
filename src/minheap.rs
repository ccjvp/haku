use smallvec::SmallVec;

const DEFAULT_CAPACITY: usize = 16;

/// A fixed-capacity min-heap that retains the largest values inserted.
pub struct MinHeap<T> {
    values: SmallVec<[T; DEFAULT_CAPACITY]>,
    capacity: usize,
}

impl<T: Ord> MinHeap<T> {
    pub fn new(capacity: usize) -> Self {
        Self {
            values: SmallVec::with_capacity(capacity),
            capacity,
        }
    }

    /// Returns whether the value was inserted.
    pub fn push(&mut self, value: T) -> bool {
        if self.is_full() {
            if self.peek().is_some_and(|min| &value > min) {
                self.values[0] = value;
                self.sift_down();

                return true;
            }

            return false;
        }

        let mut child = self.len();
        self.values.push(value);

        while child > 0 {
            let parent = (child - 1) / 2;

            if self.values[parent] <= self.values[child] {
                break;
            }

            self.values.swap(parent, child);
            child = parent;
        }

        true
    }

    pub fn peek(&self) -> Option<&T> {
        self.values.first()
    }

    pub fn pop(&mut self) -> Option<T> {
        if self.is_empty() {
            return None;
        }

        let min = self.values.swap_remove(0);
        self.sift_down();

        Some(min)
    }

    /// Returns the values in heap order, not sorted order.
    pub fn as_slice(&self) -> &[T] {
        self.values.as_slice()
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn is_full(&self) -> bool {
        self.len() == self.capacity()
    }

    pub fn clear(&mut self) {
        self.values.clear();
    }

    fn sift_down(&mut self) {
        let len = self.len();

        let mut parent = 0;
        while parent < len / 2 {
            let left = 2 * parent + 1;
            let right = left + 1;

            let smaller_child = if right < len && self.values[right] < self.values[left] {
                right
            } else {
                left
            };

            if self.values[parent] <= self.values[smaller_child] {
                break;
            }

            self.values.swap(parent, smaller_child);
            parent = smaller_child;
        }
    }
}
impl<T: Ord> Default for MinHeap<T> {
    fn default() -> Self {
        Self::new(DEFAULT_CAPACITY)
    }
}
