//! Exercise the RL-8 device with allocation counting isolated to this test binary.
use bubbleton::{builtin, model::BUILTIN_8};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! { static CALLS: Cell<usize> = const { Cell::new(0) }; }

struct Counter;

// SAFETY: all pointer and layout arguments pass directly through to System.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        CALLS.with(|c| c.set(c.get() + 1));
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counter = Counter;

#[test]
fn compressor_process_never_allocates_or_frees() {
    let (_, dev) = builtin::create(BUILTIN_8).unwrap();
    dev.prepare(48000.0, 128);
    let mut l = [0.9; 128];
    let mut r = [-0.7; 128];
    CALLS.set(0);
    dev.process(&mut l, &mut r);
    // Switch ratio to NUKE, enable Dist 3 and sidechain HP mid-stream.
    dev.params()[4].set(7.0);
    dev.params()[5].set(2.0);
    dev.params()[6].set(1.0);
    dev.process(&mut l, &mut r);
    assert_eq!(CALLS.get(), 0);
}
