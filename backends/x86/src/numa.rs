//! Linux worker locality. Restrict only new worker threads and only within
//! the affinity inherited from the caller. Leave placement to Linux if
//! topology is unavailable or the system has only one usable node.
use libc::{cpu_set_t, CPU_ISSET, CPU_SET, CPU_SETSIZE, CPU_ZERO};
use std::mem::{size_of, MaybeUninit};

pub struct Nodes(Vec<(cpu_set_t, usize)>);

impl Nodes {
    pub fn detect() -> Option<Self> {
        let mut allowed = MaybeUninit::<cpu_set_t>::zeroed();
        // SAFETY: the kernel writes into an allocated cpu_set_t.
        if unsafe { libc::sched_getaffinity(0, size_of::<cpu_set_t>(), allowed.as_mut_ptr()) } != 0
        {
            return None;
        }
        // SAFETY: initialized by the successful affinity query.
        let allowed = unsafe { allowed.assume_init() };
        let mut nodes = Vec::new();
        let mut paths: Vec<_> = std::fs::read_dir("/sys/devices/system/node")
            .ok()?
            .flatten()
            .map(|e| e.path().join("cpulist"))
            .filter(|p| p.is_file())
            .collect();
        paths.sort();
        for path in paths {
            let list = std::fs::read_to_string(path).ok()?;
            let mut mask = allowed;
            // SAFETY: mask is a valid cpu_set_t. CPU indices below are bounded.
            unsafe { CPU_ZERO(&mut mask) };
            let mut count = 0;
            for range in list.trim().split(',') {
                let (lo, hi) = range.split_once('-').unwrap_or((range, range));
                for cpu in lo.parse::<usize>().ok()?
                    ..=hi.parse::<usize>().ok()?.min(CPU_SETSIZE as usize - 1)
                {
                    // SAFETY: cpu is within the fixed-size masks.
                    unsafe {
                        if CPU_ISSET(cpu, &allowed) {
                            CPU_SET(cpu, &mut mask);
                            count += 1;
                        }
                    }
                }
            }
            if count > 0 {
                nodes.push((mask, count));
            }
        }
        (nodes.len() > 1).then_some(Self(nodes))
    }

    pub fn place_worker(&self, index: usize) {
        let mut slot = index % self.0.iter().map(|(_, n)| n).sum::<usize>();
        for (mask, count) in &self.0 {
            if slot < *count {
                // SAFETY: mask contains only permitted CPUs. PID 0 targets
                // this thread. Failure preserves the inherited affinity.
                unsafe {
                    libc::sched_setaffinity(0, size_of::<cpu_set_t>(), mask);
                }
                return;
            }
            slot -= count;
        }
    }
}
