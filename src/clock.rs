//! Time for the runtime. Nothing reads the system clock directly: robot schedules,
//! decide deadlines and `time.now()` ask a `Clock`. Wall time drives real runs; a virtual
//! clock skips idle waiting for fast deterministic runs; simulation time (M8) will follow
//! the simulator's /clock. Replay feeds the virtual clock the times its trace recorded.
use std::{
    sync::Mutex,
    time::{Duration, Instant},
};

pub trait Clock: Send + Sync {
    /// Time since the clock started.
    fn now(&self) -> Duration;
    /// Block until `t`; return at once when it has passed. A virtual clock jumps to `t`.
    fn wait_until(&self, t: Duration);
    /// Whether waiting really passes wall time, so a deadline can be a timeout.
    fn real(&self) -> bool;
}

pub struct WallClock {
    start: Instant,
}
impl WallClock {
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}
impl Default for WallClock {
    fn default() -> Self {
        Self::new()
    }
}
impl Clock for WallClock {
    fn now(&self) -> Duration {
        self.start.elapsed()
    }
    fn wait_until(&self, t: Duration) {
        let now = self.now();
        if t > now {
            std::thread::sleep(t - now);
        }
    }
    fn real(&self) -> bool {
        true
    }
}

/// Time that moves only when something waits or reports time spent.
#[derive(Default)]
pub struct VirtualClock {
    now: Mutex<Duration>,
}
impl VirtualClock {
    fn lock(&self) -> std::sync::MutexGuard<'_, Duration> {
        self.now.lock().unwrap_or_else(|e| e.into_inner())
    }
}
impl Clock for VirtualClock {
    fn now(&self) -> Duration {
        *self.lock()
    }
    fn wait_until(&self, t: Duration) {
        let mut now = self.lock();
        *now = (*now).max(t);
    }
    fn real(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn virtual_time_moves_only_when_asked() {
        let clock = VirtualClock::default();
        assert_eq!(clock.now(), Duration::ZERO);
        clock.wait_until(Duration::from_millis(100));
        clock.wait_until(Duration::from_millis(50));
        assert_eq!(clock.now(), Duration::from_millis(100));
        let wall = WallClock::new();
        wall.wait_until(Duration::from_millis(5));
        assert!(wall.now() >= Duration::from_millis(5) && wall.real() && !clock.real());
    }
}
