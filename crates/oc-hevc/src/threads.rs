//! Worker threads that decode whole pictures.
//!
//! Pictures are handed out in decoding order and refer only to earlier ones,
//! so the oldest unfinished picture never waits for one that has no thread,
//! and every wait ends.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

type Task<C> = Box<dyn FnOnce(&mut C) + Send>;

struct Queue<C> {
    /// Tasks in the order of their arrival, and whether more will come.
    tasks: Mutex<(VecDeque<Task<C>>, bool)>,
    arrived: Condvar,
}

/// Threads that run tasks in order, each with a context of its own.
pub struct Workers<C> {
    queue: Arc<Queue<C>>,
    threads: Vec<JoinHandle<()>>,
}

impl<C: Default + 'static> Workers<C> {
    pub fn new(count: usize) -> Workers<C> {
        let queue = Arc::new(Queue {
            tasks: Mutex::new((VecDeque::new(), true)),
            arrived: Condvar::new(),
        });
        let threads = (0..count)
            .map(|_| {
                let queue = Arc::clone(&queue);
                std::thread::spawn(move || {
                    let mut context = C::default();
                    while let Some(task) = queue.next() {
                        // A panic is a bug, but it must not take the thread
                        // along: the picture fails when its writer drops, and
                        // the pictures after it still need the thread.
                        let run = std::panic::AssertUnwindSafe(|| task(&mut context));
                        if std::panic::catch_unwind(run).is_err() {
                            context = C::default();
                        }
                    }
                })
            })
            .collect();
        Workers { queue, threads }
    }

    pub fn count(&self) -> usize {
        self.threads.len()
    }

    pub fn run(&self, task: impl FnOnce(&mut C) + Send + 'static) {
        self.queue.lock().0.push_back(Box::new(task));
        self.queue.arrived.notify_one();
    }
}

impl<C> Queue<C> {
    fn lock(&self) -> std::sync::MutexGuard<'_, (VecDeque<Task<C>>, bool)> {
        self.tasks.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn next(&self) -> Option<Task<C>> {
        let mut state = self.lock();
        loop {
            if let Some(task) = state.0.pop_front() {
                return Some(task);
            }
            if !state.1 {
                return None;
            }
            state = self.arrived.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl<C> Drop for Workers<C> {
    fn drop(&mut self) {
        self.queue.lock().1 = false;
        self.queue.arrived.notify_all();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn a_panicking_task_does_not_stop_the_others() {
        let workers = Workers::<u32>::new(2);
        let (send, receive) = mpsc::channel();
        for i in 0..20u32 {
            let send = send.clone();
            workers.run(move |_| {
                if i % 5 == 0 {
                    std::panic::resume_unwind(Box::new("expected"));
                }
                send.send(i).unwrap();
            });
        }
        drop((send, workers));
        assert_eq!(receive.iter().count(), 16);
    }
}
