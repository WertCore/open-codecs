//! Threads that decode whole pictures.

use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{Builder, JoinHandle};

type Task<C> = Box<dyn FnOnce(&mut C) + Send>;

struct State<C> {
    /// Tasks in the order of their arrival.
    tasks: VecDeque<Task<C>>,
    /// Threads that sleep because there was no task.
    idle: usize,
    /// Set when no more tasks will come.
    closed: bool,
}

struct Queue<C> {
    state: Mutex<State<C>>,
    arrived: Condvar,
}

/// Threads that take tasks in the order they come, each with a context of its
/// own that it keeps from task to task.
///
/// A thread is started only when there is a task that no other is free for, so
/// a single picture does not pay for threads it has no use for. Dropping the
/// workers waits until all tasks are done.
pub struct Workers<C> {
    queue: Arc<Queue<C>>,
    threads: Vec<JoinHandle<()>>,
    count: usize,
}

impl<C: Default + 'static> Workers<C> {
    /// Up to `count` threads, and at least one.
    pub fn new(count: usize) -> Workers<C> {
        let state = State {
            tasks: VecDeque::new(),
            idle: 0,
            closed: false,
        };
        Workers {
            queue: Arc::new(Queue {
                state: Mutex::new(state),
                arrived: Condvar::new(),
            }),
            threads: Vec::new(),
            count: count.max(1),
        }
    }

    /// The most tasks that run at the same time.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Runs a task as soon as a thread is free. A task that panics loses its
    /// context, but not its thread, and what it owns is dropped.
    ///
    /// # Panics
    /// If the system does not give us even one thread.
    pub fn run(&mut self, task: impl FnOnce(&mut C) + Send + 'static) {
        let mut state = self.queue.lock();
        state.tasks.push_back(Box::new(task));
        let busy = state.tasks.len() > state.idle;
        drop(state);
        self.queue.arrived.notify_one();
        if busy && self.threads.len() < self.count {
            let queue = Arc::clone(&self.queue);
            let name = "oc-decode".to_string();
            match Builder::new().name(name).spawn(move || queue.work()) {
                Ok(thread) => self.threads.push(thread),
                // The threads there are take the tasks in turn.
                Err(_) if !self.threads.is_empty() => self.count = self.threads.len(),
                Err(error) => panic!("no thread to decode on: {error}"),
            }
        }
    }
}

impl<C> Queue<C> {
    fn lock(&self) -> MutexGuard<'_, State<C>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn next(&self) -> Option<Task<C>> {
        let mut state = self.lock();
        loop {
            if let Some(task) = state.tasks.pop_front() {
                return Some(task);
            }
            if state.closed {
                return None;
            }
            state.idle += 1;
            state = self.arrived.wait(state).unwrap_or_else(|e| e.into_inner());
            state.idle -= 1;
        }
    }
}

impl<C: Default> Queue<C> {
    fn work(&self) {
        let mut context = C::default();
        while let Some(task) = self.next() {
            // A panic is a bug, but it must not take the thread along: the
            // picture fails when its writer drops, and those after it still
            // need the thread.
            if catch_unwind(AssertUnwindSafe(|| task(&mut context))).is_err() {
                context = C::default();
            }
        }
    }
}

impl<C> Drop for Workers<C> {
    fn drop(&mut self) {
        self.queue.lock().closed = true;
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
        let mut workers = Workers::<u32>::new(2);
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

    #[test]
    fn threads_start_only_when_they_are_needed() {
        let mut workers = Workers::<u32>::new(3);
        assert_eq!((workers.count(), workers.threads.len()), (3, 0));
        for round in 1..=5 {
            let (send, receive) = mpsc::channel();
            workers.run(move |tasks_done| {
                *tasks_done += 1;
                send.send(*tasks_done).unwrap();
            });
            // One thread does them all, in one context.
            assert_eq!(receive.recv(), Ok(round));
            while workers.queue.lock().idle == 0 {
                std::thread::yield_now();
            }
            assert_eq!(workers.threads.len(), 1);
        }
    }

    #[test]
    fn as_many_tasks_run_together_as_there_are_threads() {
        // Each task ends only when all of them have started.
        let mut workers = Workers::<()>::new(4);
        for _ in 0..50 {
            let barrier = Arc::new(std::sync::Barrier::new(5));
            for _ in 0..4 {
                let barrier = Arc::clone(&barrier);
                workers.run(move |_| {
                    barrier.wait();
                });
            }
            barrier.wait();
        }
        assert_eq!(workers.threads.len(), 4);
    }
}
