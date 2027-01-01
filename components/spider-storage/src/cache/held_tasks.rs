//! The task instances that wait at busy execution managers.

use tokio::sync::watch;

#[derive(Clone, Default)]
pub struct HeldTasks {
    num_held: watch::Sender<usize>,
}

impl HeldTasks {
    #[must_use]
    pub fn hold(&self) -> HeldTaskGuard {
        self.num_held.send_modify(|num_held| *num_held += 1);
        HeldTaskGuard {
            num_held: self.num_held.clone(),
        }
    }

    pub async fn wait_until_none(&self) {
        let _ = self
            .num_held
            .subscribe()
            .wait_for(|num_held| *num_held == 0)
            .await;
    }
}

pub struct HeldTaskGuard {
    num_held: watch::Sender<usize>,
}

impl Drop for HeldTaskGuard {
    fn drop(&mut self) {
        self.num_held.send_modify(|num_held| *num_held -= 1);
    }
}
