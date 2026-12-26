//! A TCP proxy in front of the mock storage service, which breaks connections on demand.

use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;

use tokio::io::copy_bidirectional;
use tokio::net::TcpListener;
use tokio::net::TcpStream;
use tokio_util::sync::CancellationToken;

#[derive(Clone, Default)]
pub struct StorageProxy {
    connections: Arc<Mutex<CancellationToken>>,
}

impl StorageProxy {
    pub async fn serve(self, listener: TcpListener, storage_port: u16) {
        while let Ok((downstream, _)) = listener.accept().await {
            let broken = self.connections().clone();
            tokio::spawn(async move {
                let _ = broken
                    .run_until_cancelled(relay(downstream, storage_port))
                    .await;
            });
        }
    }

    /// Breaks every open connection once per `interval`, which discards whatever is in flight.
    pub async fn break_connections(self, interval: Duration) {
        loop {
            tokio::time::sleep(interval).await;
            std::mem::take(&mut *self.connections()).cancel();
        }
    }

    fn connections(&self) -> std::sync::MutexGuard<'_, CancellationToken> {
        self.connections.lock().expect("connections poisoned")
    }
}

async fn relay(mut downstream: TcpStream, storage_port: u16) -> std::io::Result<()> {
    let mut upstream = TcpStream::connect(("127.0.0.1", storage_port)).await?;
    downstream.set_nodelay(true)?;
    upstream.set_nodelay(true)?;
    copy_bidirectional(&mut downstream, &mut upstream).await?;
    Ok(())
}
