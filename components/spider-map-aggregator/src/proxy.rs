//! Stands between the writer and the server and breaks connections around `COMMIT`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use crate::testkit::mix;

/// How often each fault happened: `COMMIT` isn't passed on; it is, but not the answer; it is, and
/// both sides break at once; an upsert is passed on and both break; an upsert is passed on, and the
/// server's side stays open, as after a failure of the network.
pub type Faults = Arc<[AtomicU64; 5]>;

/// Breaks one in `every` of the packets with a `COMMIT` or an upsert. Returns the port.
pub async fn start(target: u16, every: u64) -> (u16, Faults) {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    let faults: Faults = Arc::default();
    let f = faults.clone();
    let count = Arc::new(AtomicU64::new(1));
    tokio::spawn(async move {
        while let Ok((client, _)) = l.accept().await {
            tokio::spawn(one(client, target, every, f.clone(), count.clone()));
        }
    });
    (port, faults)
}

async fn one(client: TcpStream, target: u16, every: u64, faults: Faults, count: Arc<AtomicU64>) {
    let Ok(server) = TcpStream::connect(("127.0.0.1", target)).await else { return };
    let _ = (client.set_nodelay(true), server.set_nodelay(true));
    let (mut cr, mut cw) = client.into_split();
    let (mut sr, mut sw) = server.into_split();
    let back = tokio::spawn(async move {
        let _ = tokio::io::copy(&mut sr, &mut cw).await;
        (sr, cw)
    });
    loop {
        let mut h = [0u8; 4];
        if cr.read_exact(&mut h).await.is_err() {
            break;
        }
        let n = u32::from_le_bytes([h[0], h[1], h[2], 0]) as usize;
        let mut body = vec![0u8; n];
        if cr.read_exact(&mut body).await.is_err() {
            break;
        }
        let commit = h[3] == 0 && body.starts_with(b"\x03COMMIT");
        let upsert = h[3] == 0 && body.starts_with(b"\x03INSERT INTO unique_counts");
        let mut kind = None;
        if commit || upsert {
            let x = mix(count.fetch_add(1, Relaxed));
            if x % every == 0 {
                kind = Some(if upsert { 3 + x / every % 2 } else { x / every % 3 } as usize);
            }
        }
        if let Some(k) = kind {
            faults[k].fetch_add(1, Relaxed);
        }
        if kind == Some(0) {
            break;
        }
        if kind == Some(1) || kind == Some(4) {
            // The client's side ends first, so that no answer can reach it.
            back.abort();
        }
        if sw.write_all(&h).await.is_err() || sw.write_all(&body).await.is_err() {
            break;
        }
        match kind {
            None => {}
            Some(1) => {
                drop(cr);
                tokio::time::sleep(Duration::from_millis(20)).await;
                return;
            }
            Some(4) => {
                drop(cr);
                tokio::time::sleep(Duration::from_secs(20)).await;
                return;
            }
            Some(_) => break,
        }
    }
    back.abort();
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    Open,
    /// Nothing passes, but the connections stay.
    Paused,
    /// All connections are broken and new ones refused.
    Down,
}

/// A way to the server that can be closed.
pub async fn gate(target: u16) -> (u16, tokio::sync::watch::Sender<Gate>) {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    let (tx, rx) = tokio::sync::watch::channel(Gate::Open);
    tokio::spawn(async move {
        while let Ok((client, _)) = l.accept().await {
            if *rx.borrow() == Gate::Down {
                continue;
            }
            let rx = rx.clone();
            tokio::spawn(async move {
                let Ok(server) = TcpStream::connect(("127.0.0.1", target)).await else { return };
                let _ = (client.set_nodelay(true), server.set_nodelay(true));
                let (cr, cw) = client.into_split();
                let (sr, sw) = server.into_split();
                let mut down = rx.clone();
                tokio::select! {
                    () = pass(cr, sw, rx.clone()) => {}
                    () = pass(sr, cw, rx) => {}
                    Ok(_) = down.wait_for(|g| *g == Gate::Down) => {}
                }
            });
        }
    });
    (port, tx)
}

async fn pass(
    mut from: tokio::net::tcp::OwnedReadHalf,
    mut to: tokio::net::tcp::OwnedWriteHalf,
    mut gate: tokio::sync::watch::Receiver<Gate>,
) {
    let mut b = vec![0u8; 64 << 10];
    while let Ok(n) = from.read(&mut b).await {
        if n == 0 || gate.wait_for(|g| *g == Gate::Open).await.is_err() {
            return;
        }
        if to.write_all(&b[..n]).await.is_err() {
            return;
        }
    }
}
