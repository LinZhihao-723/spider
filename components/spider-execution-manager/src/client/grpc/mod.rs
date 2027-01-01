//! gRPC-backed implementations of the execution manager's client traits.

pub mod liveness;
pub mod scheduler;
pub mod storage;

use std::time::Duration;

pub use liveness::GrpcLivenessClient;
pub use scheduler::GrpcSchedulerClient;
pub use storage::GrpcStorageClient;
use tonic::transport::Endpoint;

const KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(10);

const KEEP_ALIVE_TIMEOUT: Duration = Duration::from_secs(20);

fn keep_alive(endpoint: Endpoint) -> Endpoint {
    endpoint
        .http2_keep_alive_interval(KEEP_ALIVE_INTERVAL)
        .keep_alive_timeout(KEEP_ALIVE_TIMEOUT)
}
