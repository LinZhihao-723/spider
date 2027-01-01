//! A policy-free FIFO scheduler over one shared channel, used to measure the harness ceiling.

use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::Context;
use async_channel::Receiver;
use async_trait::async_trait;
use spider_proto_rust::common;
use spider_proto_rust::scheduler;
use spider_proto_rust::scheduler::SchedulerService;
use spider_proto_rust::scheduler::SchedulerServiceServer;
use spider_proto_rust::scheduler::next_task_response;
use spider_proto_rust::storage;
use spider_proto_rust::storage::InboundQueueServiceClient;
use spider_proto_rust::storage::SchedulerRegistrationServiceClient;
use tokio::net::TcpListener;
use tonic::Request;
use tonic::Response;
use tonic::Status;
use tonic::transport::Endpoint;
use tonic::transport::Server;
use tonic::transport::server::TcpIncoming;

pub async fn run(config: &Path) -> anyhow::Result<()> {
    let config: yaml_serde::Value = yaml_serde::from_reader(std::fs::File::open(config)?)?;
    let port = u16::try_from(config["port"].as_u64().context("port")?)?;
    let storage_port = config["storage_endpoint"]["port"]
        .as_u64()
        .context("storage_endpoint.port")?;
    let channel = Endpoint::from_shared(format!("http://127.0.0.1:{storage_port}"))?
        .connect()
        .await?;
    SchedulerRegistrationServiceClient::new(channel.clone())
        .register_scheduler(storage::RegisterSchedulerRequest {
            host: "127.0.0.1".to_owned(),
            port: u32::from(port),
        })
        .await?;

    let (sender, receiver) = async_channel::unbounded();
    for lane in 0..3 {
        let mut client = InboundQueueServiceClient::new(channel.clone());
        let sender = sender.clone();
        tokio::spawn(async move {
            loop {
                let request = storage::PollReadyTasksRequest {
                    max_items: 1 << 16,
                    wait_ms: 1,
                };
                let response = match lane {
                    0 => client.poll_ready_tasks(request).await,
                    1 => client.poll_ready_commit_tasks(request).await,
                    _ => client.poll_ready_cleanup_tasks(request).await,
                };
                let Ok(response) = response else {
                    return;
                };
                for task in response.into_inner().tasks.unwrap_or_default().tasks {
                    if sender.try_send(task).is_err() {
                        return;
                    }
                }
            }
        });
    }

    let listener = TcpListener::bind(("127.0.0.1", port)).await?;
    Server::builder()
        .add_service(SchedulerServiceServer::new(NullScheduler {
            receiver,
            next_id: AtomicU64::new(1),
        }))
        .serve_with_incoming(TcpIncoming::from(listener).with_nodelay(Some(true)))
        .await?;
    Ok(())
}

struct NullScheduler {
    receiver: Receiver<storage::ReadyTask>,
    next_id: AtomicU64,
}

#[async_trait]
impl SchedulerService for NullScheduler {
    async fn next_task(
        &self,
        request: Request<scheduler::NextTaskRequest>,
    ) -> Result<Response<scheduler::NextTaskResponse>, Status> {
        let request = request.into_inner();
        if request.resource_group_id.is_some() {
            return Err(Status::unimplemented("pinned execution managers"));
        }
        let wait = Duration::from_millis(request.wait_time_ms);
        let result = match tokio::time::timeout(wait, self.receiver.recv()).await {
            Ok(Ok(task)) => {
                next_task_response::Result::Assignment(scheduler::SchedulerAssignment {
                    id: self.next_id.fetch_add(1, Ordering::Relaxed),
                    resource_group_id: task.resource_group_id,
                    job_id: task.job_id,
                    task_id: task.task_id,
                    scheduler_id: 1,
                    session_id: 1,
                    is_control: false,
                })
            }
            _ => next_task_response::Result::NoTask(common::Void {}),
        };
        Ok(Response::new(scheduler::NextTaskResponse {
            result: Some(result),
        }))
    }

    async fn heartbeat(
        &self,
        _request: Request<scheduler::HeartbeatRequest>,
    ) -> Result<Response<common::Void>, Status> {
        Ok(Response::new(common::Void {}))
    }

    async fn shutdown(
        &self,
        _request: Request<scheduler::ShutdownRequest>,
    ) -> Result<Response<common::Void>, Status> {
        Ok(Response::new(common::Void {}))
    }
}
