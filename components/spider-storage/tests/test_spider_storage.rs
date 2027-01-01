use spider_storage as storage;

#[expect(
    dead_code,
    reason = "the library's own tests use the rest of the proxy"
)]
mod db_proxy;
#[expect(
    dead_code,
    reason = "the library's own tests read the captured events' fields by name"
)]
mod log_capture;
mod mariadb_infra;
mod runtime_infra;
mod scheduling_infra;
mod task_graph_builder;

mod adaptive_scheduler_test;
mod aggregator_executor_test;
mod aggregator_test;
mod continuation_test;
mod early_publication_test;
mod fence_test;
mod first_attempt_test;
mod handler_drop_test;
mod held_task_test;
mod jcb_test;
mod job_id_allocator_test;
mod job_transition_test;
mod job_tree_cancel_test;
mod job_tree_completion_test;
mod job_tree_ordering_test;
mod job_tree_recovery_test;
mod lost_answer_test;
mod map_aggregator_random_test;
mod map_aggregator_test;
mod map_join_test;
mod map_outcome_test;
mod log_redaction_test;
mod mariadb_test;
mod payload_transport_test;
mod point_of_no_return_test;
mod pool_config_test;
mod provisional_aggregator_test;
mod registration_test;
mod resource_group_cache_test;
mod round_trip_test;
mod runtime_recovery_test;
mod submission_test;
mod tree_transition_test;
mod visibility_test;
mod write_batch_test;
mod wait_job_test;
