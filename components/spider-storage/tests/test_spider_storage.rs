use spider_storage as storage;

mod mariadb_infra;
mod runtime_infra;
mod scheduling_infra;
mod task_graph_builder;

mod adaptive_scheduler_test;
mod aggregator_executor_test;
mod aggregator_test;
mod fence_test;
mod handler_drop_test;
mod jcb_test;
mod job_transition_test;
mod job_tree_cancel_test;
mod job_tree_completion_test;
mod job_tree_ordering_test;
mod job_tree_recovery_test;
mod map_aggregator_random_test;
mod map_aggregator_test;
mod map_join_test;
mod map_outcome_test;
mod mariadb_test;
mod point_of_no_return_test;
mod pool_config_test;
mod registration_test;
mod runtime_recovery_test;
mod task_inputs_limit_test;
mod tree_transition_test;
