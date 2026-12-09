//! Benchmark TDL package for the full-stack early-publication latency benchmark.
//!
//! Every task appends `CLOCK_REALTIME` microsecond stamps to a per-worker file under
//! [`STAMP_DIR`], which the benchmark's compose override bind-mounts from the host. A line has the
//! form `<job_id> <task_index> <micros> <kind>`, where `kind` is `stamp`, `spawn_entry` or
//! `spawn_exit`.

/// The directory inside the worker container that holds the stamp files.
pub const STAMP_DIR: &str = "/bench-stamps";

mod task_decl {
    use std::io::Write;
    use std::time::SystemTime;
    use std::time::UNIX_EPOCH;

    use spider_core::task::DataTypeDescriptor;
    use spider_core::task::TaskDescriptor;
    use spider_core::task::TaskGraph;
    use spider_core::task::TdlContext;
    use spider_core::task::ValueTypeDescriptor;
    use spider_core::types::id::TaskId;
    use spider_core::types::io::TaskGraphInputBuilder;
    use spider_tdl::TaskContext;
    use spider_tdl::TdlError;
    use spider_tdl::task;

    use crate::STAMP_DIR;

    fn now_micros() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_micros()).unwrap_or(0))
    }

    fn line(ctx: &TaskContext, micros: u64, kind: &str) -> String {
        let index = match ctx.task_id() {
            TaskId::Index(index) => index.to_string(),
            TaskId::Commit => "commit".to_owned(),
            TaskId::Cleanup => "cleanup".to_owned(),
        };
        format!("{} {} {} {}\n", ctx.job_id().get(), index, micros, kind)
    }

    /// Appends `text` to this worker's stamp file with a single `O_APPEND` write.
    fn append(text: &str) -> Result<(), TdlError> {
        let hostname = std::fs::read_to_string("/etc/hostname")
            .map_or_else(|_| "unknown".to_owned(), |s| s.trim().to_owned());
        let path = format!("{STAMP_DIR}/stamps-{hostname}.log");
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(&path)
            .map_err(|e| TdlError::ExecutionError(format!("open {path}: {e}")))?;
        file.write_all(text.as_bytes())
            .map_err(|e| TdlError::ExecutionError(format!("write {path}: {e}")))
    }

    /// Records its entry time and returns it.
    #[task(name = "stamp")]
    pub fn stamp(ctx: TaskContext, _tag: u64) -> Result<u64, TdlError> {
        let entry = now_micros();
        append(&line(&ctx, entry, "stamp"))?;
        Ok(entry)
    }

    /// Records its entry, submits a child job of `count` independent `stamp` tasks, records its
    /// exit time just before returning.
    #[task(name = "spawn_child")]
    pub fn spawn_child(ctx: TaskContext, count: u64) -> Result<u64, TdlError> {
        let entry = now_micros();
        let integer = DataTypeDescriptor::Value(ValueTypeDescriptor::int64());
        let mut graph = TaskGraph::default();
        let mut inputs = TaskGraphInputBuilder::new();
        for tag in 0..count {
            graph
                .insert_task(TaskDescriptor {
                    tdl_context: TdlContext {
                        package: "bench_latency".to_owned(),
                        task_func: "stamp".to_owned(),
                    },
                    execution_policy: None,
                    inputs: vec![integer.clone()],
                    outputs: vec![integer.clone()],
                    input_sources: None,
                    wait_for: Vec::new(),
                })
                .map_err(|e| TdlError::ExecutionError(e.to_string()))?;
            inputs
                .append_task_input(&tag)
                .map_err(|e| TdlError::ExecutionError(e.to_string()))?;
        }
        ctx.create_child_job_submission(&graph, &inputs.build())?;
        let exit = now_micros();
        let mut text = line(&ctx, entry, "spawn_entry");
        text.push_str(&line(&ctx, exit, "spawn_exit"));
        append(&text)?;
        Ok(exit)
    }
}

spider_tdl::register_tdl_package! {
    package_name: "bench_latency",
    tasks: [
        task_decl::stamp,
        task_decl::spawn_child,
    ]
}
