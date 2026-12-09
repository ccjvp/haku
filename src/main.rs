use crate::server::serve;
use clap::Parser;
use haku::{Args, BM25, IO};
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

mod server;

#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    setup_tracing();

    let args = Arc::new(Args::parse());
    let io = Arc::new(IO::new(&args));
    let bm25 = BM25::open(io.clone(), &args, false).await?;
    let bm25 = Arc::new(bm25);

    serve(io.clone(), args.clone(), bm25.clone()).await
}

fn setup_tracing() {
    let filter = match EnvFilter::try_from_default_env() {
        Ok(filter) => filter,
        Err(_) => EnvFilter::new("info"),
    };

    tracing_subscriber::fmt().with_env_filter(filter).init();
}
