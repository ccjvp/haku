use crate::io::Location;
use clap::Parser;

fn parse_location(value: &str) -> Result<Location, String> {
    Location::from_str(value).map_err(|error| error.to_string())
}

fn positive_usize(value: &str) -> Result<usize, String> {
    let value = value
        .parse::<usize>()
        .map_err(|_| "must be a positive integer".to_owned())?;

    if value == 0 {
        return Err("must be greater than zero".to_owned());
    }

    Ok(value)
}

impl Args {
    pub async fn create_dirs(&self) -> anyhow::Result<()> {
        for dir in [
            &self.index_dir,
            &self.docs_dir,
            &self.wal_dir,
            &self.cache_dir,
        ] {
            match dir {
                Location::File(path) => tokio::fs::create_dir_all(path).await?,
                Location::Uri(_) => anyhow::bail!("directory locations must be file paths"),
            }
        }

        Ok(())
    }
}

#[derive(Clone, Debug, Parser)]
#[command(about)]
pub struct Args {
    #[arg(long)]
    pub no_cache: bool,
    #[arg(long)]
    pub no_stemming: bool,
    #[arg(long, default_value = "data/index", value_parser = parse_location)]
    pub index_dir: Location,
    #[arg(long, default_value = "data/docs", value_parser = parse_location)]
    pub docs_dir: Location,
    #[arg(long, default_value = "data/wal", value_parser = parse_location)]
    pub wal_dir: Location,
    #[arg(long, default_value = "data/cache", value_parser = parse_location)]
    pub cache_dir: Location,
    #[arg(long, default_value_t = 32, value_parser = positive_usize)]
    pub max_http_requests: usize,
    #[arg(long, default_value_t = 65536, value_parser = positive_usize)]
    pub max_page_cache_pages: usize,
}
